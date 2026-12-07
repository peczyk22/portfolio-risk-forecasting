import json
import numpy as np
import pandas as pd
import pytest
import portfolio_risk.ml_forecasting as ml
from portfolio_risk.ml_features import make_features,make_labels


@pytest.fixture
def returns():
    rng=np.random.default_rng(55)
    return pd.Series(rng.normal(0,.01,1000),index=pd.bdate_range('2015-01-01',periods=1000))


def test_actual_xgb_prediction_positive_and_future_independent(returns):
    origin=returns.index[800]
    params=dict(ml.CANDIDATES['depth2'],n_estimators=10)
    f,l=make_features(returns),make_labels(returns)
    original=ml.fit_at_origin(f,l,origin,params)
    changed=returns.copy();changed.iloc[801:]*=4
    other=ml.fit_at_origin(make_features(changed),make_labels(changed),origin,params)
    assert np.isfinite(original[0]) and original[0]>0
    assert original[0]==other[0]
    assert original[1]['last_training_label_end']<=origin
    assert original[2].keys()==other[2].keys()


def test_direct_target_scaled_and_decimal_variance_units(returns,monkeypatch):
    features,labels=make_features(returns),make_labels(returns)
    labels['realised_variance']=.0004
    seen=[]
    class FakeModel:
        def __init__(self,**kwargs): self.feature_importances_=np.repeat(1/8,8)
        def fit(self,x,y): seen.append(y.to_numpy())
        def predict(self,x): return np.array([4.0])
        def get_booster(self): return self
        def save_config(self): return '{}'
    monkeypatch.setattr(ml,'XGBRegressor',FakeModel)
    value,*_=ml.fit_at_origin(features,labels,returns.index[800],ml.CANDIDATES['depth2'])
    assert value==pytest.approx(.0004)
    np.testing.assert_allclose(seen[0],4.0)


@pytest.mark.parametrize('predicted_scaled',[np.nan,np.inf,-np.inf,0.,-10000.])
def test_invalid_predictions_fail_without_clipping(returns,monkeypatch,predicted_scaled):
    class FakeModel:
        def __init__(self,**kwargs):pass
        def fit(self,x,y):pass
        def predict(self,x):return [predicted_scaled]
    monkeypatch.setattr(ml,'XGBRegressor',FakeModel)
    with pytest.raises(ValueError,match='positive'):
        ml.fit_at_origin(make_features(returns),make_labels(returns),returns.index[800],ml.CANDIDATES['depth2'])


def test_selection_validation_only_and_qlike_criterion():
    frame=pd.DataFrame([dict(period='validation',etf='SPY',candidate=c,
                             predicted_variance=p,realised_variance=.0001) for c,p in [('depth2',.0001),('depth3',.001)]])
    scores=ml.candidate_scores(frame)
    assert ml.choose_configurations(scores)=={'SPY':'depth2'}
    frame.loc[0,'period']='test'
    with pytest.raises(ValueError,match='validation'):
        ml.candidate_scores(frame)


def test_frozen_configuration_cannot_be_changed(tmp_path):
    path=tmp_path/'freeze.json'
    first=ml.freeze_selection(path,{'depth':2})
    assert first==ml.freeze_selection(path,{'depth':2})
    with pytest.raises(ValueError,match='Frozen'):
        ml.freeze_selection(path,{'depth':3})
    assert json.loads(path.read_text())['specification']=={'depth':2}


def test_baseline_roundtrip_targets_and_provenance(tmp_path):
    import hashlib
    from portfolio_risk.forecasting import evaluation_blocks,ETFS
    from portfolio_risk.ml_statistics import four_model_comparison
    from portfolio_risk.panel_validation import market_sessions
    dates=market_sessions()
    rng=np.random.default_rng(97)
    returns=pd.DataFrame(rng.normal(0,.01,(len(dates),4)),index=dates,columns=ETFS)
    rows=[]
    for b in evaluation_blocks(returns.index).itertuples(index=False):
        for etf in ETFS:
            for model in ['Historical252','EWMA094','GARCH11']:
                rows.append(dict(period=b.period,forecast_date=b.forecast_date,target_start_date=b.target_start_date,
                                 horizon_end_date=b.horizon_end_date,etf=etf,model=model,predicted_variance=.0001,
                                 realised_variance=float(np.mean(returns[etf].iloc[b.first:b.stop].to_numpy()**2))))
    folder=tmp_path/'reports';folder.mkdir()
    pd.DataFrame(rows).to_csv(folder/'volatility_forecasts.csv',index=False)
    provenance=dict(raw_prices_sha256='raw',returns_sha256='returns')
    from portfolio_risk.publication import staged_run,publish_run
    with staged_run(tmp_path,'milestone2') as stage:
        (stage/'reports').mkdir()
        (stage/'reports/volatility_forecasts.csv').write_bytes((folder/'volatility_forecasts.csv').read_bytes())
        (stage/'reports/volatility_experiment.json').write_text(json.dumps(provenance))
        publish_run(tmp_path,stage,'milestone2',['reports/volatility_forecasts.csv','reports/volatility_experiment.json'],
                    ('reports/volatility_experiment.json',))
    base,_=ml.load_baselines(tmp_path,returns,provenance)
    fresh=pd.DataFrame(rows)[pd.DataFrame(rows).model=='GARCH11'].copy()
    fresh.model='XGBoost'
    combined=pd.concat([base,fresh])
    assert len(four_model_comparison(combined))==32
    wrong=dict(provenance,returns_sha256='changed')
    with pytest.raises(ValueError,match='provenance'):
        ml.load_baselines(tmp_path,returns,wrong)


def test_protocol_freezes_before_any_test_fit(tmp_path,monkeypatch):
    from portfolio_risk.forecasting import ETFS,evaluation_blocks
    from portfolio_risk.ml_statistics import four_model_comparison
    from portfolio_risk.panel_validation import market_sessions
    dates=market_sessions()
    data=pd.DataFrame(.01,index=dates,columns=ETFS)
    provenance=dict(returns_sha256='input',raw_prices_sha256='raw')
    monkeypatch.setattr(ml,'load_forecasting_returns',lambda root:(data,provenance))
    baseline=[]
    for b in evaluation_blocks(dates).itertuples(index=False):
        for etf in ETFS:
            for model in ['Historical252','EWMA094','GARCH11']:
                baseline.append(dict(period=b.period,forecast_date=b.forecast_date,target_start_date=b.target_start_date,
                                     horizon_end_date=b.horizon_end_date,etf=etf,model=model,
                                     predicted_variance=.0001,realised_variance=.0001))
    monkeypatch.setattr(ml,'load_baselines',lambda *args:(pd.DataFrame(baseline),'baselinehash'))
    calls=[]
    def fake_walk(returns,blocks,configurations,candidate):
        period=blocks.period.iloc[0];calls.append(period)
        if period=='test':
            assert (tmp_path/'reports/decisions/ml_v2_frozen_configuration.json').exists()
            assert calls[:-1]==['validation','validation']
        rows=[];audits=[];importance=[]
        for b in blocks.itertuples(index=False):
            for etf in configurations:
                rows.append(dict(period=period,forecast_date=b.forecast_date,target_start_date=b.target_start_date,
                                 horizon_end_date=b.horizon_end_date,etf=etf,model=ml.MODEL_NAME,candidate=candidate,
                                 predicted_variance=.0001,realised_variance=.0001))
                audits.append(dict(period=period,forecast_date=b.forecast_date,etf=etf,candidate=candidate))
                importance.append(dict(period=period,forecast_date=b.forecast_date,etf=etf,candidate=candidate,
                                       feature='variance_21',gain_importance=1.))
        return pd.DataFrame(rows),pd.DataFrame(audits),pd.DataFrame(importance),{}
    monkeypatch.setattr(ml,'ml_walk_forward',fake_walk)
    import portfolio_risk.ml_plots as plots
    def fake_figures(f,c,i,folder):
        from PIL import Image
        folder.mkdir(parents=True,exist_ok=True)
        for name in ['11_ml_v2_spy_volatility.png','12_ml_v2_model_performance.png','13_ml_v2_feature_importance.png']:
            Image.new('RGB',(10,10)).save(folder/name)
    monkeypatch.setattr(plots,'ml_figures',fake_figures)
    assert len(ml.run_ml(tmp_path))==32
    assert calls==['validation','validation','test']
