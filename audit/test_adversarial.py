"""Audit-only tests: failures deliberately expose contracts needing hardening.

Run explicitly; this directory is outside the original tests/ suite. No fixes or
xfail markers conceal a broken expectation. Synthetic mutations stay in memory/tmp.
"""
from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd
import pytest
from portfolio_risk.data import validate_prices, load_verified_prices, obtain_prices
from portfolio_risk import risk
from portfolio_risk.forecast_evaluation import variance_losses, compare_models
from portfolio_risk.forecast_models import historical_variance, ewma_variance, garch_variance
from portfolio_risk.forecasting import evaluation_blocks, load_forecasting_returns
from portfolio_risk.ml_features import make_features, make_labels, eligible_training
from portfolio_risk.ml_forecasting import fit_at_origin, load_baselines
from portfolio_risk.ml_statistics import four_model_comparison

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def prices():
    return pd.read_csv(ROOT/'data/raw/etf_prices.csv',index_col=0,parse_dates=True)


@pytest.fixture
def returns():
    return pd.read_csv(ROOT/'data/processed/daily_returns.csv',index_col=0,parse_dates=True)


@pytest.mark.parametrize('damage',['missing_session','duplicate_civil_date','nan','infinity','negative_price','holiday'])
def test_data_damage_rejected(prices,damage):
    if damage=='missing_session':prices=prices.drop(prices.index[400])
    elif damage=='duplicate_civil_date':
        extra=prices.iloc[[400]].copy();extra.index=extra.index+pd.offsets.Hour(5)
        prices=pd.concat([prices,extra]).sort_index()
    elif damage=='holiday':
        extra=prices.iloc[[0]].copy();extra.index=pd.DatetimeIndex(['2012-10-29'])
        prices=pd.concat([prices,extra]).sort_index()
    else:prices.iloc[400,0]={'nan':np.nan,'infinity':np.inf,'negative_price':-1}[damage]
    with pytest.raises(ValueError):validate_prices(prices)


def test_raw_tampering_fails_before_analysis(tmp_path):
    shutil.copytree(ROOT/'data/raw',tmp_path/'data/raw')
    path=tmp_path/'data/raw/etf_prices.csv';path.write_bytes(path.read_bytes()+b'\n')
    with pytest.raises(ValueError,match='checksum mismatch'):load_verified_prices(tmp_path)


@pytest.mark.parametrize('bad',[np.nan,np.inf,-np.inf,-1.00001])
def test_invalid_return_paths_rejected(bad):
    r=pd.Series([.01]*300+[bad])
    for fn in [risk.annualised_volatility,risk.cumulative_wealth,risk.drawdown,historical_variance,ewma_variance]:
        with pytest.raises(ValueError):fn(r)


def test_total_loss_remains_zero():
    r=pd.Series([.1,-1,.5,-.5])
    np.testing.assert_allclose(risk.cumulative_wealth(r),[1.1,0,0,0])
    np.testing.assert_allclose(risk.drawdown(r),[0,-1,-1,-1])


def test_final_target_full_and_incomplete_tail_excluded(returns):
    blocks=evaluation_blocks(returns.index)
    last=blocks[blocks.period=='test'].iloc[-1]
    assert int(last.stop)-int(last['first'])==21
    assert returns.index[int(last['first'])-1]==last.forecast_date
    assert returns.index[int(last.stop)-1]==last.horizon_end_date
    assert len(returns.iloc[int(last.stop):])==14
    assert last.horizon_end_date==pd.Timestamp('2026-09-10')


def test_future_changes_cannot_change_any_model_at_origin(returns):
    r=returns.SPY
    origin=pd.Timestamp('2020-12-31');pos=r.index.get_loc(origin)
    modified=r.copy();modified.iloc[pos+1:]=modified.iloc[pos+1:]*2+.01
    for series in [r,modified]:
        assert series.iloc[:pos+1].equals(r.iloc[:pos+1])
    for fn in [historical_variance,ewma_variance]:assert fn(r.iloc[:pos+1])==fn(modified.iloc[:pos+1])
    assert garch_variance(r.iloc[:pos+1])[0]==garch_variance(modified.iloc[:pos+1])[0]
    cfg=json.loads((ROOT/'reports/ml_frozen_configuration.json').read_text())['specification']['selected_parameters']['SPY']
    p=[]
    for series in [r,modified]:p.append(fit_at_origin(make_features(series),make_labels(series),origin,cfg)[0])
    assert p[0]==p[1]


def test_unavailable_labels_poisoned_without_effect(returns):
    r=returns.SPY;origin=pd.Timestamp('2020-12-31')
    f,l=make_features(r),make_labels(r)
    changed=l.copy();changed.loc[changed.label_end_date>origin,'realised_variance']=1000
    a=eligible_training(f,l,origin);b=eligible_training(f,changed,origin)
    pd.testing.assert_frame_equal(a[0],b[0]);pd.testing.assert_series_equal(a[1],b[1])
    cfg=json.loads((ROOT/'reports/ml_frozen_configuration.json').read_text())['specification']['selected_parameters']['SPY']
    assert fit_at_origin(f,l,origin,cfg)[0]==fit_at_origin(f,changed,origin,cfg)[0]


def test_invalid_numeric_forecasts_rejected():
    for bad in [np.nan,np.inf,0,-1]:
        with pytest.raises(ValueError):variance_losses(np.array([.0001]),np.array([bad]))


@pytest.mark.parametrize('comparison,models',[(compare_models,['Historical252','EWMA094','GARCH11']),
                                           (four_model_comparison,['Historical252','EWMA094','GARCH11','XGBoost'])])
def test_bug_missing_forecast_dates_must_not_be_scored(comparison,models):
    frame=pd.DataFrame([dict(period='test',etf='SPY',forecast_date=pd.NaT,target_start_date='2021-01-04',
                             horizon_end_date='2021-02-01',model=m,predicted_variance=.001,realised_variance=.002) for m in models])
    with pytest.raises(ValueError):comparison(frame)


def test_bug_m2_target_start_mismatch_must_be_rejected():
    frame=pd.DataFrame([dict(period='test',etf='SPY',forecast_date='2020-12-31',target_start_date=start,
                             horizon_end_date='2021-02-02',model=m,predicted_variance=.001,realised_variance=.002)
                        for m,start in zip(['Historical252','EWMA094','GARCH11'],['2021-01-04','2021-01-05','2021-01-04'])])
    with pytest.raises(ValueError):compare_models(frame)


def test_bug_overlapping_evaluation_blocks_must_not_be_scored():
    rows=[]
    for date,start,end in [('2021-01-04','2021-01-05','2021-02-03'),('2021-01-05','2021-01-06','2021-02-04')]:
        for m in ['Historical252','EWMA094','GARCH11','XGBoost']:
            rows.append(dict(period='test',etf='SPY',forecast_date=date,target_start_date=start,horizon_end_date=end,
                             model=m,predicted_variance=.001,realised_variance=.002))
    with pytest.raises(ValueError):four_model_comparison(pd.DataFrame(rows))


def test_bug_finite_inputs_must_not_produce_nonfinite_losses():
    with pytest.raises(ValueError):variance_losses(np.array([1e300]),np.array([1e-300]))


def test_bug_wealth_overflow_must_be_rejected():
    with pytest.raises(ValueError):risk.cumulative_wealth(pd.Series([1e200,1e200]))


def test_bug_constant_correlation_must_be_rejected():
    with pytest.raises(ValueError):risk.covariance_correlation(pd.DataFrame({'A':[.1]*100,'B':np.arange(100)/1000}))


def test_bug_duplicate_csv_header_must_be_rejected(tmp_path,prices):
    path=tmp_path/'prices.csv'
    p=pd.concat([prices,prices.SPY.rename('SPY')],axis=1)
    p.to_csv(path)
    with pytest.raises(ValueError):obtain_prices(tmp_path/'experiment',path,'Audit synthetic duplicate header, adjusted CSV')


def test_bug_changed_baseline_predictions_need_independent_integrity_check(tmp_path,returns):
    folder=tmp_path/'reports';folder.mkdir()
    for name in ['volatility_experiment.json','volatility_forecasts.csv']:
        shutil.copy(ROOT/'reports'/name,folder/name)
    data=pd.read_csv(folder/'volatility_forecasts.csv',float_precision='round_trip')
    data.loc[data.model=='GARCH11','predicted_variance']*=2
    data.to_csv(folder/'volatility_forecasts.csv',index=False)
    provenance=json.loads((ROOT/'reports/volatility_experiment.json').read_text())
    with pytest.raises(ValueError):load_baselines(tmp_path,returns,provenance)


@pytest.mark.parametrize('scale',[1e-8,1e2])
def test_representable_low_high_variance_scale(scale):
    r=pd.Series(np.tile([scale,-min(scale,.5)],150))
    assert np.isfinite(historical_variance(r)) and historical_variance(r)>0
    assert np.isfinite(ewma_variance(r)) and ewma_variance(r)>0


def test_underflow_is_explicitly_rejected():
    r=pd.Series(np.repeat(1e-200,300))
    with pytest.raises(ValueError,match='positive'):historical_variance(r)


def test_existing_freeze_detects_changed_baseline_bytes(tmp_path,returns):
    # Qualify the preceding loader-only weakness: full M3 reruns have a second gate.
    from portfolio_risk.ml_forecasting import freeze_selection
    saved=json.loads((ROOT/'reports/ml_frozen_configuration.json').read_text())
    path=tmp_path/'frozen.json';path.write_text(json.dumps(saved))
    spec=saved['specification'].copy();spec['baseline_sha256']='different'
    with pytest.raises(ValueError,match='Frozen'):freeze_selection(path,spec)


def test_independent_training_matrix_and_features(returns):
    r=returns.SPY;origin=pd.Timestamp('2020-12-31');t=r.index.get_loc(origin)
    known=r.iloc[:t+1].to_numpy()
    state=float(np.dot(known[:252],known[:252])/252)
    rows=[]
    for s in range(251,t+1):
        if s>251:state=.94*state+.06*known[s]*known[s]
        row=[sum(float(v)**2 for v in known[s-w+1:s+1])/w for w in [5,21,63,252]]
        row.extend([abs(known[s]),known[s]**2,state,sum(float(v)**2 for v in known[s-20:s+1] if v<0)/21])
        rows.append(row)
    production=make_features(r)
    np.testing.assert_allclose(production.iloc[251:t+1].to_numpy(),rows,rtol=1e-12,atol=1e-15)
    x,y,_=eligible_training(production,make_labels(r),origin)
    ref_y=[sum(float(v)**2 for v in known[s+1:s+22])/21 for s in range(251,t-21+1)]
    np.testing.assert_allclose(y,ref_y,rtol=1e-12)
    np.testing.assert_allclose(x.to_numpy(),np.array(rows)[:len(ref_y)],rtol=1e-12,atol=1e-15)


def test_reference_loss_tail_mass_and_gain_sign():
    losses=np.array([0,.1,.2,.2,.2,.5])
    var,es=risk.historical_var_es(pd.Series(-losses),.5)
    assert var==pytest.approx(.2)
    assert es==pytest.approx(.3)
    var,es=risk.historical_var_es(pd.Series([.01,.02]),.95)
    assert var==pytest.approx(-.01) and es==pytest.approx(-.01)
