"""Additional regressions for F01-F06 and the specified arithmetic-mean model."""
from pathlib import Path
import hashlib,json,shutil
import numpy as np
import pandas as pd
import pytest
from portfolio_risk import risk
from portfolio_risk.forecast_evaluation import compare_models,variance_losses
from portfolio_risk.ml_statistics import four_model_comparison
from portfolio_risk.ml_forecasting import fit_at_origin,CANDIDATES,TARGET_SCALE,MODEL_NAME
from portfolio_risk.ml_features import make_features,make_labels
from portfolio_risk.publication import staged_run,publish_run,verify_run
import portfolio_risk.publication as publication


@pytest.mark.parametrize('corruption',['missing_date','wrong_start','wrong_end','wrong_period','overlap','duplicate','missing_model','negative','infinity'])
def test_strict_forecast_panel(corruption):
    from portfolio_risk.forecasting import evaluation_blocks
    from portfolio_risk.panel_validation import market_sessions
    b=evaluation_blocks(market_sessions()).iloc[0]
    frame=pd.DataFrame([dict(period=b.period,etf='SPY',forecast_date=b.forecast_date,target_start_date=b.target_start_date,
                             horizon_end_date=b.horizon_end_date,model=m,predicted_variance=.0001,realised_variance=.0002)
                        for m in ['Historical252','EWMA094','GARCH11',MODEL_NAME]])
    assert len(four_model_comparison(frame))==4
    if corruption=='missing_date':frame['forecast_date']=pd.NaT
    elif corruption=='wrong_start':frame.loc[0,'target_start_date']=pd.Timestamp('2018-01-03')
    elif corruption=='wrong_end':frame['horizon_end_date']=pd.Timestamp('2018-02-01')
    elif corruption=='wrong_period':frame['period']='test'
    elif corruption=='overlap':
        extra=frame.copy();extra.forecast_date=pd.Timestamp('2018-01-02');frame=pd.concat([frame,extra])
    elif corruption=='duplicate':frame=pd.concat([frame,frame.iloc[:1]])
    elif corruption=='missing_model':frame=frame.iloc[:3]
    elif corruption=='negative':frame.loc[0,'predicted_variance']=-.001
    else:frame.loc[0,'realised_variance']=np.inf
    with pytest.raises(ValueError):four_model_comparison(frame)


@pytest.mark.parametrize('function,sample',[(risk.annualised_return,pd.Series([1e300,1e300])),
                                          (risk.cumulative_wealth,pd.Series([1e200,1e200])),
                                          (risk.drawdown,pd.Series([1e200,1e200])),
                                          (risk.cumulative_wealth,pd.Series([-.99999999]*1000))])
def test_numerical_errors_fail_safely(function,sample):
    with pytest.raises(ValueError):function(sample)


def test_numerical_losses_underflow_and_overflow():
    for y,f in [(1e300,1e-300),(1e-300,2e-300)]:
        with pytest.raises(ValueError):variance_losses(np.array([y]),np.array([f]))


def test_genuine_constant_and_valid_tiny_correlation():
    with pytest.raises(ValueError):risk.covariance_correlation(pd.DataFrame({'A':[.1]*100,'B':np.arange(100)/1000}))
    cov,corr=risk.covariance_correlation(pd.DataFrame({'A':[-1e-10,1e-10,0.], 'B':[-2e-10,2e-10,0.]}))
    assert np.isfinite(cov).all().all() and np.isfinite(corr).all().all()
    np.testing.assert_allclose(cov,cov.T);np.testing.assert_allclose(corr,corr.T)


def test_squared_error_objective_population_mean():
    values=np.array([.0001,.0009]);arithmetic=values.mean();geometric=np.exp(np.log(values).mean())
    loss=lambda prediction:np.mean((prediction-values)**2)
    assert arithmetic==pytest.approx(.0005) and geometric==pytest.approx(.0003)
    assert loss(arithmetic)<loss(geometric)
    assert np.sum(arithmetic-values)==pytest.approx(0,abs=1e-18)
    assert TARGET_SCALE==10000
    assert all(p['objective']=='reg:squarederror' for p in CANDIDATES.values())


def test_scaled_prediction_large_positive_is_not_log_transformed(monkeypatch):
    import portfolio_risk.ml_forecasting as ml
    r=pd.Series(np.repeat(.01,1000),index=pd.bdate_range('2010-01-01',periods=1000))
    class Fake:
        def __init__(self,**kwargs):
            assert kwargs['objective']=='reg:squarederror';self.feature_importances_=np.repeat(1/8,8)
        def fit(self,x,y):np.testing.assert_allclose(y,1.)
        def predict(self,x):return [10000.]
        def get_booster(self):return self
        def save_config(self):return '{}'
    monkeypatch.setattr(ml,'XGBRegressor',Fake)
    p,*_=fit_at_origin(make_features(r),make_labels(r),r.index[800],CANDIDATES['depth2'])
    assert p==1.


def prepare_bundle(root,value='old'):
    with staged_run(root,'test') as stage:
        (stage/'reports').mkdir()
        (stage/'reports/a.csv').write_text('x\n'+value+'\n')
        (stage/'reports/b.csv').write_text('x\n'+value+'\n')
        publish_run(root,stage,'test',['reports/a.csv','reports/b.csv'])


def test_generation_failure_preserves_completed_run(tmp_path):
    prepare_bundle(tmp_path)
    pointer=(tmp_path/'reports/runs/test/current.json').read_bytes()
    with pytest.raises(RuntimeError):
        with staged_run(tmp_path,'test') as stage:
            (stage/'reports').mkdir();(stage/'reports/a.csv').write_text('x\nnew\n')
            raise RuntimeError('plotting failure')
    assert (tmp_path/'reports/runs/test/current.json').read_bytes()==pointer
    verify_run(tmp_path,'test')
    assert (tmp_path/'reports/a.csv').read_text()=='x\nold\n'


@pytest.mark.parametrize('failure',[OSError,KeyboardInterrupt])
def test_interrupted_publication_rolls_back(tmp_path,monkeypatch,failure):
    prepare_bundle(tmp_path)
    pointer=(tmp_path/'reports/runs/test/current.json').read_bytes()
    original=publication.replace_projection;count=0
    def broken(source,target):
        nonlocal count
        count+=1
        if count==2:raise failure('interrupted publication')
        original(source,target)
    monkeypatch.setattr(publication,'replace_projection',broken)
    with pytest.raises(failure):prepare_bundle(tmp_path,'new')
    assert (tmp_path/'reports/runs/test/current.json').read_bytes()==pointer
    verify_run(tmp_path,'test')
    assert (tmp_path/'reports/a.csv').read_text()=='x\nold\n'


def test_corrupted_projection_is_not_a_completed_bundle(tmp_path):
    prepare_bundle(tmp_path)
    (tmp_path/'reports/a.csv').write_text('x\ntampered\n')
    with pytest.raises(ValueError,match='checksum'):verify_run(tmp_path,'test')
    # Authoritative previous bundle is coherent even if a projection was edited.
    verify_run(tmp_path,'test',projections=False)


def test_missing_artifact_cannot_be_published(tmp_path):
    with staged_run(tmp_path,'test') as stage:
        with pytest.raises(ValueError):publish_run(tmp_path,stage,'test',['reports/missing.csv'])
    assert not (tmp_path/'reports/runs/test/current.json').exists()


def test_original_archive_integrity():
    root=Path(__file__).resolve().parents[1]/'research_archive/log_target_v1_2026-10-30'
    manifest=json.loads((root/'archive_manifest.json').read_text())
    for name,digest in manifest['sha256'].items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name


def test_actual_m1_plot_failure_preserves_previous_bundle(tmp_path,monkeypatch):
    import sys
    import portfolio_risk.__main__ as cli
    import portfolio_risk.plots as plots
    archive=Path(__file__).resolve().parents[1]/'research_archive/log_target_v1_2026-10-30'
    shutil.copytree(archive/'data/raw',tmp_path/'data/raw')
    required=['data/processed/'+p.name for p in (archive/'data/processed').glob('*.csv')]
    required += ['reports/'+n for n in ['risk_summary.csv','annualised_covariance.csv','correlation.csv']]
    required += ['reports/figures/'+p.name for p in (archive/'reports/figures').glob('0[1-5]*.png')]
    with staged_run(tmp_path,'milestone1') as stage:
        for name in required:
            (stage/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(archive/name,stage/name)
        publish_run(tmp_path,stage,'milestone1',required)
    before=(tmp_path/'reports/runs/milestone1/current.json').read_bytes()
    def broken(*args):raise RuntimeError('Injected chart failure')
    monkeypatch.setattr(plots,'make_figures',broken)
    monkeypatch.setattr(sys,'argv',['portfolio_risk','analyse','--root',str(tmp_path)])
    with pytest.raises(SystemExit) as exc:cli.main()
    assert exc.value.code==1
    assert (tmp_path/'reports/runs/milestone1/current.json').read_bytes()==before
    verify_run(tmp_path,'milestone1')


def test_baseline_forecast_digest_rejects_actual_edit(tmp_path):
    from portfolio_risk.ml_forecasting import load_baselines
    from portfolio_risk.panel_validation import market_sessions
    from portfolio_risk.forecasting import evaluation_blocks,ETFS
    dates=market_sessions();returns=pd.DataFrame(.01,index=dates,columns=ETFS)
    rows=[]
    for b in evaluation_blocks(dates).itertuples(index=False):
        for etf in ETFS:
            for model in ['Historical252','EWMA094','GARCH11']:
                rows.append(dict(period=b.period,forecast_date=b.forecast_date,target_start_date=b.target_start_date,
                                 horizon_end_date=b.horizon_end_date,etf=etf,model=model,
                                 predicted_variance=.0001,realised_variance=float(np.mean(returns[etf].iloc[b.first:b.stop].to_numpy()**2))))
    provenance=dict(raw_prices_sha256='raw',returns_sha256='returns')
    def regenerate():
        with staged_run(tmp_path,'milestone2') as stage:
            (stage/'reports').mkdir()
            pd.DataFrame(rows).to_csv(stage/'reports/volatility_forecasts.csv',index=False)
            (stage/'reports/volatility_experiment.json').write_text(json.dumps(provenance))
            publish_run(tmp_path,stage,'milestone2',['reports/volatility_forecasts.csv','reports/volatility_experiment.json'],
                        ('reports/volatility_experiment.json',))
    regenerate();load_baselines(tmp_path,returns,provenance)
    path=tmp_path/'reports/volatility_forecasts.csv'
    frame=pd.read_csv(path,float_precision='round_trip');frame.loc[0,'predicted_variance']*=2;frame.to_csv(path,index=False)
    with pytest.raises(ValueError,match='checksum'):load_baselines(tmp_path,returns,provenance)
    regenerate();load_baselines(tmp_path,returns,provenance)


@pytest.mark.parametrize('fn,sample',[(risk.annualised_volatility,pd.Series([1e300,1e299])),
                                     (risk.annualised_return,pd.Series([-.99999999]*1000)),
                                     (lambda r:risk.historical_var_es(r,.5),pd.Series([1e308]*100))])
def test_other_risk_outputs_remain_finite_or_fail(fn,sample):
    with pytest.raises(ValueError):fn(sample)
