from dataclasses import replace
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
from portfolio_risk.panel_validation import market_sessions
from portfolio_risk.forecasting import evaluation_blocks
from portfolio_risk.portfolio_math import ASSETS,MODELS,STRATEGY_MODELS
from portfolio_risk.portfolio_inputs import (EXANTE_COLUMNS,make_origin_inputs,read_exante_forecasts,
                                            validate_exante_forecasts,load_origin_inputs)
from portfolio_risk.portfolio_allocation import allocations_at_origin,analyse_allocations,freeze_protocol


@pytest.fixture
def synthetic_inputs():
    dates=market_sessions()[1:]
    rng=np.random.default_rng(777)
    returns=pd.DataFrame(rng.normal(0,.01,(len(dates),4)),index=dates,columns=ASSETS)
    rows=[]
    vectors=np.array([[1,.6,.8,1.7],[1.4,.5,1,1.5],[1.1,.4,.9,1.9],[1.3,.7,.6,1.6]])*1e-4
    for b in evaluation_blocks(dates).itertuples(index=False):
        for j,model in enumerate(MODELS):
            for i,etf in enumerate(ASSETS):
                rows.append(dict(period=b.period,forecast_date=b.forecast_date,target_start_date=b.target_start_date,
                                 horizon_end_date=b.horizon_end_date,etf=etf,model=model,predicted_variance=vectors[j,i]))
    return returns,pd.DataFrame(rows).loc[:,list(EXANTE_COLUMNS)]


def test_exante_boundary_never_parses_realised_outcomes(synthetic_inputs):
    _,frame=synthetic_inputs
    source=frame.copy();source['realised_variance']='UNREAD FUTURE TARGET'
    parsed=read_exante_forecasts(source.to_csv(index=False).encode())
    assert list(parsed.columns)==list(EXANTE_COLUMNS)
    assert 'realised_variance' not in parsed
    pd.testing.assert_frame_equal(parsed,frame,check_dtype=False)


@pytest.mark.parametrize('position',[0,36])
def test_correct_origin_packet_and_future_perturbation(synthetic_inputs,position):
    returns,forecasts=synthetic_inputs
    first=make_origin_inputs(returns,forecasts)[position]
    altered=returns.copy();altered.loc[altered.index>first.forecast_date]*=5
    second=make_origin_inputs(altered,forecasts)[position]
    pd.testing.assert_frame_equal(first.historical_returns,second.historical_returns)
    original=allocations_at_origin(first);changed=allocations_at_origin(second)
    for strategy in original['weights']:
        np.testing.assert_allclose(original['weights'][strategy],changed['weights'][strategy],atol=0,rtol=0)
    assert first.historical_returns.index[-1]==first.forecast_date
    assert len(first.historical_returns)==252
    assert set(first.forecast_variances.index)==set(MODELS)


def test_all_models_use_identical_correlation(synthetic_inputs):
    returns,f=synthetic_inputs;packet=make_origin_inputs(returns,f)[0];result=allocations_at_origin(packet)
    common=result['shrunk_correlation'].to_numpy()
    for model,sigma in result['covariances'].items():
        sd=np.sqrt(packet.forecast_variances.loc[model].to_numpy())
        np.testing.assert_allclose(sigma.to_numpy()/np.outer(sd,sd),common,rtol=1e-12)
        np.testing.assert_allclose(np.diag(sigma),packet.forecast_variances.loc[model],rtol=1e-12)


@pytest.mark.parametrize('damage',['missing','duplicate','nan','negative','wrong_model','wrong_horizon','wrong_etf'])
def test_invalid_or_incomplete_forecasts_rejected(synthetic_inputs,damage):
    returns,frame=synthetic_inputs;frame=frame.copy()
    if damage=='missing':frame=frame.iloc[1:]
    elif damage=='duplicate':frame=pd.concat([frame,frame.iloc[:1]])
    elif damage=='nan':frame.loc[0,'predicted_variance']=np.nan
    elif damage=='negative':frame.loc[0,'predicted_variance']=-.1
    elif damage=='wrong_model':frame.loc[0,'model']='XGBoost'
    elif damage=='wrong_horizon':frame.loc[0,'horizon_end_date']=pd.Timestamp('2018-02-01')
    else:frame.loc[0,'etf']='IWM'
    with pytest.raises(ValueError):validate_exante_forecasts(frame,returns.index)


def test_packet_rejects_future_history_or_wrong_horizon(synthetic_inputs):
    returns,f=synthetic_inputs;packet=make_origin_inputs(returns,f)[0]
    with pytest.raises(ValueError):allocations_at_origin(replace(packet,forecast_date=packet.historical_returns.index[-2]))
    with pytest.raises(ValueError):allocations_at_origin(replace(packet,horizon_end_date=pd.Timestamp('2018-02-01')))


def test_allocation_tables_and_target_changes(synthetic_inputs):
    returns,f=synthetic_inputs;packets=make_origin_inputs(returns,f)[:2]
    tables=analyse_allocations(packets)
    assert len(tables['target_weights'])==2*6*4
    assert len(tables['predicted_risk'])==2*6*4
    assert len(tables['risk_contributions'])==2*6*4*4
    weights=tables['target_weights']
    for _,g in weights.groupby(['forecast_date','strategy']):assert g.weight.sum()==pytest.approx(1)
    assert weights[weights.forecast_date==packets[0].forecast_date].target_weight_change.isna().all()
    assert weights[weights.forecast_date==packets[1].forecast_date].target_weight_change.notna().all()
    d=tables['optimisation_diagnostics']
    assert d.success.all() and (d.excess_over_best_comparison<=1e-11).all()
    diag=tables['matrix_diagnostics']
    assert diag.groupby('forecast_date').correlation_sha256.nunique().eq(1).all()
    assert not any('realised' in name for table in tables.values() for name in table.columns)


def test_frozen_portfolio_protocol_is_retained_and_immutable(tmp_path):
    first,digest=freeze_protocol(tmp_path,{'dataset':'same'})
    original=first.read_bytes()
    assert freeze_protocol(tmp_path,{'dataset':'same'})[1]==digest
    assert first.read_bytes()==original
    with pytest.raises(ValueError,match='Frozen'):freeze_protocol(tmp_path,{'dataset':'different'})


def test_loader_rejects_unverified_result_files(tmp_path):
    with pytest.raises(ValueError,match='completed'):load_origin_inputs(tmp_path)


def test_frozen_configuration_timestamp_tampering_is_rejected(tmp_path):
    import json
    path,_=freeze_protocol(tmp_path,{'dataset':'same'})
    document=json.loads(path.read_text());document['frozen_at_utc']='altered'
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError,match='checksum'):freeze_protocol(tmp_path,{'dataset':'same'})


@pytest.mark.parametrize('failure',['plot','interrupt','projection'])
def test_m4_publication_failure_preserves_completed_run(tmp_path,monkeypatch,synthetic_inputs,failure):
    import hashlib
    from PIL import Image
    from portfolio_risk import portfolio_allocation as allocation,portfolio_plots,publication
    returns,forecasts=synthetic_inputs
    packets=make_origin_inputs(returns,forecasts)[:2]
    monkeypatch.setattr(allocation,'load_origin_inputs',lambda root:(packets,{'fixture':'synthetic'}))
    original_analysis=allocation.analyse_allocations
    def check_freeze_before_calculation(inputs):
        frozen=tmp_path/'reports/decisions/m4_portfolio_configuration.json'
        assert frozen.is_file()
        assert frozen.with_suffix('.sha256').read_text().strip()==publication.sha256(frozen)
        return original_analysis(inputs)
    monkeypatch.setattr(allocation,'analyse_allocations',check_freeze_before_calculation)
    def fixture_figures(tables,folder):
        folder.mkdir(parents=True,exist_ok=True)
        for name in ['14_m4_garch_target_weights.png','15_m4_xgboost_target_weights.png',
                     '16_m4_predicted_portfolio_volatility.png','17_m4_allocation_summary.png']:
            Image.new('RGB',(2,2)).save(folder/name)
    monkeypatch.setattr(portfolio_plots,'portfolio_figures',fixture_figures)
    allocation.run_portfolios(tmp_path)
    bundle,record=publication.verify_run(tmp_path,'milestone4')
    assert len(record['artifacts'])==15
    snapshot={str(p.relative_to(tmp_path)):hashlib.sha256(p.read_bytes()).hexdigest()
              for p in tmp_path.rglob('*') if p.is_file()}
    if failure in ['plot','interrupt']:
        error=RuntimeError if failure=='plot' else KeyboardInterrupt
        def broken_plot(*args):raise error('injected plotting interruption')
        monkeypatch.setattr(portfolio_plots,'portfolio_figures',broken_plot)
    else:
        error=OSError
        real_replace=publication.replace_projection
        calls=[]
        def broken_projection(source,target):
            calls.append(target)
            if len(calls)==2:raise OSError('injected publication failure')
            real_replace(source,target)
        monkeypatch.setattr(publication,'replace_projection',broken_projection)
    with pytest.raises(error):allocation.run_portfolios(tmp_path)
    assert publication.verify_run(tmp_path,'milestone4')[0]==bundle
    for relative,digest in snapshot.items():
        assert hashlib.sha256((tmp_path/relative).read_bytes()).hexdigest()==digest
    assert not list((tmp_path/'reports/runs/milestone4').glob('.staging-*'))


def test_allocate_cli_dispatch_does_not_download_or_retrain(tmp_path,monkeypatch):
    import sys
    from portfolio_risk import __main__ as cli,portfolio_allocation
    called=[]
    monkeypatch.setattr(portfolio_allocation,'run_portfolios',lambda root:called.append(root))
    def forbidden(*args,**kwargs):raise AssertionError('Unexpected upstream data operation')
    monkeypatch.setattr(cli,'obtain_prices',forbidden)
    monkeypatch.setattr(cli,'load_verified_prices',forbidden)
    monkeypatch.setattr(sys,'argv',['portfolio_risk','allocate','--root',str(tmp_path)])
    cli.main()
    assert called==[tmp_path]
