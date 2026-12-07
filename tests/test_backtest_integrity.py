"""Frozen settings, canonical inputs, CLI isolation and interrupted M5 publication."""
from pathlib import Path
import hashlib,json,shutil,sys
import pandas as pd
import pytest
from PIL import Image
from portfolio_risk import backtesting,backtest_plots,publication
from portfolio_risk.backtest_inputs import load_backtest_inputs


def test_frozen_backtest_inputs_and_source_are_immutable(tmp_path,monkeypatch):
    monkeypatch.setattr(backtesting,'source_identity',lambda:{'source':'same'})
    p,digest=backtesting.freeze_backtest(tmp_path,{'inputs':'same'})
    content=p.read_bytes()
    assert backtesting.freeze_backtest(tmp_path,{'inputs':'same'})[1]==digest and p.read_bytes()==content
    with pytest.raises(ValueError,match='binding'):backtesting.freeze_backtest(tmp_path,{'inputs':'changed'})
    monkeypatch.setattr(backtesting,'source_identity',lambda:{'source':'changed'})
    with pytest.raises(ValueError,match='Source'):backtesting.freeze_backtest(tmp_path,{'inputs':'same'})


def test_backtest_timestamp_tampering_is_detected(tmp_path):
    p,_=backtesting.freeze_backtest(tmp_path,{'inputs':'same'})
    d=json.loads(p.read_text());d['frozen_at_utc']='altered';p.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='checksum'):backtesting.freeze_backtest(tmp_path,{'inputs':'same'})


@pytest.fixture(scope='module')
def verified_root(tmp_path_factory):
    root=Path(__file__).resolve().parents[1];destination=tmp_path_factory.mktemp('m5-canonical-inputs')
    for pipeline in ['milestone1','milestone2','milestone3_v2','milestone4']:
        bundle,record=publication.verify_run(root,pipeline)
        for relative in record['artifacts']:
            target=destination/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(bundle/relative,target)
        target=destination/bundle.relative_to(root);target.parent.mkdir(parents=True,exist_ok=True);shutil.copytree(bundle,target)
        shutil.copy2(bundle.parent/'current.json',target.parent/'current.json')
    for relative in ['data/raw/etf_prices.csv','data/raw/etf_prices.metadata.json',
                     'reports/decisions/m4_portfolio_configuration.json','reports/decisions/m4_portfolio_configuration.sha256']:
        target=destination/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/relative,target)
    return destination


def test_canonical_loader_reads_unchanged_weights_without_optimisation(verified_root,monkeypatch):
    from portfolio_risk import portfolio_allocation
    def forbidden(*args):raise AssertionError('Backtest must not construct target weights')
    monkeypatch.setattr(portfolio_allocation,'allocations_at_origin',forbidden)
    returns,targets,predicted,info=load_backtest_inputs(verified_root)
    assert len(returns)==4210 and len(targets)==2496 and len(predicted)==2496
    assert info['target_weights_sha256']==publication.sha256(verified_root/'reports/m4_target_weights.csv')


@pytest.mark.parametrize('damage',['projection','canonical','freeze','raw'])
def test_actual_input_tampering_is_rejected(verified_root,damage):
    if damage=='projection':p=verified_root/'reports/m4_target_weights.csv'
    elif damage=='canonical':p=publication.verify_run(verified_root,'milestone4')[0]/'reports/m4_target_weights.csv'
    elif damage=='freeze':p=verified_root/'reports/decisions/m4_portfolio_configuration.json'
    else:p=verified_root/'data/raw/etf_prices.csv'
    original=p.read_bytes()
    try:
        p.write_bytes(original+b'\n')
        with pytest.raises(ValueError):load_backtest_inputs(verified_root)
    finally:p.write_bytes(original)


def test_loose_unverified_targets_are_rejected(tmp_path):
    folder=tmp_path/'reports';folder.mkdir();(folder/'m4_target_weights.csv').write_text('weight\n.25\n')
    with pytest.raises(ValueError,match='completed'):load_backtest_inputs(tmp_path)


@pytest.mark.parametrize('failure',['plot','interrupt','projection'])
def test_freeze_precedes_accounting_and_failures_preserve_completed_backtest(tmp_path,monkeypatch,failure):
    targets=pd.DataFrame({'forecast_date':pd.to_datetime(['2017-12-29'])})
    monkeypatch.setattr(backtesting,'load_backtest_inputs',lambda root:(None,targets,None,{'fixture':'synthetic'}))
    def synthetic_analysis(*args):
        frozen=tmp_path/'reports/decisions/m5_backtest_configuration.json'
        assert frozen.is_file() and publication.sha256(frozen)==frozen.with_suffix('.sha256').read_text().strip()
        names=['daily_accounting','holdings','trades','period_paths','performance_summary','paired_comparisons',
               'volatility_uncertainty','bootstrap_draws','forecast_risk_diagnostics','forecast_risk_summary','holding_intervals']
        tables={name:pd.DataFrame({'x':[1]}) for name in names}
        tables['daily_accounting']=pd.DataFrame({'date':pd.to_datetime(['2018-01-02','2018-01-03'])})
        return tables
    monkeypatch.setattr(backtesting,'analyse_backtest',synthetic_analysis)
    def figures(tables,folder):
        folder.mkdir(parents=True,exist_ok=True)
        for name in backtesting.FIGURES:Image.new('RGB',(2,2)).save(folder/name)
    monkeypatch.setattr(backtest_plots,'backtest_figures',figures)
    backtesting.run_backtest(tmp_path);bundle,record=publication.verify_run(tmp_path,'milestone5')
    assert len(record['artifacts'])==19
    snapshot={str(p.relative_to(tmp_path)):publication.sha256(p) for p in tmp_path.rglob('*') if p.is_file()}
    if failure in ['plot','interrupt']:
        error=RuntimeError if failure=='plot' else KeyboardInterrupt
        def broken_plot(*args):raise error('Injected plotting failure')
        monkeypatch.setattr(backtest_plots,'backtest_figures',broken_plot)
    else:
        error=OSError;original=publication.replace_projection;calls=[]
        def broken_projection(source,target):
            calls.append(target)
            if len(calls)==2:raise OSError('Injected publication failure')
            original(source,target)
        monkeypatch.setattr(publication,'replace_projection',broken_projection)
    with pytest.raises(error):backtesting.run_backtest(tmp_path)
    assert publication.verify_run(tmp_path,'milestone5')[0]==bundle
    assert all(publication.sha256(tmp_path/name)==digest for name,digest in snapshot.items())
    assert not list((tmp_path/'reports/runs/milestone5').glob('.staging-*'))


def test_cli_backtest_never_downloads_or_regenerates_weights(tmp_path,monkeypatch):
    from portfolio_risk import __main__ as cli
    calls=[]
    monkeypatch.setattr(backtesting,'run_backtest',lambda root:calls.append(root))
    def forbidden(*args,**kwargs):raise AssertionError('Unexpected download or old analysis')
    monkeypatch.setattr(cli,'obtain_prices',forbidden);monkeypatch.setattr(cli,'load_verified_prices',forbidden)
    monkeypatch.setattr(sys,'argv',['portfolio_risk','backtest','--root',str(tmp_path)])
    cli.main();assert calls==[tmp_path]
    monkeypatch.setattr(sys,'argv',['portfolio_risk','backtest','--tickers','SPY'])
    with pytest.raises(SystemExit) as exc:cli.main()
    assert exc.value.code==1
