"""Continued M6 delivery: fixed definitions, preserved research and safe publication."""
from pathlib import Path
import copy,json
import pandas as pd
import numpy as np
import pytest
from portfolio_risk.publication import sha256,verify_run
from research_extensions.milestone6.specification import PROTOCOL,code_identity
from research_extensions.milestone6.completion import experiment
from research_extensions.milestone6.completion.plots import FIGURES,figures

ROOT=Path(__file__).resolve().parents[1]


def test_exact_scenario_definition_csv_includes_zero_cash():
    f=experiment.scenario_definitions(PROTOCOL)
    assert len(f)==15 and not f.duplicated(['scenario','etf']).any()
    assert list(f.etf[:5])==['SPY','TLT','GLD','VNQ','CASH']
    assert f.shock_return.to_numpy()==pytest.approx([-.2,.05,.03,-.25,0.,-.15,-.2,-.05,-.22,0.,-.25,-.12,-.1,-.3,0.])
    assert f.horizon_sessions.eq(1).all() and f.transactions.eq(0).all()
    assert not any('probability' in c for c in f.columns)

@pytest.mark.parametrize('bad',[np.nan,np.inf,-1.01,'-0.2',True])
def test_definitions_reject_invalid_returns(bad):
    p=copy.deepcopy(PROTOCOL);p['hypothetical_shocks']['S1']['returns']=[bad]*4
    with pytest.raises(ValueError):experiment.scenario_definitions(p)

@pytest.mark.parametrize('case',['order','missing_asset','missing_scenario','length'])
def test_definitions_reject_incomplete_or_misordered_spec(case):
    p=copy.deepcopy(PROTOCOL)
    if case=='order':p['assets']=p['assets'][::-1]
    if case=='missing_asset':p['assets']=p['assets'][:-1]
    if case=='missing_scenario':p['hypothetical_shocks'].pop('S2')
    if case=='length':p['hypothetical_shocks']['S1']['returns'].pop()
    with pytest.raises(ValueError):experiment.scenario_definitions(p)


def test_original_m6_seal_and_all_prior_files_unchanged():
    prior=json.loads((ROOT/'audit/milestone6_completion_prior_artifacts.json').read_text())
    assert len(prior)==610
    for name,digest in prior.items():assert sha256(ROOT/name)==digest,name
    out=ROOT/'research_extensions/milestone6/experiment';b,r=verify_run(out,'milestone6')
    f=json.loads((out/'reports/decisions/m6_stress_configuration.json').read_text())
    assert f['specification']['code']==code_identity()
    assert len(r['artifacts'])==22


def test_all_five_requested_figures_render_from_verified_saved_results(tmp_path):
    from PIL import Image
    b,r=verify_run(ROOT/'research_extensions/milestone6/experiment','milestone6')
    tables={}
    for name in ['crisis_paths','hypothetical_shocks','covariance_stress_risk']:
        f=pd.read_csv(b/f'reports/m6_{name}.csv',float_precision='round_trip')
        for c in ['date','reference_close','snapshot_date']:
            if c in f:f[c]=pd.to_datetime(f[c])
        tables[name]=f
    figures(tables,tmp_path)
    assert {p.name for p in tmp_path.glob('*.png')}==set(FIGURES)
    for name in FIGURES:
        with Image.open(tmp_path/name) as img:
            assert min(img.size)>1500
            assert img.info['dpi']==pytest.approx((300,300),abs=.1)
            img.verify()


def fixture_pipeline(monkeypatch,tmp_path):
    project=tmp_path/'project';bundle=project/'old';folder=bundle/'reports';folder.mkdir(parents=True)
    config=project/'original.json';config.write_text('{"frozen":"original"}\n');(bundle/'completion.json').write_text('{"completed":true}\n')
    tables={name:pd.DataFrame({'value':[1.,2.]}) for name in ['historical_crisis_performance','hypothetical_shocks','covariance_stress_risk']}
    record={'artifacts':{}}
    for name,frame in tables.items():
        relative=f'reports/m6_{name}.csv';frame.to_csv(bundle/relative,index=False);record['artifacts'][relative]=sha256(bundle/relative)
    monkeypatch.setattr(experiment,'verified_inputs',lambda root:({},dict(verified='fixture'),bundle,record,config))
    def analyse(inputs):
        assert (tmp_path/'out/reports/decisions/m6_completion_configuration.json').is_file()
        return {k:v.copy() for k,v in tables.items()}
    monkeypatch.setattr(experiment,'analyse',analyse)
    def fake_figures(tables,folder):
        from PIL import Image
        folder.mkdir(parents=True)
        for name in FIGURES:Image.new('RGB',(8,8),'white').save(folder/name)
    monkeypatch.setattr(experiment,'figures',fake_figures)
    return project,tmp_path/'out',tables


def test_new_delivery_publishes_with_frozen_research_and_complete_inventory(monkeypatch,tmp_path):
    project,out,tables=fixture_pipeline(monkeypatch,tmp_path);experiment.run(project,out)
    b,r=verify_run(out,experiment.PIPELINE)
    assert len(r['artifacts'])==13  # Three fixture tables, definitions, four JSONs, five figures.
    assert len(pd.read_csv(b/'reports/m6_hypothetical_scenario_definitions.csv'))==15
    manifest=json.loads((b/'reports/m6_stress_completion_experiment.json').read_text())
    assert manifest['original_numerical_artifacts_byte_identical']==3
    assert manifest['forecast_models_refitted']==manifest['portfolios_optimised']==manifest['backtests_rerun']==0
    c=json.loads((b/'reports/m6_completion_configuration.json').read_text())
    assert c['frozen_at_utc']<manifest['analysis_started_at_utc']<manifest['completed_at_utc']


def test_numerical_drift_aborts_publication(monkeypatch,tmp_path):
    project,out,tables=fixture_pipeline(monkeypatch,tmp_path)
    tables['hypothetical_shocks'].iloc[0,0]=1.1
    with pytest.raises(ValueError,match='preserve original M6 numerical results'):experiment.run(project,out)
    assert not (out/'reports/runs/milestone6_complete/current.json').exists()

@pytest.mark.parametrize('failure',['plot','interrupt','projection'])
def test_completed_bundle_rollback_on_failure(monkeypatch,tmp_path,failure):
    project,out,tables=fixture_pipeline(monkeypatch,tmp_path);experiment.run(project,out)
    protected={p.relative_to(out):p.read_bytes() for p in out.rglob('*') if p.is_file()}
    if failure in ['plot','interrupt']:
        def fail(*a):raise OSError('injected plot failure') if failure=='plot' else KeyboardInterrupt()
        monkeypatch.setattr(experiment,'figures',fail)
    else:
        import portfolio_risk.publication as pub
        replace=pub.replace_projection;used=False
        def fail_once(source,target):
            nonlocal used
            if target.name=='m6_stress_provenance.json' and not used:
                used=True;raise OSError('injected publication failure')
            return replace(source,target)
        monkeypatch.setattr(pub,'replace_projection',fail_once)
    with pytest.raises((OSError,KeyboardInterrupt)):experiment.run(project,out)
    for name,value in protected.items():assert (out/name).read_bytes()==value,name
    verify_run(out,experiment.PIPELINE)

@pytest.mark.parametrize('folder',['src','data','reports','research_archive','research_extensions/xgboost_v3','research_extensions/milestone6/experiment'])
def test_prevent_output_writes_inside_old_research(folder):
    with pytest.raises(ValueError):experiment.run(ROOT,ROOT/folder/'blocked')
