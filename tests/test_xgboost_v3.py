"""Isolated V3 candidate, chronology, scaling, integrity and once-only workflow tests."""
from pathlib import Path
import copy,json
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from portfolio_risk.panel_validation import market_sessions
from portfolio_risk.ml_features import FEATURES
from portfolio_risk.publication import verify_run,sha256,source_identity
from research_extensions.xgboost_v3 import specification as spec,model,evaluation,experiment
from research_extensions.xgboost_v3.inputs import phase_schedule,validate_complete,FORECAST_COLUMNS,load_inputs


@pytest.mark.parametrize('name,expected',[
 ('A',(2,100,.05,20,1.,1.)),('B',(3,100,.05,20,1.,1.)),
 ('C',(2,250,.03,20,1.,1.)),('D',(3,250,.03,20,1.,1.)),
 ('E',(2,150,.05,10,1.,1.)),('F',(3,150,.05,10,1.,1.)),
 ('G',(2,200,.05,20,.8,.8)),('H',(3,200,.05,20,.8,.8))])
def test_exact_eight_candidates(name,expected):
    assert list(spec.CANDIDATES)==list('ABCDEFGH')
    p=spec.CANDIDATES[name]
    assert tuple(p[k] for k in ['max_depth','n_estimators','learning_rate','min_child_weight','subsample','colsample_bytree'])==expected
    assert p['objective']=='reg:squarederror' and p['reg_lambda']==10 and p['reg_alpha']==.1
    assert p['tree_method']=='hist' and p['device']=='cpu' and p['random_state']==42 and p['n_jobs']==1
    assert 'early_stopping_rounds' not in p and 'eval_set' not in p


@pytest.fixture
def synthetic():
    dates=market_sessions()[1:];rng=np.random.default_rng(932)
    r=pd.DataFrame(rng.normal(0,.01,(len(dates),4)),index=dates,columns=spec.ASSETS)
    blocks=phase_schedule(dates);rows=[]
    for b in blocks.itertuples(index=False):
        for etf in spec.ASSETS:
            rv=float(np.mean(r[etf].iloc[b.first:b.stop].to_numpy()**2))
            for m in spec.BENCHMARKS:rows.append(dict(period=b.period,phase=b.phase,etf=etf,forecast_date=b.forecast_date,
                target_start_date=b.target_start_date,horizon_end_date=b.horizon_end_date,model=m,predicted_variance=.0001,realised_variance=rv))
    return r,pd.DataFrame(rows),blocks


def test_chronological_24_12_split_preserves_whole_blocks(synthetic):
    r,_,b=synthetic
    assert b.groupby('phase',sort=False).size().to_dict()=={'development':24,'confirmation':12,'test':68}
    assert (b.stop-b['first']).eq(21).all()
    assert b[b.phase=='development'].horizon_end_date.max()==pd.Timestamp('2020-01-02')
    assert b[b.phase=='confirmation'].target_start_date.min()==pd.Timestamp('2020-01-03')
    used=set()
    for block in b.itertuples(index=False):
        indices=set(range(block.first,block.stop));assert not indices&used;used|=indices
        assert r.index[block.first-1]==block.forecast_date


@pytest.mark.parametrize('candidate',['A','G'])
def test_prefix_maturity_and_actual_predictions_ignore_future(synthetic,candidate):
    r,_,blocks=synthetic;origin=blocks.forecast_date.iloc[0]
    a=model.origin_training(r.SPY,origin)
    changed=r.SPY.copy();changed.loc[changed.index>origin]=np.inf
    b=model.origin_training(changed,origin)
    pd.testing.assert_frame_equal(a[0],b[0]);pd.testing.assert_series_equal(a[1],b[1]);pd.testing.assert_frame_equal(a[2],b[2])
    assert list(a[0].columns)==list(FEATURES) and a[0].index[-1]==r.loc[:origin].index[-22]
    assert a[3]['last_training_label_end']==origin and a[3]['information_end']==origin
    assert a[3]['training_rows']==r.index.get_loc(origin)-271
    known=r.SPY.loc[:origin]
    for date,y in a[1].items():
        p=known.index.get_loc(date);assert y==pytest.approx(np.mean(known.iloc[p+1:p+22].to_numpy()**2))
    assert model.fit_prediction(a,spec.CANDIDATES[candidate])[0]==model.fit_prediction(b,spec.CANDIDATES[candidate])[0]


def test_direct_scaling_standard_objective_and_no_early_stopping(synthetic,monkeypatch):
    r,_,b=synthetic;dataset=model.origin_training(r.SPY,b.forecast_date.iloc[0]);seen=[]
    class Fake:
        def __init__(self,**params):
            assert params['objective']=='reg:squarederror' and 'early_stopping_rounds' not in params
            self.feature_importances_=np.full(8,1/8)
        def fit(self,x,y):seen.append(y.to_numpy())
        def predict(self,x):return [4.]
        def get_booster(self):return self
        def save_config(self):return '{}'
    monkeypatch.setattr(model,'XGBRegressor',Fake)
    assert model.fit_prediction(dataset,spec.CANDIDATES['A'])[0]==.0004
    np.testing.assert_allclose(seen[0],dataset[1].to_numpy()*10000,rtol=0,atol=0)


@pytest.mark.parametrize('bad',[0.,-1.,np.nan,np.inf,-np.inf])
def test_invalid_predictions_are_rejected_without_clipping(synthetic,monkeypatch,bad):
    r,_,b=synthetic
    class Fake:
        def __init__(self,**params):pass
        def fit(self,*args):pass
        def predict(self,*args):return [bad]
    monkeypatch.setattr(model,'XGBRegressor',Fake)
    with pytest.raises(ValueError,match='positive finite'):model.fit_prediction(model.origin_training(r.SPY,b.forecast_date.iloc[0]),spec.CANDIDATES['A'])


def development_records(synthetic):
    r,base,blocks=synthetic;rows=[]
    for row in base[(base.phase=='development')&(base.model=='GARCH11')].to_dict('records'):
        for c in spec.CANDIDATES:rows.append(dict(row,model=spec.MODEL,candidate=c,status='ok',error=''))
    return pd.DataFrame(rows),blocks[blocks.phase=='development']


def test_shared_development_mean_equal_etf_weights_and_ties(synthetic):
    f,b=development_records(synthetic);by,scores=model.candidate_scores(f,b)
    assert len(by)==32 and len(scores)==8
    for c,g in by.groupby('candidate'):assert scores.set_index('candidate').loc[c,'qlike']==pytest.approx(g.qlike.mean())
    assert model.select_shared(scores)=='A'  # same QLIKE, fewer trees, then smaller depth
    scores.loc[scores.candidate.isin(['C','D']),'qlike']=-100
    assert model.select_shared(scores)=='C'
    scores.loc[scores.candidate=='B','qlike']=-101
    assert model.select_shared(scores)=='B'  # loss criterion takes precedence over complexity


def test_alphabetical_final_tie_break(synthetic,monkeypatch):
    f,b=development_records(synthetic);_,scores=model.candidate_scores(f,b)
    candidates=copy.deepcopy(spec.CANDIDATES);candidates['B']['max_depth']=2
    monkeypatch.setattr(model,'CANDIDATES',candidates)
    scores.loc[scores.candidate=='B','max_depth']=2
    assert model.select_shared(scores.sample(frac=1,random_state=31))=='A'


@pytest.mark.parametrize('damage',['confirmation','test','missing','duplicate','target_mismatch'])
def test_selection_rejects_later_or_malformed_panels(synthetic,damage):
    f,b=development_records(synthetic)
    if damage in ['confirmation','test']:f['phase']=damage
    elif damage=='missing':f=f.iloc[1:]
    elif damage=='duplicate':f=pd.concat([f,f.iloc[:1]])
    else:f.loc[0,'realised_variance']*=2
    with pytest.raises(ValueError):model.candidate_scores(f,b)


def test_failed_candidate_keeps_all_dates_and_is_wholly_ineligible(synthetic):
    f,b=development_records(synthetic);i=f[f.candidate=='H'].index[0]
    f.loc[i,['status','predicted_variance','error']]=['failed',np.nan,'bad prediction']
    by,scores=model.candidate_scores(f,b);h=scores.set_index('candidate').loc['H']
    assert not h.eligible and h.failed_forecasts==1 and np.isnan(h.qlike)
    assert len(f)==768 and len(scores)==8 and model.select_shared(scores)=='A'
    f.loc[i,'status']='ok'
    with pytest.raises(ValueError):model.candidate_scores(f,b)


def test_fits_separate_estimators_per_etf_and_no_fallback(synthetic,monkeypatch):
    r,_,b=synthetic;seen=[]
    def fake(dataset,params):
        seen.append((dataset[3]['y_sha256'],params))
        if len(seen)==2:raise ValueError('failed TLT example')
        return .0001,dict(zip(FEATURES,[.125]*8)),{}
    monkeypatch.setattr(model,'fit_prediction',fake)
    f,a,g,n=model.forecast_phase(r,b.iloc[:1],('A',))
    assert len(seen)==4 and len(set(x[0] for x in seen))==4
    assert all(p==spec.CANDIDATES['A'] for _,p in seen)
    assert len(f)==4 and f[f.etf=='TLT'].status.iloc[0]=='failed' and np.isnan(f[f.etf=='TLT'].predicted_variance.iloc[0])


def complete_selected(synthetic):
    _,base,blocks=synthetic
    selected=base[base.model=='GARCH11'].copy();selected['model']=spec.MODEL;selected['candidate']='A';selected['status']='ok'
    return base,selected,blocks


@pytest.mark.parametrize('damage',['missing','target','start','date','duplicate','nonpositive'])
def test_comparison_requires_identical_complete_rows(synthetic,damage):
    r,_,_=synthetic;base,f,b=complete_selected(synthetic)
    assert len(evaluation.matched_panel(base,f,b,r.index))==2080
    if damage=='missing':f=f.iloc[1:]
    elif damage=='target':f.iloc[0,f.columns.get_loc('realised_variance')]*=2
    elif damage=='start':f.iloc[0,f.columns.get_loc('target_start_date')]=pd.Timestamp('2018-01-03')
    elif damage=='date':f.iloc[0,f.columns.get_loc('forecast_date')]=pd.NaT
    elif damage=='duplicate':f=pd.concat([f,f.iloc[:1]])
    else:f.iloc[0,f.columns.get_loc('predicted_variance')]=0
    with pytest.raises(ValueError):evaluation.matched_panel(base,f,b,r.index)


def test_hac_family_pair_sign_and_expost_regimes(synthetic):
    r,_,_=synthetic;base,f,b=complete_selected(synthetic);f['predicted_variance']*=1.1
    panel=evaluation.matched_panel(base,f,b,r.index)
    d,ci=evaluation.paired_inference(panel)
    assert len(d)==832 and len(ci)==30 and ci.family_size.eq(10).all() and ci.hac_lags.eq(3).all()
    assert ci.groupby('phase').size().eq(10).all()
    g=panel[(panel.model==spec.MODEL)&(panel.etf=='SPY')&(panel.phase=='test')].sort_values('forecast_date')
    old=panel[(panel.model=='GARCH11')&(panel.etf=='SPY')&(panel.phase=='test')].sort_values('forecast_date')
    expected=np.log(g.predicted_variance.to_numpy()/old.predicted_variance.to_numpy())+g.realised_variance.to_numpy()*(1/g.predicted_variance.to_numpy()-1/old.predicted_variance.to_numpy())
    actual=d[(d.phase=='test')&(d.etf=='SPY')&(d.comparator=='GARCH11')].sort_values('forecast_date')
    np.testing.assert_allclose(actual.qlike_difference,expected,rtol=1e-11,atol=1e-14)
    assert (ci.p_value_bonferroni>=ci.p_value_approx).all()
    assert (ci.family_ci_lower<=ci.ci_lower).all() and (ci.family_ci_upper>=ci.ci_upper).all()
    regimes=evaluation.regime_comparisons(panel)
    assert len(regimes)==120
    assert regimes.groupby(['phase','etf','model']).blocks.sum().tolist()==panel.groupby(['phase','etf','model']).size().tolist()


def test_protocol_and_selection_seals_cannot_be_changed(tmp_path):
    path=tmp_path/'decision.json';digest=spec.seal(path,{'fixed':1});content=path.read_bytes()
    assert spec.seal(path,{'fixed':1})==digest and path.read_bytes()==content
    with pytest.raises(ValueError,match='differs'):spec.seal(path,{'fixed':2})
    document=json.loads(content);document['frozen_at_utc']='changed';path.write_text(json.dumps(document))
    with pytest.raises(ValueError,match='checksum'):spec.seal(path,{'fixed':1})


def fake_phase(returns,blocks,candidates):
    rows=[];gains=[];audits=[]
    for b in blocks.itertuples(index=False):
        for etf in spec.ASSETS:
            for candidate in candidates:
                row=dict(period=b.period,phase=b.phase,forecast_date=b.forecast_date,target_start_date=b.target_start_date,
                         horizon_end_date=b.horizon_end_date,etf=etf,model=spec.MODEL,candidate=candidate,
                         predicted_variance=.0001,realised_variance=float(np.mean(returns[etf].iloc[b.first:b.stop].to_numpy()**2)),status='ok',error='')
                rows.append(row);audits.append(dict(row,training_rows=500))
                for name in FEATURES:gains.append(dict(row,feature=name,gain_importance=.125))
    return pd.DataFrame(rows),pd.DataFrame(audits),pd.DataFrame(gains),{}


def test_full_workflow_freezes_before_confirmation_test_and_never_refits_completed(tmp_path,synthetic,monkeypatch):
    r,base,blocks=synthetic;output=tmp_path/'extension';project=tmp_path/'project';calls=[]
    monkeypatch.setattr(experiment,'load_inputs',lambda root:(r,base,blocks,{'synthetic':'fixed'}))
    def walk(returns,b,candidates):
        phase=b.phase.iloc[0];calls.append((phase,candidates))
        assert (output/'reports/decisions/v3_protocol.json').exists()
        if phase!='development':
            chosen=json.loads((output/'reports/decisions/v3_frozen_selection.json').read_text())['specification']
            assert chosen['selected_candidate']=='A' and candidates==('A',)
        if phase=='test':verify_run(output,'v3_confirmation')
        return fake_phase(returns,b,candidates)
    monkeypatch.setattr(experiment,'forecast_phase',walk)
    def plots(tables,folder,chosen):
        folder.mkdir(parents=True,exist_ok=True)
        for name in experiment.FIGURES:Image.new('RGB',(2,2)).save(folder/name)
    monkeypatch.setattr(experiment,'figures',plots)
    bundle=experiment.run(project,output)
    _,record=verify_run(output,spec.MODEL);assert len(record['artifacts'])==21
    assert calls==[('development',tuple(spec.CANDIDATES)),('confirmation',('A',)),('test',('A',))]
    assert len(pd.read_csv(bundle/'reports/v3_training_audit.csv'))==1088
    before=(output/'reports/decisions/v3_frozen_selection.json').read_bytes()
    def forbidden(*args):raise AssertionError('Completed experiment must not refit')
    monkeypatch.setattr(experiment,'forecast_phase',forbidden)
    assert experiment.run(project,output)==bundle
    assert (output/'reports/decisions/v3_frozen_selection.json').read_bytes()==before


def test_interrupted_phase_is_not_automatically_repeated(tmp_path,synthetic):
    r,base,blocks=synthetic;marker=tmp_path/'state/development_started.json';marker.parent.mkdir();marker.write_text('{}')
    with pytest.raises(ValueError,match='Interrupted'):experiment.phase_run(tmp_path,'development',r,base,blocks.iloc[:24],tuple(spec.CANDIDATES),'hash',{})


def test_existing_artifacts_and_frozen_m5_source_are_preserved():
    root=Path(__file__).resolve().parents[1]
    snapshot=json.loads((root/'audit/xgboost_v3_prior_artifacts.json').read_text())
    assert all(sha256(root/name)==digest for name,digest in snapshot.items())
    frozen=json.loads((root/'reports/decisions/m5_backtest_configuration.json').read_text())
    assert frozen['source_identity']==source_identity()


def test_unverified_legacy_inputs_rejected(tmp_path):
    with pytest.raises(ValueError,match='completed'):load_inputs(tmp_path)


def test_selected_phase_failure_is_preserved_and_aborts(tmp_path,synthetic,monkeypatch):
    r,base,b=synthetic
    def failed(*args):
        f,a,g,n=fake_phase(*args);f.loc[0,['status','predicted_variance','error']]=['failed',np.nan,'invalid selected forecast']
        return f,a,g,n
    monkeypatch.setattr(experiment,'forecast_phase',failed)
    with pytest.raises(ValueError,match='Selected candidate failed'):
        experiment.phase_run(tmp_path,'confirmation',r,base,b[b.phase=='confirmation'],('A',),'protocol',{})
    bundle,_=verify_run(tmp_path,'v3_confirmation')
    saved=pd.read_csv(bundle/'reports/checkpoints/confirmation/forecasts.csv')
    assert len(saved)==48 and saved.status.eq('failed').sum()==1


def test_plot_failure_resume_uses_checkpoints_without_repeating_fits(tmp_path,synthetic,monkeypatch):
    r,base,b=synthetic;output=tmp_path/'out'
    monkeypatch.setattr(experiment,'load_inputs',lambda root:(r,base,b,{'synthetic':'same'}))
    monkeypatch.setattr(experiment,'forecast_phase',fake_phase)
    def failed(*args):raise RuntimeError('injected plot failure after frozen test checkpoint')
    monkeypatch.setattr(experiment,'figures',failed)
    with pytest.raises(RuntimeError,match='plot failure'):experiment.run(tmp_path/'project',output)
    selection=(output/'reports/decisions/v3_frozen_selection.json').read_bytes()
    for phase in spec.PHASES:verify_run(output,'v3_'+phase)
    def forbidden(*args):raise AssertionError('Recovery must not repeat development, confirmation or test fits')
    monkeypatch.setattr(experiment,'forecast_phase',forbidden)
    def figures(tables,folder,chosen):
        folder.mkdir(parents=True,exist_ok=True)
        for name in experiment.FIGURES:Image.new('RGB',(2,2)).save(folder/name)
    monkeypatch.setattr(experiment,'figures',figures)
    experiment.run(tmp_path/'project',output)
    verify_run(output,spec.MODEL)
    assert (output/'reports/decisions/v3_frozen_selection.json').read_bytes()==selection
