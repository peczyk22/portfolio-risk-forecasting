"""M6 ingestion, chronology, accounting and publication regression checks."""
from pathlib import Path
import copy,hashlib,json
import numpy as np
import pandas as pd
import pytest
from portfolio_risk.panel_validation import market_sessions
from portfolio_risk.backtest_engine import simulate_strategy
from portfolio_risk.publication import verify_run,sha256
from research_extensions.milestone6.specification import ASSETS,STRATEGIES,MODELS,WINDOWS,seal
from research_extensions.milestone6.inputs import validate_accounting,snapshot_dates,canonical_csv,load_inputs
from research_extensions.milestone6.analysis import crisis_analysis,extract_snapshots,analyse
from research_extensions.milestone6 import experiment

ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture(scope='module')
def synthetic():
    calendar=market_sessions();dates=calendar[(calendar>='2018-01-02')&(calendar<='2026-09-10')]
    selected=dict(zip(['2019-12-01','2021-12-01','2024-12-01'],pd.to_datetime(['2019-12-02','2021-12-01','2024-12-04'])))
    daily=[];holdings=[];context=[];matrices={}
    for k,strategy in enumerate(STRATEGIES):
        r=.0002+.005*np.sin(np.arange(len(dates))*.7+k)
        ending=np.cumprod(1+r);beginning=np.r_[1.,ending[:-1]]
        for i,date in enumerate(dates):
            daily.append(dict(date=date,strategy=strategy,cost_bps=10,beginning_wealth=beginning[i],ending_wealth=ending[i],net_return=r[i],
                              rebalance=i==0,executed_target_origin=pd.Timestamp('2017-12-29') if i==0 else pd.NaT,
                              active_target_origin=pd.Timestamp('2017-12-29'),ending_cash=.1*ending[i],two_sided_turnover=.9 if i==0 else 0.,
                              half_notional_turnover=.45 if i==0 else 0.,traded_notional=.9 if i==0 else 0.,transaction_cost=.0009 if i==0 else 0.))
        for date in selected.values():
            wealth=ending[dates.get_loc(date)];w=np.array([.50,.15,.15,.10])
            for etf,weight in zip(ASSETS,w):holdings.append(dict(date=date,strategy=strategy,cost_bps=10,etf=etf,posttrade_weight=weight,posttrade_holding=weight*wealth,target_weight=.25))
        for period in ['validation','test']:context.append(dict(strategy=strategy,period=period,cost_bps=10,annualised_growth=.03,annualised_volatility=.08,maximum_drawdown=-.15))
    for date in selected.values():
        c=pd.DataFrame(.3*np.ones((4,4))+.7*np.eye(4),index=ASSETS,columns=ASSETS)
        variances={m:pd.Series(np.arange(1,5)*1e-4*(i+1),index=ASSETS) for i,m in enumerate(MODELS)}
        matrices[date]=dict(correlation=c,variances=variances,covariances={m:pd.DataFrame(np.sqrt(np.outer(v,v))*c.to_numpy(),index=ASSETS,columns=ASSETS) for m,v in variances.items()})
    return dict(daily=pd.DataFrame(daily),holdings=pd.DataFrame(holdings),snapshot_dates=selected,context=pd.DataFrame(context),matrices=matrices)


def test_exact_crisis_boundaries_and_analytic_rebasing():
    daily=[];cal=market_sessions()
    for spec in WINDOWS.values():
        dates=cal[(cal>=spec['start'])&(cal<=spec['end'])];r=np.zeros(len(dates));r[:4]=[-.1,.1,-.2,.5]
        wealth=3*np.cumprod(1+r);begin=np.r_[3.,wealth[:-1]]
        for strategy in STRATEGIES:
            for i,date in enumerate(dates):daily.append(dict(date=date,strategy=strategy,cost_bps=10,net_return=r[i],beginning_wealth=begin[i],ending_wealth=wealth[i],rebalance=False,
                                                           two_sided_turnover=0.,half_notional_turnover=0.,traded_notional=0.,transaction_cost=0.))
    daily=pd.DataFrame(daily);before=daily.copy(deep=True);summary,paths=crisis_analysis(daily)
    assert len(summary)==12 and len(paths)==6*(50+251)
    for row in summary.itertuples():
        assert row.sessions==(50 if row.scenario=='H1' else 251)
        assert row.window_return==pytest.approx(.188)
        assert row.maximum_drawdown==pytest.approx(-.208)
        assert row.starting_wealth==3
        assert row.window_start==pd.Timestamp(WINDOWS[row.scenario]['start'])
        assert row.window_end==pd.Timestamp(WINDOWS[row.scenario]['end'])
        if row.scenario=='H1':
            assert row.reference_close==pd.Timestamp('2020-02-19')
            assert row.daily_var_99==pytest.approx(.2) and row.daily_es_99==pytest.approx(.2)
            assert row.empirical_tail_mass_99==.5
    pd.testing.assert_frame_equal(daily,before)

@pytest.mark.parametrize('case',['missing','duplicate','nonfinite','inconsistent'])
def test_crisis_rejects_bad_saved_paths(synthetic,case):
    d=synthetic['daily'].copy();i=d.index[(d.date==pd.Timestamp('2020-02-20'))&(d.strategy==STRATEGIES[0])][0]
    if case=='missing':d=d.drop(i)
    if case=='duplicate':d=pd.concat([d,d.loc[[i]]])
    if case=='nonfinite':d.loc[i,'net_return']=np.inf
    if case=='inconsistent':d.loc[i,'ending_wealth']*=1.1
    with pytest.raises(ValueError):crisis_analysis(d)


def test_snapshot_selection_exact_and_missing_rejected(synthetic):
    origins=pd.to_datetime(['2019-11-29','2019-12-02','2021-11-30','2021-12-01','2024-11-29','2024-12-04'])
    assert snapshot_dates(origins,synthetic['daily'].date)==synthetic['snapshot_dates']
    with pytest.raises(ValueError):snapshot_dates(origins,origins[:-1])
    with pytest.raises(ValueError):snapshot_dates(origins[:-1],origins)


def test_actual_drifted_holdings_cash_and_no_future_leakage(synthetic):
    d=synthetic['daily'];h=synthetic['holdings'];selected=synthetic['snapshot_dates'];first={next(iter(selected)):next(iter(selected.values()))}
    a,b,look=extract_snapshots(d,h,first)
    assert a.maximum_etf_weight.eq(.5).all() and a.cash_weight.eq(.1).all()
    assert look[(next(iter(first)),STRATEGIES[0])][1].to_numpy()==pytest.approx([.5,.15,.15,.1,.1])
    later=next(iter(first.values()));d2=d.copy();h2=h.copy()
    d2.loc[d2.date>later,['ending_wealth','net_return','ending_cash']]=np.inf
    h2.loc[h2.date>later,['posttrade_holding','posttrade_weight']]=np.nan
    x,y,_=extract_snapshots(d2,h2,first)
    pd.testing.assert_frame_equal(a,x);pd.testing.assert_frame_equal(b,y)

@pytest.mark.parametrize('case',['missing','duplicate','negative_cash','nonfinite','future_target','dollars'])
def test_snapshot_rejects_invalid_accounts(synthetic,case):
    d=synthetic['daily'].copy();h=synthetic['holdings'].copy();selected=synthetic['snapshot_dates'];date=next(iter(selected.values()))
    di=d.index[(d.date==date)&(d.strategy==STRATEGIES[0])][0];hi=h.index[(h.date==date)&(h.strategy==STRATEGIES[0])][0]
    if case=='missing':h=h.drop(hi)
    if case=='duplicate':h=pd.concat([h,h.loc[[hi]]])
    if case=='negative_cash':d.loc[di,'ending_cash']=-1.
    if case=='nonfinite':h.loc[hi,'posttrade_weight']=np.inf
    if case=='future_target':d.loc[di,'active_target_origin']=date
    if case=='dollars':h.loc[hi,'posttrade_holding']*=2
    with pytest.raises(ValueError):extract_snapshots(d,h,selected)

@pytest.fixture
def short_ledger():
    cal=market_sessions();dates=cal[(cal>='2020-12-28')&(cal<='2021-01-08')]
    r=pd.DataFrame(np.tile([.01,-.02,.005,-.01],(len(dates),1)),index=dates,columns=ASSETS)
    origins=pd.DatetimeIndex([cal[cal.get_loc(dates[0])-1],dates[4]])
    t=pd.DataFrame([[.25]*4,[.4,.2,.2,.2]],index=origins,columns=ASSETS)
    d,h=simulate_strategy(r,t,10);d['strategy']='EqualWeight';h['strategy']='EqualWeight'
    instructions=t.rename_axis('forecast_date').reset_index().melt(id_vars='forecast_date',var_name='etf',value_name='weight');instructions['strategy']='EqualWeight'
    return d,h,r,instructions,dates


def test_saved_accounting_all_identities_cross_year(short_ledger):
    d,h,r,t,dates=short_ledger;result=validate_accounting(d,h,r,t,dates,costs=(10,),strategies=('EqualWeight',))
    assert result['sessions']==len(dates) and result['paths']==1
    assert result['verified_etf_holding_accounts']==4*len(dates)

@pytest.mark.parametrize('case',['fee','wealth','origin','early_return','missing_date','duplicate_holding','nonfinite','traded_dollars','weight','market_return'])
def test_accounting_rejects_corruption(short_ledger,case):
    d,h,r,t,dates=short_ledger
    if case=='fee':d.loc[0,'transaction_cost']*=2
    if case=='wealth':d.loc[3,'ending_wealth']*=2
    if case=='origin':d.loc[0,'executed_target_origin']=dates[0]
    if case=='early_return':d.loc[0,'return_target_origin']=t.forecast_date.iloc[0]
    if case=='missing_date':d=d.drop(2)
    if case=='duplicate_holding':h=pd.concat([h,h.iloc[[0]]])
    if case=='nonfinite':h.loc[0,'posttrade_holding']=np.inf
    if case=='traded_dollars':h.loc[1,'traded_dollars']+=1
    if case=='weight':h.loc[1,'posttrade_weight']+=.01
    if case=='market_return':r=r.copy();r.iloc[2,0]+=.01
    with pytest.raises(ValueError):validate_accounting(d,h,r,t,dates,costs=(10,),strategies=('EqualWeight',))


def test_all_fixed_analysis_grids_and_no_mutation(synthetic):
    before=copy.deepcopy(synthetic);tables=analyse(synthetic)
    sizes={'historical_crisis_performance':12,'crisis_paths':1806,'snapshot_summary':18,'snapshot_holdings':90,
           'hypothetical_shocks':54,'hypothetical_contributions':270,'forecast_variances':48,'covariance_stress_risk':648,
           'covariance_stress_contributions':3240,'covariance_matrices':1728,'correlation_matrices':144,'matrix_diagnostics':117,'backtest_context':12,'comparison_summary':6}
    assert {k:len(v) for k,v in tables.items()}==sizes
    pd.testing.assert_frame_equal(synthetic['daily'],before['daily']);pd.testing.assert_frame_equal(synthetic['holdings'],before['holdings'])
    baseline=tables['covariance_stress_risk'].query('volatility_multiplier==1 and correlation_blend==0')
    assert baseline.volatility_ratio.to_numpy()==pytest.approx(np.ones(72))
    pd.testing.assert_frame_equal(tables['hypothetical_shocks'],analyse(synthetic)['hypothetical_shocks'])


def test_six_figures_render_with_synthetic_inputs(synthetic,tmp_path):
    from research_extensions.milestone6.plots import figures,FIGURES
    figures(analyse(synthetic),tmp_path)
    assert {p.name for p in tmp_path.glob('*.png')}==set(FIGURES)
    from PIL import Image
    for name in FIGURES:
        with Image.open(tmp_path/name) as img:
            assert min(img.size)>1200;img.verify()


def test_verified_real_saved_m5_loading_and_preservation():
    inputs,provenance=load_inputs(ROOT)
    assert provenance['accounting_verification']['verified_daily_accounts']==52416
    assert provenance['accounting_verification']['verified_etf_holding_accounts']==209664
    assert inputs['snapshot_dates']==dict(zip(['2019-12-01','2021-12-01','2024-12-01'],pd.to_datetime(['2019-12-02','2021-12-01','2024-12-04'])))
    assert len(inputs['daily'])==13104 and len(inputs['holdings'])==52416
    prior=json.loads((ROOT/'audit/milestone6_prior_artifacts.json').read_text())
    for name,digest in prior.items():assert sha256(ROOT/name)==digest,name

@pytest.mark.parametrize('case',['tampered','duplicate_header'])
def test_canonical_reader_rejects_changed_or_ambiguous_bytes(tmp_path,case):
    p=tmp_path/'ledger.csv';p.write_text('date,wealth\n2020-01-02,1\n')
    record={'artifacts':{'ledger.csv':sha256(p)}}
    assert len(canonical_csv(tmp_path,record,'ledger.csv',['date']))==1
    if case=='tampered':p.write_text('date,wealth\n2020-01-02,2\n')
    else:
        p.write_text('date,wealth,wealth\n2020-01-02,1,2\n');record['artifacts']['ledger.csv']=sha256(p)
    with pytest.raises(ValueError):canonical_csv(tmp_path,record,'ledger.csv',['date'])


def test_real_bundle_copy_rejects_projection_tampering(tmp_path):
    import shutil
    from portfolio_risk.publication import publish_run,staged_run
    # Real M5 bytes, isolated completed bundle; never mutate any prior projection.
    b,r=verify_run(ROOT,'milestone5');name='reports/m5_daily_accounting.csv'
    with staged_run(tmp_path,'fixture') as stage:
        (stage/'reports').mkdir();shutil.copyfile(b/name,stage/name)
        publish_run(tmp_path,stage,'fixture',[name],())
    verify_run(tmp_path,'fixture');(tmp_path/name).write_text('changed')
    with pytest.raises(ValueError):verify_run(tmp_path,'fixture')


def test_seal_idempotence_and_mutation_rejected(tmp_path):
    p=tmp_path/'frozen.json';spec={'windows':WINDOWS,'source':'abc','inputs':'def'}
    digest=seal(p,spec);before=p.read_bytes();assert seal(p,spec)==digest and p.read_bytes()==before
    for key in ['windows','source','inputs']:
        changed=copy.deepcopy(spec);changed[key]='changed'
        with pytest.raises(ValueError):seal(p,changed)
    p.write_text(p.read_text().replace('frozen_at_utc','changed_at_utc'))
    with pytest.raises(ValueError):seal(p,spec)


def publication_stubs(monkeypatch,output):
    inputs={'snapshot_dates':{'2019-12-01':pd.Timestamp('2019-12-02')}}
    monkeypatch.setattr(experiment,'load_inputs',lambda root:(inputs,{'verified':'fixture'}))
    def analysis(value):
        # A dependent computation must not run before the configuration is sealed.
        p=output/'reports/decisions/m6_stress_configuration.json'
        assert p.is_file() and sha256(p)==p.with_suffix('.sha256').read_text().strip()
        return {name:pd.DataFrame({'value':[1.]}) for name in ['historical_crisis_performance','hypothetical_shocks','covariance_stress_risk']}
    monkeypatch.setattr(experiment,'analyse',analysis)
    def plots(tables,folder):
        from PIL import Image
        folder.mkdir(parents=True)
        for name in experiment.FIGURES:Image.new('RGB',(8,8),'white').save(folder/name)
    monkeypatch.setattr(experiment,'figures',plots)


def test_pipeline_seals_first_and_publishes_complete_bundle(monkeypatch,tmp_path):
    out=tmp_path/'separate';publication_stubs(monkeypatch,out);experiment.run(ROOT,out)
    b,r=verify_run(out,'milestone6');assert len(r['artifacts'])==11
    config=json.loads((b/'reports/m6_stress_configuration.json').read_text());manifest=json.loads((b/'reports/m6_experiment.json').read_text())
    assert config['frozen_at_utc']<=manifest['analysis_started_at_utc']
    assert manifest['forecast_models_refitted']==manifest['portfolios_optimised']==manifest['backtests_rerun']==0

@pytest.mark.parametrize('failure',['plot','interrupt','replace'])
def test_failed_rerun_preserves_completed_bundle(monkeypatch,tmp_path,failure):
    out=tmp_path/'separate';publication_stubs(monkeypatch,out);experiment.run(ROOT,out)
    protected={str(p.relative_to(out)):p.read_bytes() for p in out.rglob('*') if p.is_file() and '.staging' not in str(p)}
    if failure in ['plot','interrupt']:
        def fail(*a):raise (OSError('injected plotting failure') if failure=='plot' else KeyboardInterrupt())
        monkeypatch.setattr(experiment,'figures',fail)
    else:
        import portfolio_risk.publication as publication
        original=publication.os.replace
        def fail(source,destination):
            if Path(destination)==out/'reports/m6_experiment.json':raise OSError('injected projection failure')
            return original(source,destination)
        monkeypatch.setattr(publication.os,'replace',fail)
    with pytest.raises((OSError,KeyboardInterrupt)):experiment.run(ROOT,out)
    for name,content in protected.items():assert (out/name).read_bytes()==content,name
    verify_run(out,'milestone6')

@pytest.mark.parametrize('folder',['src','data','reports','research_archive','research_extensions/xgboost_v3'])
def test_reject_prior_research_output_roots(folder):
    with pytest.raises(ValueError):experiment.run(ROOT,ROOT/folder/'forbidden')
