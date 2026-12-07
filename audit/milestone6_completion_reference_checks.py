"""Independent complete-delivery M6 reference arithmetic on original saved M5/M4 inputs.

No imports of M6's loader, scenario mathematics, analysis or plotting functions.
Publication helpers verify bytes; direct NumPy/Python loops reconstruct arithmetic.
"""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,math,sys
import numpy as np
import pandas as pd
import exchange_calendars as xcals
from portfolio_risk.publication import verify_run,sha256,source_identity

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'research_extensions/milestone6/completed_experiment'
ASSETS=['SPY','TLT','GLD','VNQ'];EXP=ASSETS+['CASH']
STRATEGIES=['EqualWeight','InverseHistoricalVolatility','Historical252MinVariance','EWMAMinVariance','GARCHMinVariance','XGBoostMinVariance']
MODELS=['Historical252','EWMA094','GARCH11','XGBoost-SquaredError-v2']
WINDOWS={'H1':('2020-02-20','2020-04-30'),'H2':('2022-01-03','2022-12-30')}
SHOCKS={'S1':[-.20,.05,.03,-.25,0.],'S2':[-.15,-.20,-.05,-.22,0.],'S3':[-.25,-.12,-.10,-.30,0.]}
DATES=pd.to_datetime(['2019-12-02','2021-12-01','2024-12-04'])
THRESHOLDS=['2019-12-01','2021-12-01','2024-12-01']
counts={};errors={}

def check(group,actual,expected,rtol=3e-11,atol=3e-14):
    a=np.asarray(actual,dtype=float);e=np.asarray(expected,dtype=float)
    assert a.shape==e.shape,(group,a.shape,e.shape)
    assert np.allclose(a,e,rtol=rtol,atol=atol,equal_nan=True),(group,a,e)
    counts[group]=counts.get(group,0)+a.size
    finite=np.isfinite(a)&np.isfinite(e)
    errors[group]=max(errors.get(group,0.),float(np.max(np.abs(a[finite]-e[finite])))) if finite.any() else errors.get(group,0.)


def read(bundle,name,dates=()):
    return pd.read_csv(bundle/'reports'/name,parse_dates=list(dates),float_precision='round_trip')


def run():
    b5,r5=verify_run(ROOT,'milestone5');b4,r4=verify_run(ROOT,'milestone4');b3,r3=verify_run(ROOT,'milestone3_v2');b6,r6=verify_run(OUT,'milestone6_complete')
    daily=read(b5,'m5_daily_accounting.csv',['date','executed_target_origin','active_target_origin']);daily=daily[daily.cost_bps==10]
    holdings=read(b5,'m5_holdings.csv',['date']);holdings=holdings[holdings.cost_bps==10]
    context=read(b5,'m5_performance_summary.csv');context=context[context.cost_bps==10]
    corr=read(b4,'m4_correlations.csv',['forecast_date']);cov=read(b4,'m4_covariances.csv',['forecast_date'])
    forecasts=read(b3,'ml_v2_all_model_forecasts.csv',['forecast_date'])
    tables={name:read(b6,'m6_'+name+'.csv',dates) for name,dates in {
        'historical_crisis_performance':['window_start','window_end','reference_close'],
        'crisis_paths':['date'],'snapshot_summary':['snapshot_date','active_target_origin','last_execution_date'],
        'snapshot_holdings':['snapshot_date'],'hypothetical_shocks':['snapshot_date'],
        'hypothetical_contributions':['snapshot_date'],'forecast_variances':['snapshot_date'],
        'covariance_stress_risk':['snapshot_date'],'covariance_stress_contributions':['snapshot_date'],
        'covariance_matrices':['snapshot_date'],'correlation_matrices':['snapshot_date'],
        'matrix_diagnostics':['snapshot_date'],'backtest_context':[],'comparison_summary':[]}.items()}
    pd.testing.assert_frame_equal(tables['backtest_context'].reset_index(drop=True),context.reset_index(drop=True))
    cal=xcals.get_calendar('XNYS',start='2017-01-01',end='2026-12-31').sessions
    if cal.tz is not None:cal=cal.tz_localize(None)
    for scenario,(start,end) in WINDOWS.items():
        expected_dates=cal[(cal>=start)&(cal<=end)]
        assert len(expected_dates)==(50 if scenario=='H1' else 251)
        for strategy in STRATEGIES:
            d=daily[(daily.strategy==strategy)&daily.date.between(start,end)].sort_values('date')
            assert pd.DatetimeIndex(d.date).equals(expected_dates)
            r=d.net_return.to_numpy();initial=float(d.beginning_wealth.iloc[0]);wealth=[];dd=[];running=1.;peak=1.
            for value in r:
                running*=1+value;peak=max(peak,running);wealth.append(running);dd.append(running/peak-1)
            saved=tables['historical_crisis_performance'].query('scenario==@scenario and strategy==@strategy').iloc[0]
            assert saved.window_start==expected_dates[0] and saved.window_end==expected_dates[-1]
            assert saved.reference_close==cal[cal.get_loc(expected_dates[0])-1]
            expected={'window_return':running-1,'maximum_drawdown':min(dd),'starting_wealth':initial,'ending_wealth':initial*running,
                      'annualised_realised_volatility':math.sqrt(sum((x-r.mean())**2 for x in r)/(len(r)-1)*252),
                      'worst_daily_return':min(r),'largest_daily_loss':max(-min(r),0),'sessions':len(r),
                      'executions':int(d.rebalance.sum()),'two_sided_turnover':sum(d.two_sided_turnover),'half_notional_turnover':sum(d.half_notional_turnover),
                      'traded_notional':sum(d.traded_notional),'transaction_cost':sum(d.transaction_cost),'fees_over_window_start':sum(d.transaction_cost)/initial,
                      'empirical_tail_mass_95':len(r)*.05,'empirical_tail_mass_99':len(r)*.01}
            losses=sorted(-r)
            for c,label in [(.95,'95'),(.99,'99')]:
                v=losses[math.ceil(c*len(r))-1];es=v+sum(max(loss-v,0) for loss in losses)/(len(r)*(1-c))
                expected['daily_var_'+label]=v;expected['daily_es_'+label]=es
            for k,v in expected.items():check('historical_summary',saved[k],v)
            p=tables['crisis_paths'].query('scenario==@scenario and strategy==@strategy').sort_values('date')
            assert pd.DatetimeIndex(p.date).equals(expected_dates)
            check('historical_paths',p.window_normalised_wealth,wealth);check('historical_paths',p.window_drawdown,dd)
            for new,old in [('original_ending_wealth','ending_wealth'),('original_beginning_wealth','beginning_wealth'),('original_net_return','net_return'),('original_transaction_cost','transaction_cost')]:
                check('unchanged_original_paths',p[new],d[old],rtol=0,atol=0)
    weights={};capital={}
    for threshold,date in zip(THRESHOLDS,DATES):
        original_origins=pd.DatetimeIndex(cov.forecast_date.unique()).sort_values()
        assert original_origins[original_origins>=threshold][0]==date
        for strategy in STRATEGIES:
            d=daily[(daily.strategy==strategy)&(daily.date==date)].iloc[0]
            h=holdings[(holdings.strategy==strategy)&(holdings.date==date)].set_index('etf').loc[ASSETS]
            dollars=np.r_[h.posttrade_holding.to_numpy(),d.ending_cash];w=dollars/d.ending_wealth
            weights[(date,strategy)]=w;capital[(date,strategy)]=d.ending_wealth
            check('snapshot_weights',w.sum(),1.)
            saved=tables['snapshot_holdings'].query('snapshot_date==@date and strategy==@strategy').set_index('etf').loc[EXP]
            check('snapshot_weights',saved.weight,w);check('snapshot_holdings',saved.holding,dollars)
            check('snapshot_weights',saved.last_executed_target_weight,np.r_[h.target_weight,0.])
            check('snapshot_weights',saved.weight_drift,w-np.r_[h.target_weight,0.])
            ss=tables['snapshot_summary'].query('snapshot_date==@date and strategy==@strategy').iloc[0]
            prior=daily[(daily.strategy==strategy)&(daily.date<=date)&daily.rebalance].sort_values('date').iloc[-1]
            assert ss.last_execution_date==prior.date and ss.active_target_origin==prior.executed_target_origin<prior.date<=date
            check('snapshot_concentration',[ss.wealth,ss.cash_holding,ss.cash_weight,ss.herfindahl,ss.maximum_etf_weight,ss.l1_drift_from_executed_target],
                  [d.ending_wealth,d.ending_cash,w[-1],sum(x*x for x in w),max(w[:4]),sum(abs(w[:4]-h.target_weight.to_numpy()))])
            for scenario,shock in SHOCKS.items():
                ending=[dollars[i]*(1+shock[i]) for i in range(5)];pnl=[dollars[i]*shock[i] for i in range(5)]
                ret=sum(w[i]*shock[i] for i in range(5));total=sum(pnl);wealth=sum(ending);post=np.array(ending)/wealth
                case=tables['hypothetical_shocks'].query('snapshot_date==@date and strategy==@strategy and scenario==@scenario').iloc[0]
                for key,value in {'starting_wealth':d.ending_wealth,'portfolio_return':ret,'signed_pnl':total,'positive_loss_fraction':max(-ret,0.),'positive_loss_dollars':max(-total,0.),'ending_wealth':wealth,
                                  'starting_herfindahl':sum(w*w),'postshock_herfindahl':sum(post*post),'maximum_postshock_etf_weight':max(post[:4]),'transaction_cost':0.,'trades':0}.items():check('shock_summary',case[key],value)
                attr=tables['hypothetical_contributions'].query('snapshot_date==@date and strategy==@strategy and scenario==@scenario').set_index('etf').loc[EXP]
                for key,value in {'starting_weight':w,'shock_return':shock,'starting_holding':dollars,'return_contribution':w*np.array(shock),'signed_pnl':pnl,
                                  'pnl_percentage':100*np.array(pnl)/total,'ending_holding':ending,'postshock_weight':post,'weight_change':post-w}.items():check('shock_attribution',attr[key],value)
    for date in DATES:
        c0=corr[(corr.forecast_date==date)&(corr.matrix_type=='shrunk_correlation')].pivot(index='row_etf',columns='column_etf',values='value').loc[ASSETS,ASSETS].to_numpy()
        equi=np.full((4,4),.8);np.fill_diagonal(equi,1.)
        assert np.linalg.eigvalsh(c0).min()>-1e-10 and np.linalg.eigvalsh(equi).min()>0
        for a in [0.,.5,1.]:
            c=(1-a)*c0+a*equi
            saved=tables['correlation_matrices'].query('snapshot_date==@date and correlation_blend==@a').pivot(index='row_etf',columns='column_etf',values='correlation').loc[ASSETS,ASSETS]
            check('correlation_matrices',saved,c);assert np.linalg.eigvalsh(c).min()>-1e-10;check('unit_diagonal',np.diag(c),np.ones(4))
        for model in MODELS:
            v=forecasts[(forecasts.forecast_date==date)&(forecasts.model==model)].set_index('etf').loc[ASSETS].predicted_variance.to_numpy()
            savedv=tables['forecast_variances'].query('snapshot_date==@date and model==@model').set_index('etf').loc[ASSETS]
            check('original_forecast_variances',savedv.predicted_daily_variance,v,rtol=0,atol=0)
            baseline_cov=np.empty((4,4))
            for i in range(4):
                for j in range(4):baseline_cov[i,j]=math.sqrt(v[i]*v[j])*c0[i,j]
            original_cov=cov[(cov.forecast_date==date)&(cov.model==model)].pivot(index='row_etf',columns='column_etf',values='daily_covariance').loc[ASSETS,ASSETS]
            check('original_covariance_reconstruction',original_cov,baseline_cov)
            for m in [1.,1.5,2.]:
                for a in [0.,.5,1.]:
                    c=(1-a)*c0+a*equi;sigma=np.empty((4,4))
                    for i in range(4):
                        for j in range(4):sigma[i,j]=m*m*math.sqrt(v[i]*v[j])*c[i,j]
                    matrix=tables['covariance_matrices'].query('snapshot_date==@date and model==@model and volatility_multiplier==@m and correlation_blend==@a').pivot(index='row_etf',columns='column_etf',values='daily_covariance').loc[ASSETS,ASSETS]
                    check('covariance_matrices',matrix,sigma);check('variance_scaling',np.diag(sigma),m*m*v)
                    assert np.linalg.eigvalsh(sigma).min()>-1e-10*np.max(np.abs(sigma))
                    for strategy in STRATEGIES:
                        w=weights[(date,strategy)][:4];var=sum(w[i]*sigma[i,j]*w[j] for i in range(4) for j in range(4));base=sum(w[i]*baseline_cov[i,j]*w[j] for i in range(4) for j in range(4))
                        sd=math.sqrt(var);annual=math.sqrt(252*var);baseannual=math.sqrt(252*base)
                        upper=sum(w[i]*math.sqrt(sigma[i,i]) for i in range(4));baseupper=sum(w[i]*math.sqrt(v[i]) for i in range(4))
                        dr=upper/sd;reduction=1-sd/upper;basedr=baseupper/math.sqrt(base);basered=1-math.sqrt(base)/baseupper
                        case=tables['covariance_stress_risk'].query('snapshot_date==@date and model==@model and volatility_multiplier==@m and correlation_blend==@a and strategy==@strategy').iloc[0]
                        expected={'daily_variance':var,'annualised_volatility':annual,'undiversified_daily_volatility':upper,'diversification_ratio':dr,'volatility_reduction_fraction':reduction,
                                  'baseline_daily_variance':base,'baseline_annualised_volatility':baseannual,'baseline_diversification_ratio':basedr,'baseline_volatility_reduction':basered,
                                  'variance_ratio':var/base,'volatility_ratio':annual/baseannual,'daily_variance_change':var-base,'annualised_volatility_change':annual-baseannual,
                                  'diversification_ratio_change':dr-basedr,'volatility_reduction_change':reduction-basered}
                        for key,value in expected.items():check('covariance_portfolio_risk',case[key],value)
                        rc=[w[i]*sum(sigma[i,j]*w[j] for j in range(4)) for i in range(4)]+[0.]
                        attr=tables['covariance_stress_contributions'].query('snapshot_date==@date and model==@model and volatility_multiplier==@m and correlation_blend==@a and strategy==@strategy').set_index('etf').loc[EXP]
                        check('risk_contributions',attr.variance_contribution,rc);check('risk_contributions',attr.percentage_risk_contribution,100*np.array(rc)/var)
                        check('risk_contribution_sum',sum(rc),var)
    config=OUT/'reports/m6_stress_configuration.json';frozen=json.loads(config.read_text());manifest=json.loads((b6/'reports/m6_stress_completion_experiment.json').read_text())
    assert sha256(config)==manifest['original_research_configuration_sha256']
    decision=OUT/'reports/decisions/m6_completion_configuration.json'
    delivery=json.loads(decision.read_text())
    assert sha256(decision)==decision.with_suffix('.sha256').read_text().strip()==manifest['configuration_sha256']
    assert decision.read_bytes()==(b6/'reports/m6_completion_configuration.json').read_bytes()
    assert delivery['frozen_at_utc']<manifest['analysis_started_at_utc']
    expected_delivery_files={p.name:sha256(p) for p in sorted((ROOT/'research_extensions/milestone6/completion').glob('*.py'))}
    assert expected_delivery_files==delivery['specification']['delivery_code']['files']
    definitions=read(b6,'m6_hypothetical_scenario_definitions.csv')
    assert len(definitions)==15 and not definitions.duplicated(['scenario','etf']).any()
    for scenario,values in SHOCKS.items():
        g=definitions[definitions.scenario==scenario].set_index('etf').loc[EXP]
        check('scenario_definitions',g.shock_return,values,rtol=0,atol=0)
        assert g.transactions.eq(0).all() and g.horizon_sessions.eq(1).all()
    original,original_record=verify_run(ROOT/'research_extensions/milestone6/experiment','milestone6')
    provenance=json.loads((b6/'reports/m6_stress_provenance.json').read_text())
    assert provenance['original_m6_completion_sha256']==sha256(original/'completion.json')
    assert provenance['input_provenance']==frozen['specification']['inputs']
    assert len(provenance['original_m6_numerical_outputs_sha256'])==14
    for name,digest in provenance['original_m6_numerical_outputs_sha256'].items():
        assert sha256(b6/name)==digest==original_record['artifacts'][name]
    assert manifest['original_numerical_artifacts_byte_identical']==14
    assert frozen['frozen_at_utc']<manifest['analysis_started_at_utc']<manifest['completed_at_utc']
    files={p.name:sha256(p) for p in sorted((ROOT/'research_extensions/milestone6').glob('*.py'))}
    assert files==frozen['specification']['code']['extension_files']
    assert source_identity()==frozen['specification']['code']['legacy_source']
    assert manifest['forecast_models_refitted']==manifest['portfolios_optimised']==manifest['backtests_rerun']==0
    prior=json.loads((ROOT/'audit/milestone6_completion_prior_artifacts.json').read_text());changed=[name for name,digest in prior.items() if sha256(ROOT/name)!=digest]
    assert not changed,changed
    # Verify all preserved authorities, not just individual file snapshots.
    for pipeline in ['milestone1','milestone2','milestone3_v2','milestone4','milestone5']:verify_run(ROOT,pipeline)
    for pipeline in ['v3_development','v3_confirmation','v3_test','XGBoost-Tuned-v3']:verify_run(ROOT/'research_extensions/xgboost_v3/experiment',pipeline)
    result=dict(verified_at_utc=datetime.now(timezone.utc).isoformat(),outcome='passed',scalar_comparisons=sum(counts.values()),comparisons=counts,maximum_absolute_errors=errors,
                historical_cases=12,historical_daily_rows=1806,shock_cases=54,covariance_portfolio_cases=648,covariance_matrices=108,
                prior_files_unchanged=len(prior),published_artifacts_verified=len(r6['artifacts']),protocol_frozen_at_utc=frozen['frozen_at_utc'],analysis_started_at_utc=manifest['analysis_started_at_utc'],completed_at_utc=manifest['completed_at_utc'],
                boundary='Original audited independent reference arithmetic rerun against completed delivery, with scenario-definition and provenance checks added. Independent direct array/scalar arithmetic using original saved M5/M4/v2 inputs; publication helper and exchange calendar reused. No M6 calculation functions imported, no model fits, allocations or historical simulations.')
    (ROOT/'audit/milestone6_completion_reference_results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':run()
