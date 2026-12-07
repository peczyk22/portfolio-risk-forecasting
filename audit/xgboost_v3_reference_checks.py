"""Independent V3 estimator/input/scoring/HAC checks; no extension calculation imports."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_hac
from scipy.stats import norm
from portfolio_risk.publication import verify_run,sha256,source_identity

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'research_extensions/xgboost_v3/experiment'
MODEL='XGBoost-Tuned-v3'
ASSETS=['SPY','TLT','GLD','VNQ']
FEATURES=['variance_5','variance_21','variance_63','variance_252','absolute_return','squared_return','ewma_094','downside_variance_21']
MODELS=['Historical252','EWMA094','GARCH11','XGBoost-SquaredError-v2',MODEL]
checks=0;maximum={}


def check(actual,expected,name,rtol=1e-10,atol=1e-13):
    global checks
    a=np.asarray(actual,dtype=float);b=np.asarray(expected,dtype=float)
    np.testing.assert_allclose(a,b,rtol=rtol,atol=atol,err_msg=name)
    maximum[name]=max(maximum.get(name,0.),float(np.max(np.abs(a-b))))
    checks+=1


def read(bundle,name):
    f=pd.read_csv(bundle/'reports'/name,float_precision='round_trip')
    for c in ['forecast_date','target_start_date','horizon_end_date','last_training_origin','last_training_label_end','information_end']:
        if c in f:f[c]=pd.to_datetime(f[c])
    return f


def reference_training(values,t):
    """Direct loops using only the truncated known array, no production features/labels."""
    known=values[:t+1].copy();state=np.mean(known[:252]**2);rows=[]
    for s in range(251,t+1):
        if s>251:state=.94*state+.06*known[s]**2
        row=[float(np.mean(known[s-w+1:s+1]**2)) for w in [5,21,63,252]]
        row += [abs(known[s]),known[s]**2,state,float(sum(x*x for x in known[s-20:s+1] if x<0)/21)]
        rows.append(row)
    count=t-271
    x=np.asarray(rows)[:count];current=np.asarray(rows)[-1:]
    y=np.array([np.mean(known[s+1:s+22]**2) for s in range(251,t-21+1)])
    assert len(x)==len(y)==count
    return pd.DataFrame(x,columns=FEATURES),pd.Series(y),pd.DataFrame(current,columns=FEATURES)


def losses(g):
    y=g.realised_variance.to_numpy();f=g.predicted_variance.to_numpy()
    return dict(qlike=sum(float(np.log(a)+b/a) for a,b in zip(f,y))/len(f),
                mse=sum(float((a-b)**2) for a,b in zip(f,y))/len(f),
                mae=sum(float(abs(a-b)) for a,b in zip(f,y))/len(f),bias=sum(float(a-b) for a,b in zip(f,y))/len(f),
                mean_predicted_daily_variance=float(f.mean()),mean_realised_daily_variance=float(y.mean()),
                realised_to_predicted_ratio=float(y.mean()/f.mean()))


def main():
    bundle,inventory=verify_run(OUT,MODEL);m1,_=verify_run(ROOT,'milestone1');m3,_=verify_run(ROOT,'milestone3_v2')
    manifest=json.loads((bundle/'reports/v3_experiment.json').read_text())
    selection=json.loads((bundle/'reports/v3_frozen_selection.json').read_text())
    frozen=selection['specification'];chosen=frozen['selected_candidate'];params=frozen['selected_parameters']
    assert params['objective']=='reg:squarederror' and 'early_stopping_rounds' not in params
    returns=pd.read_csv(m1/'data/processed/daily_returns.csv',index_col=0,parse_dates=True)[ASSETS]
    dev=read(bundle,'v3_candidate_forecasts.csv');selected=read(bundle,'v3_selected_forecasts.csv');panel=read(bundle,'v3_all_model_forecasts.csv')
    by=read(bundle,'v3_candidate_scores_by_etf.csv');scores=read(bundle,'v3_candidate_scores.csv')
    audit=read(bundle,'v3_training_audit.csv');comparison=read(bundle,'v3_model_comparison.csv');cross=read(bundle,'v3_cross_etf_comparison.csv')
    paired=read(bundle,'v3_qlike_differences.csv');ci=read(bundle,'v3_qlike_uncertainty.csv');regimes=read(bundle,'v3_regime_comparison.csv')
    expected=[]
    for period,start,end in [('validation','2018-01-01','2021-01-01'),('test','2021-01-01','2026-10-01')]:
        positions=np.flatnonzero((returns.index>=start)&(returns.index<end))
        for k in range(0,len(positions)-20,21):
            first=positions[k];last=positions[k+20]
            phase='test' if period=='test' else 'development' if k//21<24 else 'confirmation'
            expected.append(dict(period=period,phase=phase,forecast_date=returns.index[first-1],target_start_date=returns.index[first],horizon_end_date=returns.index[last],first=int(first),stop=int(last+1)))
    assert len(expected)==104 and len(dev)==768 and len(selected)==416 and len(audit)==1088 and len(panel)==2080
    assert selected.candidate.eq(chosen).all() and selected.status.eq('ok').all()
    for b in expected:
        g=panel[panel.forecast_date==b['forecast_date']]
        assert len(g)==20 and g.phase.eq(b['phase']).all() and g.target_start_date.eq(b['target_start_date']).all() and g.horizon_end_date.eq(b['horizon_end_date']).all()
        for etf in ASSETS:
            rv=sum(float(v)**2 for v in returns[etf].iloc[b['first']:b['stop']])/21
            check(g[g.etf==etf].realised_variance,rv,'all_targets',atol=1e-18)
    baseline=read(m3,'ml_v2_all_model_forecasts.csv')
    keys=['period','etf','forecast_date','target_start_date','horizon_end_date','model']
    a=panel[panel.model!=MODEL].sort_values(keys).reset_index(drop=True)
    b=baseline.sort_values(keys).reset_index(drop=True)
    assert a[keys].equals(b[keys]);check(a[['predicted_variance','realised_variance']],b[['predicted_variance','realised_variance']],'unchanged_benchmarks',rtol=0,atol=0)
    # A and B are deliberately the original two v2 parameter configurations.
    old=read(m3,'ml_v2_validation_candidates.csv');mapping={'A':'depth2','B':'depth3'};identical_ab=0
    for row in dev[dev.candidate.isin(mapping)].itertuples(index=False):
        g=old[(old.forecast_date==row.forecast_date)&(old.etf==row.etf)&(old.candidate==mapping[row.candidate])]
        assert len(g)==1
        check(row.predicted_variance,g.predicted_variance.iloc[0],'A_B_reproduce_v2_candidates',rtol=0,atol=0);identical_ab+=1
    for row in audit.itertuples(index=False):
        t=returns.index.get_loc(row.forecast_date)
        assert row.training_rows==t-271 and row.history_observations==t+1
        assert row.last_training_origin==returns.index[t-21] and row.last_training_label_end==row.forecast_date and row.information_end==row.forecast_date
    for row in by.itertuples(index=False):
        g=dev[(dev.candidate==row.candidate)&(dev.etf==row.etf)]
        assert len(g)==24
        if g.status.eq('failed').any():assert not row.eligible and np.isnan(row.qlike)
        else:
            for key,value in losses(g).items():
                if key in ['qlike','mse','mae','bias']:check(getattr(row,key),value,'candidate_'+key)
    for row in scores.itertuples(index=False):
        if row.eligible:check(row.qlike,by[by.candidate==row.candidate].qlike.mean(),'equal_etf_candidate_score')
    reference_choice=scores[scores.eligible].sort_values(['qlike','n_estimators','max_depth','candidate']).candidate.iloc[0]
    assert reference_choice==chosen
    # Independent actual fits: every ETF at first development, first confirmation,
    # first test and final test origins. No hyperparameter search or reselection.
    sample_origins=[expected[0]['forecast_date'],expected[24]['forecast_date'],expected[36]['forecast_date'],expected[-1]['forecast_date']]
    refits=[]
    for origin in sample_origins:
        for etf in ASSETS:
            t=returns.index.get_loc(origin);x,y,current=reference_training(returns[etf].to_numpy(),t)
            fit=XGBRegressor(**params);fit.fit(x,y*10000)
            p=float(fit.predict(current)[0])/10000
            saved=selected[(selected.forecast_date==origin)&(selected.etf==etf)].predicted_variance.iloc[0]
            check(p,saved,'independent_selected_refits',rtol=1e-10,atol=1e-14)
            # Fresh prefix calculation cannot access perturbed observations after t.
            modified=returns[etf].to_numpy().copy();modified[t+1:]*=9
            x2,y2,c2=reference_training(modified,t)
            np.testing.assert_array_equal(x,x2);np.testing.assert_array_equal(y,y2);np.testing.assert_array_equal(current,c2)
            refits.append(dict(origin=str(origin.date()),etf=etf,prediction=p,training_rows=len(y)))
    for row in comparison.itertuples(index=False):
        g=panel[(panel.phase==row.phase)&(panel.etf==row.etf)&(panel.model==row.model)]
        for key,value in losses(g).items():check(getattr(row,key),value,'metric_'+key)
    for row in cross.itertuples(index=False):
        g=comparison[(comparison.phase==row.phase)&(comparison.model==row.model)]
        for key in ['qlike','mse','mae','bias']:check(getattr(row,key),g[key].mean(),'cross_etf_'+key)
    # Independent paired algebra and statsmodels intercept-only HAC, correction on.
    for comparator in ['XGBoost-SquaredError-v2','GARCH11']:
        for phase in ['development','confirmation','test']:
            vectors=[]
            for etf in ASSETS:
                g=panel[(panel.phase==phase)&(panel.etf==etf)]
                v=g[g.model==MODEL].sort_values('forecast_date');base=g[g.model==comparator].sort_values('forecast_date')
                f=v.predicted_variance.to_numpy();b=base.predicted_variance.to_numpy();y=v.realised_variance.to_numpy()
                d=np.log(f/b)+y*(1/f-1/b);vectors.append(d)
                actual=paired[(paired.phase==phase)&(paired.etf==etf)&(paired.comparator==comparator)].sort_values('forecast_date')
                check(actual.qlike_difference,d,'paired_loss_algebra',atol=5e-15)
            for etf,d in [*zip(ASSETS,vectors),('EqualETFMean',np.mean(vectors,axis=0))]:
                fit=sm.OLS(d,np.ones((len(d),1))).fit();se=float(np.sqrt(cov_hac(fit,nlags=3,use_correction=True)[0,0]));mean=float(d.mean())
                row=ci[(ci.phase==phase)&(ci.etf==etf)&(ci.comparator==comparator)].iloc[0]
                check([row.mean_difference,row.standard_error,row.ci_lower,row.ci_upper],
                      [mean,se,mean-norm.ppf(.975)*se,mean+norm.ppf(.975)*se],'HAC_statsmodels',atol=5e-15)
                if se>1e-14:
                    p=float(2*norm.sf(abs(mean/se)));check([row.p_value_approx,row.p_value_bonferroni],[p,min(10*p,1)],'HAC_pvalues',atol=1e-12)
                check([row.family_ci_lower,row.family_ci_upper],[mean-norm.ppf(.9975)*se,mean+norm.ppf(.9975)*se],'HAC_family_intervals',atol=5e-15)
    for row in regimes.itertuples(index=False):
        g=panel[(panel.phase==row.phase)&(panel.etf==row.etf)&(panel.model==row.model)]
        mask=252*g.realised_variance.to_numpy()>=.20**2
        group=g[mask if row.regime=='high_ge_20pct' else ~mask]
        assert row.blocks==len(group) and row.scored==bool(len(group))
        if len(group):
            for key,value in losses(group).items():check(getattr(row,key),value,'regime_'+key)
    # Temporal seals: protocol before development; selection before confirmation;
    # confirmation published before test starts. Old source identity stays intact.
    protocol=json.loads((bundle/'reports/v3_protocol.json').read_text())
    phase_records={}
    for phase in ['development','confirmation','test']:
        checkpoint,_=verify_run(OUT,'v3_'+phase)
        phase_records[phase]=json.loads((checkpoint/f'reports/checkpoints/{phase}/manifest.json').read_text())
        assert sha256(checkpoint/'completion.json')==manifest['checkpoint_completion_sha256'][phase]
    timestamp=lambda s:pd.Timestamp(s)
    assert timestamp(protocol['frozen_at_utc'])<=timestamp(phase_records['development']['phase_started_at_utc'])
    assert timestamp(phase_records['development']['completed_at_utc'])<=timestamp(selection['frozen_at_utc'])<=timestamp(phase_records['confirmation']['phase_started_at_utc'])
    assert timestamp(phase_records['confirmation']['completed_at_utc'])<=timestamp(phase_records['test']['phase_started_at_utc'])
    original=json.loads((ROOT/'audit/xgboost_v3_prior_artifacts.json').read_text())
    for name,digest in original.items():assert sha256(ROOT/name)==digest,name
    assert source_identity()==json.loads((ROOT/'reports/decisions/m5_backtest_configuration.json').read_text())['source_identity']
    result=dict(status='passed',numerical_comparisons=checks,independent_fresh_selected_fits=len(refits),
                identical_A_B_predictions=identical_ab,audited_fit_maturity_rows=len(audit),
                preserved_prior_files=len(original),verified_final_artifacts=len(inventory['artifacts']),
                maximum_absolute_discrepancies=maximum,reference_fits=refits,
                selection=chosen,temporal_freezes_verified=True,
                method='independent prefix feature/label loops, fresh XGBRegressor fits, direct scoring and statsmodels HAC')
    (ROOT/'audit/xgboost_v3_reference_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['maximum_absolute_discrepancies','reference_fits']},indent=2))
    print('Maximum independent fit discrepancy',maximum['independent_selected_refits'])


if __name__=='__main__':main()
