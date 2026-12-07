"""Independent M4 arithmetic and active-face enumeration; no production risk imports.

Integrity helper reuse is deliberate. Correlations, covariance, all optima, portfolio
risk, contributions, concentration and target changes are reconstructed here.
No future realised targets or investment-return performance are evaluated.
"""
from pathlib import Path
from itertools import product
import hashlib,json
import numpy as np
import pandas as pd
from portfolio_risk.publication import verify_run

ROOT=Path(__file__).resolve().parents[1]
ASSETS=['SPY','TLT','GLD','VNQ']
MODELS=['Historical252','EWMA094','GARCH11','XGBoost-SquaredError-v2']
STRATEGY_MODELS=dict(zip(['Historical252MinVariance','EWMAMinVariance','GARCHMinVariance','XGBoostMinVariance'],MODELS))
STRATEGIES=['EqualWeight','InverseHistoricalVolatility',*STRATEGY_MODELS]
checks=0
maxima={}


def check(actual,expected,name,rtol=1e-10,atol=1e-14):
    global checks
    a=np.asarray(actual,dtype=float);b=np.asarray(expected,dtype=float)
    np.testing.assert_allclose(a,b,rtol=rtol,atol=atol,err_msg=name)
    maxima[name]=max(maxima.get(name,0.),float(np.max(np.abs(a-b))))
    checks+=1


def active_face_solution(sigma):
    """Enumerate all 3^4 bound/free faces and solve equality-constrained KKT systems.

    SPD covariance makes each face's stationary point its unique minimum. Taking
    the minimum feasible candidate across every face is a second global method.
    It does not call scipy.optimize or the production solver/cap implementation.
    """
    a=sigma/np.diag(sigma).max()
    candidates=[]
    for state in product([0,1,2],repeat=4):  # lower bound, free, upper bound
        free=np.flatnonzero(np.array(state)==1);fixed=np.flatnonzero(np.array(state)!=1)
        w=np.where(np.array(state)==2,.4,0.)
        if not len(free):continue
        k=len(free)
        system=np.block([[a[np.ix_(free,free)],np.ones((k,1))],[np.ones((1,k)),np.zeros((1,1))]])
        rhs=np.r_[-a[np.ix_(free,fixed)]@w[fixed],1-w[fixed].sum()]
        w[free]=np.linalg.solve(system,rhs)[:-1]
        if np.min(w)>=-1e-12 and np.max(w)<=.4+1e-12 and abs(w.sum()-1)<1e-12:
            candidates.append((float(w@a@w),w))
    if not candidates:raise AssertionError('No feasible independent face solution')
    return min(candidates,key=lambda item:item[0])[1]


def proportional_reference(sd):
    """Independent scalar bisection of sum(min(.4,k/sd))-1, no production water filling."""
    lo=0.;hi=float(sd.max())
    while np.minimum(.4,hi/sd).sum()<1:hi*=2
    for _ in range(100):
        middle=(lo+hi)/2
        if np.minimum(.4,middle/sd).sum()<1:lo=middle
        else:hi=middle
    return np.minimum(.4,(lo+hi)/2/sd)


def read(bundle,name):
    frame=pd.read_csv(bundle/'reports'/name,float_precision='round_trip')
    for c in ['forecast_date','target_start_date','horizon_end_date','previous_forecast_date']:
        if c in frame:frame[c]=pd.to_datetime(frame[c])
    return frame


def main():
    m1,_=verify_run(ROOT,'milestone1');m3,_=verify_run(ROOT,'milestone3_v2');m4,record=verify_run(ROOT,'milestone4')
    prices=pd.read_csv(ROOT/'data/raw/etf_prices.csv',index_col=0,parse_dates=True,float_precision='round_trip')
    raw=(ROOT/'data/raw/etf_prices.csv').read_bytes()
    metadata=json.loads((ROOT/'data/raw/etf_prices.metadata.json').read_text())
    assert hashlib.sha256(raw).hexdigest()==metadata['sha256']
    returns=pd.DataFrame(prices[ASSETS].to_numpy()[1:]/prices[ASSETS].to_numpy()[:-1]-1,
                         index=prices.index[1:],columns=ASSETS)
    stored_returns=pd.read_csv(m1/'data/processed/daily_returns.csv',index_col=0,parse_dates=True,float_precision='round_trip')
    check(stored_returns[ASSETS],returns,'verified_returns')
    forecasts=pd.read_csv(m3/'reports/ml_v2_all_model_forecasts.csv',
        usecols=['period','forecast_date','target_start_date','horizon_end_date','etf','model','predicted_variance'],
        parse_dates=['forecast_date','target_start_date','horizon_end_date'],float_precision='round_trip')
    tables={name:read(m4,'m4_'+name+'.csv') for name in ['target_weights','predicted_risk','risk_contributions',
              'covariances','correlations','matrix_diagnostics','optimisation_diagnostics','allocation_summary','predicted_risk_summary']}
    weights=tables['target_weights'];risk=tables['predicted_risk'];rc=tables['risk_contributions']
    origins=[]
    for period,start,end in [('validation','2018-01-01','2021-01-01'),('test','2021-01-01','2026-10-01')]:
        positions=np.flatnonzero((returns.index>=start)&(returns.index<end))
        for pos in range(0,len(positions)-20,21):
            first=positions[pos];stop=positions[pos+20]
            origins.append((period,returns.index[first-1],returns.index[first],returns.index[stop]))
    assert len(origins)==104
    previous={}
    representative=[]
    for period,origin,start,end in origins:
        history=returns.loc[:origin].iloc[-252:]
        assert len(history)==252 and history.index[-1]==origin
        x=history.to_numpy();centered=x-x.mean(axis=0)
        sums=np.sum(centered**2,axis=0)
        corr=np.empty((4,4))
        for i in range(4):
            for j in range(4):corr[i,j]=np.dot(centered[:,i],centered[:,j])/np.sqrt(sums[i]*sums[j])
        shrunk=.9*corr+.1*np.eye(4)
        for kind,matrix in [('raw_correlation',corr),('shrunk_correlation',shrunk)]:
            saved=tables['correlations'];saved=saved[(saved.forecast_date==origin)&(saved.matrix_type==kind)]
            actual=saved.pivot(index='row_etf',columns='column_etf',values='value').loc[ASSETS,ASSETS].to_numpy()
            check(actual,matrix,'correlation_'+kind)
        wrows=weights[(weights.forecast_date==origin)&(weights.period==period)]
        ws={s:wrows[wrows.strategy==s].set_index('etf').loc[ASSETS,'weight'].to_numpy() for s in STRATEGIES}
        for s,w in ws.items():
            assert np.isfinite(w).all() and min(w)>=-1e-9 and max(w)<=.4+1e-9
            check(w.sum(),1,'weight_sums')
            subset=wrows[wrows.strategy==s]
            check(subset.herfindahl,w@w,'concentration_hhi')
            check(subset.effective_assets,1/(w@w),'effective_assets')
            check(subset.maximum_weight,max(w),'maximum_weight')
            if s in previous:
                delta=w-previous[s]
                check(subset.set_index('etf').loc[ASSETS,'target_weight_change'],delta,'target_changes')
                check(subset.l1_target_change,np.abs(delta).sum(),'l1_changes')
                check(subset.half_l1_target_change,np.abs(delta).sum()/2,'half_l1_changes')
            else:assert subset.target_weight_change.isna().all() and subset.half_l1_target_change.isna().all()
            previous[s]=w
        check(ws['EqualWeight'],np.full(4,.25),'equal_weight')
        check(ws['InverseHistoricalVolatility'],proportional_reference(np.sqrt(sums/251)),'inverse_vol_weights')
        for model in MODELS:
            f=forecasts[(forecasts.forecast_date==origin)&(forecasts.model==model)]
            assert f.target_start_date.eq(start).all() and f.horizon_end_date.eq(end).all()
            v=f.set_index('etf').loc[ASSETS,'predicted_variance'].to_numpy()
            sigma=np.empty((4,4))
            for i in range(4):
                for j in range(4):sigma[i,j]=shrunk[i,j]*np.sqrt(v[i])*np.sqrt(v[j])
            saved=tables['covariances'];saved=saved[(saved.forecast_date==origin)&(saved.model==model)]
            actual=saved.pivot(index='row_etf',columns='column_etf',values='daily_covariance').loc[ASSETS,ASSETS].to_numpy()
            check(actual,sigma,'covariance_reconstruction')
            check(np.diag(actual),v,'variance_diagonal')
            assert np.linalg.eigvalsh(sigma)[0]>0
            diag=tables['matrix_diagnostics'];diag=diag[(diag.forecast_date==origin)&(diag.model==model)].iloc[0]
            check(diag.minimum_eigenvalue,np.linalg.eigvalsh(sigma)[0],'minimum_eigenvalues')
            check(diag.condition_number,np.linalg.cond(sigma),'condition_numbers')
            strategy=next(s for s,m in STRATEGY_MODELS.items() if m==model)
            refw=active_face_solution(sigma);w=ws[strategy]
            check(w,refw,'independent_optimal_weights',rtol=0,atol=2e-6)
            check(w@sigma@w,refw@sigma@refw,'independent_optimal_variance',rtol=2e-9,atol=1e-16)
            for s,comparison in ws.items():assert w@sigma@w<=comparison@sigma@comparison+1e-7*v.max()
            if origin in [origins[0][1],origins[36][1],origins[-1][1]]:
                representative.append(dict(origin=str(origin.date()),model=model,reference_weights=refw.tolist(),daily_variance=float(refw@sigma@refw)))
            for s,w in ws.items():
                r=risk[(risk.forecast_date==origin)&(risk.strategy==s)&(risk.risk_model==model)].iloc[0]
                contributions=np.array([w[i]*sum(sigma[i,j]*w[j] for j in range(4)) for i in range(4)])
                variance=sum(w[i]*sigma[i,j]*w[j] for i in range(4) for j in range(4))
                check(r.daily_variance,variance,'daily_portfolio_variance')
                check(r.annualised_volatility,np.sqrt(252*variance),'annualised_volatility')
                saved=rc[(rc.forecast_date==origin)&(rc.strategy==s)&(rc.risk_model==model)].set_index('etf').loc[ASSETS]
                check(saved.variance_contribution,contributions,'variance_contributions')
                check(saved.percentage_risk_contribution,100*contributions/variance,'percentage_contributions')
                check(saved.variance_contribution.sum(),variance,'contribution_identity')
    for (period,strategy,etf),g in weights.groupby(['period','strategy','etf']):
        row=tables['allocation_summary'];row=row[(row.period==period)&(row.strategy==strategy)&(row.etf==etf)].iloc[0]
        check([row.average_weight,row.weight_std,row.minimum_weight,row.maximum_weight],
              [g.weight.mean(),g.weight.std(ddof=1),g.weight.min(),g.weight.max()],'allocation_summary')
    original=json.loads((ROOT/'audit/milestone4_prior_artifacts.json').read_text())
    for name,digest in original.items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    result=dict(status='passed',numerical_comparisons=checks,origins=len(origins),independent_optima=4*len(origins),
                preserved_prior_artifacts=len(original),maximum_absolute_discrepancies=maxima,
                representative_cases=representative,verified_output_artifacts=len(record['artifacts']),
                method='direct arithmetic and exhaustive 81-face equality-constrained KKT enumeration')
    (ROOT/'audit/milestone4_reference_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['maximum_absolute_discrepancies','representative_cases']},indent=2))
    print('Maximum optimal-weight difference:',maxima['independent_optimal_weights'])
    print('Maximum optimal-variance difference:',maxima['independent_optimal_variance'])


if __name__=='__main__':main()
