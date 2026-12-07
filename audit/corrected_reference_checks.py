"""Separate mathematical/reference audit; does not import project calculation code."""
from pathlib import Path
import hashlib,json,math,os
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[1]/'.cache/matplotlib'))
import numpy as np
import pandas as pd
import exchange_calendars as xcals
from arch import arch_model
from xgboost import XGBRegressor
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_hac
from scipy.stats import norm

ROOT=Path(__file__).resolve().parents[1]
checks=[]

def equal(a,b,label,rtol=1e-9,atol=1e-13):
    np.testing.assert_allclose(a,b,rtol=rtol,atol=atol,equal_nan=True)
    checks.append(label)


def read(path,dates=False,roundtrip=False):
    return pd.read_csv(ROOT/path,index_col=0,parse_dates=dates,
                       **({'float_precision':'round_trip'} if roundtrip else {}))

p=read('data/raw/etf_prices.csv',True)
r=read('data/processed/daily_returns.csv',True)
meta=json.loads((ROOT/'data/raw/etf_prices.metadata.json').read_text())
assert hashlib.sha256((ROOT/'data/raw/etf_prices.csv').read_bytes()).hexdigest()==meta['sha256']
expected=xcals.get_calendar('XNYS',start='2010-01-01',end='2026-10-01').sessions
expected=expected[expected<'2026-10-01']
assert p.index.equals(expected) and not p.isna().any().any() and (p>0).all().all()
assert r.index.equals(p.index[1:]) and not r.isna().any().any()
raw_r=p.to_numpy()[1:]/p.to_numpy()[:-1]-1
assert np.isfinite(raw_r).all()
equal(raw_r,r.to_numpy(),'all 42100 simple return values')
portfolio=np.sum(raw_r/10,axis=1)
equal(read('data/processed/portfolio_returns.csv',True).iloc[:,0],portfolio,'daily constant weights')
all_r=np.column_stack([raw_r,portfolio])
summary=read('reports/risk_summary.csv')
for j,name in enumerate(list(p.columns)+['EqualWeight']):
    x=all_r[:,j];n=len(x)
    expected_metrics=[np.prod(1+x)**(252/n)-1,np.sqrt(np.sum((x-x.mean())**2)/(n-1))*np.sqrt(252)]
    losses=-x
    for c in [.95,.99]:
        q=np.quantile(losses,c,method='inverted_cdf')
        # Independent CVaR positive-part representation, handles fractional mass/ties.
        es=q+np.maximum(losses-q,0).sum()/(n*(1-c))
        expected_metrics.extend([q,es])
    w=np.r_[1.,np.cumprod(1+x)]
    dd=w/np.maximum.accumulate(w)-1
    expected_metrics.append(dd.min())
    equal(summary.loc[name],expected_metrics,f'{name} all risk metrics')
wealth=np.r_[1.,np.cumprod(1+portfolio)]
equal(read('data/processed/portfolio_wealth.csv',True).iloc[:,0],wealth,'wealth with initial capital')
equal(read('data/processed/portfolio_drawdown.csv',True).iloc[:,0],(wealth/np.maximum.accumulate(wealth)-1)[1:],'drawdown peaks')
centered=raw_r-raw_r.mean(axis=0)
cov=252*(centered.T@centered)/(len(raw_r)-1)
equal(read('reports/annualised_covariance.csv'),cov,'covariance centered matrix product')
equal(read('reports/correlation.csv'),cov/np.sqrt(np.outer(np.diag(cov),np.diag(cov))),'correlations')
rolling=np.full_like(raw_r,np.nan)
for i in range(20,len(raw_r)):
    a=raw_r[i-20:i+1]
    rolling[i]=np.sqrt(np.sum((a-a.mean(axis=0))**2,axis=0)/20)*np.sqrt(252)
equal(read('data/processed/rolling_volatility.csv',True),rolling,'every trailing window')
assert np.linalg.eigvalsh(cov).min()>0

# Independently construct both period block schedules.
blocks=[]
for period,start,end in [('validation','2018-01-01','2021-01-01'),('test','2021-01-01','2026-10-01')]:
    positions=[i for i,d in enumerate(r.index) if pd.Timestamp(start)<=d<pd.Timestamp(end)]
    for k in range(len(positions)//21):
        first=positions[k*21];last=positions[k*21+20]
        blocks.append((period,r.index[first-1],first,last+1))
assert sum(b[0]=='validation' for b in blocks)==36 and sum(b[0]=='test' for b in blocks)==68
f=pd.read_csv(ROOT/'reports/volatility_forecasts.csv',parse_dates=['forecast_date','target_start_date','horizon_end_date'],float_precision='round_trip')
d=pd.read_csv(ROOT/'reports/garch_diagnostics.csv',parse_dates=['forecast_date'],float_precision='round_trip')
assert len(f)==1248 and len(d)==416
for period,date,first,stop in blocks:
    subset=f[(f.period==period)&(f.forecast_date==date)]
    assert len(subset)==12
    assert subset.target_start_date.eq(r.index[first]).all() and subset.horizon_end_date.eq(r.index[stop-1]).all()
    for etf in ['SPY','TLT','GLD','VNQ']:
        x=r[etf].to_numpy();hist=x[:first]
        target=sum(float(v)**2 for v in x[first:stop])/21
        group=subset[subset.etf==etf].set_index('model')
        equal(group.realised_variance,target,'target '+etf+' '+str(date))
        equal(group.loc['Historical252','predicted_variance'],np.dot(hist[-252:],hist[-252:])/252,'historical '+etf+' '+str(date))
        state=np.dot(hist[:252],hist[:252])/252
        for shock in hist[252:]:state=.94*state+.06*shock*shock
        equal(group.loc['EWMA094','predicted_variance'],state,'EWMA '+etf+' '+str(date))
        fitrow=d[(d.forecast_date==date)&(d.etf==etf)].iloc[0]
        assert fitrow.history_observations==first and fitrow.convergence_flag==0
        path=[fitrow.h1_daily_variance]
        for j in range(20):path.append(fitrow.omega_decimal_variance+(fitrow.alpha+fitrow.beta)*path[-1])
        equal(fitrow[[f'h{j}_daily_variance' for j in range(1,22)]].to_numpy(dtype=float),path,'GARCH recursion '+etf+' '+str(date))
        equal(group.loc['GARCH11','predicted_variance'],sum(path)/21,'GARCH mean '+etf+' '+str(date))
# Direct library refits: fresh slices and manual analytical recursion, not project functions.
garch_references=[]
selected=[blocks[0],next(b for b in blocks if b[0]=='test'),blocks[-1]]
for period,date,first,stop in selected:
    for etf in ['SPY','TLT','GLD','VNQ']:
        hist=100*r[etf].iloc[:first].to_numpy()
        fit=arch_model(hist,mean='Zero',vol='GARCH',p=1,o=0,q=1,dist='normal',rescale=False).fit(
            disp='off',options={'maxiter':2000,'ftol':1e-9})
        assert fit.convergence_flag==0
        omega,a,b=fit.params.to_numpy()
        path=[(omega+a*hist[-1]**2+b*fit.conditional_volatility[-1]**2)/10000]
        for j in range(20):path.append(omega/10000+(a+b)*path[-1])
        original=f[(f.etf==etf)&(f.forecast_date==date)&(f.model=='GARCH11')].iloc[0].predicted_variance
        equal(np.mean(path),original,'independent GARCH refit '+etf+' '+str(date),rtol=1e-7)
        garch_references.append({'etf':etf,'date':str(date.date()),'variance':np.mean(path)})

# Independent XGB training datasets: loops on a truncated known-only prefix.
freeze=json.loads((ROOT/'reports/ml_v2_frozen_configuration.json').read_text())
ml=pd.read_csv(ROOT/'reports/ml_v2_forecasts.csv',parse_dates=['forecast_date'],float_precision='round_trip')
feature_names=['variance_5','variance_21','variance_63','variance_252','absolute_return','squared_return','ewma_094','downside_variance_21']
xgb_references=[]
for period,date,first,stop in selected:
    for etf in ['SPY','TLT','GLD','VNQ']:
        known=r[etf].iloc[:first].to_numpy();t=len(known)-1
        state=float(np.mean(known[:252]**2));matrix={}
        for s in range(251,t+1):
            if s>251:state=.94*state+.06*known[s]**2
            row=[float(np.mean(known[s-w+1:s+1]**2)) for w in [5,21,63,252]]
            row += [abs(known[s]),known[s]**2,state,float(np.mean(np.minimum(known[s-20:s+1],0)**2))]
            matrix[s]=row
        train_positions=list(range(251,t-21+1))
        x=pd.DataFrame([matrix[s] for s in train_positions],columns=feature_names)
        y=np.array([sum(float(v)**2 for v in known[s+1:s+22])/21 for s in train_positions])
        assert train_positions[-1]+21==t and (y>0).all()
        cfg=freeze['specification']['selected_parameters'][etf]
        # Selected validation rows must use that ETF's selected config as well.
        estimator=XGBRegressor(**cfg).fit(x,y*10000)
        pred=float(estimator.predict(pd.DataFrame([matrix[t]],columns=feature_names))[0])/10000
        original=ml[(ml.forecast_date==date)&(ml.etf==etf)].iloc[0].predicted_variance
        equal(pred,original,'independent XGB fit '+etf+' '+str(date),rtol=1e-6,atol=1e-13)
        xgb_references.append({'etf':etf,'date':str(date.date()),'training_rows':len(x),'prediction':pred,'original':original})

# Independently recompute all losses and HAC tables using separate statsmodels OLS.
full=pd.read_csv(ROOT/'reports/ml_v2_all_model_forecasts.csv',float_precision='round_trip')
comparison=pd.read_csv(ROOT/'reports/ml_v2_model_comparison.csv')
for row in comparison.itertuples(index=False):
    g=full[(full.period==row.period)&(full.etf==row.etf)&(full.model==row.model)]
    y=g.realised_variance.to_numpy();p_hat=g.predicted_variance.to_numpy()
    scores=[np.mean(np.log(p_hat)+y/p_hat),np.mean((p_hat-y)**2),np.mean(abs(p_hat-y)),np.mean(p_hat-y)]
    equal([row.qlike,row.mse,row.mae,row.bias],scores,'metrics '+row.period+row.etf+row.model)
key=['period','etf','forecast_date','horizon_end_date']
w=full.pivot(index=key,columns='model',values='predicted_variance')
y=full.drop_duplicates(key).set_index(key).realised_variance
w['paired_d']=np.log(w["XGBoost-SquaredError-v2"]/w.GARCH11)+y*(1/w["XGBoost-SquaredError-v2"]-1/w.GARCH11)
uncertainty=pd.read_csv(ROOT/'reports/ml_v2_qlike_uncertainty.csv')
for row in uncertainty.itertuples(index=False):
    part=w.xs(row.period,level='period')
    if row.etf=='EqualETFMean':values=part.paired_d.groupby('forecast_date').mean().sort_index().to_numpy()
    else:values=part.xs(row.etf,level='etf').sort_index().paired_d.to_numpy()
    ols=sm.OLS(values,np.ones((len(values),1))).fit()
    se=float(np.sqrt(cov_hac(ols,nlags=row.hac_lags,use_correction=True)[0,0]))
    mean=values.mean();z=mean/se;prob=2*norm.sf(abs(z))
    equal([row.mean_difference,row.standard_error,row.ci_lower,row.ci_upper,row.p_value_approx,row.p_value_bonferroni],
          [mean,se,mean-1.959963984540054*se,mean+1.959963984540054*se,prob,min(5*prob,1)],'HAC '+row.period+row.etf+str(row.hac_lags))
# Additional prespecified reporting sensitivity: inspect L=0..12, never change production bandwidth.
lag_sensitivity=[]
for name in ['SPY','TLT','GLD','VNQ','EqualETFMean']:
    part=w.xs('test',level='period')
    values=(part.paired_d.groupby('forecast_date').mean().sort_index().to_numpy() if name=='EqualETFMean'
            else part.xs(name,level='etf').sort_index().paired_d.to_numpy())
    for lag in range(13):
        se=float(np.sqrt(cov_hac(sm.OLS(values,np.ones((len(values),1))).fit(),nlags=lag,use_correction=True)[0,0]))
        lag_sensitivity.append({'etf':name,'lag':lag,'mean':values.mean(),'se':se,'p':float(2*norm.sf(abs(values.mean()/se)))})
# Jensen illustration, not a fitted correction: constant feature target distribution.
jensen={'variances':[1e-4,9e-4],'arithmetic_mean':5e-4,'exp_mean_log':float(np.exp(np.mean(np.log([1e-4,9e-4]))))}
result=dict(check_count=len(checks),checks=checks,price_rows=len(p),return_rows=len(r),
            portfolio_summary=summary.loc['EqualWeight'].to_dict(),covariance_condition=float(np.linalg.cond(cov)),
            garch_reference_fits=garch_references,xgb_reference_fits=xgb_references,
            test_hac=uncertainty[(uncertainty.period=='test')&uncertainty.primary].to_dict('records'),
            lag_sensitivity=lag_sensitivity,jensen_example=jensen)
(ROOT/'audit/corrected_reference_results.json').write_text(json.dumps(result,indent=2)+'\n')
print('REFERENCE CHECKS PASSED',len(checks),'GARCH refits',len(garch_references),'independent XGB datasets/fits',len(xgb_references))
