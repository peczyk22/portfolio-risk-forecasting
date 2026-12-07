"""Independent adjusted-price-unit accounting, analytic fee roots and metric checks.

No imports from production backtest, portfolio-risk or risk-metric modules. Canonical
publication verification and arch's independent bootstrap resampler are explicit reuse.
"""
from pathlib import Path
from itertools import product
import hashlib,json
import numpy as np
import pandas as pd
from arch.bootstrap import MovingBlockBootstrap
from portfolio_risk.publication import verify_run,sha256

ROOT=Path(__file__).resolve().parents[1]
ASSETS=['SPY','TLT','GLD','VNQ']
STRATEGIES=['EqualWeight','InverseHistoricalVolatility','Historical252MinVariance','EWMAMinVariance','GARCHMinVariance','XGBoostMinVariance']
PAIRS=[('GARCHMinVariance','EqualWeight'),('GARCHMinVariance','Historical252MinVariance'),
       ('XGBoostMinVariance','GARCHMinVariance'),('EWMAMinVariance','Historical252MinVariance')]
checks=0;maxima={}


def check(actual,expected,name,rtol=5e-12,atol=5e-14):
    global checks
    a=np.asarray(actual,dtype=float);b=np.asarray(expected,dtype=float)
    np.testing.assert_allclose(a,b,rtol=rtol,atol=atol,err_msg=name)
    maxima[name]=max(maxima.get(name,0.),float(np.max(np.abs(a-b))))
    checks+=1


def read(bundle,name):
    f=pd.read_csv(bundle/'reports'/name,float_precision='round_trip')
    for c in ['date','forecast_date','target_start_date','horizon_end_date','executed_target_origin',
              'return_target_origin','active_target_origin','holding_return_start','holding_return_end']:
        if c in f:f[c]=pd.to_datetime(f[c])
    return f


def fee_solution(h,cash,target,c):
    """Enumerate 16 trade sign regions; solve each region's scalar linear budget.

    z+c*(a*z-b)=W, a=sum(sign_i*w_i), b=sum(sign_i*h_i).
    This uses no root finder and shares no production fee code.
    """
    before=float(sum(h)+cash)
    if c==0:return before
    for signs in product([-1.,1.],repeat=4):
        s=np.array(signs);after=(before+c*float(s@h))/(1+c*float(s@target))
        delta=target*after-h
        if after>0 and after<=before+1e-13 and np.min(s*delta)>=-1e-13*before:
            return after
    raise AssertionError('No analytic fee region found')


def reference_path(prices,instructions,bps):
    q=np.zeros(4);cash=1.;wealth=1.;c=bps/10000;rows=[];holdings=[];active=pd.NaT
    for date,price in prices.iterrows():
        p=price.to_numpy();before=wealth;pre=q*p;prewealth=float(sum(pre)+cash)
        gross=prewealth/before-1;earning=active
        if date in instructions:
            origin,w=instructions[date]
            z=fee_solution(pre,cash,w,c)
            newq=w*z/p
            traded=(newq-q)*p
            purchase=sum(max(x,0.) for x in traded);sale=sum(max(-x,0.) for x in traded)
            fee=c*(purchase+sale);q=newq;cash=0.;active=origin
        else:traded=np.zeros(4);purchase=sale=fee=0.
        post=q*p;wealth=float(sum(post)+cash)
        rows.append(dict(date=date,beginning_wealth=before,wealth_after_market=prewealth,gross_return=gross,
                         ending_wealth=wealth,net_return=wealth/before-1,transaction_cost=fee,
                         purchases=purchase,sales=sale,traded_notional=purchase+sale,
                         two_sided_turnover=(purchase+sale)/prewealth,half_notional_turnover=(purchase+sale)/(2*prewealth),
                         cost_fraction_pretrade=fee/prewealth,cost_fraction_beginning=fee/before,
                         rebalance=date in instructions,return_target_origin=earning,active_target_origin=active,
                         posttrade_herfindahl=float(sum((post/wealth)**2)+(cash/wealth)**2),maximum_etf_weight=float(max(post/wealth))))
        for i,e in enumerate(ASSETS):holdings.append(dict(date=date,etf=e,pretrade_holding=pre[i],
            pretrade_weight=pre[i]/prewealth,posttrade_holding=post[i],posttrade_weight=post[i]/wealth,traded_dollars=traded[i]))
    return pd.DataFrame(rows),pd.DataFrame(holdings)


def arithmetic_metrics(g):
    r=g.net_return.to_numpy();n=len(r);wealth=np.cumprod(1+r);peak=np.maximum.accumulate(np.r_[1.,wealth])[1:]
    sd=np.sqrt(sum((r-r.mean())**2)/(n-1));vol=sd*np.sqrt(252)
    output=dict(total_return=wealth[-1]-1,ending_wealth_from_subperiod_one=wealth[-1],
                annualised_growth=wealth[-1]**(252/n)-1,annualised_volatility=vol,
                sharpe_zero_rf=np.sqrt(252)*r.mean()/sd,maximum_drawdown=min(wealth/peak-1),
                total_transaction_cost=g.transaction_cost.sum(),fees_over_subperiod_initial_wealth=g.transaction_cost.sum()/g.beginning_wealth.iloc[0],
                two_sided_turnover=g.two_sided_turnover.sum(),half_notional_turnover=g.half_notional_turnover.sum(),
                average_herfindahl=g.posttrade_herfindahl.mean(),maximum_herfindahl=g.posttrade_herfindahl.max(),
                maximum_etf_weight=g.maximum_etf_weight.max(),continuous_ending_wealth=g.ending_wealth.iloc[-1],
                number_of_rebalances=g.rebalance.sum())
    losses=np.sort(-r)
    for confidence,label in [(.95,'95'),(.99,'99')]:
        quantile=losses[int(np.ceil(n*confidence))-1]
        es=quantile+sum(max(v-quantile,0.) for v in losses)/(n*(1-confidence))
        output['daily_var_'+label]=quantile;output['daily_es_'+label]=es
    return output


def main():
    m4,_=verify_run(ROOT,'milestone4');m5,record=verify_run(ROOT,'milestone5')
    prices=pd.read_csv(ROOT/'data/raw/etf_prices.csv',index_col=0,parse_dates=True,float_precision='round_trip')[ASSETS]
    metadata=json.loads((ROOT/'data/raw/etf_prices.metadata.json').read_text())
    assert sha256(ROOT/'data/raw/etf_prices.csv')==metadata['sha256']
    targets=read(m4,'m4_target_weights.csv');predicted=read(m4,'m4_predicted_risk.csv')
    daily=read(m5,'m5_daily_accounting.csv');holdings=read(m5,'m5_holdings.csv')
    summary=read(m5,'m5_performance_summary.csv');path=read(m5,'m5_period_paths.csv')
    fixed=read(m5,'m5_forecast_risk_diagnostics.csv');calibration=read(m5,'m5_forecast_risk_summary.csv')
    held=read(m5,'m5_holding_intervals.csv');uncertainty=read(m5,'m5_volatility_uncertainty.csv');draws=read(m5,'m5_bootstrap_draws.csv')
    start=targets.target_start_date.min();end=targets.horizon_end_date.max();dates=prices.index
    window=prices.loc[start:end];returns=prices.to_numpy()[1:]/prices.to_numpy()[:-1]-1
    returns=pd.DataFrame(returns,index=prices.index[1:],columns=ASSETS)
    originals=[]
    for strategy in STRATEGIES:
        instructions={}
        t=targets[targets.strategy==strategy]
        for origin,g in t.groupby('forecast_date'):
            execution=dates[dates.get_loc(origin)+1]
            instructions[execution]=(origin,g.set_index('etf').loc[ASSETS,'weight'].to_numpy())
        for bps in [0,5,10,20]:
            ref,positions=reference_path(window,instructions,bps)
            ref['period']=np.where(ref.date<'2021-01-01','validation','test');ref['strategy']=strategy;ref['cost_bps']=bps
            originals.append(ref)
            saved=daily[(daily.strategy==strategy)&(daily.cost_bps==bps)].sort_values('date')
            assert len(saved)==2184 and saved.date.tolist()==window.index.tolist()
            assert saved.rebalance.tolist()==ref.rebalance.tolist()
            pd.testing.assert_series_equal(saved.return_target_origin.reset_index(drop=True),ref.return_target_origin,check_names=False)
            assert saved.rebalance.sum()==104
            for c in ['beginning_wealth','wealth_after_market','gross_return','ending_wealth','net_return','transaction_cost',
                      'purchases','sales','traded_notional','two_sided_turnover','half_notional_turnover',
                      'cost_fraction_pretrade','cost_fraction_beginning','posttrade_herfindahl','maximum_etf_weight']:
                check(saved[c],ref[c],'daily_'+c)
            pos=holdings[(holdings.strategy==strategy)&(holdings.cost_bps==bps)].set_index(['date','etf']).sort_index()
            p=positions.set_index(['date','etf']).sort_index()
            for c in ['pretrade_holding','pretrade_weight','posttrade_holding','posttrade_weight','traded_dollars']:
                check(pos[c],p[c],'holdings_'+c)
            check(saved.ending_wealth+saved.transaction_cost,saved.wealth_after_market,'conservation')
            check(np.cumprod(1+saved.net_return),saved.ending_wealth,'whole_path_compounding')
            assert saved.gross_return.iloc[0]==0 and not saved.rebalance.iloc[-1] and saved.transaction_cost.iloc[-1]==0
            for period,g in ref.groupby('period'):
                row=summary[(summary.strategy==strategy)&(summary.cost_bps==bps)&(summary.period==period)].iloc[0]
                for c,v in arithmetic_metrics(g).items():check(row[c],v,'metric_'+c)
                s=path[(path.strategy==strategy)&(path.cost_bps==bps)&(path.period==period)].sort_values('date')
                norm=g.ending_wealth/g.beginning_wealth.iloc[0]
                check(s.subperiod_wealth,norm,'subperiod_normalisation')
                check(s.subperiod_drawdown,norm/np.maximum.accumulate(np.r_[1.,norm])[1:]-1,'subperiod_drawdowns')
            val=ref[ref.period=='validation'];test=ref[ref.period=='test']
            assert test.beginning_wealth.iloc[0]==val.ending_wealth.iloc[-1]
    # Matched, hypothetical constant-mix diagnostic: never the executed strategy.
    fixed_reference=[]
    for (origin,strategy),g in targets.groupby(['forecast_date','strategy']):
        r=returns.loc[g.target_start_date.iloc[0]:g.horizon_end_date.iloc[0]].to_numpy()
        w=g.set_index('etf').loc[ASSETS,'weight'].to_numpy();q=r@w
        saved=fixed[(fixed.forecast_date==origin)&(fixed.strategy==strategy)]
        check(saved.fixed_target_mean_squared_return,np.dot(q,q)/21,'fixed_target_second_moment')
        check(saved.fixed_target_sample_variance,sum((q-q.mean())**2)/20,'fixed_target_sample_variance')
    for (period,strategy,model),g in fixed.groupby(['period','strategy','risk_model']):
        row=calibration[(calibration.period==period)&(calibration.strategy==strategy)&(calibration.risk_model==model)].iloc[0]
        y=g.fixed_target_mean_squared_return.to_numpy();f=g.predicted_daily_variance.to_numpy()
        check([row.qlike,row.mse,row.mae,row.bias],
              [np.mean(np.log(f)+y/f),np.mean((f-y)**2),np.mean(np.abs(f-y)),np.mean(f-y)],'calibration_metrics')
    reconstructed=pd.concat(originals,ignore_index=True)
    for row in held.itertuples(index=False):
        g=reconstructed[(reconstructed.strategy==row.strategy)&(reconstructed.cost_bps==row.cost_bps)&(reconstructed.return_target_origin==row.forecast_date)]
        assert row.holding_sessions==len(g) and row.holding_return_start==g.date.iloc[0] and row.holding_return_end==g.date.iloc[-1]
        assert len(g)==(20 if row.forecast_date==targets.forecast_date.max() else 21)
        check([row.gross_mean_squared_return,row.net_mean_squared_return],[np.mean(g.gross_return**2),np.mean(g.net_return**2)],'actual_holding_intervals')
    # arch independently implements noncircular moving-block index generation.
    rng=np.random.default_rng(42)
    for period in ['validation','test']:
        g=daily[(daily.period==period)&(daily.cost_bps==10)]
        wide=g.pivot(index='date',columns='strategy',values='net_return').sort_index()[STRATEGIES]
        x=wide.to_numpy();resampler=MovingBlockBootstrap(21,x,seed=rng);samples=np.empty((2000,4))
        for rep,(args,_) in enumerate(resampler.bootstrap(2000)):
            values=args[0];centered=values-values.mean(axis=0)
            vols=np.sqrt(np.sum(centered*centered,axis=0)/(len(values)-1)*252)
            for k,(a,b) in enumerate(PAIRS):samples[rep,k]=vols[STRATEGIES.index(a)]-vols[STRATEGIES.index(b)]
        for k,(a,b) in enumerate(PAIRS):
            saved=draws[(draws.period==period)&(draws.strategy_a==a)&(draws.strategy_b==b)].sort_values('resample')
            check(saved.annualised_volatility_difference,samples[:,k],'bootstrap_draws',rtol=1e-10,atol=5e-15)
            row=uncertainty[(uncertainty.period==period)&(uncertainty.strategy_a==a)&(uncertainty.strategy_b==b)].iloc[0]
            check([row.ci_95_lower,row.ci_95_upper,row.familywise_ci_lower,row.familywise_ci_upper],
                  np.quantile(samples[:,k],[.025,.975,.00625,.99375]),'bootstrap_intervals',rtol=1e-10,atol=5e-15)
    before=json.loads((ROOT/'audit/milestone5_prior_artifacts.json').read_text());allowed={'README.md','src/portfolio_risk/__main__.py'}
    for name,digest in before.items():
        if name not in allowed:assert sha256(ROOT/name)==digest,name
    result=dict(status='passed',numerical_comparisons=checks,independent_daily_accounts=24*len(window),
                independent_holding_accounts=24*len(window)*4,paths=24,independent_bootstrap_draws=16000,
                preserved_prior_files=len(before)-len(allowed),authorised_modified_files=sorted(allowed),
                verified_output_artifacts=len(record['artifacts']),maximum_absolute_discrepancies=maxima,
                method='adjusted-price-unit positions, 16 analytic trade-sign fee regions, direct metrics, arch paired moving-block resampling')
    (ROOT/'audit/milestone5_reference_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='maximum_absolute_discrepancies'},indent=2))
    print('Maximum wealth discrepancy:',maxima['daily_ending_wealth'])
    print('Maximum fee discrepancy:',maxima['daily_transaction_cost'])


if __name__=='__main__':main()
