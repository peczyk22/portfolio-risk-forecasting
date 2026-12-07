"""Prespecified realised metrics, paired bootstrap and explicitly separated diagnostics."""
import numpy as np
import pandas as pd
from .risk import annualised_return,annualised_volatility,historical_var_es,maximum_drawdown
from .forecast_evaluation import variance_losses
from .portfolio_math import ASSETS,STRATEGIES
from .numerics import checked_arithmetic,require_finite

PAIRS=(('GARCHMinVariance','EqualWeight'),('GARCHMinVariance','Historical252MinVariance'),
       ('XGBoostMinVariance','GARCHMinVariance'),('EWMAMinVariance','Historical252MinVariance'))
BOOTSTRAP_SEED=42
BOOTSTRAP_LENGTH=21
BOOTSTRAP_REPS=2000


def period_paths(daily: pd.DataFrame) -> pd.DataFrame:
    frames=[]
    for _,g in daily.groupby(['period','strategy','cost_bps'],sort=False):
        g=g.sort_values('date').copy()
        base=float(g.beginning_wealth.iloc[0])
        g['subperiod_wealth']=g.ending_wealth/base
        g['subperiod_drawdown']=g.subperiod_wealth/g.subperiod_wealth.cummax().clip(lower=1)-1
        frames.append(g[['date','period','strategy','cost_bps','subperiod_wealth','subperiod_drawdown']])
    return pd.concat(frames,ignore_index=True)


def realised_summary(daily: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    for (period,strategy,bps),g in daily.groupby(['period','strategy','cost_bps'],sort=False):
        g=g.sort_values('date');r=g.net_return;values=r.to_numpy(dtype=float)
        if len(r)<2 or not np.isfinite(values).all() or (values<=-1).any():raise ValueError('Invalid daily path for realised metrics.')
        base=float(g.beginning_wealth.iloc[0]);end=float(g.ending_wealth.iloc[-1])
        check=float(np.exp(np.log1p(values).sum()))
        if not np.isclose(check,end/base,rtol=2e-12,atol=0):raise ValueError('Subperiod compounding identity failed.')
        sd=float(r.std(ddof=1)) if np.ptp(values)>0 else 0.
        v95,e95=historical_var_es(r,.95);v99,e99=historical_var_es(r,.99)
        notional=float(g.traded_notional.sum());fees=float(g.transaction_cost.sum())
        rows.append(dict(period=period,strategy=strategy,cost_bps=bps,sessions=len(g),
                         start_date=g.date.iloc[0],end_date=g.date.iloc[-1],subperiod_beginning_wealth=base,
                         continuous_ending_wealth=end,ending_wealth_from_subperiod_one=end/base,total_return=end/base-1,
                         annualised_growth=annualised_return(r),annualised_volatility=annualised_volatility(r) if sd>0 else 0.,
                         sharpe_zero_rf=float(np.sqrt(252)*r.mean()/sd) if sd>0 else np.nan,sharpe_defined=sd>0,
                         maximum_drawdown=maximum_drawdown(r),daily_var_95=v95,daily_es_95=e95,daily_var_99=v99,daily_es_99=e99,
                         es_99_empirical_tail_mass=.01*len(g),
                         total_transaction_cost=fees,fees_over_subperiod_initial_wealth=fees/base,
                         fees_over_total_traded_notional=fees/notional if notional>0 else np.nan,
                         traded_notional_base_defined=notional>0,total_traded_notional=notional,
                         total_purchases=float(g.purchases.sum()),total_sales=float(g.sales.sum()),
                         two_sided_turnover=float(g.two_sided_turnover.sum()),half_notional_turnover=float(g.half_notional_turnover.sum()),
                         number_of_rebalances=int(g.rebalance.sum()),average_herfindahl=float(g.posttrade_herfindahl.mean()),
                         maximum_herfindahl=float(g.posttrade_herfindahl.max()),average_maximum_etf_weight=float(g.maximum_etf_weight.mean()),
                         maximum_etf_weight=float(g.maximum_etf_weight.max())))
    return pd.DataFrame(rows)


def paired_comparisons(summary: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    for (period,bps),g in summary.groupby(['period','cost_bps'],sort=False):
        s=g.set_index('strategy')
        for a,b in PAIRS:
            x=s.loc[a];y=s.loc[b]
            rows.append(dict(period=period,cost_bps=bps,strategy_a=a,strategy_b=b,
                annualised_volatility_difference=x.annualised_volatility-y.annualised_volatility,
                relative_volatility_reduction=1-x.annualised_volatility/y.annualised_volatility if y.annualised_volatility>0 else np.nan,
                annualised_growth_difference=x.annualised_growth-y.annualised_growth,total_return_difference=x.total_return-y.total_return,
                maximum_drawdown_difference=x.maximum_drawdown-y.maximum_drawdown,
                es_95_difference=x.daily_es_95-y.daily_es_95,es_99_difference=x.daily_es_99-y.daily_es_99,
                half_notional_turnover_difference=x.half_notional_turnover-y.half_notional_turnover,
                fee_fraction_difference=x.fees_over_subperiod_initial_wealth-y.fees_over_subperiod_initial_wealth))
    return pd.DataFrame(rows)


def moving_block_indices(n: int,rng: np.random.Generator,length: int=BOOTSTRAP_LENGTH) -> np.ndarray:
    if isinstance(n,bool) or not isinstance(n,(int,np.integer)) or n<length or length<1:
        raise ValueError('Bootstrap requires at least one complete positive-length block.')
    starts=rng.integers(0,n-length+1,size=(n+length-1)//length)
    return (starts[:,None]+np.arange(length)).ravel()[:n]


def volatility_uncertainty(daily: pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame]:
    """Paired noncircular moving blocks, fixed settings, primary 10bp scenario only.

    No refitting/resimulation inside resamples. Conditions on generated historical
    paths; percentile intervals are descriptive, not exact finite-sample coverage.
    """
    rows=[];draws=[];rng=np.random.default_rng(BOOTSTRAP_SEED)
    for period in ['validation','test']:
        g=daily[(daily.period==period)&(daily.cost_bps==10)]
        wide=g.pivot(index='date',columns='strategy',values='net_return').sort_index().loc[:,list(STRATEGIES)]
        x=wide.to_numpy()
        if len(x)<BOOTSTRAP_LENGTH or not np.isfinite(x).all():raise ValueError('Require complete paired daily paths for bootstrap.')
        reference=np.std(x,axis=0,ddof=1)*np.sqrt(252)
        samples=np.empty((BOOTSTRAP_REPS,4))
        indices={s:i for i,s in enumerate(STRATEGIES)}
        for rep in range(BOOTSTRAP_REPS):
            idx=moving_block_indices(len(x),rng)
            vols=np.std(x[idx],axis=0,ddof=1)*np.sqrt(252)
            for k,(a,b) in enumerate(PAIRS):
                delta=float(vols[indices[a]]-vols[indices[b]])
                samples[rep,k]=delta
                draws.append(dict(period=period,cost_bps=10,resample=rep,strategy_a=a,strategy_b=b,
                                  annualised_volatility_difference=delta))
        for k,(a,b) in enumerate(PAIRS):
            low,high=np.quantile(samples[:,k],[.025,.975],method='linear')
            family_low,family_high=np.quantile(samples[:,k],[.05/(2*4),1-.05/(2*4)],method='linear')
            rows.append(dict(period=period,cost_bps=10,strategy_a=a,strategy_b=b,sessions=len(x),
                             volatility_difference=float(reference[indices[a]]-reference[indices[b]]),
                             ci_95_lower=low,ci_95_upper=high,familywise_ci_lower=family_low,familywise_ci_upper=family_high,
                             family_size=4,individual_family_interval_level=.9875,
                             resamples=BOOTSTRAP_REPS,block_length=BOOTSTRAP_LENGTH,seed=BOOTSTRAP_SEED,
                             method='paired noncircular moving-block percentile; conditional on historical paths'))
    return pd.DataFrame(rows),pd.DataFrame(draws)


def risk_diagnostics(returns: pd.DataFrame,targets: pd.DataFrame,predicted: pd.DataFrame,daily: pd.DataFrame):
    """A matched fixed-target diagnostic, separate from delayed/drifting realised paths."""
    fixed=[];held=[]
    holding_groups={key:g for key,g in daily.groupby(['strategy','cost_bps','return_target_origin'],sort=False)}
    for (period,origin,strategy),g in targets.groupby(['period','forecast_date','strategy'],sort=False):
        first=g.target_start_date.iloc[0];end=g.horizon_end_date.iloc[0]
        r=returns.loc[first:end,list(ASSETS)].to_numpy()
        w=g.set_index('etf').loc[list(ASSETS),'weight'].to_numpy()
        if len(r)!=21:raise ValueError('Fixed-target diagnostic must use exactly the original 21 sessions.')
        hypothetical=r@w
        realised=float(np.mean(hypothetical**2))
        forecasts=predicted[(predicted.forecast_date==origin)&(predicted.strategy==strategy)]
        for row in forecasts.itertuples(index=False):
            f=float(row.daily_variance)
            fixed.append(dict(period=period,forecast_date=origin,strategy=strategy,risk_model=row.risk_model,
                              target_start_date=first,horizon_end_date=end,sessions=21,
                              predicted_daily_variance=f,fixed_target_mean_squared_return=realised,
                              fixed_target_sample_variance=float(np.var(hypothetical,ddof=1)),
                              diagnostic='frictionless constant-mix fixed target; not the executed strategy'))
        for bps in [0,5,10,20]:
            interval=holding_groups.get((strategy,bps,origin),pd.DataFrame())
            if interval.empty:raise ValueError('Executed target never earned a return inside the horizon.')
            held.append(dict(period=period,forecast_date=origin,strategy=strategy,cost_bps=bps,
                             original_target_start=first,original_horizon_end=end,
                             holding_return_start=interval.date.iloc[0],holding_return_end=interval.date.iloc[-1],
                             holding_sessions=len(interval),complete_21_session_holding_interval=len(interval)==21,
                             gross_mean_squared_return=float(np.mean(interval.gross_return**2)),
                             net_mean_squared_return=float(np.mean(interval.net_return**2)),
                             annualised_gross_sample_volatility=float(interval.gross_return.std(ddof=1)*np.sqrt(252)),
                             annualised_net_sample_volatility=float(interval.net_return.std(ddof=1)*np.sqrt(252))))
    frame=pd.DataFrame(fixed);summaries=[]
    for (period,strategy,model),g in frame.groupby(['period','strategy','risk_model'],sort=False):
        y=g.fixed_target_mean_squared_return.to_numpy();f=g.predicted_daily_variance.to_numpy()
        summaries.append(dict(period=period,strategy=strategy,risk_model=model,blocks=len(g),
                              mean_predicted_daily_variance=float(f.mean()),mean_fixed_target_squared_return=float(y.mean()),
                              realised_to_predicted_ratio=float(y.mean()/f.mean()),**variance_losses(y,f)))
    return frame,pd.DataFrame(summaries),pd.DataFrame(held)
