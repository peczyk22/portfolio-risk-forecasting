"""Delayed adjusted-close accounting with drifting holdings and self-financing fees."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from .portfolio_math import ASSETS,CAP
from .panel_validation import market_sessions
from .numerics import checked_arithmetic,require_finite

ACCOUNTING_TOL=2e-12


def session_index(index: pd.DatetimeIndex) -> None:
    if (not isinstance(index,pd.DatetimeIndex) or index.empty or index.hasnans
            or index.has_duplicates or index.tz is not None or not index.is_monotonic_increasing
            or not index.equals(index.normalize()) or not index.isin(market_sessions()).all()):
        raise ValueError('Require unique, ordered, timezone-naive XNYS session labels.')


def target_vector(weights) -> np.ndarray:
    w=np.asarray(weights,dtype=float)
    if (w.shape!=(4,) or not np.isfinite(w).all() or (w<0).any()
            or (w>CAP+1e-9).any() or abs(w.sum()-1)>1e-12):
        raise ValueError('Target weights require four finite nonnegative entries, sum one and 40% cap.')
    return w


def fee_rate(cost_bps: float) -> float:
    if isinstance(cost_bps,(bool,str)) or not np.isfinite(cost_bps) or not 0<=cost_bps<10000:
        raise ValueError('Cost must be finite basis points in [0,10000), not a boolean.')
    return float(cost_bps)/10000


def rebalance(holdings, cash: float, target, cost_bps: float) -> dict:
    """Solve W_after + c*|w*W_after-h|_1 = W_before, including initial purchases.

    Root is solved in units of pretrade wealth for scale invariance. No cash asset
    trading fee is charged: the actual ETF purchases and sales determine the fee.
    """
    h=np.asarray(holdings,dtype=float);w=target_vector(target);c=fee_rate(cost_bps)
    if h.shape!=(4,) or not np.isfinite(h).all() or (h<0).any() or not np.isfinite(cash) or cash<0:
        raise ValueError('Pretrade ETF holdings and cash must be finite and nonnegative.')
    with checked_arithmetic('Self-financing rebalance'):
        before=float(h.sum()+cash)
        if before<=0:raise ValueError('Pretrade wealth must be strictly positive.')
        normalized=h/before
        def equation(z):return float(z+c*np.abs(w*z-normalized).sum()-1)
        fraction=1. if c==0 else brentq(equation,0.,1.,xtol=5e-15,rtol=4*np.finfo(float).eps)
        after=before*fraction
        post=w*after
        traded=post-h
        purchases=float(np.maximum(traded,0).sum());sales=float(np.maximum(-traded,0).sum())
        notional=purchases+sales;cost=c*notional
        residual=before-float(post.sum())-cost
        cash_residual=cash+sales-purchases-cost
    require_finite([before,after,cost,residual,cash_residual,*post,*traded],'Self-financing rebalance')
    if after<=0 or max(abs(residual),abs(cash_residual))>ACCOUNTING_TOL*before:
        raise ValueError('Self-financing fee/holdings conservation failed.')
    return dict(holdings=post,cash=0.,traded=traded,purchases=purchases,sales=sales,
                traded_notional=notional,cost=cost,cost_fraction=cost/before,
                two_sided_turnover=notional/before,half_notional_turnover=notional/(2*before),
                accounting_residual=residual,cash_funding_residual=cash_residual)


def validate_path_inputs(returns: pd.DataFrame, targets: pd.DataFrame) -> dict:
    """Validate before simulation, rejecting malformed instructions without filling."""
    if list(returns.columns)!=list(ASSETS) or list(targets.columns)!=list(ASSETS):
        raise ValueError('Returns and targets require SPY, TLT, GLD, VNQ order.')
    session_index(returns.index);session_index(targets.index)
    if any(not pd.api.types.is_numeric_dtype(targets[c]) or pd.api.types.is_bool_dtype(targets[c]) for c in ASSETS):
        raise ValueError('Target weights must be numeric, not strings/booleans.')
    if any(not pd.api.types.is_numeric_dtype(returns[c]) or pd.api.types.is_bool_dtype(returns[c]) for c in ASSETS):
        raise ValueError('Market returns must be numeric, not strings/booleans.')
    r=returns.to_numpy(dtype=float)
    if not np.isfinite(r).all() or (r<=-1).any():
        raise ValueError('Backtesting requires finite returns strictly above -100% (positive price proxy).')
    calendar=market_sessions()
    expected=calendar[(calendar>=returns.index[0])&(calendar<=returns.index[-1])]
    if not returns.index.equals(expected):raise ValueError('Missing or unexpected daily portfolio sessions.')
    schedule={}
    for origin,row in targets.iterrows():
        target_vector(row.to_numpy())
        position=calendar.get_loc(origin)+1
        if position>=len(calendar):raise ValueError('Target has no next-session execution date.')
        execution=calendar[position]
        if execution not in returns.index:raise ValueError('Every instruction must execute inside the simulation horizon.')
        if execution in schedule:raise ValueError('Duplicate execution dates.')
        schedule[execution]=(origin,row.to_numpy(dtype=float).copy())
    if min(schedule)!=returns.index[0]:
        raise ValueError('Simulation begins with cash on the first next-session execution date.')
    return schedule


def simulate_strategy(returns: pd.DataFrame,targets: pd.DataFrame,cost_bps: float) -> tuple[pd.DataFrame,pd.DataFrame]:
    """Market return first, then next-session-close execution; new target earns tomorrow.

    Targets may be known only at their origin. This engine never regenerates targets
    or looks up a later instruction before that instruction's execution session.
    """
    fee_rate(cost_bps);schedule=validate_path_inputs(returns,targets)
    h=np.zeros(4);cash=1.;active_origin=pd.NaT;active_target=np.full(4,np.nan)
    daily=[];positions=[]
    for date,r in zip(returns.index,returns.to_numpy(dtype=float)):
        beginning=h.copy();begin_cash=cash;wealth=float(h.sum()+cash)
        earning_origin=active_origin
        with checked_arithmetic('Daily mark to market'):
            begin_weights=beginning/wealth
            gross=float(begin_weights@r)
            pre=beginning*(1+r)
            market=float(pre.sum()+cash)
        require_finite([wealth,gross,market,*pre],'Daily mark to market')
        if market<=0 or abs(market-wealth*(1+gross))>ACCOUNTING_TOL*wealth:
            raise ValueError('Invalid mark-to-market conservation/positive wealth.')
        pre_weights=pre/market
        event=date in schedule
        executed=pd.NaT
        trade=dict(holdings=pre,cash=cash,traded=np.zeros(4),purchases=0.,sales=0.,traded_notional=0.,
                   cost=0.,cost_fraction=0.,two_sided_turnover=0.,half_notional_turnover=0.,
                   accounting_residual=0.,cash_funding_residual=0.)
        if event:
            executed,active_target=schedule[date];active_origin=executed
            if not executed<date:raise ValueError('Origin-close trading is forbidden.')
            trade=rebalance(pre,cash,active_target,cost_bps)
        h=trade['holdings'];cash=trade['cash']
        with checked_arithmetic('Daily net wealth'):
            ending=float(h.sum()+cash);post_weights=h/ending;cash_weight=cash/ending
            net=ending/wealth-1
        require_finite([ending,net,*post_weights],'Daily net wealth')
        if ending<=0 or abs(ending+trade['cost']-market)>ACCOUNTING_TOL*market:
            raise ValueError('Invalid daily wealth/cost conservation.')
        period='validation' if date<pd.Timestamp('2021-01-01') else 'test'
        daily.append(dict(date=date,period=period,cost_bps=cost_bps,beginning_wealth=wealth,
                          gross_return=gross,wealth_after_market=market,rebalance=event,
                          executed_target_origin=executed,return_target_origin=earning_origin,active_target_origin=active_origin,
                          beginning_cash=begin_cash,pretrade_cash=begin_cash,ending_cash=cash,
                          purchases=trade['purchases'],sales=trade['sales'],traded_notional=trade['traded_notional'],
                          transaction_cost=trade['cost'],cost_fraction_pretrade=trade['cost_fraction'],
                          cost_fraction_beginning=trade['cost']/wealth,
                          two_sided_turnover=trade['two_sided_turnover'],half_notional_turnover=trade['half_notional_turnover'],
                          accounting_residual=trade['accounting_residual'],cash_funding_residual=trade['cash_funding_residual'],
                          ending_wealth=ending,net_return=net,posttrade_herfindahl=float(post_weights@post_weights+cash_weight**2),
                          maximum_etf_weight=float(post_weights.max())))
        for i,etf in enumerate(ASSETS):
            positions.append(dict(date=date,period=period,cost_bps=cost_bps,etf=etf,beginning_holding=beginning[i],
                                  beginning_weight=begin_weights[i],asset_return=r[i],pretrade_holding=pre[i],pretrade_weight=pre_weights[i],
                                  target_weight=active_target[i],posttrade_holding=h[i],posttrade_weight=post_weights[i],
                                  traded_dollars=trade['traded'][i],purchase_dollars=max(trade['traded'][i],0.),
                                  sale_dollars=max(-trade['traded'][i],0.)))
    return pd.DataFrame(daily),pd.DataFrame(positions)
