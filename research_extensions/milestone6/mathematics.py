"""Scenario arithmetic for actual invested weights, including drift and cash."""
import numpy as np
import pandas as pd
from portfolio_risk.numerics import checked_arithmetic,require_finite
from portfolio_risk.portfolio_math import matrix_diagnostics
from .specification import ASSETS,EXPOSURES


def invested_weights(weights: pd.Series) -> np.ndarray:
    if (not isinstance(weights,pd.Series) or list(weights.index)!=list(EXPOSURES)
            or not pd.api.types.is_numeric_dtype(weights) or pd.api.types.is_bool_dtype(weights)):
        raise ValueError('Actual weights require ordered SPY, TLT, GLD, VNQ, CASH numeric entries.')
    w=weights.to_numpy(dtype=float)
    if not np.isfinite(w).all() or (w<0).any() or abs(w.sum()-1)>1e-12:
        raise ValueError('Actual invested weights must be finite, long-only, unlevered and sum to one.')
    # No 40% target cap: actual holdings may naturally drift above it.
    return w


def shock(wealth: float,weights: pd.Series,returns: pd.Series):
    w=invested_weights(weights)
    if (not isinstance(returns,pd.Series) or list(returns.index)!=list(ASSETS)
            or not pd.api.types.is_numeric_dtype(returns) or pd.api.types.is_bool_dtype(returns)):
        raise ValueError('Shock vector requires numeric returns in exact ETF order.')
    r=returns.to_numpy(dtype=float)
    if not np.isfinite(r).all() or (r<-1).any() or not np.isfinite(wealth) or wealth<=0:
        raise ValueError('Shock returns must be finite and >=-100%; starting wealth positive finite.')
    with checked_arithmetic('Hypothetical shock accounting'):
        r=np.r_[r,0.];contribution=w*r;pnl=wealth*contribution
        before=wealth*w;after=before*(1+r);ending=float(after.sum())
        portfolio_return=float(contribution.sum());total_pnl=float(pnl.sum())
        defined=ending>0
        post_weights=after/ending if defined else np.full(5,np.nan)
        shares=100*pnl/total_pnl if total_pnl!=0 else np.full(5,np.nan)
    require_finite([ending,portfolio_return,total_pnl,*before,*after,*pnl],'Shock accounting')
    if ending<0 or abs(ending-wealth-total_pnl)>2e-12*wealth:raise ValueError('Shock P&L/wealth conservation failed.')
    if defined and not np.isclose(post_weights.sum(),1,rtol=0,atol=1e-12):raise ValueError('Postshock weights must sum to one.')
    summary=dict(portfolio_return=portfolio_return,signed_pnl=total_pnl,positive_loss_fraction=max(-portfolio_return,0.),
                 positive_loss_dollars=max(-total_pnl,0.),ending_wealth=ending,post_weights_defined=defined,
                 pnl_percentages_defined=total_pnl!=0,starting_herfindahl=float(w@w),
                 postshock_herfindahl=float(post_weights@post_weights) if defined else np.nan,
                 maximum_postshock_etf_weight=float(post_weights[:4].max()) if defined else np.nan,
                 transaction_cost=0.,trades=0)
    assets=pd.DataFrame(dict(etf=EXPOSURES,starting_weight=w,shock_return=r,starting_holding=before,
                             return_contribution=contribution,signed_pnl=pnl,pnl_percentage=shares,
                             ending_holding=after,postshock_weight=post_weights,
                             weight_change=post_weights-w))
    return summary,assets


def stress_covariance(variances: pd.Series,original: pd.DataFrame,multiplier: float,blend: float):
    if (not isinstance(variances,pd.Series) or list(variances.index)!=list(ASSETS)
            or not pd.api.types.is_numeric_dtype(variances) or pd.api.types.is_bool_dtype(variances)):
        raise ValueError('Variance vector requires finite numeric values in exact ETF order.')
    v=variances.to_numpy(dtype=float)
    if (not np.isfinite(v).all() or (v<=0).any() or isinstance(multiplier,bool)
            or not np.isfinite(multiplier) or multiplier<=0 or isinstance(blend,bool)
            or not np.isfinite(blend) or not 0<=blend<=1):raise ValueError('Invalid variances, volatility multiplier or correlation blend.')
    matrix_diagnostics(original,correlation=True)
    equicorrelation=pd.DataFrame(.8*np.ones((4,4))+.2*np.eye(4),index=ASSETS,columns=ASSETS)
    matrix_diagnostics(equicorrelation,correlation=True)
    with checked_arithmetic('Stressed covariance construction'):
        correlation=(1-blend)*original+blend*equicorrelation
        sd=multiplier*np.sqrt(v)
        values=np.outer(sd,sd)*correlation.to_numpy()
        expected=multiplier**2*v
    matrix_diagnostics(correlation,correlation=True)
    covariance=pd.DataFrame(values,index=ASSETS,columns=ASSETS)
    matrix_diagnostics(covariance)
    if not np.allclose(np.diag(values),expected,rtol=1e-12,atol=0):raise ValueError('Stressed variance units/diagonal mismatch.')
    return correlation,covariance


def covariance_risk(weights: pd.Series,covariance: pd.DataFrame):
    full=invested_weights(weights);w=full[:4];matrix_diagnostics(covariance)
    sigma=covariance.to_numpy(dtype=float)
    with checked_arithmetic('Actual-weight covariance risk'):
        rc=w*(sigma@w);variance=float(rc.sum())
        if variance<0:raise ValueError('Portfolio variance must be nonnegative.')
        daily_sd=float(np.sqrt(variance));annualised=float(np.sqrt(252*variance))
        upper=float(w@np.sqrt(np.diag(sigma)))
        percentages=100*rc/variance if variance>0 else np.full(4,np.nan)
        ratio=upper/daily_sd if daily_sd>0 else np.nan
        reduction=1-daily_sd/upper if upper>0 else np.nan
    require_finite([variance,daily_sd,annualised,upper,*rc],'Covariance risk')
    if variance>0 and not np.isclose(percentages.sum(),100,rtol=0,atol=1e-10):raise ValueError('Risk percentage contribution identity failed.')
    result=dict(daily_variance=variance,annualised_volatility=annualised,undiversified_daily_volatility=upper,
                diversification_ratio=ratio,diversification_ratio_defined=daily_sd>0,
                volatility_reduction_fraction=reduction,volatility_reduction_defined=upper>0,
                risk_percentages_defined=variance>0)
    contributions=pd.DataFrame(dict(etf=EXPOSURES,weight=full,variance_contribution=np.r_[rc,0.],
                                   percentage_risk_contribution=np.r_[percentages,0. if variance>0 else np.nan]))
    return result,contributions
