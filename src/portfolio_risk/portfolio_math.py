"""Daily covariance forecasts, constrained target allocations and ex-ante risk only."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from .numerics import checked_arithmetic, require_finite
from .panel_validation import market_sessions

ASSETS = ('SPY','TLT','GLD','VNQ')
MODELS = ('Historical252','EWMA094','GARCH11','XGBoost-SquaredError-v2')
STRATEGY_MODELS = {'Historical252MinVariance':'Historical252', 'EWMAMinVariance':'EWMA094',
                   'GARCHMinVariance':'GARCH11', 'XGBoostMinVariance':'XGBoost-SquaredError-v2'}
STRATEGIES = ('EqualWeight','InverseHistoricalVolatility',*STRATEGY_MODELS)
WINDOW, SHRINKAGE, CAP = 252, .10, .40
FEASIBILITY_TOL = 1e-9
MATRIX_TOL = 1e-10
GAP_TOL = 1e-7
SOLVER_OPTIONS = {'ftol':1e-14,'maxiter':1000,'disp':False}


def validate_history(history: pd.DataFrame, origin: pd.Timestamp | None = None) -> None:
    """A portfolio origin receives exactly 252 complete, already observed returns."""
    if (list(history.columns)!=list(ASSETS) or len(history)!=WINDOW
            or not isinstance(history.index,pd.DatetimeIndex) or history.index.has_duplicates
            or history.index.hasnans or history.index.tz is not None
            or not history.index.is_monotonic_increasing or not history.index.equals(history.index.normalize())):
        raise ValueError('Require exactly 252 chronological session returns in SPY, TLT, GLD, VNQ order.')
    values=history.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < -1).any():
        raise ValueError('Historical returns must be finite, complete valid simple returns.')
    if origin is not None and history.index[-1]!=origin:
        raise ValueError('Historical window must end at the origin close; future returns are forbidden.')
    expected=market_sessions()[market_sessions()<=history.index[-1]][-WINDOW:]
    if len(expected)!=WINDOW or not history.index.equals(expected):
        raise ValueError('Historical window must contain the last 252 expected exchange sessions.')
    if (history.nunique(dropna=False)<=1).any():
        raise ValueError('Constant historical return series has undefined correlation/volatility.')


def matrix_diagnostics(matrix: pd.DataFrame, correlation: bool = False) -> dict:
    """Scale-aware symmetry/PSD checks; record raw eigenvalues without clipping.

    A tiny negative eigenvalue within relative numerical tolerance is reported,
    never repaired. A singular PSD matrix has an explicitly infinite condition.
    """
    if list(matrix.index)!=list(ASSETS) or list(matrix.columns)!=list(ASSETS):
        raise ValueError('Matrix ETF labels and order must be SPY, TLT, GLD, VNQ.')
    values=matrix.to_numpy(dtype=float)
    require_finite(values,'Portfolio matrix')
    scale=float(np.max(np.abs(np.diag(values))))
    if scale<=0 or (np.diag(values)<=0).any():
        raise ValueError('Matrix diagonal must be strictly positive.')
    if not np.allclose(values,values.T,rtol=1e-12,atol=1e-12*scale):
        raise ValueError('Portfolio matrix must be symmetric within numerical tolerance.')
    if correlation and (not np.allclose(np.diag(values),1,rtol=0,atol=1e-12)
                        or (np.abs(values)>1+1e-12).any()):
        raise ValueError('Correlation requires unit diagonal and entries in [-1,1].')
    eigenvalues=np.linalg.eigvalsh((values+values.T)/2)
    if float(eigenvalues[0]) < -MATRIX_TOL*scale:
        raise ValueError(f'Portfolio matrix is not positive semidefinite: min eigenvalue {eigenvalues[0]}')
    condition=float(np.linalg.cond(values))
    return dict(minimum_eigenvalue=float(eigenvalues[0]),maximum_eigenvalue=float(eigenvalues[-1]),
                condition_number=condition,symmetry_error=float(np.max(np.abs(values-values.T))))


def trailing_correlations(history: pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame]:
    """One sample correlation per origin; fixed 10% identity shrinkage for every model."""
    validate_history(history)
    with checked_arithmetic('Trailing correlation'):
        raw=history.corr()
        shrunk=(1-SHRINKAGE)*raw+SHRINKAGE*pd.DataFrame(np.eye(4),index=ASSETS,columns=ASSETS)
    matrix_diagnostics(raw,correlation=True)
    matrix_diagnostics(shrunk,correlation=True)
    return raw,shrunk


def covariance_from_variances(variances: pd.Series, correlation: pd.DataFrame) -> pd.DataFrame:
    """D @ C @ D, with daily decimal variance diagonal and strictly checked ETF order."""
    if list(variances.index)!=list(ASSETS):
        raise ValueError('Variance ETF order must match the covariance/correlation order.')
    v=variances.to_numpy(dtype=float)
    if not np.isfinite(v).all() or (v<=0).any():
        raise ValueError('Forecast daily variances must be finite and strictly positive.')
    matrix_diagnostics(correlation,correlation=True)
    with checked_arithmetic('Daily covariance reconstruction'):
        diagonal=np.diag(np.sqrt(v))
        values=diagonal@correlation.to_numpy()@diagonal
    covariance=pd.DataFrame(values,index=ASSETS,columns=ASSETS)
    matrix_diagnostics(covariance)
    if not np.allclose(np.diag(values),v,rtol=1e-12,atol=0):
        raise ValueError('Covariance diagonal must equal forecast daily variances.')
    return covariance


def validate_weights(weights: pd.Series) -> None:
    if list(weights.index)!=list(ASSETS):
        raise ValueError('Weights must have the declared ETF order.')
    w=weights.to_numpy(dtype=float)
    if (not np.isfinite(w).all() or abs(w.sum()-1)>FEASIBILITY_TOL
            or (w < -FEASIBILITY_TOL).any() or (w > CAP+FEASIBILITY_TOL).any()):
        raise ValueError('Weights must be finite, sum to one and satisfy 0 <= w <= .40.')


def capped_proportional(scores: pd.Series) -> pd.Series:
    """Solve w_i=min(.40,k*score_i), sum(w)=1 by finite active-set water filling.

    Capped assets stay capped; remaining mass is allocated proportionally among
    remaining scores. Clipping then renormalising would violate the cap.
    """
    if list(scores.index)!=list(ASSETS):raise ValueError('Score ETF order mismatch.')
    a=scores.to_numpy(dtype=float)
    if not np.isfinite(a).all() or (a<=0).any():raise ValueError('Proportional scores must be finite and positive.')
    a=a/a.max()  # Linear normalization leaves the mathematical weights unchanged.
    w=np.zeros(4);free=np.ones(4,dtype=bool)
    for _ in range(4):
        remaining=1-float(w[~free].sum())
        candidate=remaining*a[free]/a[free].sum()
        hit=candidate>CAP
        if not hit.any():w[free]=candidate;break
        indices=np.flatnonzero(free)[hit]
        w[indices]=CAP;free[indices]=False
    result=pd.Series(w,index=ASSETS,name='weight')
    validate_weights(result)
    return result


def inverse_historical_volatility(history: pd.DataFrame) -> pd.Series:
    """Inverse trailing sample standard deviation (ddof=1), with proportional cap."""
    validate_history(history)
    with checked_arithmetic('Inverse historical volatility'):
        sd=history.std(ddof=1)
        scores=1/sd
    return capped_proportional(scores)


def linear_minimum(gradient: np.ndarray) -> float:
    """Exact min g.v over capped simplex, used in a convex global optimality bound."""
    remaining=1.;value=0.
    for i in np.argsort(gradient,kind='stable'):
        mass=min(CAP,remaining);value+=mass*float(gradient[i]);remaining-=mass
        if remaining<=1e-15:break
    return value


def minimum_variance(covariance: pd.DataFrame) -> tuple[pd.Series,dict]:
    """Deterministic SLSQP with analytic gradient, feasibility and global gap checks.

    Objective is divided by max diagonal variance to avoid tiny daily units causing
    premature convergence. This positive scalar leaves the minimizer unchanged.
    """
    matrix_diagnostics(covariance)
    values=covariance.to_numpy(dtype=float)
    scale=float(np.max(np.diag(values)))
    # The symmetric part has exactly the same quadratic form; removes only roundoff asymmetry.
    a=(values+values.T)/(2*scale)
    result=minimize(lambda w:float(w@a@w),np.full(4,.25),jac=lambda w:2*a@w,
                    method='SLSQP',bounds=[(0.,CAP)]*4,
                    constraints=[{'type':'eq','fun':lambda w:float(w.sum()-1),
                                  'jac':lambda w:np.ones(4)}],options=dict(SOLVER_OPTIONS))
    if not result.success or result.status!=0:
        raise ValueError(f'Minimum-variance optimisation failed: status={result.status}, {result.message}')
    weights=pd.Series(result.x,index=ASSETS,name='weight')
    validate_weights(weights)
    gradient=2*a@result.x
    gap=float(gradient@result.x-linear_minimum(gradient))
    if not np.isfinite(gap) or gap < -1e-10 or gap>GAP_TOL:
        raise ValueError(f'Minimum-variance global optimality gap is invalid/excessive: {gap}')
    variance=float(result.x@values@result.x)
    if not np.isfinite(variance) or variance<0:raise ValueError('Optimal daily variance must be nonnegative and finite.')
    diagnostics=dict(success=bool(result.success),status=int(result.status),message=str(result.message),
                     iterations=int(result.nit),objective_scale=scale,daily_variance=variance,
                     scaled_objective=float(result.fun),global_gap_scaled=gap,
                     global_suboptimality_bound_daily=max(gap,0)*scale,
                     weight_sum_error=float(abs(result.x.sum()-1)),
                     maximum_bound_violation=float(max(0,-result.x.min(),result.x.max()-CAP)))
    return weights,diagnostics


def portfolio_risk(weights: pd.Series, covariance: pd.DataFrame) -> tuple[dict,pd.DataFrame]:
    """Ex-ante risk only: RC_i=w_i*(Sigma w)_i sums to variance; negative RC is valid."""
    validate_weights(weights);matrix_diagnostics(covariance)
    w=weights.to_numpy();sigma=covariance.to_numpy()
    with checked_arithmetic('Predicted portfolio risk'):
        marginal=sigma@w
        variance=float(w@marginal)
        if variance<0:raise ValueError('Portfolio forecast variance cannot be negative.')
        contributions=w*marginal
        shares=contributions/variance if variance>0 else np.full(4,np.nan)
        annualised=float(np.sqrt(252*variance))
    require_finite([variance,annualised,*contributions],'Portfolio risk contributions')
    if variance>0:require_finite(shares,'Percentage risk contributions')
    if not np.isclose(contributions.sum(),variance,rtol=1e-12,atol=0) or (variance>0 and not np.isclose(shares.sum(),1,atol=1e-12)):
        raise ValueError('Risk contributions must sum to total variance and percentage shares to one.')
    return dict(daily_variance=variance,annualised_volatility=annualised,percentage_contributions_defined=variance>0),pd.DataFrame(
        {'etf':ASSETS,'variance_contribution':contributions,'percentage_risk_contribution':100*shares})
