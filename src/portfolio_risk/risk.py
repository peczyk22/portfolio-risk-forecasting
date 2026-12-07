"""Descriptive risk measures. Returns and losses are decimal daily fractions."""
import numpy as np
import pandas as pd
from .numerics import checked_arithmetic, require_finite

TRADING_DAYS = 252


def _validate_returns(returns: pd.Series | pd.DataFrame, minimum: int = 1) -> None:
    """Reject missing/nonfinite, impossible, empty or undersized return samples."""
    values = returns.to_numpy(dtype=float)
    if len(returns) < minimum or values.size == 0:
        raise ValueError(f"Require at least {minimum} return observations and nonempty columns.")
    if not np.isfinite(values).all():
        raise ValueError("Returns must be finite and complete.")
    if (values < -1).any():
        raise ValueError("Simple returns cannot be below -100%.")


def simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Calculate P[t]/P[t-1]-1 without filling missing observations."""
    values = prices.to_numpy(dtype=float)
    if len(prices) < 2 or values.size == 0 or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Require at least two complete finite positive price observations.")
    result = prices.pct_change(fill_method=None).iloc[1:]
    _validate_returns(result)
    return result


def portfolio_returns(returns: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    """Constant daily weights: frictionless daily rebalancing, not buy and hold."""
    _validate_returns(returns)
    weights = np.asarray(weights, dtype=float)
    if (weights.shape != (returns.shape[1],) or not np.isfinite(weights).all()
            or (weights < 0).any() or not np.isclose(weights.sum(), 1)):
        raise ValueError("Supply one nonnegative weight per column, summing to one.")
    return returns.dot(weights).rename("EqualWeight")


def annualised_volatility(returns: pd.Series) -> float:
    """Sample standard deviation (ddof=1), scaled by sqrt(252)."""
    _validate_returns(returns, minimum=2)
    with checked_arithmetic("Annualised volatility"):
        result = float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS))
    require_finite(result, "Annualised volatility")
    return result


def annualised_return(returns: pd.Series) -> float:
    """Geometric annualised historical return over n daily intervals."""
    _validate_returns(returns)
    if (returns <= -1).any():
        raise ValueError("Compounding requires finite returns greater than -1.")
    with checked_arithmetic("Annualised return"):
        annual_log_growth = np.log1p(returns).sum() * TRADING_DAYS / len(returns)
        # The implied gross growth must remain representable and positive.
        gross = float(np.exp(annual_log_growth))
        if gross <= 0:
            raise ValueError("Annualised return underflow destroyed positive gross growth.")
        result = float(np.expm1(annual_log_growth))
    require_finite(result, "Annualised return")
    return result


def historical_var_es(returns: pd.Series, confidence: float) -> tuple[float, float]:
    """Loss VaR and exact empirical upper-tail ES, including fractional boundary mass.

    VaR is the inverse empirical CDF (order statistic ceil(n*c)). ES averages
    exactly the worst (1-c) probability mass, avoiding ambiguity at tied losses.
    Negative values are permitted when even the tail represents gains.
    """
    _validate_returns(returns)
    losses = np.sort(-np.asarray(returns, dtype=float))
    if not 0 < confidence < 1 or losses.size == 0 or not np.isfinite(losses).all():
        raise ValueError("Require finite nonempty returns and confidence in (0,1).")
    var = losses[int(np.ceil(confidence * len(losses))) - 1]
    tail_size = (1 - confidence) * len(losses)
    whole = int(np.floor(tail_size))
    fraction = tail_size - whole
    worst = losses[::-1]
    with checked_arithmetic("Historical Expected Shortfall"):
        es = (worst[:whole].sum() + fraction * worst[min(whole, len(worst)-1)]) / tail_size
    require_finite([var,es], "Historical VaR/ES")
    return float(var), float(es)


def cumulative_wealth(returns: pd.Series) -> pd.Series:
    """End-of-day wealth; initial wealth 1 is immediately before first return."""
    _validate_returns(returns)
    with checked_arithmetic("Cumulative wealth"):
        result = (1 + returns).cumprod()
    require_finite(result, "Cumulative wealth")
    bankrupt = (returns == -1).cummax()
    if ((result <= 0) & ~bankrupt).any():
        raise ValueError("Cumulative wealth underflow destroyed positive capital.")
    return result


def drawdown(returns: pd.Series) -> pd.Series:
    """Fraction below running peak, including the initial wealth of one."""
    wealth = cumulative_wealth(returns)
    with checked_arithmetic("Drawdown"):
        result = wealth / wealth.cummax().clip(lower=1) - 1
    require_finite(result, "Drawdown")
    return result


def maximum_drawdown(returns: pd.Series) -> float:
    """Nonpositive worst historical peak-to-trough fractional change."""
    return float(drawdown(returns).min())


def rolling_volatility(returns: pd.DataFrame, window: int = 21) -> pd.DataFrame:
    """Trailing sample volatility; first window-1 observations are undefined."""
    _validate_returns(returns)
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)) or window < 2:
        raise ValueError("Rolling window must be an integer of at least two observations.")
    return returns.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(TRADING_DAYS)


def covariance_correlation(returns: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Annualised sample covariance and dimensionless Pearson correlation."""
    _validate_returns(returns, minimum=2)
    if (returns.nunique(dropna=False) <= 1).any():
        raise ValueError("Correlation is undefined for constant return columns.")
    with checked_arithmetic("Covariance/correlation"):
        covariance, correlation = returns.cov() * TRADING_DAYS, returns.corr()
    require_finite(covariance, "Covariance")
    require_finite(correlation, "Correlation")
    for matrix in (covariance, correlation):
        if not np.allclose(matrix, matrix.T, rtol=1e-12, atol=0):
            raise ValueError("Covariance/correlation matrix must be symmetric.")
    return covariance, correlation


def summary_table(returns: pd.DataFrame) -> pd.DataFrame:
    """One row per asset/portfolio; risk measures use decimal units."""
    _validate_returns(returns, minimum=2)
    rows = {}
    for name, series in returns.items():
        v95, e95 = historical_var_es(series, .95)
        v99, e99 = historical_var_es(series, .99)
        rows[name] = dict(annualised_return=annualised_return(series),
                          annualised_volatility=annualised_volatility(series),
                          daily_loss_var_95=v95, daily_loss_es_95=e95,
                          daily_loss_var_99=v99, daily_loss_es_99=e99,
                          maximum_drawdown=maximum_drawdown(series))
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("asset")
