"""Paired QLIKE differentials and serial-dependence-robust uncertainty."""
import numpy as np
import pandas as pd
from scipy.stats import norm
from .forecast_evaluation import variance_losses
from .panel_validation import validate_panel
from .numerics import checked_arithmetic, require_finite


def hac_mean_interval(differences: np.ndarray, lags: int = 3) -> dict:
    """Bartlett/Newey-West SE for a mean, with n/(n-1) small-sample correction.

    Preset bandwidth is three evaluation blocks, not chosen from observed p-values.
    Normal 95% intervals are asymptotic diagnostics, not exact finite-sample tests.
    """
    d = np.asarray(differences, dtype=float)
    if d.ndim != 1 or len(d) < 5 or not np.isfinite(d).all():
        raise ValueError("Require at least five finite paired loss differences.")
    if isinstance(lags, bool) or not isinstance(lags, int) or not 0 <= lags < len(d):
        raise ValueError("HAC lags must be an integer between zero and n-1.")
    with checked_arithmetic("HAC mean interval"):
        n = len(d)
        mean = float(d.mean())
        residual = d - mean
        long_run = float(residual @ residual / n)
        for lag in range(1, lags+1):
            long_run += 2 * (1-lag/(lags+1)) * float(residual[lag:] @ residual[:-lag]) / n
        if long_run < -1e-12:
            raise ValueError("Invalid negative HAC long-run variance.")
        se = float(np.sqrt(max(long_run, 0) / (n-1)))
        critical = float(norm.ppf(.975))
        # With zero estimated uncertainty, avoid an artificial infinite z-statistic.
        p = float(2*norm.sf(abs(mean/se))) if se > 0 else np.nan
    require_finite([mean,se,mean-critical*se,mean+critical*se],"HAC interval")
    return dict(blocks=n, hac_lags=lags, mean_difference=mean, standard_error=se,
                ci_lower=mean-critical*se, ci_upper=mean+critical*se, p_value_approx=p)


def four_model_comparison(forecasts: pd.DataFrame, sessions: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """Separate M3 comparison; leave Milestone 2's three-model contract untouched."""
    ml_models=set(forecasts.model) & {"XGBoost", "XGBoost-SquaredError-v2"} if "model" in forecasts else set()
    if len(ml_models)!=1:
        raise ValueError("Require exactly one identified ML experiment; do not mix original and revised forecasts.")
    models=("Historical252","EWMA094","GARCH11",next(iter(ml_models)))
    forecasts = validate_panel(forecasts, models, sessions)
    rows = []
    for (period, etf, model), group in forecasts.groupby(["period", "etf", "model"], sort=False):
        rows.append(dict(period=period, etf=etf, model=model, blocks=len(group),
                         **variance_losses(group.realised_variance.to_numpy(), group.predicted_variance.to_numpy())))
    return pd.DataFrame(rows)


def loss_differentials(forecasts: pd.DataFrame, sessions: pd.DatetimeIndex | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """d = loss(XGBoost)-loss(GARCH); negative favors XGBoost; retain pairing.

    Cross-ETF uncertainty uses a time series of per-block cross-ETF averages,
    preserving contemporaneous cross-asset dependence instead of pooling rows.
    """
    four_model_comparison(forecasts, sessions)
    ml_model=next(iter(set(forecasts.model) & {"XGBoost", "XGBoost-SquaredError-v2"}))
    selected = forecasts[forecasts.model.isin([ml_model, "GARCH11"])].copy()
    with checked_arithmetic("Paired QLIKE losses"):
        selected["loss"] = np.log(selected.predicted_variance) + selected.realised_variance/selected.predicted_variance
    require_finite(selected["loss"],"Paired QLIKE losses")
    keys = ["period", "etf", "forecast_date", "horizon_end_date"]
    wide = selected.pivot(index=keys, columns="model", values="loss").reset_index()
    with checked_arithmetic("Paired QLIKE differences"):
        wide["qlike_difference"] = wide[ml_model]-wide.GARCH11
    require_finite(wide["qlike_difference"],"Paired QLIKE differences")
    rows = []
    for (period, etf), group in wide.groupby(["period", "etf"]):
        group = group.sort_values("forecast_date")
        for lags in (1, 3, 6):
            rows.append(dict(period=period, etf=etf, primary=(lags==3),
                             **hac_mean_interval(group.qlike_difference.to_numpy(), lags)))
    for period, group in wide.groupby("period"):
        pivot = group.pivot(index="forecast_date", columns="etf", values="qlike_difference").sort_index()
        if pivot.isna().any().any():
            raise ValueError("Cross-ETF paired dates must match.")
        for lags in (1, 3, 6):
            rows.append(dict(period=period, etf="EqualETFMean", primary=(lags==3),
                             **hac_mean_interval(pivot.mean(axis=1).to_numpy(), lags)))
    uncertainty = pd.DataFrame(rows)
    # One primary test per ETF plus the equal-ETF average, separately by period.
    family_size = uncertainty.groupby("period").etf.transform("nunique")
    uncertainty["p_value_bonferroni"] = np.minimum(uncertainty.p_value_approx * family_size, 1.)
    return wide, uncertainty
