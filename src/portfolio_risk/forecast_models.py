"""Zero-mean forecasts of average daily variance; decimal return units throughout."""
import warnings
import numpy as np
import pandas as pd
from arch import arch_model


class ForecastError(ValueError):
    """Invalid forecast or unsuccessful optimisation; never silently substitute."""


def history_values(history: pd.Series, minimum: int = 252) -> np.ndarray:
    """Require complete finite simple returns and adequate historical information."""
    values = history.to_numpy(dtype=float)
    if values.ndim != 1 or len(values) < minimum or not np.isfinite(values).all() or (values < -1).any():
        raise ForecastError(f"Require at least {minimum} finite valid historical returns.")
    return values


def positive_variance(value: float) -> float:
    """Reject invalid/zero estimates rather than hiding them behind a variance floor."""
    if not np.isfinite(value) or value <= 0:
        raise ForecastError(f"Predicted variance must be strictly positive and finite: {value}")
    return float(value)


def historical_variance(history: pd.Series, window: int = 252) -> float:
    """Mean of last window squared returns, without mean subtraction or ddof."""
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ForecastError("Historical window must be a positive integer.")
    values = history_values(history, window)
    return positive_variance(float(np.mean(values[-window:] ** 2)))


def ewma_variance(history: pd.Series, decay: float = .94, initial_window: int = 252) -> float:
    """Seed with first 252 squared returns, then update through the origin.

    State after processing return r[t] predicts variance at t+1. Under the
    EWMA/IGARCH assumption, expected variance is flat over all future horizons.
    Replaying the expanding prefix is equivalent to sequential daily updates.
    """
    if not np.isfinite(decay) or not 0 < decay < 1:
        raise ForecastError("EWMA decay must be in (0,1).")
    if isinstance(initial_window, bool) or not isinstance(initial_window, int) or initial_window < 1:
        raise ForecastError("Initial window must be a positive integer.")
    values = history_values(history, initial_window)
    state = float(np.mean(values[:initial_window] ** 2))
    for value in values[initial_window:]:
        state = decay * state + (1 - decay) * value**2
    return positive_variance(state)


def garch_variance(history: pd.Series, horizon: int = 21) -> tuple[float, dict]:
    """Refit zero-mean Gaussian GARCH(1,1); average h-step analytic variances.

    Fit 100*r (percentage returns), explicitly disable automatic rescaling,
    and divide variance forecasts and omega by 100**2. All other parameters
    are dimensionless. Abort on nonconvergence or invalid parameters/forecasts.
    """
    values = history_values(history)
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ForecastError("Forecast horizon must be a positive integer.")
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = arch_model(values * 100, mean="Zero", vol="GARCH", p=1, o=0,
                               q=1, dist="normal", rescale=False)
            fit = model.fit(disp="off", show_warning=True,
                            options={"maxiter": 2000, "ftol": 1e-9})
        if fit.convergence_flag != 0 or not fit.optimization_result.success:
            raise ForecastError(f"GARCH convergence failure: {fit.optimization_result.message}")
        params = fit.params
        omega, alpha, beta = (float(params[k]) for k in ["omega", "alpha[1]", "beta[1]"])
        if (not np.isfinite([omega, alpha, beta]).all() or omega <= 0
                or alpha < 0 or beta < 0 or alpha + beta > 1 + 1e-8):
            raise ForecastError(f"Invalid GARCH parameters: {params.to_dict()}")
        path = fit.forecast(horizon=horizon, method="analytic", align="origin",
                            reindex=False).variance.iloc[-1].to_numpy(dtype=float) / 100**2
        if path.shape != (horizon,) or not np.isfinite(path).all() or (path <= 0).any():
            raise ForecastError("Invalid GARCH daily forecast path.")
        diagnostics = dict(omega_decimal_variance=omega / 100**2, alpha=alpha, beta=beta,
                           persistence=alpha + beta, convergence_flag=int(fit.convergence_flag),
                           optimizer_message=str(fit.optimization_result.message),
                           warnings=" | ".join(str(w.message) for w in caught),
                           daily_variance_path=path.tolist())
        return positive_variance(float(path.mean())), diagnostics
    except ForecastError:
        raise
    except Exception as exc:
        raise ForecastError(f"GARCH estimation/forecast failed: {exc}") from exc
