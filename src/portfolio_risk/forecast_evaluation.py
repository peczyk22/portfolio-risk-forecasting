"""Losses for matched predictions and realised average daily variances."""
import numpy as np
import pandas as pd
from .panel_validation import validate_panel
from .numerics import checked_arithmetic, require_finite

MODELS = ("Historical252", "EWMA094", "GARCH11")


def variance_losses(realised: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """QLIKE=log(f)+y/f; bias=f-y. No clipping; zero realised targets allowed.

    QLIKE omits target-only constants, which do not affect model rankings and
    avoids log(0) for a zero realised variance. Negative QLIKE is legitimate.
    """
    y, f = np.asarray(realised, dtype=float), np.asarray(predicted, dtype=float)
    if (y.ndim != 1 or y.size == 0 or y.shape != f.shape
            or not np.isfinite(y).all() or not np.isfinite(f).all()
            or (y < 0).any() or (f <= 0).any()):
        raise ValueError("Require paired finite nonnegative realised and positive predicted variances.")
    with checked_arithmetic("Variance losses"):
        error = f - y
        result = dict(qlike=float(np.mean(np.log(f) + y / f)), mse=float(np.mean(error**2)),
                      mae=float(np.mean(np.abs(error))), bias=float(np.mean(error)))
    require_finite(list(result.values()), "Variance losses")
    return result


def compare_models(forecasts: pd.DataFrame, sessions: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """Enforce identical dates/targets for all three models before scoring."""
    forecasts = validate_panel(forecasts, MODELS, sessions)
    rows = []
    for (period, etf, model), frame in forecasts.groupby(["period", "etf", "model"], sort=False):
        rows.append(dict(period=period, etf=etf, model=model, blocks=len(frame),
                         **variance_losses(frame.realised_variance.to_numpy(),
                                           frame.predicted_variance.to_numpy())))
    return pd.DataFrame(rows)
