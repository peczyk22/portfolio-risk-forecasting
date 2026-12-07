"""Causal daily features and explicitly dated 21-session forward labels."""
import numpy as np
import pandas as pd

FEATURES = tuple([f"variance_{w}" for w in (5, 21, 63, 252)] +
                 ["absolute_return", "squared_return", "ewma_094", "downside_variance_21"])


def validate_series(returns: pd.Series) -> None:
    """Require sorted unique, timezone-naive session labels and finite simple returns."""
    if (not isinstance(returns.index, pd.DatetimeIndex) or returns.index.has_duplicates
            or returns.index.hasnans or returns.index.tz is not None
            or not returns.index.is_monotonic_increasing or len(returns) < 252
            or not np.isfinite(returns.to_numpy(dtype=float)).all() or (returns < -1).any()):
        raise ValueError("Require at least 252 valid chronological daily returns.")


def make_features(returns: pd.Series) -> pd.DataFrame:
    """All row-t features use only returns through t, available after that close.

    Downside variance uses all 21 days in its denominator, with zero for gains.
    EWMA starts at row 251 using the first 252 squares, matching Milestone 2.
    """
    validate_series(returns)
    squared = returns**2
    features = pd.DataFrame({f"variance_{w}": squared.rolling(w, min_periods=w).mean()
                             for w in (5, 21, 63, 252)}, index=returns.index)
    features["absolute_return"] = returns.abs()
    features["squared_return"] = squared
    state = float(squared.iloc[:252].mean())
    ewma = np.full(len(returns), np.nan)
    ewma[251] = state
    for i in range(252, len(returns)):
        state = .94 * state + .06 * squared.iloc[i]
        ewma[i] = state
    features["ewma_094"] = ewma
    features["downside_variance_21"] = squared.where(returns < 0, 0).rolling(21, min_periods=21).mean()
    return features.loc[:, list(FEATURES)]


def make_labels(returns: pd.Series, horizon: int = 21) -> pd.DataFrame:
    """Row s labels ONLY s+1,...,s+H, with date of last required observation."""
    validate_series(returns)
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("Horizon must be a positive integer.")
    shifted = pd.concat([(returns**2).shift(-j) for j in range(1, horizon + 1)], axis=1)
    return pd.DataFrame({"realised_variance": shifted.mean(axis=1, skipna=False),
                         "label_end_date": returns.index.to_series().shift(-horizon)})


def eligible_training(features: pd.DataFrame, labels: pd.DataFrame,
                      origin: pd.Timestamp) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Purge unavailable labels: s+21 <= origin, including equality at the close."""
    if not features.index.equals(labels.index) or list(features.columns) != list(FEATURES):
        raise ValueError("Features and labels must have identical dates and expected feature columns.")
    eligible = ((features.index < origin) & (labels.label_end_date <= origin)
                & features.notna().all(axis=1))
    x = features.loc[eligible]
    y = labels.loc[eligible, "realised_variance"]
    if len(x) < 252 or not np.isfinite(x.to_numpy()).all() or not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("Require at least 252 complete positive-variance historical training labels.")
    ends = labels.loc[eligible, "label_end_date"]
    if (ends > origin).any() or (x.index >= origin).any():
        raise ValueError("Future training labels detected.")
    return x, y, dict(training_rows=len(x), last_training_origin=x.index[-1],
                       last_training_label_end=ends.max())
