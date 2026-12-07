"""Milestone 2 walk-forward experiment; fixed protocol with no test-set tuning."""
from datetime import datetime, timezone
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from .data import load_verified_prices
from .risk import simple_returns
from .forecast_models import (historical_variance, ewma_variance, garch_variance,
                              ForecastError, history_values)
from .forecast_evaluation import compare_models
from .publication import staged_run, publish_run

ETFS = ("SPY", "TLT", "GLD", "VNQ")
PERIODS = {"validation": ("2018-01-01", "2021-01-01"),
           "test": ("2021-01-01", "2026-10-01")}
HORIZON = 21


def evaluation_blocks(index: pd.DatetimeIndex, horizon: int = HORIZON) -> pd.DataFrame:
    """Disjoint target blocks, reset at each period boundary; incomplete tails dropped.

    Forecast date is the close of the session immediately BEFORE target_start.
    Positional stop is exclusive. Every target session belongs to its period.
    """
    if (not isinstance(index, pd.DatetimeIndex) or index.has_duplicates or index.hasnans
            or not index.is_monotonic_increasing or index.tz is not None):
        raise ValueError("Require ascending unique timezone-naive return dates.")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("Horizon must be a positive integer.")
    rows = []
    for period, (start, end) in PERIODS.items():
        positions = np.flatnonzero((index >= start) & (index < end))
        for offset in range(0, len(positions) - horizon + 1, horizon):
            block = positions[offset:offset + horizon]
            first, stop = int(block[0]), int(block[-1]) + 1
            if first < 252:
                raise ValueError("Insufficient pre-origin estimation history.")
            rows.append(dict(period=period, forecast_date=index[first-1],
                             target_start_date=index[first], horizon_end_date=index[stop-1],
                             first=first, stop=stop))
    if not rows:
        raise ValueError("No complete evaluation blocks.")
    return pd.DataFrame(rows)


def forecast_at_origin(history: pd.Series, horizon: int = HORIZON) -> tuple[dict, dict]:
    """Pure historical-prefix interface: no future returns are passed to any model."""
    history_values(history)
    predictions = {"Historical252": historical_variance(history), "EWMA094": ewma_variance(history)}
    predictions["GARCH11"], diagnostics = garch_variance(history, horizon)
    return predictions, diagnostics


def walk_forward(returns: pd.DataFrame, tickers: tuple[str, ...] = ETFS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Refit GARCH at EACH block origin on all expanding history through that close.

    Earlier validation/test returns become available for later origins, but future
    returns never enter estimation. Settings remain fixed across both periods.
    """
    if not tickers or len(set(tickers)) != len(tickers) or not set(tickers).issubset(returns.columns):
        raise ValueError("Require unique available ETF tickers.")
    blocks = evaluation_blocks(returns.index)
    rows, fit_rows = [], []
    for block in blocks.itertuples(index=False):
        for ticker in tickers:
            history = returns[ticker].iloc[:block.first]
            try:
                predictions, diagnostics = forecast_at_origin(history)
            except Exception as exc:
                raise ForecastError(f"{block.period} {ticker} origin {block.forecast_date.date()}: {exc}") from exc
            # Targets are read only AFTER every model has issued its forecast.
            future = returns[ticker].iloc[block.first:block.stop].to_numpy(dtype=float)
            if len(future) != HORIZON or not np.isfinite(future).all() or (future < -1).any():
                raise ValueError("Invalid realised target block.")
            realised = float(np.mean(future**2))
            for model, prediction in predictions.items():
                rows.append(dict(period=block.period, forecast_date=block.forecast_date,
                                 target_start_date=block.target_start_date,
                                 horizon_end_date=block.horizon_end_date, etf=ticker, model=model,
                                 predicted_variance=prediction, realised_variance=realised))
            path = diagnostics.pop("daily_variance_path")
            fit_rows.append(dict(period=block.period, forecast_date=block.forecast_date, etf=ticker,
                                 history_observations=len(history), **diagnostics,
                                 **{f"h{j+1}_daily_variance": v for j, v in enumerate(path)}))
    return pd.DataFrame(rows), pd.DataFrame(fit_rows)


def load_forecasting_returns(root: Path) -> tuple[pd.DataFrame, dict]:
    """Check raw provenance and match saved returns to recomputed price ratios."""
    prices, quality = load_verified_prices(root)
    path = root / "data/processed/daily_returns.csv"
    content = path.read_bytes()
    returns = pd.read_csv(BytesIO(content), index_col=0, parse_dates=True)
    expected = simple_returns(prices)
    if (not returns.index.equals(expected.index) or list(returns.columns) != list(expected.columns)
            or not np.isfinite(returns.to_numpy()).all()
            or not np.allclose(returns.to_numpy(), expected.to_numpy(), rtol=1e-10, atol=1e-12)):
        raise ValueError("Saved daily returns do not match verified raw prices. Rerun Milestone 1 analyse.")
    return returns, dict(quality=quality, returns_sha256=hashlib.sha256(content).hexdigest(),
                         raw_prices_sha256=hashlib.sha256((root / "data/raw/etf_prices.csv").read_bytes()).hexdigest())


def run_forecasting(root: Path, tickers: tuple[str, ...] = ETFS) -> pd.DataFrame:
    """Execute the fixed experiment without downloads or changes to Milestone 1."""
    returns, provenance = load_forecasting_returns(root)
    print(f"Verified returns; forecasting {', '.join(tickers)} with settings fixed before evaluation.", flush=True)
    forecasts, diagnostics = walk_forward(returns, tickers)
    comparison = compare_models(forecasts, returns.index)
    with staged_run(root, "milestone2") as stage:
        reports = stage / "reports"
        reports.mkdir(parents=True, exist_ok=True)
        forecasts.to_csv(reports / "volatility_forecasts.csv", index=False)
        diagnostics.to_csv(reports / "garch_diagnostics.csv", index=False)
        for period in PERIODS:
            comparison[comparison.period == period].to_csv(reports / f"volatility_comparison_{period}.csv", index=False)
        blocks = evaluation_blocks(returns.index)
        manifest = dict(created_at_utc=datetime.now(timezone.utc).isoformat(), **provenance,
                        tickers=tickers, horizon_sessions=HORIZON, history_window=252, ewma_lambda=.94,
                        ewma_initialisation="First 252 historical squared returns; expanding daily recursion",
                        garch="Zero-mean normal GARCH(1,1), 100*r fit, variance /10000, analytic 21-step mean",
                        garch_refit="Every evaluation origin, expanding history; abort on any failed fit",
                        periods=PERIODS, incomplete_tail_sessions={p: int(((returns.index >= a) & (returns.index < b)).sum() % HORIZON)
                                                                   for p, (a, b) in PERIODS.items()},
                        blocks_per_etf=blocks.groupby("period").size().to_dict(),
                        settings_selection="Fixed a priori; no hyperparameter search or final-test tuning",
                        variance_units="decimal daily returns squared, averaged over next 21 sessions",
                        qlike="log(predicted_variance) + realised_variance / predicted_variance",
                        package_versions={p: version(p) for p in ["arch", "numpy", "pandas", "scipy", "exchange_calendars"]})
        (reports / "volatility_experiment.json").write_text(json.dumps(manifest, indent=2) + "\n")
        import os
        cache = root / ".cache/matplotlib"
        cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", str(cache.resolve()))
        from .forecast_plots import forecasting_figures
        forecasting_figures(forecasts, comparison, reports / "figures")
        required=["reports/volatility_forecasts.csv","reports/garch_diagnostics.csv",
                  "reports/volatility_comparison_validation.csv","reports/volatility_comparison_test.csv",
                  "reports/volatility_experiment.json"]
        if "SPY" in tickers:required.append("reports/figures/06_spy_volatility_forecasts.png")
        required.append("reports/figures/07_forecast_errors_by_etf.png")
        publish_run(root,stage,"milestone2",required,("reports/volatility_experiment.json",))
    print(comparison.to_string(index=False))
    return comparison
