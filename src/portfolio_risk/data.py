"""Market-data ingestion with strict validation and provenance."""
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import hashlib
import csv
from io import StringIO
from io import BytesIO
import json
import platform
import warnings
import exchange_calendars as xcals
import numpy as np
import pandas as pd

TICKERS = ["SPY", "IWM", "EFA", "EEM", "IEF", "TLT", "LQD", "HYG", "GLD", "VNQ"]
START, END = "2010-01-01", "2026-10-01"


def read_market_csv(content: bytes) -> pd.DataFrame:
    """Validate the original header before pandas can mangle duplicate tickers."""
    try:
        header=next(csv.reader(StringIO(content.decode("utf-8-sig"))))
    except (StopIteration, UnicodeError, csv.Error) as exc:
        raise ValueError("Invalid or empty market CSV header.") from exc
    if len(header)!=len(set(header)):
        raise ValueError("Duplicate CSV column headers are ambiguous.")
    if len(header)!=len(TICKERS)+1 or set(header[1:])!=set(TICKERS):
        raise ValueError("Market CSV requires one date column and exactly the ten ETF columns.")
    return pd.read_csv(BytesIO(content), index_col=0)


def extract_close(frame: pd.DataFrame) -> pd.DataFrame:
    """Extract adjusted Close from either yfinance MultiIndex orientation."""
    if frame is None or frame.empty:
        raise ValueError("Download returned no data. Supply a local adjusted-price CSV.")
    if isinstance(frame.columns, pd.MultiIndex):
        levels = [i for i in range(frame.columns.nlevels)
                  if "Close" in frame.columns.get_level_values(i)]
        if len(levels) != 1:
            raise ValueError("Cannot identify the Close price level.")
        frame = frame.xs("Close", axis=1, level=levels[0])
    return frame


def validate_prices(prices: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Require complete XNYS daily sessions and positive finite prices.

    Timestamps represent exchange-local civil dates. Aware timestamps are first
    converted to America/New_York; naive timestamps are treated as local labels.
    Intraday times are normalized only after rejecting duplicate trading dates.
    """
    missing = sorted(set(TICKERS) - set(prices.columns))
    if missing:
        raise ValueError(f"Missing tickers: {missing}")
    if prices.columns.duplicated().any():
        raise ValueError("Duplicate ticker columns.")
    prices = prices.loc[:, TICKERS].copy()
    prices.index = pd.to_datetime(prices.index, errors="raise")
    if prices.index.isna().any() or prices.index.has_duplicates:
        raise ValueError("Invalid or duplicate dates.")
    if prices.index.tz is not None:
        prices.index = prices.index.tz_convert("America/New_York").tz_localize(None)
    trading_dates = prices.index.normalize()
    duplicates = trading_dates[trading_dates.duplicated(keep=False)].unique()
    if len(duplicates):
        raise ValueError(f"Multiple observations for trading dates: {duplicates.strftime('%Y-%m-%d').tolist()}")
    prices.index = trading_dates
    if not prices.index.is_monotonic_increasing:
        raise ValueError("Dates must be ascending.")
    if len(prices) < 22:
        raise ValueError("Need at least 22 price observations.")
    prices = prices.apply(pd.to_numeric, errors="raise")
    missing_counts = prices.isna().sum().to_dict()
    if not np.isfinite(prices.to_numpy()).all() or (prices <= 0).any().any():
        raise ValueError(f"Missing/nonfinite/nonpositive prices. Missing counts: {missing_counts}")
    # Explicit calendar bounds avoid the library's rolling default history.
    expected = xcals.get_calendar("XNYS", start=START, end=END).sessions
    expected = expected[(expected >= START) & (expected < END)]
    missing_sessions = expected.difference(prices.index).strftime("%Y-%m-%d").tolist()
    unexpected_sessions = prices.index.difference(expected).strftime("%Y-%m-%d").tolist()
    if missing_sessions or unexpected_sessions:
        raise ValueError(f"XNYS session coverage mismatch. Missing sessions: {missing_sessions}; "
                         f"unexpected sessions: {unexpected_sessions}")
    returns = prices.pct_change(fill_method=None)
    flagged = returns.abs().gt(.20).stack()
    outliers = [{"date": str(date.date()), "ticker": ticker,
                 "return": float(returns.loc[date, ticker])}
                for date, ticker in flagged[flagged].index]
    gaps = prices.index.to_series().diff().dt.days
    long_gaps = [str(d.date()) for d in gaps[gaps > 7].index]
    issues = dict(calendar="XNYS", calendar_version=version("exchange_calendars"),
                  expected_sessions=len(expected), missing_sessions=missing_sessions,
                  unexpected_sessions=unexpected_sessions, rows=len(prices), first_date=str(prices.index[0].date()),
                  last_date=str(prices.index[-1].date()), missing_counts=missing_counts,
                  suspicious_returns=outliers, gaps_over_7_calendar_days=long_gaps)
    if outliers or long_gaps:
        warnings.warn(f"Review data quality: {len(outliers)} moves above 20%; "
                      f"{len(long_gaps)} gaps above 7 calendar days. See metadata.", stacklevel=2)
    prices.index.name = "Date"
    return prices, issues


def obtain_prices(root: Path, local_csv: Path | None = None,
                  source_description: str | None = None) -> pd.DataFrame:
    """Download prices or ingest an explicitly identified adjusted-price CSV."""
    if local_csv:
        if not source_description:
            raise ValueError("Local CSV requires --source describing origin and adjustment convention.")
        frame = read_market_csv(local_csv.read_bytes())
        source = source_description
    else:
        import yfinance as yf
        yf.set_tz_cache_location(str(root / ".cache/yfinance"))
        source = "Yahoo Finance via yfinance.download"
        frame = extract_close(yf.download(TICKERS, start=START, end=END, interval="1d",
                                         auto_adjust=True, progress=False, keepna=True,
                                         threads=False, timeout=20))
    prices, quality = validate_prices(frame)
    folder = root / "data/raw"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "etf_prices.csv"
    prices.to_csv(path)
    metadata = dict(source=source, retrieved_at_utc=datetime.now(timezone.utc).isoformat(),
                    retrieval_note="Local ingestion time; original retrieval date unknown" if local_csv else "Download time",
                    requested_start=START, requested_end_exclusive=END, frequency="1d",
                    auto_adjust=True if not local_csv else "User attests adjusted Close via --source",
                    adjustment_convention="Split- and dividend-adjusted Close; no filling or repair",
                    tickers=TICKERS, local_input=str(local_csv.resolve()) if local_csv else None,
                    python_version=platform.python_version(),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    package_versions={p: version(p) for p in
                                      ["numpy", "pandas", "scipy", "yfinance", "matplotlib", "seaborn", "pytest",
                                       "exchange_calendars"]},
                    quality=quality)
    (folder / "etf_prices.metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return prices


def load_verified_prices(root: Path) -> tuple[pd.DataFrame, dict]:
    """Verify raw bytes against metadata before parsing or analysing them.

    Parse the same byte snapshot that was hashed, avoiding a read/hash race.
    Metadata is an integrity record, not a cryptographic proof of authenticity.
    """
    folder = root / "data/raw"
    path = folder / "etf_prices.csv"
    metadata_path = folder / "etf_prices.metadata.json"
    try:
        metadata = json.loads(metadata_path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot verify provenance: missing or invalid metadata {metadata_path}") from exc
    expected = metadata.get("sha256") if isinstance(metadata, dict) else None
    if not isinstance(expected, str) or len(expected) != 64 or any(
            char not in "0123456789abcdef" for char in expected):
        raise ValueError("Cannot verify provenance: metadata requires a valid SHA-256 checksum.")
    content = path.read_bytes()
    actual = hashlib.sha256(content).hexdigest()
    if actual != expected:
        raise ValueError(f"Raw CSV checksum mismatch: expected {expected}, got {actual}. "
                         "Dataset changed unexpectedly; restore the original or explicitly re-ingest "
                         "the intended source with provenance. Analysis aborted.")
    return validate_prices(read_market_csv(content))
