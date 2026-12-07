"""Offline ingestion checks using explicitly synthetic fixtures."""
import exchange_calendars as xcals
import numpy as np
import pandas as pd
import pytest
from portfolio_risk.data import TICKERS, extract_close, validate_prices


@pytest.fixture
def prices():
    dates = xcals.get_calendar("XNYS", start="2010-01-01", end="2026-10-01").sessions
    dates = dates[dates < "2026-10-01"]
    return pd.DataFrame(100., index=dates, columns=TICKERS)


def test_valid_prices(prices):
    validated, report = validate_prices(prices)
    assert list(validated.columns) == TICKERS
    assert report["suspicious_returns"] == []


@pytest.mark.parametrize("orientation", ["price_first", "ticker_first"])
def test_multiindex_extraction(prices, orientation):
    frame = pd.concat({"Open": prices * .99, "Close": prices}, axis=1)
    if orientation == "ticker_first":
        frame = frame.swaplevel(axis=1)
    pd.testing.assert_frame_equal(extract_close(frame), prices)


@pytest.mark.parametrize("issue", ["missing_ticker", "nan", "zero", "negative", "infinity",
                                  "duplicate_date", "unsorted", "short_coverage"])
def test_invalid_prices(prices, issue):
    if issue == "missing_ticker":
        prices = prices.drop(columns="SPY")
    elif issue in {"nan", "zero", "negative", "infinity"}:
        prices.iloc[2, 0] = {"nan": np.nan, "zero": 0, "negative": -1, "infinity": np.inf}[issue]
    elif issue == "duplicate_date":
        prices = pd.concat([prices.iloc[:1], prices])
    elif issue == "unsorted":
        prices = prices.iloc[::-1]
    else:
        prices = prices.iloc[:30]
    with pytest.raises(ValueError):
        validate_prices(prices)


def test_outliers_reported_without_repair(prices):
    prices.iloc[10, 0] = 130
    with pytest.warns(UserWarning, match="moves above 20%"):
        validated, report = validate_prices(prices)
    assert len(report["suspicious_returns"]) == 2
    assert validated.iloc[10, 0] == 130


def test_missing_whole_session_is_rejected(prices):
    missing = pd.Timestamp("2010-05-27")
    with pytest.raises(ValueError, match=r"Missing sessions: \['2010-05-27'\]"):
        validate_prices(prices.drop(index=missing))


@pytest.mark.parametrize("date", ["2010-01-01", "2010-01-09", "2012-10-29", "2012-10-30",
                                  "2018-12-05", "2025-01-09", "2026-10-01"])
def test_unexpected_session_is_reported(prices, date):
    extra = pd.DataFrame(100., index=pd.DatetimeIndex([date]), columns=TICKERS)
    with pytest.raises(ValueError, match=f"unexpected sessions:.*{date}"):
        validate_prices(pd.concat([prices, extra]).sort_index())


def test_holidays_and_exceptional_closures_are_not_missing(prices):
    # Explicit known closures ensure the fixture does not substitute weekdays.
    for date in ["2010-01-01", "2012-10-29", "2012-10-30", "2018-12-05", "2025-01-09"]:
        assert pd.Timestamp(date) not in prices.index
    _, quality = validate_prices(prices)
    assert quality["calendar"] == "XNYS"
    assert quality["missing_sessions"] == quality["unexpected_sessions"] == []
    assert pd.Timestamp("2012-10-31") in prices.index
    # Early closes remain valid sessions.
    assert pd.Timestamp("2024-11-29") in prices.index


@pytest.mark.parametrize("timezone", [None, "America/New_York", "UTC"])
def test_multiple_timestamps_on_same_trading_date_rejected(prices, timezone):
    extra = prices.iloc[[100]].copy()
    extra.index = pd.DatetimeIndex([extra.index[0].to_pydatetime().replace(hour=16)])
    combined = pd.concat([prices, extra]).sort_index()
    if timezone:
        combined.index = combined.index.tz_localize("America/New_York").tz_convert(timezone)
    with pytest.raises(ValueError, match="Multiple observations for trading dates"):
        validate_prices(combined)


def test_timezone_aware_session_labels(prices):
    prices.index = prices.index.tz_localize("America/New_York").tz_convert("UTC")
    validated, _ = validate_prices(prices)
    assert validated.index.tz is None
    assert validated.index[0] == pd.Timestamp("2010-01-04")


@pytest.mark.parametrize("position", [0, -1])
def test_missing_boundary_session_rejected(prices, position):
    date = prices.index[position]
    with pytest.raises(ValueError, match=f"Missing sessions:.*{date:%Y-%m-%d}"):
        validate_prices(prices.drop(index=date))
