"""Small synthetic examples verify mathematics, never stand in for market data."""
import numpy as np
import pandas as pd
import pytest
from portfolio_risk.risk import (
    simple_returns, portfolio_returns, annualised_volatility, annualised_return,
    historical_var_es, cumulative_wealth, drawdown, maximum_drawdown,
    rolling_volatility, covariance_correlation, summary_table,
)


def test_returns_and_daily_rebalancing():
    prices = pd.DataFrame({"A": [100., 110., 99.], "B": [100., 100., 120.]})
    returns = simple_returns(prices)
    np.testing.assert_allclose(returns, [[.1, 0], [-.1, .2]], atol=1e-14)
    portfolio = portfolio_returns(returns, np.array([.5, .5]))
    np.testing.assert_allclose(portfolio, [.05, .05])
    assert cumulative_wealth(portfolio).iloc[-1] == pytest.approx(1.1025)


@pytest.mark.parametrize("weights", [[.4, .4], [1], [-.1, 1.1], [np.nan, 1]])
def test_invalid_weights(weights):
    with pytest.raises(ValueError):
        portfolio_returns(pd.DataFrame([[0, 0]]), np.array(weights))


def test_volatility_and_geometric_return():
    r = pd.Series([-.01, 0, .01])
    assert annualised_volatility(r) == pytest.approx(.01 * np.sqrt(252))
    constant = pd.Series([.001] * 252)
    assert annualised_return(constant) == pytest.approx(1.001**252 - 1)
    assert annualised_volatility(constant) == pytest.approx(0, abs=1e-14)


def test_loss_quantiles_and_fractional_tail():
    # Losses are 1%, 2%, 3%, 4%; worst 37.5% = 4% plus half of 3%.
    r = pd.Series([-.01, -.02, -.03, -.04])
    var, es = historical_var_es(r, .625)
    assert var == pytest.approx(.03)
    assert es == pytest.approx((.04 + .5 * .03) / 1.5)
    for confidence in [.95, .99]:
        assert historical_var_es(r, confidence) == pytest.approx((.04, .04))
    assert historical_var_es(pd.Series([.01] * 10), .95) == pytest.approx((-.01, -.01))
    assert historical_var_es(pd.Series([-.03, -.03, -.01, .01]), .5) == pytest.approx((.01, .03))


@pytest.mark.parametrize("confidence", [0, 1, -1])
def test_invalid_confidence(confidence):
    with pytest.raises(ValueError):
        historical_var_es(pd.Series([0.]), confidence)


def test_drawdown_includes_initial_capital():
    r = pd.Series([-.1, .1, -.2, .5])
    np.testing.assert_allclose(cumulative_wealth(r), [.9, .99, .792, 1.188])
    np.testing.assert_allclose(drawdown(r), [-.1, -.01, -.208, 0], atol=1e-14)
    assert maximum_drawdown(r) == pytest.approx(-.208)


def test_covariance_and_trailing_window():
    r = pd.DataFrame({"A": [-.01, 0, .01, .02], "B": [-.02, 0, .02, .04]})
    cov, corr = covariance_correlation(r)
    assert cov.loc["A", "B"] == pytest.approx(2 * r.A.var(ddof=1) * 252)
    assert corr.loc["A", "B"] == pytest.approx(1)
    rolling = rolling_volatility(r, 3)
    assert rolling.iloc[:2].isna().all().all()
    assert rolling.A.iloc[2] == pytest.approx(.01 * np.sqrt(252))
    changed = r.copy()
    changed.loc[3, "A"] = 100
    assert rolling_volatility(changed, 3).A.iloc[2] == rolling.A.iloc[2]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, -1.01])
@pytest.mark.parametrize("function", [annualised_volatility, annualised_return, cumulative_wealth,
                                      drawdown, maximum_drawdown,
                                      lambda r: historical_var_es(r, .95)])
def test_series_helpers_reject_invalid_returns(function, bad):
    with pytest.raises(ValueError):
        function(pd.Series([.01, bad, -.01]))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, -1.01])
@pytest.mark.parametrize("function", [rolling_volatility, covariance_correlation, summary_table,
                                      lambda r: portfolio_returns(r, np.array([.5, .5]))])
def test_frame_helpers_reject_invalid_returns(function, bad):
    with pytest.raises(ValueError):
        function(pd.DataFrame({"A": [.01, bad, -.01], "B": [.02, 0, -.02]}))


@pytest.mark.parametrize("function", [annualised_volatility, annualised_return, cumulative_wealth,
                                      drawdown, maximum_drawdown,
                                      lambda r: historical_var_es(r, .95)])
def test_series_helpers_reject_empty_samples(function):
    with pytest.raises(ValueError):
        function(pd.Series([], dtype=float))


def test_sample_volatility_needs_two_observations():
    with pytest.raises(ValueError):
        annualised_volatility(pd.Series([.01]))


def test_total_loss_is_valid_for_wealth_and_drawdown():
    r = pd.Series([.1, -1., .2])
    np.testing.assert_allclose(cumulative_wealth(r), [1.1, 0, 0])
    np.testing.assert_allclose(drawdown(r), [0, -1, -1])
    # Preserve the stricter pre-existing log-compounding convention.
    with pytest.raises(ValueError):
        annualised_return(r)


@pytest.mark.parametrize("window", [0, 1, -1, 2.5, True])
def test_invalid_rolling_windows(window):
    with pytest.raises(ValueError):
        rolling_volatility(pd.DataFrame({"A": [.01, -.01]}), window)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 0, -1])
def test_simple_returns_reject_invalid_prices(bad):
    with pytest.raises(ValueError):
        simple_returns(pd.DataFrame({"A": [100., bad, 101.]}))


def test_covariance_correlation_reject_undefined_correlation():
    with pytest.raises(ValueError, match="constant"):
        covariance_correlation(pd.DataFrame({"A": [0., 0.], "B": [.01, -.01]}))


@pytest.mark.parametrize("function", [rolling_volatility, covariance_correlation, summary_table,
                                      lambda r: portfolio_returns(r, np.array([]))])
def test_frame_helpers_reject_empty_columns(function):
    with pytest.raises(ValueError):
        function(pd.DataFrame(index=[0, 1]))


@pytest.mark.parametrize("confidence", [np.nan, np.inf, -np.inf])
def test_nonfinite_confidence_rejected(confidence):
    with pytest.raises(ValueError):
        historical_var_es(pd.Series([-.01, .01]), confidence)
