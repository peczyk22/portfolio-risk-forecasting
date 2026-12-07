"""Synthetic mathematical tests; no fixtures are represented as market data."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from arch import arch_model
import portfolio_risk.forecast_models as models


def test_historical_uses_last_252_squared_returns_without_centering():
    history = pd.Series([.5] * 20 + [.01, -.02] * 126)
    assert models.historical_variance(history) == pytest.approx((.01**2+.02**2)/2)
    assert models.historical_variance(pd.Series([.01] * 252)) == pytest.approx(.0001)


def test_ewma_initial_seed_and_updates():
    r = pd.Series([.01, -.02, .03, -.04])
    initial = (.01**2+.02**2)/2
    expected = .94 * (.94 * initial + .06 * .03**2) + .06 * .04**2
    assert models.ewma_variance(r, initial_window=2) == pytest.approx(expected)
    assert models.ewma_variance(r.iloc[:2], initial_window=2) == pytest.approx(initial)


@pytest.mark.parametrize("fn", [models.historical_variance, models.ewma_variance, models.garch_variance])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, -1.1])
def test_models_reject_invalid_history(fn, value):
    history = pd.Series([.01] * 252 + [value])
    with pytest.raises(models.ForecastError):
        fn(history)


@pytest.mark.parametrize("fn", [models.historical_variance, models.ewma_variance, models.garch_variance])
def test_models_reject_short_history(fn):
    with pytest.raises(models.ForecastError):
        fn(pd.Series([.01] * 251))


@pytest.mark.parametrize("fn", [models.historical_variance, models.ewma_variance])
def test_zero_variance_is_rejected_without_clipping(fn):
    with pytest.raises(models.ForecastError, match="positive"):
        fn(pd.Series(np.zeros(252)))


@pytest.mark.parametrize("value", [0., -1., np.nan, np.inf])
def test_positive_forecast_requirement(value):
    with pytest.raises(models.ForecastError):
        models.positive_variance(value)


def test_garch_real_fit_units_and_multistep_recursion():
    # Deterministic seeded heteroskedastic sample, solely for testing estimation.
    rng = np.random.default_rng(42)
    r = np.empty(1500)
    variance = .0001
    for i in range(len(r)):
        r[i] = np.sqrt(variance) * rng.normal()
        variance = .000005 + .08 * r[i]**2 + .87 * variance
    prediction, info = models.garch_variance(pd.Series(r))
    independent = arch_model(100*r, mean="Zero", vol="GARCH", p=1, q=1,
                             dist="normal", rescale=False).fit(disp="off", options={"maxiter":2000,"ftol":1e-9})
    assert independent.convergence_flag == 0
    expected_path = independent.forecast(horizon=21,reindex=False).variance.iloc[-1].to_numpy()/10000
    np.testing.assert_allclose(info["daily_variance_path"], expected_path, rtol=1e-10)
    assert prediction == pytest.approx(expected_path.mean(), rel=1e-10)
    path = np.asarray(info["daily_variance_path"])
    np.testing.assert_allclose(path[1:], info["omega_decimal_variance"] + info["persistence"] * path[:-1])
    h1 = (float(independent.params['omega']) + float(independent.params['alpha[1]']) * (100*r[-1])**2
          + float(independent.params['beta[1]']) * independent.conditional_volatility[-1]**2)/10000
    assert path[0] == pytest.approx(h1)
    assert 0 < prediction < .01


def test_garch_explicit_nonconvergence(monkeypatch):
    failed = SimpleNamespace(convergence_flag=9,
                             optimization_result=SimpleNamespace(success=False,message="Iteration limit"))
    monkeypatch.setattr(models,"arch_model",lambda *args,**kwargs: SimpleNamespace(fit=lambda **kwargs: failed))
    with pytest.raises(models.ForecastError,match="convergence failure.*Iteration limit"):
        models.garch_variance(pd.Series([.01,-.01]*126))


def test_garch_invalid_path_is_not_accepted(monkeypatch):
    fake = SimpleNamespace(convergence_flag=0, optimization_result=SimpleNamespace(success=True,message="OK"),
                           params=pd.Series({"omega":.01,"alpha[1]":.1,"beta[1]":.8}),
                           forecast=lambda **kw:SimpleNamespace(variance=pd.DataFrame([[np.nan]*21])))
    monkeypatch.setattr(models,"arch_model",lambda *a,**kw:SimpleNamespace(fit=lambda **kw:fake))
    with pytest.raises(models.ForecastError,match="forecast path"):
        models.garch_variance(pd.Series([.01,-.01]*126))
