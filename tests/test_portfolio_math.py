"""Small analytical covariance/GMV examples; synthetic returns are never research data."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import portfolio_risk.portfolio_math as pm
from portfolio_risk.panel_validation import market_sessions


@pytest.fixture
def history():
    dates=market_sessions();dates=dates[dates<='2017-12-29'][-252:]
    rng=np.random.default_rng(345)
    values=rng.normal(0,.01,(252,4))
    values[:,1]=-.3*values[:,0]+.7*values[:,1]
    return pd.DataFrame(values,index=dates,columns=pm.ASSETS)


def matrix(values):return pd.DataFrame(values,index=pm.ASSETS,columns=pm.ASSETS)


def test_correlation_exact_trailing_sample_and_shrinkage(history):
    raw,shrunk=pm.trailing_correlations(history)
    np.testing.assert_allclose(raw,np.corrcoef(history.to_numpy(),rowvar=False),rtol=1e-12)
    np.testing.assert_allclose(shrunk,.9*raw.to_numpy()+.1*np.eye(4),rtol=1e-12)
    np.testing.assert_allclose(np.diag(shrunk),1)
    assert np.linalg.eigvalsh(shrunk).min()>=.1-1e-12


def test_covariance_reconstruction_and_units(history):
    _,corr=pm.trailing_correlations(history)
    v=pd.Series([.0001,.00004,.00009,.0002],index=pm.ASSETS)
    sigma=pm.covariance_from_variances(v,corr)
    expected=np.diag(np.sqrt(v))@corr@np.diag(np.sqrt(v))
    np.testing.assert_allclose(sigma,expected,rtol=1e-12)
    np.testing.assert_allclose(np.diag(sigma),v,rtol=1e-12)
    assert np.linalg.eigvalsh(sigma).min()>0
    assert pm.matrix_diagnostics(sigma)['condition_number']>1


@pytest.mark.parametrize('damage',['nan','asymmetric','indefinite','wrong_order','negative_diagonal'])
def test_invalid_matrices_rejected(damage):
    values=matrix(np.eye(4))
    if damage=='nan':values.iloc[0,0]=np.nan
    elif damage=='asymmetric':values.iloc[0,1]=.2
    elif damage=='indefinite':values.iloc[0,1]=values.iloc[1,0]=2
    elif damage=='wrong_order':values=values.loc[list(pm.ASSETS[::-1]),list(pm.ASSETS[::-1])]
    else:values.iloc[0,0]=-1
    with pytest.raises(ValueError):pm.matrix_diagnostics(values)


def test_invalid_correlation_diagonal_and_variance_order():
    with pytest.raises(ValueError):pm.matrix_diagnostics(matrix(np.diag([1,1,1,2])),correlation=True)
    with pytest.raises(ValueError):pm.covariance_from_variances(pd.Series([1,2,3,4],index=pm.ASSETS[::-1]),matrix(np.eye(4)))


@pytest.mark.parametrize('value',[0,-.1,np.nan,np.inf])
def test_invalid_forecast_variance_rejected(value):
    v=pd.Series([.1,.2,.3,value],index=pm.ASSETS)
    with pytest.raises(ValueError):pm.covariance_from_variances(v,matrix(np.eye(4)))


def test_equal_variance_identity_has_equal_weight_minimum():
    weights,diagnostics=pm.minimum_variance(matrix(.0001*np.eye(4)))
    np.testing.assert_allclose(weights,.25,atol=1e-10)
    assert diagnostics['daily_variance']==pytest.approx(.000025)
    assert diagnostics['global_gap_scaled']<=pm.GAP_TOL


def test_diagonal_analytic_capped_minimum():
    weights,diagnostics=pm.minimum_variance(matrix(np.diag([1.,2.,3.,4.])*1e-4))
    # First unconstrained inverse-variance weight exceeds .40; reallocate remaining .60.
    expected=np.r_[.4,.6*np.array([1/2,1/3,1/4])/sum([1/2,1/3,1/4])]
    np.testing.assert_allclose(weights,expected,atol=2e-7)
    assert diagnostics['maximum_bound_violation']<=pm.FEASIBILITY_TOL
    assert diagnostics['weight_sum_error']<=pm.FEASIBILITY_TOL


def test_inverse_volatility_cap_is_proportional_water_filling():
    scores=pd.Series([10.,1.,1.,1.],index=pm.ASSETS)
    np.testing.assert_allclose(pm.capped_proportional(scores),[.4,.2,.2,.2])
    scores=pd.Series([100.,50.,2.,1.],index=pm.ASSETS)
    np.testing.assert_allclose(pm.capped_proportional(scores),[.4,.4,.2*2/3,.2/3])


def test_inverse_historical_volatility_uses_sample_std(history):
    w=pm.inverse_historical_volatility(history)
    expected=1/np.std(history.to_numpy(),axis=0,ddof=1)
    expected/=expected.sum()
    assert (expected<.4).all()
    np.testing.assert_allclose(w,expected,rtol=1e-12)


def test_risk_contribution_identities_and_negative_hedging_contributions():
    sigma=matrix(np.array([[1,-.8,0,0],[-.8,1,0,0],[0,0,1,0],[0,0,0,1]])*1e-4)
    weights=pd.Series([.1,.4,.25,.25],index=pm.ASSETS)
    result,rc=pm.portfolio_risk(weights,sigma)
    expected=weights.to_numpy()*(sigma.to_numpy()@weights.to_numpy())
    np.testing.assert_allclose(rc.variance_contribution,expected)
    assert rc.variance_contribution.iloc[0]<0
    assert rc.variance_contribution.sum()==pytest.approx(result['daily_variance'])
    assert rc.percentage_risk_contribution.sum()==pytest.approx(100)
    assert result['annualised_volatility']==pytest.approx(np.sqrt(252*result['daily_variance']))


def test_zero_variance_has_explicit_undefined_percentage_contributions():
    signs=np.array([1,-1,1,-1]);sigma=matrix(np.outer(signs,signs)*1e-4)
    weights=pd.Series(.25,index=pm.ASSETS)
    result,rc=pm.portfolio_risk(weights,sigma)
    assert result['daily_variance']==0
    assert not result['percentage_contributions_defined']
    assert rc.percentage_risk_contribution.isna().all()


@pytest.mark.parametrize('weights',[[.5,.2,.2,.1],[-.1,.3,.4,.4],[.2]*4,[np.nan,.3,.3,.4]])
def test_invalid_weights(weights):
    with pytest.raises(ValueError):pm.validate_weights(pd.Series(weights,index=pm.ASSETS))


def test_solver_failure_never_substitutes_equal_weights(monkeypatch):
    monkeypatch.setattr(pm,'minimize',lambda *a,**k:SimpleNamespace(success=False,status=9,message='Iteration limit'))
    with pytest.raises(ValueError,match='optimisation failed'):pm.minimum_variance(matrix(np.eye(4)))


def test_false_success_with_nonoptimal_weights_is_rejected(monkeypatch):
    fake=SimpleNamespace(success=True,status=0,message='bad solver',x=np.full(4,.25),fun=1.,nit=1)
    monkeypatch.setattr(pm,'minimize',lambda *a,**k:fake)
    with pytest.raises(ValueError,match='optimality gap'):pm.minimum_variance(matrix(np.diag([1,2,3,4])))


def test_missing_duplicate_and_future_historical_dates(history):
    with pytest.raises(ValueError):pm.validate_history(history.iloc[1:])
    bad=history.copy();bad.index=pd.DatetimeIndex([history.index[0]]+list(history.index[:-1]))
    with pytest.raises(ValueError):pm.validate_history(bad)
    with pytest.raises(ValueError):pm.validate_history(history,history.index[-2])
