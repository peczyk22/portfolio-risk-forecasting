"""Analytical stress examples: actual drift, cash, no trades and exact risk units."""
import numpy as np
import pandas as pd
import pytest
from research_extensions.milestone6.specification import ASSETS,EXPOSURES,SHOCKS,MULTIPLIERS,BLENDS
from research_extensions.milestone6.mathematics import shock,stress_covariance,covariance_risk,invested_weights


def weights(values=None):return pd.Series([.1,.2,.1,.1,.5] if values is None else values,index=EXPOSURES,dtype=float)
def corr(rho=0.):return pd.DataFrame((1-rho)*np.eye(4)+rho*np.ones((4,4)),index=ASSETS,columns=ASSETS)
def variances():return pd.Series(np.array([1,4,9,16])*1e-4,index=ASSETS)


def test_exact_requested_scenario_grid():
    assert SHOCKS['S1']['returns']==[-.20,.05,.03,-.25]
    assert SHOCKS['S2']['returns']==[-.15,-.20,-.05,-.22]
    assert SHOCKS['S3']['returns']==[-.25,-.12,-.10,-.30]
    assert MULTIPLIERS==(1.,1.5,2.) and BLENDS==(0.,.5,1.)


def test_shock_pnl_cash_mark_to_market_and_post_weights():
    w=weights();r=pd.Series(SHOCKS['S1']['returns'],index=ASSETS)
    summary,h=shock(2.,w,r)
    assert summary['portfolio_return']==pytest.approx(-.032)
    assert summary['signed_pnl']==pytest.approx(-.064) and summary['ending_wealth']==pytest.approx(1.936)
    assert summary['positive_loss_fraction']==pytest.approx(.032) and summary['positive_loss_dollars']==pytest.approx(.064)
    expected=2*w.to_numpy()*(1+np.r_[r.to_numpy(),0])
    np.testing.assert_allclose(h.ending_holding,expected)
    np.testing.assert_allclose(h.postshock_weight,expected/1.936)
    assert h.signed_pnl.sum()==pytest.approx(summary['signed_pnl'])
    assert h.return_contribution.sum()==pytest.approx(summary['portfolio_return'])
    assert h[h.etf=='CASH'].signed_pnl.iloc[0]==0 and h[h.etf=='CASH'].ending_holding.iloc[0]==1
    assert summary['transaction_cost']==0 and summary['trades']==0
    assert summary['postshock_herfindahl']==pytest.approx(sum((expected/1.936)**2))


def test_gain_is_not_a_positive_loss_and_cash_only_is_unaffected():
    summary,h=shock(1.,weights(),pd.Series(.1,index=ASSETS))
    assert summary['portfolio_return']==pytest.approx(.05) and summary['positive_loss_dollars']==0
    cash,positions=shock(3.,weights([0,0,0,0,1]),pd.Series(SHOCKS['S3']['returns'],index=ASSETS))
    assert cash['ending_wealth']==3 and cash['portfolio_return']==0
    assert not cash['pnl_percentages_defined'] and positions.pnl_percentage.isna().all()
    np.testing.assert_array_equal(positions.postshock_weight,[0,0,0,0,1])


def test_bankruptcy_has_defined_wealth_pnl_and_explicitly_undefined_weights():
    summary,h=shock(2.,weights([.25]*4+[0]),pd.Series(-1.,index=ASSETS))
    assert summary['portfolio_return']==-1 and summary['ending_wealth']==0 and summary['signed_pnl']==-2
    assert not summary['post_weights_defined'] and h.postshock_weight.isna().all()
    assert np.isnan(summary['postshock_herfindahl']) and summary['positive_loss_fraction']==1


def test_drift_above_target_cap_is_valid_actual_exposure():
    w=weights([.6,.2,.1,.1,0]);invested_weights(w)
    summary,_=shock(1,w,pd.Series([-.2,0,0,0],index=ASSETS))
    assert summary['portfolio_return']==pytest.approx(-.12)


@pytest.mark.parametrize('bad',[np.nan,np.inf,-np.inf,-1.01])
def test_invalid_shock_returns_rejected(bad):
    r=pd.Series([bad,0.,0.,0.],index=ASSETS)
    with pytest.raises(ValueError):shock(1.,weights(),r)


@pytest.mark.parametrize('damage',['wrong_order','missing','strings','extra_cash'])
def test_wrong_shock_labels_or_types_rejected(damage):
    r=pd.Series(SHOCKS['S1']['returns'],index=ASSETS)
    if damage=='wrong_order':r=r.iloc[::-1]
    elif damage=='missing':r=r.iloc[:3]
    elif damage=='strings':r=r.astype(str)
    else:r.loc['CASH']=0.
    with pytest.raises(ValueError):shock(1.,weights(),r)


@pytest.mark.parametrize('bad',[0,-1,np.nan,np.inf])
def test_invalid_initial_wealth_rejected(bad):
    with pytest.raises(ValueError):shock(bad,weights(),pd.Series(0.,index=ASSETS))


@pytest.mark.parametrize('values',[[-.1,.2,.2,.2,.5],[.1]*5,[np.nan,.2,.1,.1,.5],[np.inf,0,0,0,0]])
def test_invalid_weights_rejected(values):
    with pytest.raises(ValueError):invested_weights(weights(values))


def test_wrong_weight_order_rejected():
    with pytest.raises(ValueError):invested_weights(weights().iloc[::-1])


@pytest.mark.parametrize('multiplier',[1.,1.5,2.])
@pytest.mark.parametrize('blend',[0.,.5,1.])
def test_covariance_grid_psd_units_and_exact_volatility_scaling(multiplier,blend):
    v=variances();original=corr(-.2);c,s=stress_covariance(v,original,multiplier,blend)
    equicorrelation=.2*np.eye(4)+.8*np.ones((4,4));expected_c=(1-blend)*original.to_numpy()+blend*equicorrelation
    np.testing.assert_allclose(c,expected_c)
    np.testing.assert_allclose(np.diag(c),1)
    np.testing.assert_allclose(np.diag(s),multiplier**2*v)
    assert np.linalg.eigvalsh(c).min()>=-1e-12 and np.linalg.eigvalsh(s).min()>0
    _,base=stress_covariance(v,original,1.,blend)
    r,_=covariance_risk(weights(),s);b,_=covariance_risk(weights(),base)
    assert r['daily_variance']==pytest.approx(multiplier**2*b['daily_variance'])
    assert r['annualised_volatility']==pytest.approx(multiplier*b['annualised_volatility'])
    assert r['diversification_ratio']==pytest.approx(b['diversification_ratio'])


def test_cash_not_renormalised_out_of_covariance_risk_and_contribution_identity():
    _,sigma=stress_covariance(variances(),corr(),1,0)
    risk,rc=covariance_risk(weights(),sigma)
    expected=np.array([.1,.2,.1,.1])**2*variances().to_numpy()
    assert risk['daily_variance']==pytest.approx(.000042)
    np.testing.assert_allclose(rc.variance_contribution,np.r_[expected,0])
    assert rc.percentage_risk_contribution.sum()==pytest.approx(100)
    assert risk['annualised_volatility']==pytest.approx(np.sqrt(252*.000042))
    assert risk['undiversified_daily_volatility']==pytest.approx(.012)


def test_negative_hedging_contributions_retained():
    c=corr();c.iloc[0,1]=c.iloc[1,0]=-.8
    v=pd.Series(1e-4,index=ASSETS);_,sigma=stress_covariance(v,c,1,0)
    r,rc=covariance_risk(weights([.1,.4,.25,.25,0]),sigma)
    assert rc.variance_contribution.iloc[0]<0
    assert rc.variance_contribution.sum()==pytest.approx(r['daily_variance'])


def test_pure_cash_zero_risk_has_explicit_undefined_ratios():
    _,s=stress_covariance(variances(),corr(),2,1)
    r,rc=covariance_risk(weights([0,0,0,0,1]),s)
    assert r['daily_variance']==0 and r['annualised_volatility']==0
    assert not r['risk_percentages_defined'] and rc.percentage_risk_contribution.isna().all()
    assert not r['diversification_ratio_defined'] and not r['volatility_reduction_defined']


def test_correlation_080_can_reduce_originally_higher_correlation():
    v=pd.Series(.0001,index=ASSETS);w=weights([.25]*4+[0])
    _,original=stress_covariance(v,corr(.95),1,0);c,stressed=stress_covariance(v,corr(.95),1,1)
    a,_=covariance_risk(w,original);b,_=covariance_risk(w,stressed)
    assert b['daily_variance']<a['daily_variance']  # do not force a false monotonic risk increase
    assert b['diversification_ratio']>a['diversification_ratio']


@pytest.mark.parametrize('damage',['nan','asymmetric','indefinite','wrong_order','diagonal'])
def test_invalid_original_matrices_rejected(damage):
    c=corr()
    if damage=='nan':c.iloc[0,1]=np.nan
    elif damage=='asymmetric':c.iloc[0,1]=.2
    elif damage=='indefinite':c.iloc[0,1]=c.iloc[1,0]=2
    elif damage=='wrong_order':c=c.iloc[::-1,::-1]
    else:c.iloc[0,0]=2
    with pytest.raises(ValueError):stress_covariance(variances(),c,1,0)


@pytest.mark.parametrize('m,a',[(0,0),(-1,0),(np.nan,0),(np.inf,0),(1,-.1),(1,1.1),(1,np.nan),(True,0),(1,True)])
def test_invalid_stress_parameters_rejected(m,a):
    with pytest.raises(ValueError):stress_covariance(variances(),corr(),m,a)


@pytest.mark.parametrize('bad',[0,-1,np.nan,np.inf])
def test_invalid_forecast_variance_rejected(bad):
    v=variances();v.iloc[0]=bad
    with pytest.raises(ValueError):stress_covariance(v,corr(),1,0)


def test_extreme_arithmetic_rejected_instead_of_nonfinite_outputs():
    with pytest.raises(ValueError):shock(1e308,weights(),pd.Series(1e308,index=ASSETS))
    with pytest.raises(ValueError):stress_covariance(variances(),corr(),1e308,0)
