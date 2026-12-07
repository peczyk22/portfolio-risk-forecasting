"""Analytical and adversarial accounting checks; no synthetic research outputs."""
import numpy as np
import pandas as pd
import pytest
from portfolio_risk.backtest_engine import rebalance,simulate_strategy
from portfolio_risk.portfolio_math import ASSETS
from portfolio_risk.panel_validation import market_sessions


@pytest.fixture
def market():
    dates=market_sessions();dates=dates[(dates>='2017-12-29')&(dates<='2018-02-06')]
    returns=pd.DataFrame(0.,index=dates[1:],columns=ASSETS)
    targets=pd.DataFrame([[.25]*4,[.4,.2,.2,.2]],index=dates[[0,21]],columns=ASSETS)
    return returns,targets


def test_initial_cash_and_next_close_latency(market):
    r,t=market;r.iloc[0]=[1,0,0,0];r.iloc[1]=[.2,0,0,0]
    d,h=simulate_strategy(r,t,0)
    assert d.gross_return.iloc[0]==0 and d.ending_wealth.iloc[0]==1
    assert d.date.iloc[0]==pd.Timestamp('2018-01-02')  # New Year's closure respected
    assert d.executed_target_origin.iloc[0]==pd.Timestamp('2017-12-29')
    assert pd.isna(d.return_target_origin.iloc[0])
    assert d.return_target_origin.iloc[1]==pd.Timestamp('2017-12-29')
    assert d.gross_return.iloc[1]==pytest.approx(.05)
    assert d.ending_wealth.iloc[1]==pytest.approx(1.05)
    assert h[h.date==d.date.iloc[0]].beginning_holding.eq(0).all()


@pytest.mark.parametrize('bps',[0,5,10,20])
def test_exact_initial_purchase_fee(bps):
    c=bps/10000;result=rebalance(np.zeros(4),1.,np.full(4,.25),bps)
    np.testing.assert_allclose(result['holdings'],np.full(4,.25)/(1+c),rtol=1e-13)
    assert result['traded_notional']==pytest.approx(1/(1+c))
    assert result['cost']==pytest.approx(c/(1+c))
    assert result['cash']==0 and result['sales']==0
    assert result['cost']+result['holdings'].sum()==pytest.approx(1)


def test_both_sides_fee_and_analytic_post_cost_wealth():
    # h=(.4,.2,.2,.2), target=(.2,.4,.2,.2); post-cost unchanged allocations
    # also sell slightly to fund fees: total ETF notional = .4 + .2*C, W_after=1-C.
    c=.001;cost=.4*c/(1-.2*c)
    result=rebalance([.4,.2,.2,.2],0,[.2,.4,.2,.2],10)
    assert result['cost']==pytest.approx(cost,abs=1e-15)
    assert result['holdings'].sum()==pytest.approx(1-cost)
    assert result['traded_notional']==pytest.approx(.4+.2*cost)
    assert result['cost']==pytest.approx(c*(result['purchases']+result['sales']))
    assert result['sales']-result['purchases']==pytest.approx(cost)
    assert result['half_notional_turnover']*2==pytest.approx(result['two_sided_turnover'])


def test_natural_drift_mark_to_market_and_cap_scope(market):
    r,t=market;r.iloc[1]=[1,0,0,0]
    d,h=simulate_strategy(r,t,0)
    spy=h[(h.etf=='SPY')&(h.date==r.index[1])].iloc[0]
    assert spy.beginning_weight==.25
    assert spy.pretrade_holding==.5 and spy.pretrade_weight==pytest.approx(.4)
    r.iloc[2]=[1,0,0,0]
    d,h=simulate_strategy(r,t,0)
    spy=h[(h.etf=='SPY')&(h.date==r.index[2])].iloc[0]
    assert spy.beginning_weight==pytest.approx(.4)
    assert spy.posttrade_weight==pytest.approx(1/1.75)  # drift above .4 is allowed
    assert d.ending_wealth.iloc[2]==pytest.approx(1.75)
    assert not d.rebalance.iloc[2]


def test_second_trade_earns_previous_weights_on_execution_day(market):
    r,t=market
    execution=market_sessions()[market_sessions().get_loc(t.index[1])+1]
    r.loc[execution]=[1.,0,0,0]
    d,h=simulate_strategy(r,t,0);row=d.set_index('date').loc[execution]
    assert row.gross_return==pytest.approx(.25)
    assert row.return_target_origin==t.index[0] and row.executed_target_origin==t.index[1]
    np.testing.assert_allclose(h[h.date==execution].posttrade_weight,t.iloc[1])


def test_positive_fee_conservation_compounding_and_no_terminal_liquidation(market):
    r,t=market;r.iloc[1:]=np.random.default_rng(8).normal(0,.01,(len(r)-1,4))
    d,h=simulate_strategy(r,t,10)
    np.testing.assert_allclose(d.ending_wealth+d.transaction_cost,d.wealth_after_market,rtol=1e-12)
    np.testing.assert_allclose(d.ending_wealth.iloc[:-1],d.beginning_wealth.iloc[1:],rtol=0,atol=0)
    np.testing.assert_allclose(np.cumprod(1+d.net_return),d.ending_wealth,rtol=1e-12)
    np.testing.assert_allclose(h.pretrade_holding,h.beginning_holding*(1+h.asset_return),rtol=1e-12)
    np.testing.assert_allclose(h.posttrade_holding,h.pretrade_holding+h.traded_dollars,rtol=1e-12,atol=1e-16)
    assert d.rebalance.sum()==len(t)
    assert not d.rebalance.iloc[-1]
    assert d.transaction_cost.iloc[-1]==0
    assert d.beginning_cash.iloc[0]==1 and d.ending_cash.eq(0).all()


def test_validation_test_boundary_does_not_reset_holdings():
    dates=market_sessions();dates=dates[(dates>='2020-12-29')&(dates<='2021-01-07')]
    r=pd.DataFrame(.01,index=dates[1:],columns=ASSETS)
    t=pd.DataFrame([[.25]*4,[.4,.2,.2,.2]],index=dates[[0,2]],columns=ASSETS)
    d,h=simulate_strategy(r,t,10)
    first_test=d[d.period=='test'].iloc[0];last_val=d[d.period=='validation'].iloc[-1]
    assert first_test.beginning_wealth==last_val.ending_wealth
    np.testing.assert_allclose(h[h.date==first_test.date].beginning_holding,h[h.date==last_val.date].posttrade_holding,rtol=0,atol=0)
    assert first_test.return_target_origin==t.index[0]
    assert first_test.executed_target_origin==pd.Timestamp('2020-12-31')


@pytest.mark.parametrize('damage',['nan','inf','minus_one','impossible','missing_date','duplicate_date','holiday','intraday','wrong_asset'])
def test_invalid_market_data_rejected(market,damage):
    r,t=market;r=r.copy()
    if damage in ['nan','inf','minus_one','impossible']:r.iloc[2,0]={'nan':np.nan,'inf':np.inf,'minus_one':-1,'impossible':-1.1}[damage]
    elif damage=='missing_date':r=r.drop(r.index[3])
    elif damage=='duplicate_date':r=pd.concat([r.iloc[:1],r])
    elif damage=='holiday':r.loc[pd.Timestamp('2018-01-01')]=0.;r=r.sort_index()
    elif damage=='intraday':r.index=r.index+pd.offsets.Hour(1)
    else:r=r.rename(columns={'SPY':'IWM'})
    with pytest.raises(ValueError):simulate_strategy(r,t,10)


@pytest.mark.parametrize('damage',['nan','negative','over_cap','sum','duplicate','holiday','wrong_order','past_execution'])
def test_malformed_instructions_rejected(market,damage):
    r,t=market;t=t.copy()
    if damage=='nan':t.iloc[0,0]=np.nan
    elif damage=='negative':t.iloc[0]=[-.1,.4,.4,.3]
    elif damage=='over_cap':t.iloc[0]=[.5,.2,.2,.1]
    elif damage=='sum':t.iloc[0]=[.2]*4
    elif damage=='duplicate':t=pd.concat([t.iloc[:1],t])
    elif damage=='holiday':t.index=pd.DatetimeIndex(['2018-01-01',t.index[1]])
    elif damage=='wrong_order':t=t.loc[:,list(ASSETS[::-1])]
    else:t.index=pd.DatetimeIndex(['2017-12-28',t.index[1]])
    with pytest.raises(ValueError):simulate_strategy(r,t,10)


@pytest.mark.parametrize('bps',[-1,np.nan,np.inf,10000,True,'10'])
def test_invalid_cost_rejected(market,bps):
    with pytest.raises(ValueError):simulate_strategy(*market,bps)


@pytest.mark.parametrize('holdings,cash',[([np.nan,0,0,0],1),([-.1,.2,.2,.2],0),([0]*4,-1),([0]*4,0),([0]*4,np.inf)])
def test_invalid_capital_rejected(holdings,cash):
    with pytest.raises(ValueError):rebalance(holdings,cash,[.25]*4,10)


def test_future_returns_and_future_instructions_do_not_change_earlier_accounts(market):
    r,t=market
    a,ah=simulate_strategy(r,t,10)
    r2=r.copy();r2.iloc[23:]=.3
    t2=t.copy();t2.iloc[1]=[.1,.1,.4,.4]
    b,bh=simulate_strategy(r2,t2,10)
    execution=market_sessions()[market_sessions().get_loc(t.index[1])+1]
    pd.testing.assert_frame_equal(a[a.date<execution],b[b.date<execution])
    pd.testing.assert_frame_equal(ah[ah.date<execution],bh[bh.date<execution])
    # A future instruction cannot even change gross return on its execution day.
    assert a[a.date==execution].gross_return.iloc[0]==b[b.date==execution].gross_return.iloc[0]
    c,ch=simulate_strategy(r2,t,10)
    pd.testing.assert_frame_equal(a.iloc[:23],c.iloc[:23]);pd.testing.assert_frame_equal(ah.iloc[:23*4],ch.iloc[:23*4])


def test_exceptional_closure_skipped_for_delayed_execution():
    r=pd.DataFrame(0.,index=pd.DatetimeIndex(['2025-01-10','2025-01-13']),columns=ASSETS)
    t=pd.DataFrame([[.25]*4],index=pd.DatetimeIndex(['2025-01-08']),columns=ASSETS)
    d,_=simulate_strategy(r,t,10)
    assert d.date.iloc[0]==pd.Timestamp('2025-01-10')  # Carter mourning closure Jan 9
    assert d.rebalance.iloc[0] and not d.rebalance.iloc[1]


def test_numerical_overflow_fails_clearly(market):
    r,t=market;r.iloc[1:]=1e308
    with pytest.raises(ValueError,match='numerical|finite'):simulate_strategy(r,t,10)


@pytest.mark.parametrize('which',['returns','targets'])
def test_nonnumeric_values_rejected(market,which):
    r,t=market
    if which=='returns':r=r.astype(str)
    else:t=t.astype(str)
    with pytest.raises(ValueError,match='numeric'):simulate_strategy(r,t,10)
