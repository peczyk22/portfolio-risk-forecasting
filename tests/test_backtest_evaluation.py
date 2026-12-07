"""Metric definitions, paired uncertainty and forecast-window separation."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from portfolio_risk import backtest_evaluation as evaluation
from portfolio_risk.portfolio_math import ASSETS,STRATEGIES,MODELS
from portfolio_risk.panel_validation import market_sessions
from portfolio_risk.backtest_engine import simulate_strategy
from portfolio_risk.backtest_inputs import validate_targets,TARGET_COLUMNS
from portfolio_risk.forecasting import evaluation_blocks


def accounting_frame(returns):
    r=np.array(returns);wealth=np.cumprod(1+r);begin=np.r_[1,wealth[:-1]]
    dates=market_sessions()[market_sessions()>='2018-01-02'][:len(r)]
    return pd.DataFrame(dict(date=dates,period='validation',strategy='EqualWeight',cost_bps=0,
        net_return=r,beginning_wealth=begin,ending_wealth=wealth,traded_notional=0.,transaction_cost=0.,
        purchases=0.,sales=0.,two_sided_turnover=0.,half_notional_turnover=0.,rebalance=False,
        posttrade_herfindahl=.25,maximum_etf_weight=.25))


def test_metric_definitions_hand_calculated():
    r=np.array([-.1,.1,-.2,.5]);d=accounting_frame(r);m=evaluation.realised_summary(d).iloc[0]
    assert m.ending_wealth_from_subperiod_one==pytest.approx(1.188)
    assert m.total_return==pytest.approx(.188)
    assert m.annualised_growth==pytest.approx(1.188**(252/4)-1)
    assert m.annualised_volatility==pytest.approx(np.std(r,ddof=1)*np.sqrt(252))
    assert m.sharpe_zero_rf==pytest.approx(np.sqrt(252)*r.mean()/r.std(ddof=1))
    assert m.maximum_drawdown==pytest.approx(-.208)
    assert [m.daily_var_95,m.daily_es_95,m.daily_var_99,m.daily_es_99]==pytest.approx([.2]*4)
    assert m.es_99_empirical_tail_mass==pytest.approx(.04)
    assert not m.traded_notional_base_defined and np.isnan(m.fees_over_total_traded_notional)


def test_undefined_sharpe_for_constant_returns():
    m=evaluation.realised_summary(accounting_frame([0.]*30)).iloc[0]
    assert not m.sharpe_defined and np.isnan(m.sharpe_zero_rf) and m.annualised_volatility==0


def test_cost_ratios_and_turnover_bases():
    d=accounting_frame([-.001,.01,-.01,.02])
    d['transaction_cost']=[.001,.002,0,0];d['traded_notional']=[1,2,0,0]
    d['purchases']=[1,.9,0,0];d['sales']=[0,1.1,0,0]
    d['two_sided_turnover']=[1,2,0,0];d['half_notional_turnover']=[.5,1,0,0];d['rebalance']=[True,True,False,False]
    m=evaluation.realised_summary(d).iloc[0]
    assert m.total_transaction_cost==pytest.approx(.003)
    assert m.fees_over_subperiod_initial_wealth==pytest.approx(.003)
    assert m.fees_over_total_traded_notional==pytest.approx(.001)
    assert m.two_sided_turnover==3 and m.half_notional_turnover==1.5 and m.number_of_rebalances==2


def test_subperiod_normalisation_does_not_modify_continuous_path():
    d=accounting_frame([.1,-.2,-.1,.1]);d['period']=['validation','validation','test','test']
    before=d.copy(deep=True);p=evaluation.period_paths(d);s=evaluation.realised_summary(d)
    pd.testing.assert_frame_equal(d,before)
    t=p[p.period=='test'];m=s[s.period=='test'].iloc[0]
    np.testing.assert_allclose(t.subperiod_wealth,[.9,.99]);np.testing.assert_allclose(t.subperiod_drawdown,[-.1,-.01])
    assert m.total_return==pytest.approx(-.01) and m.maximum_drawdown==pytest.approx(-.1)
    assert m.continuous_ending_wealth==pytest.approx(.8712)


def test_non_circular_bootstrap_indices_preserve_contiguous_blocks():
    first=evaluation.moving_block_indices(68,np.random.default_rng(42))
    second=evaluation.moving_block_indices(68,np.random.default_rng(42))
    np.testing.assert_array_equal(first,second)
    assert len(first)==68 and first.min()>=0 and first.max()<68
    for start in range(0,68,21):np.testing.assert_array_equal(np.diff(first[start:start+21]),1)
    with pytest.raises(ValueError):evaluation.moving_block_indices(20,np.random.default_rng(42))


def test_paired_bootstrap_and_family_intervals_reproducible(monkeypatch):
    monkeypatch.setattr(evaluation,'BOOTSTRAP_REPS',40)
    frames=[];rng=np.random.default_rng(13)
    for period,start in [('validation','2018-01-02'),('test','2021-01-04')]:
        dates=market_sessions()[market_sessions()>=start][:63];r=rng.normal(0,.01,len(dates))
        for k,strategy in enumerate(STRATEGIES):
            frames.append(pd.DataFrame(dict(date=dates,period=period,strategy=strategy,cost_bps=10,net_return=r*(1+k/10))))
    d=pd.concat(frames);a,drawa=evaluation.volatility_uncertainty(d);b,drawb=evaluation.volatility_uncertainty(d)
    pd.testing.assert_frame_equal(a,b);pd.testing.assert_frame_equal(drawa,drawb)
    assert len(a)==8 and len(drawa)==320 and set(a.family_size)=={4}
    assert (a.familywise_ci_lower<=a.ci_95_lower).all() and (a.familywise_ci_upper>=a.ci_95_upper).all()
    # GARCH coefficient1.4 and EW1: all paired resamples must retain their .4 ratio difference.
    row=a[(a.period=='validation')&(a.strategy_b=='EqualWeight')].iloc[0]
    expected=np.std(frames[0].net_return,ddof=1)*np.sqrt(252)*.4
    assert row.volatility_difference==pytest.approx(expected)
    bad=d.iloc[1:]  # remove one strategy/date while retaining the other five
    with pytest.raises(ValueError):evaluation.volatility_uncertainty(bad)


def test_exact_target_grid_rejects_missing_duplicate_wrong_dates_and_assets():
    blocks=evaluation_blocks(market_sessions()).iloc[:1];rows=[]
    for b in blocks.itertuples(index=False):
        for s in STRATEGIES:
            for e in ASSETS:rows.append(dict(period=b.period,forecast_date=b.forecast_date,
                target_start_date=b.target_start_date,horizon_end_date=b.horizon_end_date,strategy=s,etf=e,weight=.25))
    t=pd.DataFrame(rows)[TARGET_COLUMNS];validate_targets(t,blocks)
    for bad in [t.iloc[1:],pd.concat([t,t.iloc[:1]]),t.assign(etf='IWM'),t.assign(target_start_date=pd.Timestamp('2018-01-03')),
                t.assign(weight=np.nan),t.assign(forecast_date='2017-12-29')]:
        with pytest.raises(ValueError):validate_targets(bad,blocks)


def test_fixed_target_diagnostic_and_shifted_holding_interval_are_separate():
    blocks=evaluation_blocks(market_sessions()).iloc[:2]
    first=blocks.target_start_date.min();last=blocks.horizon_end_date.max()
    dates=market_sessions();dates=dates[(dates>=first)&(dates<=last)]
    returns=pd.DataFrame(np.random.default_rng(78).normal(0,.01,(len(dates),4)),index=dates,columns=ASSETS)
    rows=[];pred=[]
    for b in blocks.itertuples(index=False):
        for s in STRATEGIES:
            for e in ASSETS:rows.append(dict(period=b.period,forecast_date=b.forecast_date,target_start_date=b.target_start_date,horizon_end_date=b.horizon_end_date,strategy=s,etf=e,weight=.25))
            for m in MODELS:pred.append(dict(forecast_date=b.forecast_date,strategy=s,risk_model=m,daily_variance=.0001))
    targets=pd.DataFrame(rows);daily=[]
    for s in STRATEGIES:
        wide=targets[targets.strategy==s].pivot(index='forecast_date',columns='etf',values='weight').loc[:,list(ASSETS)]
        for bps in [0,5,10,20]:
            d,_=simulate_strategy(returns,wide,bps);d['strategy']=s;daily.append(d)
    fixed,summary,interval=evaluation.risk_diagnostics(returns,targets,pd.DataFrame(pred),pd.concat(daily))
    expected=np.mean((returns.iloc[:21].to_numpy()@np.full(4,.25))**2)
    assert fixed.fixed_target_mean_squared_return.iloc[0]==pytest.approx(expected)
    assert fixed.sessions.eq(21).all()
    assert sorted(interval.holding_sessions.unique())==[20,21]
    assert interval[interval.forecast_date==blocks.forecast_date.iloc[0]].holding_return_start.eq(dates[1]).all()
    assert interval[interval.forecast_date==blocks.forecast_date.iloc[-1]].holding_return_end.eq(last).all()
    assert not any('error' in c for c in interval.columns)
    assert len(summary)==24
