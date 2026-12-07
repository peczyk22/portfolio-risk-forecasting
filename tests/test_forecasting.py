"""Walk-forward chronology, target alignment, provenance and no-leakage checks."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import pytest
import exchange_calendars as xcals
import portfolio_risk.forecasting as experiment
from portfolio_risk.forecast_evaluation import MODELS, compare_models
from portfolio_risk.risk import simple_returns
from portfolio_risk.data import TICKERS, START, END


@pytest.fixture
def returns():
    dates = xcals.get_calendar("XNYS", start="2010-01-01", end="2026-10-01").sessions
    dates = dates[(dates >= "2010-01-05") & (dates < "2026-10-01")]
    # Explicit synthetic data for chronology tests, not exported as research data.
    rng=np.random.default_rng(123)
    return pd.DataFrame(rng.normal(0,.01,(len(dates),4)),index=dates,columns=experiment.ETFS)


def test_blocks_alignment_disjoint_and_period_boundaries(returns):
    blocks = experiment.evaluation_blocks(returns.index)
    used=set()
    for b in blocks.itertuples(index=False):
        dates=returns.index[b.first:b.stop]
        assert len(dates)==21
        assert b.forecast_date == returns.index[b.first-1]
        assert b.target_start_date == dates[0] and b.horizon_end_date == dates[-1]
        assert b.forecast_date < dates[0]
        start,end=experiment.PERIODS[b.period]
        assert (dates>=start).all() and (dates<end).all()
        assert not used.intersection(dates)
        used.update(dates)
    assert blocks.iloc[0].period=="validation"
    assert blocks.iloc[0].forecast_date < pd.Timestamp("2018-01-01")
    assert blocks[blocks.period=="test"].iloc[0].forecast_date < pd.Timestamp("2021-01-01")
    for period,(start,end) in experiment.PERIODS.items():
        n=((returns.index>=start)&(returns.index<end)).sum()
        assert (blocks.period==period).sum() == n//21


def test_walk_forward_only_passes_historical_prefix_and_correct_targets(returns, monkeypatch):
    seen=[]
    def spy(history, horizon=21):
        seen.append(history.copy())
        return {m:.0001 for m in MODELS},{"daily_variance_path":[.0001]*21,"convergence_flag":0}
    monkeypatch.setattr(experiment,"forecast_at_origin",spy)
    output,diagnostics=experiment.walk_forward(returns)
    blocks=experiment.evaluation_blocks(returns.index)
    assert len(seen)==len(blocks)*4
    for b in blocks.itertuples(index=False):
        for ticker in experiment.ETFS:
            history=seen.pop(0)
            pd.testing.assert_series_equal(history,returns[ticker].iloc[:b.first])
            block=output[(output.forecast_date==b.forecast_date)&(output.etf==ticker)]
            assert set(block.model)==set(MODELS)
            expected=np.mean(returns[ticker].iloc[b.first:b.stop].to_numpy()**2)
            np.testing.assert_allclose(block.realised_variance,expected)
    assert (output.predicted_variance>0).all()
    assert (diagnostics.convergence_flag==0).all()
    assert len(compare_models(output))==24


def test_real_models_unaffected_by_future_returns(returns,monkeypatch):
    # Two complete blocks, using actual optimisation on the expanding prefixes.
    monkeypatch.setattr(experiment,"PERIODS",{"validation":("2018-01-01","2018-03-15")})
    first=experiment.evaluation_blocks(returns.index).iloc[0]
    altered=returns.copy()
    altered.iloc[int(first['first']):] *= 4
    original,_=experiment.walk_forward(returns,("SPY",))
    changed,_=experiment.walk_forward(altered,("SPY",))
    a=original[original.forecast_date==first.forecast_date].set_index("model")
    b=changed[changed.forecast_date==first.forecast_date].set_index("model")
    np.testing.assert_allclose(a.predicted_variance,b.predicted_variance,rtol=0,atol=0)
    np.testing.assert_allclose(b.realised_variance,16*a.realised_variance)
    assert len(original)==6


def test_final_test_returns_cannot_change_validation_predictions(returns,monkeypatch):
    # Cheap prefix-based replacement tests the whole scheduling interface.
    def prefix_forecast(history,horizon=21):
        value=float(np.mean(history.to_numpy()**2))
        return {m:value for m in MODELS},{"daily_variance_path":[value]*21}
    monkeypatch.setattr(experiment,"forecast_at_origin",prefix_forecast)
    original,_=experiment.walk_forward(returns,("SPY",))
    altered=returns.copy()
    altered.loc[altered.index>="2021-01-01"] *= 5
    changed,_=experiment.walk_forward(altered,("SPY",))
    pd.testing.assert_frame_equal(original[original.period=="validation"],changed[changed.period=="validation"])


def test_failure_is_not_silently_skipped(returns,monkeypatch):
    def fail(*args,**kwargs):
        raise ValueError("Optimisation failed")
    monkeypatch.setattr(experiment,"forecast_at_origin",fail)
    with pytest.raises(experiment.ForecastError,match="validation SPY origin.*Optimisation failed"):
        experiment.walk_forward(returns)


@pytest.fixture
def saved_returns(tmp_path):
    dates=xcals.get_calendar("XNYS",start=START,end=END).sessions
    dates=dates[dates<END]
    rng=np.random.default_rng(321)
    prices=pd.DataFrame(100*np.exp(np.cumsum(rng.normal(0,.01,(len(dates),10)),axis=0)),
                        index=dates,columns=TICKERS)
    raw=tmp_path/"data/raw"
    processed=tmp_path/"data/processed"
    raw.mkdir(parents=True)
    processed.mkdir(parents=True)
    path=raw/"etf_prices.csv"
    prices.to_csv(path,index_label="Date")
    (raw/"etf_prices.metadata.json").write_text(json.dumps({"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}))
    simple_returns(prices).to_csv(processed/"daily_returns.csv",index_label="Date")
    return tmp_path


def test_load_uses_existing_verified_returns_without_download(saved_returns):
    returns,info=experiment.load_forecasting_returns(saved_returns)
    assert len(returns)>4000 and len(info['returns_sha256'])==64


def test_corrupted_processed_returns_rejected(saved_returns):
    path=saved_returns/"data/processed/daily_returns.csv"
    frame=pd.read_csv(path,index_col=0)
    frame.iloc[0,0] += .01
    frame.to_csv(path)
    with pytest.raises(ValueError,match="do not match"):
        experiment.load_forecasting_returns(saved_returns)


def test_cli_forecast_is_separate_from_milestone1_download(monkeypatch,tmp_path):
    import sys
    import portfolio_risk.__main__ as cli
    called=[]
    monkeypatch.setattr(experiment,"run_forecasting",lambda root,tickers:called.append((root,tickers)))
    def forbidden(*args,**kwargs):
        raise AssertionError("Unexpected download")
    monkeypatch.setattr(cli,"obtain_prices",forbidden)
    monkeypatch.setattr(sys,"argv",["portfolio_risk","forecast","--root",str(tmp_path),"--tickers","SPY","TLT"])
    cli.main()
    assert called==[(tmp_path,("SPY","TLT"))]
