import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_hac
from portfolio_risk.ml_statistics import hac_mean_interval,four_model_comparison,loss_differentials


def test_hac_matches_independent_statsmodels():
    rng=np.random.default_rng(11)
    d=rng.normal(size=68)
    for i in range(1,len(d)):d[i]+=.5*d[i-1]
    result=hac_mean_interval(d,3)
    fit=sm.OLS(d,np.ones((len(d),1))).fit()
    assert result['standard_error']==pytest.approx(float(np.sqrt(cov_hac(fit,nlags=3,use_correction=True)[0,0])))
    assert result['mean_difference']==pytest.approx(d.mean())
    assert result['ci_lower']<result['mean_difference']<result['ci_upper']
    iid=hac_mean_interval(d,0)
    assert iid['standard_error']==pytest.approx(d.std(ddof=1)/np.sqrt(len(d)))


@pytest.fixture
def forecasts():
    rows=[]
    from portfolio_risk.panel_validation import market_sessions
    from portfolio_risk.forecasting import evaluation_blocks
    sessions=market_sessions()
    blocks=evaluation_blocks(sessions)
    for period in ['validation','test']:
        for i,block in enumerate(blocks[blocks.period==period].iloc[:10].itertuples(index=False)):
            for etf in ['SPY','TLT']:
                for model in ['Historical252','EWMA094','GARCH11','XGBoost']:
                    rows.append(dict(period=period,etf=etf,forecast_date=block.forecast_date,target_start_date=block.target_start_date,
                                     horizon_end_date=block.horizon_end_date,model=model,
                                     predicted_variance=.001 if model=='XGBoost' else .002,realised_variance=.0011+i*.00001))
    return pd.DataFrame(rows)


def test_four_model_comparison_and_paired_loss_sign(forecasts):
    c=four_model_comparison(forecasts)
    assert len(c)==16
    diffs,ci=loss_differentials(forecasts)
    assert len(diffs)==40
    row=forecasts.iloc[0]
    expected=np.log(.001)+row.realised_variance/.001-np.log(.002)-row.realised_variance/.002
    assert diffs.qlike_difference.iloc[0]==pytest.approx(expected)
    assert (diffs.qlike_difference<0).all()
    assert set(ci.etf)=={'SPY','TLT','EqualETFMean'}
    assert (ci.blocks==10).all()


def test_comparison_rejects_unmatched_targets_and_missing_models(forecasts):
    bad=forecasts.copy();bad.loc[0,'realised_variance']*=2
    with pytest.raises(ValueError,match='identical'):four_model_comparison(bad)
    with pytest.raises(ValueError,match='identical'):four_model_comparison(forecasts.iloc[1:])
    with pytest.raises(ValueError,match='unique'):four_model_comparison(pd.concat([forecasts,forecasts.iloc[:1]]))


@pytest.mark.parametrize('values,lags',[([1,2],1),([1,2,np.nan,4,5],1),([1]*10,10)])
def test_invalid_hac_inputs(values,lags):
    with pytest.raises(ValueError):hac_mean_interval(np.array(values),lags)
