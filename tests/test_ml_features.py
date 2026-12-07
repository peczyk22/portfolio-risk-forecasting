"""Explicit causal feature and label-availability regression tests."""
import numpy as np
import pandas as pd
import pytest
from portfolio_risk.ml_features import make_features, make_labels, eligible_training, FEATURES
from portfolio_risk.forecast_models import ewma_variance


@pytest.fixture
def returns():
    rng=np.random.default_rng(1234)
    return pd.Series(rng.normal(0,.01,1000),index=pd.bdate_range('2015-01-01',periods=1000))


def test_features_hand_calculations(returns):
    features=make_features(returns)
    t=500
    assert tuple(features.columns)==FEATURES
    for w in (5,21,63,252):
        assert features.iloc[t][f'variance_{w}']==pytest.approx(np.mean(returns.iloc[t-w+1:t+1].to_numpy()**2))
    assert features.iloc[t].absolute_return==abs(returns.iloc[t])
    assert features.iloc[t].squared_return==returns.iloc[t]**2
    tail=returns.iloc[t-20:t+1].to_numpy()
    assert features.iloc[t].downside_variance_21==pytest.approx(np.mean(np.where(tail<0,tail**2,0)))
    assert features.iloc[t].ewma_094==pytest.approx(ewma_variance(returns.iloc[:t+1]))
    assert features.variance_252.iloc[:251].isna().all()
    assert features.ewma_094.iloc[251]==pytest.approx(np.mean(returns.iloc[:252].to_numpy()**2))


def test_no_forward_looking_features(returns):
    modified=returns.copy()
    modified.iloc[601:]*=10
    pd.testing.assert_frame_equal(make_features(returns).iloc[:601],make_features(modified).iloc[:601])
    pd.testing.assert_frame_equal(make_features(returns.iloc[:601]),make_features(returns).iloc[:601])


def test_labels_exactly_next_21_sessions(returns):
    labels=make_labels(returns)
    for s in (251,500,978):
        assert labels.realised_variance.iloc[s]==pytest.approx(np.mean(returns.iloc[s+1:s+22].to_numpy()**2))
        assert labels.label_end_date.iloc[s]==returns.index[s+21]
    assert labels.realised_variance.iloc[-21:].isna().all()
    assert labels.label_end_date.iloc[-21:].isna().all()


def test_training_label_purge_includes_equality_only(returns):
    f,l=make_features(returns),make_labels(returns)
    t=800
    x,y,audit=eligible_training(f,l,returns.index[t])
    assert x.index[-1]==returns.index[t-21]
    assert returns.index[t-20] not in x.index
    assert audit['last_training_label_end']==returns.index[t]
    assert x.index[0]==returns.index[251]
    pd.testing.assert_series_equal(y,l.loc[x.index,'realised_variance'])
    assert (l.loc[x.index].label_end_date<=returns.index[t]).all()


def test_training_set_unaffected_by_future_returns(returns):
    changed=returns.copy()
    changed.iloc[801:]*=10
    a=eligible_training(make_features(returns),make_labels(returns),returns.index[800])
    b=eligible_training(make_features(changed),make_labels(changed),returns.index[800])
    pd.testing.assert_frame_equal(a[0],b[0]);pd.testing.assert_series_equal(a[1],b[1])


@pytest.mark.parametrize('bad',[np.nan,np.inf,-np.inf,-1.1])
def test_features_reject_invalid_returns(returns,bad):
    returns.iloc[500]=bad
    with pytest.raises(ValueError):
        make_features(returns)
