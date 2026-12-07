import numpy as np
import pandas as pd
import pytest
from portfolio_risk.forecast_evaluation import variance_losses, compare_models, MODELS


def test_metrics_hand_computation():
    y, f = np.array([1.,4.]), np.array([2.,2.])
    result = variance_losses(y,f)
    assert result == pytest.approx(dict(qlike=np.log(2)+1.25,mse=2.5,mae=1.5,bias=-.5))
    assert variance_losses(np.zeros(2),np.ones(2)) == dict(qlike=0,mse=1,mae=1,bias=1)


@pytest.mark.parametrize("y,f", [([1],[0]),([1],[-1]),([-1],[1]),([np.nan],[1]),
                                  ([1],[np.inf]),([],[]),([1,2],[1])])
def test_invalid_metric_inputs(y,f):
    with pytest.raises(ValueError):
        variance_losses(np.array(y),np.array(f))


def test_comparison_requires_identical_models_dates_targets():
    frame=pd.DataFrame([dict(period="validation",etf="SPY",forecast_date="2017-12-29", target_start_date="2018-01-02",
                             horizon_end_date="2018-01-31",model=m,
                             predicted_variance=.001,realised_variance=.002) for m in MODELS])
    assert len(compare_models(frame))==3
    with pytest.raises(ValueError,match="identical"):
        compare_models(frame.iloc[:2])
    changed=frame.copy()
    changed.loc[0,"realised_variance"] = .003
    with pytest.raises(ValueError,match="identical"):
        compare_models(changed)
    with pytest.raises(ValueError,match="unique"):
        compare_models(pd.concat([frame,frame.iloc[:1]]))
