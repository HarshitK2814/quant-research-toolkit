import numpy as np
import pandas as pd
import pytest

from qengine.costs import CostModel
from qengine.engine import run_weights


def _data():
    idx = pd.bdate_range("2020-01-01", periods=5)
    R = pd.DataFrame({"a": [0.01, 0.02, -0.01, 0.0, 0.03]}, index=idx)
    W = pd.DataFrame({"a": [1.0, 1.0, 0.0, 0.0, 1.0]}, index=idx)
    return W, R


def test_lag1_earns_next_day_and_charges_trade_next_day():
    W, R = _data()
    res = run_weights(W, R, CostModel(pd.Series({"a": 10.0})), lag=1)
    assert np.allclose(res.gross.to_numpy(), [0.0, 0.02, -0.01, 0.0, 0.0])
    assert np.allclose(res.costs["linear"].to_numpy(), [0.0, 1e-3, 0.0, 1e-3, 0.0])
    assert np.allclose(res.net, res.gross - res.costs.sum(axis=1))
    assert res.n_rebalances == 2   # trades at rows 0 and 2 are charged on rows 1 and 3; row 4's trade lands outside


def test_lag2_is_one_day_later():
    W, R = _data()
    res = run_weights(W, R, CostModel(pd.Series({"a": 0.0})), lag=2)
    assert np.allclose(res.gross.to_numpy(), [0.0, 0.0, -0.01, 0.0, 0.0])


def test_missing_return_for_held_position_is_not_zero_pnl():
    W, R = _data()
    R.iloc[1, 0] = np.nan
    with pytest.raises(ValueError, match="missing returns"):
        run_weights(W, R, CostModel(pd.Series({"a": 0.0})))


def test_future_signal_mutation_cannot_change_earlier_pnl():
    W, R = _data()
    cost = CostModel(pd.Series({"a": 10.0}))
    original = run_weights(W, R, cost)
    W.iloc[3:] = -10
    changed = run_weights(W, R, cost)
    pd.testing.assert_series_equal(original.net.iloc[:4], changed.net.iloc[:4])
