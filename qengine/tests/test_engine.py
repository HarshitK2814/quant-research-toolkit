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


def test_drift_rebalances_and_costs_affect_next_nav():
    idx = pd.RangeIndex(4)
    w = pd.DataFrame({'a': [.5] * 4}, index=idx)
    r = pd.DataFrame({'a': [0., .1, 0., 0.]}, index=idx)
    result = run_weights(w, r, CostModel(pd.Series({'a': 10.})), drift_aware=True)
    # Entry cost is charged at the end of the first earning bar.
    drifted = .55 / (1.05 - .0005)
    assert result.turnover.iloc[2] == pytest.approx(drifted - .5)
    assert result.costs.linear.iloc[2] == pytest.approx((drifted - .5) * .001)
    assert result.net.iloc[1] == pytest.approx(.05 - .0005)
    zero = run_weights(w, r, CostModel(pd.Series({'a': 0.})), drift_aware=True)
    assert zero.turnover.iloc[2] == pytest.approx(.55 / 1.05 - .5)


def test_drift_buy_and_hold_and_short():
    w = pd.DataFrame({'a': [.5, .55 / 1.05, .55 / 1.05]})
    r = pd.DataFrame({'a': [0., .1, 0.]})
    result = run_weights(w, r, CostModel(pd.Series({'a': 0.})), drift_aware=True)
    assert result.turnover.iloc[2] == pytest.approx(0.)
    short = run_weights(pd.DataFrame({'a': [-.5] * 3}), r,
                        CostModel(pd.Series({'a': 0.})), drift_aware=True)
    assert short.turnover.iloc[2] == pytest.approx(abs(-.5 - (-.55 / .95)))


@pytest.mark.parametrize('return_value', [-2., -3.])
def test_drift_invalid_nav_fails_closed(return_value):
    with pytest.raises(ValueError, match='NAV'):
        run_weights(pd.DataFrame({'a': [.5] * 3}), pd.DataFrame({'a': [0., return_value, 0.]}),
                    CostModel(pd.Series({'a': 0.})), drift_aware=True)


def test_drift_cost_can_exhaust_nav_and_impact_is_rejected():
    w = pd.DataFrame({'a': [1., 1., 1.]})
    r = pd.DataFrame({'a': [0., 0., 0.]})
    with pytest.raises(ValueError, match='NAV'):
        run_weights(w, r, CostModel(pd.Series({'a': 10000.})), drift_aware=True)
    with pytest.raises(ValueError, match='impact'):
        run_weights(w, r, CostModel(pd.Series({'a': 1.}), impact_coef=1.), drift_aware=True)


def test_drift_cumulative_nav_overflow_fails_closed():
    w = pd.DataFrame({'a': [1.] * 4})
    r = pd.DataFrame({'a': [0., 1e200, 1e200, 0.]})
    with pytest.raises(ValueError, match='NAV'):
        run_weights(w, r, CostModel(pd.Series({'a': 0.})), drift_aware=True)


def test_drift_roll_cost_reduces_cash_and_future_nav():
    w = pd.DataFrame({'a': [.5] * 3})
    r = pd.DataFrame({'a': [0.] * 3})
    cost = CostModel(pd.Series({'a': 10.}), rolls_per_year=pd.Series({'a': 252.}))
    result = run_weights(w, r, cost, drift_aware=True)
    assert result.costs['roll'].iloc[1] == pytest.approx(.001)
    assert result.turnover.iloc[2] == pytest.approx(.5 / (1 - .0005 - .001) - .5)


def test_drift_lag_and_future_decisions_are_causal():
    w, r = _data()
    cost = CostModel(pd.Series({'a': 5.}))
    base = run_weights(w, r, cost, lag=2, drift_aware=True)
    w.iloc[3:] = -2.
    r.iloc[4:] = .9
    changed = run_weights(w, r, cost, lag=2, drift_aware=True)
    pd.testing.assert_series_equal(base.net.iloc[:4], changed.net.iloc[:4])
    assert base.turnover.iloc[:2].eq(0.).all()

@pytest.mark.parametrize('weight', [.5, -.5])
def test_drift_rejects_negative_price_sign_flip(weight):
    with pytest.raises(ValueError, match='nonnegative-price'):
        run_weights(pd.DataFrame({'a': [weight] * 3}), pd.DataFrame({'a': [0., -1.5, 0.]}),
                    CostModel(pd.Series({'a': 0.})), drift_aware=True)


def test_drift_total_loss_with_cash_preserves_nonnegative_holdings():
    result = run_weights(pd.DataFrame({'a': [.5, 0., 0.]}),
                         pd.DataFrame({'a': [0., -1., 0.]}),
                         CostModel(pd.Series({'a': 0.})), drift_aware=True)
    assert result.net.iloc[1] == pytest.approx(-.5)
    assert result.turnover.iloc[2] == pytest.approx(0.)
