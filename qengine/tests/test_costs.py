import numpy as np
import pandas as pd

from qengine.costs import CostModel


def _cm(**kw):
    return CostModel(one_way_bp=pd.Series({"a": 2.0, "b": 10.0}), rolls_per_year=pd.Series({"a": 4, "b": 12}), **kw)


def test_linear_cost_is_bp_times_turnover():
    t = pd.DataFrame({"a": [1.0, 0.5], "b": [0.0, 2.0]})
    c = _cm().linear(t)
    assert np.allclose(c["a"], [2e-4, 1e-4]) and np.allclose(c["b"], [0.0, 2e-3])


def test_roll_cost_two_trades_per_roll():
    W = pd.DataFrame({"a": [1.0], "b": [-1.0]})
    c = _cm().roll(W)
    assert np.isclose(c["a"].iloc[0], 1.0 * 2 * 2e-4 * 4 / 252)
    assert np.isclose(c["b"].iloc[0], 1.0 * 2 * 1e-3 * 12 / 252)


def test_impact_square_root_law():
    t = pd.DataFrame({"a": [0.1], "b": [0.0]})
    adv = pd.DataFrame({"a": [1e9], "b": [1e9]})
    sig = pd.DataFrame({"a": [0.01], "b": [0.01]})
    c = _cm(impact_coef=0.5).impact(t, aum=1e9, adv_usd=adv, sigma_daily=sig)
    assert np.isclose(c["a"].iloc[0], 0.5 * 0.01 * np.sqrt(0.1) * 0.1)
    assert c["b"].iloc[0] == 0.0
    assert (_cm().impact(t, 1e9, adv, sig) == 0).all().all()


def test_scaled():
    assert _cm().scaled(2.0).one_way_bp["b"] == 20.0
