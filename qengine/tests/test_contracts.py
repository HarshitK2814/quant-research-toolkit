import numpy as np
import pandas as pd

from qengine.contracts import load_specs, notional_per_contract, run_contracts
from qengine.costs import CostModel
from qengine.engine import run_weights


def _toy(n=300, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    R = pd.DataFrame(rng.normal(0, 0.01, (n, 2)), index=idx, columns=["x", "y"])
    W = pd.DataFrame(np.sign(rng.normal(size=(n, 2))) * 0.5, index=idx, columns=["x", "y"])
    N = pd.DataFrame(100_000.0, index=idx, columns=["x", "y"])
    return W, R, N


def test_specs_load():
    s = load_specs()
    assert s.loc["ES=F", "multiplier"] == 50 and s.loc["UST10", "face"] == 100000


def test_huge_aum_matches_vectorised_without_costs():
    W, R, N = _toy()
    zero = CostModel(pd.Series({"x": 0.0, "y": 0.0}))
    c = run_contracts(W, R, N, aum0=1e13, cost=zero, lag=1)
    v = run_weights(W, R, zero, lag=1)
    assert np.allclose(c.returns.iloc[2:], v.net.iloc[2:], atol=1e-7)


def test_small_aum_rounds_to_integers_and_tracks_imperfectly():
    W, R, N = _toy()
    zero = CostModel(pd.Series({"x": 0.0, "y": 0.0}))
    c = run_contracts(W, R, N, aum0=500_000, cost=zero, lag=1)
    assert (c.contracts == c.contracts.round()).all().all()
    v = run_weights(W, R, zero, lag=1)
    assert (c.returns - v.net).iloc[2:].abs().max() > 1e-4


def test_notional_from_price_and_face():
    idx = pd.bdate_range("2024-01-01", periods=3)
    prices = pd.DataFrame({"ZC=F": [450.0, 460.0, 470.0]}, index=idx)
    R = pd.DataFrame({"ZC=F": [0.0, 0.0, 0.0], "UST10": [0.0, 0.01, 0.0]}, index=idx)
    N = notional_per_contract(prices, R, load_specs())
    assert np.isclose(N.loc[idx[0], "ZC=F"], 450 / 100 * 5000)
    assert np.isclose(N.loc[idx[2], "UST10"], 100000 * 1.01)
