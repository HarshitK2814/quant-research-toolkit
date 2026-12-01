import numpy as np
import pandas as pd

from qengine.capacity import capacity_at, capacity_curve
from qengine.costs import CostModel
from qengine.montecarlo import mc_summary
from qengine.tearsheet import write_tearsheet


def _r(n=2000, seed=0):
    idx = pd.bdate_range("2010-01-01", periods=n)
    return pd.Series(np.random.default_rng(seed).normal(0.0004, 0.01, n), index=idx)


def test_mc_bands_are_ordered_and_contain_point_estimate():
    r = _r()
    s = mc_summary(r, n_paths=500)
    assert (s["p05"] <= s["p50"]).loc[["sharpe", "cagr", "max_dd"]].all()
    assert (s["p50"] <= s["p95"]).loc[["sharpe", "cagr", "max_dd"]].all()
    point = r.mean() / r.std() * np.sqrt(252)
    assert s.loc["sharpe", "p05"] < point < s.loc["sharpe", "p95"]
    assert 0 <= s.loc["prob_loss", "p50"] <= 1


def test_capacity_falls_with_aum():
    r = _r()
    R = pd.DataFrame({"a": r})
    W = pd.DataFrame({"a": np.sign(r.rolling(20).mean()).fillna(0)})
    cm = CostModel(pd.Series({"a": 1.0}), impact_coef=0.5)
    adv = pd.DataFrame({"a": 5e8}, index=R.index)
    sig = pd.DataFrame({"a": 0.01}, index=R.index)
    curve = capacity_curve(W, R, cm, adv, sig, aums=[1e6, 1e8, 1e9, 1e10])
    assert curve["net_sharpe"].is_monotonic_decreasing
    assert 1e6 <= capacity_at(curve, 0.1) < 1e10


def test_tearsheet_writes_html(tmp_path):
    p = write_tearsheet(_r(), tmp_path / "t.html", "Demo", notes=["costs: 1 bp one-way"])
    html = p.read_text(encoding="utf-8")
    assert "<img" in html and "Sharpe" in html and "costs: 1 bp" in html
