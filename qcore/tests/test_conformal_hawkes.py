import numpy as np
import pandas as pd

from qcore import conformal, hawkes


def test_aci_coverage_iid():
    y = pd.Series(np.random.default_rng(0).normal(size=5000))
    out = conformal.aci_intervals(y, pd.Series(0.0, index=y.index), alpha=0.1)
    cov = out["covered"].iloc[250:].mean()
    assert 0.88 < cov < 0.92


def test_aci_recovers_after_variance_shift():
    rng = np.random.default_rng(1)
    y = pd.Series(np.r_[rng.normal(size=2000), rng.normal(scale=3, size=3000)])
    out = conformal.aci_intervals(y, pd.Series(0.0, index=y.index), alpha=0.1, gamma=0.01)
    assert 0.86 < out["covered"].iloc[-2000:].mean() < 0.94


def test_aci_no_lookahead():
    rng = np.random.default_rng(2)
    y = pd.Series(rng.normal(size=1500))
    a = conformal.aci_intervals(y, y * 0, alpha=0.1)
    y2 = y.copy(); y2.iloc[1000:] *= 10
    b = conformal.aci_intervals(y2, y2 * 0, alpha=0.1)
    pd.testing.assert_frame_equal(a.iloc[:1000][["lo", "hi"]], b.iloc[:1000][["lo", "hi"]])


def test_hawkes_recovers_branching():
    t = hawkes.simulate_hawkes_exp(0.5, 0.8, 1.2, 5000.0, seed=0)
    fit = hawkes.fit_hawkes_exp(t, 5000.0)
    assert abs(fit["branching"] - 0.8 / 1.2) < 0.1
    assert 0.35 < fit["mu"] < 0.65


def test_hawkes_intensity_uses_past_only():
    p = {"mu": 0.5, "alpha": 0.8, "beta": 1.2}
    lam = hawkes.hawkes_intensity(np.array([1.0, 2.0]), p, np.array([1.0, 1.5]))
    assert lam[0] == 0.5
    assert abs(lam[1] - (0.5 + 0.8 * np.exp(-1.2 * 0.5))) < 1e-12

