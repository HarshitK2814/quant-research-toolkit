import numpy as np
import pandas as pd

from qcore import risk


def test_kupiec_accepts_correct_rate_rejects_wrong():
    rng = np.random.default_rng(0)
    good = pd.Series(rng.uniform(size=5000) < 0.01)
    bad = pd.Series(rng.uniform(size=5000) < 0.03)
    assert risk.kupiec_pof(good, 0.01)["p"] > 0.05
    assert risk.kupiec_pof(bad, 0.01)["p"] < 0.01


def test_christoffersen_detects_clustering():
    iid = pd.Series(np.random.default_rng(1).uniform(size=4000) < 0.05)
    clustered = pd.Series(np.zeros(4000, dtype=bool))
    for s in range(100, 4000, 400):
        clustered.iloc[s:s + 20] = True
    assert risk.christoffersen_ind(iid)["p"] > 0.05
    assert risk.christoffersen_ind(clustered)["p"] < 0.01


def test_garch_forecast_has_no_lookahead():
    rng = np.random.default_rng(2)
    idx = pd.bdate_range("2010-01-01", periods=1200)
    r = pd.Series(rng.standard_t(5, 1200) * 0.01, index=idx)
    base = risk.garch_vol_forecast(r, refit_every=100, min_obs=800)
    cut = idx[1000]
    shocked = r.copy()
    shocked[idx > cut] *= 4
    alt = risk.garch_vol_forecast(shocked, refit_every=100, min_obs=800)
    pd.testing.assert_series_equal(base.loc[:cut], alt.loc[:cut])
    assert base.loc[idx[799]:].notna().all()
    assert base.iloc[:799].isna().all()
