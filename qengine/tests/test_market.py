import numpy as np
import pandas as pd

from qengine.market import FORCE_FALLBACK, SYNTH_TO_FUT, market_inputs


def test_market_inputs_are_lagged_and_positive():
    idx = pd.bdate_range("2020-01-01", periods=60)
    R = pd.DataFrame({"ES=F": np.full(60, 0.001), "UST10": np.full(60, 0.0)}, index=idx)
    close = pd.DataFrame({"ES=F": np.linspace(3000, 3100, 60)}, index=idx)
    vol = pd.DataFrame({"ES=F": np.full(60, 1e6), "ZN=F": np.full(60, 1.5e6)}, index=idx)
    m = market_inputs(R, close, vol, None)
    assert SYNTH_TO_FUT["UST10"] == "ZN=F"
    assert np.isnan(m["adv_usd"].iloc[0]["ES=F"])                 # lagged: nothing known on day 0
    assert np.isclose(m["adv_usd"].iloc[30]["ES=F"], 1e6 * close["ES=F"].iloc[29] * 50, rtol=0.05)
    assert (m["adv_usd"].iloc[25:] > 0).all().all()


def test_defective_fx_volume_forced_to_yaml_fallback():
    idx = pd.bdate_range("2020-01-01", periods=60)
    R = pd.DataFrame({"EUR": np.full(60, 0.0), "CHF": np.full(60, 0.0)}, index=idx)
    vol = pd.DataFrame({"6E=F": np.full(60, 2000.0), "6S=F": np.full(60, 24000.0)}, index=idx)
    assert "EUR" in FORCE_FALLBACK and "CHF" not in FORCE_FALLBACK
    m = market_inputs(R, pd.DataFrame(index=idx), vol, None)
    n = m["notional"]
    # EUR: yaml 200000 contracts, not the 2000 Yahoo reports
    assert np.isclose(m["adv_usd"]["EUR"].iloc[30], 200000 * n["EUR"].iloc[29], rtol=1e-6)
    # CHF: Yahoo volume trusted (agrees with yaml within 2x)
    assert np.isclose(m["adv_usd"]["CHF"].iloc[30], 24000 * n["CHF"].iloc[29], rtol=1e-6)


def test_synthetic_fx_notional_is_face_times_spot():
    idx = pd.bdate_range("2020-01-01", periods=60)
    R = pd.DataFrame({"EUR": np.full(60, 0.002)}, index=idx)          # drifting level must not leak into notional
    fx = pd.DataFrame({"EUR": np.linspace(1.10, 1.20, 60)}, index=idx)
    vol = pd.DataFrame({"6E=F": np.full(60, 2000.0)}, index=idx)
    m = market_inputs(R, pd.DataFrame(index=idx), vol, fx)
    assert np.allclose(m["notional"]["EUR"], 125000 * fx["EUR"])


def test_zero_volume_is_missing_not_zero_adv():
    idx = pd.bdate_range("2020-01-01", periods=80)
    R = pd.DataFrame({"ES=F": np.full(80, 0.001)}, index=idx)
    close = pd.DataFrame({"ES=F": np.full(80, 3000.0)}, index=idx)
    v = np.full(80, 1e6)
    v[40:] = 0.0                                                  # feed drops out: zero means missing
    m = market_inputs(R, close, pd.DataFrame({"ES=F": v}, index=idx), None)
    adv = m["adv_usd"]["ES=F"]
    assert (adv.dropna() > 0).all() and np.isfinite(adv.dropna()).all()
    assert np.isclose(adv.iloc[79], 1e6 * 3000 * 50)              # carried forward from the last known level


def test_cash_index_volume_ignored():
    idx = pd.bdate_range("2020-01-01", periods=60)
    R = pd.DataFrame({"^FTSE": np.full(60, 0.001)}, index=idx)
    close = pd.DataFrame({"^FTSE": np.full(60, 7000.0)}, index=idx)
    m = market_inputs(R, close, pd.DataFrame({"^FTSE": np.full(60, 7e8)}, index=idx), None)
    assert m["adv_usd"]["^FTSE"].isna().all()                     # share volume of a cash index is not contract volume
