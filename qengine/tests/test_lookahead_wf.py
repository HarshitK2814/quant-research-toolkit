import numpy as np
import pandas as pd
import pytest

from qengine.costs import CostModel
from qengine.lookahead import LookaheadError, check_lookahead
from qengine.walkforward import plateau_select, walk_forward, wf_folds


def _R(n=2600, seed=0, drift=0.0005):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2005-01-03", periods=n)
    return pd.DataFrame(rng.normal(drift, 0.01, (n, 3)), index=idx, columns=list("abc"))


def test_clean_rule_passes():
    check_lookahead(lambda R: np.sign(R.rolling(20).mean()).fillna(0), _R())


def test_leaky_rule_fails():
    with pytest.raises(LookaheadError):
        check_lookahead(lambda R: np.sign(R.shift(-1)).fillna(0), _R())


def test_plateau_beats_spike():
    assert plateau_select(np.array([0.0, 0.0, 3.0, 0.0, 2.0, 2.0, 2.0])) == (5,)


def test_folds_do_not_overlap_and_are_anchored():
    f = wf_folds(_R().index, first_test_year=2009, test_years=2, last_year=2014)
    assert [x[2].year for x in f] == [2009, 2011, 2013]
    assert all(x[0] == f[0][0] for x in f)
    assert all(f[i][3] < f[i + 1][2] for i in range(len(f) - 1))


@pytest.mark.parametrize("lag", [1, 2])
def test_walkforward_rejects_unresolved_fold_boundaries(lag):
    R = _R(n=30)
    # Two folds could choose opposite positions. Replaying a new winner's old
    # signals would invent an entry and omit the actual transition cost.
    folds = [(R.index[0], R.index[9], R.index[10], R.index[19]),
             (R.index[0], R.index[19], R.index[20], R.index[29])]
    calls = []
    def rule(data, params):
        calls.append(data.index[-1])
        return data * 0 + params["side"]
    with pytest.raises(NotImplementedError, match="disabled"):
        walk_forward(rule, {"side": [-1.0, 1.0]}, R,
                     CostModel(pd.Series(10.0, index=R.columns)), folds, lag=lag)
    assert calls == []


def test_walkforward_rejects_full_test_window_fit():
    R = _R(n=30)
    folds = [(R.index[0], R.index[14], R.index[15], R.index[29])]
    def leaky(data, params):
        return data * 0 + np.sign(data.iloc[-1, 0])
    with pytest.raises(NotImplementedError, match="disabled"):
        walk_forward(leaky, {"side": [1]}, R,
                     CostModel(pd.Series(0.0, index=R.columns)), folds)


def test_future_data_cannot_change_missingness():
    R = _R(n=20)
    def leaky(x):
        out = x * 0
        if not x.equals(R):
            out.iloc[2, 0] = np.nan
        return out
    with pytest.raises(LookaheadError):
        check_lookahead(leaky, R, cut=10)


def test_lookahead_rejects_cut_without_future_data():
    with pytest.raises(ValueError):
        check_lookahead(lambda x: x, _R(n=10), cut=9)


@pytest.mark.parametrize("future_is_missing", [True, False])
def test_future_input_missingness_cannot_change_past_weights(future_is_missing):
    R = _R(n=20)
    if future_is_missing:
        R.iloc[15, 0] = np.nan
    def leaky(x):
        out = x.fillna(0) * 0
        out.iloc[:11, 0] = float(x.iloc[15, 0] != x.iloc[15, 0])
        return out
    with pytest.raises(LookaheadError):
        check_lookahead(leaky, R, cut=10)
