import numpy as np
import pandas as pd
import pytest

from qcore.bootstrap import bootstrap_stat, percentile_ci
from qcore.metrics import sharpe_se_lo


def test_dependence_sharpe_se_rejected():
    with pytest.raises(NotImplementedError, match='serial-dependent'):
        sharpe_se_lo(pd.Series([.01, -.01, .02]), 252, lags=1)


def test_block_bootstrap_preserves_cross_trial_alignment():
    x = np.random.default_rng(3).normal(size=200)
    trials = pd.DataFrame({'a': x, 'b': 2 * x})
    diffs = bootstrap_stat(trials, lambda s: (s['b'] - 2 * s['a']).abs().max(),
                           n_boot=50, mean_block=8, seed=2)
    assert np.all(diffs == 0)


def test_ar1_block_bootstrap_has_wider_mean_interval_than_iid():
    rng = np.random.default_rng(41)
    noise = rng.normal(size=1500)
    x = np.zeros(len(noise))
    for i in range(1, len(x)):
        x[i] = .8 * x[i - 1] + noise[i]
    data = pd.Series(x[300:])
    iid = bootstrap_stat(data, lambda s: s.mean(), n_boot=500, mean_block=1, seed=7)
    blocked = bootstrap_stat(data, lambda s: s.mean(), n_boot=500, mean_block=20, seed=7)
    assert np.diff(percentile_ci(blocked))[0] > 1.8 * np.diff(percentile_ci(iid))[0]
