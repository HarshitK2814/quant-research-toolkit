import numpy as np
import pandas as pd
import pytest

from qengine.costs import CostModel
from qengine.walkforward import walk_forward_causal


def fixture():
    idx = pd.date_range('2020-01-01', periods=10)
    r = pd.DataFrame({'a': [.01, -.01, .02, -.02, .03, -.03, .04, -.04, .05, -.05]}, index=idx)
    folds = [(idx[0], idx[1], idx[2], idx[5]), (idx[0], idx[5], idx[6], idx[9])]
    return r, folds


@pytest.mark.parametrize('lag', [1, 2])
def test_continuity_pending_orders_and_transition_cost(lag):
    r, folds = fixture()
    cost = CostModel(pd.Series({'a': 10.0}))
    fitted = []
    def fit(train):
        fitted.append(train.index[-1])
        return 1 if len(train) == 2 else -1
    def decide(history, side):
        return pd.Series({'a': side})
    out = walk_forward_causal(fit, decide, r, cost, folds, lag)
    res = out['result']
    expected = pd.Series([0., 0., 1., 1., 1., 1., -1., -1., -1., -1.], index=r.index)
    pd.testing.assert_series_equal(res.held['a'], expected.shift(lag).fillna(0), check_names=False)
    assert res.costs['linear'].iloc[2 + lag] == pytest.approx(.001)
    assert res.costs['linear'].iloc[6 + lag] == pytest.approx(.002)
    assert res.gross.iloc[6] == pytest.approx(r.iloc[6, 0])
    assert fitted == [r.index[1], r.index[5]]
    assert np.allclose(res.net, res.gross - res.costs.sum(axis=1))


def test_future_perturbation_and_selection_time():
    r, folds = fixture()
    calls = []
    def fit(train):
        calls.append(('fit', train.index[-1]))
        return {'sign': np.sign(train.iloc[-1, 0])}
    def decide(history, params):
        calls.append(('decide', history.index[-1]))
        # This uses the last row available, not the eventual end of the test fold.
        return pd.Series({'a': params['sign'] * np.sign(history.iloc[-1, 0])})
    cost = CostModel(pd.Series({'a': 0.0}))
    base = walk_forward_causal(fit, decide, r, cost, folds, lag=2)
    assert calls[0] == ('fit', r.index[1])
    assert calls[1] == ('decide', r.index[2])
    assert calls[5] == ('fit', r.index[5])
    changed = r.copy()
    changed.iloc[7:] *= -100
    other = walk_forward_causal(fit, decide, changed, cost, folds, lag=2)
    pd.testing.assert_frame_equal(base['result'].weights.iloc[:7], other['result'].weights.iloc[:7])
    pd.testing.assert_series_equal(base['result'].net.iloc[:7], other['result'].net.iloc[:7])
    assert base['fitted'] == other['fitted']


def test_decision_parameter_mutation_does_not_refit():
    r, folds = fixture()
    def decide(history, model):
        model['side'] += 1
        return pd.Series({'a': model['side']})
    out = walk_forward_causal(lambda train: {'side': 1}, decide, r, CostModel(pd.Series({'a': 0.})), folds)
    assert (out['result'].weights.iloc[2:, 0] == 2).all()
    assert out['fitted'] == [{'side': 1}, {'side': 1}]


def test_invalid_fold_cost_and_decisions_fail_closed():
    r, folds = fixture()
    fit = lambda train: 1
    decide = lambda history, p: pd.Series({'a': p})
    cost = CostModel(pd.Series({'a': 1.}))
    with pytest.raises(ValueError, match='contiguous'):
        walk_forward_causal(fit, decide, r, cost, [folds[0], (r.index[0], r.index[6], r.index[7], r.index[9])])
    with pytest.raises(ValueError, match='precede'):
        walk_forward_causal(fit, decide, r, cost, [(r.index[0], r.index[2], r.index[2], r.index[5])])
    with pytest.raises(ValueError, match='costs'):
        walk_forward_causal(fit, decide, r, CostModel(pd.Series({'b': 1.})), folds)
    with pytest.raises(ValueError, match='costs'):
        walk_forward_causal(fit, decide, r, CostModel(pd.Series({'a': 1.}), impact_coef=1.), folds)
    with pytest.raises(ValueError, match='finite'):
        walk_forward_causal(fit, lambda h, p: pd.Series({'a': np.nan}), r, cost, folds)


def test_drift_carries_through_fold_transition_and_delayed_targets():
    r, folds = fixture()
    r.loc[:, 'a'] = 0.
    r.iloc[5, 0] = .1
    cost = CostModel(pd.Series({'a': 0.}))
    result = walk_forward_causal(lambda train: .5 if len(train) == 2 else 0.,
                                 lambda history, side: pd.Series({'a': side}),
                                 r, cost, folds, lag=2, drift_aware=True)['result']
    assert result.turnover.iloc[6] == pytest.approx(.55 / 1.05 - .5)
    assert result.turnover.iloc[8] == pytest.approx(.5)
