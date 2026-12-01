"""Fold helpers and a sequential walk-forward ledger; see README for limits."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter

from qengine.costs import CostModel


def wf_folds(index: pd.DatetimeIndex, first_test_year: int, test_years: int = 2, last_year: int | None = None,
             anchored: bool = True, train_years: int = 8) -> list:
    last_year = last_year or index[-1].year
    folds, y = [], first_test_year
    while y <= last_year:
        te_end = min(y + test_years - 1, last_year)
        tr_start = index[0] if anchored else pd.Timestamp(f"{y - train_years}-01-01")
        folds.append((tr_start, pd.Timestamp(f"{y - 1}-12-31"), pd.Timestamp(f"{y}-01-01"),
                      pd.Timestamp(f"{te_end}-12-31")))
        y += test_years
    return folds


def plateau_select(scores: np.ndarray) -> tuple[int, ...]:
    s = np.asarray(scores, dtype=float)
    finite = np.isfinite(s)
    s = np.where(finite, s, (s[finite].min() - 1) if finite.any() else 0.0)
    smooth = uniform_filter(s, size=3, mode="nearest")   # ties -> first cell in C order
    return tuple(int(i) for i in np.unravel_index(int(np.argmax(smooth)), smooth.shape))


def walk_forward(make_weights: Callable[[pd.DataFrame, dict], pd.DataFrame], grid: dict, R: pd.DataFrame,
                 cost: CostModel, folds: list, lag: int = 1, periods: int = 252) -> dict:
    raise NotImplementedError(
        "walk_forward is disabled: causal test-window evaluation and fold-boundary "
        "positions, delayed orders and transition costs are not implemented. "
        "See qengine/README.md and the archived historical implementation."
    )


def walk_forward_causal(fit, decide, R: pd.DataFrame, cost: CostModel, folds: list, lag: int = 1,
                        *, drift_aware: bool = False) -> dict:
    """Run sequential decisions with a single continuous target-weight ledger.

    fit(train) runs once per fold. decide(history, fitted) returns one Series of
    weights at the current close. Callbacks must not access future data externally
    or fit/update parameters inside decide. See the README for the contract.
    """
    from copy import deepcopy
    from qengine.engine import run_weights

    if isinstance(lag, bool) or not isinstance(lag, (int, np.integer)) or lag < 1:
        raise ValueError("lag must be a positive integer")
    if (not isinstance(R, pd.DataFrame) or R.empty or R.shape[1] == 0
            or not R.index.is_unique or not R.index.is_monotonic_increasing
            or not R.columns.is_unique or not np.isfinite(R.to_numpy(dtype=float)).all()):
        raise ValueError("R must have ordered unique rows, unique assets and finite returns")
    if (not isinstance(cost, CostModel) or cost.impact_coef != 0
            or not cost.one_way_bp.index.is_unique
            or cost.one_way_bp.reindex(R.columns).isna().any()
            or not np.isfinite(cost.one_way_bp.reindex(R.columns)).all()
            or (cost.one_way_bp.reindex(R.columns) < 0).any()
            or not np.isfinite(cost.trading_days) or cost.trading_days <= 0):
        raise ValueError("provide finite nonnegative costs for every asset; impact is unsupported")
    if cost.rolls_per_year is not None:
        roll = cost.rolls_per_year
        if (not roll.index.is_unique or roll.reindex(R.columns).isna().any()
                or not np.isfinite(roll.reindex(R.columns)).all() or (roll.reindex(R.columns) < 0).any()):
            raise ValueError("provide finite nonnegative roll rates for every asset")
    if not folds:
        raise ValueError("at least one fold is required")
    windows = []
    for fold in folds:
        if len(fold) != 4:
            raise ValueError("each fold must contain train and test boundaries")
        tr0, tr1, te0, te1 = fold
        train = R.loc[tr0:tr1]
        test = R.loc[te0:te1]
        if train.empty or test.empty or train.index[-1] >= test.index[0]:
            raise ValueError("nonempty training must precede nonempty test")
        a, b = R.index.get_loc(test.index[0]), R.index.get_loc(test.index[-1])
        if windows and a != windows[-1][1] + 1:
            raise ValueError("test folds must be ordered, nonoverlapping and contiguous")
        windows.append((a, b, train.copy(deep=True)))

    W = pd.DataFrame(0.0, index=R.index, columns=R.columns)
    chosen = []
    for a, b, train in windows:
        fitted = fit(train.copy(deep=True))
        chosen.append(deepcopy(fitted))
        for t in range(a, b + 1):
            weight = decide(R.iloc[:t + 1].copy(deep=True), deepcopy(fitted))
            if (not isinstance(weight, pd.Series) or not weight.index.is_unique
                    or len(weight) != R.shape[1] or set(weight.index) != set(R.columns)):
                raise ValueError("decide must return a Series with exactly the asset labels")
            weight = weight.reindex(R.columns).astype(float)
            if not np.isfinite(weight.to_numpy()).all():
                raise ValueError("decisions must be finite")
            W.iloc[t] = weight
    # Exclude post-test rows: no fabricated liquidation or decisions beyond the horizon.
    end = windows[-1][1] + 1
    result = run_weights(W.iloc[:end], R.iloc[:end], cost, lag=lag, drift_aware=drift_aware)
    start = windows[0][0]
    return {"oos": result.net.iloc[start:], "result": result, "fitted": chosen}
