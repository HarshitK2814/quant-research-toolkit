"""Fold helpers. The historical walk-forward backtest is disabled; see README."""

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
