"""Diagnostic perturbations of future values and missingness; passing does not prove causality."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd


class LookaheadError(AssertionError):
    pass


def check_lookahead(make_weights: Callable[[pd.DataFrame], pd.DataFrame], R: pd.DataFrame,
                    cut: int | None = None, seed: int = 0, tol: float = 0.0) -> None:
    cut = int(len(R) * 0.7) if cut is None else cut
    if not isinstance(cut, int) or not 0 <= cut < len(R) - 1:
        raise ValueError("cut must leave at least one future observation")
    if not R.index.is_unique or not R.index.is_monotonic_increasing or tol < 0:
        raise ValueError("index must be unique and ordered and tol nonnegative")
    rng = np.random.default_rng(seed)
    n_after, k = len(R) - cut - 1, R.shape[1]
    future = R.iloc[cut + 1:]
    values = future.to_numpy(dtype=float)
    shocked_values = values * rng.uniform(0.5, 3.0, (n_after, k)) + rng.normal(0, 0.02, (n_after, k))
    scenarios = [("values", shocked_values)]
    if np.isnan(values).any():
        scenarios.append(("missing to finite", np.where(np.isnan(values), 0.0, values)))
    if (~np.isnan(values)).any():
        scenarios.append(("finite to missing", np.where(np.isnan(values), values, np.nan)))

    end = R.index[cut]
    a = make_weights(R.copy()).loc[:end]
    for label, future_values in scenarios:
        shocked = R.copy()
        shocked.iloc[cut + 1:] = future_values
        try:
            b = make_weights(shocked).loc[:end]
        except Exception as exc:
            raise LookaheadError(f"weight function failed under future {label} perturbation") from exc
        if not a.index.equals(b.index) or not a.columns.equals(b.columns):
            raise LookaheadError(f"weight labels changed under future {label} perturbation")
        diff = (a.isna() ^ b.isna()) | ((a - b).abs() > tol)
        if diff.to_numpy().any():
            row = diff.any(axis=1)
            when = row[row].index[0]
            col = diff.loc[when][diff.loc[when]].index[0]
            raise LookaheadError(f"weight {col} on {when} changed under future {label} perturbation after {end}")
