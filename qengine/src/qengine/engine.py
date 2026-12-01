"""Vectorised target-weight backtest.

W[t] = target weights (fraction of NAV) decided with data up to the close of t. Held weights
W[t] earn R[t+lag]. A trade made at decision t is charged on day t+lag (same day it starts earning),
which matches the v1 projects at lag=1. R are excess returns; no financing of notional is modelled.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import numpy as np

from qengine.costs import CostModel


@dataclass
class BacktestResult:
    gross: pd.Series
    net: pd.Series
    costs: pd.DataFrame
    weights: pd.DataFrame
    held: pd.DataFrame
    turnover: pd.Series

    @property
    def n_rebalances(self) -> int:
        return int((self.turnover > 0).sum())


def run_weights(W: pd.DataFrame, R: pd.DataFrame, cost: CostModel, lag: int = 1, aum: float | None = None,
                adv_usd: pd.DataFrame | None = None, sigma_daily: pd.DataFrame | None = None,
                *, drift_aware: bool = False) -> BacktestResult:
    if drift_aware:
        return _run_drift_aware(W, R, cost, lag)
    if lag < 1:
        raise ValueError("lag must be >= 1: a weight cannot earn the return of the bar it was computed on")
    W = W.reindex(index=R.index).fillna(0.0)
    Rx = R.reindex(columns=W.columns)
    held = W.shift(lag).fillna(0.0)
    if (Rx.isna() & held.ne(0)).to_numpy().any():
        raise ValueError("missing returns for a held position")
    Rx = Rx.fillna(0.0)
    gross = (held * Rx).sum(axis=1)
    trades = W.diff().abs().fillna(W.abs())
    parts = pd.DataFrame({
        "linear": cost.linear(trades).sum(axis=1),
        "roll": cost.roll(W).sum(axis=1),
        "impact": cost.impact(trades, aum, adv_usd, sigma_daily).sum(axis=1),
    }).shift(lag).fillna(0.0)
    net = gross - parts.sum(axis=1)
    return BacktestResult(gross=gross, net=net, costs=parts, weights=W, held=held,
                          turnover=trades.sum(axis=1).shift(lag).fillna(0.0))


def _run_drift_aware(W: pd.DataFrame, R: pd.DataFrame, cost: CostModel, lag: int) -> BacktestResult:
    if isinstance(lag, bool) or not isinstance(lag, (int, np.integer)) or lag < 1:
        raise ValueError('lag must be a positive integer')
    if (not isinstance(R, pd.DataFrame) or R.empty or R.shape[1] == 0
            or not R.index.is_unique or not R.index.is_monotonic_increasing or not R.columns.is_unique
            or not W.index.is_unique or not W.columns.is_unique or set(W.columns) != set(R.columns)):
        raise ValueError('ordered unique returns and matching unique asset labels are required')
    W = W.reindex(index=R.index, columns=R.columns).fillna(0.0).astype(float)
    returns = R.to_numpy(dtype=float)
    if not np.isfinite(W.to_numpy()).all() or not np.isfinite(returns).all():
        raise ValueError('weights and returns must be finite')
    rates = cost.one_way_bp.reindex(R.columns).to_numpy(dtype=float) / 10000
    if (not cost.one_way_bp.index.is_unique or not np.isfinite(rates).all() or (rates < 0).any()
            or not np.isfinite(cost.trading_days) or cost.trading_days <= 0):
        raise ValueError('finite nonnegative costs and positive trading days required')
    if cost.impact_coef != 0:
        raise ValueError('impact is unsupported in drift-aware accounting')
    roll = np.zeros(len(rates))
    if cost.rolls_per_year is not None:
        if not cost.rolls_per_year.index.is_unique:
            raise ValueError('roll rates must be unique')
        roll = cost.rolls_per_year.reindex(R.columns).to_numpy(dtype=float)
        if not np.isfinite(roll).all() or (roll < 0).any():
            raise ValueError('finite nonnegative roll rates required')
    held = W.shift(lag).fillna(0.0)
    before = np.zeros(len(rates))
    gross = np.zeros(len(R))
    turnover = np.zeros(len(R))
    linear = np.zeros(len(R))
    roll_cost = np.zeros(len(R))
    nav = 1.0
    for i, target in enumerate(held.to_numpy()):
        if np.any((target != 0) & (returns[i] < -1)):
            raise ValueError('returns below -100% are invalid for the nonnegative-price NAV model')
        trade = np.abs(target - before)
        turnover[i] = trade.sum()
        linear[i] = trade @ rates
        roll_cost[i] = np.abs(target) @ (2 * rates * roll / cost.trading_days)
        gross[i] = target @ returns[i]
        nav_factor = 1 + gross[i] - linear[i] - roll_cost[i]
        if not np.isfinite(nav_factor) or nav_factor <= 0:
            raise ValueError(f'nonpositive or invalid NAV at {R.index[i]}')
        nav *= float(nav_factor)
        if not np.isfinite(nav) or nav <= 0:
            raise ValueError(f'nonpositive or invalid NAV at {R.index[i]}')
        before = target * (1 + returns[i]) / nav_factor
        if not np.isfinite(before).all():
            raise ValueError(f'invalid NAV or holdings at {R.index[i]}')
    parts = pd.DataFrame({'linear': linear, 'roll': roll_cost, 'impact': 0.0}, index=R.index)
    gross = pd.Series(gross, index=R.index)
    return BacktestResult(gross=gross, net=gross - parts.sum(axis=1), costs=parts,
                          weights=W, held=held, turnover=pd.Series(turnover, index=R.index))
