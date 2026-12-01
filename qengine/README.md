# qengine: shared research backtester

A small daily research engine. Install qcore first, then `python -m pip install -e ./qengine`. See [qcore](../qcore/README.md) for validation assumptions and a workspace test command.

## Timing and accounting

For `run_weights`, W[t] is decided using information available through close t; `lag=1` applies it to R[t+1] and charges the decision's costs on that return row. For close-to-close returns this assumes an executable fill at close t, despite a signal using that close. That is an approximation unless the signal was available before the actual fill. Use an appropriate later execution price and return interval for a real strategy; `lag=2` delays one additional bar but is not itself a fill model. Initial holdings are zero; trades whose charge falls beyond the sample are excluded. Missing returns on held positions now raise. Missing weights become zero, so callers must distinguish missing data from a deliberate exit. Target weights are held exactly each bar, without drift; turnover is target-weight change, not drift-adjusted trading. Returns are excess returns and notional financing is omitted.

Set `drift_aware=True` in `run_weights` or `walk_forward_causal` to calculate turnover from drifted holdings instead; the default remains the legacy calculation. Each delayed target is executed at the start of its earning interval, as a fraction of pre-trade NAV. Long and short positions and leverage are allowed; residual NAV is cash, with zero cash return and no borrowing, financing, margin or short fees. Returns must be finite and are treated as position price returns in these units; using excess returns therefore assumes a zero cash rate. Turnover is the sum of absolute asset trades divided by pre-trade NAV, with no separate cash leg. Gross return is target weights times that bar's returns. Linear and averaged roll costs are fractions of the same pre-trade NAV, charged at the end of that bar: `net = gross - costs`, and next NAV is `NAV * (1 + net)`. Costs come from cash; end holdings are `target * (1 + asset_return) / (1 + net)`. Thus a 50% asset target rising 10% drifts to 52.38% with zero costs and needs 2.38% turnover to restore 50%. Cost deductions themselves can cause further drift. This convention is an approximation, not a self-financing execution-price or fill model; in particular costs do not reduce the exposure earning the current bar. Nonpositive or nonfinite NAV fails closed. Impact is unsupported in this mode and a nonzero impact coefficient raises. Finite nonnegative costs and roll rates must cover every asset. Missing targets still mean zero. To represent buy-and-hold, supply the drifted weights as subsequent targets; repeating a fixed target rebalances each bar.

`run_contracts` is a simplified integer-contract simulation: it targets at the close, earns the following return from previous notional, compounds NAV and charges trades immediately. It retargets daily. It is not a full futures settlement ledger: roll is an averaged cost, not explicit expiry and two contract legs; currency P&L, margin, collateral, true fills and settlement rounding are not modelled. Missing FX may default to 1 in `notional_per_contract`; explicitly supply and validate currency inputs. Continuous-series roll gaps are not necessarily tradable returns. Do not infer validated futures P&L or capacity from this approximation.

`CostModel` expresses one-way spread/commission/slippage in basis points, averaged two-leg roll cost and optional square-root impact. Impact is zero if required inputs are absent, and missing cost coefficients default to zero: validate coverage and stress assumptions before reporting net results. Volume/volatility estimates must be available at the decision time; capacity is a scenario, not a guarantee.

## Validation

`check_lookahead` tests numeric changes and both missing-to-finite and finite-to-missing changes after one chosen cut. It compares weights through the cut and raises `LookaheadError` if they change or if the callback cannot run under a perturbation. A callback that legitimately cannot accept missing data may therefore fail the diagnostic; that does not by itself prove leakage. All future finite observations are set to missing in one scenario, and missing observations are filled with zero in another. This is a diagnostic, not proof of causality: run multiple cuts and audit timestamps, external data and fitting separately. It assumes deterministic callbacks.

**`walk_forward` is disabled and raises `NotImplementedError`.** Its previous output is unsafe: the selected parameter was replayed across history, letting its pre-selection signals enter early test returns (particularly with `lag=2`); each fold also reset its implied position and costs rather than carrying the actual previous position and delayed decisions. The callback saw the full test window and could fit future observations. Training-only parameter scoring did not fix those problems. Do not treat prior outputs as validated out-of-sample results. `wf_folds` and `plateau_select` remain available; neither evaluates a strategy.

### Sequential walk-forward API

`walk_forward_causal(fit, decide, R, cost, folds, lag=1)` is a separate, deliberately narrower API. Each fold is `(train_start, train_end, test_start, test_end)`, with inclusive label slices. Training and test must be nonempty and ordered; test folds must cover consecutive rows of `R`, without overlap or gaps. Inputs require ordered unique rows, unique assets and finite returns. Training can include earlier folds' test rows: those earlier rows are no longer an untouched final holdout.

At the first test close, `fit(train)` receives only that fold's training slice and returns fitted parameters or a fitted model. Selection, model fitting and grid search belong inside `fit` and must use only that slice. `decide(history, fitted)` is called at every test close with a copy of returns through that close and a fresh deep copy of the frozen fit. It returns one finite Series indexed by exactly the assets in `R`. Its history starts at the beginning of `R`, including observations outside a rolling training window. Use those observations only as causal signal history, not to refit or retune the model. The engine cannot sandbox Python callbacks, verify release timestamps or stop access to globals, closure state, files or future external data; callers must audit them. Deep copies do not guarantee immutability of arbitrary custom objects or external state. Callbacks should be deterministic, side-effect-free and use only supplied point-in-time data.

Before the first test decision the position and pending targets are zero. A target decided at close t starts earning R[t+lag]; its linear and averaged roll costs are charged on that same row. A new fold's fit does not cancel earlier pending targets: they execute in order. One continuous ledger computes turnover across fold boundaries. By default this compares successive targets; with `drift_aware=True` it compares each target with the preceding bar's drifted holdings. Final pending targets beyond the last test row and liquidation after the sample are not charged. The returned `result` contains the full ledger from the start of `R` through the last test row; `oos` selects the test rows, and `fitted` records each fold's fitted object. `oos` is conditional on the specified procedure; previously inspected data are not a fresh holdout. No Sharpe or trial count is calculated automatically.

Costs must cover every asset with finite nonnegative one-way basis points and, if supplied, roll rates. Impact is unsupported and a nonzero impact coefficient is rejected; capacity, fills, financing and actual futures roll legs are not modelled. Set and report explicit spread, commissions and slippage within one-way costs. The engine assumes decision-time information is available before its hypothetical fill, which close-derived signals may violate. Use lag and return intervals consistent with actual publication and execution; a lag alone does not model fills. Synthetic accounting tests do not prove execution quality.

```python
import numpy as np
import pandas as pd
from qengine.costs import CostModel
from qengine.walkforward import walk_forward_causal

# R is a finite, ordered DataFrame of close-to-close excess returns.
# folds contain inclusive training and consecutive test date boundaries.
def fit(train):
    return {"side": float(np.sign(train["asset"].mean()))}

def decide(history, fitted):
    return pd.Series({"asset": fitted["side"]})

cost = CostModel(pd.Series({"asset": 5.0}))  # assumed one-way bp
output = walk_forward_causal(fit, decide, R, cost, folds, lag=1)
net_test_returns = output["oos"]
```

This example assumes five basis points cover spread, commission and slippage, zero roll and impact, and omits capacity; it contains no performance claim. It is not a model of executable fills. To use a final holdout, freeze the whole procedure and all choices before accessing it. Record every attempted configuration separately; the returned fitted objects are not a complete trial registry.

For reproducibility, the exact disabled shared implementation is retained as [historical source](archive/walkforward_2026-12-01_unsafe.py.txt). It is an unsafe research artifact, not an alternative supported API. Existing project vendor copies were not changed and may contain different earlier code; reproducing a run requires its original code, inputs, environment and settings. Syncing shared code into projects will disable their calls and requires separate review.

## Synthetic parity and limits

A historical P7/ManifoldBT comparison using synthetic OHLC bars constructed from returns. It is an implementation diagnostic on seen development/validation data, not a replication of executable historical fills or out-of-sample performance. Fixed quantity and constant target weights differ due to drift; costs occur on different rows. The optional P7 parity test needs the separate P7 package and its processed data; it may skip when unavailable. No conclusions follow for realistic spreads, impact, gaps, lifecycle or liquidity.

Modules also provide fold construction, bootstrap, capacity scenarios and a tearsheet. Inspect inputs and units before using results.

Drift-aware accounting assumes nonnegative underlying prices. A held asset's simple return below -100% is rejected to prevent an impossible sign reversal of holdings; exactly -100% can exhaust an asset while cash remains. This mode is not suitable for instruments whose prices can cross zero, or for futures P&L expressed as returns on an arbitrary collateral base. Such instruments require a contract-and-cash ledger.
