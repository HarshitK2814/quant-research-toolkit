# qengine: shared research backtester

A small daily research engine. Install qcore first, then `python -m pip install -e ./qengine`. See [qcore](../qcore/README.md) for validation assumptions and a workspace test command.

## Timing and accounting

For `run_weights`, W[t] is decided using information available through close t; `lag=1` applies it to R[t+1] and charges the decision's costs on that return row. For close-to-close returns this assumes an executable fill at close t, despite a signal using that close. That is an approximation unless the signal was available before the actual fill. Use an appropriate later execution price and return interval for a real strategy; `lag=2` delays one additional bar but is not itself a fill model. Initial holdings are zero; trades whose charge falls beyond the sample are excluded. Missing returns on held positions now raise. Missing weights become zero, so callers must distinguish missing data from a deliberate exit. Target weights are held exactly each bar, without drift; turnover is target-weight change, not drift-adjusted trading. Returns are excess returns and notional financing is omitted.

`run_contracts` is a simplified integer-contract simulation: it targets at the close, earns the following return from previous notional, compounds NAV and charges trades immediately. It retargets daily. It is not a full futures settlement ledger: roll is an averaged cost, not explicit expiry and two contract legs; currency P&L, margin, collateral, true fills and settlement rounding are not modelled. Missing FX may default to 1 in `notional_per_contract`; explicitly supply and validate currency inputs. Continuous-series roll gaps are not necessarily tradable returns. Do not infer validated futures P&L or capacity from this approximation.

`CostModel` expresses one-way spread/commission/slippage in basis points, averaged two-leg roll cost and optional square-root impact. Impact is zero if required inputs are absent, and missing cost coefficients default to zero: validate coverage and stress assumptions before reporting net results. Volume/volatility estimates must be available at the decision time; capacity is a scenario, not a guarantee.

## Validation

`check_lookahead` tests numeric changes and both missing-to-finite and finite-to-missing changes after one chosen cut. It compares weights through the cut and raises `LookaheadError` if they change or if the callback cannot run under a perturbation. A callback that legitimately cannot accept missing data may therefore fail the diagnostic; that does not by itself prove leakage. All future finite observations are set to missing in one scenario, and missing observations are filled with zero in another. This is a diagnostic, not proof of causality: run multiple cuts and audit timestamps, external data and fitting separately. It assumes deterministic callbacks.

**`walk_forward` is disabled and raises `NotImplementedError`.** Its previous output is unsafe: the selected parameter was replayed across history, letting its pre-selection signals enter early test returns (particularly with `lag=2`); each fold also reset its implied position and costs rather than carrying the actual previous position and delayed decisions. The callback saw the full test window and could fit future observations. Training-only parameter scoring did not fix those problems. Do not treat prior outputs as validated out-of-sample results. `wf_folds` and `plateau_select` remain available; neither evaluates a strategy.

A replacement needs an explicit selection time, incremental or otherwise causally enforced test decisions, a policy for pending orders when parameters change, and a single carried position and cost ledger across folds. With the engine's `W[t]` to `R[t+lag]` convention, a parameter selected after close t cannot be credited with signals decided before t; even a decision at t assumes selection is completed in time for that close. Entry and transition costs must follow the actual carried position and execution policy.

For reproducibility, the exact disabled shared implementation is retained as [historical source](archive/walkforward_2026-12-01_unsafe.py.txt). It is an unsafe research artifact, not an alternative supported API. Existing project vendor copies were not changed and may contain different earlier code; reproducing a run requires its original code, inputs, environment and settings. Syncing shared code into projects will disable their calls and requires separate review.

## Synthetic parity and limits

A historical P7/ManifoldBT comparison using synthetic OHLC bars constructed from returns. It is an implementation diagnostic on seen development/validation data, not a replication of executable historical fills or out-of-sample performance. Fixed quantity and constant target weights differ due to drift; costs occur on different rows. The optional P7 parity test needs the separate P7 package and its processed data; it may skip when unavailable. No conclusions follow for realistic spreads, impact, gaps, lifecycle or liquidity.

Modules also provide walk-forward selection, bootstrap, capacity scenarios and a tearsheet. Inspect inputs and units before using results.
