# Quant research toolkit

Two small Python packages for quantitative research. This is research software, not investment advice or a live-trading system. Results require independent validation; simulated results are not real-money trading results.

- **qcore**: time splits, bootstrap inference, performance and risk statistics, selection diagnostics, conformal methods and Hawkes utilities. See [qcore/README.md](qcore/README.md) for assumptions.
- **qengine**: daily weight and integer-contract simulations, transaction-cost models, look-ahead diagnostics, capacity scenarios and reporting utilities. See [qengine/README.md](qengine/README.md) for accounting and model limitations.

## Install and test

Python 3.11 or newer is required. From the repository root in PowerShell, create a fresh environment and install both packages in order:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e './qcore[dev]'
.\.venv\Scripts\python.exe -m pip install -e './qengine[dev]'
$env:PYTHONPATH = "$PWD\qcore\src;$PWD\qengine\src"
.\.venv\Scripts\python.exe -m pytest qcore/tests qengine/tests -q --import-mode=importlib
```

For the original local workspace, the focused suite can instead use the existing environment from the staged repository root:

```powershell
$env:PYTHONPATH = "$PWD\qcore\src;$PWD\qengine\src"
..\.venv-rigor\Scripts\python.exe -m pytest qcore/tests qengine/tests -q --import-mode=importlib
```

The optional P7 parity test requires the separate P7 project's `trend` package and processed data, neither included here. Set `P7_PROJECT_DIR` to that project to enable it; otherwise it skips. Tests use synthetic inputs unless they explicitly request that external project.

## Timing and model limits

`run_weights` treats weights at bar close t as decisions based on information through that close. With `lag=1`, those weights earn return t+1 and their cost is charged on that return row. Assuming a fill at close t after using its final close is an approximation; a real execution model must establish when information and fills are available. `lag=2` delays exposure another bar but does not model fills. By default turnover compares targets without drift; `drift_aware=True` accounts for drift and end-of-bar costs, under the assumptions in [qengine/README.md](qengine/README.md#timing-and-accounting). The same option is available in `walk_forward_causal`. Financing is omitted. `run_contracts` is a simplified simulation, not a complete futures settlement, margin, currency or roll ledger. Costs and impact depend on supplied inputs and can default to zero; capacity is a scenario. Specify spread, commissions, slippage, impact and capacity assumptions when reporting results.

**The legacy `walk_forward` is disabled and raises `NotImplementedError`** because the prior implementation could leak pre-selection decisions into test returns, expose callbacks to future test data, and reset positions and costs across fold boundaries. Previous output is not validated out-of-sample evidence. The separate `walk_forward_causal` runs sequential decisions and a continuous cost ledger under explicit callback and data assumptions; see [qengine/README.md](qengine/README.md#sequential-walk-forward-api). Fold construction and plateau selection alone do not evaluate a strategy. The archived historical source is retained only for reproducibility and is unsafe to run as validation. Project-specific vendor copies elsewhere were not patched and may still contain older behavior.

Look-ahead checks are diagnostics, not proof of causal data or fitting. Audit timestamps and fitting boundaries, use chronological untouched holdouts, and report uncertainty and trade counts alongside Sharpe ratios.

## Synthetic parity

A historical development comparison used synthetic OHLC bars derived from returns to compare qengine and ManifoldBT. It was an implementation diagnostic on seen development/validation data, not out-of-sample evidence or proof of executable fills. Fixed-quantity positions drift while qengine target weights are held constant, and costs may be booked on different rows. Synthetic bars do not establish realistic gaps, spreads, market impact, rolls or liquidity. The original inputs, scripts and result tables are not included, so that historical comparison cannot be independently reproduced from this repository alone.

## Scope

Offline source snapshots and provenance: see [acquisition](docs/acquisition.md)
for strict Alpaca indicative/TickerLayer FX adapters, a metadata-only manifest
registry, SEC exact-accession acceptance parsing, and actual access gaps.

This snapshot includes source, tests, package metadata, documentation and an explicitly unsafe archived walk-forward implementation. It excludes project datasets, results, environments and secrets. External project vendor copies remain unchanged. No dependency lockfile or license is supplied in this snapshot.

## Evidence and inference limits

The round-two shared toolkit proposals and source-access notes are summarized in [evidence](docs/rigor-evidence.md). The default Sharpe confidence interval in `qcore.metrics.summary` uses an independent Gaussian return approximation, and `sharpe` uses square-root annualization. They are not dependence-robust. The unsupported serial-dependent mode of `sharpe_se_lo` now raises; use a separately justified dependence-aware method and report its assumptions. Sharpe reporting also requires a trade count; `summary` only knows periods, so obtain trades or rebalances from a suitable execution ledger.
