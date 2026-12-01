# qcore: shared research utilities

Python utilities for time splits, bootstrap inference, risk and overfitting diagnostics. These are research tools, not evidence of investable performance. Install with `python -m pip install -e ./qcore` from the workspace.

## Validation and selection

`probabilistic_sharpe` and `deflated_sharpe` use native-period, unannualised Sharpe and the sample standard deviation (ddof=1). Skew and Pearson kurtosis use SciPy biased moment estimators. Missing returns are dropped for PSR; infinite values, fewer than three observations, constant returns, and invalid sampling variance are rejected. The normal approximation and moment adjustment do not account for serial dependence; use a dependence-aware confidence interval as well.

`deflated_sharpe(r, n_trials, sr_var)` evaluates PSR against an approximate expected maximum of zero-mean Gaussian trial Sharpe estimates. `sr_var` is the variance of those **native-frequency Sharpe estimates**, not return variance or annualised Sharpe variance. `n_trials=1` uses a zero benchmark. Log the entire attempted family, including failures and discarded variants; correlation makes raw and effective trial counts differ. Report sensitivity to both and explain how variance and effective count were estimated. DSR cannot correct leakage or recover an untouched holdout.

`pbo_cscv` accepts an aligned, ordered, complete T-by-N net-return matrix containing the whole tried family, including failures. It divides observations into an even number of contiguous blocks, evaluates all equally sized block combinations, selects the highest in-sample Sharpe, and ranks it among out-of-sample Sharpes with average ranks for ties. It uses rank/(N+1), and counts a zero logit (median) as overfitting; in-sample ties choose the first column. Partitions with undefined Sharpe are rejected. Combinations overlap, are not independent, and can train on observations later than their test blocks. PBO is a selection diagnostic, not chronological forward validation; omitted trials bias the interpretation. No full-paper equivalence claim is made.

CPCV purge and embargo are fixed observation counts, not event-specific label intervals. Verify they cover actual label overlap; paths are stitched diagnostics. SPA and StepM assume callers align benchmark and model rows and choose a suitable dependence block length. The split guard checks a local preregistration hash; it cannot establish that data were never viewed or prevent direct access.

`metrics.summary` uses square-root annualization and an approximate independent Gaussian Sharpe standard error. The resulting confidence interval is not valid merely because a Newey–West t-statistic is also shown; that t-statistic concerns the mean, not the Sharpe. `sharpe_se_lo(..., lags>0)` raises because its former adjustment did not estimate the serial-dependent sampling variance. Use a justified dependence-aware interval, such as a stationary block-bootstrap sensitivity analysis, and report the block length, assumptions, observations and actual trade count separately. Joint row resampling preserves alignment across the supplied trial matrix; it cannot reconstruct omitted trials.

## Tests

From the repository root in the original workspace in PowerShell:

```powershell
$env:PYTHONPATH = 'qcore/src;qengine/src'
..\.venv-rigor\Scripts\python.exe -m pytest qcore/tests qengine/tests -q --import-mode=importlib
```

The original workspace literature audit is not included in this repository.
