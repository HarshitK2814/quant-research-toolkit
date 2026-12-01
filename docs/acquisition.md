# Offline acquisition and provenance

`qengine.acquisition` imports exact local JSON bytes, including saved plugin
`payload` wrappers. It makes no network requests. Raw files and quote values stay
local; the JSONL manifest registry writes metadata only. Do not publish raw market
data or a local registry without checking rights and metadata sensitivity.

```python
from pathlib import Path
from qengine.acquisition import Instrument, ManifestRegistry, import_snapshot

raw = Path("/private/local/spot.json").read_bytes()
snapshot = import_snapshot(
    raw, source="tickerlayer-spot",
    expected=Instrument("EURUSD", "fx_spot", "USD"),
    timestamp_unit="ms",  # explicit; never inferred from numeric magnitude
    # received_at=... only if recorded at acquisition, never a checked_date
    # as_of=... and max_age="1h" optionally reject future/stale observations
)
ManifestRegistry("/private/local/source-manifests.jsonl").register(snapshot)
```

For `source="alpaca-indicative"`, supply an `Instrument` with exact OCC symbol,
`asset_class="option"`, currency USD, underlying, ISO expiry, C/P and decimal strike.
The adapter validates these against the OCC code and requires one matching snapshot.
Multiplier and venue stay unknown unless supplied from separately verified contract
metadata; the symbol alone does not establish deliverables, settlement, exercise
style or adjustment history. Prices are per quoted unit; no contract-dollar conversion
is performed. TickerLayer currently supports FX spot quotes only, not bars or futures.
Size fields retain vendor units; they are not standardized liquidity measures.

Every manifest has exact-input SHA256, hash scope, source/feed, rights, price kind,
identity, original event timestamp unit, UTC event/fetch/receipt/import timestamps.
Nanosecond ISO precision is preserved. Missing fetch/receipt stays null: import time
is the current local import, not historical availability. A hash verifies bytes,
not source authenticity. Feed selection is a caller assertion when absent in JSON;
Alpaca payloads explicitly claiming another feed are rejected. TickerLayer price kind
is **unverified**, not actual executable. No adapter here certifies actual prices.

Numeric timestamps need an integer plus explicit s/ms/us/ns unit, within the
supported 2000–2100 range. Wrong identities, crossed quotes, nonfinite/negative
prices, duplicate JSON keys and timezone-free dates fail closed. Optional `as_of`
rejects future events and known future fetch/receipt; `max_age` additionally bounds
event age. These checks do not establish historical availability when receipt is
unknown. No prices are automatically joined to a signal bar or backtest. A strategy
must specify its decision bar and use information actually available by that time.
The registry is append-only, single-writer JSONL; repeated hashes preserve separate
observations. It is not a transactional or tamper-proof database.

## Access evidence, 2026-12-01

| Source | Actual access and remaining gap |
| --- | --- |
| Alpaca plugin | Read saved `alpaca_spx.json` and `alpaca_spy.json` offline: single-contract option snapshots with quote/trade/bar timestamps and pagination token. Indicative capability samples; no OPRA entitlement, complete chain, historical receipt, execution or redistribution established. |
| TickerLayer plugin | Read saved `tickerlayer_fx_quote.json` and `tickerlayer_fx_bars.json` offline: EURUSD bid/ask quote with numeric millisecond timestamp; two daily bars with null volume. Quote normalization tested locally; bar import and numeric volume units remain unsupported. |
| SEC | Saved [AAPL submissions JSON](https://data.sec.gov/submissions/CIK0000320193.json) plus local SHA256/receipt sidecar inspected. User reports HTTP 200. Exact accession `0001140361-26-046128`: acceptance `2026-11-30T23:30:38.000Z`, filing date `2026-11-30`, form 4. Sidecar receipt is preserved only after hash verification; no full historical coverage established. |
| LONA | User-reported ES lookup returned a stock identity, not an ES futures contract. No saved LONA payload inspected here; this mismatch cannot supply futures history. |
| Hugging Face | User-reported current `google/timesfm-2.5-200m-pytorch` revision `1d952420fba87f3c6dee4f240de0f1a0fbc790e3`. Prospective model provenance only; no weights inspected/downloaded and no historical model availability claim. |
| Kalshi | User-reported API `ConnectTimeout`. No bypass or successful access claimed. |

Alpaca's [historical option documentation](https://docs.alpaca.markets/us/docs/historical-option-data)
was checked via web search: option history starts February 2024; indicative quotes
are derived rather than actual OPRA quotes, with derived trades delayed 15 minutes.
The [snapshot reference](https://docs.alpaca.markets/us/reference/optionsnapshots)
also distinguishes indicative from OPRA. This does not establish a free archive
for earlier research periods or realistic fills. No bulk download was attempted.

## SEC exact acceptance

`import_sec_acceptance(raw, cik="0000320193", accession="...")` matches a unique
exact accession in `filings.recent`, checks CIK and aligned columns, and parses
`acceptanceDateTime`. It never uses `filingDate` as a timing proxy. Missing acceptance
or accession fails; older submission files must be acquired separately. Pass a
recorded `received_at` only after verifying the local sidecar hash against input
bytes. Acceptance is a public event time, not proof of receipt by a strategy.

Tests in `qengine/tests/test_acquisition.py` use invented instruments, dates and
values only. Local real-sample smoke checks do not copy raw data into this repo.
No PnL, fills, slippage, capacity or solved archive claim follows from acquisition.
