"""Offline source adapters. Raw inputs stay local; manifests contain provenance only.

Event time is never receipt time. No adapter establishes executable prices or rights.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import re

import pandas as pd


@dataclass(frozen=True)
class Source:
    source: str
    feed: str
    rights: str
    price_kind: str


SOURCES = {
    "alpaca-indicative": Source("Alpaca", "indicative", "unverified-no-redistribution", "indicative"),
    "tickerlayer-spot": Source("TickerLayer", "spot-unspecified", "unverified-no-redistribution", "unverified"),
    "sec-submissions": Source("SEC", "submissions", "public-metadata", "not-applicable"),
}


@dataclass(frozen=True)
class Instrument:
    symbol: str
    asset_class: str
    currency: str
    venue: str | None = None
    underlying: str | None = None
    expiry: str | None = None
    option_type: str | None = None
    strike: str | None = None
    multiplier: str | None = None


@dataclass(frozen=True)
class Snapshot:
    manifest: dict
    values: dict


def _utc(value) -> pd.Timestamp:
    if not isinstance(value, (str, datetime, pd.Timestamp)):
        raise ValueError("UTC timestamp must be explicit, not numeric")
    try:
        result = pd.Timestamp(value)
    except (ValueError, TypeError) as exc:
        raise ValueError("invalid timestamp") from exc
    if pd.isna(result) or result.tzinfo is None:
        raise ValueError("timezone-aware timestamp required")
    return result.tz_convert("UTC")


def _event(value, unit: str) -> pd.Timestamp:
    if unit == "iso8601":
        return _utc(value)
    if unit not in {"s", "ms", "us", "ns"} or type(value) is not int:
        raise ValueError("numeric event timestamps require an explicit unit and integer")
    try:
        result = pd.Timestamp(value, unit=unit, tz="UTC")
        # Broad schema guard catches contemporary milliseconds interpreted as ns/s.
        if not 2000 <= result.year <= 2100:
            raise ValueError("timestamp unit inconsistent with supported 2000-2100 range")
        return result
    except (OverflowError, ValueError) as exc:
        raise ValueError("invalid event timestamp or unit") from exc


def _number(value, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return value


def _payload(raw: bytes) -> dict:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result
    obj = json.loads(raw, object_pairs_hook=pairs)
    if not isinstance(obj, dict):
        raise ValueError("JSON object required")
    result = obj.get("payload", obj)
    if not isinstance(result, dict):
        raise ValueError("payload object required")
    return result


def _manifest(raw, source_key, identity, event, unit, fetched_at, received_at,
              as_of, max_age):
    source = SOURCES[source_key]
    fetched = None if fetched_at is None else _utc(fetched_at)
    received = None if received_at is None else _utc(received_at)
    if fetched is not None and received is not None and fetched > received:
        raise ValueError("fetch time is after receipt")
    if received is not None and event > received:
        raise ValueError("receipt precedes event")
    if max_age is not None and as_of is None:
        raise ValueError("max_age requires as_of")
    if as_of is not None:
        cutoff = _utc(as_of)
        if event > cutoff or any(t is not None and t > cutoff for t in (fetched, received)):
            raise ValueError("future event/fetch/receipt relative to as_of")
        if max_age is not None:
            age = pd.Timedelta(max_age)
            if pd.isna(age) or age < pd.Timedelta(0) or cutoff - event > age:
                raise ValueError("stale event or invalid max_age")
    return {
        "schema_version": 1, "payload_sha256": hashlib.sha256(raw).hexdigest(),
        "hash_scope": "exact-input-bytes-including-wrapper", **asdict(source),
        "instrument": identity, "event_at_utc": event.isoformat(),
        "event_timestamp_unit": unit,
        "fetched_at_utc": None if fetched is None else fetched.isoformat(),
        "received_at_utc": None if received is None else received.isoformat(),
        "imported_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def _option_identity(expected: Instrument):
    match = re.fullmatch(r"([A-Z]{1,6})(\d{6})([CP])(\d{8})", expected.symbol)
    if match is None or expected.asset_class != "option":
        raise ValueError("OCC option identity required")
    root, expiry, side, strike = match.groups()
    expiry = date(2000 + int(expiry[:2]), int(expiry[2:4]), int(expiry[4:])).isoformat()
    if (expected.underlying != root or expected.expiry != expiry or
            expected.option_type != side or expected.strike is None or
            Decimal(expected.strike) != Decimal(strike) / 1000 or expected.currency != "USD"):
        raise ValueError("option contract identity mismatch")
    if expected.multiplier is not None and (
            not Decimal(expected.multiplier).is_finite() or Decimal(expected.multiplier) <= 0):
        raise ValueError("invalid multiplier")


def import_snapshot(raw: bytes, *, source: str, expected: Instrument,
                    timestamp_unit: str | None = None, fetched_at=None,
                    received_at=None, as_of=None, max_age=None) -> Snapshot:
    """Normalize one quote; require caller-supplied exact instrument identity.

    Unknown receipt/fetch stays null. as_of checks event and known availability;
    null availability cannot establish historical point-in-time eligibility.
    """
    if source not in {"alpaca-indicative", "tickerlayer-spot"}:
        raise ValueError("unsupported quote source")
    p = _payload(raw)
    if source == "alpaca-indicative":
        _option_identity(expected)
        if p.get("feed", "indicative") != "indicative":
            raise ValueError("feed mismatch")
        snapshots = p.get("snapshots", {})
        if not isinstance(snapshots, dict) or set(snapshots) != {expected.symbol}:
            raise ValueError("exact single option contract required")
        quote = snapshots[expected.symbol]["latestQuote"]
        if timestamp_unit not in (None, "iso8601"):
            raise ValueError("Alpaca quote requires ISO timestamp")
        unit = "iso8601"
        event = _event(quote["t"], unit)
        values = {"bid": _number(quote["bp"], "bid"), "ask": _number(quote["ap"], "ask")}
        size_fields = {"bid_size": "bs", "ask_size": "as"}
    else:
        if (expected.asset_class != "fx_spot" or
                not re.fullmatch(r"[A-Z]{6}", expected.symbol) or
                expected.currency != expected.symbol[3:] or
                any(x is not None for x in (expected.underlying, expected.expiry,
                                           expected.option_type, expected.strike, expected.multiplier)) or
                p.get("symbol") != expected.symbol):
            raise ValueError("exact FX spot identity required; futures/stocks unsupported")
        quote = p
        unit = timestamp_unit
        event = _event(quote["timestamp"], unit)
        values = {k: _number(quote[k], k) for k in ("bid", "ask")}
        size_fields = {"bid_size": "bid_size", "ask_size": "ask_size"}
    if values["bid"] > values["ask"]:
        raise ValueError("crossed quote")
    for key, field in size_fields.items():
        if field in quote:
            values[key] = _number(quote[field], key)
    manifest = _manifest(raw, source, asdict(expected), event, unit, fetched_at,
                         received_at, as_of, max_age)
    return Snapshot(manifest, values)


def import_sec_acceptance(raw: bytes, *, cik: str, accession: str,
                          fetched_at=None, received_at=None, as_of=None,
                          max_age=None) -> Snapshot:
    """Match a unique accession in recent submissions; never substitute filingDate."""
    p = _payload(raw)
    if (not re.fullmatch(r"\d{10}", cik) or str(p.get("cik", "")).zfill(10) != cik or
            not re.fullmatch(r"\d{10}-\d{2}-\d{6}", accession)):
        raise ValueError("CIK or accession mismatch")
    filings = p.get("filings")
    if not isinstance(filings, dict) or not isinstance(filings.get("recent"), dict):
        raise ValueError("SEC filings.recent object required")
    recent = filings["recent"]
    fields = [recent.get(k) for k in ("accessionNumber", "acceptanceDateTime", "form")]
    if any(not isinstance(x, list) for x in fields) or len({len(x) for x in fields}) != 1:
        raise ValueError("unaligned SEC submission columns")
    matches = [i for i, value in enumerate(fields[0]) if value == accession]
    if len(matches) != 1:
        raise ValueError("exact unique accession required")
    i = matches[0]
    if not isinstance(fields[2][i], str) or not fields[2][i].strip():
        raise ValueError("nonempty SEC form string required")
    event = _event(fields[1][i], "iso8601")
    manifest = _manifest(raw, "sec-submissions", {"cik": cik, "accession": accession},
                         event, "iso8601", fetched_at, received_at, as_of, max_age)
    return Snapshot(manifest, {"form": fields[2][i]})


class ManifestRegistry:
    """Local append-only JSONL metadata ledger. Never writes raw payload or quotes.

    Single writer only. Each import remains a separate observation of the same hash.
    """
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def register(self, snapshot: Snapshot) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(snapshot.manifest, sort_keys=True, allow_nan=False) + "\n")

    def find(self, payload_sha256: str) -> list[dict]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as stream:
            return [row for line in stream if (row := json.loads(line))["payload_sha256"] == payload_sha256]
