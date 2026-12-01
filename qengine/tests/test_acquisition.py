"""All values, symbols and dates here are synthetic; no vendor fixtures."""
from dataclasses import replace
import hashlib
import json

import pytest

from qengine.acquisition import (
    Instrument, ManifestRegistry, import_sec_acceptance, import_snapshot,
)

OPTION = Instrument("ZZZ300118C00123000", "option", "USD", underlying="ZZZ",
                    expiry="2030-01-18", option_type="C", strike="123")
FX = Instrument("AAABBB", "fx_spot", "BBB")
EVENT = "2030-01-02T12:00:00.123456789Z"


def option_payload():
    return {"snapshots": {OPTION.symbol: {"latestQuote": {
        "bp": 2, "ap": 3, "bs": 4, "as": 5, "t": EVENT}}}}


def encode(p):
    return json.dumps(p).encode()


def load(p=None, **kwargs):
    return import_snapshot(encode(option_payload() if p is None else p),
                           source="alpaca-indicative", expected=kwargs.pop("expected", OPTION), **kwargs)


def test_provenance_hash_precision_and_unknown_receipt(tmp_path):
    p = {"checked_date": "2030-01-03", "payload": option_payload()}
    row = load(p)
    m = row.manifest
    assert m["payload_sha256"] == hashlib.sha256(encode(p)).hexdigest()
    assert m["event_at_utc"] == "2030-01-02T12:00:00.123456789+00:00"
    assert m["fetched_at_utc"] is None and m["received_at_utc"] is None
    assert m["price_kind"] == "indicative"
    assert m["rights"] == "unverified-no-redistribution"
    assert m["instrument"]["multiplier"] is None
    registry = ManifestRegistry(tmp_path / "registry.jsonl")
    registry.register(row)
    registry.register(row)
    assert len(registry.find(m["payload_sha256"])) == 2
    assert "values" not in json.loads(registry.path.read_text().splitlines()[0])
    assert "latestQuote" not in registry.path.read_text()


@pytest.mark.parametrize("change", [
    {"symbol": "ES", "asset_class": "stock"}, {"underlying": "YYY"},
    {"expiry": "2030-01-19"}, {"strike": "124"}, {"option_type": "P"},
    {"currency": "EUR"}, {"multiplier": "0"},
])
def test_contract_mismatch(change):
    with pytest.raises(ValueError):
        load(expected=replace(OPTION, **change))


def test_wrong_snapshot_and_feed():
    p = option_payload()
    p["snapshots"]["OTHER"] = p["snapshots"][OPTION.symbol]
    with pytest.raises(ValueError):
        load(p)
    with pytest.raises(ValueError):
        load({**option_payload(), "feed": "opra"})


@pytest.mark.parametrize("field,value", [
    ("bp", -1), ("ap", float("nan")), ("ap", float("inf")),
    ("bp", "2"), ("bs", True), ("bp", 4), ("t", "2030-01-02"),
])
def test_malformed_quotes(field, value):
    p = option_payload()
    p["snapshots"][OPTION.symbol]["latestQuote"][field] = value
    with pytest.raises(ValueError):
        load(p)


@pytest.mark.parametrize("kwargs", [
    {"as_of": "2030-01-02T11:00:00Z"},
    {"as_of": "2030-01-03T12:00:00Z", "max_age": "1h"},
    {"max_age": "1h"}, {"received_at": "2030-01-03"},
    {"as_of": "2030-01-03T12:00:00Z", "received_at": "2030-01-04T12:00:00Z"},
    {"fetched_at": "2030-01-04T12:00:00Z", "received_at": "2030-01-03T12:00:00Z"},
    {"as_of": "2030-01-03T12:00:00Z", "max_age": "-1h"},
])
def test_time_guards(kwargs):
    with pytest.raises(ValueError):
        load(**kwargs)


def test_known_receipt_and_age_boundary():
    row = load(received_at="2030-01-02T13:00:00Z", as_of="2030-01-02T13:00:00Z", max_age="1h")
    assert row.manifest["received_at_utc"] == "2030-01-02T13:00:00+00:00"


def fx_payload():
    return {"symbol": FX.symbol, "bid": 1.2, "ask": 1.3, "timestamp": 1893585600000}


def test_fx_explicit_unit_and_identity():
    row = import_snapshot(encode(fx_payload()), source="tickerlayer-spot", expected=FX, timestamp_unit="ms")
    assert row.manifest["event_at_utc"] == "2030-01-02T12:00:00+00:00"
    assert row.manifest["price_kind"] == "unverified"
    assert row.values == {"bid": 1.2, "ask": 1.3}


@pytest.mark.parametrize("unit", [None, "s", "ns", "auto", "iso8601"])
def test_fx_rejects_unit_ambiguity(unit):
    with pytest.raises(ValueError):
        import_snapshot(encode(fx_payload()), source="tickerlayer-spot", expected=FX, timestamp_unit=unit)


@pytest.mark.parametrize("expected", [replace(FX, symbol="CCCDDD"), replace(FX, asset_class="future"),
                                      replace(FX, currency="USD"), replace(FX, expiry="2030-01-18")])
def test_fx_rejects_wrong_instruments(expected):
    with pytest.raises(ValueError):
        import_snapshot(encode(fx_payload()), source="tickerlayer-spot", expected=expected, timestamp_unit="ms")


def sec_payload():
    return {"cik": "0000000001", "filings": {"recent": {
        "accessionNumber": ["0000000002-30-000001", "0000000002-30-000002"],
        "acceptanceDateTime": ["2030-01-02T20:01:02Z", "2030-01-02T23:01:02Z"],
        "filingDate": ["2030-01-02", "2030-01-02"], "form": ["4", "8-K"]}}}


def sec(p=None, **kwargs):
    return import_sec_acceptance(encode(sec_payload() if p is None else p),
                                  cik=kwargs.pop("cik", "0000000001"),
                                  accession=kwargs.pop("accession", "0000000002-30-000002"), **kwargs)


def test_sec_exact_acceptance_not_filing_date():
    row = sec()
    assert row.manifest["event_at_utc"] == "2030-01-02T23:01:02+00:00"
    assert row.values == {"form": "8-K"}
    assert row.manifest["received_at_utc"] is None


@pytest.mark.parametrize("mode", ["missing", "duplicate", "unaligned", "date-only", "no-acceptance"])
def test_sec_fails_closed(mode):
    p = sec_payload()
    r = p["filings"]["recent"]
    if mode == "missing":
        r["accessionNumber"][1] = "0000000002-30-000003"
    elif mode == "duplicate":
        r["accessionNumber"][0] = r["accessionNumber"][1]
    elif mode == "unaligned":
        r["form"].pop()
    elif mode == "date-only":
        r["acceptanceDateTime"][1] = "2030-01-02"
    else:
        del r["acceptanceDateTime"]
    with pytest.raises((ValueError, KeyError)):
        sec(p)


def test_sec_wrong_cik_and_accession():
    with pytest.raises(ValueError):
        sec(cik="0000000003")
    with pytest.raises(ValueError):
        sec(accession="000000000230000002")


def test_duplicate_json_keys_rejected():
    with pytest.raises(ValueError):
        import_snapshot(b'{"symbol":"AAABBB","symbol":"CCCDDD"}',
                        source="tickerlayer-spot", expected=FX, timestamp_unit="ms")


@pytest.mark.parametrize("timestamp", [1893585600000.0, True, "1893585600000"])
def test_fx_numeric_timestamp_must_be_integer(timestamp):
    p = {**fx_payload(), "timestamp": timestamp}
    with pytest.raises(ValueError):
        import_snapshot(encode(p), source="tickerlayer-spot", expected=FX, timestamp_unit="ms")


def test_hash_changes_with_exact_input_and_utc_offset_normalizes():
    raw = encode(option_payload())
    row = import_snapshot(raw + b'\n', source="alpaca-indicative", expected=OPTION,
                          received_at="2030-01-02T18:30:00+05:30")
    assert row.manifest["payload_sha256"] != load().manifest["payload_sha256"]
    assert row.manifest["received_at_utc"] == "2030-01-02T13:00:00+00:00"


def test_sec_asof_rejects_acceptance_after_decision():
    with pytest.raises(ValueError):
        sec(as_of="2030-01-02T22:00:00Z")


def test_unsupported_source_rejected():
    with pytest.raises(ValueError):
        import_snapshot(encode(option_payload()), source="alpaca-opra", expected=OPTION)

@pytest.mark.parametrize('as_of', [None, '2031-01-01T00:00:00Z'])
def test_receipt_cannot_precede_quote_event(as_of):
    with pytest.raises(ValueError, match='receipt precedes event'):
        load(received_at='2029-01-01T00:00:00Z', as_of=as_of)


@pytest.mark.parametrize('bad', [None, [], 'oops'])
def test_sec_nested_container_rejected(bad):
    p = sec_payload()
    p['filings'] = bad
    with pytest.raises(ValueError):
        sec(p)
    p = sec_payload()
    p['filings']['recent'] = bad
    with pytest.raises(ValueError):
        sec(p)


@pytest.mark.parametrize('bad', [None, {}, [], '', '   '])
def test_sec_form_requires_string(bad):
    p = sec_payload()
    p['filings']['recent']['form'][1] = bad
    with pytest.raises(ValueError, match='form'):
        sec(p)
