import pytest

from qcore.splits import Splits, TestPeriodLocked, guard


def test_forward_field_optional_and_locked(tmp_path, monkeypatch):
    s = Splits.from_dict({"development": ["2001-01", "2012-12"], "validation": ["2013-01", "2017-12"],
                          "test": ["2018-01", "2024-12"], "recent": ["2025-01", "2026-10"],
                          "forward": ["2026-11", None]})
    assert s.forward == ("2026-11", None)
    monkeypatch.delenv("PREREG_HASH", raising=False)
    with pytest.raises(TestPeriodLocked):
        guard("forward", tmp_path / "missing.md")
    assert Splits.from_dict({"development": ["2001-01", "2012-12"], "validation": ["2013-01", "2017-12"],
                             "test": ["2018-01", "2024-12"], "recent": ["2025-01", None]}).forward is None
