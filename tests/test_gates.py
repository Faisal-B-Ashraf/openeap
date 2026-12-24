import pytest

from openeap.gates import GateReport, SignoffLog, Status, range_check
from openeap.eap.provenance import untraced_numbers


def test_range_check_bands():
    lim = {"fail_below": 1, "warn_below": 2, "warn_above": 4, "fail_above": 5}
    r = GateReport("t")
    assert range_check(r, "a", 0.5, lim, "x").status == Status.FAIL
    assert range_check(r, "b", 1.5, lim, "x").status == Status.WARN
    assert range_check(r, "c", 3, lim, "x").status == Status.PASS
    assert range_check(r, "d", 4.5, lim, "x").status == Status.WARN
    assert range_check(r, "e", 6, lim, "x").status == Status.FAIL


def test_outside_an_agencys_guide_asks_for_a_reason_and_does_not_block_for_good():
    lim = {"guide_below": 1, "warn_below": 2, "warn_above": 4, "guide_above": 5, "guide": "FERC's range"}
    r = GateReport("t")
    out = [range_check(r, str(v), v, lim, "x") for v in (0.5, 1.5, 3, 6)]
    assert [c.status for c in out] == [Status.WARN, Status.WARN, Status.PASS, Status.WARN]
    assert "below FERC's range (>= 1)" in out[0].message and "reason" in out[0].message and "reason" not in out[1].message and "above FERC's range" in out[3].message


def test_gate_opens_only_with_signoffs(tmp_path):
    log = SignoffLog(tmp_path / "s.yaml")
    r = GateReport("t")
    r.add("w", "t", Status.WARN, "warn", value=1.0)
    r.add("s", "t", Status.SIGNOFF, "judgment", value="High")
    assert not r.is_open(log)
    log.record("w", "approve", "A. Engineer, PE", value=1.0)
    assert not r.is_open(log)
    log.record("s", "approve", "A. Engineer, PE", value="High")
    assert r.is_open(SignoffLog(tmp_path / "s.yaml"))  # persisted


def test_signoff_goes_stale_when_value_changes(tmp_path):
    log = SignoffLog(tmp_path / "s.yaml")
    log.record("w", "approve", "PE", value=2.0)
    assert log.approved("w", 2.0)
    assert not log.approved("w", 2.5)


def test_reject_overrides_earlier_approve(tmp_path):
    log = SignoffLog(tmp_path / "s.yaml")
    log.record("w", "approve", "PE")
    log.record("w", "reject", "PE")
    assert not log.approved("w")


def test_signoff_requires_name(tmp_path):
    with pytest.raises(ValueError):
        SignoffLog(tmp_path / "s.yaml").record("w", "approve", "  ")


def test_fail_cannot_be_signed_open(tmp_path):
    log = SignoffLog(tmp_path / "s.yaml")
    r = GateReport("t")
    r.add("f", "t", Status.FAIL, "bad")
    log.record("f", "approve", "PE")
    assert not r.is_open(log)


def test_provenance():
    known = [170731.0, 0.85, 67.04, 2.04]
    assert untraced_numbers("Peak outflow about 170,700 cfs, breach forms in 0.85 hours.", known) == []
    assert untraced_numbers("Pool reaches 67.0 ft, 2.04 ft over the crest.", known) == []
    assert untraced_numbers("Call 301-555-0100. See Section 4 and Level 3. FEMA P-64 (2013).", known) == []
    assert untraced_numbers("Peak outflow is 250,000 cfs.", known) == ["250,000"]
    assert untraced_numbers("Depth 12.5 ft", known) == ["12.5"]
