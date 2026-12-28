import json
from types import SimpleNamespace

import pytest

from openeap.eap import words
from openeap.eap.provenance import untraced_numbers
from openeap.gates import Check, GateReport, SignoffLog, Status, range_check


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


def test_an_approved_level_goes_stale_when_it_changes_by_an_inch(tmp_path):
    """A thousandth of a height above the sea is several feet at a dam in the mountains."""
    log = SignoffLog(tmp_path / "s.yaml")
    log.record("research.auto.datum_offset_ft", "approve", "PE", value=5280.0)
    log.record("research.auto.dam.normal_pool_elev_ft", "approve", "PE", value=5312.5)
    log.record("breach.sunny_day.peak", "approve", "PE", value=5280)
    assert log.approved("research.auto.datum_offset_ft", 5280.04) and not log.approved("research.auto.datum_offset_ft", 5284.0)
    assert not log.approved("research.auto.dam.normal_pool_elev_ft", 5312.4)
    assert log.approved("breach.sunny_day.peak", 5284)  # a flow, from one computer to the next


def test_an_approval_holds_for_every_number_that_it_names(tmp_path):
    """The breach of Lake Needwood had been approved by its width and its time alone. Both stay as they are when the reservoir stands higher, and the flood is four times as large."""
    was = {"breach after": "Froehlich (2008)", "average width (ft)": 80.1, "failure elevation (ft)": 11.54, "peak (cfs)": 4611}
    SignoffLog(tmp_path / "s.yaml").record("breach.sunny_day.selection", "approve", "Jane Doe, PE", value=was)
    log = SignoffLog(tmp_path / "s.yaml")
    now = lambda **new: Check("breach.sunny_day.selection", "breach", Status.SIGNOFF, "Approve the breach.", value={**was, **{f"{k} (cfs)" if k == "peak" else f"{k} elevation (ft)": v for k, v in new.items()}})  # noqa: E731
    assert all(log.approved(c.id, c.value) and log.lapsed(c) == "" for c in (now(), now(peak=4614), now(failure=11.57)))  # a flow from one computer to the next, a level by less than an inch
    more = now(peak=19275, failure=28.63)
    assert not log.approved(more.id, more.value) and not log.approved(more.id, {k: v for k, v in was.items() if "peak" not in k})
    day = log.records[0]["at"][:10]
    assert log.lapsed(more) == (f"Approved by Jane Doe, PE, {day}. Since then the failure elevation (ft) went from 11.54 to 28.63 and the peak (cfs) went from 4,611 to 19,275, so it needs a new look.")
    log.record(more.id, "approve", "Jane Doe, PE", value="froehlich_2008:80.1:0.243")  # as the versions up to 0.12.1 wrote it
    assert log.lapsed(more).endswith("Since then the value went from froehlich_2008:80.1:0.243 to breach after Froehlich (2008), average width (ft) 80.1, failure elevation (ft) 28.63, peak (cfs) 19,275, so it needs a new look.")


def test_what_has_no_value_is_approved_by_its_words(tmp_path):
    log, r = SignoffLog(tmp_path / "s.yaml"), GateReport("eap")
    a, b = (g.add("eap.map_problem_1", "eap", Status.WARN, text) for g, text in ((r, "The aerial photos did not come."), (GateReport("eap"), "The streets did not come.")))  # b: the same line after the next run
    assert r.add("eap.last_draft", "eap", Status.INFO, "Word has the draft open.").value is None
    log.record(a.id, "approve", "PE", value=a.value)
    assert log.approved(a.id, a.value) and not log.approved(b.id, b.value) and log.lapsed(b).endswith("Since then what it says has changed, so it needs a new look.")
    log.record(a.id, "approve", "PE")  # an older OpenEAP had no value for it, and `openeap signoff` did not write one down
    assert not log.approved(a.id, a.value) and log.lapsed(a).endswith("The record does not say for which value, so it needs a new look.")
    (tmp_path / "s.yaml").write_text("- {check_id: eap.map_problem_1, decision: approve, engineer: Jane Doe}\n")
    assert SignoffLog(tmp_path / "s.yaml").approved(a.id, a.value)  # somebody wrote it by hand, for whatever it says


def test_the_draft_does_not_name_an_engineer_for_what_has_changed_since(tmp_path):
    log, r = SignoffLog(tmp_path / "s.yaml"), GateReport("breach")
    for cid, status, value in (("a", Status.SIGNOFF, 1000.0), ("b", Status.SIGNOFF, 2000.0), ("c", Status.WARN, 3000.0), ("d", Status.WARN, 4000.0), ("e", Status.FAIL, 5000.0), ("f", Status.SIGNOFF, 6000.0)):
        r.add(cid, "breach", status, f"Look at {cid}.", value=value)
        if cid != "d":
            log.record(cid, "reject" if cid == "f" else "approve", "Jane Doe, PE", value=value - 500.0 * (cid == "b"))
    log.records[0].pop("at"), log.records[2].pop("engineer")  # written by hand
    day = log.records[1]["at"][:10]
    _, _, (_, _, ask), _, (_, _, found), *_ = words.checked(SimpleNamespace(reports={"breach": r}, signoffs=log))
    assert ask == [["Look at a", "approved by Jane Doe, PE"], ["Look at b", f"open (approved by Jane Doe, PE, {day}, but it has changed since)"], ["Look at f", f"rejected by Jane Doe, PE, {day}"]]
    assert found == [["Breach", "Look at c", f"approved by somebody, {day}"], ["Breach", "Look at d", "open"], ["Breach", "Look at e", "has to be mended"]]


@pytest.mark.parametrize("said, line", [
    ("The SDF (PMF) overtops the dam by 3.21 ft. Expected for an existing dam.", "The SDF (PMF) overtops the dam by 3.21 ft"),
    ("The dam is 0.4 mi above St. Mary Rd. at U.S. 21. Look at it.", "The dam is 0.4 mi above St. Mary Rd. at U.S. 21"),
    ("Something across the valley stops the flood (design flood): Mile 0.85, where 21,900 cfs come and 8,520 pass", "Something across the valley stops the flood (design flood)"),
    ("Design storm: PMP 40.3 in", "Design storm: PMP 40.3 in"),
    ("The dam's stream joins the Iowa River at RM 1. It adds no flow.", "The dam's stream joins the Iowa River at RM 1"),
    ("Confirm the depth", "Confirm the depth"),
    ("Two\nlines. And more", "Two lines"),
    ("9 road or railroad banks across the valley in the model: " + "Mill Rd (mile 1.09) blocked; " * 9, "9 road or railroad banks across the valley in the model"),
    ("No stage-storage table; using a fit through the normal pool (29.8 ft, 185 ac-ft) and the top of the dam (41 ft, 385 ac-ft); implied surface area at normal pool 14 acres vs 16 acres",
     "No stage-storage table; using a fit through the normal pool (29.8 ft, 185 ac-ft) and the top of the dam (41 ft, 385 ac-ft)"),
    ("Stage-storage table (elevation vs storage): 19 levels, up to 6,837 acre-feet at 85.3 ft was filled in from official data (USGS 3DEP lidar (bare earth) above the lake; below the lake: the 1,703 acre-feet on record). Confirm it.",
     "Stage-storage table (elevation vs storage): 19 levels, up to 6,837 acre-feet at 85.3 ft was filled in from official data"),
    ("Flow length well under the relation for the basin's size (l = 209 A^0.6, eq. 15-5), so the lag is short. Check it.", "Flow length well under the relation for the basin's size (l = 209 A^0.6, eq. 15-5), so the lag is short"),
])
def test_the_first_line_of_a_message_is_its_first_sentence(said, line):
    r = GateReport("t")
    assert r.add("c", "t", Status.WARN, said).headline == line


def test_a_first_sentence_that_is_too_long_is_cut_at_a_word():
    line = GateReport("t").add("c", "t", Status.WARN, "word " * 60).headline
    assert len(line) <= 152 and line.endswith("word …")


def test_the_command_signs_the_value_of_the_last_run_and_only_what_there_is(tmp_path):
    """Without a value an approval held for ever, and one for a misspelled check did nothing without a word."""
    from click.testing import CliRunner

    from openeap.cli import main
    from test_research import make_project

    make_project(tmp_path)
    does = lambda *a: CliRunner().invoke(main, ["signoff", str(tmp_path / "project.yaml"), *a, "--engineer", "Jane Doe, PE"])  # noqa: E731
    r = does("research.crest_low_point")
    assert r.exit_code and "no gate report" in r.output and "openeap run" in r.output and not (tmp_path / "signoffs.yaml").exists()
    rep = GateReport("research")
    rep.add("research.crest_low_point", "research", Status.WARN, "The crest has a low spot.", value=2.0)
    rep.add("research.provenance", "research", Status.FAIL, "A fact has no link.")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "gate_report.json").write_text(json.dumps({"research": rep.as_dict()}))
    r = does("research.crest_low_pint")
    assert r.exit_code and "Did you mean research.crest_low_point?" in r.output
    r = does("research.provenance")
    assert r.exit_code and "has to be mended" in r.output and "A fact has no link." in r.output and not (tmp_path / "signoffs.yaml").exists()
    assert does("research.crest_low_point").exit_code == 0
    log = SignoffLog(tmp_path / "signoffs.yaml")
    assert log.approved("research.crest_low_point", 2.0) and not log.approved("research.crest_low_point", 3.0)
    assert does("research.crest_low_point", "--value", "3").exit_code == 0 and SignoffLog(tmp_path / "signoffs.yaml").approved("research.crest_low_point", 3.0)


def test_two_lines_of_one_name_are_approved_one_by_one(tmp_path):
    """Two contacts in one role, or two typed values that look wrong: the approval of the one took back that of the other, and the stage never opened."""
    r, log = GateReport("eap"), SignoffLog(tmp_path / "s.yaml")
    a, b, c = (r.add("eap.contact.Neighbor", "eap", Status.WARN, f"Contact 'Neighbor' uses a placeholder number (555-010{i}).", value=f"555-010{i}") for i in range(3))
    assert [x.id for x in r.checks] == ["eap.contact.Neighbor", "eap.contact.Neighbor.2", "eap.contact.Neighbor.3"] and r.checks == [a, b, c]
    for x, left in ((b, [a, c]), (a, [c]), (c, [])):
        log.record(x.id, "approve", "Jane Doe, PE", value=x.value)
        assert r.blocking(log) == left
    assert r.is_open(log)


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
