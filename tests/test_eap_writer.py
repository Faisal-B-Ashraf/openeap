"""The EAP writer in OpenEAP: what goes into the plan, what stays out, and that nothing changes without it. No model runs here."""
import json
from pathlib import Path

import pytest

from openeap.eap import writer
from openeap.eap.build import build_eap
from openeap.eap.writer import checks, facts
from openeap.gates import GateReport
from openeap.pipeline import Run, run_stages
from openeap.project import Project

NEEDWOOD = Path(__file__).resolve().parents[1] / "examples" / "lake_needwood" / "project.yaml"


def text(s) -> str:
    """A text that passes, made of the sheet."""
    f, dam = s.facts, s.facts["Dam"]
    places = [x.split(" (")[0] for x in f.get("Places below the dam, by river mile", "").split("; ")]
    more = f" The maps show {f['More places on the maps']} more places." if "More places on the maps" in f else ""
    if s.task == "purpose":
        return f"This plan is for {dam}. It helps to find an emergency early and to call the authorities."
    if s.task == "project":
        return f"{dam} is a dam in {f['Place']}.\n\nBelow it lie {', '.join(places)}.{more}"
    if s.task == "downstream":
        return f"A failure of {dam} on a day without a storm floods {', '.join(places)}.{more} It arrives after [TIME UNTIL THE FLOOD ARRIVES]. The maps show the area at risk."
    if s.task == "message":
        ask = "Please warn people and decide on evacuation now." if s.level == 3 else "Please make ready to warn people."
        return f"This is the owner of {dam}. We are at Emergency Level {s.level}. We see [WHAT IS SEEN AT THE DAM]. {ask} Call me back at [PHONE NUMBER]."
    last = "Write down the times and what is seen." if s.level == 3 else f"Raise the level: {f['What raises the level']}."
    way = "Open the outlet slowly." if "Way to lower the lake" in f else "Watch from a safe place."
    return f"1. Call the contacts on the notification flowchart for Level {s.level}.\n2. Keep people away.\n3. {way}\n4. Take photographs.\n5. {last}"


@pytest.fixture(scope="module")
def dam(tmp_path_factory):
    r = Run(Project.load(NEEDWOOD), tmp_path_factory.mktemp("writer"), offline=True)
    run_stages(r, ["research", "intake", "hydrology", "breach", "hydraulics"])
    r.cache["maps"] = {"problems": [], "sheets": [], "is_screening": True}
    return r


@pytest.fixture
def run(dam):
    (dam.outdir / writer.FILE).unlink(missing_ok=True)
    before = dam.project.model_copy(deep=True)
    yield dam
    dam.project = before


def plan(r, narrative=None):
    rep = GateReport("eap")
    build_eap(r, rep, narrative or {})
    return (r.outdir / "EAP_draft.md").read_text(encoding="utf-8"), next((c for c in rep.checks if c.id == "eap.writer"), None)


def test_nothing_changes_without_the_writer(run):
    md, said = plan(run)
    assert said is None and "problem by problem" not in md and "EAP writer" not in md


def test_all_texts_stand_in_the_plan_and_the_tables_stay(run):
    bare, _ = plan(run)
    assert writer.write(run, ask=lambda s, turn: text(s)) == []
    md, said = plan(run)
    n = len(facts.EARTH) + 5
    assert said.message.startswith(f"{n} of {n} texts") and "Not in the plan" not in said.message
    assert "It helps to find an emergency early" in md and "FEMA P-64, Federal Guidelines" in md
    assert "### What a failure would do downstream" in md and "What to say and what to do, problem by problem" in md
    assert "First call at Level 3, to 911" in md and "| 1 | Call the contacts on the notification flowchart for Level 2. |  |" in md
    rows = [x for x in bare.splitlines() if x.startswith("|") and "eap." not in x]
    assert [x for x in rows if x not in md] == []  # every table of the plan is still there


def test_a_text_with_a_finding_is_tried_again_and_then_stays_out(run):
    asked = []

    def ask(s, turn):
        asked.append((s.task, s.level, turn))
        return text(s) + (" The flood is 77.7 feet deep." if s.task == "downstream" or s.task == "purpose" and turn == 0 else "")

    out = writer.write(run, ask=ask)
    assert [x for x, _ in out] == ["What a failure would do downstream"] and "77.7" in out[0][1]
    assert sum(t == "purpose" for t, _, _ in asked) == 2 and sum(t == "downstream" for t, _, _ in asked) == writer.TRIES
    md, said = plan(run)
    assert "77.7" not in md and "What a failure would do downstream" in said.message.split("Not in the plan")[1]


def test_kept_texts_are_not_asked_for_again_and_go_when_their_facts_change(run):
    writer.write(run, ask=lambda s, turn: text(s))
    writer.write(run, ask=lambda s, turn: pytest.fail("asked again"))
    run.project.dam.name = "Another Dam"
    md, said = plan(run)
    assert said.message.startswith("0 of ") and "problem by problem" not in md and "It helps to find an emergency early" not in md


def test_a_kept_text_that_somebody_changed_is_checked_again(run):
    writer.write(run, ask=lambda s, turn: text(s))
    f = run.outdir / writer.FILE
    d = json.loads(f.read_text(encoding="utf-8"))
    k = next(k for k, v in d["texts"].items() if v["what"] == "First call at Level 3")
    d["texts"][k]["text"] = d["texts"][k]["text"].replace("Level 3", "Level 2")
    f.write_text(json.dumps(d), encoding="utf-8")
    md, said = plan(run)
    assert "First call at Level 3" in said.message.split("Not in the plan")[1] and "First call at Level 3, to 911" not in md
    f.write_text("{ broken", encoding="utf-8")
    assert plan(run)[1] is None


def test_hec_ras_flows_count_and_a_quick_estimate_says_so(run, monkeypatch):
    places = [v["value"] for k, v in run.record.values.items() if k.startswith("ras.structure.") and k.endswith(".sunny_day")]
    for deep in (3.0, 0.4):
        for v in places:
            monkeypatch.setitem(v, "max_depth_ft", deep)
        writer.write(run, ask=lambda s, turn: text(s))
        md, _ = plan(run)
        assert places and "[TIME UNTIL" not in md and "Section 7 gives the time and the depth" in md and "quick estimates" not in md
        assert ("less than 1 ft of water" in md) == (deep < 1)
    monkeypatch.setattr(writer.words, "peaks_at_dam", lambda R: {})
    writer.write(run, ask=lambda s, turn: text(s))
    md, _ = plan(run)
    assert "[TIME UNTIL" in md and "The flows are quick estimates" in md
    monkeypatch.setattr(writer.words, "peaks_at_dam", lambda R: {"sunny_day": 43210.0})
    s = next(s for s in writer._sheets(run) if s.task == "downstream")
    assert "43,210" in s.facts["Failure on a day without a storm"]


def test_a_flow_belongs_to_a_failure(run, monkeypatch):
    monkeypatch.setattr(writer.words, "peaks_at_dam", lambda R: {})
    assert "The flow is that of a failure on a day without a storm. The flows are quick" in writer._with_hec_ras(run, "It releases 5,000 cubic feet per second.")
    assert "The flow is that" not in writer._with_hec_ras(run, "Without a storm it releases 5,000 cubic feet per second.")


def test_somebody_elses_text_goes_first(run):
    writer.write(run, ask=lambda s, turn: text(s))
    md, _ = plan(run, {"purpose": "A purpose that Claude wrote."})
    assert "A purpose that Claude wrote." in md and "It helps to find an emergency early" not in md


def test_the_words_the_model_reads_are_the_ones_it_was_trained_on(run):
    s = writer._sheets(run)[0]
    t = writer._asked(s)
    assert t.startswith("<|im_start|>system\nYou write one text") and t.endswith("Task: " + writer.tasks.TASKS["purpose"] + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_every_problem_of_both_kinds_of_dam_has_its_sheet(run):
    run.project.dam.dam_type = "gravity"
    n = [s for s in writer._sheets(run) if s.task == "actions"]
    assert len(n) == len(facts.problems(run.project)) and [s.level for s in n] == sorted((s.level for s in n), reverse=True)
    assert all(not checks.check(text(s), s) for s in n)


def test_only_a_model_file_goes_to_ollama(tmp_path):
    f = tmp_path / "x.gguf"
    f.write_bytes(b"no model")
    with pytest.raises(RuntimeError, match="not a model file"):
        writer.install(f)


def test_a_dam_with_many_places_keeps_its_description(run):
    """The number of places that are only on the maps stands in no record, and two good texts stayed out of the first plan of a dam in Connecticut."""
    one = run.project.downstream[0]
    run.project.downstream = [one.model_copy(update={"name": f"Oak {chr(65 + i)} Road", "river_mile": 0.1 * i + 0.2}) for i in range(45)]
    assert writer.write(run, ask=lambda s, turn: text(s)) == []
    md, said = plan(run)
    assert "37 more places" in md and "Not in the plan" not in said.message
