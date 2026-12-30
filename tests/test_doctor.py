"""The troubleshooter: what the user typed, what the checks say about a finished run, the ways out, and the record of what was done."""

import json
import re
import sys
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

sys.path.insert(0, str(Path(__file__).parent))
from test_hec_models import PROG, dam, fake, researched  # noqa: F401 - the fixtures

from openeap.cli import main
from openeap.expert import cards, context, doctor, entries, fixes
from openeap.expert.finding import Finding
from openeap.gates import Status
from openeap.guide import assistant
from openeap.hec import kept_runs, programs, ras_model, ras_scene, session
from openeap.pipeline import stage_hydraulics


def change(dam, program, **values):  # noqa: F811
    session.edit(dam.path, dam.hms_run(dam()), program, {k.replace("__", "."): v for k, v in values.items()})
    return dam.hms_run(dam())


def cut(dam, hours):  # noqa: F811
    """The storm model's results as they are when its run ends after so many hours."""
    from openeap.hec import hms_model

    run = change(dam, "hms", duration_hr=hours)
    f = hms_model.folder(run) / "results.json"
    d = {k: {"hr": [t for t in v["hr"] if t <= hours], "values": v["values"][: sum(t <= hours for t in v["hr"])]} for k, v in json.loads(f.read_text()).items()}
    f.write_text(json.dumps(d))
    run = dam()
    session.prepare(run)
    return run


def ran(dam):  # noqa: F811
    run = dam.hms_run(dam())
    ras_model.run_model(run, lambda s: None, PROG, http=object())
    return dam.hms_run(dam())


@pytest.mark.parametrize("program,key,value,id,words", [
    ("hms", "hydrology.lag_hr", 90, "entry_units", "in minutes"),
    ("hms", "dam.drainage_area_sqmi", 3200, "entry_units", "in acres"),
    ("ras", "sunny_day_formation_hr", 0.02, "entry_far", "only"),
    ("ras", "sdf_trigger_ft", 340, "entry_datum", "NAVD88"),
    ("ras", "manning_n", 0.8, "entry_units", "decimal point"),
])
def test_a_slip_on_the_lists_is_asked_about_before_anything_runs(dam, program, key, value, id, words):  # noqa: F811
    run = dam.hms_run(dam())
    v = session.sheet(run, program).var(key)
    if v.high is not None and value > v.high:
        pytest.skip(f"the list refuses {value} itself")
    run = change(dam, program, **{key.replace(".", "__"): value})
    f = next(f for f in doctor.entered(run) if f.about == key)
    assert f.id == id and words in f.says
    assert {program: {key: None}} in [o.changes for o in f.question.options] and not f.question.options[-1].changes


def test_what_was_typed_into_the_project_file_and_is_used_nowhere_is_asked_about(dam):  # noqa: F811
    """A value that its line can't take fell back to OpenEAP's without a word, and a misspelled name was passed over."""
    run = change(dam, "ras", manning_n=0.07)
    file = Path(run.project.root) / "project.yaml"
    data = yaml.safe_load(file.read_text())
    data["models"]["ras"] = {"step_s": "fast", "sunny_day_formation_hr": "half an hour", "manning": 0.05, "road_gone_way": "open", "sunny_day_cell": 60}
    file.write_text(yaml.safe_dump(data))
    run = dam()
    session.prepare(run)
    found = {f.about: f for f in doctor.entered(run)}
    assert found["step_s"].id == "entry_refused" and "'fast'" in found["step_s"].says and "choose one of" in found["step_s"].says
    assert "'half an hour' is not a number" in found["sunny_day_formation_hr"].says and "and not yours" in found["sunny_day_formation_hr"].says
    assert found["manning"].id == found["sunny_day_cell"].id == "entry_unknown" and "nearest one is manning_n" in found["manning"].says and "road_gone_way" not in found
    said, again = cards.answer(file, run, found["manning"], found["manning"].question.options[0], "")
    now = yaml.safe_load(file.read_text())["models"]["ras"]
    assert now["manning_n"] == 0.05 and "manning" not in now
    cards.answer(file, run, found["step_s"], found["step_s"].question.options[0], "")
    assert not {"step_s", "manning"} & set(yaml.safe_load(file.read_text())["models"]["ras"])

    from click.testing import CliRunner
    from openeap.cli import main

    r = CliRunner().invoke(main, ["models", str(file), "--offline", "--list", "ras"])
    assert r.exit_code == 0 and "Terrain margin" not in r.output.split("sunny_day_cell")[-1] and "'half an hour' is not a number" in " ".join(r.output.split())


def test_a_value_of_the_other_kind_of_model_is_no_misspelling(dam):  # noqa: F811
    lists = {}
    for method in ("1d", "2d"):
        run = change(dam, "ras", method=method)
        lists[method] = session.sheet(run, "ras")
    for one, other in (("1d", "2d"), ("2d", "1d")):
        s = lists[one]
        s._own.update({v.key: v.value for v in lists[other].vars if v.kind != "note" and not v.is_input and v.key not in s.values()})
        assert len(s.astray) > 4 and not [f.says for f in entries._astray(s)]


def test_what_hec_ras_says_of_a_finished_run_is_read_from_its_log(dam, fake, monkeypatch):  # noqa: F811
    """A culvert under the ground of its cell: where, how deep, and in which cell stand only in the log."""
    import h5py
    import numpy as np

    from openeap.expert.case import read_ras
    from openeap.hec.ras_files import AREA
    from openeap.hec.ras_read import LOG

    run = ran(dam)
    hdf = Path(ras_model.last(run)["project"]).with_suffix(".p02.hdf")
    with h5py.File(hdf, "r+") as f:
        at = f[f"Geometry/2D Flow Areas/{AREA}/Cells Center Coordinate"][7]
        f[LOG] = np.array([f"The SA 2D Connection at  2 Mill Rd  {AREA}\r\nhas a culvert lower than the cell it is connected to.\r\n  Group #1    Elev US:   56.15  Cell            7  cell elev:    58.91\r\n\r\n".encode()])
    c = read_ras(hdf)
    assert not [x for x in c.gaps if x.startswith("quality")] and c.mesh["buried"][0]["at"] == pytest.approx(at, abs=0.06) and "raised" not in c.mesh
    f = next(f for f in doctor.look(run) if f.id == "opening_in_ground")
    assert f.runs == ["sdf"] and "2.8 ft under the lowest ground" in f.says and f.problem.fix


def test_a_v_shaped_breach_is_a_breach(dam, fake):  # noqa: F811
    change(dam, "ras", sunny_day_bottom_width_ft=0, sunny_day_side_slope=0.9)
    run = ran(dam)
    found = {(f.run, f.id) for f in doctor.look(run)}
    assert not {("sunny_day", x) for x in ("breach_never", "breach_negative", "breach_uneven")} & found


def test_the_users_own_number_is_offered_in_the_right_units(dam):  # noqa: F811
    run = change(dam, "hms", hydrology__lag_hr=100)
    lag = float(session.sheet(run, "hms").var("hydrology.lag_hr").suggested)
    run = change(dam, "hms", hydrology__lag_hr=round(lag * 60 * 1.02, 1))  # his own value, in minutes
    f = next(f for f in doctor.entered(run) if f.about == "hydrology.lag_hr")
    first, second, keep = f.question.options
    assert first.changes["hms"]["hydrology.lag_hr"] == pytest.approx(1.02 * lag, rel=0.01) and "minutes" in first.means and second.changes["hms"]["hydrology.lag_hr"] is None
    said, need = cards.answer(dam.path, run, f, first)
    assert need == "all" and yaml.safe_load(dam.path.read_text())["hydrology"]["lag_hr"] == pytest.approx(1.02 * lag, rel=0.01)
    assert not doctor.entered(dam.hms_run(dam()))


def test_two_values_that_are_fine_one_by_one_are_asked_about_before_the_run(dam):  # noqa: F811
    """A V-shaped hole: in the 2D program the flood came at once, and a 1D model in Nebraska went unstable without a reason."""
    run = change(dam, "ras", sunny_day_mode="piping", sunny_day_bottom_width_ft=0, sunny_day_side_slope=2)
    f, = (f for f in doctor.entered(run) if f.id == "breach_no_bottom")
    assert f.run == "sunny_day" and f.severity == "check" and "0.0 ft wide at its bottom" in f.says
    first, second = (x.changes["ras"] for x in f.fixes)
    assert first == {"sunny_day_bottom_width_ft": None, "sunny_day_side_slope": None} and second["sunny_day_bottom_width_ft"] > 20 and second["sunny_day_side_slope"] < 2
    run = change(dam, "ras", sunny_day_mode="overtopping")  # there the side slopes count from the start
    assert "breach_no_bottom" not in {f.id for f in doctor.entered(run)}
    run = change(dam, "ras", courant_min=0.8)
    f, = (f for f in doctor.entered(run) if f.id == "courant_pair")
    assert f.fixes[0].changes == {"ras": {"courant_min": 0.4}}


def test_a_change_within_reason_is_not_questioned(dam):  # noqa: F811
    run = change(dam, "ras", sdf_bottom_width_ft=60, manning_n=0.1, cell_ft=100, step_s=1)
    assert [f.about for f in doctor.entered(run) if f.about != "sdf_bottom_width_ft"] == []


def test_a_finished_run_with_a_wrong_breach_closes_the_gate_until_it_is_answered(dam, fake):  # noqa: F811
    assert not [f for f in doctor.look(ran(dam)) if f.severity in ("stops", "wrong")]  # as OpenEAP suggests it
    change(dam, "ras", sunny_day_formation_hr=0.02)
    run = ran(dam)
    found = doctor.look(run)
    f = next(f for f in found if f.id == "breach_fast")
    assert f.severity == "wrong" and f.runs == ["sunny_day"] and "sudden breach" in f.says
    assert f.question.options[0].changes == {"ras": {"sunny_day_formation_hr": None}} and "You changed this value" in f.question.options[0].means
    gate = {c.id: c for c in stage_hydraulics(run).checks}
    assert gate["expert.breach_fast"].status == Status.FAIL and "What you can do" in gate["expert.breach_fast"].message
    # the user knows better: it stays on record with the reason, and an engineer signs it
    with pytest.raises(ValueError, match="why it is right"):
        cards.answer(dam.path, run, f, f.question.options[-1], " ")
    said, need = cards.answer(dam.path, run, f, f.question.options[-1], "The core is a thin wall that tips over")
    assert need == "" and "thin wall" in said[0]
    run = dam.hms_run(dam())
    c = next(c for c in stage_hydraulics(run).checks if c.id == "expert.breach_fast")
    assert c.status == Status.SIGNOFF and "thin wall" in c.message
    assert [r["did"] for r in doctor.log(run)] == ["kept"] and "thin wall" in (doctor.folder(run) / doctor.LOG_TEXT).read_text()
    assert doctor.blocks(run)[1][2][0][1:] == [f.title, "Kept as it is", "Reason given: The core is a thin wall that tips over", "the user"]


def test_what_the_gate_already_says_is_not_said_twice(dam, fake, monkeypatch):  # noqa: F811
    from openeap import pipeline

    run = ran(dam)
    short = Finding("river_too_short", "check", "The failure still adds 9 ft there.", confidence=0.9, runs=["sdf"])
    monkeypatch.setattr(doctor, "state", lambda run: {"state": "looked", "runs": 3, "checks": 60, "findings": [short]})
    for status, said in ((Status.WARN, False), (Status.PASS, True)):
        monkeypatch.setattr(pipeline, "_model_end", lambda rep, *a, status=status: rep.add("hydraulics.model_end", "hydraulics", status, "At the last cross section ..."))
        assert ("expert.river_too_short" in {c.id for c in stage_hydraulics(run).checks}) == said


@pytest.mark.parametrize("severity, line", [("check", None), ("wrong", Status.FAIL)])
def test_what_is_wrong_closes_the_gate_even_where_the_gate_warns_of_it_already(dam, fake, monkeypatch, severity, line):  # noqa: F811
    from openeap import pipeline

    run = ran(dam)
    left = Finding("not_converged", severity, "In 89% of its steps HEC-RAS went on.", confidence=0.9, runs=["sdf"])
    monkeypatch.setattr(doctor, "state", lambda run: {"state": "looked", "runs": 3, "checks": 60, "findings": [left]})
    monkeypatch.setattr(pipeline, "_steps_left", lambda rep, *a: rep.add("hydraulics.ws_error", "hydraulics", Status.WARN, "In 89% of its steps ..."))
    assert next((c.status for c in stage_hydraulics(run).checks if c.id == "expert.not_converged"), None) == line


def test_the_peak_at_the_dam_is_worked_out_a_second_time_without_hec_ras(dam, fake, monkeypatch):  # noqa: F811
    import numpy as np

    from openeap.expert.case import Case

    # a dam in Arkansas: 66 acre-feet, a breach of 9 minutes. HEC-RAS 6.6 had 11,712 cfs in 2D.
    c = Case(kind="2d", t=np.linspace(0, 1, 61))
    c.series.update(pool=np.full(61, 584.6), dam_flow=np.r_[0.0, np.full(60, 11712.0)])
    c.reservoir["curve"] = [[552.6, 0.0], [565, 0.1], [570, 0.2], [575, 1.5], [578, 5.8], [580, 12.9], [582, 27.1], [583.5, 45.8], [584.6, 66.0], [590, 341.6]]
    c.dam.update(breach=True, bottom_width_ft=14.6, bottom_ft=552.6, left_slope=0.7, right_slope=0.7, breach_hr=0.0, crest=[[0.0, 586.6], [400.0, 586.6]],
                 set={"hours": 0.15, "piping": True, "piping_ft": 568.55, "weir_coef": 2.6})
    x = doctor.again("sunny_day", c)
    assert x["hec_ras_cfs"] == 11712 and x["alone_cfs"] == pytest.approx(11712, rel=0.02) and x["alone_hr"] == pytest.approx(0.15, abs=0.01)
    c.dam["breach"] = False
    assert doctor.again("sdf_no_breach", c) is None

    def line(**less):
        monkeypatch.setattr(doctor, "again", lambda sid, c: {"flood": sid, "hec_ras_cfs": round(10000 * less[sid]), "alone_cfs": 10000} if sid in less else None)
        run = ran(dam)
        doctor.look(run)
        return next(c for c in stage_hydraulics(run).checks if c.id == "hydraulics.peak_twice")

    f = line(sunny_day=1.0, sdf=0.98)
    assert f.status == Status.PASS and "sunny-day breach 10,000 cfs, HEC-RAS 10,000 (about the same)" in f.message and "design flood breach 10,000 cfs, HEC-RAS 9,800 (2% less)" in f.message
    assert "holds the flow through the breach back" not in f.message and f.value == "2%"
    f = line(sunny_day=0.8)
    assert f.status == Status.INFO and "(20% less)" in f.message and "holds the flow through the breach back" in f.message


def test_the_way_out_is_taken_and_the_flood_before_and_after_is_kept(dam, fake, monkeypatch):  # noqa: F811
    change(dam, "ras", sunny_day_formation_hr=0.02, sdf_weir_coef=3.5)
    run = ran(dam)
    f = next(f for f in doctor.look(run) if f.id == "breach_fast")
    said, need = cards.answer(dam.path, run, f, f.question.options[0])
    assert need == "ras" and "back to" in said[0]
    assert "sunny_day_formation_hr" not in (yaml.safe_load(dam.path.read_text())["models"]["ras"])
    row, = doctor.log(run)
    assert row["who"] == "user" and row["changes"][0]["from"] == "0.02" and "after" not in row and row["before"]["sunny_day"] and row["built"] == ras_model.BUILT
    import fake_ras

    monkeypatch.setitem(fake_ras.PEAK, "sunny_day", 0.5 * fake_ras.PEAK["sunny_day"])  # a slower breach: half the peak
    run = ran(dam)
    doctor.ran(run)
    row, = doctor.log(run)
    table = doctor.compare(row["before"], row["after"])
    assert row["built_after"] == row["built"] and "OpenEAP itself" not in doctor.what_it_did(row)
    assert table[0]["peak_after_cfs"] == pytest.approx(0.5 * table[0]["peak_before_cfs"], rel=0.02) or any(t["flood"].startswith("Sunny") for t in table)
    text = (doctor.folder(run) / doctor.LOG_TEXT).read_text()
    assert "falls from" in text and "| Sunny-day breach |" in text
    # and the plan says so in its appendix
    from openeap.eap import build

    said = build.default_sections(run)["appendices"]
    k = said.index(("h3", "Appendix G: Changes made after a model run"))
    when, found, did, then, by = said[k + 2][2][0]
    assert found == f.title and "from 0.02 to" in did and "falls from" in then and by == "the user"


def test_the_terminal_lists_asks_and_changes(dam, fake):  # noqa: F811
    change(dam, "ras", sunny_day_formation_hr=0.02)
    ran(dam)
    go = lambda *a, **k: CliRunner().invoke(main, ["doctor", str(dam.path), "--offline", *a], **k)  # noqa: E731
    r = go("--list")
    assert r.exit_code == 0 and "The breach" in r.output and "HEC's page" in r.output, r.output
    d = json.loads(go("--json").output)
    assert d["state"] == "looked" and "breach_fast" in [f["id"] for f in d["findings"]]
    r = go("--fix", "nothing_like_it")
    assert r.exit_code and "not among what was found" in r.output
    r = go("--keep", "breach_fast=It is a thin core wall")
    assert r.exit_code == 0 and "Kept as it is" in r.output
    r = go("--fix", "breach_fast")
    assert r.exit_code == 0 and "back to" in r.output and "--run ras" in r.output
    assert not yaml.safe_load(dam.path.read_text()).get("decisions")  # the change replaces the decision to keep it


@pytest.fixture
def page(dam, monkeypatch):  # noqa: F811
    """The page with the HEC models, as a browser shows it."""
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    import openeap.project as P

    monkeypatch.setenv("OPENEAP_PROJECT", str(dam.path))
    monkeypatch.setenv("OPENEAP_OFFLINE", "1")

    def show():
        at = AppTest.from_file(str(Path(P.__file__).with_name("webui.py")), default_timeout=90)
        at.session_state["path"] = str(dam.path)
        at.run()
        at.sidebar.radio[0].set_value("2. HEC models").run()
        assert not at.exception, at.exception
        return at

    return show


def test_the_web_page_asks_about_a_slip_right_away(dam, page):  # noqa: F811
    dam.hms_run(dam())
    at = page()
    lag = next(t for t in at.text_input if t.label.startswith("Lag"))
    was = lag.value
    lag.set_value(f"{float(was) * 60:g}").run()
    assert not at.exception, at.exception
    ask = next(r for r in at.radio if "what you meant" in r.label)
    assert any("in minutes" in m.value for m in at.markdown)
    ask.set_value(0).run()
    next(b for b in at.button if b.label == "Change it").click().run()
    assert not at.exception, at.exception
    assert "lag_hr" not in (yaml.safe_load(dam.path.read_text()).get("hydrology") or {}) or float(yaml.safe_load(dam.path.read_text())["hydrology"]["lag_hr"]) == pytest.approx(float(was), rel=0.01)
    assert not [r for r in at.radio if "what you meant" in r.label]


def test_the_web_page_shows_what_is_wrong_with_a_finished_run_and_takes_the_answer(dam, fake, page, monkeypatch):  # noqa: F811
    page()  # the guided setup fills in what the project does not say yet
    change(dam, "ras", sunny_day_formation_hr=0.02)
    ran(dam)
    started = []
    monkeypatch.setattr(session, "start", lambda path, what, outdir=None, again=False, to_mile=None: started.append(what))
    at = page()
    assert any("needs your eye" in w.value or "need your eye" in w.value for w in at.warning), [w.value for w in at.warning]
    r = next(r for r in at.radio if r.key == "doc-breach_fast")
    assert r.value == 0
    next(b for b in at.button if b.key == "doc-go-breach_fast").click().run()
    assert not at.exception, at.exception
    assert started == ["ras"] and "sunny_day_formation_hr" not in yaml.safe_load(dam.path.read_text())["models"]["ras"]
    assert any("you. **" in m.value and "from 0.02 to" in m.value for m in at.markdown)  # what was changed stays on the page


def test_two_findings_of_one_kind_are_answered_one_by_one(dam, fake, page, monkeypatch):  # noqa: F811
    """Two dams on the stream that the flood overtops: the page broke, because Streamlit takes no two fields of one name, and in the terminal nobody could answer the first."""
    page()
    ran(dam)
    two = [Finding("dam_overtopped", "check", f"{name} is overtopped.", numbers={"has": x, "expected": 0.0}, about=key) for name, key, x in (("Old Mill Dam", "old_mill", 3.0), ("Pond Dam", "pond_dam", 5.0))]
    assert [doctor.name_of(f) for f in two] == ["dam_overtopped.old_mill", "dam_overtopped.pond_dam"] and doctor.name_of(Finding("step_long", "check", "")) == "step_long"
    assert doctor.name_of(Finding("road_holds", "check", "", about="mill_rd i_80 railroad")) == "road_holds.mill_rd+2"
    monkeypatch.setattr(doctor, "state", lambda run: {"state": "looked", "runs": 3, "checks": 1, "findings": two})
    at = page()
    assert not at.exception, at.exception
    assert [r.key for r in at.radio if (r.key or "").startswith("doc-")] == ["doc-dam_overtopped.old_mill", "doc-dam_overtopped.pond_dam"]
    keep = lambda what: CliRunner().invoke(main, ["doctor", str(dam.path), "--offline", "--keep", f"{what}=Its spillway was made for this flood"])  # noqa: E731
    r = keep("dam_overtopped")
    assert r.exit_code and "There is more than one 'dam_overtopped'. Say which: dam_overtopped.old_mill or dam_overtopped.pond_dam" in r.output
    r = keep("dam_overtopped.old_mill")
    assert not r.exit_code, r.output
    assert [*yaml.safe_load(dam.path.read_text())["decisions"]] == ["ras.dam_overtopped.old_mill"]
    del two[0]  # one of its kind: its kind is name enough
    assert not keep("dam_overtopped").exit_code and keep("dam_overtoped").exit_code


def test_the_web_page_can_have_all_floods_computed_again(dam, page, monkeypatch):  # noqa: F811
    page()  # fills in what the test's project file lacks
    run = dam.hms_run(dam())
    started = []
    monkeypatch.setattr(session, "start", lambda path, what, outdir=None, again=False, to_mile=None: started.append((what, again)))
    monkeypatch.setattr(programs, "find_ras", lambda: PROG)
    box = lambda at: next((b for b in at.checkbox if b.key == "all-floods"), None)  # noqa: E731
    go = lambda at: next(b for b in at.button if b.key == "go-ras").click().run()  # noqa: E731
    at = page()
    assert box(at) is None
    go(at)
    kept = ras_model.model_folder(run, "2d") / kept_runs.FOLDER / kept_runs.HERE
    kept.parent.mkdir(parents=True)
    kept.write_text("{}")
    at = page()
    box(at).check().run()
    go(at)
    assert not at.exception and not box(at).value  # the next run goes by what has changed again
    go(at)
    assert started == [("ras", False), ("ras", True), ("ras", False)]


def test_an_answer_in_step_2_leaves_its_user_in_step_2(dam, page, monkeypatch):  # noqa: F811
    """Streamlit knows a row of tabs by its place on the page, and opens the first tab again when that place changes. A message at the top that came or went did that after every answer."""
    def tabs(at):
        def down(block, way=()):
            for i, b in getattr(block, "children", {}).items():
                if b.type == "tab_container":
                    return (*way, i)
                if there := down(b, (*way, i)):
                    return there

        return down(at.main) or pytest.fail("no tabs on this page")

    dam.hms_run(dam())
    at = page()
    place = tabs(at)
    next(t for t in at.text_input if t.label == "Cell size").set_value("75").run()
    assert not at.exception and any("Cell size: 75 ft" in s.value for s in at.success) and tabs(at) == place
    at.run()
    assert not any("Cell size: 75 ft" in s.value for s in at.success) and tabs(at) == place
    at.sidebar.radio[0].set_value("3. Run and review").run()  # which runs the pipeline first, with a bar above the tabs
    place = tabs(at)
    at.run()
    assert not at.exception and tabs(at) == place
    for there in (False, True):  # nobody needs Claude, and who does not have it is not offered it
        monkeypatch.setattr(assistant, "claude_status", lambda there=there: (there, ""))
        assert any("Ask Claude" in b.label for b in at.run().button) == there


def test_the_headline_names_the_program_that_ran(dam, monkeypatch):  # noqa: F811
    from openeap.hec import ras_model

    looked = lambda runs, **more: cards.headline({"state": "looked", "findings": [], "checks": 151, "runs": runs, **more})  # noqa: E731
    assert looked(0) == "HEC-HMS finished, and OpenEAP looked its run over. HEC-RAS has no finished run yet. It found none of the mistakes that it knows, which does not validate the flood."
    assert looked(3) == "The runs finished, and OpenEAP looked them over (151 checks on 3 runs). It found none of the mistakes that it knows, which does not validate the flood."
    run = dam.hms_run(dam())
    assert not doctor.state(run)["ras_old"]
    monkeypatch.setattr(ras_model, "current", lambda run: (None, "The inputs changed since HEC-RAS ran, so its results are out of date. Run HEC-RAS again."))
    assert "looked its run over. The last run of HEC-RAS is out of date." in cards.headline(doctor.state(run))


def test_openeaps_own_storm_model_has_nothing_wrong_with_it(dam):  # noqa: F811
    run = change(dam, "hms", hydrology__lag_hr=0.86)  # what the watershed's length and slope give
    assert [f.id for f in doctor.rained(run)] == []
    assert {c.id: c.status for c in run.reports["hydrology"].checks}["expert.storm"] == Status.PASS


@pytest.mark.parametrize("values,id,says", [
    ({"hydrology.lag_hr": 2.6}, "hms_lag_odd", "The model's lag is 2.6 hours, 3 times longer than the length and slope of this watershed give (52 minutes"),
    ({"hydrology.lag_hr": 0.4, "hydrology.timestep_min": 15}, "hms_step_rough", "time steps"),
    ({"hydrology.baseflow_cfs": 9000}, "hms_base_flow", "of the peak"),
    ({"hydrology.curve_number": 100, "hydrology.initial_abstraction_ratio": 0.0}, "hms_losses_low", "only 0.0 in stays in the ground; this land (curve number 77) keeps about 3"),
])
def test_a_storm_run_that_finished_but_is_wrong(dam, values, id, says):  # noqa: F811
    run = change(dam, "hms", **{k.replace(".", "__"): v for k, v in values.items()})
    f = next(f for f in doctor.rained(run) if f.id == id)
    assert says in f.says and f.question and f.question.options[0].changes["hms"]
    c = next(c for c in run.reports["hydrology"].checks if c.id == f"expert.{id}")
    assert c.status == (Status.FAIL if f.severity == "wrong" else Status.WARN) and c.stage == "hydrology"


def test_hec_ras_does_not_start_with_a_flood_that_cannot_be_right(dam, fake, monkeypatch):  # noqa: F811
    from openeap.hec import hms_model, programs
    from openeap.hec.hms_model import HecError

    run = cut(dam, 12)
    f = next(f for f in doctor.rained(run) if f.id == "hms_run_short")
    assert "still rising" in f.says and f.question.options[0].changes["hms"] and f.severity == "wrong"
    assert next(c for c in run.reports["hydrology"].checks if c.id == "expert.hms_run_short").status == Status.FAIL
    monkeypatch.setattr(programs, "find_hms", lambda: PROG)
    monkeypatch.setattr(programs, "find_ras", lambda: PROG)
    monkeypatch.setattr(hms_model, "run_model", lambda r, say, prog: hms_model.current(r)[0])
    with pytest.raises(HecError, match="has not started HEC-RAS"):
        session.run_programs(dam.path, "all", lambda s: None, offline=True)
    assert not fake
    f = next(f for f in doctor.state(run)["findings"] if f.id == "hms_run_short")
    cards.answer(dam.path, run, f, f.question.options[0])
    assert "duration_hr" not in (yaml.safe_load(dam.path.read_text())["models"].get("hms") or {})


def test_what_a_change_does_to_the_storm_is_said_in_numbers(dam):  # noqa: F811
    from openeap.expert import storm

    run = change(dam, "hms", hydrology__lag_hr=9)
    e, = storm.effects(run, session.sheet(run, "hms"))
    assert e["key"] == "hydrology.lag_hr" and e["inflow_cfs"] < 0.6 * e["inflow_back_cfs"] and "without" in storm.in_words(e)
    f = next(f for f in doctor.entered(run) if f.about == "hydrology.lag_hr")
    assert any("peak inflow" in x for x in f.evidence)


def test_what_a_shorter_step_costs_is_said_as_it_is(dam):  # noqa: F811
    """In 2D half the step took as long as the whole one at most of five dams, and OpenEAP said twice as long."""
    f = Finding("step_long", "check", "The interval is long.", numbers={"expected": 1.0})
    for method, says in (("2d", "The run takes hardly longer"), ("1d", "times as long")):
        d = doctor.desk(change(dam, "ras", method=method, step_s=5.0))
        assert says in next(w for w in fixes.ways(f, d) if w.changes["ras"].get("step_s")).effect


def test_a_way_out_that_did_not_help_is_taken_back_and_not_offered_again(dam):  # noqa: F811
    run = change(dam, "ras", method="1d")
    long = float(session.sheet(run, "ras").var("step_s").suggested)
    short = fixes._step(doctor.desk(run), long / 2)
    run = change(dam, "ras", step_s=short)
    jump = lambda has: Finding("flow_jump_1d", "wrong", "The peak flow jumps.", numbers={"has": has, "expected": 1.0})  # noqa: E731
    d = doctor.desk(run)
    assert fixes.ways(jump(3.3), d)[0].changes == {"ras": {"step_s": None}}  # a value the user changed is the first suspect
    tried = {"did": "changed", "problem": "flow_jump_1d", "numbers": {"has": 2.3, "expected": 1.0}, "after": {"sdf": {}}, "changes": [
        {"program": "ras", "key": "step_s", "label": "Computation interval", "from": f"{long:g}", "to": f"{short:g}", "units": "s", "was": long, "now": short}]}

    d.log = [tried]
    f = jump(3.3)
    out = fixes.ways(f, d)
    assert out[0].changes["ras"] == {**out[0].changes["ras"], "step_s": None} and set(out[0].changes["ras"]) != {"step_s"} and "back to" in out[0].label  # something else, and that back
    assert {"ras": {"step_s": None}} not in [x.changes for x in out]
    assert "made it worse (2.3 before, 3.3 after" in f.evidence[-1]
    more = [x for x in out if (x.changes["ras"].get("step_s") or 99) < short]
    assert not more or more[0].sure < 0.3

    f = jump(1.6)  # it helped, but not enough: more of the same is worth a try, and nothing is taken back
    out = fixes.ways(f, d)
    assert "helped, but not enough" in f.evidence[-1] and out[0].changes["ras"]["step_s"] < short and all(x.changes["ras"].get("step_s", 0) is not None for x in out)

    d.log = [{**tried, "changes": [{**tried["changes"][0], "now": 2 * long}]}]  # the user has set another value since: that try says nothing about it
    f = jump(3.3)
    assert fixes.ways(f, d)[0].changes == {"ras": {"step_s": None}} and not f.evidence


def test_a_change_goes_into_the_record_with_what_was_wrong_before_it(dam, fake):  # noqa: F811
    run = change(dam, "ras", step_s=1)
    f = Finding("oscillation", "check", "It swings.", numbers={"has": 2.5, "expected": 1.0, "odd": float("nan")})
    doctor.change(dam.path, run, f, {"ras": {"step_s": "2"}})
    r = doctor.log(run)[-1]
    assert r["numbers"] == {"has": 2.5, "expected": 1.0} and (r["changes"][0]["was"], r["changes"][0]["now"]) == (1, 2)


def test_an_uneven_breach_and_a_false_flood_at_the_start_are_cured_by_how_the_run_is_computed(dam):  # noqa: F811
    way = lambda id, run: [x.changes["ras"] for x in fixes.ways(Finding(id, "wrong", "", numbers={"has": 1.0}), doctor.desk(run))]  # noqa: E731
    run = change(dam, "ras", method="2d")
    v = session.sheet(run, "ras").var("double_after")
    assert 60 <= v.suggested <= v.high == 100 and "falls behind" in v.why  # HEC-RAS takes 101 as 1
    out = way("breach_uneven", run)
    assert out[0] == ({"double_after": 100} if v.suggested < 100 else {"adjust_step": False, "step_s": out[0]["step_s"]}) and any("adjust_step" in x for x in out)
    assert way("breach_uneven", change(dam, "ras", double_after=5))[0] == {"double_after": None}  # HEC-RAS's own number, typed in by the user
    assert v.suggested == 100 or way("double_count", run)[0] == {"double_after": 100}
    run = change(dam, "ras", courant_min=0.7)
    pair = Finding("courant_pair", "check", "", numbers={"has": 0.7, "expected": 0.4})
    assert fixes.ways(pair, doctor.desk(run))[0].changes["ras"] in ({"courant_min": 0.4}, {"courant_min": None})
    run = change(dam, "ras", submergence_exponent=1, courant_min=None)
    assert way("oscillation", run)[0] == way("volume_error", run)[0] == way("flow_flips", run)[0] == {"submergence_exponent": None}  # 3 is the suggestion
    assert way("ras_unstable", run)[0] == {"submergence_exponent": None}
    run = change(dam, "ras", submergence_exponent=None)
    assert way("breach_drowned", run) == [{"submergence_exponent": 2}] and {"submergence_exponent": 3} not in way("flow_flips", run)
    assert way("breach_piled", run) == [{"submergence_exponent": 2}]  # OpenEAP's own model has cells there that reach far enough
    short = change(dam, "ras", breach_cells=0)
    assert way("breach_piled", short) == way("breach_drowned", short) == [{"breach_cells": None}, {"submergence_exponent": 2}]
    run = change(dam, "ras", breach_cells=None)
    assert way("ras_unstable", change(dam, "ras", equation=2))[0] == {"equation": None}  # HEC: the stricter equations need a shorter step, and the others are more than adequate
    run = change(dam, "ras", equation=None)
    run = change(dam, "ras", method="1d", submergence_exponent=None)
    assert way("start_jump", run)[0] == {"warmup_hr": 6.0}
    assert way("breach_drowned", run) == [{"submergence_exponent": 1}] and {"submergence_exponent": 3} in way("oscillation", run)  # in 1D 2 is the suggestion
    run = change(dam, "ras", structure_factor=1)
    assert way("dam_flow_apart", run)[0] == {"structure_factor": None} and {"structure_factor": None} in way("oscillation", run)  # 3 is the suggestion
    run = change(dam, "ras", structure_factor=None)
    assert way("start_jump", change(dam, "ras", warmup_hr=0))[0] == {"warmup_hr": None}


def test_a_breach_without_a_bottom_gets_one_and_keeps_its_average_width(dam):  # noqa: F811
    run = change(dam, "ras", method="1d", sunny_day_bottom_width_ft=0, sunny_day_side_slope=1.1)
    f = Finding("breach_no_bottom", "wrong", "", run="sunny_day", numbers={"has": 0.0, "expected": 10.5})
    ways = [x.changes["ras"] for x in fixes.ways(f, doctor.desk(run))]
    assert {"sunny_day_bottom_width_ft": None, "sunny_day_side_slope": None} in ways  # the formula's breach, whose bottom OpenEAP looks after
    deep = 21.0 / 1.1  # what a V of 21 ft average width with these slopes goes down
    assert ways[-1]["sunny_day_bottom_width_ft"] == 10.5 and 10.5 + ways[-1]["sunny_day_side_slope"] * deep == pytest.approx(21.0, abs=0.2)


def test_a_model_that_ends_too_early_gets_no_longer_than_openeap_has_looked(dam):  # noqa: F811
    """At the full length the way out was a still longer one, which changed nothing, and the same question came again after the run."""
    ways = lambda run: fixes.ways(Finding("river_too_short", "check", "", run="sdf"), doctor.desk(run))  # noqa: E731
    assert [x.changes["ras"] for x in ways(change(dam, "ras", length_mi=0.5))] == [{"length_mi": None}, {"length_mi": 1.8}]
    assert [x.changes["ras"] for x in ways(change(dam, "ras", length_mi=2.0))] == [{"length_mi": None}]
    run = change(dam, "ras", length_mi=2.0)
    reach = ras_scene.Reach.of(run)
    next(t for t in reach.side_streams if t["name"] == "Big River")["mean_flow_cfs"] = 1e6  # the model is to end there, and can go on
    reach.__dict__.pop("large_river", None)
    assert [x.changes["ras"] for x in ways(run)] == [{"length_mi": None}, {"length_mi": reach.length_mi}] and reach.length_mi < 4
    only, = ways(change(dam, "ras", length_mi=None))
    assert not only.changes and "has looked no further down the river yet" in only.by_hand and "--miles" in only.by_hand


def test_only_the_sunny_day_flood_gets_smaller_cells_when_only_it_is_too_narrow(dam):  # noqa: F811
    way = lambda flood, run: [x.changes["ras"] for x in fixes.ways(Finding("cells_coarse", "check", "", run=flood, numbers={"has": 100.0, "expected": 42.0}), doctor.desk(run))]  # noqa: E731
    run = change(dam, "ras", method="2d", cell_ft=200)
    assert {"sunny_day_cell_ft": 40.0} in way("sunny_day", run) and not any(x.get("cell_ft") == 40.0 for x in way("sunny_day", run))
    assert any(x.get("cell_ft") == 40.0 for x in way("sdf", run))
    label = lambda run: [x.label for x in fixes.ways(Finding("cells_coarse", "check", "", run="sunny_day", numbers={"has": 100.0, "expected": 42.0}), doctor.desk(run)) if "sunny_day_cell_ft" in x.changes["ras"]]  # noqa: E731
    assert label(run) == ["Cells for the sunny-day flood: 40 ft instead of the 100 ft that OpenEAP picked"]  # not "instead of 0 ft"
    small = Finding("cells_coarse", "check", "", run="sunny_day", numbers={"has": 20.0, "least": 1.0})  # the smallest cells: the same model written again is no way out
    small.fixes = fixes.ways(small, doctor.desk(run))
    q = fixes.question(small, doctor.desk(run))
    assert [x.changes for x in small.fixes] == [{"ras": {"method": "1d"}}] and q.options[q.recommended].label == fixes.KEEP and len(q.options) == 2
    own = change(dam, "ras", sunny_day_cell_ft=100)
    assert {"sunny_day_cell_ft": None} in way("sunny_day", own)  # back to the size that OpenEAP finds
    assert label(own) == ["Cells for the sunny-day flood: the size that OpenEAP picks instead of 100 ft", "Cells for the sunny-day flood: 40 ft instead of 100 ft"]
    assert session.sheet(own, "ras").var("sunny_day_cell_ft").besides == "You changed it. 0 leaves it to OpenEAP."
    assert session.edit(dam.path, own, "ras", {"sunny_day_cell_ft": 50}) == ["Cells for the sunny-day flood: 50 ft (0 leaves it to OpenEAP)"]
    assert session.edit(dam.path, own, "ras", {"sunny_day_cell_ft": None}) == ["Cells for the sunny-day flood: back to the size that OpenEAP picks"]


def test_the_bottom_of_the_breach_moves_the_breach_and_not_the_dam(dam):  # noqa: F811
    run = dam.hms_run(dam())
    crest, was = run.project.dam.crest, {k: run.record.get(f"breach.sunny_day.{k}") for k in ("hw_ft", "selected_tf_hr")}
    v = session.sheet(run, "ras").var("breach.bottom_elev_ft")
    assert v.value == v.suggested == run.project.dam.streambed_elev_ft and not v.changed
    run = change(dam, "ras", breach__bottom_elev_ft=v.value + 5)
    assert run.project.dam.crest == crest and run.project.dam.streambed_elev_ft == v.value
    assert run.record.get("breach.sunny_day.hw_ft") == pytest.approx(was["hw_ft"] - 5, abs=0.02) and run.record.get("breach.sunny_day.selected_tf_hr") > was["selected_tf_hr"]
    run = change(dam, "ras", breach__bottom_elev_ft=None)
    assert run.record.get("breach.sunny_day.hw_ft") == was["hw_ft"]


def test_a_dam_that_is_higher_on_paper_than_above_the_ground_is_asked_about(dam, fake):  # noqa: F811
    run = ran(dam)
    meta = ras_model.folder(run) / "openeap_run.json"
    assert not [f for f in doctor.look(run) if f.id == "ground_high"]
    d, m = run.project.dam, json.loads(meta.read_text())
    H = d.crest - d.streambed_elev_ft
    m["foot_ft"] += 0.5 * H  # as if the inventory's height went down to the bottom of a cutoff trench
    meta.write_text(json.dumps(m))
    f = next(f for f in doctor.look(run) if f.id == "ground_high")
    assert f.severity == "check" and f"{H:.1f} ft" in f.says and f.question.options[f.question.recommended].changes == {}
    doctor.change(dam.path, run, f, f.question.options[0].changes)
    run = dam.hms_run(dam())
    assert run.project.breach_bottom == pytest.approx(d.streambed_elev_ft + 0.5 * H, abs=1.5) and run.project.dam.crest == d.crest
    assert not [f for f in doctor.entered(run) if f.about == "breach.bottom_elev_ft"]  # it was not typed
    run = change(dam, "ras", breach__bottom_elev_ft=d.streambed_elev_ft + 0.6 * H)
    assert [f.id for f in doctor.entered(run) if f.about == "breach.bottom_elev_ft"] == ["entry_far"]


def test_what_a_change_did_is_told_in_hours_where_it_took_hours():
    """In South Carolina a second dam that fails too brought the flood to mile 5.7 '582 minutes sooner'."""
    row = dict(flood="Sunny-day breach", river_mile=5.7, peak_before_cfs=10287.0, peak_after_cfs=10287.0, level_before_ft=1.0, level_after_ft=8.6, arrival_before_hr=12.0, arrival_after_hr=2.3)
    assert doctor.in_words([row]) == "Sunny-day breach: the peak at the dam stays at 10,287 cfs, the water changes most at mile 5.7, by +7.6 ft, and at mile 5.7 the flood comes 9.7 hours sooner."
    assert "35 minutes later" in doctor.in_words([{**row, "arrival_after_hr": 12.59}])


def test_a_newer_openeap_that_made_the_second_run_is_named():
    """After an update a user changed one value and ran again. The flood below a closed railroad fell by 40%, all of it from the better model, and the page gave the user's change as the reason."""
    flood = lambda q: {"sdf": [{"mile": 0.0, "peak_cfs": q, "level_ft": 10.0, "arrival_hr": 0.1}]}  # noqa: E731
    r = {"before": flood(1000.0), "after": flood(700.0), "built": None, "built_after": 1}
    assert "falls from 1,000 to 700 cfs" in doctor.what_it_did(r) and doctor.what_it_did(r).endswith("made the second run.")
    for same in ({**r, "built": 1}, {k: v for k, v in r.items() if k != "built_after"}):  # one version, and a log from before that was written down
        assert doctor.what_it_did(same) == doctor.in_words(doctor.compare(r["before"], r["after"]))
    assert doctor.what_it_did({"before": {}, "after": flood(1.0)}) == ""


def test_a_project_that_was_moved_is_looked_over_where_it_stands_now(dam, fake, tmp_path):  # noqa: F811
    """The run writes down where the model stands. After the folder was moved or renamed the checks looked at no run, and what they had asked was gone without a word."""
    run = ran(dam)
    p = ras_model.model_folder(run, "2d") / "openeap.p02"
    p.write_bytes(re.sub(rb"(Breach Geom=[^,]*,)[^,]*", rb"\g<1>400", p.read_bytes()))  # something to ask about
    asked = {f.id for f in doctor.state(run)["findings"]}
    there = tmp_path.with_name(f"{tmp_path.name} moved")
    tmp_path.rename(there)
    run = session.open_run(there / "project.yaml", there / "out", True)
    assert session.prepare(run) == "" and ras_model.current(run)[0]["project"] == str(there / "out" / "hec" / "ras" / "model" / "openeap.prj")
    d = doctor.state(run)
    assert d["runs"] == 3 and "changed_by_hand" in asked and {f.id for f in d["findings"]} == asked
    f, both = there / "out" / "hec" / "ras" / "openeap_run.json", {"blocked": "C:\\dams\\out\\hec\\ras\\model\\openeap.prj", "open": "C:\\dams\\out\\hec\\ras\\model_open\\openeap.prj"}
    f.write_text(json.dumps({**json.loads(f.read_text()), "models": both, "project": both["blocked"]}))  # computed on Windows with the roads both ways
    assert ras_model.current(run)[0]["models"] == {k: str(f.parent / m / "openeap.prj") for k, m in (("blocked", "model"), ("open", "model_open"))}


def test_runs_whose_files_are_gone_are_no_runs_without_a_mistake(dam, fake):  # noqa: F811
    run = ran(dam)
    model = ras_model.model_folder(run, "2d")
    before = [f.title for f in doctor.state(run)["findings"] if f.severity != "note"]
    (model / "openeap.p03.hdf").unlink()  # they are the largest files of a project
    f = next(f for f in doctor.state(run)["findings"] if f.id == "results_gone")
    assert "could not look over the sunny-day breach:" in f.says
    for i in (1, 2):
        (model / f"openeap.p0{i}.hdf").unlink()
    d = doctor.state(run)
    f = next(f for f in d["findings"] if f.id == "results_gone")
    assert d["runs"] == 0 and "could not look over these runs:" in f.says and "could not look its runs over" in cards.headline(d)
    assert all(x in f.evidence[0] for x in before) if before else "nothing was open" in f.evidence[0]  # what the look before the last one had to say
    gate = {c.id: c for c in stage_hydraulics(run).checks}
    assert gate["expert.results_gone"].status == Status.WARN and "expert.checks" not in gate
    said, need = cards.answer(dam.path, run, f, f.question.options[0])
    assert need == "ras" and ras_model.current(run)[0] is None  # HEC-RAS is to run again


def test_the_lake_keeps_its_level_until_a_sunny_day_failure(dam):
    """Smith and Morehouse Dam, Utah: the lake stood 8 ft above an open spillway and ran out through it while the river settled, so the breach waited for a level that the lake no longer had."""
    y = yaml.safe_load(dam.path.read_text())
    low = dict(name="Auxiliary spillway", crest_elev_ft=24.0, length_ft=10.0, coefficient=3.0, source="lidar")
    own = y["dam"]["outlets"]

    def flow(*more, **kw):
        y["dam"]["outlets"] = [*own, *more]
        y["dam"].update(kw)
        dam.path.write_text(yaml.safe_dump(y))
        run = dam.hms_run(dam())
        return session.sheet(run, "ras").var("sunny_inflow_cfs"), context.from_run(run, "sunny_day"), run

    v, known, _ = flow()
    quiet = v.value
    assert "Average flow of the river" in v.why and known["reach"]["held_cfs"] == 0  # the pool stands at the spillway's crest
    v, known, run = flow(low)
    assert v.value == v.suggested == pytest.approx(3 * 10 * 6**1.5, rel=1e-3) and known["reach"]["held_cfs"] == pytest.approx(v.value, rel=1e-3)
    assert "With the lake at 30.0 ft, where it stands when the dam fails, the spillways let out 441 cfs. As much comes in here, so that the lake stays at that level until then." in v.why
    assert flow({**low, "name": "Gates", "source": "drawings"})[0].value == quiet  # they are shut on such a day
    # somebody who took that flow out gets it offered back when the breach waits for a lake that has run out
    flow(low)
    run = change(dam, "ras", sunny_inflow_cfs=0.0)
    ways = fixes.ways(Finding("breach_never", "wrong", "", run="sunny_day", numbers={"has": 0.0}), doctor.desk(run))
    assert ways[0].changes == {"ras": {"sunny_inflow_cfs": None}} and "so that the lake stays at that level until then" in ways[0].effect
    assert not any("sunny_inflow_cfs" in w.changes.get("ras", {}) for w in fixes.ways(Finding("breach_never", "wrong", "", run="sdf", numbers={"has": 0.0}), doctor.desk(run)))
