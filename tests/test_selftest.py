"""`openeap selftest`: a small dam whose floods are known, through the HEC programs of this computer."""

import json
import time
from pathlib import Path

import pytest
from click.testing import CliRunner

from openeap.cli import main
from openeap.hec import kept_runs, ras_model, selftest, session
from openeap.hec.hms_model import HecError
from openeap.hec.programs import Program
from openeap.project import Project

HERE = [Program("HEC-HMS", "", "", (4,), folder=".", version="4.12"), Program("HEC-RAS", "", "", (6,), folder=".", version="6.2")]
SEVEN = [HERE[0], Program("HEC-RAS", "", "", (6,), folder=".", version="7.0.2")]


@pytest.fixture
def ran(monkeypatch):
    """HEC programs that give the floods of the lab, times `ran.flow`. ran.made: what was run. ran.gives: the programs whose floods they give."""
    def programs(f, what, say, offline=False, announce=False, test=False):
        run = session.open_run(f, offline=offline)
        case = next(c for c in selftest.lab(programs.gives)["cases"].values() if all(run.project.models.ras.get(k) == c["set"][k] for k in ("method", "roads")))
        out = ras_model.results(run)
        out.mkdir(parents=True, exist_ok=True)
        rows = ["scenario,xs,river_mile,peak_flow_cfs,peak_wse_ft,max_depth_ft,arrival_hr,peak_hr"]
        for sid, places in case["floods"].items():
            rows += [f"{sid},XS{i},{p['mile']},{p['cfs'] * programs.flow},{p['ft']},5,{'' if p.get('hr') is None else p['hr']},1" for i, p in enumerate(places)]
        (out / "profiles.csv").write_text("\n".join(rows))
        programs.made.append((what, run.project.models.ras["method"], run.project.models.ras["roads"], offline))
        say("ran")

    programs.flow, programs.made, programs.gives = 1.0, [], HERE
    monkeypatch.setattr(session, "run_programs", programs)
    monkeypatch.setattr("openeap.hec.programs.find_all", lambda: HERE)
    return programs


def test_the_project_of_the_test_needs_nothing_more(tmp_path):
    f = selftest.make(tmp_path / "new")
    p = Project.load(f)
    assert not p.unknown and p.path(p.hydrology.atlas14_csv).exists() and p.path(p.models.ras["terrain_file"]).exists()
    r = session.open_run(f, offline=True)
    assert session.prepare(r) == "" and not session.sheet(r, "ras").open and not session.sheet(r, "hms").open
    f.write_text(f.read_text().replace("height_ft: 51.0", "height_ft: 52.0"))
    selftest.make(tmp_path / "new")  # what stands there stays
    assert Project.load(f).dam.height_ft == 52


@pytest.mark.parametrize("programs", [HERE, SEVEN], ids=["6", "7"])
def test_every_case_of_the_lab_can_be_set_and_has_its_floods(tmp_path, programs):
    known, f = selftest.lab(programs), selftest.make(tmp_path / "new")
    assert known["made_with"]["HEC-RAS"] and [n for n, c in known["cases"].items() if not c.get("more")] == ["1D", "2D"]
    for case in known["cases"].values():
        run = session.open_run(f, offline=True)
        session.prepare(run)
        session.measure_roads(run, lambda s: None)
        session.edit(f, run, "ras", case["set"])
        assert set(case["floods"]) == set(selftest.FLOODS)
        for places in case["floods"].values():
            assert [p["mile"] for p in places] == known["miles"] and all(p["cfs"] > 0 for p in places)
            assert all(a["ft"] > b["ft"] for a, b in zip(places, places[1:]))  # above the streambed at the dam, and the valley falls


def test_hec_ras_7_is_held_against_floods_of_its_own(tmp_path, ran, monkeypatch):
    """7.0.1 lets more water over a closed road deep in the flood than 6.6 does. Right below the dam its water stood 0.54 ft lower, and the test said that these are not the floods of the lab."""
    six, seven = selftest.lab(HERE), selftest.lab(SEVEN)
    assert six == selftest.lab() and six["made_with"]["HEC-RAS"].startswith("6.") and seven["made_with"]["HEC-RAS"].startswith("7.")
    assert six["miles"] == seven["miles"] and [(n, c["set"], c.get("more")) for n, c in six["cases"].items()] == [(n, c["set"], c.get("more")) for n, c in seven["cases"].items()]
    monkeypatch.setattr("openeap.hec.programs.find_all", lambda: SEVEN)
    of_six = CliRunner().invoke(main, ["selftest", str(tmp_path / "six"), "--only", "1d"])
    assert of_six.exit_code == 1 and "1D: these are not the floods of the lab" in of_six.output and of_six.output.count("!") == 2  # the one place, and the word about it
    ran.gives = SEVEN
    r = CliRunner().invoke(main, ["selftest", str(tmp_path / "seven")])
    assert r.exit_code == 0 and "1D: these are the floods of the lab, within 0.0% in flow" in r.output and "!" not in r.output
    assert all(x["same"] for x in selftest.outcome(tmp_path / "seven", SEVEN)) and len(selftest.outcome(tmp_path / "seven", SEVEN)) == 2


def test_the_floods_of_this_computer_beside_those_of_the_lab(tmp_path, ran):
    r = CliRunner().invoke(main, ["selftest", str(tmp_path / "try")])
    assert r.exit_code == 0, r.output
    assert "1D: these are the floods of the lab, within 0.0% in flow" in r.output and "2D: these are the floods of the lab" in r.output and "!" not in r.output
    assert ran.made == [("all", "1d", "blocked", True), ("ras", "2d", "blocked", True)]  # the storm runs once, and nothing asks the network
    kept = json.loads((tmp_path / "try" / "selftest.json").read_text())
    assert kept["made_with"]["HEC-RAS"] == "6.2" and list(kept["cases"]) == ["1D", "2D"] and str(tmp_path) not in json.dumps(kept)
    CliRunner().invoke(main, ["selftest", str(tmp_path / "try"), "--only", "1d", "--more"])
    assert [m[1:3] for m in ran.made[2:]] == [("1d", "each")]  # what ran with the same programs counts


def test_after_an_update_the_test_computes_its_floods_again(tmp_path, ran, monkeypatch):
    """OpenEAP takes the finished floods of an older version whose model comes out as it was. The test is there to show that the programs run on this computer, so it does not."""
    folder = tmp_path / "try"
    assert CliRunner().invoke(main, ["selftest", str(folder), "--only", "1d"]).exit_code == 0
    here = ras_model.model_folder(session.open_run(selftest.make(folder), offline=True), "1d") / kept_runs.FOLDER / kept_runs.HERE
    here.parent.mkdir(parents=True)
    here.write_text("{}")
    CliRunner().invoke(main, ["selftest", str(folder)])  # the 2D case is new, and the programs are the same
    assert len(ran.made) == 2 and here.exists()
    monkeypatch.setattr("openeap.__version__", "99.0")
    CliRunner().invoke(main, ["selftest", str(folder), "--only", "1d"])
    assert len(ran.made) == 3 and not here.parent.exists()


def test_floods_that_differ_are_marked(tmp_path, ran):
    ran.flow = 1.2
    r = CliRunner().invoke(main, ["selftest", str(tmp_path / "try"), "--only", "1D"])
    assert r.exit_code == 1 and "1D: these are not the floods of the lab. They are apart by up to 20.0% in flow" in r.output and " !" in r.output and "selftest.json" in r.output


def test_without_the_programs_nothing_runs(tmp_path, ran, monkeypatch):
    monkeypatch.setattr("openeap.hec.programs.find_all", lambda: [HERE[0], Program("HEC-RAS", "https://www.hec.usace.army.mil", "OPENEAP_RAS", (6,))])
    r = CliRunner().invoke(main, ["selftest", str(tmp_path / "try")])
    assert r.exit_code == 1 and "HEC-RAS is not installed" in r.output and not ran.made and not (tmp_path / "try").exists()
    with pytest.raises(HecError, match="not installed"):
        selftest.run(tmp_path / "try", "1D", None)


def test_a_place_that_the_results_lack_is_missing(tmp_path):
    lab = {"sdf": [{"mile": 1.0, "cfs": 100.0, "ft": 10.0, "hr": 0.5}]}
    rows = selftest.compare({"sdf": [{"mile": 1.0, "cfs": None, "ft": 10.2, "hr": 0.6}]}, lab)
    assert [r["same"] for r in rows] == [False, True, False] and "missing !" in selftest.table(rows)
    assert "1 of 3 numbers are missing" in selftest.verdict("1D", rows)


def test_it_is_offered_until_the_programs_have_run(own_home):
    assert "openeap selftest" in selftest.untried(HERE)
    assert not selftest.untried([HERE[0], Program("HEC-RAS", "", "", (6,))])  # first it has to be there
    (own_home / "pace.json").write_text('{"1d": 1.4}')
    assert not selftest.untried(HERE)


def test_it_is_offered_again_when_a_new_version_of_hec_ras_comes(own_home):
    selftest.here().mkdir(parents=True)
    (selftest.here() / selftest.RESULT).write_text(json.dumps({"made_with": selftest.made_with(HERE), "cases": {}}))
    newer = [HERE[0], Program("HEC-RAS", "", "", (6,), folder=".", version="7.0.1")]
    assert not selftest.untried(HERE) and "before this computer had HEC-RAS 7.0.1." in selftest.untried(newer) and selftest.outcome(selftest.here(), newer) == []


def test_beside_the_page_it_leaves_word_how_it_ended(tmp_path):
    out = tmp_path / "test" / "out"
    session.start_test(tmp_path / "test")
    assert session.state(out)["what"] == "test"
    until = time.time() + 60
    while session.state(out)["running"] and time.time() < until:
        time.sleep(0.1)
    s = session.state(out)
    assert s["ok"] is False and s["error"].startswith("1D: ") and "HEC-RAS" in s["error"]  # the tests hide the HEC programs of this computer
    session.forget(out)
    assert session.state(out)["what"] is None


@pytest.fixture
def page(ran, tmp_path, monkeypatch):
    """The page of a new user whose computer has both programs. The test runs in this process, through the programs of `ran`."""
    from streamlit.testing.v1 import AppTest

    def at_once(folder):
        j = session._job(folder / "out")
        j.mkdir(parents=True, exist_ok=True)
        (j / "job.json").write_text(json.dumps({"pid": 0, "what": "test", "started": time.time()}))
        CliRunner().invoke(main, ["selftest", str(folder), "--done-file", str(j / "done.json")])

    monkeypatch.setattr(session, "start_test", at_once)
    monkeypatch.setattr("openeap.hec.programs.find_hms", lambda: HERE[0])
    monkeypatch.setattr("openeap.hec.programs.find_ras", lambda: HERE[1])
    monkeypatch.setenv("OPENEAP_PROJECT", str(tmp_path / "mydam" / "project.yaml"))
    at = AppTest.from_file(str(Path(selftest.__file__).parents[1] / "webui.py"), default_timeout=60).run()
    assert not at.exception, at.exception
    assert any("OpenEAP has not run them on this computer yet. Try both" in m.value for m in at.markdown)
    return at


def _buttons(at) -> set:
    return {b.key for b in at.button}


def test_the_page_offers_it_to_who_has_no_terminal(page):
    page.button(key="test-go").click().run()
    assert not page.exception and any("The test gave the floods of OpenEAP's lab, in 1D and in 2D." in c.value for c in page.caption)
    assert not page.error and not page.warning and "test-go" not in _buttons(page)


def test_the_page_shows_floods_that_differ(page, ran):
    ran.flow = 1.2
    page.button(key="test-go").click().run()
    assert "1D: these are not the floods of the lab. They are apart by up to 20.0% in flow" in page.warning[0].value
    assert " !" in page.code[0].value and any("selftest.json" in m.value for m in page.markdown)


def test_the_page_says_why_it_did_not_finish(page, monkeypatch):
    def stops(*a, **k):
        raise HecError("HEC-RAS waits at its terms of use.")

    monkeypatch.setattr(session, "run_programs", stops)
    page.button(key="test-go").click().run()
    assert page.error[0].value == "The test of HEC-HMS and HEC-RAS did not finish. 1D: HEC-RAS waits at its terms of use." and "test-go" in _buttons(page)
    page.button(key="test-away").click().run()
    assert not page.error and "test-go" in _buttons(page) and "test-away" not in _buttons(page)


def test_the_storm_of_the_self_test_asks_nobody_anything(tmp_path):
    """The lag was typed as 0.6 hours, 3.6 times less than the length and slope of the watershed give. So the checks asked everybody who tried the self-test about it."""
    lag = session.sheet(session.open_run(selftest.make(tmp_path), offline=True), "hms").var("hydrology.lag_hr")
    assert float(lag.value) == pytest.approx(float(lag.suggested), rel=0.2)
