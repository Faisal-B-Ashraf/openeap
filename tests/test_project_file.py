"""A project file that somebody edited by hand: what is wrong with it is said in words, and a misspelled name doesn't pass."""
import re
import shutil
from pathlib import Path

import pytest
from click.testing import CliRunner

import openeap
from openeap.cli import main
from openeap.gates import SignoffLog
from openeap.hec.ras import load_results
from openeap.pipeline import Run, stage_intake
from openeap.plain import Unreadable, read_typed
from openeap.project import Project, ProjectError

EXAMPLE = Path(__file__).parent.parent / "examples/lake_needwood/project.yaml"


@pytest.fixture
def file(tmp_path):
    f = tmp_path / "project.yaml"
    shutil.copy(EXAMPLE, f)

    def changed(old: str, new: str) -> Path:
        text = EXAMPLE.read_text(encoding="utf-8")
        line = next(x for x in text.splitlines() if x.strip().startswith(old))
        f.write_text(text.replace(line, line[: len(line) - len(line.lstrip())] + new if not new.startswith("\n") else new[1:], 1), encoding="utf-8")
        return f

    return changed


@pytest.mark.parametrize("old,new,says", [
    ("name:", "name: Needwood: the lake", "needs quotes around it"),
    ("name:", "name: 'Needwood", "The quote that opens there is never closed"),
    ("name:", "\n\tname: Needwood", "There is a tab in it"),
    ("name:", "name: @Needwood", "sign like this one needs quotes"),
    ("height_ft:", "\n      height_ft: 65", "further right than the lines it belongs to"),
])
def test_a_file_that_cannot_be_read_names_the_line_and_the_cure(file, old, new, says):
    f = file(old, new)
    n = f.read_text().splitlines().index(next(x for x in f.read_text().splitlines() if new.strip() in x)) + 1
    with pytest.raises(ProjectError) as e:
        Project.load(f)
    assert says in str(e.value) and f"line {n}" in str(e.value) and "Nothing was changed" in str(e.value)
    r = CliRunner().invoke(main, ["check", str(f)]) if "check" in main.commands else CliRunner().invoke(main, ["run", str(f)])
    assert r.exit_code == 1 and says in r.output.replace("\n", " ") and "Traceback" not in r.output


@pytest.mark.parametrize("old,new,says", [
    ("height_ft:", "height_ft: 65 ft", "dam.height_ft has to be a number, not '65 ft'"),
    ("height_ft:", "height_ft: -3", "dam.height_ft: input should be greater than 0, not -3"),
    ("height_ft:", "heigth_ft: 65", "dam.height_ft is missing (there is heigth_ft: is that it?)"),
    ("hazard_class:", "hazard_class: Severe", "dam.hazard_class is 'Severe' and has to be 'High'"),
    ("curve_number:", "curve_number: 1:30", "hydrology.curve_number has to be a number, not '1:30' (an hour and a half is 1.5)"),
    ("name:", "name: No", "project.name has to be a text, not False. Put quotes around it"),
])
def test_a_value_that_cannot_be_used_is_named(file, old, new, says):
    with pytest.raises(ProjectError) as e:
        Project.load(file(old, new))
    assert says in str(e.value)


def test_numbers_and_days_stay_what_was_typed(tmp_path):
    """YAML 1.1 reads 1:30 as 90 and 0450 as 296, and a phone number without quotes was refused."""
    f = tmp_path / "x.yaml"
    f.write_text("a: 1:30\nb: 0450\nc: 01001\nd: 2026-12-24\ne: 1:30.5\nf: 0\ng: -0.5\nh: 1_000\ni: 0x10\nj: 45\nk: 00\n")
    assert read_typed(f) == {"a": "1:30", "b": "0450", "c": "01001", "d": "2026-12-24", "e": "1:30.5", "f": 0, "g": -0.5, "h": 1000, "i": 16, "j": 45, "k": "00"}
    t = EXAMPLE.read_text(encoding="utf-8")
    f.write_text(re.sub(r"phone: .*", "phone: 3015550100", re.sub(r"height_ft: .*", "height_ft: 065.0", t, count=1), count=1))
    p = Project.load(f)
    assert p.contacts[0].phone == "3015550100" and p.dam.height_ft == 65.0


def test_a_block_that_stands_twice_is_not_half_lost(tmp_path):
    """Somebody adds `models:` at the end of the file, and one stands there already: the reader took the last one without a word."""
    f = tmp_path / "project.yaml"
    f.write_text(EXAMPLE.read_text(encoding="utf-8") + "\nmodels:\n  ras: {method: 2d, roads: blocked}\nmodels:\n  ras: {cell_ft: 50}\n", encoding="utf-8")
    n = len(f.read_text().splitlines())
    with pytest.raises(ProjectError, match=f"`models:` twice in the same place, in line {n - 3} and in line {n - 1}"):
        Project.load(f)


def test_a_file_that_is_no_project(tmp_path):
    f = tmp_path / "project.yaml"
    for text, says in (("- a\n- b\n", "holds no project"), ("", "dam is missing"), ("just words", "holds no project")):
        f.write_text(text)
        with pytest.raises(ProjectError, match=says):
            Project.load(f)


def test_a_misspelled_name_is_named_in_the_first_gate(file):
    assert Project.load(EXAMPLE).unknown == []
    p = Project.load(file("height_ft:", "height_ft: 65\n  crest_width: 30\n  colour: green"))
    assert p.unknown == ["dam.crest_width: 30 (did you mean dam.crest_width_ft?)", "dam.colour: green"]
    said = {c.id: c for c in stage_intake(Run(p, Path(p.root) / "out", offline=True)).checks}["intake.unknown_names"]
    assert said.status.value == "WARN" and "nothing uses their values" in said.message and "did you mean dam.crest_width_ft?" in said.message


def test_the_road_class_that_openeap_itself_wrote_is_no_misspelling(file):
    p = Project.load(file("downstream:", "downstream:\n  - {name: Mill Rd, latitude: 39.1, longitude: -77.1, river_mile: 1.0, mtfcc: S1400, bridges: [{number: '22630', length_ft: 324.1}], rivermile: 1.0}"))
    assert [u.split(":")[0] for u in p.unknown] == ["downstream.0.rivermile"]


def test_results_of_your_own_that_cannot_be_read_name_the_place(tmp_path):
    """A cell with a comma or a word in it ended in Python's own error."""
    names = "scenario,xs,river_mile,peak_flow_cfs,peak_wse_ft,max_depth_ft,arrival_hr,peak_hr"
    with pytest.raises(Unreadable, match="There is no profiles.csv"):
        load_results(tmp_path)
    for text, says in ((f'{names}\nsdf,1,0.0,1,900,12,0,0.5,x\n', "line 2 has more cells"), (names.replace("peak_wse_ft", "wse") + "\nsdf,1,0.0,1900,99,12,0,0.5\n", "has no column peak_wse_ft"),
                       (f'{names}\nsdf,1,0.0,1900,99,12,0,0.5\nsdf,2,"0,5",1900,99,12,0,0.5\n', "profiles.csv, line 3, column river_mile: '0,5' is not a number: write 0.5 with a point"),
                       (f"{names}\nsdf,1,0.0,1900,dry,12,0,0.5\n", "line 2, column peak_wse_ft: 'dry' is not a number")):
        (tmp_path / "profiles.csv").write_text(text)
        with pytest.raises(Unreadable, match=re.escape(says)):
            load_results(tmp_path)
    (tmp_path / "profiles.csv").write_text(f'{names}\nsdf,1,0.0,"1,900",99,12,,nan\n')
    row = load_results(tmp_path).scenarios["sdf"][0]
    assert row["peak_flow_cfs"] == 1900 and row["arrival_hr"] is None and row["peak_hr"] is None


def test_a_sign_off_file_that_cannot_be_read_stops_with_words(tmp_path):
    f = tmp_path / "signoffs.yaml"
    for text, says in (("- check_id: breach.approval\n  decision: yes\n", "entry 1 is no decision"), ("check_id: x\n", "entry 1 is no decision"), ("- check_id: 'x\n  decision: approve\n", "never closed")):
        f.write_text(text)
        with pytest.raises(Unreadable, match=says):
            SignoffLog(f)
    f.write_text("- check_id: breach.approval\n  decision: approve\n  engineer: A PE\n")
    assert SignoffLog(f).approved("breach.approval")


def test_the_web_page_says_it_in_the_same_words(file, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("OPENEAP_PROJECT", str(file("name:", "name: Needwood: the lake")))
    at = AppTest.from_file(str(Path(openeap.__file__).with_name("webui.py")), default_timeout=60).run()
    for page in at.sidebar.radio[0].options:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception and (any("needs quotes around it" in e.value for e in at.error) or "made elsewhere" in page), page  # a model of others can be looked over without any project
