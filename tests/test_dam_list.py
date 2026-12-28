"""The page's list of dams, for who has more than one and types no paths."""

import json
import os
from pathlib import Path

import pytest

from openeap import page as PG
from openeap.guide import engine as E

pytest.importorskip("streamlit")
EX = Path(__file__).parents[1] / "examples" / "lake_needwood"
NID = json.loads((EX / "inputs" / "nid_MD00046.json").read_text())


@pytest.fixture
def opened(tmp_path, monkeypatch):
    """opened(): the page as the start file opens it, in the folder of the dams and without a project file."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("OPENEAP_PROJECT", raising=False)
    monkeypatch.setenv("OPENEAP_OFFLINE", "1")
    monkeypatch.chdir(tmp_path)

    def run():
        at = AppTest.from_file(str(Path(PG.__file__).with_name("webui.py")), default_timeout=60).run()
        assert not at.exception, at.exception
        return at

    return run


def a_dam(folder: Path, name: str, changed: float) -> Path:
    f = E.Draft.new(folder / "project.yaml", name, 39.0, -77.0).save()
    os.utime(f, (changed, changed))
    return f


def test_the_first_dam_gets_a_folder_of_its_own(opened, tmp_path):
    at = opened()
    assert at.sidebar.selectbox[0].value == "A new dam" and "Start a new dam" in [s.value for s in at.subheader]
    at.text_input[[t.label for t in at.text_input].index("Dam name")].input("Étang du Moulin #2")
    for box, v in zip(at.number_input, (44.5, -73.2)):
        box.set_value(v)
    at.run()
    next(b for b in at.button if b.label == "Start").click().run()
    f = tmp_path / "Etang-du-Moulin-2" / "project.yaml"
    assert not at.exception and f.exists() and at.sidebar.selectbox[0].value == str(f)
    assert at.sidebar.selectbox[0].options[0] == "Étang du Moulin #2 (Etang-du-Moulin-2)" and "Guided setup" in at.header[0].value
    assert "Start a new dam" not in [s.value for s in at.subheader]


def test_a_dam_with_an_id_is_begun_once(opened, tmp_path, monkeypatch):
    monkeypatch.setattr("openeap.data.nid.fetch_inventory", lambda i, folder: NID)
    at = opened()
    for _ in range(2):
        at.sidebar.selectbox[0].set_value("A new dam").run()
        at.text_input[[t.label for t in at.text_input].index("National Inventory of Dams ID")].input("md00046 ").run()
        next(b for b in at.button if b.label == "Start from the NID record").click().run()
        assert not at.exception and at.sidebar.selectbox[0].value == str(tmp_path / "MD00046" / "project.yaml")
    assert any("MD00046 is on your list already" in s.value for s in at.success) and len(list(tmp_path.glob("*/project.yaml"))) == 1


def test_it_opens_the_dam_that_was_worked_on_last_and_nothing_typed_goes_along_to_another(opened, tmp_path):
    a, b = a_dam(tmp_path / "mydam", "Mill Pond", 1e9), a_dam(tmp_path / "upper", "Upper Pond", 1.1e9)
    a_dam(tmp_path / "openeap-selftest", "Hurricane Creek", 1.2e9)
    (tmp_path / "openeap-selftest" / "project.yaml").write_text((tmp_path / "openeap-selftest" / "project.yaml").read_text().replace("Hurricane Creek Emergency Action Plan", "OpenEAP self-test"))
    (tmp_path / "website").mkdir()
    (tmp_path / "website" / "project.yaml").write_text("name: something else\n")
    (tmp_path / "slip").mkdir()
    (tmp_path / "slip" / "project.yaml").write_text("dam:\n  name: Needwood: the lake\n")
    at = opened()
    box = at.sidebar.selectbox[0]
    assert box.options == ["Mill Pond (mydam)", "slip", "Upper Pond (upper)", "A new dam", "A project file somewhere else"]
    assert box.value == str(tmp_path / "slip" / "project.yaml")  # the one written last
    box.set_value(str(a)).run()
    at.session_state["narrative"] = {"purpose": "drafted for Mill Pond"}
    at.session_state["skipped"] = ["dam.height_ft"]
    at.sidebar.selectbox[0].set_value(str(b)).run()
    assert not at.exception and "narrative" not in at.session_state and at.session_state["skipped"] == []


def test_a_project_file_that_was_named_is_the_one(opened, tmp_path, monkeypatch):
    a_dam(tmp_path / "mydam", "Mill Pond", 1e9)
    named = tmp_path / "study" / "mill.yaml"
    monkeypatch.setenv("OPENEAP_PROJECT", str(named))
    at = opened()
    assert at.sidebar.selectbox[0].value == "A project file somewhere else" and at.sidebar.text_input[0].value == str(named)
    E.Draft.new(named, "Mill Pond", 39.0, -77.0).save()
    at = opened()
    assert at.sidebar.selectbox[0].value == str(named) and "Mill Pond (study)" in at.sidebar.selectbox[0].options
