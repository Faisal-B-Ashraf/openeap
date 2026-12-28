"""Results of another HEC-RAS model in the project, beside the floods that OpenEAP has computed itself (hec/brought_in.py)."""

import shutil
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from openeap import cli
from openeap.gates.core import Status
from openeap.guide.engine import Draft, autofill
from openeap.hec import brought_in, programs, ras_model, session
from openeap.pipeline import stage_breach, stage_hydraulics
from test_hec_models import PROG, dam, fake  # noqa: F401
from test_research import researched  # noqa: F401

EXPORTED = Path(__file__).parents[1] / "examples" / "lake_needwood" / "ras_results"


@pytest.fixture
def both(dam, fake, monkeypatch):  # noqa: F811
    """OpenEAP runs HEC-RAS in a project that takes its floods from a folder: made-up ones, as in the example. Gives what it said."""
    shutil.copytree(EXPORTED, dam.path.parent / "theirs")
    y = yaml.safe_load(dam.path.read_text())
    sources = {**(y.get("input_sources") or {}), "ras_results_dir": "file: theirs.zip"}
    dam.path.write_text(yaml.safe_dump({**y, "ras_results_dir": "theirs", "input_sources": sources}))
    d = Draft.load(dam.path)
    autofill(d)  # as the setup page does when it opens
    d.save()
    dam.hms_run(dam())
    monkeypatch.setattr(programs, "find_ras", lambda: PROG)
    real = ras_model.run_model
    monkeypatch.setattr(ras_model, "run_model", lambda r, say, prog: real(r, say, prog, http=object()))  # the lidar's stand-in
    said = []
    session.run_programs(dam.path, "ras", said.append, offline=True)
    return said


def check(dam, id):  # noqa: F811
    run = dam()
    assert session.prepare(run) == ""
    stage_breach(run)
    return next((c for c in stage_hydraulics(run).checks if c.id == id), None), run


def test_the_plan_goes_by_the_folder_and_openeap_says_so(dam, both):  # noqa: F811
    assert "takes its floods from the folder theirs. It holds made-up numbers" in both[-1] and "--own" in both[-1]
    c, run = check(dam, "hydraulics.two_results")
    assert c.status == Status.WARN and "not by the floods that OpenEAP has computed" in c.message and "approve this and say why" in c.message
    assert run.cache["ras"].meta["synthetic"]
    # the results of a real model
    f = dam.path.parent / "theirs" / "model.yaml"
    f.write_text(f.read_text().replace("synthetic: true", "synthetic: false"))
    assert "the results of another HEC-RAS model, which somebody brought in" in check(dam, "hydraulics.two_results")[0].message
    # a folder that has gone
    shutil.rmtree(f.parent)
    assert "that folder is not there. So the plan has no floods" in check(dam, "hydraulics.two_results")[0].message


def test_the_plan_takes_openeaps_own_floods(dam, both):  # noqa: F811
    r = CliRunner().invoke(cli.main, ["models", str(dam.path), "--own"])
    assert r.exit_code == 0 and "go by OpenEAP's own floods now. The files in theirs stay" in r.output, r.output
    y = yaml.safe_load(dam.path.read_text())
    assert "ras_results_dir" not in y and "ras_results_dir" not in y["input_sources"] and (dam.path.parent / "theirs" / "profiles.csv").exists()
    c, run = check(dam, "hydraulics.two_results")
    assert c is None and run.cache["ras"].meta["run_by"] == "OpenEAP"
    assert "already" in CliRunner().invoke(cli.main, ["models", str(dam.path), "--own"]).output


def test_nothing_is_said_without_floods_of_openeaps_own(dam, both):  # noqa: F811
    shutil.rmtree(ras_model.results(dam()))
    assert check(dam, "hydraulics.two_results")[0] is None


def test_the_page_asks_which_floods_count(dam, both, monkeypatch):  # noqa: F811
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("OPENEAP_PROJECT", str(dam.path))
    monkeypatch.setenv("OPENEAP_OFFLINE", "1")
    at = AppTest.from_file(str(Path(cli.__file__).with_name("webui.py")), default_timeout=60)
    at.session_state["path"] = str(dam.path)
    at.run()
    at.sidebar.radio[0].set_value("2. HEC models").run()
    assert not at.exception and any("takes its floods from the folder theirs" in w.value for w in at.warning)
    at.button(key="own-floods").click().run()
    assert not at.exception and any("own floods now" in s.value for s in at.success) and not any("from the folder theirs" in w.value for w in at.warning)
    assert "ras_results_dir" not in yaml.safe_load(dam.path.read_text()) and brought_in.beside(dam()) is None
