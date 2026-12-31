"""The box on Run and review that compares the river of the model with FEMA's levels."""

import json

import pytest

from openeap.hec import fema_check, session
from test_longer import button, dam, fake, ran, researched, words  # noqa: F401

SCRIPT = """
import streamlit as st
from pathlib import Path
from openeap import web_fema
from openeap.hec import session as HS
from openeap.pipeline import Run, stage_hydraulics
from openeap.project import Project

path = Path(st.session_state["file"])
p = Project.load(path)
r = Run(p, Path(p.root) / "out", offline=True)
HS.prepare(r)
stage_hydraulics(r)
web_fema.box(path, r)
st.write(" | ".join(c.message for c in r.reports["hydraulics"].checks if c.id in ("hydraulics.fema_validation", "hydraulics.validated")))
"""


@pytest.fixture
def shown(dam, fake, monkeypatch):  # noqa: F811
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    ran(dam)
    began = []
    monkeypatch.setattr(session, "start_fema", lambda path, outdir, model=None, whose="fema", way="": began.append(way or (model if model is None else (model, whose))))
    monkeypatch.setattr(fema_check, "river_mark", lambda r, built=0: f"way {built}" if built else "now")

    def show(diffs=None, mark="now"):
        if diffs is not None:
            rows = [{"way": "1d", "xs": str(i), "river_mile": 1.0 + i, "fema_ft": 100.0, "model_ft": 100.0 + d, "diff_ft": d} for i, d in enumerate(diffs)]
            to = dam.path.parent / "out" / "hec" / "ras" / fema_check.CHECKED
            to.write_text(json.dumps({"mark": mark, "when": "", "method": "1d", "stream": "", "source": "", "their_model": True, "sections": len(rows), "table": rows}))
        at = AppTest.from_string(SCRIPT, default_timeout=90)
        at.session_state["file"] = str(dam.path)
        at.run()
        assert not at.exception, at.exception
        return at

    show.began = began
    return show


def test_nothing_is_validated_before_somebody_compares(shown):
    at = shown()
    assert "These floods are not validated" in words(at) and "at least 80% of the cross sections" in words(at)
    button(at, "fema-go").click().run()
    assert shown.began == [None]


def test_the_words_follow_the_comparison(shown):
    said = words(shown((0.1, -0.4, 0.2, 0.1, 3.0)))
    assert "in 1D 4 of 5 sections (80%) within 0.5 ft" in said and "the largest difference +3.0 ft at mile 5.0" in said and "confirms the river in this model" in said and "FEMA's own model" in said and "Validated model" in said
    said = words(shown((0.1, -4.0, 0.2, 0.6, 0.1)))
    assert "3 of 5 sections" in said and "the largest difference -4.0 ft" in said and "not validated" in said and "Screening model, not validated" in said
    said = words(shown((0.1, -0.4, 0.2), "before"))
    assert "of an older version of the model" in said and "The ground, the channel," in said and "no longer counts" in said and "not validated" in said
    said = words(shown((0.1, -0.4, 0.2), "way 1"))
    assert "An older OpenEAP compared this model with FEMA's levels, and this one builds it in another way, so that comparison no longer counts. Compare again." in said and "The ground, the channel," not in said


def test_how_much_of_the_flow_still_fills_the_valley():
    from types import SimpleNamespace as N

    import numpy as np

    mesh = N(low=np.array([0.0, 5.0, 9.0]), area=np.array([3600.0, 7200.0, 3600.0]))
    r = N(t_hr=np.array([0.0, 1.0, 2.0]), wse=np.array([[2.0, 5.0, np.nan], [3.0, 5.0, np.nan], [4.0, 6.0, 9.0]]), mesh=mesh)
    assert fema_check.filling(r) == pytest.approx(1.0 + 2.0)  # a foot more over 3,600 and over 7,200 square feet in an hour; the third cell is dry
    assert fema_check.filled(r) == pytest.approx(0.5 * (4.0 + 2.0))


def test_a_model_of_ones_own_without_flows_gets_femas(tmp_path, monkeypatch):
    """The steady flow file that OpenEAP writes for it reads back with FEMA's flow at every section, changed where FEMA changes it."""
    from types import SimpleNamespace as N

    import numpy as np

    from openeap.hec import their_model as T

    def section(rs, y):
        return T.TheirSection(rs, np.array([[-50.0, y], [50.0, y]]), np.array([0.0, 100.0]), np.array([1.0, 1.0]), (40.0, 60.0), [(0.0, 0.04)], (100.0, 100.0, 100.0), [rs])

    mine = [T.TheirReach("Long Creek", "Main", [section(str(400 - k * 100), -100.0 * (k + 1)) for k in range(4)], np.array([[0.0, 0.0], [0.0, -500.0]]))]
    monkeypatch.setattr(fema_check, "projection", lambda epsg: N(transform=lambda x, y: (np.asarray(x), np.asarray(y))))
    monkeypatch.setattr(fema_check.Reach, "of", lambda run: N(line=[(0.0, 0.0), (0.0, -500.0)], area_at=lambda m: 1.0))
    monkeypatch.setattr(fema_check, "folder", lambda run: tmp_path)
    monkeypatch.setattr(T, "read", lambda g: mine)
    monkeypatch.setattr(T, "coordinates", lambda *a: 0)
    monkeypatch.setattr(T, "moved", lambda r, *a: r)
    study = fema_check.Study("Long Creek", "", [fema_check.StudySection(str(k), 10.0, flow=q, line=[[-60.0, y], [60.0, y]]) for k, (y, q) in enumerate(((-110.0, 1000.0), (-190.0, 1000.0), (-310.0, 2500.0), (-390.0, 2500.0)))])
    f = fema_check._flow_file(None, study, tmp_path / "x.g01", 2264)
    assert [T.discharges(f, mine)[id(x.body)] for x in mine[0].sections] == [1000.0, 1000.0, 2500.0, 2500.0]


def test_the_page_looks_for_femas_model_and_takes_it_only_after_a_yes(shown, monkeypatch):
    from openeap.hec import fema_model

    at = shown()
    assert "OpenEAP can look for it in FEMA's Engineering Library" in words(at)
    button(at, "fema-find").click().run()
    found = {"studies": [], "tried": [], "models": [], "files": 0, "left": 0}
    monkeypatch.setattr(fema_model, "last", lambda run: found)
    monkeypatch.setattr(fema_model, "in_words", lambda d, limits: "What was found.")
    at = shown()
    assert "What was found." in words(at) and not [b for b in at.button if b.key == "fema-take"]
    monkeypatch.setattr(fema_model, "best", lambda d: {"validated": True})
    at = shown()
    assert "The next HEC-RAS run does that by itself." in words(at)
    button(at, "fema-take").click().run()
    assert shown.began == ["find", "take"]
