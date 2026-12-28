"""The spillway as the lidar shows it: the lowest way out of the reservoir over the ground."""

import copy
import json
from types import SimpleNamespace as NS

import pytest
from conftest import EX

from openeap import spillway as SP
from openeap.eap.build import _outlet
from openeap.gates import GateReport, Status
from openeap.guide import engine as E
from openeap.guide.catalog import load_catalog
from openeap.hydrology import Reservoir
from openeap.intake import place_spillway, project_from_nid
from openeap.plain import figures
from openeap.project import Dam, Outlet
from openeap.research.evidence import EvidenceLog

NID = json.loads((EX / "inputs" / "nid_MD00046.json").read_text())


def shape(out: float = 331.0, weir: float = 60.0, **kw) -> dict:
    """The lake stands at 320 ft NAVD88, the top of the dam at 337; 300 ft on the project's datum is 0."""
    return {"water_ft": 320.0, "lake": True, "crest_ft": 337.0, "rows": [[320.0, 10.0, 0.0], [330.0, 20.0, 150.0], [337.0, 30.0, 330.0]],
            "way_out": {"ft": out, "at": [-77.1, 39.1], "along_ft": 420, "up_ft": -30, "weir_ft": weir, **kw}}


def log(v) -> NS:
    fact = NS(value=v, source="USGS 3DEP lidar (bare earth)", url="https://elevation.nationalmap.gov", method="", origin="derived", key="reservoir.shape")
    return NS(first=lambda key: v if key == "reservoir.shape" else None, get=lambda key: [fact] if key == "reservoir.shape" else [], facts=[fact], proposals=[])


@pytest.fixture
def dam() -> dict:
    """A dam 37 ft high that lets out 1,707 cfs on record, and nobody wrote down how wide its spillway is."""
    inv = {**NID, "damHeight": 37, "maxDischarge": 1707, "spillwayWidth": None, "normalStorage": 72, "maxStorage": 516, "surfaceArea": 15, "damLength": 600}
    return {**project_from_nid(inv)[0]["dam"], "normal_pool_elev_ft": 20.0}


def way(dam: dict, v: dict, offset=300.0):
    return SP.way(log(v), NS(**dam), offset)


def test_a_spillway_without_a_crest_on_record_goes_to_the_lowest_way_out(dam):
    """With its crest at the normal pool the storm's water ran off too early: at 8 of 51 dams the design flood stayed below the top of the dam, and goes over it with the spillway where the lidar shows it."""
    said = place_spillway(dam, way(dam, shape()))
    o = dam["outlets"][0]
    assert o["crest_elev_ft"] == 31.0 and said.startswith("Spillway: crest moved from ") and said.endswith(f" to 31 ft (the lowest way out of the reservoir in the lidar), length {figures(o['length_ft'])} ft")
    assert Reservoir(Dam(**dam)).outflow(37.0) == pytest.approx(1707, abs=10)
    assert o["source"].count("it is taken as") == 1 and f"{o['length_ft']} ft long with its crest at the lowest way out of the reservoir in the lidar (31.0 ft)" in o["source"]
    assert place_spillway(dam, way(dam, shape())) == ""  # once is enough
    assert "to 30 ft" in place_spillway(dam, way(dam, shape(out=330.0)))  # it follows a research that sees it better
    assert "to 32.56 ft (the usual height of such spillways)" in place_spillway(dam, None) and dam["outlets"][0]["crest_elev_ft"] == 32.56  # and goes back when the lidar no longer shows one
    assert Reservoir(Dam(**dam)).outflow(37.0) == pytest.approx(1707, abs=10)


def spillway(pool=20.0, **record) -> dict:
    """The spillway of a dam 37 ft high without a width on record, once somebody has given the normal pool (None: nobody has)."""
    inv = {**NID, "damHeight": 37, "maxDischarge": 1707, "spillwayWidth": None, "normalStorage": 72, "maxStorage": 516, "surfaceArea": 15, "damLength": 600, **record}
    d = {**project_from_nid(inv)[0]["dam"], "normal_pool_elev_ft": pool}
    place_spillway(d)
    return d


def test_where_spillways_usually_stand():
    """OpenEAP put a spillway of unknown level at the normal pool. That is where the inlet of a pipe stands, and the storm ran off before it filled the reservoir."""
    for pool in (20.0, None):
        o, = spillway(pool)["outlets"]
        assert o["crest_elev_ft"] == 32.56 and "with its crest at the usual height of such spillways (32.56 ft)" in o["source"] and SP.passes([o], 37.0) == pytest.approx(1707, abs=10)
    inv = {**NID, "damHeight": 37, "maxDischarge": 1707, "spillwayWidth": None, "normalStorage": 72, "maxStorage": 516, "surfaceArea": 15, "damLength": 600}
    assert project_from_nid(inv)[0]["dam"]["outlets"][0]["crest_elev_ft"] == 32.56  # from the first draft on
    crest = lambda **record: spillway(**record)["outlets"][0]["crest_elev_ft"]  # noqa: E731
    assert crest(pool=34.0) == 34.0 == SP.usual(34.0, 0.0, 37.0, 569.0, 600.0)  # never below the normal pool
    assert crest(damLength=120) == pytest.approx(37 - (1707 / 3 / 40) ** (2 / 3), abs=0.01)  # not longer than a third of the dam
    assert crest(maxDischarge=100) == 20.0  # the inlet of a pipe
    assert crest(spillwayTypeId=1) == 20.0 and crest(spillwayTypeId=3) == 32.56  # gates open before the water stands that high
    by_width = pytest.approx(37 - (1707 / 120) ** (2 / 3), abs=0.01)
    assert crest(pool=None, spillwayWidth=40, spillwayTypeId=3, normalStorage=440) == by_width  # an open one holds no water back above its crest
    assert crest(pool=None, spillwayWidth=40, spillwayTypeId=1, normalStorage=440) == pytest.approx(37 * (440 / 516) ** (1 / 3), abs=0.01)  # gates do, and over their sill the lake would run out of the models
    assert crest(primaryDamTypeId=9) == 20.0 and crest(normalStorage=510) == 20.0  # the river runs over a wall, and one number for both volumes tells nothing


def test_an_assumed_spillway_does_not_hold_the_pool_down():
    """At a dam in North Carolina the pool stood at 26.0 ft, where OpenEAP itself had put the spillway, "because such a spillway holds no water back above its crest". By the volumes on record it stands at 30.4."""
    d = spillway(None, damHeight=32.5, normalStorage=92, maxStorage=112, surfaceArea=10, maxDischarge=346, damLength=280)
    r = Reservoir(Dam(**d))
    assert r.dam.normal_pool_elev_ft == pytest.approx(32.5 * (92 / 112) ** (1 / 3), abs=0.01) and d["outlets"][0]["crest_elev_ft"] == pytest.approx(r.dam.normal_pool_elev_ft, abs=0.01)
    d["stage_storage"] = [[0.0, 0.0], [25.0, 80.0], [27.0, 92.0], [32.5, 130.0]]  # measured since then: the pool follows the table, and the spillway follows the pool or its usual height
    place_spillway(d)
    assert Reservoir(Dam(**d)).dam.normal_pool_elev_ft == pytest.approx(27.0) and d["outlets"][0]["crest_elev_ft"] == pytest.approx(28.6)
    for flow in (1707, 100):  # a spillway and the inlet of a pipe, both of them below the pool that other volumes on record then give
        d = {**spillway(None, maxDischarge=flow), "normal_storage_acft": 440.0}
        assert Reservoir(Dam(**d)).dam.normal_pool_elev_ft == pytest.approx(d["outlets"][0]["crest_elev_ft"])
        place_spillway(d)
        assert d["outlets"][0]["crest_elev_ft"] == pytest.approx(37 * (440 / 516) ** (1 / 3), abs=0.01) == Reservoir(Dam(**d)).dam.normal_pool_elev_ft


@pytest.mark.parametrize("v", [shape(weir=5.0), shape(weir=900.0), shape(out=320.3), shape(out=336.8), shape(weir=0.0), {**shape(), "lake": False}])
def test_a_low_place_that_is_not_the_spillway_on_record(dam, v):
    """Far too narrow or far too wide for the discharge on record, also at the level of the lake, or level with the top of the dam, or seen where the lidar shows no lake."""
    place_spillway(dam, way(dam, v))
    assert dam["outlets"][0]["crest_elev_ft"] == 32.56


@pytest.mark.parametrize("out", [319.5, 320.3, 320.8])
def test_a_spillway_that_the_lake_runs_over(dam, out):
    """At one dam in five the way out lies at the level of the lake. OpenEAP kept quiet about it and put the spillway at 88% of the dam's height."""
    w = way(dam, shape(out=out, weir=12.0))
    assert w.lake and w.crest_ft == 20.0 and w.navd88_ft == 320.0 and w.passes_cfs == pytest.approx(2.6 * 12 * 17**1.5)
    assert w.says() == "the lowest way out of the reservoir over the ground at 20.0 ft (320.0 ft NAVD88), the level of the lake itself, about 420 ft to the left of the dam's middle, 120 ft past its end, about as wide as a level weir of 12 ft"
    assert "to 20 ft (the lowest way out of the reservoir in the lidar)" in place_spillway(dam, w)
    assert Reservoir(Dam(**dam)).outflow(37.0) == pytest.approx(1707, abs=10)
    c, = checks({**dam, "outlets": []}, shape(out=out))
    assert c.status == Status.WARN and "the level of the lake itself" in c.message and "and the project has no spillway" in c.message
    assert way({**dam, "normal_pool_elev_ft": 20.5}, shape(out=out)).crest_ft == 20.5  # the pool stands a little higher than the lake did that day: the same level
    drawn = {**dam, "normal_pool_elev_ft": 26.0}
    assert way(drawn, shape(out=out)) is None  # the lake was drawn down, and what it runs through is no spillway at the normal pool
    assert way(drawn, shape(out=325.0)).crest_ft == 25.0 and not way(drawn, shape(out=325.0)).lake  # a way out above that lake counts, whatever the pool on record
    low = {**dam, "normal_pool_elev_ft": None, "surface_area_acres": 25.0, "normal_storage_acft": 420.0, "max_storage_acft": 600.0}
    assert way(low, shape(out=out)) is None and way({**low, "surface_area_acres": 10.0}, shape(out=out)).crest_ft == 20.0  # and so by what the record says of that pool


def test_somebodys_own_spillway_stays(dam):
    w = way(dam, shape())
    for own in ({"length_ft": 60.0}, {"crest_elev_ft": 25.0}, {"source": "user"}):
        mine = {**dam, "outlets": [{**dam["outlets"][0], **own}]}
        assert place_spillway(mine, w) == ""
    inv = {**NID, "damHeight": 37, "maxDischarge": 1707, "spillwayWidth": 40, "normalStorage": 72, "maxStorage": 516, "surfaceArea": 15}
    by_width = {**project_from_nid(inv)[0]["dam"], "normal_pool_elev_ft": 20.0}
    assert place_spillway(by_width, w) == ""  # the width on record can be right: its crest follows from it


def test_the_draft_tells_an_estimated_spillway_from_one_on_record():
    """The draft's table about the dam gave a crest that OpenEAP had worked out like one from the dam's papers."""
    told = lambda d, **own: _outlet(Outlet(**{**d["outlets"][0], **own}), 37.0)  # noqa: E731
    by = "estimated from the largest discharge on record, 1,707 cfs"
    assert told(spillway()) == f"crest 32.6 ft, length 61 ft (both {by})"
    assert told(spillway(spillwayWidth=60)) == f"crest 32.5 ft ({by}), length 60 ft"  # the inventory has the width
    for own in ({"length_ft": 80.0}, {"crest_elev_ft": 31.0, "length_ft": 80.0}, {"length_ft": 80.0, "source": "user"}):  # numbers that somebody has entered
        for d in (spillway(), spillway(spillwayWidth=60)):
            assert told(d, **own).endswith(" ft, length 80 ft") and "estimated" not in told(d, **own)


def test_where_the_way_out_is(dam):
    w = way(dam, shape())
    assert w.crest_ft == 31.0 and not w.lake and w.passes_cfs == pytest.approx(2.6 * 60 * 6**1.5)
    assert w.says() == "the lowest way out of the reservoir over the ground at 31.0 ft (331.0 ft NAVD88), about 420 ft to the left of the dam's middle, 120 ft past its end, about as wide as a level weir of 60 ft"
    assert "center=39.100000%2C-77.100000" in w.link
    assert way(dam, shape(), None).crest_ft == 31.0  # without a datum the two tops of the dam are the same level
    assert way({**dam, "normal_pool_elev_ft": 31.0}, shape()) == w  # the normal pool stands higher than the lake did that day, and right at that spillway
    high = {**dam, "normal_pool_elev_ft": 33.0}
    assert way(high, shape()) == w and place_spillway(copy.deepcopy(high), w) == place_spillway(copy.deepcopy(high)) != ""  # no open spillway holds that pool
    assert SP.way(None, NS(**dam), 300.0) is None


def test_a_way_out_far_below_the_top_can_be_damage(dam):
    """West Fork Kickapoo 1 in Wisconsin (WI00418): the flood of August 2018 cut a channel beside the dam, 36 ft below its top. OpenEAP asked whether that is the spillway, and no more."""
    w = way(dam, shape(out=321.5))
    assert w.deep and "it can also be damage, or a gap from work on the dam" in w.doubt
    c, = checks({**dam, "outlets": []}, shape(out=321.5))
    assert w.doubt in c.message and way(dam, shape()).doubt == "" and "damage" not in checks({**dam, "outlets": []}, shape())[0].message
    assert not way({**dam, "normal_pool_elev_ft": None}, shape(out=320.2)).deep  # the lake itself runs off there


def test_no_channel_beside_a_dam_that_the_river_runs_over(dam):
    """The lake stands as high as the wall that the lidar shows, and the rest of the dam is higher: then the water runs over the dam itself, whatever low ground there is beside it."""
    v = {**shape(out=336.9), "water_ft": 335.5}
    facts = {"reservoir.shape": v, "project.datum_offset_ft": 300.0, "reservoir.water_surface_project_datum_ft": 35.5, "reservoir.water_surface_navd88_ft": 335.5}
    assert SP.way(NS(first=facts.get), NS(**dam), 315.5) is None
    assert SP.way(NS(first={**facts, "reservoir.water_surface_project_datum_ft": 20.0}.get), NS(**dam), 315.5).crest_ft == 21.4


def checks(dam: dict, v: dict, sources: dict = {}) -> list:
    from openeap.pipeline import _way_out_check

    run = NS(project=NS(dam=Dam(**dam), datum_offset_ft=300.0, input_sources=sources), evidence=lambda: log(v))
    rep = GateReport("intake")
    _way_out_check(run, rep)
    return rep.checks


def test_the_gate_holds_the_projects_spillway_against_it(dam):
    place_spillway(dam, way(dam, shape()))
    c, = checks(dam, shape())
    assert c.status == Status.PASS and "begins at 31.0 ft" in c.message
    c, = checks({**dam, "outlets": []}, shape())
    assert c.status == Status.WARN and "and the project has no spillway" in c.message and "google.com/maps" in c.reference
    c, = checks({**dam, "outlets": [{"name": "Chute", "crest_elev_ft": 34.0, "length_ft": 100.0}]}, shape())
    assert c.status == Status.WARN and "the project's lowest spillway begins 3.0 ft higher" in c.message
    pipe = {"name": "Riser", "crest_elev_ft": 20.0, "length_ft": 2.0}
    c, = checks({**dam, "outlets": [pipe]}, shape())
    assert c.status == Status.WARN and "often that of a pipe alone" in c.message
    c, = checks({**dam, "outlets": [pipe]}, shape(), {"dam.outlets#reviewed": "kept over the official value: a farm road"})
    assert c.status == Status.INFO and "a farm road" in c.message
    assert not checks({**dam, "outlets": [{"name": "Chute", "crest_elev_ft": 25.0, "length_ft": 40.0}]}, shape())  # lower and as large: the lidar's grid doesn't show every chute
    assert not checks({**dam, "outlets": [{"name": "Chute", "crest_elev_ft": 34.0, "length_ft": 100.0}]}, shape(weir=5.0))  # a notch beside it that lets out hardly anything


def draft(folder, **record) -> tuple:
    """A dam in the guided setup after the research, and what it says about the spillway."""
    inv = {**NID, "damHeight": 37, "maxDischarge": None, "spillwayWidth": None, "normalStorage": 72, "maxStorage": 516, "surfaceArea": 15, "damLength": 600, **record}
    d = E.Draft.from_nid(folder / "project.yaml", "MD00046", fetch=lambda i: inv)
    d.record("dam.normal_pool_elev_ft", 20.0, "user: drawings")
    ev = EvidenceLog.load(d.root / "research" / "facts.json")
    ev.add(key="reservoir.shape", value=shape(), units="", source="USGS 3DEP lidar (bare earth)", url="https://elevation.nationalmap.gov", origin="derived")
    ev.save()
    E.autofill(d)
    return d, state(d)


def state(d):
    return next(s for s in E.assess(d) if s.req.path == "dam.outlets")


def test_the_setup_offers_a_channel_that_no_record_has(tmp_path):
    """31% of the dams on record have no discharge, and some have that of a pipe alone."""
    req = load_catalog().get("dam.outlets")
    d, s = draft(tmp_path / "none")
    assert s.status == "suggested" and s.ask and d.get("dam.outlets") is None and s.message.startswith("No record gives the spillway. The lidar shows the lowest way out") and s.message.endswith("is it the spillway?")
    assert E.fmt(s.suggestions[0].value) == "Spillway, 60 ft long with its crest at 31 ft" and "lets out about 2,293 cfs" in s.suggestions[0].note
    E.accept_suggestion(d, req, s.suggestions[0])
    o, = d.get("dam.outlets")
    assert o["source"].startswith("measured in the USGS 3DEP lidar: the lowest way out") and state(d).status == "done"

    d, s = draft(tmp_path / "pipe", maxDischarge=40)  # what the pipe lets out
    assert s.status == "conflict" and s.ask and "what a pipe or a small weir lets out" in s.message and "is it a spillway of this dam" in s.message
    two = s.suggestions[0].value
    assert [x["name"] for x in two] == ["Spillway", "Auxiliary spillway"] and [x["crest_elev_ft"] for x in two] == [20.0, 31.0]
    E.keep_value(d, req, "a farm road")
    s = state(d)
    assert not s.ask and len(d.get("dam.outlets")) == 1
    c, = checks({**d.data["dam"], "outlets": d.get("dam.outlets")}, shape(), d.sources)  # the run knows of the decision
    assert c.status == Status.INFO and "Kept as it is: confirmed in guided setup (a farm road)" in c.message

    d, s = draft(tmp_path / "record", maxDischarge=1707)  # goes with the channel: filled in without a question
    assert not s.ask and d.get("dam.outlets")[0]["crest_elev_ft"] == 31.0 and "lowest way out of the reservoir in the lidar" in d.sources["dam.outlets"]


def test_a_normal_pool_is_asked_for_again_when_a_lower_spillway_comes_in(tmp_path):
    """UT00280: the pool was put at 83.4 ft, then setup offered an open spillway at 75.1 ft. The run took both for decided, although the lake can't stand there."""
    pool, spillways = (load_catalog().get(p) for p in ("dam.normal_pool_elev_ft", "dam.outlets"))
    at = lambda d: next(s for s in E.assess(d) if s.req is pool)  # noqa: E731
    for pipe in (40, None):  # with the discharge of a pipe on record, and without any
        d, s = draft(tmp_path / str(pipe), maxDischarge=pipe)
        assert "asks for the normal pool" not in s.message
        E.set_value(d, pool, "34")
        E.autofill(d)
        s = state(d)
        assert s.ask and "stands at 34 ft in the project, 3.0 ft above it" in s.message and "asks for the normal pool once more" in s.message and not at(d).ask
        E.accept_suggestion(d, spillways, s.suggestions[0])
        assert at(d).ask and at(d).status == "conflict" and "An open spillway lets the 3.0 ft of water between them run off" in at(d).message
        E.keep_value(d, pool, "boards on its crest")
        assert not at(d).ask
        d.record("dam.outlets", d.get("dam.outlets"), "user: looked at again")
        assert not at(d).ask  # nothing new


def test_the_page_and_the_terminal_ask_about_it(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    import yaml
    from pathlib import Path

    from click.testing import CliRunner
    from streamlit.testing.v1 import AppTest

    import openeap
    from openeap.cli import main

    d, _ = draft(tmp_path / "page", maxDischarge=40)
    d.save()
    monkeypatch.setenv("OPENEAP_OFFLINE", "1")
    monkeypatch.setenv("OPENEAP_PROJECT", str(d.path))
    at = AppTest.from_file(str(Path(openeap.__file__).with_name("webui.py")), default_timeout=60).run()
    at.session_state["focus"] = "dam.outlets"
    at.run()
    assert not at.exception, at.exception
    assert "What the lidar shows" in [t.label for t in at.tabs]
    assert any("Auxiliary spillway, 60 ft long with its crest at 31 ft" in m.value and "[The place on an aerial photo](https://www.google.com/maps" in m.value for m in at.markdown)
    at.button(key="use-dam.outlets-0").click().run()
    assert not at.exception and [o["length_ft"] for o in yaml.safe_load(d.path.read_text())["dam"]["outlets"]] == [pytest.approx(0.2, abs=0.1), 60.0]

    d, _ = draft(tmp_path / "terminal")
    d.save()
    out = CliRunner().invoke(main, ["setup", str(d.path), "--no-research"], input="s\n" * 12 + "q\n").output
    assert "No record gives the spillway. The lidar shows the lowest way out" in out and "The place on an aerial photo: https://www.google.com/maps" in out, out[-3000:]
