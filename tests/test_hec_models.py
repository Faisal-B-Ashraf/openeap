"""HEC-HMS and HEC-RAS run by OpenEAP: the variable lists, the model files, the runs and what comes back.
The programs themselves are stood in for here (fake_ras.py); test_hec_live.py runs the real ones."""

import csv
import ctypes
import json
import re
import shutil
import types
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import shapely
import shapely.affinity
import shapely.ops
import yaml
from click.testing import CliRunner
from shapely.geometry import LineString, Point, Polygon, shape

import fake_ras
import test_research as TR
import valley
from openeap.cli import main
from openeap.eap import words
from openeap.gates import GateReport, Status, mark
from openeap.hec import ground, hms_model, programs, ras_cover, ras_files, ras_mesh, ras_model, ras_read, ras_run, ras_scene, session, timing
from openeap.hec import ras_settings as RS
from openeap.hec import settings as HV
from openeap.pipeline import Run, stage_breach, stage_hydraulics, stage_hydrology
from openeap.project import Project
from test_research import researched  # noqa: F401 - the fixture

ATLAS = Path(__file__).resolve().parents[1] / "examples" / "lake_needwood" / "inputs" / "atlas14_39.114_-77.1295.csv"
PROG = programs.Program("HEC-RAS", programs.RAS_URL, "OPENEAP_RAS", (6, 0), Path("."), "6.2")


def dem(area, epsg, step, http, say=lambda s: None, workers=4):
    """The test dam's valley as a terrain grid."""
    from pyproj import Transformer

    step = 10.0
    x0, y0, x1, y1 = area.bounds
    X, Y = np.meshgrid(np.arange(x0, x1, step) + step / 2, np.arange(y1, y0, -step) - step / 2)
    lon, lat = Transformer.from_crs(epsg, 4326, always_xy=True).transform(X.ravel(), Y.ravel())
    z = TR.dem_ft(lon, lat).reshape(X.shape)
    return ground.Ground(z.astype("float32"), x0, y1, step, epsg)


@pytest.fixture
def dam(researched, tmp_path, monkeypatch):  # noqa: F811
    """The research test dam with a spillway and a storm, HEC-HMS already run (OpenEAP's own routing stands in for it)."""
    y = yaml.safe_load((tmp_path / "project.yaml").read_text())
    shutil.copy(ATLAS, tmp_path / "atlas14.csv")
    y["hydrology"] = dict(pmp_24hr_in=35.0, pmp_source="test", lag_hr=1.5, curve_number=75, timestep_min=5, atlas14_csv="atlas14.csv", hazard_profile="fema_p94")
    y["dam"].update(normal_pool_elev_ft=30.0, outlets=[dict(name="Spillway", crest_elev_ft=30, length_ft=120, coefficient=3.0, source="test")])
    y["models"] = {"ras": {"method": "2d", "roads": "blocked"}}  # the user's answer to "1D or 2D?"
    (tmp_path / "project.yaml").write_text(yaml.safe_dump(y))
    monkeypatch.setattr(ground, "fetch", dem)

    def hms_run(run):
        """What HEC-HMS would leave behind for today's inputs."""
        stage_hydrology(run)
        rr, ss = run.cache["sdf_routing"], run.cache["side_streams"]
        out = hms_model.folder(run)
        out.mkdir(parents=True, exist_ok=True)
        col = {"inflow": rr.inflow, "outflow": rr.outflow, "elev": rr.elev, "storage": rr.storage_acft}
        for r in ss["rows"]:
            q = ss["hydrographs"].get(f"{r['name']} (RM {r['river_mile']:g})")
            if q is not None:
                col[f"side:{r['comid']}"] = q
        n = min(len(v) for v in col.values())
        (out / "results.json").write_text(json.dumps({k: {"hr": list(map(float, rr.t_hr[:n])), "values": list(map(float, v[:n]))} for k, v in col.items()}))
        (out / "openeap_inputs.json").write_text(json.dumps({"fingerprint": hms_model.fingerprint(hms_model.plan(run)), "version": "4.13"}))
        stage_hydrology(run)
        stage_breach(run)
        return run

    def fresh():
        return Run(Project.load(tmp_path / "project.yaml"), tmp_path / "out", offline=True)

    fresh.hms_run = hms_run
    fresh.path = tmp_path / "project.yaml"
    return fresh


@pytest.fixture
def fake(monkeypatch):
    """Ras.exe stood in for by fake_ras.write."""
    made = {}
    real = ras_model.write_model

    def write_model(*a, **k):
        out = real(*a, **k)
        made["built"], made["plans"] = out[0], out[1]
        return out

    monkeypatch.setattr(ras_model, "write_model", write_model)
    monkeypatch.setattr(ras_run, "make_terrain", lambda *a, **k: None)

    def compute(prog, prj, i, limit, say):
        f, pl = prj.with_suffix(f".p{i:02d}"), made["plans"][i - 1]
        a, b, c, d = re.search(r"Simulation Date=(\w+),(\d+),(\w+),(\d+)", f.read_text()).groups()
        first, last = (datetime.strptime(day, "%d%b%Y") + timedelta(hours=int(h[:2]), minutes=int(h[2:])) for day, h in ((a, b), (c, d)))
        return fake_ras.write(prj.with_suffix(f".p{i:02d}.hdf"), made["built"].of(pl.sid), replace(pl, hours=(last - first).total_seconds() / 3600), prj.with_suffix(f".g{pl.geometry:02d}.hdf"))

    monkeypatch.setattr(ras_run, "compute", compute)
    monkeypatch.setattr(ras_run, "property_tables", lambda prog, g: fake_ras.tables(g))
    return made


# ------------------------------------------------------------------ the variable lists


def test_every_variable_has_a_value_and_a_reason_and_can_be_changed_back(dam):
    run = dam.hms_run(dam())
    for s in HV.sheets(run):
        assert len({v.key for v in s.vars}) == len(s.vars) > 25
        for v in s.vars:
            assert v.why.strip() and v.label, v.key
            assert v.value is not None and not v.changed, v.key
            if v.kind == "choice":
                assert v.value in v.choices, (v.key, v.value)
            if v.kind == "number":
                assert (v.low is None or v.value >= v.low) and (v.high is None or v.value <= v.high), (v.key, v.value)
    keys = {v.key for v in session.sheet(run, "ras").vars}
    assert {"cell_ft", "step_s", "equation", "manning_n", "sdf_bottom_width_ft", "sunny_day_formation_hr", "outlet_slope"} <= keys
    assert {"hydrology.storm_method", "hydrology.lag_hr", "loss_method", "side_458_cn"} - {v.key for v in session.sheet(run, "hms").vars} <= {"side_458_cn"}


def test_a_change_is_saved_and_undone(dam):
    run = dam.hms_run(dam())
    said = session.edit(dam.path, run, "ras", {"cell_ft": "75", "Manning's n, one value": 0.1})
    assert said[0].startswith("Cell size: 75 ft (suggested")
    y = yaml.safe_load(dam.path.read_text())
    assert y["models"]["ras"] == {"method": "2d", "roads": "blocked", "cell_ft": 75, "manning_n": 0.1}
    s = session.sheet(dam.hms_run(dam()), "ras")
    assert s.get("cell_ft") == 75 and {v.key for v in s.changed} == {"cell_ft", "manning_n"}
    v = s.var("cell_ft")
    assert v.why.startswith(f"{v.suggested:g} ft gives about") and "; your 75 ft gives about" in v.why  # "OpenEAP's reason for its own number" had the cells of the user's
    # a project input: the change goes into the project itself, with who made it, and the old value comes back
    session.edit(dam.path, dam.hms_run(dam()), "hms", {"hydrology.curve_number": "80"})
    p = Project.load(dam.path)
    assert p.hydrology.curve_number == 80 and p.input_sources["hydrology.curve_number"].startswith("user: changed on the HEC-HMS")
    session.edit(dam.path, dam.hms_run(dam()), "hms", {"hydrology.curve_number": None})
    session.edit(dam.path, dam.hms_run(dam()), "ras", {"cell_ft": None, "manning_n": None})
    y = yaml.safe_load(dam.path.read_text())
    assert y["hydrology"]["curve_number"] == 75 and y["models"] == {"ras": {"method": "2d", "roads": "blocked"}}


def test_a_pipe_stands_on_the_list_with_its_flow(dam):
    """The length of the weir that stands for it follows, so only the flow can be changed."""
    y = yaml.safe_load(dam.path.read_text())
    y["dam"]["outlets"].append(dict(name="Riser", crest_elev_ft=30.0, flow_at_top_cfs=150.0, source="drawings"))
    dam.path.write_text(yaml.safe_dump(y))
    s, height = session.sheet(dam(), "hms"), Project.load(dam.path).dam.crest - 30.0
    v = s.var("dam.outlets.1.flow_at_top_cfs")
    assert v.value == 150 and "The model has a weir" in v.why and not {"dam.outlets.1.length_ft", "dam.outlets.1.coefficient"} & {x.key for x in s.vars} and "dam.outlets.0.length_ft" in {x.key for x in s.vars}
    session.edit(dam.path, dam(), "hms", {"dam.outlets.1.flow_at_top_cfs": "300"})
    o = Project.load(dam.path).dam.outlets[1]
    assert o.flow_at_top_cfs == 300 and o.length_ft == pytest.approx(300 / 3 / height**1.5, abs=0.001)


def test_side_streams_that_nobody_knows_are_asked_about(dam):
    """Their look-up failed, so the storm floods would lack their water without a word."""
    run = dam()
    ev = run.evidence()
    assert "without_side_streams" not in {v.key for v in session.sheet(run, "hms").vars}
    ev.facts[:] = [f for f in ev.facts if f.key != "downstream.side_streams"]
    ev.note("Side streams below the dam (NHDPlus) failed: api.water.usgs.gov did not answer in time")
    ev.save()
    run = dam()
    s = session.sheet(run, "hms")
    assert [v.key for v in s.open] == ["without_side_streams"] and "their look-up failed" in s.open[0].label and "come out too low" in s.unanswered()
    ras = session.sheet(run, "ras").var("side_inflows")
    assert ras.value == "not known" and "their look-up failed" in ras.why.lower()
    session.edit(dam.path, dam(), "hms", {"without_side_streams": "go_on"})
    assert not session.sheet(dam(), "hms").open


@pytest.mark.parametrize("key,raw,says", [("cell_ft", "big", "not a number"), ("cell_ft", "1", "between 5 and 2000"), ("equation", "magic", "choose one of"),
                                          ("side_inflows", "1", "changed"), ("no_such", "1", "There is no variable")])
def test_a_bad_value_is_refused_in_words(dam, key, raw, says):
    with pytest.raises(ValueError, match=says):
        session.edit(dam.path, dam.hms_run(dam()), "ras", {key: raw})


def test_a_change_may_bring_others_onto_the_list(dam):
    """2D has cells and 1D has a solver, so the two in one call need the list again in between."""
    run = dam.hms_run(dam())
    was = session.sheet(run, "ras").get("method")
    one, two = {"method": "1d", "solver": "fd"}, {"method": "2d", "cell_ft": 75}
    for changes in (one, two, one) if was == "2d" else (two, one, two):
        session.edit(dam.path, dam(), "ras", changes)
        now = session.sheet(dam(), "ras").values()
        assert {k: now[k] for k in changes} == changes
    before = dam.path.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="no variable 'cell_foot'"):
        session.edit(dam.path, dam(), "ras", {"method": "2d", "cell_foot": 75})
    assert dam.path.read_text(encoding="utf-8") == before


def test_openeaps_own_value_is_still_known_after_the_user_changed_a_computed_one(dam):
    """The lag and the PMP are worked out from the project, and after a change the project holds the user's number."""
    y = yaml.safe_load(dam.path.read_text())
    y["hydrology"].update(lag_hr=None, hydraulic_length_ft=9000, watershed_slope_pct=8)
    dam.path.write_text(yaml.safe_dump(y))
    own = session.sheet(dam(), "hms").var("hydrology.lag_hr")
    assert not own.changed and 0.3 < own.value < 3
    said, = session.edit(dam.path, dam(), "hms", {"hydrology.lag_hr": 90})
    v = session.sheet(dam(), "hms").var("hydrology.lag_hr")
    assert v.changed and v.value == 90 and v.suggested == own.value and v.shown_suggestion in said
    session.edit(dam.path, dam(), "hms", {"hydrology.lag_hr": None})
    v = session.sheet(dam(), "hms").var("hydrology.lag_hr")
    assert not v.changed and v.value == own.value and Project.load(dam.path).hydrology.lag_hr is None


def test_breach_numbers_changed_on_the_ras_list_count_in_the_breach_gate(dam):
    run = dam.hms_run(dam())
    w, tf = run.record.get("breach.sdf.selected_bottom_width_ft"), run.record.get("breach.sdf.selected_tf_hr")
    q = run.record.get("breach.sdf.peak_outflow_cfs")
    session.edit(dam.path, run, "ras", {"sdf_bottom_width_ft": w * 2, "sdf_formation_hr": tf / 2})
    run = dam.hms_run(dam())
    assert run.record.get("breach.sdf.selected_bottom_width_ft") == pytest.approx(w * 2) and run.record.get("breach.sdf.peak_outflow_cfs") > q
    assert session.sheet(run, "ras").var("sdf_bottom_width_ft").suggested == pytest.approx(w)
    assert any(c.id == "breach.sdf.own.width" for c in run.reports["breach"].checks)


def test_the_list_stands_without_a_breach(dam):
    """OpenEAP can't tell how a dam of an unusual kind fails, and the rest of the list is still there."""
    y = yaml.safe_load(dam.path.read_text())
    y["dam"]["dam_type"] = "other"
    dam.path.write_text(yaml.safe_dump(y))
    run = dam()
    assert "choose the kind that comes closest" in session.prepare(run)
    assert session.sheet(run, "ras").get("mapping_min") == 5


@pytest.mark.parametrize("kind, share, coef", [("masonry", 0.5, 2.6), ("concrete_arch", 0.8, 3.1), ("timber_crib", None, 2.6)])
def test_a_wall_loses_blocks_instead_of_washing_away(dam, kind, share, coef):
    y = yaml.safe_load(dam.path.read_text())
    y["dam"]["dam_type"] = kind
    dam.path.write_text(yaml.safe_dump(y))
    run = dam()
    assert not session.prepare(run)
    d, rec, s = run.project.dam, run.record, session.sheet(run, "ras")
    for sid in ("sunny_day", "sdf"):
        g = lambda k: rec.get(f"breach.{sid}.{k}")  # noqa: E731, B023
        assert g("selected_method") == "agency_ranges" and g("mode") == "overtopping" and g("selected_tf_hr") == 0.1  # HEC-RAS lets an opening grow from the top down only when overtopped
        assert g("selected_bavg_ft") == pytest.approx(share * d.crest_length_ft if share else 4 * d.height_ft, abs=0.1)
        assert g("selected_bavg_ft") + g("selected_z") * d.height_ft <= d.crest_length_ft + 1
        assert g("qp_regression_median_cfs") is None and 0.6 < g("peak_outflow_cfs") / g("qp_smpdbk_cfs") < 1.4
        assert s.get(f"{sid}_weir_coef") == coef and s.get(f"{sid}_mode") == "overtopping"
        ask = next(c for c in run.reports["breach"].checks if c.id == f"breach.{sid}.selection")
        less = [x["peak_cfs"] for x in g("milder")]
        assert ask.status.value == "SIGNOFF" and (f"{less[0]:,} cfs" in ask.message and max(less) < g("peak_outflow_cfs") if share != 0.8 else "goes as a whole" in ask.message and less == [])
    assert "structural failure" in rec.get("breach.sunny_day.label") and not [c.message for c in run.reports["breach"].checks if c.status.value == "FAIL"]
    assert "breach.selected_method" not in s.values() and "breach_ranges" in [v.key for v in s.vars]
    assert s.get("toe_ft") == pytest.approx(d.height_ft + 5, abs=5) and s.get("dam_width_ft") == 10
    session.edit(dam.path, run, "ras", {"sdf_bottom_width_ft": d.crest_length_ft * 0.7, "sdf_side_slope": 0, "sdf_formation_hr": 0.6})
    run = dam()
    assert not session.prepare(run)
    own = {c.id: c.status.value for c in run.reports["breach"].checks if ".own." in c.id}
    assert own["breach.sdf.own.tf"] == "WARN" and own["breach.sdf.own.width"] == "WARN"


def test_the_maps_are_written_as_often_as_the_flood_is_fast(dam):
    """A reservoir that runs out in 15 minutes has its peak between two outputs that stand 5 minutes apart, also where its breach takes half an hour to form."""
    for acft, high, every in ((20000, 60.0, 5), (900, 40.0, 2), (300, 30.0, 1)):
        y = yaml.safe_load(dam.path.read_text())
        y["dam"].update(normal_storage_acft=acft, max_storage_acft=2 * acft, height_ft=high, crest_elev_ft=high)
        y["dam"].pop("storage_table", None)
        dam.path.write_text(yaml.safe_dump(y))
        run = dam()
        session.prepare(run)
        s = session.sheet(run, "ras")
        assert s.get("mapping_min") == every and min(s.get("sunny_day_formation_hr"), s.get("sdf_formation_hr")) * 60 > 28


def test_a_small_reservoir_behind_a_high_dam_gets_a_breach_that_can_be(dam):
    """Less water than the formula's data, and side slopes wider than its whole breach. HEC-RAS takes a negative width without a word."""
    y = yaml.safe_load(dam.path.read_text())
    y["dam"].update(normal_storage_acft=8, max_storage_acft=16, height_ft=62.0, crest_elev_ft=62.0)
    y["dam"].pop("storage_table", None)
    dam.path.write_text(yaml.safe_dump(y))
    run = dam()
    session.prepare(run)
    s, rep = session.sheet(run, "ras"), {c.id: c for c in run.reports["breach"].checks}
    w, z = s.get("sunny_day_bottom_width_ft"), s.get("sunny_day_side_slope")
    assert w > 0 and 0.1 < z < 0.7 and w == pytest.approx((w + 62 * z) / 3, rel=0.1)  # HEC-RAS lets water through a piping hole only over its bottom: a V stayed shut until its roof fell in
    assert "With side slopes of" in s.var("sunny_day_bottom_width_ft").why and "piping hole only over its bottom width" in s.var("sunny_day_bottom_width_ft").why
    assert s.get("mapping_min") == 1 and "runs out, within a minute. Longer steps between the outputs would miss the flood's peak" in s.var("mapping_min").why
    assert s.get("hydrograph_s") * 30 <= min(s.get("sunny_day_formation_hr"), s.get("sdf_formation_hr")) * 3600 < 1800
    mine = "breach.sunny_day.froehlich_2008"
    assert rep[f"{mine}.shape"].status == rep[f"{mine}.width"].status == rep[f"{mine}.data"].status == Status.WARN
    assert "62 ft on average" in rep[f"{mine}.width"].message
    session.edit(dam.path, run, "ras", {"sunny_day_bottom_width_ft": 45, "sunny_day_side_slope": 0.5, "sunny_day_formation_hr": 0.2})
    run = dam()
    session.prepare(run)
    rep = {c.id: c for c in run.reports["breach"].checks}  # the engineer's values settle it
    assert {rep[f"{mine}.{k}"].status for k in ("shape", "width", "data", "tf")} == {Status.INFO}
    assert rep["breach.sunny_day.own.width"].status == Status.WARN and "breach.sunny_day.own.width_vs_crest" not in rep


# ------------------------------------------------------------------ HEC-HMS


def test_hms_names_are_short_and_keep_the_river_mile():
    used: set = set()
    names = [hms_model._safe("North Branch Rock Creek", used, f" RM {x:g}") for x in (1.19, 1.19, 12.5)] + [hms_model._safe("Upper & Lower Lake No. 2 Dam (North)", used)]
    assert names[0] == "North Branch Rock Cr RM 1.19"
    assert len(set(names)) == 4 and all(len(n) <= hms_model.NAME_MAX for n in names)


def test_hms_files_and_whether_results_are_current(dam, tmp_path):
    run = dam()
    stage_hydrology(run)
    assert next(c for c in run.reports["hydrology"].checks if c.id == "hydrology.hms").status == Status.WARN  # not run yet
    pl = hms_model.plan(run)
    hms = hms_model.write_project(pl, tmp_path / "m", "4.13")
    basin = (hms.parent / "Design_flood.basin").read_text()
    assert "LossRate: SCS" in basin and "Curve Number: 75" in basin and "Lag: 90.00" in basin and "Route: Modified Puls" in basin
    assert basin.count("Subbasin:") == len(pl["subbasins"]) == 3  # the dam's watershed, Mill Brook, Middle Creek
    spec = json.loads((hms.parent / "openeap_spec.json").read_text())
    assert all(np.all(np.diff(c["x"]) > 0) for c in spec["curves"]) and len(spec["rain"]) == 3
    run = dam.hms_run(dam())
    c = next(c for c in run.reports["hydrology"].checks if c.id == "hydrology.hms")
    assert c.status == Status.PASS and "4.13" in c.message
    session.edit(dam.path, run, "hms", {"hydrology.curve_number": 85})
    run = dam()
    stage_hydrology(run)
    c = next(c for c in run.reports["hydrology"].checks if c.id == "hydrology.hms")
    assert c.status == Status.WARN and "out of date" in c.message


# ------------------------------------------------------------------ HEC-RAS: ground, mesh, files


def test_mesh_has_whole_cells_with_few_sides():
    wavy = Polygon([(0, 0), (900, 60), (2100, -80), (3000, 0), (3000, 700), (2000, 1000), (1100, 620), (0, 800)])
    for cell in (50.0, 100.0):
        P, pts, problems = ras_mesh.build(wavy, cell)
        assert not problems
        area = Polygon(P)
        _, cells = ras_mesh.cells_of(area, pts)
        assert sum(c.area for c in cells) == pytest.approx(area.area, rel=1e-6)
        assert max(ras_mesh.sides(c, area) for c in cells) <= ras_mesh.MAX_SIDES


def _at_the_breach(P, pts, at):
    """(the cell that the breach pours into, all cells) in the mesh, both as HEC-RAS makes them."""
    area = Polygon(P)
    _, cells = ras_mesh.cells_of(area, pts)
    assert sum(c.area for c in cells) == pytest.approx(area.area, rel=1e-6) and all(len(shapely.get_parts(c)) == 1 for c in cells)
    assert max(ras_mesh.sides(c, area) for c in cells) <= ras_mesh.MAX_SIDES
    return cells[np.argmin(shapely.distance(cells, shapely.Point(at)))], cells


@pytest.mark.parametrize("wide, cell", [(87.0, 100.0), (240.0, 100.0), (60.0, 40.0), (190.0, 40.0), (83.0, 75.0)])
@pytest.mark.parametrize("turned", [0.0, 0.4, 0.8])
def test_the_cells_that_a_breach_pours_into_reach_as_far_as_they_should(turned, wide, cell):
    """HEC-RAS holds a breach back for the water in the cells that it pours into. In ordinary cells it piled up by 6 ft at a dam in Nebraska, and the flow through the breach came out 8% too low."""
    R = np.array([[np.cos(turned), np.sin(turned)], [-np.sin(turned), np.cos(turned)]])
    area, at, down = Polygon(np.array([(0, 0), (4000, 0), (4000, 2000), (0, 2000)]) @ R), np.array([0.0, 1010.0]) @ R, np.array([1.0, 0.0]) @ R
    mouth = ras_mesh.Mouth(at, down, wide, 1.6 * wide)
    P, plain, _ = ras_mesh.build(area, cell)
    P, pts, problems = ras_mesh.build(area, cell, mouth=mouth)
    assert not problems
    now, cells = _at_the_breach(P, pts, at + 2 * down)
    assert ras_mesh.reach(Polygon(P), cell, cells, mouth) == pytest.approx(1.6 * wide, rel=0.17)
    a, b = (np.ptp(np.array(now.exterior.coords) @ x) for x in (down, [-down[1], down[0]]))
    assert len(ras_mesh.mouth_cells(Polygon(P), cell, cells, mouth)) == 1 and 1.0 * wide < a < 2.2 * wide and b < 2.2 * wide  # one cell, with the breach in its middle
    far = np.hypot(*(plain - at).T) > 5 * wide + 3 * cell
    assert set(map(tuple, plain[far])) <= set(map(tuple, pts))  # and the rest of the mesh is what it was


def test_no_cell_below_a_breach_gets_smaller_than_the_others():
    """A breach 40 ft wide in a mesh of 100 ft cells: smaller cells would cost run time. One cell takes it instead of two."""
    area, at, down = Polygon([(0, 0), (6000, 0), (6000, 2000), (0, 2000)]), np.array([0.0, 1000.0]), np.array([1.0, 0.0])
    mouth = ras_mesh.Mouth(at, down, 40.0, 64.0)
    P, plain, _ = ras_mesh.build(area, 100.0)
    P, pts, _ = ras_mesh.build(area, 100.0, mouth=mouth)
    cells = [_at_the_breach(P, q, at + [2.0, 0.0])[1] for q in (plain, pts)]
    assert [len(ras_mesh.mouth_cells(Polygon(P), 100.0, g, mouth)) for g in cells] == [2, 1]
    assert min(g.area for g in cells[1] if g.centroid.x < 1000 and 500 < g.centroid.y < 1500) > 0.6 * 100**2


def test_a_road_close_below_the_dam_keeps_the_faces_on_its_bank():
    area, at = Polygon([(0, 0), (6000, 0), (6000, 2000), (0, 2000)]), np.array([0.0, 1000.0])
    for gap, large in ((260.0, True), (120.0, False)):
        line = np.array([(gap, y) for y in np.arange(0.0, 2001.0, 20.0)])
        P, plain, _ = ras_mesh.build(area, 100.0, [(line, 50)])
        P, pts, problems = ras_mesh.build(area, 100.0, [(line, 50)], ras_mesh.Mouth(at, np.array([1.0, 0.0]), 80.0, 128.0))
        assert not problems
        cell, cells = _at_the_breach(P, pts, at + [2.0, 0.0])
        assert (cell.area > 1.5 * 100**2) == large and cell.bounds[2] < gap + 5
        assert max(min(gap - c.bounds[0], c.bounds[2] - gap) for c in cells if 200 < c.centroid.y < 1800) < 5  # no cell lies on both sides of the bank


def test_numbers_fit_their_columns():
    assert [ras_files.fit(x) for x in (0, -0.0000001, 12345.678, 1234567.8, -340.25)] == ["       0", "       0", "12345.68", " 1234568", " -340.25"]
    assert all(len(ras_files.fit(x, 16)) == 16 for x in (1e6 / 3, -14168892.46627948))


def test_the_top_of_the_dam_goes_right_to_the_end_of_its_line(tmp_path):
    """HEC-RAS refused a dam in South Carolina whose line is 328.7308 ft long and whose profile ended at 328.7: "There are too many 2D face (or 1D XS) intersections". A corner of the mesh lay just past the end."""
    line = np.array([[0.0, 0.0], [164.36538, 0.0], [328.73077, 0.0]])
    assert ras_files.to_the_end([(0, 993.8), (328.7, 989.6), (328.7, 993.8)], line) == [(0, 993.8), (328.7, 989.6), (328.74, 993.8)]
    assert ras_files.to_the_end([(0, 10.0), (300.0, 10.0)], np.array([[0.0, 0.0], [300.0, 0.0]])) == [(0, 10.0), (300.0, 10.0)]
    sc = valley.scene()
    a, u = sc.dam_line[0], (sc.dam_line[-1] - sc.dam_line[0]) / np.hypot(*(sc.dam_line[-1] - sc.dam_line[0]))
    sc = replace(sc, dam_line=np.array([a, a + 600.0174 * u, a + 1200.0349 * u]), dam_profile=[(0.0, sc.dam_profile[0][1]), (1200.0, sc.dam_profile[-1][1])])
    g = ras_files.geometry(sc, "6.20", False).split("\n")
    k = next(i for i, x in enumerate(g) if x.startswith("Conn Weir SE="))
    assert g[k] == "Conn Weir SE= 2 " and float(g[k + 1][16:24]) == 1200.04


def test_what_hec_ras_says_about_the_dams_line_comes_before_the_noise_after_it(tmp_path):
    words = next(c["words"] for c in json.loads((Path(__file__).parent / "data" / "hec_messages.json").read_text(encoding="utf-8")) if c["case"] == "2d_profile_ends_before_the_line")
    assert "HDF5-DIAG" in words
    (tmp_path / "openeap.p01.computeMsgs.txt").write_text(words)
    said = ras_run.messages(tmp_path / "openeap.prj", 1)
    assert said.startswith("It says: For the SA Connection Dam between Reservoir and Valley there is an error with the model data. There are too many 2D face (or 1D XS) intersections on the TW side. ") and "HDF" not in said


def test_ras_text_files_of_the_made_up_valley(tmp_path):
    prj = ras_files.write(valley.scene(), valley.plans(), tmp_path, "6.20")
    g, p = (tmp_path / "openeap.g01").read_bytes().decode(), (tmp_path / "openeap.p01").read_bytes().decode()
    assert prj.exists() and g.count("\r\n") == g.count("\n")
    assert "Storage Area Is2D=-1" in g and "Connection Up SA=Reservoir" in g and "BC Line Name=Outlet" in g
    assert "Breach Geom=400,60,300,1,1,True,0.5,315,0.5,2.6" in p and "HDF Additional Output Variable=Face Flow" in p
    assert "Breach Geom" not in (tmp_path / "openeap.p02").read_text()


def test_the_downstream_end_lies_across_the_river_where_it_turns_at_the_end():
    """The river runs east along a valley 1,400 ft wide and leaves it to the south, round a bend in the last 500 ft."""
    area = Polygon([(0, 0), (10000, 0), (10000, 1400), (0, 1400)])
    river = np.array([[x, 700.0] for x in range(0, 9300, 100)] + [[9400, 600], [9450, 400], [9450, 200], [9450, 50]], float)
    secs = [{"left_edge": [9800, 0], "right_edge": [9000, 0]}]

    class Same:
        transform = staticmethod(lambda x, y: (x, y))

    q = ras_scene._outlet(area, river, secs, Same, 100.0, 300.0)
    assert q[:, 1].max() < 0 and q[:, 0].min() == pytest.approx(8700, abs=150) and 9900 < q[:, 0].max() <= 10050  # not the whole south side


def test_the_downstream_end_follows_every_turn_of_the_edge_without_touching_the_mesh():
    """HEC-RAS refuses a boundary line that crosses the edge of the mesh. The edge bulges 40 ft here, and straight lines between nine points along it cut the bulge off."""
    from shapely.geometry import LineString

    south = [(8650, 0), (9120, -25), (9230, -40), (9390, 0), (9700, 12)]
    river = np.array([[9300.0, y] for y in range(1300, 0, -100)] + [[9300.0, -100.0]])
    secs = [{"left_edge": [9800, 0], "right_edge": [8700, 0]}]

    class Same:
        transform = staticmethod(lambda x, y: (x, y))

    for ring in (south + [(9700, 1400), (8650, 1400)], [(8650, 1400), (9700, 1400)] + south[::-1]):  # either way round
        area = Polygon(ring)
        q = ras_scene._outlet(area, river, secs, Same, 30.0, 300.0)
        line = LineString(q)
        assert line.distance(area) == pytest.approx(3.0, abs=0.05) and 900 < line.length < 1060 and q[:, 1].max() < 12
    line = LineString(ras_scene._beside(area, area.exterior.length - 100.0, area.exterior.length + 150.0, 3.0))  # over the place where the edge begins
    assert line.distance(area) == pytest.approx(3.0, abs=0.05) and line.length == pytest.approx(250, abs=10)


def test_on_a_plain_the_way_out_goes_across_all_of_it_but_not_up_a_neighbor_valley():
    """At a dam in Indiana the flood leaves its valley for the plain of the Great Miami River. The model let it out only as wide as the stream's own valley, and 3,300 ft of plain past a highway bank
    stood there like a wall with 9 ft of water against it. The river runs south here, with the plain to the east and a neighbor valley, whose floor rises to the south, to the west."""
    x, y = np.meshgrid(np.arange(-4000.0, 4000.0, 20.0) + 10.0, np.arange(4500.0, -3000.0, -20.0) - 10.0)
    z = np.where((x > 900) & (x < 1000), 140.0, 100.0 + 0.0005 * y)
    z = np.where(x < -600, np.where(np.abs(x + 1600) < 500, 101.0 - 0.003 * y, 130.0), z)
    gr = ground.Ground(z, -4000.0, 4500.0, 20.0, 26918)
    river = np.column_stack((np.zeros(43), np.arange(4000.0, -201.0, -100.0)))
    secs = [{"left_edge": [400.0, 0.0], "right_edge": [-400.0, 0.0], "wse_ft": 108.0}]
    to, mesh = SimpleNamespace(transform=lambda a, b: (a, b)), shapely.box(-2500, 0, 2900, 4000)
    ends = lambda *more: ras_scene._outlet(mesh, river, secs, to, 100.0, 300.0, *more)[:, 0]  # noqa: E731
    assert np.ptp(ends()) == pytest.approx(1500, abs=100)
    got = ends(gr)
    assert got.min() == pytest.approx(-750, abs=60) and got.max() == pytest.approx(2850, abs=100)


def test_the_way_out_ends_short_of_the_dam_where_the_river_comes_back_beside_it():
    """Watson Reservoir, Rhode Island: the river goes round a hill and reaches the sea west of the dam. The plain there falls to the sea all along the south edge of the mesh, the dam's own place included, and
    HEC-RAS refused the model: "external boundary conditions 'BCLine: Outlet' and 'Conn: Dam' that use the same face"."""
    x, y = np.meshgrid(np.arange(-2000.0, 6000.0, 20.0) + 10.0, np.arange(4500.0, -3000.0, -20.0) - 10.0)
    gr = ground.Ground(100.0 + 0.0005 * y, -2000.0, 4500.0, 20.0, 26918)
    river = np.array([[3500.0, k] for k in range(0, 2000, 100)] + [[k, 2000.0] for k in range(3500, 0, -100)] + [[0.0, k] for k in range(2000, -201, -100)])
    secs = [{"left_edge": [400.0, 0.0], "right_edge": [-400.0, 0.0], "wse_ft": 108.0}]
    to, mesh = SimpleNamespace(transform=lambda a, b: (a, b)), shapely.box(-1000, 0, 4500, 3000)
    ends = lambda *more: ras_scene._outlet(mesh, river, secs, to, 100.0, 300.0, gr, *more)[:, 0]  # noqa: E731
    assert ends().max() > 4000  # past the dam
    got = ends(np.array([[3200.0, -30.0], [3800.0, -30.0]]))
    assert got.max() == pytest.approx(2900, abs=30) and got.min() < -900


@pytest.mark.parametrize("side", [1, -1])
def test_the_spillway_keeps_off_a_hillside_higher_than_it(dam, monkeypatch, side):
    """HEC-RAS refuses a dam whose top is lower than the ground of the cell it pours into. Here one bank below the dam is a hill over the crest."""
    from scipy.spatial import cKDTree
    from shapely.geometry import Point

    def hill(area, epsg, step, http, say=lambda s: None, workers=4):
        g = dem(area, epsg, step, http)
        r, c = np.indices(g.z.shape)
        lon, lat = Transformer.from_crs(epsg, 4326, always_xy=True).transform((g.x0 + (c + .5) * g.step).ravel(), (g.y1 - (r + .5) * g.step).ravel())
        x, y = np.array([TR.local_ft(a, b) for a, b in zip(lon, lat)]).T
        g.z[:] = np.where((side * x > 90) & (y < -60), np.maximum(g.z.ravel(), 300 + 1.5 * (side * x - 90)), g.z.ravel()).reshape(g.z.shape)
        return g

    from pyproj import Transformer
    monkeypatch.setattr(ground, "fetch", hill)
    run = dam.hms_run(dam())
    b = ras_scene.build(run, session.sheet(run, "ras"), http=object())
    sc = b.scene
    # every station against the lowest ground of the nearest cell across the foot of the dam
    low = np.full(len(sc.cells), np.inf)
    r, c = np.indices(b.ground.z.shape)
    q = np.column_stack(((b.ground.x0 + (c + .5) * b.ground.step).ravel(), (b.ground.y1 - (r + .5) * b.ground.step).ravel()))
    import shapely
    inside = shapely.contains_xy(Polygon(sc.perimeter), q[:, 0], q[:, 1])
    np.minimum.at(low, cKDTree(sc.cells).query(q[inside])[1], b.ground.z.ravel()[inside])
    X, Z = np.array(sc.dam_profile).T
    u = (sc.dam_line[-1] - sc.dam_line[0]) / X[-1]
    for x in np.arange(2.0, X[-1], 7.0):
        p = sc.dam_line[0] + x * u + 141 * b.axis.down
        p = np.array(shapely.shortest_line(Point(p), Polygon(sc.perimeter).buffer(-1)).coords[-1])
        near = np.hypot(*(sc.cells - p).T)
        assert np.interp(x, X, Z) >= low[np.argmin(near)] - 0.05, x
    notch = [x for x, e in sc.dam_profile if e < 331.5]
    assert notch[-1] - notch[0] > 100 and max(Z) > b.datum + 50.5  # the spillway kept most of its length, and the hillside end is raised
    assert any("spillway is drawn" in n for n in b.notes)


@pytest.mark.parametrize("meets, stops", [(1200.0, True), (-1200.0, False)])
def test_the_line_across_the_lower_end_stops_on_the_ridge_before_a_valley_that_joins_above(meets, stops):
    """The river runs south along x = 0 and the model ends at y = 0. A second valley lies 1,600 ft to the east, and its stream comes through a gap to the river above or below that place.
    The flood backs up into it only where it joins above, and then none of it may be cut off."""
    x, y = np.meshgrid(np.arange(-4000.0, 4000.0, 20.0) + 10.0, np.arange(4000.0, -4000.0, -20.0) - 10.0)
    river = 100.0 + 0.002 * y + 0.2 * np.clip(np.abs(x) - 300.0, 0.0, None)
    second = 104.0 + 0.008 * np.abs(y - meets) + 0.2 * np.clip(np.abs(x - 1600.0) - 200.0, 0.0, None)
    gap = np.where((x > 0) & (x < 1600), 103.0 + 0.5 * np.clip(np.abs(y - meets) - 100.0, 0.0, None), 999.0)
    gr = ground.Ground(np.minimum(np.minimum(river, second), gap), -4000.0, 4000.0, 20.0, 26918)
    to = SimpleNamespace(transform=lambda a, b: (a, b))
    line = np.column_stack((np.zeros(31), np.arange(3000.0, -1.0, -100.0)))
    secs = [{"left_edge": [350.0, 0.0], "right_edge": [-350.0, 0.0], "wse_ft": 110.0, "ground_ft": 100.0}]
    past, land = Polygon([(3000, 0), (-3000, 0), (-3000, -2500), (3000, -2500)]), shapely.box(-3500, -3500, 3500, 3500)
    way = ras_scene.Way(line, secs, land.difference(past), land.difference(past), past, (land, land), (shapely.box(-350, 0, 350, 3000), shapely.box(-350, -3000, 350, 0)))
    got = ras_scene._own_end(gr, way, to)
    corner = got.past.bounds[2]
    assert got.past.bounds[0] == -3000.0 and (700 < corner < 1100 if stops else corner == 3000.0)
    assert got.known.contains(shapely.Point(1600, -500)) == stops and not got.known.contains(shapely.Point(0, -500))


@pytest.mark.parametrize("step", [10.0, 33.8])
def test_a_hole_in_the_national_elevation_data_is_filled_and_the_sea_stays(step):
    """The data has a hole of zeros in a reservoir in Pennsylvania at 1,900 ft, 600 ft wide, and its rim is blended with the ground. A flood that comes by such a pit would vanish in it."""
    x = np.arange(0.0, 6000.0, step)
    X, Y = np.meshgrid(x, x)
    whole = 1900.0 + X / 100
    off = np.hypot(X - 3000, Y - 3000)
    z = np.where(off < 300, 0.0, np.where(off < 420, whole * np.clip((off - 300) / 120, 0, 1), whole)).astype("float32")
    z[(X < 200) & (Y < 200)] = np.nan
    said = []
    got = ground.mend(z, step, said.append)
    assert np.nanmax(np.abs(got - whole)) < 25 and (np.isnan(got) == np.isnan(z)).all() and "a hole of" in said[0]
    assert (got[off > 500 + 2 * step] == z[off > 500 + 2 * step])[~np.isnan(z[off > 500 + 2 * step])].all()
    coast = np.maximum(X - 3000, 0.0).astype("float32") / 10
    assert ground.mend(coast, step, said.append) is coast and len(said) == 1


def test_a_very_narrow_spillway_goes_where_the_ground_below_the_dam_is_low():
    """A pipe on record makes a notch less than a foot wide in the dam. Once it fell between the places looked at, went to the far end of the dam and was raised by the hillside there."""
    from openeap.hec.dam_line import Axis

    x = np.arange(-600.0, 600.0, 10.0) + 5.0
    X = np.repeat(x[None], 80, axis=0)  # the dam runs along y = 0 and the river to -y; both valley sides rise from 150 ft on
    gr = ground.Ground(100.0 + np.clip(np.abs(X) - 150.0, 0.0, None) * 0.3, -600.0, 200.0, 10.0, 26918)
    mesh = shapely.box(-500, -590, 500, -80)
    cells = np.array([(a, b) for a in np.arange(-475.0, 500.0, 50.0) for b in np.arange(-565.0, -80.0, 50.0)])
    ax = Axis(np.zeros(2), np.array([1.0, 0.0]), np.array([0.0, -1.0]), 0.0, 1.0)
    out = lambda width, sill: SimpleNamespace(length_ft=width, coefficient=3.0, crest_elev_ft=sill)  # noqa: E731
    dam = SimpleNamespace(crest=140.0, crest_length_ft=560.0, crest_coefficient=2.6, outlets=[out(0.3, 110.0)])
    c = ras_scene._crossing(dam, 0.0, gr, mesh, cells, ax, 0.0, 80.0, 50.0, 112.0, 60.0)
    z = [e for _, e in c.profile]
    assert min(z) == 110.0 and c.capacity == pytest.approx(1.0, abs=0.02)
    at = c.start - c.notch[0]
    assert 60 < abs(at) < 190  # on the valley floor, clear of the breach


@pytest.mark.parametrize("turn", [1, -1])
def test_a_spillway_at_the_end_of_the_dam_stays_above_the_next_cell_too(turn):
    """The last feet of the dam's line can stand on the cell beside it, which lies on the hillside. HEC-RAS refused the model of a dam in Ohio for that: cells of 380 ft in the first look."""
    from openeap.hec.dam_line import Axis

    x = np.arange(-1000.0, 1200.0, 10.0) + 5.0
    X = np.repeat(x[None], 140, axis=0)  # the dam runs along y = 0; the valley floor is 760 ft wide, exactly two cells
    gr = ground.Ground(np.where((X > -390) & (X < 370), 100.0, 140.0), -1000.0, 200.0, 10.0, 26918)
    mesh = Polygon(list(shapely.box(-770, -1190, 1130, -140).exterior.coords)[::turn])
    cells = np.array([(a, b) for a in (-580.0, -200.0, 180.0, 560.0, 940.0) for b in np.arange(-1015.0, -140.0, 350.0)])
    ax = Axis(np.zeros(2), np.array([1.0, 0.0]), np.array([0.0, -1.0]), 0.0, 1.0)
    dam = SimpleNamespace(crest=150.0, crest_length_ft=710.0, crest_coefficient=2.6, outlets=[SimpleNamespace(length_ft=33.0, coefficient=2.6, crest_elev_ft=120.0)])
    c = ras_scene._crossing(dam, 0.0, gr, mesh, cells, ax, 0.0, 140.0, 380.0, 130.0, 300.0)
    X, Z = np.array(c.profile).T
    at = c.start - (X[1:] + X[:-1]) / 2
    on = np.where((at > -390) & (at < 370), 100.0, 140.0)
    edge = [z for a, b, z in zip(X[:-1], X[1:], Z[:-1]) if c.start - b < -390 < c.start - a or c.start - b < 370 < c.start - a]
    assert (np.minimum(Z[1:], Z[:-1]) >= on).all() and all(z >= 140.0 for z in edge)
    assert Z.min() == 120.0 and c.capacity == pytest.approx(1.0, abs=0.02)  # there is room for it on the valley floor


def test_the_dams_line_keeps_away_from_a_river_that_turns_back_past_it():
    """The width of a spillway makes the line longer than the dam. Its end stood closer to the river's next bend than to the foot of the dam, and HEC-RAS refused the sunny-day flood of a dam in Illinois."""
    from openeap.hec.dam_line import Axis

    x, y = np.arange(-1500.0, 1500.0, 10.0) + 5.0, np.arange(1000.0, -1500.0, -10.0) - 5.0
    gr = ground.Ground(np.where(np.meshgrid(x, y)[0] > -420, 100.0, 140.0), -1500.0, 1000.0, 10.0, 26918)  # the dam runs along y = 0; the river leaves it to -y and comes back past it at x = 700 to 1,300
    mesh = Polygon([(-430, -100), (430, -100), (430, -1000), (700, -1000), (700, 600), (1300, 600), (1300, -1400), (-430, -1400)])
    cells = np.array([(a, b) for a in np.arange(-380.0, 1300.0, 100.0) for b in np.arange(-150.0, -1400.0, -100.0) if mesh.contains(shapely.Point(a, b))])
    ax = Axis(np.zeros(2), np.array([1.0, 0.0]), np.array([0.0, -1.0]), 0.0, 1.0)
    dam = SimpleNamespace(crest=150.0, crest_length_ft=800.0, crest_coefficient=2.6, outlets=[SimpleNamespace(length_ft=600.0, coefficient=2.6, crest_elev_ft=120.0)])
    cross = lambda mesh: ras_scene._crossing(dam, 0.0, gr, mesh, cells, ax, 0.0, 100.0, 100.0, 125.0, 60.0)  # noqa: E731
    c, straight = cross(mesh), cross(shapely.box(-430, -1400, 1300, -100))
    assert straight.start == 1000.0 and ras_scene._alongside(shapely.box(-430, -1400, 1300, -100), straight.line[0], straight.line[-1])  # clear of the breach, over the low ground on that side
    assert not ras_scene._alongside(mesh, straight.line[0], straight.line[-1])
    assert c.start == 400.0 and ras_scene._alongside(mesh, c.line[0], c.line[-1]) and c.capacity == pytest.approx(1.0, abs=0.02)


def test_a_dam_that_is_longer_than_the_mesh_stays_above_the_cell_nearest_to_its_end():
    """HEC-RAS ties the end of the dam to the nearest place on the mesh's edge, not to the one straight below. At a dam in Illinois that was a cell on the hill, 27 ft higher than the dam's top as
    OpenEAP had drawn it for the side valley behind the hill, and HEC-RAS refused the design flood."""
    from openeap.hec.dam_line import Axis

    x, y = np.arange(-600.0, 1200.0, 10.0) + 5.0, np.arange(0.0, -1000.0, -10.0) - 5.0
    X, Y = np.meshgrid(x, y)  # the dam runs along y = 0; a hill from x = 600 on, and behind it a side valley
    gr = ground.Ground(np.where(X < 600, 100.0, np.where((X > 850) & (Y < -400), 110.0, 200.0)), -600.0, 0.0, 10.0, 26918)
    mesh = Polygon([(-400, -100), (650, -100), (790, -150), (865, -255), (885, -445), (885, -900), (-400, -900)])
    cells = np.array([(a, b) for a in np.arange(-325.0, 900.0, 150.0) for b in np.arange(-175.0, -900.0, -150.0) if mesh.contains(shapely.Point(a, b))])
    ax = Axis(np.array([300.0, 0.0]), np.array([1.0, 0.0]), np.array([0.0, -1.0]), 0.0, 1.0)
    dam = SimpleNamespace(crest=130.0, crest_length_ft=1400.0, crest_coefficient=2.6, outlets=[])
    c = ras_scene._crossing(dam, 0.0, gr, mesh, cells, ax, -200.0, 100.0, 150.0, 131.0, 60.0)
    S, Z = np.array(c.profile).T
    at = c.start - S + 300.0  # x of each point of the dam's top
    assert at.max() > 990 and Z[at > 660].min() > 200.0 and (Z[at < 450] == 130.0).all()


@pytest.mark.parametrize("hill, cut", [(134.0, True), (160.0, False)])
def test_water_over_the_end_of_the_dam_finds_a_way_down_to_the_river(hill, cut):
    """The ends of a dam pour onto the hillside. The cells there held the water higher than the pool, and at dams in Arkansas and Indiana the flow over the dam jumped back and forth between two steps."""
    from openeap.hec.dam_line import Axis

    x = np.arange(-1000.0, 1000.0, 10.0) + 5.0
    X = np.repeat(x[None], 100, axis=0)  # the dam runs along y = 0; its valley is 400 ft wide
    gr = ground.Ground(np.where(np.abs(X) < 200, 100.0, hill), -1000.0, 0.0, 10.0, 26918)
    was = gr.z.copy()
    mesh = shapely.box(-950, -950, 950, -100)
    cells = np.array([(a, b) for a in np.arange(-900.0, 950.0, 100.0) for b in np.arange(-900.0, -100.0, 100.0)])
    ax = Axis(np.zeros(2), np.array([1.0, 0.0]), np.array([0.0, -1.0]), 0.0, 1.0)
    dam = SimpleNamespace(crest=130.0, crest_length_ft=900.0, crest_coefficient=2.6, outlets=[])
    c = ras_scene._crossing(dam, 0.0, gr, mesh, cells, ax, 0.0, 100.0, 100.0, 131.0, 60.0, clear=True)
    S, Z = np.array(c.profile).T
    at = c.start - (S[1:] + S[:-1]) / 2
    foot = lambda u: float(gr.at(np.array([[-u, -120.0]]))[0])  # noqa: E731 (left is towards smaller x)
    if cut:
        assert (Z == 130.0).all() and c.capacity == pytest.approx(1.0, abs=0.02)  # the dam keeps its top
        down = [foot(u) for u in (440.0, 340.0, 240.0)]
        assert 128.0 - c.under < down[0] < 130.0 - c.under and down[0] > down[1] > down[2] and c.under < 10  # and the water a way to the river
        assert c.cut == pytest.approx(134.0 - down[2], abs=1.0) and foot(0.0) == 100.0
        assert (gr.z[-50:] == was[-50:]).all()  # further down the ground stays
    else:
        assert c.cut == 0.0 and (gr.z == was).all() and (np.minimum(Z[1:], Z[:-1])[np.abs(at) > 260] > 132.0).all()  # no way over a hill


def test_the_strip_at_the_foot_of_a_long_dam_ends_at_the_riverbed_not_in_a_pit():
    """It fell by 2% all the way along a dam in Pennsylvania 1,700 ft long and ended 14 ft under the riverbed, where the breach comes out."""
    x = np.arange(-1500, 1500, 10.0) + 5.0
    z = np.tile(np.where(np.abs(x) < 50, 95.0, 100.0 + np.maximum(np.abs(x) - 900, 0.0) * 0.1), (100, 1))  # a plain 1,800 ft wide with a riverbed 5 ft deep
    gr = ground.Ground(z.copy(), -1500.0, 500.0, 10.0, 26918)
    ax = ras_scene.Axis(np.array([0.0, 0.0]), np.array([1.0, 0.0]), np.array([0.0, -1.0]), 0.0, 1.0)
    u = np.arange(-1000, 1001, 20.0)
    deep = ras_scene._run_off(gr, ax, 0.0, 40.0, 200.0, u, np.where(np.abs(u - 950) <= 30, 101.0, np.nan), 10.0)
    row = gr.at(np.column_stack((u, np.full(len(u), -150.0))))
    assert gr.z.min() == 95.0 and deep > 4.0
    way = row[(u >= 50) & (u <= 940)]
    assert (np.diff(way) >= -1e-9).all() and way[0] < 95.5 and way[-1] == pytest.approx(101.0, abs=0.5)  # down to the river all the way
    assert np.array_equal(row[u < -60], gr.at(np.column_stack((u[u < -60], np.full((u < -60).sum(), 400.0)))))  # nothing goes over the other half of the dam: its ground stays


def test_the_mesh_starts_at_the_foot_of_the_dam_where_the_ground_is_cleared_for_the_breach():
    """At a dam in West Virginia with a wide foot the river's first steps opened the area up to 85 ft closer, onto ground 9 ft higher than the breach."""
    from openeap.hec.dam_line import Axis

    ax = Axis(np.zeros(2), np.array([1.0, 0.0]), np.array([0.0, -1.0]), 0.0, 1.0)
    down = np.column_stack([np.zeros(200), -np.arange(0.0, 8000.0, 40.0)])
    for cell in (50.0, 75.0, 150.0):
        assert ras_scene._behind(ax, down, 900.0, 0.0, 215.0, cell, 500.0).covers(shapely.box(-600, -214, 600, 0))
    along = np.vstack([np.column_stack([np.arange(0.0, 1500.0, 40.0), np.full(38, -100.0)]), down - [-1500.0, 0.0]])  # a stream that leaves round the end of the dam keeps its ground
    b = ras_scene._behind(ax, along, 900.0, 0.0, 215.0, 50.0, 500.0)
    assert b.contains(shapely.Point(0, -150)) and not b.contains(shapely.Point(900, -100))


def test_wmic_stand_in_answers_and_escapes():
    t = ras_run.wmic_script({"NumberOfCores": 8, "Name": "Core(TM) & <x>|%PATH%"})
    assert 'if /I "%~3"=="NumberOfCores" (echo NumberOfCores& echo 8)' in t
    assert not set("<>|") & set(t) and "%PATH%" not in t and "Core^(TM^)" in t


def test_programs_are_found_and_missing_ones_say_where_to_get_them(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENEAP_HMS", str(tmp_path / "none"))
    p = programs.find_hms()
    assert not p.usable and programs.HMS_URL in p.message() and "2025" not in p.message()
    assert "but not HEC-RAS 2025" in programs.Program("HEC-RAS", programs.RAS_URL, "OPENEAP_RAS", programs.MIN_RAS).message()
    old = programs.Program("HEC-RAS", programs.RAS_URL, "OPENEAP_RAS", (6, 0), tmp_path, "5.0.7")
    assert not old.usable and "too old" in old.message()


def test_a_processor_with_slow_cores_is_used_only_for_its_fast_ones(dam, monkeypatch):
    """HEC-RAS waits for the slowest core at every step: on a laptop with 4 fast and 4 slow ones the same flood took 141 seconds on all 8 and 96 on 4."""
    def told(kinds, bits=1, group=0):
        whole = lambda x, n: int(x).to_bytes(n, "little")  # noqa: E731
        return b"".join(whole(0, 4) + whole(48, 4) + bytes([bits > 1, k]) + bytes(20) + whole(1, 2) + whole((2**bits - 1) << (bits * i), 8) + whole(group, 2) + bytes(6) for i, k in enumerate(kinds))

    assert programs._fastest(told([1, 1, 1, 1, 0, 0, 0, 0])) == (4, 0b1111) and programs._fastest(told([0, 0, 1, 1], bits=2)) == (2, 0b11110000)
    assert programs._fastest(told([0] * 12)) == (12, 0)  # a processor with cores of one kind: Windows chooses
    assert programs._fastest(told([1, 0], group=1)) == (1, 0)  # more than 64 logical processors
    assert programs._fastest(b"") == (0, 0) == programs._fastest(bytes(100))
    run = dam.hms_run(dam())
    for fast, suggested in ((4, 4), (24, 8), (0, 0)):
        monkeypatch.setattr(programs, "fast_cores", lambda: (fast, 0))
        cores = session.sheet(run, "ras").var("cores")
        assert cores.suggested == cores.value == suggested and ("This computer has" in cores.why) == bool(fast)
    bound = []
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=SimpleNamespace(SetProcessAffinityMask=lambda process, bits: bound.append((process.value, bits.value)))), raising=False)
    monkeypatch.setattr(ras_run, "fast_cores", lambda: (4, 0b1111))
    # 1D on one core; 1D on all; four; all; more than there are fast ones
    for plan in ("UNET D1 Cores= 1 \r\n", "UNET D1 Cores= 0 \r\n", "UNET D1 Cores= 0 \r\nUNET D2 Cores= 4 \r\n", "UNET D1 Cores= 0 \r\nUNET D2 Cores= 0 \r\n", "UNET D1 Cores= 0 \r\nUNET D2 Cores= 8 \r\n"):
        ras_run._to_fast_cores(SimpleNamespace(_handle=77), plan)
    monkeypatch.setattr(ras_run, "fast_cores", lambda: (12, 0))
    ras_run._to_fast_cores(SimpleNamespace(_handle=77), "UNET D2 Cores= 4 ")
    assert bound == [(77, 0b1111)] * 2


def test_scene_follows_the_dam_and_the_valley(dam):
    run = dam.hms_run(dam())
    b = ras_scene.build(run, session.sheet(run, "ras"), http=object())
    sc = b.scene
    area = Polygon(sc.perimeter)
    assert b.datum == pytest.approx(300, abs=1.5) and b.axis.fit > 0.8 and abs(b.axis.middle) < 1
    # the spillway notch passes what 120 ft at C = 3.0 does with the dam's 2.6, and the dam keeps its 400 ft
    x, z = np.array(sc.dam_profile).T
    mid = np.arange(0.5, x[-1], 1.0)
    top, over = np.interp(mid, x, z), lambda e, h: np.clip(h - e, 0, None) ** 1.5
    h = b.datum + 45.0
    assert 2.6 * over(top, h).sum() == pytest.approx(3.0 * 120 * over(b.datum + 30.0, h), rel=0.04) and z.min() == pytest.approx(330, abs=1.5)
    assert np.hypot(*(sc.dam_line[-1] - sc.dam_line[0])) == pytest.approx(400 + 120 * 3.0 / 2.6, abs=0.5) and sc.dam_profile[-1][0] == pytest.approx(538.5, abs=0.2)
    # the mesh starts at the foot of the dam, not under it, and the breach is where the river leaves
    from shapely.geometry import LineString, Point

    assert not area.intersects(LineString(sc.dam_line)) and area.distance(LineString(sc.dam_line)) == pytest.approx(140, abs=25)
    assert not area.intersects(Polygon(sc.pool_polygon)) and area.contains(Point(b.river[len(b.river) // 2]))
    assert b.dam_from < b.breach_sta < b.dam_to
    names = [[t["name"] for t in i.streams] for i in sc.inflows]
    assert sorted(sum(names, [])) == ["Middle Creek", "Mill Brook"]  # nothing is known of what the unnamed one brings
    assert any("the Big River" in n and "does not add that river's own flow (about 900 cfs" in n for n in b.notes)  # the lidar shows its water, so its flow is in the ground
    for i in sc.inflows:  # just outside the edge
        assert LineString(i.line).disjoint(area) and area.distance(LineString(i.line)) < sc.cell_ft
    out = LineString(sc.outlet_line)
    assert not area.contains(Point(sc.outlet_line[2])) and out.distance(Point(b.river[-1])) < 2 * sc.cell_ft and out.length > 500
    assert {f["properties"]["name"] for f in ras_scene.outline(b)["features"]} >= {"2D flow area", "Dam", "River"}


def test_the_model_ends_at_a_large_river_with_room_for_the_flood(dam):
    """FEMA P-946 ends a study at the confluence with a large river that can carry the flood. A dam in South Carolina: 2.5 miles to the Savannah, and the maps went on along it."""
    from openeap.hec import large_river

    secs = [{"river_mile": m, "breach_cfs": q, "q_cfs": q + 5000.0} for m, q in ((0.2, 55000.0), (1.2, 24000.0), (2.2, 15700.0), (2.45, 11100.0), (2.7, 8100.0), (3.7, 3300.0))]
    river = {"name": "Savannah River", "river_mile": 2.51, "drainage_area_sqmi": 7127.0, "receiving_river": True, "mean_flow_cfs": 9265.0}
    brook = {"name": "Pole Branch", "river_mile": 0.96, "drainage_area_sqmi": 7.3, "receiving_river": False, "mean_flow_cfs": 9.5}
    got = large_river.find(secs, [river, brook])
    assert (got.name, got.mile, got.end_mi) == ("the Savannah River", 2.51, 2.7) and 8100 < got.breach_cfs < 11100 < got.holds_cfs
    assert large_river.own_flow(river) == 0.0 and large_river.own_flow(brook) == 9.5
    assert got.ends(2.45) and got.ends(2.7) and not got.ends(1.2) and not got.ends(3.7)
    assert large_river.find(secs, [{**river, "mean_flow_cfs": 2000.0}]) is None  # no room for the flood
    assert large_river.find(secs, [{**river, "drainage_area_sqmi": 60.0}]) is None  # small enough for a storm of its own
    assert large_river.find(secs, [{**river, "river_mile": 9.0}]) is None and large_river.find([], [river]) is None
    assert large_river.the("Salt Creek") == "Salt Creek" and large_river.the("Unnamed tributary") == "a larger river"

    run = dam.hms_run(dam())
    reach = ras_scene.Reach.of(run)
    assert reach.large_river is None and session.sheet(run, "ras").get("length_mi") == reach.length_mi
    big = next(t for t in reach.side_streams if t["name"] == "Big River")
    big["mean_flow_cfs"] = 1e6
    del reach.__dict__["large_river"]
    sheet = session.sheet(run, "ras")
    assert big["river_mile"] <= sheet.get("length_mi") < big["river_mile"] + 0.6 < reach.length_mi and "the Big River" in sheet.var("length_mi").why
    assert "2 side streams enter" in sheet.var("side_inflows").why


def test_a_closed_road_right_below_the_end_of_the_model_is_named(dam):
    """Below a dam in Kentucky a road's bank 0.8 miles past the end of the model backs the flood up: the last 1.5 miles stood up to 12 ft too low without it."""
    run = dam.hms_run(dam())
    reach = ras_scene.Reach.of(run)
    end, far = 1.0, 1.0 + 1.2 * ras_scene.BANK_FT / reach.slope_at(1.0) / 5280
    near = {"name": "W Bypass Rd crossing", "kind": "road crossing", "river_mile": 1.3}
    reach.crossings[:] = [near, {**near, "name": "Old Concord Ln crossing", "river_mile": 1.4}]
    assert reach.road_beyond(end)[0].startswith("W Bypass Rd crosses the river 0.3 miles below the end of this model. If its bank holds the flood back, the water")
    assert not reach.road_beyond(1.4) and not reach.road_beyond(reach.length_mi)
    assert "W Bypass Rd" not in session.sheet(run, "ras").var("length_mi").why
    run.project.models.ras["length_mi"] = end
    assert "W Bypass Rd crosses the river 0.3 miles" in session.sheet(run, "ras").var("length_mi").why
    reach.crossings[:] = [{**near, "river_mile": far}]
    assert not reach.road_beyond(end)  # so far down that its pond doesn't reach the model


def test_where_the_stream_runs_into_a_hill_the_valley_is_closed_and_the_user_is_asked(dam):
    from openeap.gates import Status
    from openeap.hec import ras1d, ras_settings
    from openeap.hec.hms_model import HecError
    from openeap.pipeline import stage_research

    run = dam.hms_run(dam())
    reach = ras_scene.Reach.of(run)
    last = reach.sections[-1]
    top = {**last, "river_mile": last["river_mile"] + 0.3, "station_ft": last["station_ft"] + 1500.0, "ground_ft": 480.0, "wse_ft": 480.0, "depth_ft": 0.0}
    reach.flood["hill"] = {"river_mile": last["river_mile"], "floor_ft": 262.0, "top_ft": 480.0, "lake_ft": 291.0, "top": top}
    how, why = ras_settings.suggest_method(reach, reach.length_mi)
    assert how == "2d" and "runs into a hill, so the valley is closed there" in why
    assert "runs into a hill" not in ras_settings.suggest_method(reach, reach.length_mi - 0.4)[1]  # a model that ends above the hill
    sheet = session.sheet(run, "ras")
    v, to = sheet.values(), ras_scene.projection(int(sheet.values()["epsg"]))
    whole, part = (ras_scene.valley_of(run, reach, {**v, "length_mi": n}, to) for n in (reach.length_mi, reach.length_mi - 0.4))
    assert whole.secs[-1]["ground_ft"] == 480.0 and part.secs[-1]["ground_ft"] < 350 and len(whole.secs) > len(part.secs)
    with pytest.raises(HecError, match="Choose 2D on the HEC-RAS list"):
        ras1d.build(run, sheet, http=object())
    asked = next(g for g in stage_research(run).checks if g.id == "research.stream_into_hill")
    assert asked.status is Status.SIGNOFF and "rises from 262 to 480 ft" in asked.message and "stand at about 291 ft, higher in a storm" in asked.message


def test_the_valley_below_the_end_of_the_model_does_not_count_for_its_cells(dam):
    """Pocantico Lake Dam in Westchester County, New York: the model ends 3.5 miles down at the Hudson, and with the Hudson's width in the mean the creek's narrow valley got cells of 150 ft."""
    run = dam.hms_run(dam())
    reach = ras_scene.Reach.of(run)
    whole, half = reach.length_mi, reach.length_mi / 2
    assert reach.area_to(whole) == pytest.approx(reach.corridor_area_sqft) and reach.width_to(whole) == pytest.approx(reach.corridor_area_sqft / whole / 5280)
    assert reach.area_to(whole + 1) == pytest.approx(reach.corridor_area_sqft * (whole + 1) / whole)  # nobody has looked further
    run.project.models.ras.update(method="2d", length_mi=round(half, 2))
    keys = ("cell_ft", "margin_ft", "terrain_ft")
    before = {k: session.sheet(run, "ras").var(k).suggested for k in keys}
    area = lambda s: sum((a["left_ft"] + a["right_ft"] + b["left_ft"] + b["right_ft"]) / 2 * (b["river_mile"] - a["river_mile"]) for a, b in zip(s, s[1:]))  # noqa: E731
    plain = [{**x, **{k: x[k] * 12 for k in ("left_ft", "right_ft")}} if x["river_mile"] > half + 0.3 else x for x in reach.sections]  # of a large river
    reach.corridor = shapely.affinity.scale(reach.corridor, area(plain) / area(reach.sections))
    reach.flood["sections"] = plain
    assert reach.width_to(whole) > 4 * reach.width_to(half)
    sheet = session.sheet(run, "ras")
    assert {k: sheet.var(k).suggested for k in keys} == before and f"over {half:.1f} miles" in sheet.var("method").why
    run.project.models.ras.pop("length_mi")
    assert session.sheet(run, "ras").var("cell_ft").suggested > before["cell_ft"]


def test_a_model_ends_where_its_user_says(dam):
    """The sections of the screening flood stand up to a mile and a half apart. At a dam in Kentucky a model of 4.1 miles ended at the section at mile 3.2, without a word, and a river that comes in between was missing."""
    run = dam.hms_run(dam())
    reach = ras_scene.Reach.of(run)
    n = next(i for i, x in enumerate(reach.sections) if x["river_mile"] > 1.0)
    a, b = reach.sections[n:n + 2]
    mile = a["river_mile"] + 0.6 * (b["river_mile"] - a["river_mile"])
    *own, last = reach.upto(mile)
    assert own == reach.sections[:n + 1] == reach.upto(a["river_mile"]) == reach.upto(a["river_mile"] + 0.04) and last["river_mile"] == pytest.approx(mile, abs=0.006)
    assert all(last[k] == pytest.approx(0.4 * a[k] + 0.6 * b[k]) for k in ("left_ft", "right_ft", "wse_ft", "depth_ft", "q_cfs"))
    v = session.sheet(run, "ras").values()
    to = ras_scene.projection(int(v["epsg"]))
    way = ras_scene.valley_of(run, reach, {**v, "length_mi": mile}, to)
    assert shapely.LineString(way.river).length / 5280 == pytest.approx(mile, abs=0.02) and way.secs[-1]["station_ft"] == pytest.approx(5280 * mile, rel=0.01)
    ends = shapely.LineString([to.transform(*last[k]) for k in ("left_edge", "right_edge")])
    assert ends.length == pytest.approx(last["left_ft"] + last["right_ft"], rel=0.01) and ends.distance(shapely.Point(way.river[-1])) < 5
    assert reach.upto(reach.length_mi) == reach.sections


def test_a_model_is_no_longer_than_the_river_that_openeap_looked_at(dam):
    """A longer one was taken, and the model ended where the look-up had ended, without a word."""
    from openeap.expert import entries

    run = dam.hms_run(dam())
    reach = ras_scene.Reach.of(run)
    far = reach.length_mi + 5
    with pytest.raises(ValueError) as e:
        session.edit(dam.path, run, "ras", {"length_mi": far})
    assert f"must be between 0.25 and {reach.length_mi:g} miles. OpenEAP has looked no further down the river yet." in str(e.value) and f"--miles {reach.length_mi + 10:g}" in str(e.value)
    with pytest.raises(ValueError) as e:
        session.edit(dam.path, run, "ras", {"length_mi": 0.1})
    assert "looked no further" not in str(e.value)
    run.project.models.ras["length_mi"] = far  # from an older project file
    s = session.sheet(run, "ras")
    assert s.get("length_mi") == reach.length_mi and [f.id for f in entries.look({"ras": s})] == ["entry_refused"]
    reach.flood["hill"] = {"river_mile": reach.length_mi}
    assert reach.no_further == "There the stream on the map runs into a hill"


def test_a_storm_run_lasts_until_the_side_streams_have_peaked_at_the_lower_end(dam):
    """At a dam in Kansas a side stream peaked 11 hours after the pool, and the run stopped before."""
    run = dam.hms_run(dam())
    reach = ras_scene.Reach.of(run)
    miles, start = reach.length_mi, reach.flood_start_hr()
    before, dry = (reach.hours(k, miles, start if k == "sdf" else 0.0) for k in ("sdf", "sunny_day"))
    side = run.cache["side_streams"]
    row = next(r for r in side["rows"] if r.get("peak_cfs"))
    q = side["hydrographs"][row["label"]]
    late = int(round(12 / side["dt_hr"]))
    side["hydrographs"][row["label"]] = 50 * np.concatenate([np.zeros(late), q])[:len(q)]  # a much larger stream, twelve hours later
    peak = (late + int(q.argmax())) * side["dt_hr"]
    there = reach.storm_peak_hr(miles)
    assert peak < there < peak + reach.travel_hr(miles) + 0.5 and reach.hours("sdf", miles, start) >= there - start + 1 > before
    assert reach.hours("sunny_day", miles) == dry
    run.cache.pop("side_streams")
    assert reach.storm_peak_hr(miles) == 0.0 and reach.hours("sdf", miles, start) <= before


# ------------------------------------------------------------------ the run and what comes back


def test_ras_results_reach_the_hydraulics_gate_and_go_stale(dam, fake):
    run = dam.hms_run(dam())
    said = []
    with pytest.raises(hms_model.HecError):
        ras_model.run_model(run, said.append, programs.Program("HEC-RAS", programs.RAS_URL, "X", (6, 0)))  # not installed
    meta = ras_model.run_model(run, said.append, PROG, http=object())
    assert list(meta["summary"]) == ["sdf_no_breach", "sdf", "sunny_day"]
    # the pool of the dam-intact run was lower than HEC-HMS's: the breach still starts
    assert fake["plans"][1].breach.trigger_elev < fake["built"].datum + run.record.get("breach.sdf.failure_pool_elev_ft") - 0.1
    assert any("the breach starts at" in n for n in meta["notes"])
    out = ras_model.results(run)
    for sid in meta["summary"]:
        g = shape(json.loads((out / f"inundation_{sid}.geojson").read_text())["features"][0]["geometry"])
        assert g.is_valid and g.contains(shape({"type": "Point", "coordinates": [TR.LON, TR.LAT - 0.02]}))
    rep = stage_hydraulics(run)
    by = {c.id: c for c in rep.checks}
    assert by["hydraulics.sdf.arrival_order"].status == Status.PASS and by["hydraulics.volume_error"].status == Status.PASS
    assert by["hydraulics.structures_covered"].status == Status.PASS
    rows = {r["scenario"]: r for r in run.cache["ras"].structures}
    assert rows["sdf"]["max_depth_ft"] > rows["sdf_no_breach"]["max_depth_ft"] and rows["sdf"]["arrival_hr"] > 0
    assert run.record.get("ras.sdf.peak_at_dam_cfs") == pytest.approx(30000, rel=0.005)
    # the stream has its own Manning's n, and what the land cover service left out is said
    table = dict(fake["built"].cover.table and [(i, n) for i, _, n in fake["built"].cover.table])
    assert table[1] == 0.045 and (fake["built"].cover.codes == 1).any() and any("land cover service did not answer" in n for n in meta["notes"])
    # water surfaces go back to the project's elevations
    first = next(r for r in run.cache["ras"].scenarios["sdf"] if r["xs"] == "Dam")
    assert 5 < first["peak_wse_ft"] < 20
    assert "not validated" in by["hydraulics.model_review"].message and "19% of the cross sections were within 0.5 ft and 63% within 2 ft" in by["hydraulics.model_review"].message
    assert "63% within 2 ft" not in by["hydraulics.validated"].message  # these words go into the plan, where such a comparison would only puzzle
    review = by["hydraulics.model_review"].value
    assert review["software"].startswith("HEC-RAS") and review["model"] == mark(meta["fingerprint"])  # the approval is for this run
    session.edit(dam.path, run, "ras", {"manning_n": 0.12})
    run = dam.hms_run(dam())
    c = next(c for c in stage_hydraulics(run).checks if c.id == "hydraulics.results")
    assert c.status == Status.FAIL and "out of date" in c.message


def test_the_ground_right_below_the_dam_gets_a_higher_n_as_in_the_cross_sections():
    codes = np.full((400, 800), 41, "uint8")  # 10 ft cells: the river runs east through the middle, from x = 1000
    codes[198:202] = ras_cover.CHANNEL
    table = [(0, "NoData", 0.08), (1, "Stream channel", 0.04), (41, "Deciduous forest", 0.15)]
    river = np.array([[1000.0, 2000.0], [8000.0, 2000.0]])
    got, rows = ras_cover.below_dam(codes, 0.0, 4000.0, 10.0, table, river, 100.0, 2.0, 2000.0)
    n = {k: q for k, _, q in rows}
    at = lambda x, y: n[int(got[int((4000 - y) / 10), int(x / 10)])]  # noqa: E731
    assert [at(x, 2300) for x in (1150, 1700, 2200, 2700, 3200)] == pytest.approx([0.15 * k for k in (1.875, 1.625, 1.375, 1.125, 1.0)], abs=1e-4)
    assert at(1150, 2000) == pytest.approx(0.075) and at(3200, 2000) == 0.04 and at(5000, 2000) == 0.04
    assert len({name for _, name, _ in rows}) == len(rows) == 3 + 2 * ras_cover.STEPS and codes.max() == 41  # HEC-RAS finds n by the name of the class
    assert ras_cover.below_dam(codes, 0.0, 4000.0, 10.0, table, river, 100.0, 1.0, 2000.0) == (codes, table)


def test_the_classes_of_the_land_cover_have_numbers_that_hec_ras_takes(tmp_path):
    """South Carolina, 2D, on FEMA's model: its sections have 41 values of Manning's n, each a class of its own and again in the four steps right below the dam. The numbers went up to 267, and HEC-RAS left every cell face at one n."""
    import h5py
    import rasterio

    def tried(many):
        more = [(120 + i, f"FEMA's model, n {0.03 + 0.001 * i:.3f}", round(0.03 + 0.001 * i, 3)) for i in range(many)]
        table = [(0, "NoData", 0.08), (1, "Stream channel", 0.04), (41, "Deciduous forest", 0.15), *more]
        codes = np.resize(np.array([k for k, *_ in table], "uint16"), (30, 60))
        got, rows = ras_cover.numbered(codes, table)
        a, b = ({k: q for k, _, q in t} for t in (table, rows))
        assert len({name for _, name, _ in rows}) == len(rows) == len(b) and max(b) <= 255 and got.max() <= 255 and rows[:3] == table[:3]
        return codes, table, got, rows, max(abs(a[int(k)] - b[int(q)]) for k, q in zip(codes.ravel(), got.ravel()))

    codes, table, got, rows, _ = tried(100)
    assert got is codes and rows is table  # nothing to do
    *_, rows, off = tried(150)
    assert len(rows) == 153 and off == 0.0
    *_, rows, off = tried(400)
    assert len(rows) <= 256 and 0 < off <= 0.001
    codes, table, *_ = tried(150)
    hdf = ras_cover.write_layer(tmp_path / "LandCover", codes, 0.0, 300.0, 10.0, 2248, table)
    with h5py.File(hdf) as f, rasterio.open(hdf.with_suffix(".tif")) as t:
        assert f["Raster Map"]["ID"][()].max() == t.read(1).max() == 255


def test_the_breach_pours_onto_low_ground_only():
    g = valley.ground()
    ax = ras_scene.Axis(np.array([valley.X0, valley.Y0]), np.array([0.0, 1.0]), np.array([1.0, 0.0]), 0.0, 1.0)
    before = g.z.copy()
    deep = ras_scene._breach_floor(g, ax, 0.0, 120.0, 125.0, 150.0, 300.0)
    at = lambda x, y: float(g.at([[valley.X0 + x, valley.Y0 + y]])[0])  # noqa: E731
    assert 6 < deep < 8  # the valley side is 7 ft up at the edge of the breach
    assert at(150, 140) == at(240, -140) == 300.0 and at(150, 0) < 300.0  # the river stays as low as it is
    changed = g.z != before
    assert abs(changed.sum() * 100 - 2 * 143 * 145) < 6000  # and nothing else is touched
    assert at(150, 160) > 307 and at(260, 140) > 305
    # it ends at the foot of a road that stands across the valley there, on whatever slant: in Nebraska it ran right through one that was blocked
    g = valley.ground()
    crest = np.array([[valley.X0 + 215.0, valley.Y0 + 600.0], [valley.X0 + 185.0, valley.Y0 - 600.0]])
    ras_scene._breach_floor(g, ax, 0.0, 120.0, 125.0, 150.0, 300.0, [(crest, 30.0)])
    assert at(150, 140) == at(140, -140) == 300.0 and at(185, 140) > 306 and at(230, -140) > 305


def test_a_road_right_below_the_dam_is_asked_about_and_a_road_on_the_dam_is_not():
    """The research calls every road within 500 ft of the dam's point one on the dam. At 21 of 249 dams one of them stands on a bank of its own below the dam, up to 26 ft high."""
    from openeap.hec import roads

    g = valley.ground()
    cols = (np.arange(g.z.shape[1]) + 0.5) * g.step + g.x0 - valley.X0
    for at, top in ((60.0, 330.0), (130.0, 312.0), (330.0, 311.0)):  # a road on the dam's face, one along its toe, and a highway 210 ft below that
        g.z[:, np.abs(cols - at) < 20] = np.maximum(g.z[:, np.abs(cols - at) < 20], top)
    river = np.array([[valley.X0, valley.Y0], [valley.X0 + 4000.0, valley.Y0]])
    secs = [{"station_ft": s, "left_ft": 600.0, "right_ft": 600.0, "depth_ft": 15.0} for s in np.arange(0.0, 4001.0, 500.0)]
    road = lambda at, name: {"name": name, "river_mile": at / 5280, "longitude": valley.X0 + at, "latitude": valley.Y0, "kind": "road crossing", "note": "at the dam (within 500 ft of the NID point): probably the crest or "  # noqa: E731
                             "toe road; closes in an emergency", "line": [[valley.X0 + at, valley.Y0 - 900], [valley.X0 + at, valley.Y0 + 900]]}

    class Same:
        def transform(self, x, y):
            return x, y

    got, none = roads.survey(g, river, secs, [road(60, "Dam Rd crossing"), road(130, "Toe Rd crossing"), road(330, "State Hwy 9 crossing")], Same(), lambda mile: 1.0, 120.0, 4000.0)
    assert [(r.name, round(r.s, -1)) for r in got] == [("State Hwy 9", 330)] and got[0].height > 7
    here = {"toe_ft": 120.0, "method": "2d"}
    assert roads.no_room(got[0], {**here, "cell_ft": 100.0}) == "" and "Cells of 100 ft have room" in roads.no_room(got[0], {**here, "cell_ft": 150.0})
    assert "too close for a 1D model" in roads.no_room(got[0], {**here, "method": "1d"})
    dam = lambda pool: SimpleNamespace(project=SimpleNamespace(breach_bottom=got[0].over - 10.0, dam=SimpleNamespace(normal_pool_elev_ft=pool)))  # noqa: E731
    assert "holds water up to 10 ft above the bottom of the breach when it is closed, and the pool stands 15 ft above it" in roads.drowns(got[0], dam(got[0].over + 5.0))
    assert roads.drowns(got[0], dam(got[0].over + 25.0)) == roads.drowns(got[0], dam(None)) == ""


def test_the_breach_opens_down_to_the_streambed_where_the_lidar_shows_higher_ground(dam):
    y = yaml.safe_load(dam.path.read_text())
    y["dam"]["streambed_elev_ft"] = y["dam"].get("streambed_elev_ft", 0.0) - 4.0  # as if the lidar showed 4 ft of water
    dam.path.write_text(yaml.safe_dump(y))
    run = dam.hms_run(dam())
    b, plans, _, notes = ras_model.write_model(run, http=object())
    want = y["dam"]["streambed_elev_ft"] + b.datum
    assert {p.breach.bottom_elev for p in plans if p.breach} == {round(want, 2)} and b.low_ground == pytest.approx(want - 0.1) and b.foot_ft > want + 3
    assert sum("ft above the bottom of the breach" in n for n in notes) == 1 and not any("breach stops" in n for n in notes)
    toe = float(session.sheet(run, "ras").get("toe_ft"))
    lowest = lambda s: np.nanmin(b.ground.at(np.array([b.axis.at + (toe + s) * b.axis.down + k * b.axis.left for k in range(-300, 301, 20)])))  # noqa: E731
    assert lowest(15.0) == pytest.approx(want - 0.1, abs=0.02) and lowest(70.0) > want + 3  # a slot at the foot of the dam. A wider hole swallowed a quarter of a small flood in Oklahoma
    assert [n for n in notes if "a slot 30 ft wide" in n]
    # and where the user keeps the ground as it is, it stops at the ground
    session.edit(dam.path, run, "ras", {"breach_floor": False})
    run = dam.hms_run(dam())
    b, plans, _, notes = ras_model.write_model(run, http=object())
    assert all(p.breach.bottom_elev == pytest.approx(b.foot_ft + 0.1, abs=0.01) for p in plans if p.breach) and any("breach stops" in n for n in notes)


def test_a_shape_that_the_library_loses_when_it_is_made_smaller_comes_back():
    from openeap.shapes import shrunk

    class Lossy:
        """What GEOS 3.14 does with the valley below a dam in Oklahoma, at just this width."""
        def buffer(self, r, **how):
            return Polygon() if r == -150.0 else shapely.box(0, 0, 1000, 1000).buffer(r, **how)

    assert shrunk(Lossy(), 150.0).area == pytest.approx(700.0**2, rel=0.002)
    assert shrunk(shapely.box(0, 0, 1000, 1000), 150.0).equals(shapely.box(150, 150, 850, 850))
    assert shrunk(shapely.box(0, 0, 100, 1000), 60.0).is_empty  # narrower than that: nothing is left


def test_flow_is_the_same_all_the_way_through_a_cut(dam, fake):
    run = dam.hms_run(dam())
    ras_model.run_model(run, lambda s: None, PROG, http=object())
    b = fake["built"]
    pl = ras_read.read(ras_scene.folder(run) / "model" / "openeap.p02.hdf", "sdf")
    near, far = (ras_read.Cuts(pl.mesh, b.river).flow(pl, s).max() for s in (1000.0, 9000.0))
    assert near == pytest.approx(30000 * np.exp(-1000 / 60000), rel=0.05) and far == pytest.approx(30000 * np.exp(-9000 / 60000), rel=0.05)
    dep = ras_read.Depth(pl, b.ground, Polygon(b.scene.perimeter))
    mid = b.river[len(b.river) // 2]
    d = dep.at(np.array([mid, mid + [0, 1e6]]))
    assert d[0] > 5 and np.isnan(d[1])


def test_a_side_stream_counts_in_the_flood_only_from_where_it_joins_it():
    """12 by 5 cells: the river in row 0, a side stream beside it in rows 3 and 4. Between them a dry ridge that ends at column 8. At columns 3 to 5 the flood runs round an island too."""
    n, m = 12, 5
    k = lambda i, j: i * m + j  # noqa: E731
    centers = np.array([[i * 100.0 + 50, j * -100.0] for i in range(n) for j in range(m)])
    along = [(k(i, j), k(i + 1, j)) for i in range(n - 1) for j in range(m)]
    across = [(k(i, j), k(i, j + 1)) for i in range(n) for j in range(m - 1)]
    dry = {k(i, 2) for i in range(8)} | {k(4, 0)}  # the ridge, and the island in the river
    q = [0.0] * len(along)
    for f, (a, _) in enumerate(along):
        i, j = divmod(a, m)
        q[f] = {0: 0.0 if 3 <= i <= 4 else 60.0, 1: 100.0 if 3 <= i <= 4 else 40.0, 3: 30.0}.get(j, 0.0)
    depth = np.array([0.0 if c in dry else 5.0 for c in range(n * m)])
    mesh = ras_read.Mesh(centers, np.zeros(n * m), np.array(along + across), np.ones(len(along) + len(across)), np.ones(n * m, bool))
    pl = types.SimpleNamespace(top=depth, face_flow=np.array([q + [0.0] * len(across)] * 2))
    cuts = ras_read.Cuts(mesh, np.array([[0.0, 0.0], [1200.0, 0.0]]))
    assert [round(float(cuts.flow(pl, s).max())) for s in (100, 300, 450, 700, 1000)] == [100, 100, 100, 100, 130]
    pl.top = np.where(np.arange(n * m) // m == 6, 0.0, depth)  # and where a dry row parts the flood, all of it counts
    assert round(float(cuts.flow(pl, 1000).max())) == 130


def test_the_flood_line_runs_between_the_pixels_not_along_them():
    x, y = np.meshgrid(np.arange(2.5, 4000, 5), np.arange(3997.5, 0, -5))
    z = 100 + np.abs((x - 2000) * 0.8 + (y - 2000) * 0.6) * 0.05  # a valley at an angle to the grid; 5 ft deep water is 100 ft wide each way
    gr = ground.Ground(z.astype("float32"), 0.0, 4000.0, 5.0, 2248)
    g = np.arange(50.0, 4000, 100)
    cx, cy = (a.ravel() for a in np.meshgrid(g, g))
    n = len(cx)
    low = gr.at(np.column_stack((cx, cy))) - 4.0
    m = SimpleNamespace(real=np.ones(n, bool), centers=np.column_stack((cx, cy)), low=low,
                        face_cells=np.array([(i, i + 1) for i in range(n - 1) if (i + 1) % len(g)]))
    pl = SimpleNamespace(mesh=m, top=np.where(low < 104.9, 105.1, low))
    lim = ras_read.Depth(pl, gr, shapely.box(0, 0, 4000, 4000)).limit()
    assert lim.geom_type == "Polygon" and not lim.interiors
    assert len(shapely.get_coordinates(lim)) < 60  # long straight pieces, no steps
    edge = shapely.get_coordinates(lim.exterior.segmentize(20.0))
    edge = edge[((edge > 100) & (edge < 3900)).all(axis=1)]
    off = np.abs(np.abs((edge[:, 0] - 2000) * 0.8 + (edge[:, 1] - 2000) * 0.6) - 100.0)
    assert len(edge) > 200 and off.max() < 2.6  # within half a pixel of the true edge


def test_a_flow_that_jumps_from_step_to_step_follows_the_falling_pool():
    ev = [(300.0, 0.0), (340.0, 8000.0)]  # 200 ac-ft a foot
    into = 500.0

    def flood(t):
        q = np.where(t < 1.0, 0.0, np.where(t < 1.5, (t - 1.0) * 2 * 60000.0, 60000.0 * np.exp(-(t - 1.5) / 0.6)))
        return q, 338.0 - (np.r_[0.0, np.cumsum((q[1:] + q[:-1]) / 2 * np.diff(t) * 3600)] - into * t * 3600) / 43560.0 / 200.0

    t = np.arange(0.0, 6.01, 1 / 12)
    true, pool = flood(t)
    said = true.copy()
    k = np.flatnonzero(t > 2.0)
    said[k] += np.where(np.arange(len(k)) % 3 == 0, -40000.0, 15000.0)
    pl = ras_read.Plan("sdf", None, t, None, None, None, None, said, pool, 1.0, None, None, 0.2, 0.0)
    assert 0.15 < ras_read.follow_the_pool(pl, ev, (60, np.full(8, into))) < 0.6
    after = t > 1.5
    assert pl.dam_flow.max() == said.max() and np.abs(pl.dam_flow[after] - true[after]).max() < 0.04 * true.max() and (pl.dam_flow >= 0).all()
    pl.dam_flow = true.copy()
    assert not ras_read.follow_the_pool(pl, ev, (60, np.full(8, into))) and (pl.dam_flow == true).all()  # a steady one is left as HEC-RAS has it
    # an even number of steps between two outputs hides the jumps: what is written is always the low one, all through the peak
    fine = np.arange(0.0, 6.0, 1 / 360)
    real, falls = flood(fine)
    pl = ras_read.Plan("sdf", None, t, None, None, None, None, 0.7 * real, falls, 1.0, None, None, 0.2, 0.0, dam_hr=fine)
    assert ras_read.follow_the_pool(pl, ev, (60, np.full(8, into))) == pytest.approx(0.3, abs=0.03)
    assert abs(pl.dam_flow.max() - real.max()) < 0.03 * real.max() and len(pl.dam_flow) == len(fine)
    assert ras_read.follow_the_pool(pl, ev, (60, np.full(8, into))) == 0.0  # and it then agrees with the pool


def test_the_level_of_a_large_lake_says_little_about_a_few_seconds():
    """HEC-RAS settles a level to about 0.01 ft. On 2,000 acres that is 87,000 cfs for ten seconds, and none of it is an error of the flow."""
    ev, t = [(300.0, 0.0), (340.0, 80000.0)], np.arange(0.0, 6.0, 1 / 360)
    q = 60000.0 * np.exp(-(((t - 2.0) / 1.2) ** 2))
    pool = 338.0 - np.r_[0.0, np.cumsum((q[1:] + q[:-1]) / 2 * 10.0)] / 43560.0 / 2000.0 + np.random.default_rng(3).uniform(-0.01, 0.01, len(t))
    assert ras_read.steps_to_compare(t, pool, q, ev) > 200 and ras_read.steps_to_compare(t, pool, q, [(300.0, 0.0), (340.0, 400.0)]) == ras_read.FLIPS
    pl = ras_read.Plan("sdf", None, t, None, None, None, None, q.copy(), pool, 1.0, None, None, 0.2, 0.0)
    assert not ras_read.follow_the_pool(pl, ev, (60, np.zeros(8))) and (pl.dam_flow == q).all()
    pl.dam_flow = 0.8 * q
    assert ras_read.follow_the_pool(pl, ev, (60, np.zeros(8))) == pytest.approx(0.2, abs=0.03)  # a real one still shows


def test_the_hydrograph_at_the_dam_is_read_as_often_as_hec_ras_writes_it(tmp_path):
    import h5py

    with h5py.File(tmp_path / "a.p01.hdf", "w") as f:
        assert ras_read.hydrograph(f, "SA 2D Area Conn/Dam/Structure Variables", 0) is None
        g = f.create_group(ras_read.HYDRO)
        g["Time"] = np.arange(7) / 8640.0  # every 10 seconds
        g["SA 2D Area Conn/Dam/Structure Variables"] = np.column_stack([[0, 0, 500, 900, 700, 400, 100], np.zeros(7)])
        g[ras_read.LEVELS] = np.linspace(120.0, 119.0, 7)[:, None]
        t, q, z = ras_read.hydrograph(f, "SA 2D Area Conn/Dam/Structure Variables", 0)
    assert t[1] == pytest.approx(10 / 3600) and q.max() == 900 and z[-1] == 119.0
    # the files for the report keep only the points that the shape needs
    t = np.arange(0.0, 10.0, 1 / 360)
    q = np.where(t < 1, 50.0, np.where(t < 1.2, 50 + 5 * (t - 1) * 30000.0, 30050.0 * np.exp(-(t - 1.2))))
    few = ras_read.fewer(t, q)
    assert len(few) < 0.1 * len(t) and np.abs(np.interp(t, *few.T) - q).max() < 0.0003 * q.max() and few[:, 1].max() == pytest.approx(q.max())


@pytest.mark.parametrize("step, want, has", [(3, 20, "15SEC"), (8, 20, "2MIN"), (12, 5, "1MIN"), (24, 30, "2MIN"), (5, 60, "1MIN"), (2, 1, "2SEC"), (0.5, 6, "6SEC"), (10, 24, "20SEC"), (60, 60, "1MIN"),
                                             (300, 60, "5MIN"), (60, 3600, "1HOUR")])
def test_the_hydrographs_are_written_after_a_whole_number_of_steps(step, want, has):
    """HEC-RAS 6.6 refuses any other interval, and at 12 or 24 seconds it stops in the middle of the run: it can't store that."""
    assert ras_files.written_every(step, want) == has
    assert all(ras_files.written_s(x, 1) <= 60 and ras_files.written_s(x, 1) in ras_files.WRITES for x in RS.STEPS)


def test_water_made_after_the_flood_has_left_the_dam_is_told_apart():
    t = np.arange(0.0, 8.01, 1 / 30)
    ev = [(300.0, 0.0), (340.0, 8000.0)]  # 200 ac-ft a foot
    true = np.where(t < 1.0, 0.0, np.where(t < 1.5, (t - 1.0) * 2 * 20000.0, 20000.0 * np.exp(-(t - 1.5) / 0.6)))
    gone = np.r_[0.0, np.cumsum((true[1:] + true[:-1]) / 2 * np.diff(t) * 3600)] - 500.0 * t * 3600
    pl = ras_read.Plan("sdf", None, t, None, None, None, None, true, 338.0 - gone / 43560.0 / 200.0, 1.0, None, None, 2.5, 0.0)
    into = (60, np.full(10, 500.0))
    assert abs(ras_read.made_early(pl, ev, into)) < 0.1
    pl.dam_flow = true + np.where(t > 4.0, 300.0, 0.0)  # 100 ac-ft from nowhere, long after the peak
    assert abs(ras_read.made_early(pl, ev, into)) < 0.1
    pl.dam_flow = 1.05 * true
    assert 4.5 < ras_read.made_early(pl, ev, into) < 5.5
    few = slice(None, None, 15)  # results every half hour can't tell
    pl.t_hr, pl.pool, pl.dam_flow = t[few], pl.pool[few], true[few]
    assert np.isnan(ras_read.made_early(pl, ev, into))


@pytest.mark.parametrize("method, error, early, status, said", [
    ("2d", 0.4, 0.2, "PASS", None), ("2d", 2.1, 0.3, "PASS", "when the flood had left the dam"), ("2d", 2.1, 1.6, "WARN", "Shorten"), ("2d", 2.1, None, "WARN", "Shorten"), ("2d", 7.0, 0.3, "WARN", "Shorten"),
    ("1d", 0.4, 0.2, "PASS", None), ("1d", 1.1, 0.5, "WARN", "put the cross sections closer together")])  # in Indiana the water came out of the river, below a road, while the flood passed
def test_the_gate_on_the_volume_error_asks_when_the_water_was_made(method, error, early, status, said):
    from openeap.pipeline import _ras_run_checks

    rep = GateReport("hydraulics")
    _ras_run_checks(rep, {"method": method, "summary": {"sdf": {"volume_error_pct": 0.9 if early == 0.3 and error < 5 else 0.1}, "sunny_day": {"volume_error_pct": error, **({} if early is None else {"volume_error_early_pct": early})}}})
    item = next(c for c in rep.checks if c.id == "hydraulics.volume_error")
    assert item.status == Status[status] and f"{error:.2f}% (sunny_day)" in item.message and (said is None or said in item.message) and (method == "2d" or "later" not in item.message)


@pytest.mark.parametrize("method, left, status, says", [  # left: share of the steps, furthest off, share without the three cells that are off most often, how many cells
    ("2d", (0.0, 0.01, 0.0, 0), "PASS", "solved each step of its runs"),
    ("2d", (0.0, 0.46, 0.0, 0), "PASS", "(at most 0.46 ft)"),
    ("2d", (48.4, 4.4, 0.1, 7), "PASS", "In 48% of its steps (sdf) HEC-RAS went on while the water level in one of a few cells was still more than half a foot off, by 4.4 ft at most"),
    ("2d", (25.4, 8.8, 0.0, 1), "PASS", "in one and the same cell"),
    ("2d", (23.9, 10.2, 6.1, 10), "WARN", "at 10 different cells in turn"),
    ("2d", (89.2, 15.5, 26.4, 31), "WARN", "much of what it wrote down does not solve"),
    ("1d", (0.6, 0.7, 0.0, 1), "PASS", "In 0.6% of its steps (sdf) HEC-RAS went on while the water level in some cross section"),
    ("1d", (0.02, 3.0, 0.0, 1), "WARN", "In less than 0.1% of its steps"),  # one step is enough to set the highest water of a cross section
    ("1d", (6.7, 0.9, 0.0, 1), "WARN", "Shorten the computation interval"),
    ("2d", 0.0001, None, ""),  # results of OpenEAP 0.12: HEC-RAS's summary leaves out the cells, so its small number says nothing
    ("1d", 0.9, "WARN", "0.900 ft (sdf)"),
])
def test_the_gate_on_unsolved_steps_reads_them_and_not_hec_ras_s_summary(method, left, status, says):
    from openeap.hec.ras_read import Unsolved, left_row
    from openeap.pipeline import _ras_run_checks

    old = isinstance(left, float)
    row = lambda x: {"ws_error_ft": 0.0 if old else x.ft, **({} if old else left_row(x))}  # noqa: E731
    rep = GateReport("hydraulics")
    _ras_run_checks(rep, {"method": method, "summary": {"sunny_day": row(Unsolved(0.0, 0.0, 0.0, 0)), "sdf": {"ws_error_ft": left} if old else row(Unsolved(*left))}})
    item = next((c for c in rep.checks if c.id == "hydraulics.ws_error"), None)
    assert (item is None) == (status is None)
    if item:
        assert item.status == Status[status] and says in item.message and ("Shorten" in item.message) == (status == "WARN")
        assert old or item.value == round(left[0 if method == "1d" else 2], 1) and item.expected.startswith("<= 2% of the steps")


def test_the_gate_tells_the_error_that_hec_ras_names_from_the_water_that_is_missing():
    from openeap.pipeline import _ras_run_checks

    rep = GateReport("hydraulics")
    _ras_run_checks(rep, {"method": "1d", "summary": {"sdf": {"volume_error_pct": 0.02}, "sunny_day": {"volume_error_pct": 0.01, "volume_error_hec_pct": 6.716}}})
    item = next(c for c in rep.checks if c.id == "hydraulics.volume_error")
    assert item.status == Status.PASS and "0.02% (sdf)" in item.message and "HEC-RAS's own log names 6.7% for sunny_day" in item.message


def test_hec_ras_is_never_asked_to_wait_longer_than_it_can():
    """HEC-RAS 6.6 takes a count of steps over 100 as 1, and then doubles its interval at once."""
    pl = ras_files.Plan("sunny_day", "Sunny-day breach", datetime(2030, 1, 1), 10.0, 100.0, (60, np.zeros(11)), courant=(1.0, 0.4), double_after=120)
    text = ras_files.plan(pl, 1, "6.60")
    assert "Computation Time Step Count To Double=100\n" in text and "UNET WFX= 3 " in text
    assert "UNET ZSATol= 0.0001 " in text and "UNET ZTol= 0.02 " in text  # or a small reservoir gives the valley 3% more water than it loses


def test_hec_ras_can_take_the_interval_of_the_plan():
    """HEC-RAS lets its longest interval end on every map. Where three doublings do not, it takes an interval of its own: 2.5 seconds instead of 4 with maps every 2 minutes."""
    for step, every, times in ((3, 2, 3), (4, 2, 1), (6, 2, 2), (3, 5, 2), (4, 5, 0), (6, 5, 1), (0.5, 1, 3)):
        pl = ras_files.Plan("sdf", "Design flood breach", datetime(2030, 1, 1), 10.0, 100.0, (60, np.zeros(11)), interval=f"{step:g}SEC", mapping_interval=f"{every}MIN", courant=(1.0, 0.1))
        assert f"Computation Time Step Max Doubling={times}\n" in ras_files.plan(pl, 1, "6.60") and (every * 60 / (step * 2**times)).is_integer()


def test_the_design_flood_starts_before_the_storm_has_filled_the_ponds(dam):
    """At Lake Needwood the side streams had brought an eighth of the storm's water before the dam let any through."""
    run = dam.hms_run(dam())
    reach, side, rr = ras_scene.Reach.of(run), run.cache["side_streams"], run.cache["sdf_routing"]
    row = next(r for r in side["rows"] if r.get("peak_cfs"))
    q, near = side["hydrographs"][row["label"]], float(row["river_mile"])
    came = np.cumsum(rr.outflow) / rr.outflow.sum()
    side["hydrographs"] = {}
    alone = reach.flood_start_hr()
    before, after = np.interp([alone, alone + 1.5], rr.t_hr, came)
    assert before < 0.012 and after > 0.01
    side["hydrographs"] = {row["label"]: 20000.0 * np.interp(np.arange(len(q)) * side["dt_hr"], [0.0, 2.0, 8.0, 30.0], [0.0, 1.0, 3.0, 0.0])}
    assert reach.flood_start_hr() == 1.0 < alone < rr.t_hr[int(rr.outflow.argmax())] and reach.flood_start_hr(near - 0.2) == alone  # a stream below the model's end does not count
    run.cache.pop("sdf_routing")
    assert reach.flood_start_hr() == 0.0


def test_a_river_in_1d_starts_before_the_dam_lets_more_through_than_on_any_day(dam):
    """HEC-RAS settles a river in 1D at its first flow. At 109 cfs instead of the everyday 5 the ponds above the closed roads below a dam in New Hampshire were full before the storm: 8,420 acre-feet."""
    run = dam.hms_run(dam())
    reach, rr = ras_scene.Reach.of(run), run.cache["sdf_routing"]
    run.cache["side_streams"]["hydrographs"] = {}

    def lets(before, then=8000.0):
        """A little water over the spillway from the fourth hour on, and the flood in the tenth."""
        run.cache["sdf_routing"] = replace(rr, outflow=np.where(rr.t_hr < 4, before, np.where(rr.t_hr < 10, before + 60.0, then)))

    lets(1.0)
    assert (reach.flood_start_hr(), reach.flood_start_hr(calm=14.0), reach.flood_start_hr(calm=100.0)) == (10.0, 3.0, 9.0)
    lets(50.0)  # a dam that always lets 50 cfs through: from the first moment on, the river has never carried less
    assert reach.flood_start_hr(calm=14.0) == 3.0
    lets(1.0)
    starts = {}
    for way in ("1d", "2d"):
        run.project.models.ras["method"] = way
        x = session.sheet(run, "ras").var("sdf_start_hr")
        starts[way] = x.suggested
        assert ("as if its first flow had run for ever" in x.why) == (way == "1d")
    assert starts == {"1d": 3.0, "2d": 10.0}


def test_a_storm_flood_that_comes_minutes_sooner_is_not_the_failures_flood(dam, fake, monkeypatch):
    """Two dams in South Carolina: the maps said that their failure raises the design flood by 1 ft or more down to mile 10.2. It did so down to mile 1.7. At mile 10.2 the storm's own flood came
    ten minutes sooner, its highest water was the same."""
    t = np.arange(0.0, 12.0, 1 / 12)
    storm = 100.0 + 12.0 * np.exp(-(((t - 6.5) / 1.5) ** 2))  # rises by up to 7 ft an hour
    plan = lambda w: SimpleNamespace(t_hr=t, wse=w[:, None], breach_hr=0.0)  # noqa: E731
    ahead, wave = 0.2 + np.interp(t + 1 / 6, t, storm), storm + 3.0 * ((t > 2.0) & (t < 3.0))
    assert ras_read.arrival(plan(ahead), plan(storm), np.array([0]), np.array([95.0]))[0] > 4.0 and ras_read.only_sooner(plan(ahead), plan(storm), 0, 95.0)
    assert not ras_read.only_sooner(plan(wave), plan(storm), 0, 95.0) and not ras_read.only_sooner(plan(wave), plan(storm), 0, np.nan)
    assert not ras_read.only_sooner(plan(0.2 + np.interp(t + 25 / 60, t, storm)), plan(storm), 0, 95.0)  # 25 minutes sooner is more than the added volume alone does

    real, n = ras_read._stay, [0]

    def stay(pl, base, cells, ground, since=None):
        a, up = real(pl, base, cells, ground, since)
        if base is not None and len(cells) == 1:
            n[0] += 1
            a[:] = np.nan if n[0] == 3 else 0.1 * n[0]
        return a, up

    asked = []
    monkeypatch.setattr(ras_read, "_stay", stay)
    monkeypatch.setattr(ras_read, "only_sooner", lambda pl, base, cell, ground: asked.append(cell) or len(asked) != 2)
    run = dam.hms_run(dam())
    ras_model.run_model(run, lambda s: None, PROG, http=object())
    with open(ras_model.results(run) / "profiles.csv", newline="", encoding="utf-8") as f:
        got = [bool(r["arrival_hr"]) for r in csv.DictReader(f) if r["scenario"] == "sdf"]
    assert got[:6] == [True, True, False, False, True, False] and not any(got[6:])  # down to the first place without it nobody asks, below it only a flood of its own counts


def test_a_side_stream_filling_the_bed_is_not_the_arrival_of_the_flood():
    t = np.arange(0, 20.1, 0.25)
    side = 2.0 * np.clip(t / 3, 0, 1)  # a side stream wets the dry bed 2 ft deep in the first 3 hours
    flood = 4.0 * np.clip((t - 10) / 2, 0, 1)  # the breach flood comes at 10 hours
    wse = (100 + side + flood)[:, None]
    pl = ras_read.Plan("sunny_day", None, t, wse, wse.max(axis=0), None, None, None, None, 0.0, None, None, 0.0, 0.0)
    early, late = (ras_read.arrival(pl, None, np.array([0]), np.array([100.0]), np.array([x]))[0] for x in (0.0, 8.0))
    assert early == pytest.approx(1.5, abs=0.05) and late == pytest.approx(10.5, abs=0.05)


def test_the_lowest_way_past_a_bank():
    g = ground.Ground(np.full((100, 100), 10.0, "float32"), 0.0, 500.0, 5.0, 2248)
    g.z[45:55, :] = 40.0
    a, b = np.array([250.0, 400.0]), np.array([250.0, 100.0])
    assert ras_scene.spill_level(g, a, b) == pytest.approx(40, abs=0.6)
    g.z[45:55, 80:84] = 14.0  # a gap to one side of the straight way
    assert ras_scene.spill_level(g, a, b) == pytest.approx(14, abs=0.6)


def test_land_cover_that_arrives_in_part_is_asked_for_again_and_filled_from_the_nearest_points():
    asked = []

    class Server:
        down = True

        def get_text(self, url, params):
            box = [q for k, q in params if k == "subset"]
            asked.append(box)
            if self.down and len(asked) > 1:
                raise OSError("500")
            (y0, y1), (x0, x1) = ([float(q) for q in b.split("(")[1][:-1].split(",")] for b in box)
            nx, ny = int((x1 - x0) / 0.0003) + 2, int((y1 - y0) / 0.0003) + 2
            return (f"Grid range: GeneralGridEnvelope[0..{nx - 1}, 0..{ny - 1}]\n" + "".join(
                f'PARAMETER["{k}", {v}]\n' for k, v in (("elt_0_0", 0.0003), ("elt_0_2", x0), ("elt_1_1", -0.0003), ("elt_1_2", y1)))
                + "Band 0:\n" + "\n".join(" ".join(["41"] * nx) for _ in range(ny)))

    from pyproj import Transformer

    x, y = Transformer.from_crs(4326, 2248, always_xy=True).transform(-77.0, 39.1)  # on the line between two parts
    http, got = Server(), {}
    codes, error = ras_cover.classes(http, 2248, x - 5000, y + 3000, 60, 100, 100.0, got)
    assert error is not None and (codes == 41).any() and (codes == 0).any()
    filled = ras_cover.nearest(codes, np.array([[x - 4000, y], [x + 4000, y]]), [None, 21], x - 5000, y + 3000, 100.0)
    assert set(np.unique(filled)) == {21, 41} and (filled[codes == 41] == 41).all()
    before, http.down = len(asked), False
    codes, error = ras_cover.classes(http, 2248, x - 5000, y + 3000, 60, 100, 100.0, got)
    assert error is None and (codes == 41).all() and len(asked) == before + 1


def test_the_stream_is_found_where_the_lidar_has_it_and_drawn_into_the_land_cover(tmp_path):
    import rasterio

    x, y = np.arange(2000) * 5.0 + 2.5, 1000 - np.arange(400) * 5.0 - 2.5
    bend = 110 * np.sin(x / 500)  # the mapped line runs straight at y = 0
    g = ground.Ground((300 - 0.004 * x[None] + 0.01 * np.abs(y[:, None])).astype("float32"), 0.0, 1000.0, 5.0, 2248)
    g.z[np.abs(y[:, None] - bend[None]) < 15] -= 5
    line = ras_cover.channel_line(g, np.array([[v, 0.0] for v in np.arange(0, 10001, 100.0)]))
    assert np.abs(line[:, 1] - np.interp(line[:, 0], x, bend)).max() < 25
    codes = ras_cover.draw_channel(np.full((200, 1000), 41, "uint8"), line, lambda s: 40.0, 0.0, 1000.0, 10.0)
    assert 0.8 < (codes == 1).sum() * 100 / (40 * np.hypot(*np.diff(line, axis=0).T).sum()) < 1.2
    hdf = ras_cover.write_layer(tmp_path / "LandCover", codes, 0.0, 1000.0, 10.0, 2248, [(0, "NoData", 0.08), (1, "Stream channel", 0.045), (41, "Deciduous forest", 0.15)])
    with rasterio.open(hdf.with_suffix(".tif")) as f, h5py.File(hdf) as h:
        assert f.crs.to_epsg() == 2248 and set(np.unique(f.read(1))) == {1, 41} and f.overviews(1)
        assert dict(zip(h["Raster Map"]["ID"], h["Raster Map"]["Name"]))[1] == b"Stream channel"
        assert dict(zip(h["Variables"]["Name"], h["Variables"]["ManningsN"]))[b"Deciduous forest"] == pytest.approx(0.15)
    assert 25 < ras_cover.bankfull_width_ft(12.8) < 35


def test_a_stream_narrower_than_a_2d_cell_is_drawn_wider_in_the_land_cover(tmp_path):
    """HEC-RAS gives each side of a cell one Manning's n and one hydraulic radius. Two miles below a dam in Oklahoma, with woods beside a creek 16 ft wide, a small flood came out at 450 cfs in 2D and at 810 in
    1D. With the creek drawn 40 ft wide it was 608."""
    from types import SimpleNamespace

    from shapely.geometry import box

    from openeap.hec import ras_scene

    g = ground.Ground((300 + 0.01 * np.abs(np.arange(400) * 5.0 - 997.5))[:, None].repeat(1200, axis=1).astype("float32"), 0.0, 1000.0, 5.0, 2248)
    river, rc = np.array([[v, 0.0] for v in np.arange(0, 5001, 100.0)]), SimpleNamespace(run=SimpleNamespace(offline=True, project=SimpleNamespace(root=str(tmp_path)), outdir=tmp_path, cache={}), area_at=lambda m: 2.0)
    creek = ras_cover.bankfull_width_ft(2.0)

    def drawn(cell, **v):
        notes = []
        c = ras_scene._cover(rc, g, river, box(0, -500, 5000, 500), 2248, {"manning_n": 0.08, "channel_n": 0.045, "creek_times": 2.5, **v}, None, print, notes, cell)
        return (c.codes == ras_cover.CHANNEL).sum() * c.step**2 / 5000.0, notes

    assert 12.0 < creek < 25.0
    wide, notes = drawn(100.0)
    assert wide == pytest.approx(2.5 * creek, rel=0.25) and f"drawn {2.5 * creek:.0f} ft wide in the land cover at the dam, where it is about {creek:.0f} ft wide" in notes[-1]
    assert drawn(30.0)[0] == pytest.approx(30.0, rel=0.25)  # never wider than a cell
    for cell, v in ((0.0, {}), (100.0, {"creek_times": 1.0})):  # a cross section keeps stream and plain apart by itself
        wide, notes = drawn(cell, **v)
        assert wide <= 20.5 and not any("drawn" in n for n in notes)  # one or two pixels of 10 ft
    assert drawn(100.0, channel_ft=150.0)[0] == pytest.approx(150.0, rel=0.1)  # a river wider than the cells stays as it is


def test_the_streams_line_keeps_out_of_a_quarry_beside_it():
    """Below a dam in Ohio the ground 100 ft beside the creek falls 95 ft into a quarry. The lowest way down the valley leads through it, and the 1D model had its riverbed there."""
    x, y = np.arange(2000) * 5.0 + 2.5, 1000 - np.arange(400) * 5.0 - 2.5
    bend = 110 * np.sin(x / 500)
    river = np.array([[v, 0.0] for v in np.arange(0, 10001, 100.0)])
    z = np.repeat((300 - 0.004 * x)[None], 400, axis=0) + 0.01 * np.abs(y[:, None])
    z[np.abs(y[:, None] - bend[None]) < 15] -= 5
    pool = (x > 7000) & (x < 7400)  # deep, but in the stream itself: it stays there
    z[:, pool] -= 8.0 * (np.abs(y[:, None] - bend[None, pool]) < 40)
    quarry, rim = ((np.abs(x[None] - 3600) < a) & (y[:, None] < -b) for a, b in ((500, 70), (520, 50)))
    z = np.where(quarry, 200.0, np.where(rim, z + 6.0, z)).astype("float32")
    line = ras_cover.channel_line(ground.Ground(z, 0.0, 1000.0, 5.0, 2248), river)
    assert np.abs(line[:, 1] - np.interp(line[:, 0], x, bend)).max() < 25 and line[np.abs(line[:, 0] - 3600) < 500, 1].min() > 0


def test_land_cover_comes_as_one_grid_on_the_models_projection():
    from pyproj import Transformer

    to = Transformer.from_crs(4326, 2248, always_xy=True)
    x, y = to.transform(-77.12, 39.10)

    class Server:
        def get_text(self, url, params):
            lat, lon = ([float(v) for v in q.split("(")[1].rstrip(")").split(",")] for k, q in params if k == "subset")
            a, c = 0.0003, -0.0003
            c0, c1, r0, r1 = int(lon[0] / a) - 1 + 10**6, int(lon[1] / a) + 1 + 10**6, int((lat[1] - 50) / c) - 1, int((lat[0] - 50) / c) + 1
            lo = a * (np.arange(c0, c1 + 1) - 10**6)
            body = "\n".join(" ".join("41" if v < -77.12 else "21" for v in lo) for _ in range(r1 - r0 + 1))
            return (f"Grid range: GeneralGridEnvelope[{c0}..{c1}, {r0}..{r1}]\n" + "".join(f'PARAMETER["{k}", {v}]' for k, v in
                    (("elt_0_0", a), ("elt_0_2", -a * 10**6), ("elt_1_1", c), ("elt_1_2", 50.0))) + "\nBand 0:\n" + body)

    codes, error = ras_cover.classes(Server(), 2248, x - 5000, y + 3000, 300, 1000, 10.0)
    assert error is None
    assert (codes[:, :490] == 41).mean() > 0.99 and (codes[:, 510:] == 21).mean() > 0.98 and not (codes == 0).any()


def test_a_first_look_with_large_cells_sizes_the_mesh(dam, fake, monkeypatch):
    run = dam.hms_run(dam())
    cell = session.sheet(run, "ras").values()["cell_ft"]
    computed, scenes, fetched = [], [], []
    fake_run, get = ras_run.compute, ground.fetch

    def compute(prog, prj, i, limit, say):
        computed.append((i, prj.with_suffix(f".p{i:02d}").read_text()))
        scenes.append(fake["built"].scene)
        return fake_run(prog, prj, i, limit, say)

    monkeypatch.setattr(ras_run, "compute", compute)
    monkeypatch.setattr(ground, "fetch", lambda *a, **k: (fetched.append(1), get(*a, **k))[1])
    meta = ras_model.run_model(run, lambda s: None, PROG, http=object())
    # the look, one more for the sunny-day flood, a few minutes for the land cover on both meshes, then the real runs, the quickest first; lidar once
    assert [i for i, _ in computed] == [2, 3, 1, 3, 3, 1, 2] and len(fetched) == 1
    dates = [next(ln for ln in text.splitlines() if ln.startswith("Simulation Date=")) for i, text in computed if i == 1]
    assert dates[0] != dates[1]  # the short plan is put back as it was
    look, real = scenes[0], scenes[-1]
    assert look.cell_ft >= 2 * cell and real.cell_ft == cell and len(look.cells) < len(real.cells)
    wide, narrow = Polygon(look.perimeter), Polygon(real.perimeter)
    assert wide.area > 1.5 * narrow.area and narrow.difference(wide.buffer(cell)).area < 0.02 * narrow.area
    # everything the flood reached in the look is inside, with the room beside it
    pl = ras_read.read(Path(meta["project"]).with_suffix(".p02.hdf"), "sdf")
    assert len(ras_read.touches_edge(pl, real)) <= 3 and meta["cells"] == len(real.cells) and real.dam_side.equals(look.dam_side)
    assert computed[0][1] != computed[-1][1] == Path(meta["project"]).with_suffix(".p02").read_text()


@pytest.mark.parametrize("deep,which,more", [(60.0, 2, True), (6.0, 2, True), (60.0, 1, True), (60.0, 2, False)])
def test_a_flood_that_stands_against_the_edge_of_the_final_mesh_gets_a_wider_one(dam, fake, monkeypatch, deep, which, more):
    """At a dam in Ohio the final flood stood a foot higher than in the first look and met the edge of the mesh in a side valley. which: the design flood with the breach (2), or with the dam standing (1), which is nowhere
    else in the valley here. more: whether the terrain past the edge, where the model has none yet, can be had."""
    session.edit(dam.path, dam(), "ras", {"cell_ft": 200})
    run = dam.hms_run(dam())
    computed, said, scenes, fake_run, place = [], [], [], ras_run.compute, []
    kept, stood, asked, look, spot = [], ras_model.stood, [], ras_model._first_look, lambda b: Point(b.river[0]).buffer(50.0)
    monkeypatch.setattr(ras_model, "stood", lambda r, b, had: (kept.append(r), asked.append(had), stood(r, b, had))[2])
    monkeypatch.setattr(ras_model, "_first_look", lambda sheet, plans, b, *a: (lambda seen, hours: (replace(seen, had=spot(b)), hours))(*look(sheet, plans, b, *a)))

    def compute(prog, prj, i, limit, say):
        hdf, b = fake_run(prog, prj, i, limit, say), fake["built"]
        computed.append(i)
        scenes.append(b)
        if i == which and computed.count(which) == 2:  # the design flood on the final mesh, the first time
            import h5py

            with h5py.File(hdf, "r+") as f:
                top = f[f"{ras_read.BASE}/Summary Output/2D Flow Areas/{ras_files.AREA}/Maximum Water Surface"]
                edge, lines = Polygon(b.scene.perimeter).exterior, shapely.MultiLineString([x.line for x in b.scene.inflows])
                e = shapely.get_coordinates(shapely.line_interpolate_point(edge, np.arange(0.0, edge.length, 100.0)))
                by = np.hypot(*(e[:, None] - b.river[None]).transpose(2, 0, 1)).argmin(axis=1)
                e, by = (q[(by > len(b.river) // 4) & (by < 3 * len(b.river) // 4) & (lines.distance(shapely.points(e)) > 1500)] for q in (e, by))  # water this high beside an inflow line would be that stream's own flood
                out = (e - b.river[by]) / np.hypot(*(e - b.river[by]).T)[:, None]
                rise = b.ground.at(e + 500.0 * out) - b.ground.at(e)
                mid = e[np.nanargmin(rise) if deep > 6 else np.nanargmax(rise)]  # where the valley goes on past the edge, or where the hillside begins there
                place.append(mid)
                c = f[f"{ras_read.GEO}/Cells Center Coordinate"][()][: len(b.scene.cells)]
                k = np.flatnonzero(np.hypot(*(c - mid).T) < 1200)
                z = top[()]
                if which == 1:
                    z[0, : len(c)] = f[f"{ras_read.GEO}/Cells Minimum Elevation"][()][: len(c)]
                z[0, k] = np.maximum(z[0, k], b.ground.at(c[k]) + deep)
                top[...] = z
        return hdf

    monkeypatch.setattr(ras_run, "compute", compute)
    if not more:
        def none(run, area, beyond, epsg, v, http, say, notes, computed=False):
            if computed:
                raise ras_scene.NoFurtherGround("and the terrain there did not come (no answer). The flood's limit is cut off in a straight line there.")

        monkeypatch.setattr(ras_scene, "_further_ground", none)
    meta = ras_model.run_model(run, said.append, PROG, http=object())
    if not more:  # the floods are not run once more into the same end
        assert computed == [2, 3, 1, 3, 3, 1, 2] and meta["cells"] == len(scenes[-1].scene.cells) and Path(meta["project"]).with_suffix(".p02.hdf").exists()
        assert any("design flood breach runs on past the end of the terrain, and the terrain there did not come (no answer)" in x and "Run HEC-RAS again later" in x for x in meta["notes"])
        assert any("touches the edge of the mesh" in x for x in meta["notes"])
        return
    if deep == 6.0:  # the hillside right behind the edge is higher than that water: a wider mesh would show the same flood
        assert computed == [2, 3, 1, 3, 3, 1, 2] and not any("reaches the edge" in str(x) for x in said) and not any("touches the edge" in x for x in meta["notes"])
        return
    # as before, then the floods of that mesh once more after their land cover. The sunny-day flood on its own mesh too, if the spillway moved with the wider mesh, and the strip below it in the ground
    a, b = scenes[6], scenes[-1]
    stays = all(np.array_equal(x.scene.dam_profile, y.scene.dam_profile) for x, y in ((a, b), (a.sunny, b.sunny)))
    assert computed == [2, 3, 1, 3, 3, 1, 2, 1, *([] if stays else [3, 3]), 1, 2] and any("reaches the edge of the mesh" in str(x) for x in said)
    first, wider = Polygon(a.scene.perimeter), Polygon(b.scene.perimeter)
    at = Point(place[0])
    assert first.exterior.distance(at) < 1 and wider.contains(at) and wider.exterior.distance(at) > 200 and meta["cells"] == len(b.scene.cells)
    assert wider.area < 1.6 * first.area
    assert not any("touches the edge" in x for x in meta["notes"])
    m, wet = kept[0].mesh, kept[0].top > kept[0].mesh.low + 0.5  # both design floods count for the new mesh, the one here and the one all along the valley
    far = np.hypot(*(m.centers - place[0]).T)
    assert len(kept) == 1 and wet[m.real & (far < 600)].all() and wet[m.real & (far > 2_000)].sum() > 100
    assert asked[0].covers(spot(b))  # the terrain that the first look asked for stays in the wider mesh's


def test_a_finished_flood_holds_on_a_mesh_that_is_still_the_same():
    X, Y = np.meshgrid(np.arange(0, 2000, 10.0), np.arange(0, 2000, 10.0))
    cells = np.column_stack([q.ravel() for q in np.meshgrid(np.arange(50, 1000, 100.0), np.arange(50, 1000, 100.0))])
    z = np.full(X.shape, 100.0, "float32")

    def built(change=lambda b: None):
        b = SimpleNamespace(scene=SimpleNamespace(cells=cells.copy(), perimeter=np.array([(0, 0), (1000, 0), (1000, 1000), (0, 1000)], float), cell_ft=100.0, dam_line=np.array([(0, 1000), (1000, 1000)], float),
                                                  dam_profile=[(0, 120.0), (900, 120.0), (900, 110.0), (1000, 110.0)]), ground=ground.Ground(z.copy(), 0.0, 2000.0, 10.0, 2248))
        change(b)
        return b

    wet = cells[cells[:, 0] < 300]
    assert ras_model.same_mesh(built(), built(), wet) and not ras_model.same_mesh(None, built(), wet)
    dig = lambda x: lambda b: b.ground.z.__setitem__((slice(140, 150), slice(int(x / 10), int(x / 10) + 5)), 90.0)  # noqa: E731
    assert not ras_model.same_mesh(built(), built(dig(200)), wet) and ras_model.same_mesh(built(), built(dig(800)), wet)  # in the water, and on dry ground far from it
    assert not ras_model.same_mesh(built(), built(lambda b: setattr(b.scene, "dam_profile", b.scene.dam_profile[:2])), wet)
    assert not ras_model.same_mesh(built(), built(lambda b: setattr(b.scene, "cells", cells[1:])), wet)


def beside_a_ridge(beyond: float) -> tuple:
    """(ground, the first look's twin of a finished run): a valley 1,400 ft wide that runs south, with a low ridge on its east side. beyond: how the ground goes on past the ridge, in feet
    per foot. The flood stands 2 ft over the ridge in a stretch of 600 ft, against the edge of the mesh."""
    X, Y = np.meshgrid(np.arange(-3000, 9000, 20.0) + 10, np.arange(4000, -8000, -20.0) - 10)
    z = 100 + np.clip(np.abs(X) - 700, 0, 100) * 0.1  # both sides rise 10 ft
    z = np.where(X > 800, 110 + beyond * (X - 800), z) + np.where(X > 800, np.clip(np.abs(Y + 2000) - 300, 0, None) * 0.05, 0)
    z = np.where(X < -800, 110 + 0.3 * (-800 - X), z)
    g = ground.Ground(z.astype("float32"), -3000.0, 4000.0, 20.0, 2248)
    edge = np.array([(850.0, y) for y in (-1750.0, -1850.0, -1950.0, -2050.0, -2150.0, -2250.0)])
    mesh = Polygon([(-900, 3000), (900, 3000), (900, -7000), (-900, -7000)])
    return g, ras_scene.FirstLook(mesh.buffer(-150), mesh, edge, np.full(6, 112.0), 100.0, bed=np.full(6, 110.0 + 50 * beyond - 1))


def test_water_that_runs_off_over_the_edge_leaves_the_model_a_little_further_on():
    lines = [np.array([(-900.0, -7010.0), (900.0, -7010.0)])]
    dam_line = np.array([(-300.0, 3000.0), (0.0, 3000.0), (300.0, 3000.0)])
    g, seen = beside_a_ridge(-0.02)  # into the next valley
    far = seen.on(g).bounds[2]
    assert 2100 < far < 2500
    mesh = Polygon(seen.on(g).buffer(300).exterior)
    out = ras_scene._ways_out(g, mesh, seen, lines, dam_line, 100.0)
    assert out and [o.name for o in out] == [f"Outlet {k + 2}" for k in range(len(out))]
    for o in out:
        assert not mesh.intersects(LineString(o.line)) and mesh.distance(LineString(o.line)) < 60 and LineString(o.line).bounds[0] > 1500 and 0.01 < o.slope <= 0.02
    assert max(LineString(o.line).length for o in out) > 500
    # the same water in front of a side valley that climbs: it stands level there, and nothing leaves
    g, seen = beside_a_ridge(0.0005)
    assert 4500 < seen.on(g).bounds[2] < 5000
    assert not ras_scene._ways_out(g, Polygon(seen.on(g).buffer(300).exterior), seen, lines, dam_line, 100.0)
    # in the first look on large cells the water may still find its level: followed all the way, no way out yet
    g, seen = beside_a_ridge(-0.02)
    assert replace(seen, bed=None).on(g).bounds[2] > 5000


def test_what_leaves_by_a_second_way_is_in_the_files_and_told():
    from openeap.hec.ras_files import Outflow

    line = np.array([(1_900_000.0, 640_000.0), (1_900_300.0, 640_000.0), (1_900_600.0, 640_000.0)])
    t = np.arange(0, 5, 0.5)
    q = np.where(t > 1, 1000.0, 0.0)
    b = SimpleNamespace(scene=SimpleNamespace(more_out=[Outflow("Outlet 2", line, 0.01)]), epsg=3735)
    pl = lambda part: SimpleNamespace(t_hr=t, outlet_flow=q, more_out={"Outlet 2": part * q})  # noqa: E731
    say = ras_model._second_ways(b, {"sdf": pl(0.25), "sdf_no_breach": pl(0.1)})
    assert len(say) == 1 and "design flood breach run 25% of the water, up to 250 cfs" in say[0] and "second way" in say[0]
    assert not ras_model._second_ways(b, {"sdf": pl(0.004)})


def test_a_first_look_that_is_made_again_for_more_hours_counts_for_as_many(monkeypatch):
    """Lake Needwood on an ordinary computer: 6 minutes for 24 hours, then 13 for 48. OpenEAP held all 19 against the 24 hours, took the computer for seven times as slow, and promised 5 hours 40 minutes more."""
    from openeap.hec.ras_files import Plan

    began, rising = [], iter([True, False])
    flood = Plan("sunny_day", "Sunny-day breach", datetime(2030, 1, 1), 24.0, 330.0, (15, np.array([20.0, 20.0])))
    monkeypatch.setattr(ras_model.progress, "of", lambda say: SimpleNamespace(start=lambda key, base_s: began.append((key, base_s))))
    monkeypatch.setattr(timing, "plan_s", lambda b, pl, look: 7 * pl.hours)
    monkeypatch.setattr(ras_files, "write_plan", lambda *a, **k: None)
    monkeypatch.setattr(ras_run, "compute", lambda *a: None)
    for name, x in {"read": lambda *a: None, "still_rising": lambda r, river: next(rising), "flood_ground": lambda *a: None}.items():
        monkeypatch.setattr(ras_model.ras_read, name, x)
    sheet = SimpleNamespace(var=lambda key: SimpleNamespace(changed=False))
    b = SimpleNamespace(scene=SimpleNamespace(cell_ft=280.0), ground=None)
    ras_model._sunny_look(sheet, [flood], b, {"cell_ft": 100.0, "sunny_day_cell_ft": 0.0, "step_s": 5.0}, Path("openeap.prj"), PROG, 1, lambda s: None)
    assert began == [("sunny_look", 168.0), ("sunny_look", 336.0)] and flood.hours == 24.0


@pytest.mark.parametrize("mine", [False, True])
def test_the_first_look_says_how_long_the_storm_runs_have_to_be(monkeypatch, mine):
    """At Lake Needwood blocked roads held the flood up. The real run in 2D stopped after 13 hours, with the breach flood 11 miles down the valley and 4 to go, and only the checks said so, an hour later."""
    from openeap.hec.ras_files import Plan

    n, looked, said = 100, [], []
    mesh = ras_read.Mesh(np.zeros((n, 2)), np.full(n, 100.0), np.zeros((0, 2), int), np.zeros(0), np.ones(n, bool), np.full(n, 280.0**2))

    def look(quick, *a):
        t = np.arange(0.0, quick.hours + 1e-9, 1 / 6)
        water = 100.0 + 20.0 * np.clip((t[:, None] - np.linspace(8.0, 15.6, n)) / 2.0, 0.0, 1.0)  # the flood needs 17.6 hours to the last cell
        looked.append(quick.hours)
        return SimpleNamespace(mesh=mesh, t_hr=t, wse=water, top=water.max(axis=0), dam_flow=np.array([0.0, 90_000.0]))

    flood = Plan("sdf", "Design flood breach", datetime(2030, 1, 1), 13.0, 330.0, (15, np.full(200, 20.0)))
    monkeypatch.setattr(ras_model.progress, "of", lambda say: SimpleNamespace(start=lambda key, base_s: None))
    monkeypatch.setattr(timing, "plan_s", lambda b, pl, look: 60.0)
    monkeypatch.setattr(ras_model, "_largest", lambda plans, v, longer: (2, replace(plans[0]), 5.0))
    monkeypatch.setattr(ras_files, "write_plan", lambda scene, pl, *a, **k: monkeypatch.setattr(ras_run, "compute", lambda *a: pl))
    for name, x in {"read": look, "touches_edge": lambda *a, **k: np.array([], int), "own_floods": lambda *a: None, "flood_ground": lambda *a, **k: None, "wet_ground": lambda *a, **k: None}.items():
        monkeypatch.setattr(ras_model.ras_read, name, x)
    monkeypatch.setattr(ras_model.Highest, "of", lambda r, b: None)
    sheet = SimpleNamespace(var=lambda key: SimpleNamespace(changed=mine and key == "sdf_hours"))
    b = SimpleNamespace(scene=SimpleNamespace(cell_ft=280.0, perimeter=[(0, 0), (1, 0), (1, 1)], dam_side=None), ground=None, river=None)
    seen, hours = ras_model._first_look(sheet, [flood], b, {"cell_ft": 100.0}, Path("openeap.prj"), PROG, 1, said.append)
    assert flood.hours == 13.0 and seen.cell_ft == 280.0
    assert (looked, hours) == (([13.0], 0.0) if mine else ([13.0, 26.0], np.ceil(ras_model.SLOWER * 18.0) + 1.0))  # the user's own length stays, and the checks ask about it
    assert mine or any("Looking again for 26 hours" in x for x in said)


def test_the_narrow_sunny_day_flood_gets_a_finer_mesh_of_its_own(dam, fake, monkeypatch):
    """At two real dams it was three cells wide, and its water came out 1.4 and 2.0 ft lower than with smaller cells."""
    session.edit(dam.path, dam(), "ras", {"cell_ft": 200})
    run = dam.hms_run(dam())
    computed, said, fake_run = [], [], ras_run.compute
    monkeypatch.setattr(ras_run, "compute", lambda prog, prj, i, limit, say: (computed.append((i, prj.with_suffix(f".p{i:02d}").read_text())), fake_run(prog, prj, i, limit, say))[1])
    cover, drawn = ras_scene._cover, []
    monkeypatch.setattr(ras_scene, "_cover", lambda *a: (drawn.append(a[-1]), cover(*a))[1])
    keys = [s.key for s in timing.ras_steps(run, session.sheet(run, "ras"))]
    assert keys.index("look") < keys.index("sunny_look") < keys.index("mesh")
    meta = ras_model.run_model(run, said.append, PROG, http=object())
    b, plans, prj = fake["built"], fake["plans"], Path(meta["project"])
    assert [p.geometry for p in plans] == [1, 1, 2] and b.of("sunny_day") is b.sunny and b.of("sdf") is b
    wide, own = b.scene, b.sunny.scene
    assert own.cell_ft <= 0.75 * wide.cell_ft and meta["sunny_day_cells"] == len(own.cells) and meta["cells"] == len(wide.cells)
    stage_hydraulics(run)
    assert ["Cells for the sunny-day flood", f"{own.cell_ft:g} ft, picked by OpenEAP"] in words.model_rows(run)  # the draft said 0 ft
    assert Polygon(own.perimeter).area < 0.7 * Polygon(wide.perimeter).area  # along the river only, and from the dam to the end
    assert LineString(b.river).difference(Polygon(own.perimeter)).length < 1.05 * LineString(b.river).difference(Polygon(wide.perimeter)).length + 2 * wide.cell_ft
    assert float(plans[2].interval[:-3]) < float(plans[0].interval[:-3])  # smaller cells, shorter steps
    # the look, the look at the small flood, the land cover in both geometries, the runs
    assert [i for i, _ in computed] == [2, 3, 1, 3, 3, 1, 2]
    files = {i: prj.with_suffix(f".p{i:02d}").read_text() for i in (1, 2, 3)}
    assert "Geom File=g02" in files[3] and all("Geom File=g01" in files[i] for i in (1, 2)) and computed[4][1] == files[3]
    text = prj.read_text()
    assert "Geom File=g01" in text and "Geom File=g02" in text and prj.with_suffix(".rasmap").read_text().count('Type="RASGeometry"') == 2
    assert f"Storage Area 2D Points= {len(own.cells)} " in prj.with_suffix(".g02").read_text()
    assert {i.name for i in own.inflows} == set(plans[2].side_inflows)
    names = [f["properties"]["name"] for f in json.loads((ras_scene.folder(run) / "layout.geojson").read_text())["features"]]
    assert "Finer mesh of the sunny-day flood" in names
    assert (ras_model.results(run) / "inundation_sunny_day.geojson").exists()

    # one mesh for all runs, where the user wants that
    session.edit(dam.path, run, "ras", {"sunny_day_cell_ft": 200})
    run = dam.hms_run(dam())
    computed.clear()
    assert "sunny_look" not in [s.key for s in timing.ras_steps(run, session.sheet(run, "ras"))]
    meta = ras_model.run_model(run, said.append, PROG, http=object())
    assert [i for i, _ in computed] == [1, 3]  # the land cover and the sunny-day flood. The first look and the two design floods are those from before
    alone = fake["built"]  # because the finer mesh had left the ground and the stream in the land cover as they were
    assert alone.sunny is None and np.array_equal(alone.ground.z, b.ground.z, equal_nan=True) and set(drawn) == {200.0}
    assert "sunny_day_cells" not in meta and "Geom File=g02" not in Path(meta["project"]).read_text()


def test_the_sunny_day_floods_own_mesh_gets_wider_where_the_water_reaches_its_edge(dam, fake, monkeypatch):
    session.edit(dam.path, dam(), "ras", {"cell_ft": 200})
    run = dam.hms_run(dam())
    real = ras_read.flood_ground  # what the mesh is laid on, not what the width of the flood is taken from
    monkeypatch.setattr(ras_read, "flood_ground", lambda pl, scene, gr, more, own=None: LineString(fake["built"].river).buffer(10.0) if more else real(pl, scene, gr, more))
    monkeypatch.setattr(ras_model.RS, "sunny_room", lambda cell, width: 0.0)
    made, own_mesh = [], ras_scene.own_mesh
    monkeypatch.setattr(ras_scene, "own_mesh", lambda *a: (made.append(own_mesh(*a)), made[-1])[1])
    said = []
    meta = ras_model.run_model(run, said.append, PROG, http=object())
    size = [Polygon(b.scene.perimeter).area for b in made]
    assert len(made) >= 2 and size[1] > 1.2 * size[0] and any("wider" in x for x in said)
    b, dry = fake["built"], fake["plans"][2]
    assert b.sunny is made[-1] and {i.name for i in b.sunny.scene.inflows} == set(dry.side_inflows) and meta["sunny_day_cells"] == len(made[-1].scene.cells)
    lines = lambda text: [x for x in text.splitlines() if "Time=" not in x]  # noqa: E731
    assert lines(ras_files.geometry(b.sunny.scene, "6.20", b.cover is not None)) == lines(Path(meta["project"]).with_suffix(".g02").read_text())


def test_the_cells_of_the_sunny_day_floods_own_mesh_follow_its_width():
    v = {"cell_ft": 150.0, "step_s": 5.0, "margin_ft": 300.0, "length_mi": 5.0, "sunny_day_hours": 9.0}
    size = lambda width, miles=5.0, hours=9.0: RS.sunny_cell(v, width, miles * 5280, hours)  # noqa: E731
    assert [size(w) for w in (190.0, 320.0, 500.0, 650.0)] == [30.0, 50.0, 75.0, 100.0]
    assert size(1000.0) == 100.0 and size(2500.0) == 100.0  # six cells and more anyway, but not much larger than the others'
    assert size(60.0) >= 20.0 and size(190.0, miles=40.0, hours=30.0) > size(190.0)  # a long river: as small as the time allows
    assert RS.sunny_cell(dict(v, cell_ft=25.0, step_s=1.0), 900.0, 26400.0, 9.0) == 25.0  # small enough as it is
    assert RS.finer_step(5.0, 0.5) == 2.0 and RS.finer_step(5.0, 1.0) == 5.0 and RS.finer_step(0.5, 0.1) == RS.SECONDS[0]
    cell, cells = RS.sunny_mesh(v, 1.4 * 5 * 5280 * (1500 + 600))
    assert cell == 100.0 and cells == pytest.approx((1.5 * 675 + 800) * 26400 / 1e4)
    assert RS.sunny_cells(50.0, 400.0, 10000.0) == pytest.approx((600 + 400) * 4.0) and RS.sunny_cells(50.0, 400.0, 10000.0, 900.0) == pytest.approx(1300 * 4.0)
    assert RS.sunny_mesh(dict(v, sunny_day_cell_ft=150.0), 1e8) == (0.0, 0.0) and RS.sunny_mesh(dict(v, sunny_day_cell_ft=40.0), 1e8)[0] == 40.0


def test_hec_ras_computes_on_the_ground_that_belongs_to_the_mesh(dam, fake, monkeypatch):
    """What is cut below the breach and on the side streams' ways depends on the mesh, and the first look has another one."""
    made, computed = [], []
    monkeypatch.setattr(ras_run, "make_terrain", lambda prog, tif, prj, out, say: made.append(ground.Ground.load(tif).z))
    done = ras_run.compute
    monkeypatch.setattr(ras_run, "compute", lambda prog, prj, i, limit, say: (computed.append((len(made), fake["built"].ground.z)), done(prog, prj, i, limit, say))[1])
    ras_model.run_model(dam.hms_run(dam()), lambda s: None, PROG, http=object())
    assert len(made) == 2 and len(computed) in (6, 7) and not np.array_equal(*made, equal_nan=True)
    for n, z in computed:
        assert np.allclose(made[n - 1], z, equal_nan=True)


def test_ras_needs_a_current_hms_run_and_research(dam, tmp_path):
    run = dam()
    stage_hydrology(run)
    stage_breach(run)
    with pytest.raises(hms_model.HecError, match="run HEC-HMS first"):
        ras_model.write_model(run)
    (tmp_path / "research" / "facts.json").unlink()
    run = dam()
    stage_hydrology(run)
    with pytest.raises(hms_model.HecError, match="research"):
        session.sheet(run, "ras")


# ------------------------------------------------------------------ terminal, web page, background run


def test_models_command_lists_and_changes(dam):
    dam.hms_run(dam())
    r = CliRunner().invoke(main, ["models", str(dam.path), "--offline", "--set", "ras:cell_ft=75", "--list", "ras"])
    assert r.exit_code == 0, r.output
    assert "Cell size: 75 ft   (you changed it; suggested" in r.output and "2D flow area (mesh)" in r.output
    r = CliRunner().invoke(main, ["models", str(dam.path), "--offline", "--set", "ras:cell_ft=x"])
    assert r.exit_code == 1 and "not a number" in r.output
    # with no options: the check of the programs, then the list, a change by its number, and on
    r = CliRunner().invoke(main, ["models", str(dam.path), "--offline"], input="9=80\n\n\n")
    assert "must be installed on this computer" in r.output and "Curve number: 80 (suggested 75)" in r.output, r.output
    assert "HEC-RAS was not run" in r.output


def test_background_run_reports_its_end(dam, tmp_path, monkeypatch):
    import time

    monkeypatch.setenv("OPENEAP_RAS", str(tmp_path / "none"))
    monkeypatch.setenv("OPENEAP_OFFLINE", "1")
    assert session.state(tmp_path / "out")["what"] is None
    session.start(dam.path, "ras", tmp_path / "out")
    for _ in range(900):
        s = session.state(tmp_path / "out")
        if not s["running"]:
            break
        time.sleep(0.1)
    assert s["ok"] is False and "HEC-RAS" in s["error"]


def test_web_page_shows_both_lists(dam, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    import openeap.project as P

    dam.hms_run(dam())
    monkeypatch.setenv("OPENEAP_PROJECT", str(dam.path))
    monkeypatch.setenv("OPENEAP_OFFLINE", "1")
    at = AppTest.from_file(str(Path(P.__file__).with_name("webui.py")), default_timeout=60)
    at.session_state["path"] = str(dam.path)
    at.run()
    at.sidebar.radio[0].set_value("2. HEC models").run()
    assert not at.exception, at.exception
    assert any("HEC models" in h.value for h in at.header)
    labels = {t.label for t in at.text_input} | {s.label for s in at.selectbox}
    assert {"Curve number", "Storm type", "Cell size", "Computation interval", "Equations", "Manning's n, stream channel"} <= labels
    t = next(t for t in at.text_input if t.label == "Cell size")
    t.set_value("75").run()
    assert not at.exception and yaml.safe_load(dam.path.read_text())["models"]["ras"]["cell_ft"] == 75
    assert any("Cell size: 75 ft" in s.value for s in at.success)


def test_a_sunny_day_run_that_ends_too_early_is_made_again_for_longer(dam, fake, monkeypatch):
    run = dam.hms_run(dam())
    first = session.sheet(run, "ras").values()["sunny_day_hours"]
    monkeypatch.setattr(fake_ras, "MPH", 2.7 / (first - 0.2))  # the wave reaches the end of the 2.7 miles as the run ends
    said = []
    meta = ras_model.run_model(run, said.append, PROG, http=object())
    assert any(f"again for {2 * first:g} hours" in x for x in said) and any(f"made {2 * first:g} hours long" in n for n in meta["notes"])
    # a length the engineer chose is kept, and the report says what is missing
    session.edit(dam.path, run, "ras", {"sunny_day_hours": first - 0.5})
    run = dam.hms_run(dam())
    meta = ras_model.run_model(run, said.append, PROG, http=object())
    assert fake["plans"][2].hours == first - 0.5 and any("still rising" in n for n in meta["notes"])


def test_the_agent_must_show_the_list_before_it_runs_a_program(dam, fake, monkeypatch):
    from openeap.agent import TOOLS, EAPAgent

    run = dam.hms_run(dam())
    shown = []

    def engineer(sheet, explanation):
        shown.append((sheet.program, len(sheet.vars), explanation))
        return {"changes": {"cell_ft": 75}, "run": True}

    ag = EAPAgent(run, lambda *a: {"decision": "deferred"}, client=object(), variables_callback=engineer, project_file=dam.path)
    assert {"hec_variables", "review_hec_variables", "run_hec"} <= {t["name"] for t in TOOLS}
    assert "review_hec_variables first" in ag.dispatch("run_hec", {"program": "ras"})["error"]
    got = ag.dispatch("hec_variables", {"program": "ras"})
    assert not got["installed"] and programs.RAS_URL in got["program"] and all(v["why"] for v in got["variables"])
    r = ag.dispatch("review_hec_variables", {"program": "ras", "explanation": "cells matter most"})
    assert r["engineer_said_run"] and r["changes"][0].startswith("Cell size: 75 ft") and shown[0][0] == "ras"
    real = ras_model.run_model
    monkeypatch.setattr(ras_model, "run_model", lambda run, say: real(run, say, PROG, http=object()))
    r = ag.dispatch("run_hec", {"program": "ras"})
    assert r.get("done"), r
    assert fake["built"].scene.cell_ft == 75 and ras_model.current(ag.run_)

    ag.variables_callback = lambda sheet, why: {"changes": {"cell_ft": None}, "run": False}
    r = ag.dispatch("review_hec_variables", {"program": "ras", "explanation": "again"})
    assert not r["engineer_said_run"] and "review_hec_variables first" in ag.dispatch("run_hec", {"program": "ras"})["error"]


def test_a_gap_in_the_first_looks_flood_does_not_cut_the_mesh_short(dam):
    """At a dam in Pennsylvania one of the large cells stayed dry on a steep reach. The mesh then was wide enough above it and far too narrow below."""
    cell, x = 350.0, np.arange(175.0, 700.0, 350.0)
    c = np.array([(a, y) for y in np.arange(175.0, 7000.0, cell) for a in x])
    up, gap, puddle = c[:, 1] > 3600, (c[:, 1] > 2700) & (c[:, 1] < 3600), np.array([(9000.0, 9000.0), (9350.0, 9000.0)])
    m = ras_read.Mesh(np.vstack([c, puddle]), np.zeros(len(c) + 2), np.zeros((0, 2), int), np.zeros(0), np.ones(len(c) + 2, bool))
    river = np.array([(350.0, 7000.0), (350.0, 0.0)])
    wet = ras_read.wet_ground(SimpleNamespace(mesh=m, top=np.r_[np.where(gap, 0.0, 9.0), 9.0, 9.0]), SimpleNamespace(cell_ft=cell), river)
    has = lambda x, y: wet.buffer(1).contains(shapely.Point(x, y))  # noqa: E731
    assert up.any() and has(350, 6500) and has(350, 500) and not has(350, 3100) and not has(9100, 9000)
    beside = ras_read.wet_ground(SimpleNamespace(mesh=m, top=np.r_[np.where(gap, 0.0, 9.0), 9.0, 9.0]), SimpleNamespace(cell_ft=cell, dam_line=np.array([(0.0, 7300.0), (8800.0, 9200.0)])), river)
    assert beside.contains(shapely.Point(9100, 9000)) and beside.contains(shapely.Point(350, 500))  # there the water comes over the dam's spillway, at the far end of the dam

    # and where the first look's flood never came, the mesh is as wide as the screening flood
    run = dam.hms_run(dam())
    sheet = session.sheet(run, "ras")
    whole = ras_scene.build(run, sheet, http=object())
    way, area = LineString(whole.river), Polygon(whole.scene.perimeter)
    half = shapely.ops.substring(way, 0, 0.4 * way.length).buffer(300)
    b = ras_scene.build(run, sheet, http=object(), seen=ras_scene.FirstLook(half))
    below = shapely.ops.substring(way, 0.6 * way.length, 0.9 * way.length).buffer(3000, cap_style="flat")
    assert Polygon(b.scene.perimeter).intersection(below).area > 0.95 * area.intersection(below).area


def test_a_flood_that_backs_up_another_valley_past_the_line_of_the_dam_keeps_it(dam):
    """Below a dam in Iowa the flood fills a lake with two arms. The 2D area ended in a straight line across one of them, because the line of the dam's foot went on through it."""
    run = dam.hms_run(dam())
    sheet = session.sheet(run, "ras")
    first = ras_scene.build(run, sheet, http=object(), look=True)
    (east, foot), (_, south) = first.river[0], LineString(first.river).interpolate(0.4, normalized=True).coords[0]  # runs north and south
    arm = shapely.box(east - 3000, south - 400, east, south + 400).union(shapely.box(east - 3000, south - 400, east - 2200, foot + 600))
    b = ras_scene.build(run, sheet, http=object(), seen=ras_scene.FirstLook(LineString(first.river).buffer(200).union(arm)))
    area = Polygon(b.scene.perimeter)
    assert area.buffer(b.scene.cell_ft).covers(arm) and first.scene.dam_side.equals(b.scene.dam_side)  # the wide mesh of the first look stays further away, but the water there is followed up to this line
    assert not area.buffer(-1.0).intersects(LineString(b.scene.dam_line).buffer(0.9 * float(b.site.v["toe_ft"]), cap_style="flat"))  # at the dam it ends at the foot, as before


def test_more_terrain_is_fetched_where_the_flood_runs_on_past_its_end(dam, monkeypatch):
    """At 9 of 28 real dams the flood backed up a side valley past the downloaded terrain, up to 33 ft deep, and the model ended in a straight wall there."""
    run = dam.hms_run(dam())
    sheet, said, fetched, fetch = session.sheet(run, "ras"), [], [], ground.fetch
    river = ras_scene.build(run, sheet, http=object(), look=True).river  # runs north and south
    east, north = LineString(river).interpolate(0.5, normalized=True).coords[0]
    lidar = lambda: sorted((ras_scene.folder(run) / "ground").glob("lidar_*.tif"), key=lambda f: f.stat().st_mtime)  # noqa: E731

    def with_side_valley(*a, **k):
        g = fetch(*a, **k)
        fetched.append(g)
        rows, cols = (np.abs(g.y1 - (np.arange(g.z.shape[0]) + 0.5) * g.step - north) < 800), g.x0 + (np.arange(g.z.shape[1]) + 0.5) * g.step < east
        g.z[np.ix_(rows, cols)] = np.minimum(g.z[np.ix_(rows, cols)], g.at([(east, north)])[0] + 5.0)
        return g

    lidar()[0].unlink()
    monkeypatch.setattr(ground, "fetch", with_side_valley)
    look = ras_scene.build(run, sheet, http=object(), look=True)
    wall, first = Polygon(look.scene.perimeter), fetched[0]
    west = LineString([(first.x0, north), (east, north)]).intersection(wall).bounds[0]
    end = np.array([(west + 100.0, north + y) for y in (-300.0, 0.0, 300.0)])
    flood = LineString(river).buffer(200).union(shapely.box(west, north - 800, east, north + 800))
    dry = ras_scene.build(run, sheet, http=object(), seen=ras_scene.FirstLook(flood))
    assert len(fetched) == 1 and dry.ground.z.shape == first.z.shape
    # water 10 ft deep against the end of the first mesh
    seen = ras_scene.FirstLook(flood, wall, end, first.at(end) + 10.0, look.scene.cell_ft)
    b = ras_scene.build(run, sheet, http=object(), say=said.append, seen=seen)
    assert len(fetched) == 2 and any("past the end of the terrain" in x for x in said)
    assert Polygon(b.scene.perimeter).bounds[0] < west - 0.8 * ras_scene.FAR_FT < first.x0 < Polygon(dry.scene.perimeter).bounds[0]
    assert not np.isnan(b.ground.at(np.array(Polygon(b.scene.perimeter).segmentize(50.0).exterior.coords))).any()
    assert not any("cut off in a straight line" in x for x in b.notes)
    # on that mesh a finished flood stands up the side valley and meets the edge at another place. The valley's terrain has to stay
    arm = Polygon(b.scene.perimeter).buffer(-b.scene.cell_ft)
    side = np.array([(east - 2000.0, north)])
    then = ras_scene.FirstLook(arm, Polygon(b.scene.perimeter), side, first.at(side) + 1.0, b.scene.cell_ft, bed=first.at(side), had=seen.beyond)
    c = ras_scene.build(run, sheet, http=object(), seen=then)
    assert len(fetched) == 2 and c.ground.z.shape == b.ground.z.shape and Polygon(c.scene.perimeter).covers(arm.buffer(-b.scene.cell_ft))
    # where still more is needed and doesn't come, a look goes on with the most there is, and finished floods stay as they are
    monkeypatch.setattr(ground, "fetch", lambda *a, **k: (_ for _ in ()).throw(ConnectionError("no answer")))
    past = np.array([(b.ground.x0 - 500.0, north)])
    d = ras_scene.build(run, sheet, http=object(), seen=ras_scene.FirstLook(arm, Polygon(b.scene.perimeter), past, np.array([500.0]), b.scene.cell_ft, had=seen.beyond))
    assert d.ground.z.shape == b.ground.z.shape and any("cut off in a straight line" in x for x in d.notes)
    with pytest.raises(ras_scene.NoFurtherGround, match="did not come"):
        ras_scene.build(run, sheet, http=object(), seen=ras_scene.FirstLook(arm, Polygon(b.scene.perimeter), past, np.array([500.0]), b.scene.cell_ft, bed=np.array([490.0]), had=seen.beyond))
    # and where USGS does not answer from the start, the model is made as far as the terrain goes, and says so
    lidar()[-1].unlink()
    b = ras_scene.build(run, sheet, http=object(), seen=seen)
    assert b.ground.z.shape == first.z.shape and any("cut off in a straight line" in x for x in b.notes)


def test_a_2d_area_without_a_part_of_the_river_is_named():
    river = np.array([(0.0, 0.0), (0.0, -10000.0)])
    say = lambda area: ras_scene._river_outside(area, river, 100.0, 100.0)  # noqa: E731
    assert say(shapely.box(-500, -10000, 500, -100)) == []
    assert "ends 1.13 miles down the river, not after the 1.89 miles" in say(shapely.box(-500, -6000, 500, -100))[0]
    bent = shapely.box(-500, -10000, 500, -100).difference(shapely.box(-300, -5000, 500, -4000))
    assert len(say(bent)) == 1 and "between mile 0.76 and mile 0.95" in say(bent)[0]


def test_the_mesh_ends_where_a_side_valley_holds_only_its_own_streams_flood():
    from types import SimpleNamespace as NS

    # a river that runs south at x = 500 in a valley 1,400 ft wide, 1 ft lower every 1,000 ft, and a side valley 800 ft wide that comes in from the east at y = 5,000 and falls 1 ft in 100
    cell = 200.0
    cx, cy = (a.ravel() for a in np.meshgrid(np.arange(100, 6000, cell), np.arange(100, 10000, cell)))
    keep = (cx < 1400) | (abs(cy - 5000) < 400)
    cx, cy = cx[keep], cy[keep]
    at, n = np.column_stack((cx, cy)), len(cx)
    main, no = cx < 1400, {tuple(p): i for i, p in enumerate(at)}
    low = np.where(main, 92.0 + cy / 1000, 97.0 + (cx - 1400) / 100)
    pairs = [(i, no[q]) for i, (x, y) in enumerate(at) for q in ((x + cell, y), (x, y + cell)) if q in no]
    ghosts = np.array([i for i, (x, y) in enumerate(at) if any(q not in no for q in ((x + cell, y), (x - cell, y), (x, y + cell), (x, y - cell)))])
    m = ras_read.Mesh(np.vstack([at, at[ghosts]]), np.r_[low, low[ghosts]], np.vstack([pairs, np.column_stack((ghosts, n + np.arange(len(ghosts))))]), np.ones(len(pairs) + len(ghosts)),
                      np.r_[np.ones(n, bool), np.zeros(len(ghosts), bool)])
    main, low = np.r_[main, main[ghosts]], m.low
    river = np.array([(500.0, 10000.0), (500.0, 0.0)])
    sc = NS(cell_ft=cell, perimeter=np.array([(0, 0), (1400, 0), (1400, 4600), (6000, 4600), (6000, 5400), (1400, 5400), (1400, 10000), (0, 10000)], float), more_out=[], river=river,
            inflows=[NS(line=np.array([(6000, 4800), (6000, 5200)], float))], outlet_line=np.array([(0, 0), (1000, 0)], float), dam_line=np.array([(0, 10000), (500, 10000), (1000, 10000)], float), dam_side=None)
    stands = 100.0 + m.centers[:, 1] / 1000
    pl = NS(mesh=m, top=np.where(main, stands, np.maximum(105.0, low + 4)))  # the river backs up to where its 105 ft meet the side stream, about x = 1,800
    own, x = ras_read.own_floods(pl, sc), m.centers[:, 0]
    assert own[~main & (x > 2500) & m.real].all() and not own[main | (x < 2100)].any()  # 3 ft above the river's 105 ft; the river itself stands higher than that further up
    reach = lambda **k: ras_read.wet_ground(pl, sc, river, **k).bounds[2]  # noqa: E731
    assert reach() > 5900 and 2100 < reach(own=own) < 2600
    at_line = lambda e: (x[e] > 5800).any()  # noqa: E731
    assert not at_line(ras_read.touches_edge(pl, sc, inflows=False))
    pl.top = np.where(main, stands + 45, np.maximum(150.0, low + 4))  # a flood that backs up all the way to the inflow line
    assert not ras_read.own_floods(pl, sc).any() and at_line(ras_read.touches_edge(pl, sc, inflows=False))
    pl.top = np.where(main, stands, low)  # a day on which that stream brings nothing
    assert not ras_read.own_floods(pl, sc).any() and not ras_read.own_floods(pl, NS(**{**vars(sc), "river": None})).any()


def test_the_mesh_goes_up_a_side_valley_that_the_flood_backs_into():
    from types import SimpleNamespace as NS

    # a valley floor at 100 ft from x = 0 to 1,000, a side valley at 102 ft going east from it at y = 4,500 to 5,500, hills at 200 ft
    X, Y = np.meshgrid(np.arange(-3000, 9000, 20.0) + 10, np.arange(10000, 0, -20.0) - 10)
    z = np.where((X > 0) & (X < 1000), 100.0, np.where((X >= 1000) & (Y > 4500) & (Y < 5500), 102.0, 200.0))
    z[(X > 5000) & (X < 5400)] = 200.0  # closed off further up
    g = ground.Ground(z.astype("float32"), -3000.0, 10000.0, 20.0, 2263)
    cell = 200.0
    cx, cy = (a.ravel() for a in np.meshgrid(np.arange(100, 1500, cell), np.arange(100, 10000, cell)))
    low = g.at(np.column_stack((cx, cy)))
    n = len(cx)
    edge = (cx < 101) | (cx > 1299) | (cy < 101) | (cy > 9899)
    ghosts = np.flatnonzero(edge)
    m = ras_read.Mesh(np.vstack([np.column_stack((cx, cy)), np.column_stack((cx, cy))[ghosts]]), np.r_[low, low[ghosts]],
                      np.column_stack((ghosts, n + np.arange(len(ghosts)))), np.ones(len(ghosts)), np.r_[np.ones(n, bool), np.zeros(len(ghosts), bool)])
    top = np.where(m.low < 150, 110.0, m.low)
    sc = NS(cell_ft=cell, perimeter=np.array([(0, 0), (1400, 0), (1400, 10000), (0, 10000)], float), inflows=[NS(line=np.array([(1400, 4600), (1400, 5400)], float))], more_out=[],
            outlet_line=np.array([(0, 0), (1000, 0)], float), dam_line=np.array([(0, 10000), (500, 10000), (1000, 10000)], float), dam_side=None)
    pl = NS(mesh=m, top=top)
    got = ras_read.backwater(pl, sc, g)
    x0, y0, x1, y1 = got.bounds
    assert x0 == pytest.approx(1400, abs=40) and x1 == pytest.approx(5000, abs=40) and y0 == pytest.approx(4500, abs=40) and y1 == pytest.approx(5500, abs=40)
    assert ras_read.backwater(pl, sc, g, far_ft=1000.0).bounds[2] < 2500
    # more room helps only there: along the river's other bank the hill stands right behind the edge
    free = NS(**{**vars(sc), "inflows": []})
    want, all_ = {(1300.0, y) for y in (4700.0, 4900.0, 5100.0, 5300.0, 5500.0)}, ras_read.touches_edge(pl, free)
    assert {tuple(p) for p in m.centers[ras_read.short_of_room(pl, free, g)]} == want and len(all_) > 30
    # the same valley close beside the dam: once nobody looked for it as far from the dam as the dam is long. Only the ground on the reservoir's side is left out
    beside = lambda side: NS(**{**vars(free), "dam_line": np.array([(0, 6500), (500, 6500), (1000, 6500)], float), "dam_side": side})  # noqa: E731
    short = lambda side: want & {tuple(p) for p in m.centers[ras_read.short_of_room(pl, beside(side), g)]}  # noqa: E731
    assert not short(None) and short(shapely.box(-600, 6300, 1600, 9000)) == want and not short(shapely.box(-600, 4400, 1600, 9000))
    assert ras_read.backwater(pl, beside(shapely.box(1800, 4400, 5100, 9000)), g).bounds[2] == pytest.approx(1800, abs=40)
    dark = ground.Ground(np.where(X > 1400, np.nan, z).astype("float32"), -3000.0, 10000.0, 20.0, 2263)  # no lidar behind the edge: nobody knows
    assert want <= {tuple(p) for p in m.centers[ras_read.short_of_room(pl, free, dark)]}
    pl.top = np.where(m.low < 101, 101.0, m.low)  # lower than the floor of the side valley
    assert ras_read.backwater(pl, sc, g) is None and not len(ras_read.short_of_room(pl, free, g))
    # the river runs in the cells along the edge, and the edge itself lies on the hill beside it
    pl.top = np.where(m.low < 150, 110.0, m.low)
    assert len(ras_read.touches_edge(pl, sc))
    m.rim = ras_read._rim(np.full(len(ghosts), 120.0), m.face_cells, m.real)
    assert not len(ras_read.touches_edge(pl, sc)) and np.isfinite(m.rim).sum() == len(set(ghosts))
    # no mesh where there is no terrain
    g.z[:, X[0] > 3000] = np.nan
    area = shapely.box(1400, 4500, 5000, 5500)
    assert ras_scene._with_ground(area, g).bounds[2] == pytest.approx(3000, abs=130)


def test_the_mesh_ends_half_a_pixel_before_the_terrain_does():
    """HEC-RAS 6.6 refused a model in Kansas: "The terrain associated with this geometry does not completely cover the 2D Flow Area"."""
    z = np.full((100, 100), 50.0, "float32")
    z[:, 60:] = np.nan  # no lidar east of 600 ft
    g = ground.Ground(z, 0.0, 1000.0, 10.0, 2263)
    square = lambda x: np.array([(100, 100), (x, 100), (x, 900), (100, 900)], float)  # noqa: E731
    assert ras_scene._covered(square(594.0), g) and not ras_scene._covered(square(597.0), g) and not np.isnan(g.at(square(597.0))).any()


def test_a_pond_that_a_brook_fills_does_not_make_the_run_longer():
    from types import SimpleNamespace as NS

    t, n = np.linspace(0.0, 10.0, 61), 400
    m = ras_read.Mesh(np.zeros((n, 2)), np.full(n, 100.0), np.zeros((0, 2), int), np.zeros(0), np.ones(n, bool), np.full(n, 10_000.0))
    water = np.full((61, n), 103.0)
    water[:, :20] = 100.0 + 0.4 * t[:, None]  # 20 cells take in 22 cfs between them
    pl = NS(mesh=m, t_hr=t, wse=water, top=water.max(axis=0), dam_flow=np.array([0.0, 11_000.0, 500.0]))
    assert ras_read.still_rising(pl) == 0
    water[:, :20] = 100.0 + 4.0 * t[:, None]  # 222 cfs, 2% of the peak: the flood itself is still on its way there
    assert ras_read.still_rising(pl) == 20 and ras_read.still_rising(pl, river=150.0) == 0  # unless the river brings most of it
    water[:, :2] = 100.0 + 60.0 * t[:, None]
    water[:, 2:20] = 103.0  # two cells are too few to say anything in 2D. In 1D they are two cross sections, and 333 cfs still go into the pond there
    assert ras_read.still_rising(pl) == 0 and ras_read.still_rising(pl, few=0) == 0  # 2 of 400
    k = SimpleNamespace(**{**vars(pl), "mesh": ras_read.Mesh(np.zeros((120, 2)), np.full(120, 100.0), np.zeros((0, 2), int), np.zeros(0), np.ones(120, bool), np.full(120, 10_000.0)),
                           "wse": water[:, :120], "top": water[:, :120].max(axis=0)})
    assert ras_read.still_rising(k) == 0 and ras_read.still_rising(k, few=0) == 2


def test_the_last_water_of_a_flood_that_rises_a_little_does_not_make_a_1d_run_longer():
    """At a dam in New York one cross section rose by 0.24 ft in the last of 27 hours, 14 ft below the flood's highest water and with less water coming every hour. The run was made again for 54 hours, and nothing changed."""
    t, n = np.linspace(0.0, 27.0, 163), 80
    q = np.tile(42_000.0 * np.exp(-((t - 12.0) / 5.0) ** 2)[:, None], n) + 100.0
    water = 280.0 + 26.0 * (q / 42_100.0) ** 0.4
    water[:, 30] = np.where(t > 25.0, water[t <= 25.0, 30][-1] + 0.24 * (t - 25.0), water[:, 30])
    m = ras_read.Mesh(np.zeros((n, 2)), np.full(n, 279.0), np.zeros((0, 2), int), np.zeros(0), np.ones(n, bool))
    pl = SimpleNamespace(mesh=m, t_hr=t, wse=water, top=water.max(axis=0), dam_flow=q[:, 0], face_flow=q)
    assert water[-1, 30] - water[-7, 30] > 0.2 and ras_read.still_rising(pl, few=0) == 0
    assert ras_read.still_rising(pl, few=0, at=11.0) == n  # while the flood comes, everything rises
    more = np.array(q)
    more[:, 30] += np.where(t > 25.0, 600.0 * (t - 25.0), 0.0)  # a second flood is on its way there: more water comes than an hour ago
    pl.face_flow = more
    assert ras_read.still_rising(pl, few=0) == 1
    pl.face_flow = np.zeros((len(t), 190))  # a 2D result without the cells' areas: its flows belong to the sides of the cells
    assert ras_read.still_rising(pl, few=0) == 1
    pl.face_flow, pl.wse = q, np.where(np.arange(n) == 30, 290.0 + 0.24 * t[:, None], water)  # a pond above a closed road that has never stood so high
    assert ras_read.still_rising(pl, few=0) == 1


def test_the_hour_when_a_flood_is_through():
    t, n = np.linspace(0.0, 10.0, 61), 400
    m = ras_read.Mesh(np.zeros((n, 2)), np.full(n, 100.0), np.zeros((0, 2), int), np.zeros(0), np.ones(n, bool), np.full(n, 10_000.0))
    water = 100.0 + 5.0 * np.clip(t[:, None] - np.linspace(1.0, 5.0, n), 0.0, 1.0)  # it comes to the last cell at hour 5 and has its highest water there at hour 6
    pl = SimpleNamespace(mesh=m, t_hr=t, wse=water, top=water.max(axis=0), dam_flow=np.array([0.0, 11_000.0, 500.0]))
    assert ras_read.still_rising(pl) == 0 and ras_read.still_rising(pl, at=4.0) > 100
    assert ras_read.through_hr(pl) == 7.0
    pl.wse = np.full((61, n), 103.0)
    assert ras_read.through_hr(pl) == 0.0  # nothing ever rose


def test_the_mesh_stays_on_the_terrain(dam, monkeypatch):
    # terrain that ends anywhere between two looks at it: nothing of the area is left past its end
    for x0 in (3, 31, 45, 70, 98):
        gr = ground.Ground(np.full((400, 400), 100.0, "float32"), float(x0), 2000.0, 5.0, 2248)
        g = ras_scene._with_ground(Polygon([(-800, 100), (1500, 100), (1500, 1900), (-800, 1900)]), gr)
        assert g.bounds[0] >= x0 and g.area > 0.8 * (1500 - x0) * 1800
    # and an area that reaches just up to where the terrain ends, on every side of it: there is room for the last half of a pixel
    gr = ground.Ground(np.full((200, 200), 100.0, "float32"), 0.0, 2000.0, 10.0, 2248)
    for box in ((0, 300, 1500, 1500), (300, 0, 1500, 1500), (300, 300, 2000, 1500), (300, 300, 1500, 2000)):
        g = ras_scene._with_ground(shapely.box(*box), gr, room=50.0)
        assert all(20 <= v <= 1980 for v in g.bounds) and g.area > 0.8 * shapely.box(*box).area
    # the terrain of the valley loses a corner that the mesh reaches: the mesh is drawn back from it
    run = dam.hms_run(dam())
    b = ras_scene.build(run, session.sheet(run, "ras"), http=object())
    P, before = np.array(b.scene.perimeter), len(b.scene.cells)
    gr, west = b.ground, P[P[:, 0].argmin()]
    lost = gr.z.copy()
    r, c = int((gr.y1 - west[1]) / gr.step), int((west[0] - gr.x0) / gr.step)
    lost[max(r - 60, 0):r + 60, :c + 30] = np.nan
    monkeypatch.setattr(ras_scene, "_ground", lambda *a, **k: ground.Ground(lost, gr.x0, gr.y1, gr.step, gr.epsg))
    b = ras_scene.build(run, session.sheet(run, "ras"), http=object())
    edge = np.array(LineString(np.vstack([b.scene.perimeter, b.scene.perimeter[:1]])).segmentize(10.0).coords)
    assert not np.isnan(b.ground.at(edge)).any() and 0.85 * before < len(b.scene.cells) < before


def test_hec_ras_gets_every_path_in_quotes():
    from openeap.hec import ras_run

    assert ras_run._order("C:/HEC/Ras.exe", "C:/t/x.prj", "C:/t/x.p01") == '"C:/HEC/Ras.exe" -c "C:/t/x.prj" "C:/t/x.p01"'


def test_cell_faces_lie_on_the_crest_of_a_road_bank():
    """A road 16 ft above a valley floor 1,000 ft wide, 20 degrees off square and curved, with an opening at the stream: without its line in the mesh
    faces lie on the valley floor and let water through it."""
    from openeap.hec import banks, ras1d

    X, Y = np.meshgrid(np.arange(-2000, 2000, 5.0) + 2.5, np.arange(0, -8000, -5.0) - 2.5)
    a = np.radians(20)
    off = lambda x, y: x * np.sin(a) + (y + 4000) * np.cos(a) - 60 * np.sin(x / 180)  # noqa: E731
    z = 100 + 0.001 * Y + np.clip(np.abs(X) - 500, 0, None) * 0.3 - 4.0 * (np.abs(X) < 20)
    z = np.where(np.abs(X) > 30, np.maximum(z, np.minimum(112.0, 118 - 0.5 * np.abs(off(X, Y)))), z)
    g = ground.Ground(z.astype("float32"), -2000.0, 0.0, 5.0, 2248)
    river = np.array([(0.0, y) for y in np.arange(0, -7901, -100.0)])
    secs = [{"station_ft": s, "left_ft": 520.0, "right_ft": 520.0, "depth_ft": 18.0} for s in range(0, 8000, 1000)]
    v = ras1d.Valley(river, river, secs, g, 0.3, 500.0)
    road = banks.find(g, v, 3990.0, 3.0)[0]
    assert banks.find(g, v, 2000.0, 3.0) == (None, "no bank") and road.gap == pytest.approx(60, abs=20)
    tops = [(road.line, road.at)]
    lowest = []
    for t in ([], tops):
        P, pts, problems = ras_mesh.build(Polygon([(-700, -100), (700, -100), (700, -7800), (-700, -7800)]), 100.0, t)
        area = Polygon(P)
        i, cells = ras_mesh.cells_of(area, pts)
        assert not problems and sum(c.area for c in cells) == pytest.approx(area.area, rel=1e-6)
        assert max(ras_mesh.sides(c, area) for c in cells) <= ras_mesh.MAX_SIDES
        m, n = shapely.STRtree(cells).query(cells, predicate="touches")
        m, n = m[m < n], n[m < n]
        up = off(*pts[i].T) > 0
        faces = shapely.intersection(cells[m], cells[n])[up[m] != up[n]]
        xy = np.vstack([shapely.get_coordinates(shapely.segmentize(f, 3.0)) for f in faces if shapely.length(f) > 1])
        lowest.append(float(g.at(xy[np.abs(xy[:, 0]) > 36]).min()))
    assert lowest[0] < 97 and lowest[1] > 106  # where it runs into the hillside


def test_the_line_of_a_road_runs_along_the_sides_of_the_cells_from_corner_to_corner():
    """HEC-RAS lays a road's line on the faces between the cells. In Pennsylvania one ended in the middle of a face: HEC-RAS went on along other faces to the edge of the mesh and refused the run."""
    area = Polygon([(-700, -100), (700, -100), (700, -7800), (-700, -7800)])
    x = np.arange(-700.0, 701.0, 15.0)
    crest = np.column_stack([x, -4000 + 0.35 * x + 60 * np.sin(x / 180)])
    at = int(np.argmin(np.abs(x)))
    P, pts, _ = ras_mesh.build(area, 100.0, [(crest, at)])
    room = Polygon(P).buffer(-80.0)
    line = ras_mesh.way(pts, 100.0, crest, at, room)
    _, cells = ras_mesh.cells_of(Polygon(P), pts)
    corners, sides = shapely.multipoints(shapely.get_coordinates(cells)), shapely.union_all(shapely.boundary(cells)).buffer(0.01)
    assert shapely.distance(shapely.points(line), corners).max() < 5.0  # HEC-RAS makes one corner of two that are closer than that
    assert sides.buffer(5.0).contains(LineString(line)) and shapely.distance(shapely.points(line), LineString(crest)).max() < 10.0
    assert room.contains(LineString(line)) and LineString(line).length > 1000.0 and line[0, 0] < line[-1, 0]
    assert min(np.hypot(*np.diff(line, axis=0).T)[[0, -1]]) >= 15.0
    assert ras_mesh.way(pts, 100.0, crest + [0.0, 1000.0], at, room) is None  # no faces lie along that one


def _road_across(z_of, crest_of=None):
    """(ground, valley) of a river that runs south along x = 0 through a valley 1,000 ft wide; z_of(X, Y, z) puts something on it."""
    from openeap.hec import ras1d

    X, Y = np.meshgrid(np.arange(-2000, 2000, 5.0) + 2.5, np.arange(0, -8000, -5.0) - 2.5)
    z = 100 + 0.001 * Y + np.clip(np.abs(X) - 500, 0, None) * 0.3 - 4.0 * (np.abs(X) < 20)
    g = ground.Ground(z_of(X, Y, z).astype("float32"), -2000.0, 0.0, 5.0, 2248)
    river = np.array([(0.0, y) for y in np.arange(0, -7901, -100.0)])
    secs = [{"station_ft": s, "left_ft": 520.0, "right_ft": 520.0, "depth_ft": 15.0} for s in range(0, 8000, 1000)]
    return g, ras1d.Valley(river, river, secs, g, 0.3, 500.0)


def _bank(X, Y, z, top=110.0, gap=30.0):
    return np.where(np.abs(X) > gap, np.maximum(z, np.minimum(top, top + 6 - 0.5 * np.abs(Y + 4000))), z)


def test_a_road_that_the_map_draws_beside_its_bank_is_found_on_the_bank():
    from openeap.hec import banks

    g, v = _road_across(_bank)
    for off in (-70.0, 0.0, 70.0):  # the map's line lies up or down the valley, or at a slant
        for slant in (0.0, 60.0):
            b, _ = banks.find(g, v, 4000.0, 3.0, np.array([(900.0, -4000.0 + off + slant), (-900.0, -4000.0 + off - slant)]))
            t = np.abs(b.line[:, 0])
            assert np.abs(b.line[(t > 80) & (t < 480), 1] + 4000).max() < 25 and b.line[0][0] > b.line[-1][0]  # from left to right, looking south
            assert b.level == pytest.approx(110, abs=0.2) and b.gap == pytest.approx(60, abs=15) and b.level - b.bed == pytest.approx(18, abs=0.7) and np.hypot(*(b.line[b.at] - [0, -4000])) < 40


def test_a_road_on_a_high_bridge_or_on_the_valley_floor_has_no_bank():
    """In North Carolina a highway crosses 53 ft above the river from one hillside to the other. "Blocked" would have built a dam there."""
    from openeap.hec import banks

    line = np.array([(900.0, -4000.0), (-900.0, -4000.0)])
    g, v = _road_across(lambda X, Y, z: z)
    assert banks.find(g, v, 4000.0, 3.0, line) == (None, "no bank")
    g, v = _road_across(lambda X, Y, z: _bank(X, Y, z, gap=170.0))  # banks beside an opening 340 ft wide
    assert banks.find(g, v, 4000.0, 3.0, line) == (None, "a long bridge")
    g, v = _road_across(lambda X, Y, z: np.where(np.abs(Y + 4000) < 200, z + 0.3 * np.clip(np.abs(X) - 60, 0, 440), z))  # the valley is narrow there: hillsides, not a road
    assert banks.find(g, v, 4000.0, 3.0, line)[0] is None and banks.find(g, v, 4000.0, 3.0)[0] is None
    g, v = _road_across(lambda X, Y, z: np.where(np.abs(X - 60) < 15, np.maximum(z, 108.0), z))  # a road beside the river
    assert banks.find(g, v, 4000.0, 3.0, np.array([(75.0, -2500.0), (55.0, -3900.0), (-10.0, -4000.0), (-20.0, -4300.0)]))[0] is None


def test_a_solid_bank_has_its_culvert_where_both_sides_are_low():
    from openeap.hec import banks

    g, v = _road_across(lambda X, Y, z: _bank(X, Y, np.where((np.abs(X - 90) < 15) & (np.abs(Y + 4000) < 400), z - 6, z), gap=0.0))  # the map's stream line lies 90 ft off the bed
    b, _ = banks.find(g, v, 4000.0, 3.0, np.array([(900.0, -4000.0), (-900.0, -4000.0)]))
    assert b.gap == 0 and b.line[b.at][0] == pytest.approx(90, abs=20) and b.bed == pytest.approx(90, abs=0.6)


def _side_valley(dam_ft: float = 30.0):
    """The river runs south along x = 0; a side stream comes down from the east at y = -2000, behind a bank across its valley at x = 900."""
    X, Y = np.meshgrid(np.arange(-1000, 3000, 5.0) + 2.5, np.arange(0, -4000, -5.0) - 2.5)
    z = 100 + 0.002 * Y + np.minimum(np.abs(X), 0.15 * np.abs(Y + 2000) + 0.01 * np.abs(X)) * (X > 0) + 0.2 * np.abs(X) * (X <= 0)
    bank = np.abs(X - 900) < 20
    z = np.where(bank, np.maximum(z, 105 + dam_ft), z)
    return ground.Ground(z.astype("float32"), -1000.0, 0.0, 5.0, 2248)


class _Same:
    def transform(self, x, y):
        return x, y


def test_a_side_stream_gets_through_the_bank_across_its_valley():
    from openeap.hec import side_ways
    from openeap.hec.ras_files import Inflow

    river = np.array([(0.0, y) for y in np.arange(0, -3901, -100.0)])
    a, b = np.array([1800.0, -2000.0]), np.array([0.0, -2000.0])
    flow = Inflow("Side 1", np.array([[1800.0, -2100.0], [1800.0, -1900.0]]), 0.01,
                  [{"name": "Mill Run", "comid": 7, "drainage_area_sqmi": 4.0, "mouth": (0.0, -2000.0)}])
    mapped = {"7": np.array([(2600.0, -2050.0), (1500.0, -1950.0), (800.0, -2060.0), (0.0, -2000.0)])}  # a map line lies beside the bed
    for lines in ({}, mapped):
        g = _side_valley()
        assert ras_scene.spill_level(g, a, b) > 130
        before = g.z.copy()
        (name, h), = ras_scene._open_sides([flow], g, river, _Same(), lines)
        assert name == "Mill Run at river mile 0.4" and h == pytest.approx(29.5, abs=1)
        assert ras_scene.spill_level(g, a, b) < 119
        cut = np.argwhere(before - g.z > 0.5)
        x = g.x0 + (cut[:, 1] + 0.5) * g.step
        assert x.min() > 850 and x.max() < 950 and (g.z <= before).all()  # nothing but the bank
        assert not ras_scene._open_sides([flow], g, river, _Same(), lines)  # it is open now
    assert side_ways.open_way(_side_valley(-10.0), np.array([a, b]), 60.0) == 0.0  # nothing in the way


def test_an_inflow_line_keeps_a_whole_face_of_the_mesh_from_the_dam_and_from_the_next_one():
    from types import SimpleNamespace

    from shapely.geometry import LineString, Point, Polygon

    cell = 300.0
    g = ground.Ground(np.full((1200, 2400), 100.0, "float32"), -6000.0, 3000.0, 5.0, 2248)
    mesh = Polygon([(-4000, -2000), (4000, -2000), (4000, 0), (-4000, 0)])
    dam = np.array([[-500.0, 100.0], [0.0, 100.0], [500.0, 100.0]])
    ax = SimpleNamespace(at=np.array([0.0, 100.0]), down=np.array([0.0, -1.0]), left=np.array([1.0, 0.0]), middle=0.0)
    places = {"1": -1450.0, "2": -2660.0, "3": 1420.0}  # the first and the third 3.1 cells from the end of the dam, the second 4.03 cells from the first
    rc = SimpleNamespace(joining=lambda miles, storm: rc.side_streams, side_streams=[{"comid": int(k), "mouth": (x, -1000.0), "name": k} for k, x in places.items()])
    mapped = {k: np.array([(x, 1500.0), (x, -1000.0)]) for k, x in places.items()}
    got = ras_scene._inflows(rc, g, mesh, _Same(), cell, 0.01, [np.array([[4030.0, -1700.0], [4030.0, -300.0]])], dam, ax, 100.0, 1000.0 / 1.4, mapped)
    ends = {f.streams[0]["name"]: (np.array(f.line)[:, 0].min(), np.array(f.line)[:, 0].max()) for f in got}
    assert len(got) == 3 and all(LineString(f.line).distance(Point(f.at)) < 0.2 * cell for f in got)
    assert -500 - ends["1"][1] >= 2 * cell - 1 and ends["3"][0] - 500 >= 2 * cell - 1  # before: 1.7 cells, and at PA00331 one face with the dam
    assert ends["1"][0] - ends["2"][1] >= 2 * cell - 1  # before: 1.2 cells
    assert ends["2"][0] == pytest.approx(-2660 - 1.4 * cell, abs=cell / 8)  # nothing in the way there


def test_ground_that_a_side_stream_has_to_cross_is_not_cut():
    from openeap.hec import side_ways

    g = _side_valley()
    x = g.x0 + (np.arange(g.z.shape[1]) + 0.5) * g.step
    g.z = np.where((x > 300) & (x < 1700), np.maximum(g.z, 125.0), g.z).astype("float32")  # a ridge 1,400 ft wide, and the bank on top of it
    before = g.z.copy()
    assert side_ways.open_way(g, np.array([[1900.0, -2000.0], [0.0, -2000.0]]), 60.0) == pytest.approx(10.0, abs=0.5)
    cut = np.argwhere(before - g.z > 0.5)
    at = x[cut[:, 1]]
    assert at.min() > 850 and at.max() < 950 and float(g.z[cut[:, 0], cut[:, 1]].min()) == pytest.approx(125.0, abs=0.1)


def test_pools_in_a_side_streams_bed_do_not_make_banks_of_the_ground_between_them():
    from openeap.hec import side_ways

    g = _side_valley()
    x = g.x0 + (np.arange(g.z.shape[1]) + 0.5) * g.step
    for at in (300, 600, 1300, 1700):
        g.z[:, np.abs(x - at) < 40] -= 5.0  # pools 80 ft long and 5 ft deep
    before = g.z.copy()
    assert side_ways.open_way(g, np.array([[1900.0, -2000.0], [0.0, -2000.0]]), 60.0) == pytest.approx(29.5, abs=1.5)
    at = x[np.argwhere(before - g.z > 0.5)[:, 1]]
    assert at.min() > 850 and at.max() < 950


def test_a_side_stream_comes_in_where_its_mapped_line_crosses_the_edge_of_the_mesh():
    from shapely.geometry import box

    mesh = box(-500, -3500, 1500, -200)
    line = np.array([(2500.0, -900.0), (1800.0, -900.0), (1200.0, -1000.0), (1700.0, -1500.0), (900.0, -1800.0), (0.0, -2000.0)])
    at, way = ras_scene._way_in(line, mesh)
    assert at[0] == pytest.approx(1500.0) and -1600 < at[1] < -1500  # the first place where it leaves the mesh, going up from the mouth
    assert tuple(way[0]) == pytest.approx(tuple(at)) and tuple(way[-1]) == (0.0, -2000.0) and len(way) == 3
    at, _ = ras_scene._way_in(line[2:], mesh.difference(box(1100, -1700, 1600, -900)))
    assert at[0] <= 1500
    at, _ = ras_scene._way_in(line, box(-500, -3500, -100, -200))  # the mouth lies just outside
    assert tuple(at) == (0.0, -2000.0)


def test_a_side_streams_way_keeps_to_its_own_bed_on_a_flood_plain():
    from openeap.hec import side_ways

    X, Y = np.meshgrid(np.arange(-500, 4000, 5.0) + 2.5, np.arange(1000, -1000, -5.0) - 2.5)
    bends = 300 * np.sin(X / 250)
    plain = 100 + 0.0008 * X + np.where(X < 0, 0.1 * X, 0)
    pools = 2.5 * (np.sin(X / 40) > 0.8)
    z = np.where(np.abs(Y - bends) < 20, plain - 5 - pools, plain).astype("float32")
    g = ground.Ground(z, -500.0, 1000.0, 5.0, 2248)
    a, b = np.array([3800.0, 300 * np.sin(3800 / 250)]), np.array([0.0, 0.0])
    before = g.z.copy()
    way = side_ways.way_down(g, a, b)
    assert np.mean(g.at(way) < 100 + 0.0008 * way[:, 0] - 3) > 0.95  # in the stream bed, bend after bend
    assert side_ways.open_way(g, way, 60.0) == 0.0 and (g.z == before).all()  # and there is nothing to cut


@pytest.mark.parametrize("kind", ["2d", "1d"])
def test_a_shortened_model_leaves_out_what_joins_below_its_end(dam, kind):
    from openeap.hec import ras1d

    session.edit(dam.path, dam.hms_run(dam()), "ras", {"method": kind, "length_mi": 1.5})
    run = dam.hms_run(dam())
    rc = ras_scene.Reach.of(run)
    near = next(t for t in rc.side_streams if t["river_mile"] < 1.4)
    rc.side_streams.append({**near, "comid": 999, "river_mile": 2.6})  # joins further down, where the river has come back to within sight of the model
    b = (ras1d if kind == "1d" else ras_scene).build(run, session.sheet(run, "ras"), object())
    have = {t["comid"] for i in b.scene.inflows for t in i.streams}
    assert near["comid"] in have and 999 not in have


def _reservoir(pool_ft: float = 40.0, dam_ft: float = 60.0):
    """The side valley with a dam across it at x = 900 and a reservoir behind the dam; a spillway cut 10 ft into its north end."""
    g = _side_valley()
    X = g.x0 + (np.arange(g.z.shape[1]) + 0.5) * g.step
    Y = g.y1 - (np.arange(g.z.shape[0]) + 0.5) * g.step
    X, Y = np.meshgrid(X, Y)
    bed = 100 + 0.002 * Y + np.minimum(np.abs(X), 0.5 * np.abs(Y + 2000) + 0.01 * np.abs(X)) * (X > 0) + 0.2 * np.abs(X) * (X <= 0)
    top = 100 + dam_ft - np.clip(np.abs(X - 900) - 10, 0, None) / 3 - 10.0 * ((Y > -1960) & (Y < -1930))
    z = np.maximum(bed, np.where(np.abs(X - 900) < 250, top, 0))
    return ground.Ground(np.where(X > 900, np.maximum(z, 100 + pool_ft), z).astype("float32"), g.x0, g.y1, g.step, g.epsg)


def test_a_reservoir_on_a_side_stream_is_left_out_of_the_mesh_when_the_river_does_not_reach_over_its_dam():
    from openeap.hec import side_ways

    g = _reservoir()
    way = np.array([[1900.0, -2000.0], [0.0, -2000.0]])
    lake = side_ways.lake_on(g, way, lambda p: 120.0)
    assert lake.height == pytest.approx(63, abs=2)
    x0, y0, x1, y1 = lake.area.bounds
    assert 840 < x0 < 900 and x1 > 1500  # from just past the crest on up
    assert lake.area.contains(shape({"type": "Point", "coordinates": [1200, -2000]}))
    assert side_ways.lake_on(g, way, lambda p: 149.0) is None  # the flood comes over its spillway
    assert side_ways.lake_on(_side_valley(), way, lambda p: 110.0) is None  # a road bank without water behind it


def test_a_side_stream_comes_in_over_the_dam_of_its_reservoir(dam, monkeypatch):
    from pyproj import Transformer

    run = dam.hms_run(dam())
    t = next(t for t in ras_scene.Reach.of(run).side_streams if t["comid"] == 456)
    lon, lat = t["mouth"]
    _, ym = TR.local_ft(lon, lat)

    def with_reservoir(area, epsg, *a, **k):
        g = dem(area, epsg, *a, **k)
        c, r = np.meshgrid(np.arange(g.z.shape[1]) + 0.5, np.arange(g.z.shape[0]) + 0.5)
        x, y = TR.local_ft(*Transformer.from_crs(epsg, 4326, always_xy=True).transform(g.x0 + c * g.step, g.y1 - r * g.step))
        bed = 311 + 0.01 * x + 0.3 * np.clip(np.abs(y - ym) - 40, 0, None)  # the side valley
        z = np.where(x > 400, np.maximum(bed, 350.0), bed)
        z = np.maximum(z, np.where(np.abs(x - 400) < 200, 392 - np.clip(np.abs(x - 400) - 10, 0, None) / 2.5, 0))
        return ground.Ground(np.where(x > 0, np.minimum(g.z, z), g.z).astype("float32"), g.x0, g.y1, g.step, g.epsg)

    monkeypatch.setattr(ground, "fetch", with_reservoir)
    store = ras_scene.folder(run) / "ground" / "side_streams.json"
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(json.dumps({"456": [[lon + 0.02, lat], [lon + 0.01, lat], [lon, lat]]}))
    b = ras_scene.build(run, session.sheet(run, "ras"), http=object())
    said = next(n for n in b.notes if "out of a reservoir" in n)
    assert "Mill Brook at river mile" in said and "ft high" in said and not any("held back" in n and "Mill Brook" in n for n in b.notes)
    line = next(f.line for f in b.scene.inflows if any(q["comid"] == 456 for q in f.streams))
    x, y = TR.local_ft(*Transformer.from_crs(b.epsg, 4326, always_xy=True).transform(*line.T))
    assert (x > 200).all() and (x < 440).all() and (np.abs(y - ym) < 300).all()
    down = np.linspace(line.mean(axis=0), line.mean(axis=0) - [350.0, 0.0], 60)
    assert np.diff(b.ground.at(down)).max() < 0.5  # past the crest: nothing stands between it and the river
    assert b.ground.z.max() > 391  # which stands as it is


def test_the_cells_below_the_breach_reach_further_than_the_others_unless_somebody_wants_none(dam):
    run = dam.hms_run(dam())
    size = {}
    assert session.sheet(run, "ras").get("breach_cells") == RS.BREACH_CELLS
    for how, look in ((2.5, False), (0, False), (2.5, True)):
        sheet = session.sheet(run, "ras")
        sheet.var("breach_cells").value = how
        b = ras_scene.build(run, sheet, http=object(), look=look)
        X = np.array(b.scene.dam_profile).T[0]
        u = (b.scene.dam_line[-1] - b.scene.dam_line[0]) / X[-1]
        foot = shapely.shortest_line(shapely.Point(b.scene.dam_line[0] + b.breach_sta * u + float(sheet.get("toe_ft")) * b.axis.down), Polygon(b.scene.perimeter)).coords[-1]
        size[how, look] = _at_the_breach(b.scene.perimeter, b.scene.cells, foot)[0].area / b.scene.cell_ft**2
    assert size[2.5, False] > 3 * size[0, False] and size[2.5, True] < 1.6, "the first look only asks how far the flood spreads"


def test_the_dams_own_stream_is_not_counted_again_below_it(dam):
    """Two branches meet right below a dam in Arkansas: the river's line began on the small one, and the dam's own stream came in a second time."""
    run = dam.hms_run(dam())
    rc = ras_scene.Reach.of(run)
    t = next(t for t in rc.side_streams if t["comid"] == 456)
    lon, lat = rc.dam_lonlat
    store = ras_scene.folder(run) / "ground" / "side_streams.json"
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(json.dumps({"456": [[lon, lat + 0.01], [lon, lat - 0.003], t["mouth"]]}))
    area = rc.area_at(9.0)
    b = ras_scene.build(run, session.sheet(run, "ras"), http=object())
    assert any("Mill Brook" in n and "through the dam itself" in n for n in b.notes)
    assert all(q["comid"] != 456 for f in b.scene.inflows for q in f.streams) and rc.area_at(9.0) == pytest.approx(area - t["drainage_area_sqmi"])
    # a stream that comes in from the side right below the dam stays a side stream
    store.write_text(json.dumps({"456": [[lon + 0.02, lat - 0.004], [lon, lat - 0.004], t["mouth"]]}))
    b = ras_scene.build(run, session.sheet(run, "ras"), http=object())
    assert any(q["comid"] == 456 for f in b.scene.inflows for q in f.streams) and rc.area_at(9.0) == pytest.approx(area) and not rc.own_streams


def test_a_stream_that_the_map_begins_on_the_valley_floor_comes_in_without_crossing_a_hill():
    from openeap.hec import side_ways

    y, x = np.mgrid[995.0:-1000.0:-10.0, 5.0:2000.0:10.0]
    hill = np.exp(-(((x - 700) / 150) ** 2)) * (y > -300) + (x > 850) * (y > -300)  # east of the stream's beginning up to the mesh's edge; flat ground south of it
    g = ground.Ground((100 + 0.004 * x + 60 * np.clip(hill, 0, 1)).astype("float32"), 0.0, 1000.0, 10.0, 26918)
    q, start = np.array([(1000.0, v) for v in np.arange(-900.0, 901.0, 25.0)]), np.array([300.0, 100.0])
    i = ras_scene._easiest_way_in(g, q, g.at(q), np.ones(len(q), bool), start, 50.0)
    assert -900 < q[i][1] < -300 and g.at(side_ways.way_down(g, q[i], start)).max() < 106


def test_water_that_the_river_feeds_is_told_from_a_side_streams_pond():
    from types import SimpleNamespace as NS

    from shapely.geometry import box

    g = _side_valley()
    river = np.array([(0.0, y) for y in np.arange(0, -3901, -100.0)])
    parts = [box(-50, -2500, 50, -1500), box(300, -2040, 500, -1960), box(1200, -2040, 1400, -1960)]  # at the river; beside it; behind the bank
    dep = NS(surface=lambda p: np.where(p[:, 0] < 900, 112.0, 118.0))
    assert ras_read.fed(parts, dep, g, river).tolist() == [True, True, False]


def test_results_of_an_older_openeap_are_out_of_date(dam, fake):
    """One geometry of a dam, two versions of OpenEAP: the newer one gave over 40% less flow below a closed railroad. The inputs had not changed, so nothing said that the maps were old."""
    run = dam.hms_run(dam())
    ras_model.run_model(run, lambda s: None, PROG, http=object())
    f = ras_scene.folder(run) / "openeap_run.json"
    meta = json.loads(f.read_text(encoding="utf-8"))
    assert ras_model.current(run)[0] and meta["built"] == ras_model.BUILT
    for old in ({k: v for k, v in meta.items() if k != "built"}, {**meta, "built": ras_model.BUILT - 1}):
        f.write_text(json.dumps(old), encoding="utf-8")
        now, why = ras_model.current(run)
        assert now is None and why.startswith("An older OpenEAP made these HEC-RAS results.") and why.endswith("Run HEC-RAS again.")
