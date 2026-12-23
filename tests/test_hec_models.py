"""HEC-HMS and HEC-RAS run by OpenEAP: the variable lists, the model files, the runs and what comes back.
The programs themselves are stood in for here (fake_ras.py); test_hec_live.py runs the real ones."""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import shapely
import yaml
from click.testing import CliRunner
from shapely.geometry import LineString, Polygon, shape

import fake_ras
import test_research as TR
import valley
from openeap.cli import main
from openeap.gates import Status
from openeap.hec import ground, hms_model, programs, ras_cover, ras_files, ras_mesh, ras_model, ras_read, ras_run, ras_scene, session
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
    z = np.array([TR.dem_ft(a, b) for a, b in zip(lon, lat)]).reshape(X.shape)
    return ground.Ground(z.astype("float32"), x0, y1, step, epsg)


@pytest.fixture
def dam(researched, tmp_path, monkeypatch):  # noqa: F811
    """The research test dam with a spillway and a storm, HEC-HMS already run (OpenEAP's own routing stands in for it)."""
    y = yaml.safe_load((tmp_path / "project.yaml").read_text())
    shutil.copy(ATLAS, tmp_path / "atlas14.csv")
    y["hydrology"] = dict(pmp_24hr_in=35.0, pmp_source="test", lag_hr=1.5, curve_number=75, timestep_min=5, atlas14_csv="atlas14.csv", hazard_profile="fema_p94")
    y["dam"].update(normal_pool_elev_ft=30.0, outlets=[dict(name="Spillway", crest_elev_ft=30, length_ft=120, coefficient=3.0, source="test")])
    y["models"] = {"ras": {"method": "2d"}}  # the user's answer to "1D or 2D?"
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
    monkeypatch.setattr(ras_run, "compute", lambda prog, prj, i, limit, say: fake_ras.write(prj.with_suffix(f".p{i:02d}.hdf"), made["built"], made["plans"][i - 1],
                                                                                             prj.with_suffix(".g01.hdf")))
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
    assert y["models"]["ras"] == {"method": "2d", "cell_ft": 75, "manning_n": 0.1}
    s = session.sheet(dam.hms_run(dam()), "ras")
    assert s.get("cell_ft") == 75 and {v.key for v in s.changed} == {"cell_ft", "manning_n"}
    # a project input: the change goes into the project itself, with who made it, and the old value comes back
    session.edit(dam.path, dam.hms_run(dam()), "hms", {"hydrology.curve_number": "80"})
    p = Project.load(dam.path)
    assert p.hydrology.curve_number == 80 and p.input_sources["hydrology.curve_number"].startswith("user: changed on the HEC-HMS")
    session.edit(dam.path, dam.hms_run(dam()), "hms", {"hydrology.curve_number": None})
    session.edit(dam.path, dam.hms_run(dam()), "ras", {"cell_ft": None, "manning_n": None})
    y = yaml.safe_load(dam.path.read_text())
    assert y["hydrology"]["curve_number"] == 75 and y["models"] == {"ras": {"method": "2d"}}


@pytest.mark.parametrize("key,raw,says", [("cell_ft", "big", "not a number"), ("cell_ft", "1", "between 5 and 2000"), ("equation", "magic", "choose one of"),
                                          ("side_inflows", "1", "changed"), ("no_such", "1", "There is no variable")])
def test_a_bad_value_is_refused_in_words(dam, key, raw, says):
    with pytest.raises(ValueError, match=says):
        session.edit(dam.path, dam.hms_run(dam()), "ras", {key: raw})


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


def test_numbers_fit_their_columns():
    assert [ras_files.fit(x) for x in (0, -0.0000001, 12345.678, 1234567.8, -340.25)] == ["       0", "       0", "12345.68", " 1234568", " -340.25"]
    assert all(len(ras_files.fit(x, 16)) == 16 for x in (1e6 / 3, -14168892.46627948))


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


def test_wmic_stand_in_answers_and_escapes():
    t = ras_run.wmic_script({"NumberOfCores": 8, "Name": "Core(TM) & <x>|%PATH%"})
    assert 'if /I "%~3"=="NumberOfCores" (echo NumberOfCores& echo 8)' in t
    assert not set("<>|") & set(t) and "%PATH%" not in t and "Core^(TM^)" in t


def test_programs_are_found_and_missing_ones_say_where_to_get_them(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENEAP_HMS", str(tmp_path / "none"))
    p = programs.find_hms()
    assert not p.usable and programs.HMS_URL in p.message()
    old = programs.Program("HEC-RAS", programs.RAS_URL, "OPENEAP_RAS", (6, 0), tmp_path, "5.0.7")
    assert not old.usable and "too old" in old.message()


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
    assert sorted(sum(names, [])) == ["Big River", "Middle Creek", "Mill Brook", "Unnamed tributary"]
    for i in sc.inflows:  # just outside the edge
        assert not area.contains(Point(i.line[2])) and area.distance(LineString(i.line)) < sc.cell_ft
    out = LineString(sc.outlet_line)
    assert not area.contains(Point(sc.outlet_line[2])) and out.distance(Point(b.river[-1])) < 2 * sc.cell_ft and out.length > 500
    assert {f["properties"]["name"] for f in ras_scene.outline(b)["features"]} >= {"2D flow area", "Dam", "River"}


def test_bridges_are_cut_open_and_small_culverts_are_not(dam, monkeypatch):
    """Four banks across the river: one with a bridge on record, a railroad, and a culvert under a lane; the first is the dam's own road."""
    from pyproj import Transformer

    banks = {-0.01 * 111_320 / 0.3048: "Mill Rd", -0.03 * 111_320 / 0.3048: "railroad", -0.025 * 111_320 / 0.3048: "lane"}

    def with_banks(area, epsg, step, http, say=lambda s: None, workers=4):
        g = dem(area, epsg, step, http)
        r, c = np.indices(g.z.shape)
        lon, lat = Transformer.from_crs(epsg, 4326, always_xy=True).transform((g.x0 + (c + .5) * g.step).ravel(), (g.y1 - (r + .5) * g.step).ravel())
        y = ((lat - TR.LAT) * 111_320 / 0.3048).reshape(g.z.shape)
        g.z[y < -60] += 0.006 * (y[y < -60] + 60)  # the river falls
        for at in banks:
            g.z[np.abs(y - at) < 45] = np.maximum(g.z[np.abs(y - at) < 45], 318.0 + 0.004 * at)
        return g

    monkeypatch.setattr(ground, "fetch", with_banks)
    run = dam.hms_run(dam())
    rc = ras_scene.Reach.of(run)
    rc.crossings.append({"kind": "road crossing", "river_mile": 1.73, "latitude": TR.LAT - 0.025, "longitude": TR.LON, "name": "Farm Ln crossing"})
    rc.run.project.dam.drainage_area_sqmi = 1.0
    rc.side_streams[:] = [{**t, "drainage_area_sqmi": 0.5} for t in rc.side_streams]
    assert {c["name"] for c, _ in ras_scene.openings(rc)} == {"State Hwy 9 / Mill Rd crossing", "CREEK LN bridge", "Test Railway rail crossing"}
    assert not ras_scene.openings(rc, "closed") and len(ras_scene.openings(rc, "open")) == 4
    b = ras_scene.build(run, session.sheet(run, "ras"), http=object())
    assert any(n.startswith("2 road and railroad crossings were solid") for n in b.notes)  # the lidar has Creek Ln open already
    left = ras_scene.blocked(b.ground, b.river)
    assert len(left) == 1 and left[0][0] == pytest.approx(1.73, abs=0.05) and left[0][1] == pytest.approx(18, abs=3)
    assert any("river mile 1.7" in n for n in b.notes)
    # a width the engineer gives is the width of the cut
    session.edit(dam.path, run, "ras", {"opening_ft": 60})
    run = dam.hms_run(dam())
    b = ras_scene.build(run, session.sheet(run, "ras"), http=object())
    at = np.array(Transformer.from_crs(4326, b.epsg, always_xy=True).transform(TR.LON, TR.LAT - 0.01))
    z = b.ground.at(at + np.column_stack([np.arange(-200, 201, 5.0), np.zeros(81)]))
    assert 5 * (z < 295).sum() == pytest.approx(60, abs=15)  # the bank is at 303 there, the stream at 286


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
    assert run.record.get("ras.sdf.peak_at_dam_cfs") == 30000
    # the stream has its own Manning's n, and what the land cover service left out is said
    table = dict(fake["built"].cover.table and [(i, n) for i, _, n in fake["built"].cover.table])
    assert table[1] == 0.045 and (fake["built"].cover.codes == 1).any() and any("land cover service did not answer" in n for n in meta["notes"])
    # water surfaces go back to the project's elevations
    first = next(r for r in run.cache["ras"].scenarios["sdf"] if r["xs"] == "Dam")
    assert 5 < first["peak_wse_ft"] < 20
    session.edit(dam.path, run, "ras", {"manning_n": 0.12})
    run = dam.hms_run(dam())
    c = next(c for c in stage_hydraulics(run).checks if c.id == "hydraulics.results")
    assert c.status == Status.FAIL and "out of date" in c.message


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


def test_a_breach_flow_that_jumps_after_the_peak_follows_the_falling_pool():
    t = np.arange(0.0, 6.01, 1 / 12)
    ev = [(300.0, 0.0), (340.0, 8000.0)]  # 200 ac-ft a foot
    true = np.where(t < 1.0, 0.0, np.where(t < 1.5, (t - 1.0) * 2 * 60000.0, 60000.0 * np.exp(-(t - 1.5) / 0.6)))
    into = 500.0
    gone = np.r_[0.0, np.cumsum((true[1:] + true[:-1]) / 2 * np.diff(t) * 3600)] - into * t * 3600
    pool = 338.0 - gone / 43560.0 / 200.0
    said = true.copy()
    k = np.flatnonzero(t > 2.0)
    said[k] += np.where(np.arange(len(k)) % 3 == 0, -40000.0, 15000.0)
    pl = ras_read.Plan("sdf", None, t, None, None, None, None, said, pool, 1.0, None, None, 0.2, 0.0)
    assert ras_read.smooth_fall(pl, ev, (60, np.full(8, into)))
    after = t > 1.5
    assert pl.dam_flow.max() == said.max() and np.abs(pl.dam_flow[after] - true[after]).max() < 0.04 * true.max() and (pl.dam_flow >= 0).all()
    pl.dam_flow = true.copy()
    assert not ras_read.smooth_fall(pl, ev, (60, np.full(8, into))) and (pl.dam_flow == true).all()  # a steady one is left as HEC-RAS has it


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
    # the look, a few minutes for the land cover, then the real runs, the quickest first; lidar once
    assert [i for i, _ in computed] == [2, 1, 3, 1, 2] and len(fetched) == 1
    dates = [next(ln for ln in text.splitlines() if ln.startswith("Simulation Date=")) for i, text in computed if i == 1]
    assert dates[0] != dates[1]  # the short plan is put back as it was
    look, real = scenes[0], scenes[-1]
    assert look.cell_ft >= 2 * cell and real.cell_ft == cell and len(look.cells) < len(real.cells)
    wide, narrow = Polygon(look.perimeter), Polygon(real.perimeter)
    assert wide.area > 1.5 * narrow.area and narrow.difference(wide.buffer(cell)).area < 0.02 * narrow.area
    # everything the flood reached in the look is inside, with the room beside it
    pl = ras_read.read(Path(meta["project"]).with_suffix(".p02.hdf"), "sdf")
    assert len(ras_read.touches_edge(pl, real)) <= 3 and meta["cells"] == len(real.cells)
    assert computed[0][1] != computed[4][1] == Path(meta["project"]).with_suffix(".p02").read_text()


def test_hec_ras_computes_on_the_ground_that_belongs_to_the_mesh(dam, fake, monkeypatch):
    """What is cut below the breach and on the side streams' ways depends on the mesh, and the first look has another one."""
    made, computed = [], []
    monkeypatch.setattr(ras_run, "make_terrain", lambda prog, tif, prj, out, say: made.append(ground.Ground.load(tif).z))
    done = ras_run.compute
    monkeypatch.setattr(ras_run, "compute", lambda prog, prj, i, limit, say: (computed.append((len(made), fake["built"].ground.z)), done(prog, prj, i, limit, say))[1])
    ras_model.run_model(dam.hms_run(dam()), lambda s: None, PROG, http=object())
    assert len(made) == 2 and len(computed) == 5 and not np.array_equal(*made, equal_nan=True)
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
    assert session.state(tmp_path / "out")["what"] is None
    session.start(dam.path, "ras", tmp_path / "out")
    for _ in range(200):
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
    sc = NS(cell_ft=cell, perimeter=np.array([(0, 0), (1400, 0), (1400, 10000), (0, 10000)], float), inflows=[NS(line=np.array([(1400, 4600), (1400, 5400)], float))],
            outlet_line=np.array([(0, 0), (1000, 0)], float), dam_line=np.array([(0, 10000), (500, 10000), (1000, 10000)], float))
    pl = NS(mesh=m, top=top)
    got = ras_read.backwater(pl, sc, g)
    x0, y0, x1, y1 = got.bounds
    assert x0 == pytest.approx(1400, abs=40) and x1 == pytest.approx(5000, abs=40) and y0 == pytest.approx(4500, abs=40) and y1 == pytest.approx(5500, abs=40)
    assert ras_read.backwater(pl, sc, g, far_ft=1000.0).bounds[2] < 2500
    pl.top = np.where(m.low < 101, 101.0, m.low)  # lower than the floor of the side valley
    assert ras_read.backwater(pl, sc, g) is None
    # no mesh where there is no terrain
    g.z[:, X[0] > 3000] = np.nan
    area = shapely.box(1400, 4500, 5000, 5500)
    assert ras_scene._with_ground(area, g).bounds[2] == pytest.approx(3000, abs=130)


def test_the_mesh_stays_on_the_terrain(dam, monkeypatch):
    # terrain that ends anywhere between two looks at it: nothing of the area is left past its end
    for x0 in (3, 31, 45, 70, 98):
        gr = ground.Ground(np.full((400, 400), 100.0, "float32"), float(x0), 2000.0, 5.0, 2248)
        g = ras_scene._with_ground(Polygon([(-800, 100), (1500, 100), (1500, 1900), (-800, 1900)]), gr)
        assert g.bounds[0] >= x0 and g.area > 0.8 * (1500 - x0) * 1800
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
    from openeap.hec import banks

    X, Y = np.meshgrid(np.arange(-2000, 2000, 5.0) + 2.5, np.arange(0, -8000, -5.0) - 2.5)
    a = np.radians(20)
    off = lambda x, y: x * np.sin(a) + (y + 4000) * np.cos(a) - 60 * np.sin(x / 180)  # noqa: E731
    z = 100 + 0.001 * Y + np.clip(np.abs(X) - 500, 0, None) * 0.3 - 4.0 * (np.abs(X) < 20)
    z = np.where(np.abs(X) > 30, np.maximum(z, np.minimum(112.0, 118 - 0.5 * np.abs(off(X, Y)))), z)
    g = ground.Ground(z.astype("float32"), -2000.0, 0.0, 5.0, 2248)
    river = np.array([(0.0, y) for y in np.arange(0, -7901, -100.0)])
    secs = [{"station_ft": s, "left_ft": 520.0, "right_ft": 520.0, "depth_ft": 18.0} for s in range(0, 8000, 1000)]
    tops = banks.lines(g, river, river, secs, [2000.0, 3990.0], 100.0, 7800.0)
    assert len(tops) == 1  # nothing crosses at 2,000 ft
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
