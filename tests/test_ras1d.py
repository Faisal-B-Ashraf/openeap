"""The 1D HEC-RAS model: the question, the cross sections, the files and what comes back. fake_ras.py stands in for HEC-RAS."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import shapely
import yaml
from click.testing import CliRunner
from pyproj import Transformer
from shapely.geometry import LineString, shape

import test_research as TR
from openeap.cli import main
from openeap.gates import Status
from openeap.hec import by_hand, ground, ras1d, ras1d_files, ras1d_run, ras_files, ras_model, ras_read, ras_run, ras_scene, road_files, roads, session
from openeap.hec import ras_settings as RS
from openeap.hec.hms_model import HecError
from openeap.pipeline import stage_hydraulics
from test_hec_models import PROG, dam, dem, fake  # noqa: F401 - the fixtures
from test_research import researched  # noqa: F401 - the fixture


@pytest.fixture
def one(dam):  # noqa: F811
    session.edit(dam.path, dam.hms_run(dam()), "ras", {"method": "1d"})
    return dam


def test_openeap_asks_1d_or_2d_and_runs_nothing_until_it_is_answered(dam, fake):  # noqa: F811
    y = yaml.safe_load(dam.path.read_text())
    del y["models"]["ras"]["method"]
    dam.path.write_text(yaml.safe_dump(y))
    run = dam.hms_run(dam())
    s = session.sheet(run, "ras")
    q, = s.open
    assert s.vars[0] is q and q.label == "Do you want a 1D or a 2D model?" and set(q.choices) == {"1d", "2d"} and "ft wide" in q.why
    with pytest.raises(HecError, match="1D or a 2D model"):
        ras_model.run_model(run, lambda s: None, PROG, http=object())
    assert not fake
    session.edit(dam.path, run, "ras", {"method": q.suggested})  # the suggestion counts as an answer once the user picks it
    assert yaml.safe_load(dam.path.read_text())["models"]["ras"] == {"method": q.suggested, "roads": "blocked"}
    assert not session.sheet(dam.hms_run(dam()), "ras").open


def test_each_kind_of_model_has_its_own_variables(one):
    s = session.sheet(one.hms_run(one()), "ras")
    keys = {v.key for v in s.vars}
    assert {"xs_spacing_ft", "xs_rise", "near_dam_n", "pilot_cfs", "solver", "step_s", "theta", "htab_ft", "sdf_bottom_width_ft", "channel_n",
            "sunny_day_hours"} <= keys
    assert not keys & {"cell_ft", "equation", "courant_max", "eddy", "inflow_slope"}
    assert all(v.why.strip() and v.value is not None for v in s.vars) and not [v for v in s.changed if v.key != "method"]
    session.edit(one.path, one.hms_run(one()), "ras", {"method": "2d"})
    assert {"cell_ft", "equation"} <= {v.key for v in session.sheet(one.hms_run(one()), "ras").vars}


def test_the_sections_cross_the_river_once_and_never_each_other(one):
    run = one.hms_run(one())
    b = ras1d.build(run, session.sheet(run, "ras"), http=object())
    sc = b.scene
    lines = [LineString(x.line) for x in sc.valley]
    assert len(lines) >= 10 and not any(p.intersects(q) for i, p in enumerate(lines) for q in lines[i + 1:])
    river = LineString(sc.river_line)
    assert all(shapely.get_num_geometries(river.intersection(q)) == 1 for q in lines)
    rs = [int(x.rs) for x in sc.sections]
    assert rs == sorted(set(rs), reverse=True) and rs[1] > int(sc.dam_rs) > rs[2]
    for x in sc.valley:
        assert (np.diff(x.sta) > 0).all() and len(x.sta) <= 500 and len(x.n) <= 20 and x.banks[0] in x.sta and x.banks[1] in x.sta
        assert x.z[0] > x.low + 5 or x.open_end[0]
    assert sc.valley[0].n[0][1] == pytest.approx(2 * sc.valley[-1].n[0][1], rel=0.3)  # rougher right below the dam
    assert all(x.lengths[1] > 0 for x in sc.sections[:-1]) and sc.sections[-1].lengths == (0, 0, 0)
    # reported river miles have a section of their own
    s = np.array([x.s for x in sc.valley])
    assert np.allclose([x["station_ft"] for x in b.secs], [x["station_ft"] for x in ras_scene.Reach.of(run).sections[:len(b.secs)]], rtol=0.01)  # down the river as it is drawn
    assert np.mean([np.abs(s - x["station_ft"]).min() < 1 for x in b.secs[1:-1]]) > 0.7


def test_from_a_larger_river_on_the_channel_has_that_rivers_width(one, monkeypatch):
    """In Connecticut the channel kept the 47 ft of the dam's stream after that had come into the Naugatuck River, which is 134 ft wide on an ordinary day. The rest of the river got the roughness of the woods on its banks."""
    from openeap.hec.ras_cover import bankfull_width_ft

    monkeypatch.setattr(ras1d, "water_at", lambda sta, z, c: (c, c))  # the stand-in's valley floor is as level as water
    run = one.hms_run(one())
    valley = ras1d.build(run, session.sheet(run, "ras"), http=object()).scene.valley
    for a, b, sqmi in ((0.1, 1.0, 5.0), (1.1, 1.7, 7.0), (1.8, 2.05, 67.0), (2.1, 2.7, 549.7)):  # Middle Creek comes in with 60 square miles, Big River with 483
        wide = [x.banks[1] - x.banks[0] for x in valley if a < x.s / 5280 < b]
        assert len(wide) >= 3 and wide == pytest.approx([bankfull_width_ft(sqmi)] * len(wide), abs=0.2), (a, b)


def test_water_that_the_lidar_shows_makes_the_channel_wider(one):
    """The nationwide curve gives the width of a usual stream. Where a river is wider than that, the lidar shows its water: level ground on both sides."""
    from openeap.hec.ras_cover import bankfull_width_ft

    sta, z = np.array([0.0, 50.0, 60.0, 90.0, 100.0, 150.0]), np.array([20.0, 12.0, 10.3, 10.0, 10.4, 11.0])
    assert ras1d.water_at(sta, z, 88.0) == (60.0, 100.0)
    run = one.hms_run(one())
    valley = ras1d.build(run, session.sheet(run, "ras"), http=object()).scene.valley
    wide = [x.banks[1] - x.banks[0] for x in valley if 0.1 < x.s / 5280 < 1.0]  # a level valley floor: as wide as the curve allows at most
    assert bankfull_width_ft(5.0) < min(wide) and max(wide) == pytest.approx(2 * ras1d.TIMES_THE_CURVE * bankfull_width_ft(5.0), abs=0.2)


def test_the_geometry_and_flow_files(one):
    run = one.hms_run(one())
    v = session.sheet(run, "ras").values()
    b, plans, prj, _ = ras_model.write_model(run, http=object())
    assert prj.parent.name == "model_1d"
    g = prj.with_suffix(".g01").read_text().splitlines()
    assert "River Reach=River           ,Below dam       " in g and "Reach Upstream Storage Area=Reservoir       " in g
    heads = [x for x in g if x.startswith("Type RM Length")]
    assert len(heads) == len(b.scene.sections) + 1 and heads[2].startswith("Type RM Length L Ch R = 5 ,")
    i = next(k for k, x in enumerate(g) if x.startswith("#Sta/Elev="))
    n = int(g[i].split("=")[1])
    vals = "".join(x.ljust(80) for x in g[i + 1:i + 1 + int(np.ceil(n / 5))])
    assert len([vals[k:k + 8] for k in range(0, len(vals), 8) if vals[k:k + 8].strip()]) == 2 * n
    assert all(int(x.split(",")[-1]) <= 100 for x in g if x.startswith("XS HTab Starting"))
    assert f"IW Pilot Flow={v['pilot_cfs']:g}" in g
    i = next(k for k, p in enumerate(plans, 1) if p.sid == "sdf")
    u, p = (prj.with_suffix(f".{e}{i:02d}").read_text() for e in "up")
    assert "Initial RRR Elev=River           ,Below dam       ," in u and u.count("Boundary Location=") == 2 + len(b.scene.inflows)
    assert f"Breach Loc=River           ,Below dam       ,{b.scene.dam_rs:<8},True," in p
    assert "UNET 1D Methodology=Finite Volume" in p and "D2" not in p and "Run PostProcess= 1" in p and "Instantaneous Interval=1HOUR\n" in p
    assert "Unsteady Friction Slope Method= 1 \n" in p and "UNET SFStab= 3 \n" in p  # HEC-RAS's defaults start an open road 2 ft too high, and let the flow over the dam drift off
    assert not ras_model._largest(plans, v, 3.0)[1].tables  # a first look goes without the tables for HEC-RAS's own windows
    session.edit(one.path, run, "ras", {"solver": "fd", "friction": 2, "structure_factor": 1.5})
    _, _, prj, _ = ras_model.write_model(one.hms_run(one()), http=object())
    p = prj.with_suffix(f".p{i:02d}").read_text()
    assert "UNET Froude Reduction=True" in p and "UNET 1D Methodology=Finite Difference" in p and "Unsteady Friction Slope Method= 2 \n" in p and "UNET SFStab= 1.5 \n" in p


def test_the_1d_results_reach_the_gate_the_maps_and_the_places(one, fake):  # noqa: F811
    run = one.hms_run(one())
    said = []
    meta = ras_model.run_model(run, said.append, PROG, http=object())
    assert meta["method"] == "1d" and meta["sections"] >= 10 and set(meta["summary"]) == {"sdf_no_breach", "sdf", "sunny_day"}
    assert meta["summary"]["sdf"]["flooded_acres"] > meta["summary"]["sdf_no_breach"]["flooded_acres"] > 0
    rep = stage_hydraulics(run)
    c = {c.id: c for c in rep.checks}
    assert not [x.id for x in rep.checks if x.status == Status.FAIL], [x.message for x in rep.checks if x.status == Status.FAIL]
    assert "1D" in c["hydraulics.method"].message
    R = run.cache["ras"]
    arr = [r["arrival_hr"] for r in R.scenarios["sdf"] if r["arrival_hr"] is not None]
    assert arr == sorted(arr) and len(arr) >= 5


def test_the_flow_at_the_dam_is_that_of_the_dam_itself(one, fake):  # noqa: F811
    """HEC-RAS writes it more often than the levels. The section below the dam already holds water back."""
    import h5py

    run = one.hms_run(one())
    ras_model.run_model(run, lambda s: None, PROG, http=object())
    sc, i = fake["built"].scene, next(k for k, p in enumerate(fake["plans"], 1) if p.sid == "sunny_day")
    hdf = ras_model.model_folder(run, "1d") / f"openeap.p{i:02d}.hdf"
    read = lambda: ras1d_run.read(hdf, "sunny_day", sc, fake["plans"][i - 1].breach.trigger_elev)  # noqa: E731
    before = read()
    t = np.arange(0.0, before.t_hr[-1], 1 / 1800)
    q = 40000.0 * np.exp(-(((t - 0.7083) / 0.003) ** 2))  # over between two of the levels that are written for the maps
    with h5py.File(hdf, "a") as f:
        g = f.create_group(ras_read.HYDRO)
        g["Time"], g[ras_read.LEVELS] = t / 24, np.interp(t, before.t_hr, before.pool)[:, None]
        g["Cross Sections/Cross Section Attributes"] = np.array([(b"River", b"Below dam", sc.sections[1].rs.encode())], dtype=[("River", "S16"), ("Reach", "S16"), ("Station", "S8")])
        g["Cross Sections/Flow"] = 0.9 * q[:, None]
    assert read().dam_flow.max() == pytest.approx(36000, rel=0.03)
    with h5py.File(hdf, "a") as f:
        f[ras_read.HYDRO][f"Inline Structures/River Below dam {sc.dam_rs}/Structure Variables"] = np.column_stack([q, 0 * q, 0 * q, q])
    after = read()
    assert after.dam_flow.max() == pytest.approx(40000, rel=0.03) and len(after.dam_hr) == len(t) and len(after.t_hr) == len(before.t_hr)


def with_cells(f, written, cells, road="Bridge", at=2, reaches=1, first=6):
    """Fill a result file of the 1D finite volume solver: the level at each section, and that in the solver's cells. A dam stands below the first section and a road below section number `at`."""
    n = len(written[0])
    name = [f"{100 * (first - i)}".encode() for i in range(n)]
    f[f"{ras_read.SECTIONS}/Attributes"] = np.array([(b"Creek", b"reach %d" % (i % reaches), x) for i, x in enumerate(name)], [("River", "S16"), ("Reach", "S16"), ("RS", "S8")])
    f["Geometry/Structures/Attributes"] = np.array([(b"Inline", name[0]), (b"Lateral", b""), (road.encode(), name[at])], [("Type", "S16"), ("US RS", "S8")])
    f[f"{ras_read.SERIES}/Cross Sections/Water Surface"] = np.array(written, "float32")
    if cells is not None:
        f[f"{ras_read.SERIES}/Cross Sections/Cells"] = np.array(cells, "float32")


def test_the_level_right_above_a_road_is_that_of_the_pond_there(tmp_path):
    """HEC-RAS's 1D finite volume solver has its levels in cells between the sections. Where the stream falls 28 ft under a closed road in Iowa it wrote a level at the section above the road that was 11 ft under the
    pond. 5.7 ft of water ran over that road, and OpenEAP had it as dry."""
    import h5py

    written = [[50.0, 40.0, 21.0, 12.0, 11.0, 10.0], [51.0, 41.0, 22.0, 13.0, 12.0, 11.0]]
    cells = [[50.0, 50.0, 40.5, 30.0, 12.5, 11.5, 10.5, 10.0], [51.0, 51.0, 41.5, 33.0, 13.5, 12.5, 11.5, 11.0]]  # one outside each end, two at the dam, and one between any other two sections

    def ponds(**how):
        path = tmp_path / "a.hdf"
        with h5py.File(path, "w") as f:
            with_cells(f, written, **{"cells": cells, **how})
            return {i: h.tolist() for i, h in ras_read.above_roads(f).items()}

    assert ponds() == ponds(road="Culvert") == {2: [30.0, 33.0]}

    def blind(solver, **how):
        with h5py.File(tmp_path / "b.hdf", "w") as f:
            with_cells(f, written, **{"cells": cells, **how})
            f.create_group("Plan Data/Plan Parameters").attrs["1D Methodology"] = solver
            return ras_read.no_cells(f)

    assert blind(b"Finite Volume", cells=None) and not blind(b"Finite Volume") and not blind(b"Finite Difference", cells=None)
    assert ponds(at=3) == {3: [12.5, 13.5]}
    assert ponds(road="Inline", cells=[[*h, 9.0] for h in cells]) == {}  # HEC-RAS has the right level there itself
    assert ponds(cells=None) == ponds(cells=[h[1:] for h in cells]) == ponds(reaches=2) == {}  # the other solver, and files whose cells cannot be told


def test_the_flood_above_a_road_is_read_from_the_pond(one, fake):  # noqa: F811
    import h5py

    run = one.hms_run(one())
    ras_model.run_model(run, lambda s: None, PROG, http=object())
    sc, i = fake["built"].scene, next(k for k, p in enumerate(fake["plans"], 1) if p.sid == "sunny_day")
    hdf = ras_model.model_folder(run, "1d") / f"openeap.p{i:02d}.hdf"
    read = lambda: ras1d_run.read(hdf, "sunny_day", sc, fake["plans"][i - 1].breach.trigger_elev)  # noqa: E731
    before, j = read(), 5
    with h5py.File(hdf, "a") as f:
        h = f[f"{ras_read.SERIES}/Cross Sections/Water Surface"][()].astype(float)  # the two sections in the reservoir come first
        most = np.vstack([h.max(axis=0) + 0.01, before.t_hr[h.argmax(axis=0)] / 24 + 0.001])
        f[f"{ras_read.BASE}/Summary Output/Cross Sections/Maximum Water Surface"] = most
        cells = np.column_stack([h[:, 0], h[:, 1], h[:, 1:], h[:, -1]])  # each cell at the level of the section below it, two at the dam
        late = 4.0 * np.exp(-(((before.t_hr - before.t_hr[-1] * 0.8) / 0.5) ** 2)) + 3.0
        cells[:, j + 2 + 1] += late
        f[f"{ras_read.SERIES}/Cross Sections/Cells"] = cells
        names = [x["RS"] for x in f[f"{ras_read.SECTIONS}/Attributes"][()]]
        f["Geometry/Structures/Attributes"] = np.array([(b"Inline", names[1]), (b"Bridge", names[j + 2])], [("Type", "S16"), ("US RS", "S8")])
    after, others = read(), np.arange(before.wse.shape[1]) != j
    assert after.wse[:, j] == pytest.approx(before.wse[:, j] + late, abs=0.01) and after.wse[:, others] == pytest.approx(before.wse[:, others], abs=0.01)
    k = int(after.wse[:, j].argmax())
    assert after.top[j] == pytest.approx(after.wse[k, j]) and after.top[j] > before.top[j] + 2.9 and after.top_hr[j] == pytest.approx(after.t_hr[k])
    assert after.top_hr[others] == pytest.approx(before.top_hr[others] + 0.024, abs=1e-3) and after.top[others] == pytest.approx(before.top[others] + 0.01, abs=1e-3)  # HEC-RAS's own, from all steps


def test_tables_of_the_same_geometry_are_not_worked_out_again(one, fake, monkeypatch):  # noqa: F811
    """HEC-RAS goes by the time of the geometry's file. After a change of the computation interval alone it would spend minutes on the tables of closed roads again."""
    import os

    from openeap.hec import kept_tables

    hec, worked = ras_run.compute, []

    def compute(prog, prj, i, limit, say):
        g, t = prj.with_suffix(".g01"), prj.with_suffix(".g01.hdf")
        if not t.exists() or t.read_text() != str(g.stat().st_mtime_ns):  # HEC-RAS's own rule
            worked.append(kept_tables.mark(prj))
            os.utime(g, ns=(10**18 + len(worked) * 10**12,) * 2)  # a time of its own for every file, however fast the test is
            t.write_text(str(g.stat().st_mtime_ns))
        return hec(prog, prj, i, limit, say)

    monkeypatch.setattr(ras_run, "compute", compute)
    ras_model.run_model(one.hms_run(one()), lambda s: None, PROG, http=object())
    first = len(worked)
    assert 2 <= first <= 3 == len(fake["plans"]) and len(set(worked)) == first  # the looks, then all floods with one
    session.edit(one.path, one.hms_run(one()), "ras", {"step_s": 2, "sdf_weir_coef": 2.7})
    ras_model.run_model(one.hms_run(one()), lambda s: None, PROG, http=object())
    assert next(p for p in fake["plans"] if p.sid == "sdf").breach.weir_coef == 2.7 and len(worked) == first
    session.edit(one.path, one.hms_run(one()), "ras", {"channel_n": 0.06})
    ras_model.run_model(one.hms_run(one()), lambda s: None, PROG, http=object())
    assert len(worked) == 2 * first
    kept = [x for x in (ras_model.model_folder(one.hms_run(one()), "1d") / kept_tables.FOLDER).iterdir()]
    assert {x.name for x in kept} <= set(worked) and len(kept) == min(len(worked), kept_tables.KEEP)


def test_the_breach_waits_for_the_water_at_the_dam_and_not_for_the_lake(one, fake):  # noqa: F811
    """In one of Lake Needwood's 1D runs the lake got to 365.35 ft and the breach waited for 365.30, but right above the dam, where the water already runs, it only came to 365.29. The dam stood."""
    import h5py

    run = one.hms_run(one())
    ras_model.run_model(run, lambda s: None, PROG, http=object())
    b, plans = fake["built"], fake["plans"]
    i = next(k for k, p in enumerate(plans, 1) if p.sid == "sdf_no_breach")
    hdf = ras_model.model_folder(run, "1d") / f"openeap.p{i:02d}.hdf"
    read = lambda: ras1d_run.read(hdf, "sdf_no_breach", b.scene)  # noqa: E731
    before = read()
    assert before.highest == pytest.approx(before.pool.max())
    with h5py.File(hdf, "a") as f:
        g = f.create_group(ras_read.HYDRO)
        g["Time"], g[ras_read.LEVELS] = before.t_hr / 24, before.pool[:, None]
        v = g.create_dataset(f"Inline Structures/River Below dam {b.scene.dam_rs}/Structure Variables", data=np.column_stack([before.dam_flow, before.pool - 0.07, 0 * before.pool, before.dam_flow]))
        v.attrs["Variable_Unit"] = np.array([[b"Total Flow", b"cfs"], [b"Stage HW", b"ft"], [b"Stage TW", b"ft"], [b"Weir Flow", b"cfs"]])
        f[f"{ras_read.SERIES}/Inline Structures/River Below dam {b.scene.dam_rs}/Structure Variables"] = v[()]
    r, lake = read(), before.pool.max()
    assert r.highest == pytest.approx(lake - 0.07) and r.pool.max() == pytest.approx(lake)
    assert ras1d_run.read(hdf, "sdf", b.scene, trigger=lake - 0.05).breach_hr is None  # HEC-RAS never opened that breach
    n, pl = next((k, p) for k, p in enumerate(plans, 1) if p.sid == "sdf")
    pl.breach.trigger_elev = lake - 0.05
    said = ras_model._reach_trigger(pl, r, b, hdf.with_name("openeap.prj"), n, PROG)
    assert pl.breach.trigger_elev == pytest.approx(lake - 0.12, abs=0.006) and said[0].startswith("The water right above the dam peaks at")


def test_the_water_between_two_sections_and_low_ground_it_does_not_reach(one, fake):  # noqa: F811
    run = one.hms_run(one())
    ras_model.run_model(run, lambda s: None, PROG, http=object())
    b = fake["built"]
    i = next(k for k, p in enumerate(fake["plans"], 1) if p.sid == "sdf")
    pl = ras1d_run.read(ras_model.model_folder(run, "1d") / f"openeap.p{i:02d}.hdf", "sdf", b.scene, fake["plans"][i - 1].breach.trigger_elev)
    dep = ras1d_run.Depth1D(pl, b.ground, b.scene)
    a, c = b.scene.valley[4], b.scene.valley[5]
    z = dep.surface(np.array([a.at + 0.02 * (c.at - a.at), (a.at + c.at) / 2, c.at - 0.02 * (c.at - a.at)]))
    assert z[1] == pytest.approx((pl.top[4] + pl.top[5]) / 2, abs=0.15 * abs(pl.top[4] - pl.top[5]) + 0.05) and abs(z[0] - pl.top[4]) < abs(z[1] - pl.top[4]) < abs(z[2] - pl.top[4])
    assert dep.cell([a.at + 0.02 * (c.at - a.at)])[0] == 4 and dep.cell([a.at + np.array([1e5, 0])])[0] == -1
    # low ground behind the flood's edge stays dry: a strip 55 ft wide and 200 ft long at the ends of the sections, with 25 ft of the slope between it and the water
    g, pl.top = b.ground, pl.top - 10.0
    x, y = np.meshgrid(np.arange(0.0, 55.0, 5.0) / np.hypot(*(a.line[-1] - a.line[0])), np.linspace(0.2, 0.8, 60))
    strip = a.line[0] + x.reshape(-1, 1) * (a.line[-1] - a.line[0]) + y.reshape(-1, 1) * (c.at - a.at)
    g.z[((g.y1 - strip[:, 1]) / g.step).astype(int), ((strip[:, 0] - g.x0) / g.step).astype(int)] = min(pl.top[4:6]) - 6.0
    dep = ras1d_run.Depth1D(pl, g, b.scene)
    assert np.isfinite(dep.at(strip)).mean() > 0.7 and np.nanmax(dep.at(strip)) == 0 and dep.at(a.at[None] + 0.1 * (c.at - a.at))[0] > 3


def test_the_open_water_at_the_lower_end_is_not_drawn_as_flooded(one, fake, tmp_path):  # noqa: F811
    """Below a dam in Westchester County, New York, the last cross section stands in the tidal Hudson, and the map had a strip of that river more than a mile long as flooded."""
    run = one.hms_run(one())
    ras_model.run_model(run, lambda s: None, PROG, http=object())
    b, i = fake["built"], next(k for k, p in enumerate(fake["plans"], 1) if p.sid == "sdf")
    pl = ras1d_run.read(ras_model.model_folder(run, "1d") / f"openeap.p{i:02d}.hdf", "sdf", b.scene, fake["plans"][i - 1].breach.trigger_elev)
    to, (x, y) = Transformer.from_crs(4326, b.epsg, always_xy=True), b.scene.valley[-1].at
    shore = b.scene.valley[-4].at[1]

    def drawn(sea, tide):
        b.sea, b.tide = sea, tide
        ras_read.write_results({"sdf": pl}, b, run, tmp_path / "out", "HEC-RAS", [], places_of=ras1d_run.Places1D, method="1d")
        got = json.loads((tmp_path / "out" / "inundation_sdf.geojson").read_text())["features"]
        assert not (tmp_path / "out" / "goes_on_sdf.geojson").exists()
        return shapely.unary_union([shapely.transform(shape(f["geometry"]), lambda q: np.column_stack(to.transform(*q.T))) for f in got])

    sea = shapely.box(x - 9000, y - 9000, x + 9000, shore)
    whole, land = drawn(shapely.Polygon(), None), drawn(sea, None)
    assert whole.intersection(sea).area > 1e5 and land.intersection(sea).area < 100 and land.area == pytest.approx(whole.difference(sea).area, rel=0.01)
    tide = pl.top[-4:] = max(q.low for q in b.scene.valley[-4:]) + 2.0
    assert drawn(shapely.Polygon(), None).bounds[1] == pytest.approx(whole.bounds[1], abs=60)
    assert drawn(shapely.Polygon(), tide).bounds[1] == pytest.approx(shore, abs=60)  # low ground that the tide covers anyway is no flood


def test_the_ground_beside_the_model_is_the_one_that_its_maps_were_drawn_on(one, fake, monkeypatch):  # noqa: F811
    """At a dam above Lake Erie it was the first look's, with other banks at the closed roads: read again after a change by hand, the same flood covered 315 acres instead of 302."""
    build, n = ras1d.build, []

    def other_banks(*a, **k):
        b = build(*a, **k)
        n.append(1)
        b.ground.z[0, :5] = 900.0 + len(n)
        return b

    monkeypatch.setattr(ras1d, "build", other_banks)
    run = one.hms_run(one())
    ras_model.run_model(run, lambda s: None, PROG, http=object())
    b, _ = by_hand.made_from(ras_model.model_folder(run, "1d"))
    assert len(n) > 1 and b.ground.z[0, 0] == 900.0 + len(n) and np.array_equal(b.ground.z, fake["built"].ground.z, equal_nan=True)


def test_an_unstable_run_is_tried_again_with_a_shorter_step_then_the_other_solver(one, fake, monkeypatch):  # noqa: F811
    run = one.hms_run(one())
    good, tried = ras_run.compute, []

    def compute(prog, prj, i, limit, say):
        t = prj.with_suffix(f".p{i:02d}").read_text()
        way = ("fv" if "Finite Volume" in t else "fd", t.split("Computation Interval=")[1].split("\n")[0].strip())
        tried.append(way)
        if way[0] == "fv":
            raise HecError("HEC-RAS did not finish the plan: Unsteady Went Unstable.")
        return good(prog, prj, i, limit, say)

    monkeypatch.setattr(ras_run, "compute", compute)
    meta = ras_model.run_model(run, lambda s: None, PROG, http=object())
    # the first look finds out: a long interval, the one on the list, a shorter one, then the other method, which the three runs then use
    assert [w[0] for w in tried] == ["fv", "fv", "fv", "fd", "fd", "fd", "fd"] and len({w[1] for w in tried[:3]}) == 3 and {w[1] for w in tried[3:]} == {tried[1][1]}
    assert sum("not stable" in n and "finite difference" in n for n in meta["notes"]) == 1
    session.edit(one.path, one.hms_run(one()), "ras", {"solver": "fd", "step_s": 1})  # what the user sets is not changed behind their back
    v = session.sheet(one.hms_run(one()), "ras")
    assert ras1d_run.attempts(v.values(), v) == [("fd", 1)] and v.var("step_s").changed


def test_what_a_model_knows_of_the_flood_reaches_femas_sections(one, fake, monkeypatch):  # noqa: F811
    """343: the largest flow, before the first look has shown how high it stands. 345: where ground beside the stream may only let the water above its rim flow."""
    got = []
    monkeypatch.setattr(ras_model.their_model, "into", lambda run, b, water=None, weirs=(), flow=None, calm=(): got.append((water, flow(), list(calm))))
    ras_model.write_model(one.hms_run(one()), http=object(), look=True, calm=[(100.0, 900.0)])
    (water, flow, calm), = got
    assert water is None and calm == [(100.0, 900.0)] and flow(0.0) > 50000.0


def test_a_model_that_stays_unstable_is_computed_once_more_without_ground_that_switches_on(one, fake, monkeypatch):  # noqa: F811
    good, tried, kept = ras_run.compute, [], []
    monkeypatch.setattr(ras_model.their_model, "keep_calm", lambda run, sc: kept.append(sum(bool(ras1d.switching(x)) for x in sc.valley)))
    monkeypatch.setattr(ras1d, "still_ground", lambda sta, z, n, b, way=None, road=False, loops=(): [(float(sta[0]), float(b[0]) - 5.0, float(z.min()) + 3.0)])

    def compute(prog, prj, i, limit, say):
        lines = prj.with_suffix(".g01").read_text().splitlines()
        switches = sum("F" in b for a, b in zip(lines, lines[1:]) if a.startswith("Permanent Ineff="))
        tried.append(switches)
        if switches:
            raise HecError("HEC-RAS did not finish the plan: Unsteady Went Unstable.")
        return good(prog, prj, i, limit, say)

    monkeypatch.setattr(ras_run, "compute", compute)
    said = []
    meta = ras_model.run_model(one.hms_run(one()), said.append, PROG, http=object())
    n = tried.index(0)
    assert n == 5 and min(tried[:n]) > 3 and not any(tried[n:]) and len(tried) > n + 3  # every way of computing first, then the first look and the three floods
    assert sum(f"At {tried[0]} cross sections ground beside the stream" in x and "only the water above the rim flows there" in x for x in meta["notes"]) == 1
    assert any("Computing it once more with flow only above the rim there" in x for x in said) and kept == [0]  # what got through, for the comparison with FEMA's levels
    monkeypatch.setattr(ras_run, "compute", lambda *a: (_ for _ in ()).throw(HecError("HEC-RAS did not finish the plan: Unsteady Went Unstable.")))
    session.edit(one.path, one.hms_run(one()), "ras", {"manning_n": 0.07})  # another flood than the one that is kept
    with pytest.raises(HecError, match="Unstable. No way of computing this valley in 1D came out stable. Choose 2D"):  # and not for ever
        ras_model.run_model(one.hms_run(one()), said.append, PROG, http=object())


@pytest.mark.parametrize("errors,ways,keeps", [
    ((2.56, 2.48, None, None), 2, 2.48),  # a third of the interval changes nothing: no instability, and no use in trying the other solver
    ((6.0, 3.0, None, None), 4, 3.0),  # the other solver goes unstable: better the best run that finished than none
    ((6.0, 3.0, 9.0, 1.0), 4, 1.0),
])
def test_when_no_way_of_computing_is_clean_the_best_finished_run_is_kept(one, fake, monkeypatch, errors, ways, keeps):  # noqa: F811
    import h5py

    b, plans, prj, _ = ras_model.write_model(one.hms_run(one()), http=object())
    i = next(k for k, p in enumerate(plans, 1) if p.sid == "sdf")
    good, tried, said = ras_run.compute, [], []

    def compute(prog, prj, i, limit, say):
        e = errors[len(tried)]
        tried.append(e)
        if e is None:
            raise HecError("HEC-RAS did not finish the plan: Unsteady Went Unstable.")
        hdf = good(prog, prj, i, limit, say)
        with h5py.File(hdf, "r+") as f:
            f["Results/Unsteady/Summary/Volume Accounting"].attrs["Error Percent"] = e
        return hdf

    monkeypatch.setattr(ras_run, "compute", compute)
    tries = [("fv", 5.0), ("fv", 1.0), ("fd", 5.0), ("fd", 1.0)]
    was = list(tries)
    r = ras1d_run.compute(PROG, prj, i, plans[i - 1], b, tries, 1, said.append)
    k = errors.index(keeps)
    assert len(tried) == ways and r.volume_error_pct == keeps and tries[0] == was[k]  # the next flood starts with the way that did best
    with h5py.File(prj.with_suffix(f".p{i:02d}.hdf")) as f:
        assert f["Results/Unsteady/Summary/Volume Accounting"].attrs["Error Percent"] == keeps
    text = prj.with_suffix(f".p{i:02d}").read_text()
    assert ("Finite Volume" if was[k][0] == "fv" else "Finite Difference") in text and not list(prj.parent.glob("*.best"))
    assert keeps <= 2 or any("OpenEAP keeps that run" in x for x in said)


@pytest.mark.parametrize("look,ways", [(False, 2), (True, 1)])  # a first look is only there for the highest water
def test_a_run_whose_steps_hec_ras_left_unsolved_is_computed_with_a_shorter_interval(one, fake, monkeypatch, look, ways):  # noqa: F811
    b, plans, prj, _ = ras_model.write_model(one.hms_run(one()), http=object())
    i = next(k for k, p in enumerate(plans, 1) if p.sid == "sdf")
    read, seen, said = ras1d_run.read, [], []

    def reads(*a):  # HEC-RAS's own summary shows no error in either run
        r = read(*a)
        r.unsolved = ras_read.Unsolved(12.0 if not seen else 0.4, 3.0, 12.0 if not seen else 0.4, 5)
        seen.append(r.unsolved.pct)
        return r

    monkeypatch.setattr(ras1d_run, "read", reads)
    tries = [("fv", 5.0), ("fv", 1.0), ("fd", 5.0), ("fd", 1.0)]
    r = ras1d_run.compute(PROG, prj, i, plans[i - 1], b, tries, 1, said.append, look=look)
    assert seen == [12.0, 0.4][:ways] and r.unsolved.pct == seen[-1] and tries[0] == ("fv", 1.0 if ways == 2 else 5.0)
    assert any("12% of its steps left before the water levels had settled" in x for x in said) != look


@pytest.mark.parametrize("top, second, ways, kept", [(1.5, 0.2, 2, 0.2), (0.1, 0.2, 1, 0.1), (1.5, 1.9, 2, 1.5)])
def test_one_level_that_is_feet_off_at_the_height_of_the_flood_gets_a_shorter_interval(one, fake, monkeypatch, top, second, ways, kept):  # noqa: F811
    """On FEMA's sections in Kansas HEC-RAS left 0.4% of the steps, one of them with the highest water 1.5 ft off. OpenEAP took the run, and its own check asked about it at once."""
    b, plans, prj, _ = ras_model.write_model(one.hms_run(one()), http=object())
    i = next(k for k, p in enumerate(plans, 1) if p.sid == "sdf")
    read, seen, said = ras1d_run.read, [], []

    def reads(*a):
        r = read(*a)
        r.unsolved = ras_read.Unsolved(0.4, 2.2, 0.4, 5, top if not seen else second)
        seen.append(r.unsolved.top_ft)
        return r

    monkeypatch.setattr(ras1d_run, "read", reads)
    tries = [("fv", 5.0), ("fv", 1.0), ("fd", 5.0), ("fd", 1.0)]
    r = ras1d_run.compute(PROG, prj, i, plans[i - 1], b, tries, 1, said.append)
    assert len(seen) == ways and r.unsolved.top_ft == kept and tries[0] == ("fv", 1.0 if kept == second else 5.0)
    assert any("0.4% of its steps left before the water levels had settled" in x for x in said) == (ways > 1)


def test_a_first_look_that_missed_the_water_by_far_makes_no_section_longer(one, fake, monkeypatch):  # noqa: F811
    """At a dam in West Virginia the only run that finished missed by 66 ft. The sections were made 13 miles long for its highest water, and then no run came out."""
    import h5py

    good, off = ras_run.compute, [12.0]

    def compute(prog, prj, i, limit, say):
        hdf = good(prog, prj, i, limit, say)
        with h5py.File(hdf, "r+") as f:
            f["Results/Unsteady/Summary"].attrs["Maximum WSEL Error"] = off[0]
        return hdf

    monkeypatch.setattr(ras_run, "compute", compute)
    said = []
    with pytest.raises(HecError, match="unstable in the first look at how high the flood rises. The best of its runs missed the water surface by 12 ft. .*Choose 2D"):
        ras_model.run_model(one.hms_run(one()), said.append, PROG, http=object())
    assert not any("Making" in x for x in said) and not any("run 1 of 3" in x for x in said)
    off[0] = 4.0  # far more than it should be, but such a look still shows how high the flood rises
    session.edit(one.path, one.hms_run(one()), "ras", {"manning_n": 0.07})  # another flood than the one that is kept
    ras_model.run_model(one.hms_run(one()), said.append, PROG, http=object())


@pytest.mark.parametrize("over, tried", [([20, 0], [1.0, 1.8, 1.8]), ([20, 1], [1.0, 1.8, 3.0])], ids=["long enough", "all but one"])
def test_water_over_the_end_of_a_section_makes_the_sections_longer(one, fake, monkeypatch, over, tried):  # noqa: F811
    run = one.hms_run(one())
    seen, computed = [], []
    real, go = ras1d.build, ras_run.compute

    def build(run, sheet, http, say, water, more, *a):
        seen.append((more, water, real(run, sheet, http, say, water, more, *a)))
        return seen[-1][2]

    monkeypatch.setattr(ras1d, "build", build)
    monkeypatch.setattr(ras_run, "compute", lambda prog, prj, i, *a: computed.append(i) or go(prog, prj, i, *a))
    monkeypatch.setattr(ras1d_run, "over_the_ends", lambda pl, sc: list(range(over[len(seen) - 1])) if len(seen) < 3 else [])
    spot = lambda: shapely.Point(seen[0][2].river[0]).buffer(50.0)  # noqa: E731
    monkeypatch.setattr(ras1d, "past_the_terrain", lambda *a: spot() if len(seen) == 1 else shapely.Polygon())
    meta = ras_model.run_model(run, lambda s: None, PROG, http=object())
    assert [x[0] for x in seen] == tried and seen[0][1] is None and not any("rises above the ends" in n for n in meta["notes"])
    assert computed == [2, 2, 3, 1, 2]  # two quick looks at the largest flood, then each run once
    for x in seen[1][2].scene.valley[2:-2]:
        assert x.open_end[0] or x.z[0] >= seen[1][1].at(x.s) + 4.0 - 1.0
    assert seen[1][1].beyond.equals(spot()) and seen[2][1].beyond.covers(spot())  # the terrain that the first look asked for stays, although the second one needs no more


def test_a_first_look_in_1d_that_ends_too_early_gives_the_storm_runs_their_hours(one, fake, monkeypatch):  # noqa: F811
    """In South Carolina a run of 21 hours was computed in full and thrown away, though the look before it had shown the same flood still on its way after those hours."""
    run = one.hms_run(one())
    first = session.sheet(run, "ras").values()["sdf_hours"]
    monkeypatch.setattr(ras_read, "near_its_peak", lambda pl: pl.t_hr[-1] < 1.5 * first)
    said = []
    meta = ras_model.run_model(run, said.append, PROG, http=object())
    assert {p.sid: p.hours for p in fake["plans"] if p.sid != "sunny_day"} == {"sdf": 2 * first, "sdf_no_breach": 2 * first}
    assert not any("Running it again" in x for x in said) and sum(f"was made {2 * first:g} hours long" in n for n in meta["notes"]) == 2


@pytest.mark.parametrize("swinging", [1, 2], ids=["a shorter interval calms it", "nor does that"])
def test_where_a_small_flood_swings_the_cross_sections_move_closer_together(one, fake, monkeypatch, swinging):  # noqa: F811
    """Below a closed road in Nebraska 600 cfs were left of a breach. Four miles down they swung between 280 and 650, where the creek falls 4 ft between two sections, whatever the interval. In Pennsylvania a
    flow swung at the foot of a dam with 6 seconds and not with 3, and that is tried first: it costs a minute, and closer sections need HEC-RAS's tables of every road anew."""
    run, built, said = one.hms_run(one()), [], []
    real, turns = ras1d.build, iter([(1.3, 4)] * swinging)  # the first run swings, or the first two, and no other
    monkeypatch.setattr(ras1d, "build", lambda *a: built.append(real(*a)) or built[-1])
    monkeypatch.setattr(ras1d_run, "swings", lambda pl: next(turns, (0.0, 0)))
    monkeypatch.setattr(ras1d_run, "sparse", lambda pl, scene, closest_ft: (scene.valley[4].s, scene.valley[9].s) if closest_ft == 100 else None)
    meta = ras_model.run_model(run, said.append, PROG, http=object())
    assert sum("a flow that jumps up and down" in x and "Trying again with finite volume at 1 s" in x for x in said) == 1
    if swinging == 1:
        assert not any("closer together" in x for x in said + meta["notes"]) and any("not stable with finite volume at 4 s, so the runs use finite volume at 1 s" in n for n in meta["notes"])
        return
    lo, hi = built[-2].scene.valley[4].s, built[-2].scene.valley[9].s
    was, now = (np.array([x.s for x in b.scene.valley if lo - 1 <= x.s <= hi + 1]) for b in built[-2:])
    assert np.diff(now).max() < 160 < np.diff(was).max() and len(built[-1].scene.valley) < len(built[-2].scene.valley) + 1.2 * (hi - lo) / 100 + 8  # and only there
    assert sum("Putting them closer together there" in x for x in said) == 1 and any("stand at most 100 ft apart" in n for n in meta["notes"])
    assert not any("OpenEAP keeps that run" in x for x in said)


@pytest.mark.parametrize("made,place,steps,closer,keeps", [((0.4,), True, [4], False, 0.4), ((1.1, 0.1), True, [4, 1], False, 0.1), ((0.8, 1.1), True, [4, 1, 1], True, 0.0), ((0.8, 1.1), False, [4, 1], False, 0.8)],
                         ids=["a little", "a shorter interval ends it", "closer sections do", "it comes from no one place"])
def test_where_hec_ras_makes_water_the_cross_sections_move_closer_together(one, fake, monkeypatch, made, place, steps, closer, keeps):  # noqa: F811
    """In Indiana a stretch of 34 ft right below a closed road ran empty, and HEC-RAS made 12 acre-feet there: 4,400 cfs went on where 3,400 had come. Nothing else was wrong with the run, so OpenEAP kept it."""
    run, built, said, ran, turns = one.hms_run(one()), [], [], [], iter(made)
    build, read, hec = ras1d.build, ras1d_run.read, ras_run.compute

    def compute(prog, prj, i, limit, say):
        ran.append((i, int(prj.with_suffix(f".p{i:02d}").read_text().split("Computation Interval=")[1].split("SEC")[0])))
        return hec(prog, prj, i, limit, say)

    def reads(hdf, sid, *a):
        r = read(hdf, sid, *a)
        r.volume_error_pct, r.hec_volume_pct = (next(turns, 0.0) if sid == "sunny_day" else 0.0), 1.9  # HEC-RAS's own account names some percent in every such run
        return r

    def between(f):  # 12 acre-feet between two sections, or as much spread over all of them. What a side stream brings looks the same
        rs, there = [x["RS"].decode().strip() for x in f["Geometry/Cross Sections/Attributes"][()]], built[-1].scene.valley
        pl = next(p for p in fake["plans"] if p.sid == "sunny_day")
        at = next(k for k in range(5, len(there)) if there[k].rs not in pl.side_inflows and there[k + 1].s - there[k].s > 160)
        spots.append((there[at - 1].s, there[at + 2].s))
        return np.array([500.0 if x in pl.side_inflows else (-11.9 if place else -0.9) if x == there[at].rs else 0.1 for x in rs[:-1]])

    spots = []
    monkeypatch.setattr(ras_run, "compute", compute)
    monkeypatch.setattr(ras1d, "build", lambda *a: built.append(build(*a)) or built[-1])
    monkeypatch.setattr(ras1d_run, "read", reads)
    monkeypatch.setattr(ras_read, "made_between", between)
    monkeypatch.setattr(ras1d_run, "volume_error", lambda f: (-12.2, 1.1, 1.9))
    monkeypatch.setattr(ras1d_run, "swings", lambda pl: (0.6 if pl.volume_error_pct == 0.1 else 0.0, 0))  # the run without that water rocks a little, and is still the better one
    meta = ras_model.run_model(run, said.append, PROG, http=object())
    i = next(k for k, p in enumerate(fake["plans"], 1) if p.sid == "sunny_day")
    assert [s for k, s in ran if k == i] == steps and meta["summary"]["sunny_day"]["volume_error_pct"] == keeps
    assert sum("(it finished with a volume error of 0.80%). Trying again with finite volume at 1 s" in x for x in said) == (len(made) == 2 and made[0] == 0.8)
    assert sum("HEC-RAS made or lost water between two cross sections (a volume error of 1.10%). Putting them closer together there and running the floods again" in x for x in said) == closer
    assert sum("stand at most 100 ft apart where the bends allow it. Further apart, HEC-RAS made or lost water between them." in n for n in meta["notes"]) == closer
    if closer:
        lo, hi = spots[0]
        was, now = (np.array([x.s for x in b.scene.valley if lo - 1 <= x.s <= hi + 1]) for b in built[-2:])
        assert len(was) == 4 and np.diff(now).max() < 160 < np.diff(was).max() and len(built[-1].scene.valley) < len(built[-2].scene.valley) + 1.2 * (hi - lo) / 100 + 8  # and only there
    else:
        assert not any("closer together" in x for x in said + meta["notes"]) and any("OpenEAP keeps that run, with a volume error of 0.8%" in x for x in said) == (not place)


def test_a_volume_error_that_only_hec_ras_s_own_account_names_moves_nothing():
    of = lambda own, said: ras1d_run.made_pct(SimpleNamespace(volume_error_pct=own, hec_volume_pct=said))  # noqa: E731
    assert of(1.1, 7.3) == of(-1.1, 7.3) == 1.1 and of(1.9, 1.9) == 0.0 and of(np.nan, np.nan) == of(np.nan, 2.0) == 0.0


def test_ground_that_switches_on_and_off_is_told_from_other_reasons_to_swing():
    """Below a dam in Ohio a flood of 82,000 cfs jumped between 9,000 and 380,000 cfs. The falling water had reached the rim of ground beside the stream: under it that ground is still, over it HEC-RAS lets it
    carry flow with all of its depth. The highest water came out 6 to 17 ft too high there."""
    t, s = np.arange(600) / 180.0, np.arange(40) * 500.0
    flood = 1000.0 + 80000.0 * np.exp(-(((t - 1.2) / 0.5) ** 2))
    q, level, zigzag = np.repeat(flood[:, None], 40, axis=1), np.repeat(10.0 + flood[:, None] / 8000.0, 40, axis=1), np.where(np.arange(600) % 2, 1.0, -1.0) * ((t > 1.4) & (t < 1.9))
    q[:, 10:14] += 20000.0 * zigzag[:, None]
    q[:, 25:28] += 20000.0 * zigzag[:, None]
    level[:, 10:14] = 15.0 + 2.0 * zigzag[:, None] + 1e-3 * np.sin(t)[:, None]  # over the rim and under it from step to step
    level[:, 25:28] += 0.5 * zigzag[:, None]  # and here far above it

    def found(ground=lambda i: [(0.0, 300.0, 15.0 if i < 20 else 10.5)], lasts=(), flow=q, wse=level):
        scene = SimpleNamespace(valley=[SimpleNamespace(s=float(x), ineffective=ground(i), lasts=i in lasts, theirs=None) for i, x in enumerate(s)])
        return ras1d_run.rims(SimpleNamespace(face_flow=flow, wse=wse, t_hr=t), scene)

    assert ras1d_run._swinging(SimpleNamespace(face_flow=q, t_hr=t))[[11, 26]].min() > 1.5  # both places swing
    assert found() == [(s[10] - 1000.0, s[13] + 1000.0)]
    assert found(lasts=range(10, 14)) == found(ground=lambda i: []) == []  # it does not switch there any more, or never did
    at = lambda ft: np.where((np.arange(40) >= 10) & (np.arange(40) < 14), 15.0 + ft, level)  # noqa: E731
    assert found(wse=at(0.1)) == found(wse=at(-0.1)) == found() and found(wse=at(0.4)) == []  # it passes the rim within seconds, and the results are a minute apart: in Indiana they showed it always at the rim
    early = level.copy()
    early[t < 0.7, 10:14] = 15.1
    early[t >= 0.7, 10:14] = 17.0
    assert found(wse=early) == []  # at the rim while the flow is calm, and far over it when the flow jumps
    assert found(flow=np.repeat(flood[:, None], 40, axis=1)) == []  # water that rocks about the rim while the flow is calm is no harm
    less = flood[:, None] + 0.45 * (q - flood[:, None]) * (t < 1.43)[:, None]
    assert 0.25 < ras1d_run._swinging(SimpleNamespace(face_flow=less, t_hr=t)).max() < ras1d_run.WORST_SWINGS and found(flow=less) == []  # nor is a flow that swings a little
    twice = np.repeat(10.0 + 6.0 * (np.exp(-(((t - 0.8) / 0.2) ** 2)) + np.exp(-(((t - 2.2) / 0.2) ** 2)))[:, None], 40, axis=1)
    assert ras1d_run._passed(twice[:, 0], SimpleNamespace(ineffective=[(0.0, 300.0, 13.0)], lasts=False, theirs=None)) == 4 and found(wse=twice) == []  # a flood with two peaks


@pytest.mark.parametrize("models", [1, 2], ids=["at one place", "and at another one then"])
def test_where_ground_that_switches_on_and_off_makes_the_flow_swing_it_stays_still(one, fake, monkeypatch, models):  # noqa: F811
    run, built, said, real = one.hms_run(one()), [], [], ras1d.build
    monkeypatch.setattr(ras1d, "still_ground", lambda sta, z, n, b, way=None, road=False, loops=(): [(float(sta[0]), float(b[0]) - 5.0, float(z.min()) + 3.0)])
    monkeypatch.setattr(ras1d, "build", lambda *a: built.append(real(*a)) or built[-1])
    turns = iter([(1.3, 4)] * 2 * models)  # with either interval
    monkeypatch.setattr(ras1d_run, "swings", lambda pl: next(turns, (0.0, 0)))
    monkeypatch.setattr(ras1d_run, "rims", lambda pl, scene: [(scene.valley[8].s - 1.0, scene.valley[10].s + 1.0)])
    monkeypatch.setattr(ras1d_run, "sparse", lambda pl, scene, closest_ft: (scene.valley[9].s, scene.valley[12].s))  # closer cross sections could stand there, but the reason comes first
    meta = ras_model.run_model(run, said.append, PROG, http=object())
    lo, hi = built[-1].scene.valley[8].s - 1.0, built[-1].scene.valley[10].s + 1.0
    there, elsewhere = ([x.lasts for x in built[-1].scene.valley if (lo <= x.s <= hi) is k] for k in (True, False))
    assert len(there) >= 3 and all(there) and all(elsewhere) is (models == 2) and [x.s for x in built[-1].scene.valley] == [x.s for x in built[-1 - models].scene.valley]
    assert not any(x.lasts for x in built[-1 - models].scene.valley if lo <= x.s <= hi)
    assert sum("Letting only the water above the rim of that ground flow" in x for x in said) == models and not any("closer together" in x for x in said + meta["notes"])
    place = "In the whole valley" if models == 2 else f"{lo / 5280:.1f} to {hi / 5280:.1f} miles below the dam"
    assert sum(n.startswith(f"{place} ground beside the stream holds still water until the flood stands over its rim.") for n in meta["notes"]) == 1
    assert not any("not stable with" in n for n in meta["notes"])  # a shorter interval had not helped, so the floods have the one on the list


def test_two_places_that_swing_for_two_reasons_are_calmed_together(one, fake, monkeypatch):  # noqa: F811
    """In Cleveland the creek falls 21 ft between two cross sections 2.3 miles below a dam, and at its mouth a beach lies at one level."""
    run, built, said, real, turns = one.hms_run(one()), [], [], ras1d.build, iter([(1.3, 4)] * 2)
    monkeypatch.setattr(ras1d, "build", lambda *a: built.append(real(*a)) or built[-1])
    monkeypatch.setattr(ras1d_run, "swings", lambda pl: next(turns, (0.0, 0)))
    monkeypatch.setattr(ras1d_run, "rims", lambda pl, scene: [(scene.valley[-3].s, scene.valley[-1].s)])
    monkeypatch.setattr(ras1d_run, "sparse", lambda pl, scene, closest_ft: (scene.valley[4].s, scene.valley[9].s))
    notes = ras_model.run_model(run, said.append, PROG, http=object())["notes"]
    assert all(x.lasts for x in built[-1].scene.valley[-3:]) and len(built[-1].scene.valley) > len(built[-2].scene.valley)
    assert any("ground beside the stream holds still water" in n for n in notes) and any("stand at most 100 ft apart" in n for n in notes)


def test_a_flood_that_needed_longer_begins_with_that_length_once_the_cross_sections_have_moved(one, fake, monkeypatch):  # noqa: F811
    """At a dam in Ohio the sunny-day flood took runs of 16, 32 and 64 hours to get down 15 miles of valley. Then the storm swung, the cross sections moved closer together, and it began with 16 again."""
    run, said, swing = one.hms_run(one()), [], iter([(1.3, 4)] * 2)
    first = session.sheet(run, "ras").values()["sunny_day_hours"]
    monkeypatch.setattr(ras_read, "still_rising", lambda r, river=0.0, few=0: 50 * (r.sid == "sunny_day" and r.t_hr[-1] < 1.5 * first))
    monkeypatch.setattr(ras1d_run, "swings", lambda pl: next(swing, (0.0, 0)) if pl.sid == "sdf_no_breach" else (0.0, 0))
    monkeypatch.setattr(ras1d_run, "sparse", lambda pl, scene, closest_ft: (scene.valley[4].s, scene.valley[9].s) if closest_ft == 100 else None)
    meta = ras_model.run_model(run, said.append, PROG, http=object())
    assert [x.split("(")[1] for x in said if x.startswith("Running HEC-RAS") and "sunny-day" in x] == [f"{first:g} hours of flood)", f"{2 * first:g} hours of flood)"]
    assert sum("Running it again" in x for x in said) == sum("closer together there" in x for x in said) == sum(f"was made {2 * first:g} hours long" in n for n in meta["notes"]) == 1


@pytest.mark.parametrize("swing,asks,steps", [((0.6,), False, [4]), ((0.2,), True, [4]), ((0.6, 0.1), True, [4, 1]), ((0.6, 0.55), True, [4, 1]), ((0.6, 0.9), True, [4, 1])])
def test_a_swing_that_the_check_would_ask_about_gets_a_shorter_interval_first(one, fake, monkeypatch, swing, asks, steps):  # noqa: F811
    """At a dam in Pennsylvania the storm without a failure swung by 0.7 of the limit and stood. Then the check, which measures it another way, asked the user about OpenEAP's own run."""
    run, said, ran, turns = one.hms_run(one()), [], [], iter(swing)
    monkeypatch.setattr(ras1d_run, "asked_about", lambda hdf: asks)
    hec = ras_run.compute

    def compute(prog, prj, i, limit, say):
        ran.append((i, int(prj.with_suffix(f".p{i:02d}").read_text().split("Computation Interval=")[1].split("SEC")[0])))
        return hec(prog, prj, i, limit, say)

    monkeypatch.setattr(ras_run, "compute", compute)
    monkeypatch.setattr(ras1d_run, "swings", lambda pl: (next(turns, 0.0), 0) if pl.sid == "sdf_no_breach" else (0.0, 0))
    ras_model.run_model(run, said.append, PROG, http=object())
    i = next(k for k, p in enumerate(fake["plans"], 1) if p.sid == "sdf_no_breach")
    assert [s for k, s in ran if k == i] == steps
    kept = [x for x in said if "OpenEAP keeps that run" in x]
    assert len(kept) == (len(swing) == 2 and swing[1] > swing[0]) and all("with finite volume at 4 s" in x or "than finite volume at 4 s" in x for x in kept)
    assert not any("closer together" in x for x in said)


def test_the_check_for_swings_is_asked_before_the_user_is(monkeypatch):
    from openeap.expert import case, checks

    says = {"check": [SimpleNamespace(severity="check")], "note": [SimpleNamespace(severity="note")], "calm": []}
    monkeypatch.setattr(checks, "Exam", lambda c: c)
    monkeypatch.setattr(checks, "swings", lambda e: iter(says[e]))
    for name, asks in (("check", True), ("note", False), ("calm", False)):
        monkeypatch.setattr(case, "read_ras", lambda hdf, name=name: name)
        assert ras1d_run.asked_about("x.hdf") is asks
    monkeypatch.setattr(case, "read_ras", lambda hdf: case.Path(hdf).stat())
    assert ras1d_run.asked_about("no/such.hdf") is False


@pytest.fixture
def falling(monkeypatch):
    """The stream falls 2 ft in 1,000 ft below the test dam."""
    ground_ = TR.dem_ft
    monkeypatch.setattr(TR, "dem_ft", lambda lon, lat: ground_(lon, lat) + 0.004 * np.minimum(TR.local_ft(np.asarray(lon), np.asarray(lat))[1] + 60.0, 0.0))


def test_the_channel_below_the_dam_goes_down_to_the_streambed(one, falling):
    y = yaml.safe_load(one.path.read_text())
    y["dam"]["streambed_elev_ft"] = y["dam"].get("streambed_elev_ft", 0.0) - 4.0  # as if the lidar showed 4 ft of water
    one.path.write_text(yaml.safe_dump(y))
    run = one.hms_run(one())
    b = ras1d.build(run, session.sheet(run, "ras"), http=object())
    want = y["dam"]["streambed_elev_ft"] + b.datum
    near = [x for x in b.scene.valley if x.s < 2000]
    assert len(near) > 3 and all(x.low <= want for x in near) and b.low_ground < want and near[0].low > want - 1
    assert sum("cut down to the streambed" in n for n in b.notes) == 1
    _, plans, _, notes = ras_model.write_model(run, http=object())
    assert plans[-1].breach.bottom_elev == pytest.approx(want, abs=0.02) and not any("breach stops" in n for n in notes)


@pytest.mark.parametrize("hollow", [0.0, 9.0], ids=["even ground", "a hollow at the foot of the dam"])
def test_the_channel_below_the_dam_is_no_deeper_than_water_can_leave(one, falling, monkeypatch, hollow):
    """The height on record can count the foundation, or a lake stands below the dam. Then the channel was a trench of half a mile without a way out, up to 35 ft deep."""
    ground_ = TR.dem_ft
    monkeypatch.setattr(TR, "dem_ft", lambda lon, lat: ground_(lon, lat) - hollow * (np.abs(TR.local_ft(np.asarray(lon), np.asarray(lat))[1] + 500.0) < 80.0))
    run = one.hms_run(one())
    lidar = ras1d.build(run, session.sheet(run, "ras"), http=object())
    first = lidar.scene.valley[0].s
    behind = next(x for x in lidar.scene.valley if x.s > first + ras1d.SCOUR_FT)  # the stream falls all the way
    assert not any("no ground or water lower than" in n for n in lidar.notes) and lidar.scene.valley[1].bed > behind.bed + 4
    foot = [n for n in lidar.notes if "The foot of the dam still lies" in n]
    y = yaml.safe_load(one.path.read_text())
    y["dam"]["streambed_elev_ft"] = y["dam"].get("streambed_elev_ft", 0.0) - 30.0
    y["dam"]["height_ft"] += 30.0
    one.path.write_text(yaml.safe_dump(y))
    run = one.hms_run(one())
    b = ras1d.build(run, session.sheet(run, "ras"), http=object())
    bottom, first = y["dam"]["streambed_elev_ft"] + b.datum, b.scene.valley[0].s
    near, after = ([x for x in b.scene.valley if (x.s <= first + ras1d.SCOUR_FT) is k] for k in (True, False))
    lowest = after[0].bed
    assert lowest == pytest.approx(behind.bed, abs=0.5) and lowest > bottom + 15 and near[0].low <= bottom
    assert all(x.bed == pytest.approx(lowest, abs=0.02) or hollow and x.bed < lowest and 400 < x.s < 750 for x in near[1:]) and any(x.bed < lowest - 1 for x in near[1:]) == bool(hollow)
    foot += [n for n in b.notes if "The foot of the dam still lies" in n]
    assert "at most 5 ft above the bottom of the breach" in foot[0] and f"at most {7 if hollow else 6} ft above that level" in foot[1]  # not 30 ft
    said = [n for n in b.notes if "no ground or water lower than" in n]
    assert len(said) == 1 and f"{lowest - b.datum:.1f} ft" in said[0] and f"{lowest - bottom:.0f} ft above the streambed" in said[0] and not any("so that the breach can drain" in n for n in b.notes)
    _, plans, _, notes = ras_model.write_model(run, http=object())
    assert plans[-1].breach.bottom_elev == pytest.approx(bottom, abs=0.02) and not any("breach stops" in n for n in notes)


@pytest.mark.parametrize("method", ["1d", "2d"])
def test_two_spillways_of_one_height_do_not_repeat_a_point_of_the_dam(dam, method):  # noqa: F811
    """HEC-RAS refuses the data then: "Weir data contains duplicate points"."""
    y = yaml.safe_load(dam.path.read_text())
    y["dam"]["outlets"] = [dict(name=n, crest_elev_ft=30, length_ft=60, coefficient=3.0, source="test") for n in ("Spillway", "Second spillway")]
    y["models"]["ras"]["method"] = method
    dam.path.write_text(yaml.safe_dump(y))
    b, _, _, _ = ras_model.write_model(dam.hms_run(dam()), http=object())
    p = b.scene.dam_profile
    low = min(z for _, z in p)
    assert not any(a == c for a, c in zip(p, p[1:])) and len(p) >= 5
    assert sum(c[0] - a[0] for a, c in zip(p, p[1:]) if a[1] == c[1] == low) == pytest.approx(2 * 60 * 3.0 / b.scene.dam_coef, abs=1.0)


def test_the_flood_is_drawn_up_a_side_valley_at_the_rivers_level(one, fake):  # noqa: F811
    run = one.hms_run(one())
    ras_model.run_model(run, lambda s: None, PROG, http=object())
    b = fake["built"]
    i = next(k for k, p in enumerate(fake["plans"], 1) if p.sid == "sdf")
    pl = ras1d_run.read(ras_model.model_folder(run, "1d") / f"openeap.p{i:02d}.hdf", "sdf", b.scene, fake["plans"][i - 1].breach.trigger_elev)
    before = ras1d_run.Depth1D(pl, b.ground, b.scene).limit()
    g = b.ground
    middle, out, along = side_valley(g, b.scene.valley[6], b.scene.valley[7], pl.top[6] - 3.0)
    dep = ras1d_run.Depth1D(pl, g, b.scene)
    far = middle + 1200.0 * out
    assert dep.limit().area - before.area > 160 * 1000 and dep.at(far[None])[0] == pytest.approx(3.0, abs=1.5) and dep.cell(far[None])[0] in (6, 7)
    assert np.isnan(dep.at((middle + 1200 * out + 600 * along)[None])[0])


def test_the_start_of_the_run_does_not_count_as_the_flood(one, fake):  # noqa: F811
    run = one.hms_run(one())
    _, plans, prj, _ = ras_model.write_model(run, http=object())
    i = next(k for k, p in enumerate(fake["plans"], 1) if p.sid == "sunny_day")
    text = prj.with_suffix(f".p{i:02d}").read_text()
    # HEC-RAS lets the river settle for a number of its own computation steps, whatever "UNET DtIC" says: 3 hours of them
    step = ras_files.seconds_of(plans[i - 1].interval)
    assert f"UNET MaxInSteps= {round(3 * 3600 / step)} " in text and f"UNET DtIC= {step / 3600:.8g} " in text and "UNET WFX= 2 " in text  # 3 is for 2D, where the flow through a drowned breach jumps with less
    assert "UNET ZSATol= 0.02 " in text  # in 1D the reservoir is solved together with the river
    b, p = fake["built"], fake["plans"][i - 1]
    q = ras1d_files.first_flows(b.scene, p)
    assert q[0] == max(p.start_flow_cfs, b.scene.pilot_cfs) and q == sorted(q) and q[-1] > q[0]
    pl = ras1d_run.read(ras_run.compute(PROG, prj, i, 1, print), "sunny_day", b.scene, p.breach.trigger_elev)
    k, j = len(b.scene.valley) - 3, 20
    when, high = pl.top_hr[k], pl.top[k]
    for least in (q[-1], 5 * q[-1]):  # down to the first flow, or the flood comes before that
        pl.face_flow[:j, k], pl.wse[:j, k] = np.linspace(40 * q[-1], least, j), high + 3.0  # water draining away at first
        pl.top[k], pl.top_hr[k] = high + 3.0, 0.0
        pl.wse[j - 1, k] = high - 4.0
        pl.face_flow[j:, k] = np.maximum(pl.face_flow[j:, k], 6 * q[-1])
        flood = pl.face_flow[j:, k].copy()
        ras1d_run.settle(pl, q[2:])
        assert pl.top[k] == pytest.approx(high) and pl.top_hr[k] == pytest.approx(when) and np.allclose(pl.wse[:j - 1, k], high - 4.0)
        assert np.array_equal(pl.face_flow[j:, k], flood)


def test_the_river_starts_at_its_everyday_flows_in_the_storm_too(one, fake):  # noqa: F811
    """Hours at the storm's own flow would fill the ponds above closed roads before it has brought that water."""
    run = one.hms_run(one())
    b, plans, _, _ = ras_model.write_model(run, http=object())
    dry, storm = (next(p for p in plans if p.sid == sid) for sid in ("sunny_day", "sdf_no_breach"))
    assert storm.side_inflows and all(q[0] <= dry.side_inflows[k][1][0] < q[1:].max() for k, (_, q) in storm.side_inflows.items())
    first = ras1d_files.first_flows(b.scene, storm)
    assert first[-1] - first[0] <= sum(q[0] for _, q in dry.side_inflows.values()) + 1e-9


def test_a_river_that_first_flows_backwards_out_of_a_pond_settles_too():
    q = np.column_stack([np.r_[-6.0, -4.0, 1.0, 3.0, np.full(6, 4.0), 900.0, 400.0], np.r_[np.linspace(40, 4, 10), 800.0, 300.0]])
    pl = SimpleNamespace(face_flow=q.copy(), wse=100 + q / 100, top=(100 + q / 100).max(axis=0), top_hr=np.zeros(2), t_hr=np.arange(12) / 12, dam_flow=q[:, 0], outlet_flow=q[:, 1])
    ras1d_run.settle(pl, [4.0, 4.0])
    assert np.array_equal(pl.face_flow[:, 0], q[:, 0]) and pl.face_flow[0, 1] < 6 and pl.face_flow[10, 1] == 800.0


def test_2d_is_suggested_where_the_stream_is_too_steep_for_1d():
    def reach(bed):
        rows = [{"depth_ft": 30.0, "station_ft": 1320.0 * i, "river_mile": 0.25 * i, "left_ft": 150.0, "right_ft": 150.0, "ground_ft": z} for i, z in enumerate(bed)]
        x = ras_scene.Reach(None, [], {"sections": rows})
        x.corridor = shapely.box(0, 0, 300.0, 40 * 5280)
        return x

    gentle = np.linspace(600, 200, 161)
    assert RS.suggest_method(reach(gentle), 40.0)[0] == "1d"  # long and narrow
    assert RS.suggest_method(reach(gentle), 5.0)[0] == "2d"  # a mesh of the first five miles has cells enough across
    drop = reach(np.where(np.arange(161) > 100, gentle - 135.0, gentle))
    assert "1 in 10" in RS.suggest_method(drop, 40.0)[1] and "1 in 10" not in RS.suggest_method(drop, 20.0)[1]  # below the end of the model
    how, why = RS.suggest_method(reach(np.where(np.arange(161) > 1, gentle - 135.0, gentle)), 40.0)
    assert how == "2d" and "Between river mile 0.2 and 0.5 the stream falls 138 ft, 10 ft in every 100" in why and "1 in 10" in why


def test_the_river_settles_before_every_run(one, fake):  # noqa: F811
    run = one.hms_run(one())
    b, plans, prj, _ = ras_model.write_model(run, http=object())
    for i, p in enumerate(plans, 1):
        steps = round(3 * 3600 / ras_files.seconds_of(p.interval))
        assert p.one.warmup_hr == 3 and f"UNET MaxInSteps= {steps} " in prj.with_suffix(f".p{i:02d}").read_text()
        # meanwhile the reservoir gets what the dam lets go, or the first inflow held for hours would fill it before the storm starts
        if p.sid != "sunny_day":
            assert p.pool_inflow[1][0] == pytest.approx(p.start_flow_cfs + b.scene.pilot_cfs) and p.pool_inflow[1][1] != pytest.approx(p.pool_inflow[1][0])
        else:  # at a dam in New York the river's own flow lifted the lake by 1.8 ft before the failure: 75 acre-feet ran out where the reservoir holds 51
            assert p.pool_inflow[1][0] == pytest.approx(b.scene.pilot_cfs) and p.pool_inflow[1][1] == pytest.approx(p.start_flow_cfs + b.scene.pilot_cfs) and p.start_flow_cfs > 0
    # the first look at the water is over sooner
    assert ras_model._largest(plans, {"step_s": 4.0}, 3.0)[1].one.warmup_hr == 1 and all(p.one.warmup_hr == 3 for p in plans)
    # a storm whose flow falls at first and rises again keeps all of its flood
    sdf = next(k for k, p in enumerate(plans, 1) if p.sid == "sdf")
    r = ras1d_run.compute(PROG, prj, sdf, plans[sdf - 1], b, [("fv", 4.0)], 1, print)
    raw = ras1d_run.read(ras_run.compute(PROG, prj, sdf, 1, print), "sdf", b.scene, None)
    assert np.array_equal(r.face_flow, raw.face_flow) and np.array_equal(r.top, raw.top)


def test_a_river_that_has_not_settled_gets_more_time(one, fake, monkeypatch):  # noqa: F811
    """In Indiana a pond at the lower end started 4 ft too full and still ran down with 1,400 cfs after 3 hours, where the river carries 130."""
    read, warm, said = ras1d_run.read, [], []

    def pond(hdf, sid, sc, trigger):
        r = read(hdf, sid, sc, trigger)
        text = hdf.with_suffix("").read_text()
        hours = int(text.split("UNET MaxInSteps=")[1].split()[0]) * ras_files.seconds_of(text.split("Computation Interval=")[1].split()[0]) / 3600
        warm.append((sid, round(hours, 1)))
        if sid == "sunny_day" and hours < 4:
            r.face_flow[:, -3:] += (0.6 * r.face_flow.max() * np.exp(-(r.t_hr - r.t_hr[0]) / 2.0))[:, None]
        return r

    monkeypatch.setattr(ras1d_run, "read", pond)
    run = one.hms_run(one())
    ras_model.run_model(run, said.append, PROG, http=object())
    assert [h for k, h in warm if k == "sunny_day"][-2:] == [3, 12] and {h for k, h in warm if k == "sdf_no_breach"} == {12}  # the pond is there before every flood
    assert any("had not settled after 3 hours" in x and "with 12 hours to settle" in x for x in said)
    notes = session.sheet(one.hms_run(one()), "ras") and yaml.safe_load((ras_model.folder(run) / "openeap_run.json").read_text())["notes"]
    assert any("needed more than 3 hours to settle at its first flows, so it had 12." in x for x in notes)
    warm.clear()
    session.edit(one.path, one.hms_run(one()), "ras", {"warmup_hr": 2})  # the user's own number stays
    ras_model.run_model(one.hms_run(one()), said.append, PROG, http=object())
    assert {h for k, h in warm if k == "sunny_day"} == {2}


def test_a_storm_run_goes_on_while_the_water_still_rises_anywhere(monkeypatch):
    """In South Carolina the side streams' flood had passed the lower end of the river after 10 hours. What a closed railroad had held back was still on its way there when the run stopped after 21, and
    rose by 4.5 ft in the last two hours twelve miles down. In Iowa the storm without a failure was still filling the valley behind a closed railroad when the 2D run stopped after 9 hours, the time
    that the breach needs."""
    now, asked = {}, []
    monkeypatch.setattr(ras_read, "still_rising", lambda r, river, few: asked.append(few) or 50 * now["rises"])
    monkeypatch.setattr(ras_read, "near_its_peak", lambda r: now["peaks"])
    for sid, one_d, hours, rises, peaks, on in (("sdf", True, 21, False, False, False), ("sdf", True, 21, True, False, True), ("sdf_no_breach", True, 21, True, False, True), ("sdf", True, 21, False, True, True),
                                                ("sdf", False, 21, True, True, False), ("sdf_no_breach", False, 9, True, False, True), ("sdf_no_breach", False, 9, False, True, False), ("sunny_day", False, 21, True, False, True), ("sunny_day", True, 21, False, True, False), ("sdf", True, 999, True, True, False)):
        now.update(rises=rises, peaks=peaks)
        pl = SimpleNamespace(sid=sid, one=SimpleNamespace() if one_d else None, hours=float(hours), pool_inflow=(5, np.ones(3)), side_inflows={})
        assert ras_model.goes_on(pl, None) is on, (sid, one_d, hours, rises, peaks)
        assert asked == [] or asked.pop() == (0 if one_d else 3)  # in 1D a pond can be as short as one cross section


def test_a_storm_whose_flood_is_not_through_yet_goes_on_for_longer(one, fake, monkeypatch):  # noqa: F811
    """At a dam on the plain of the Great Miami River the intact dam's flood still rose at the lower end when its run stopped."""
    t = np.linspace(0, 12, 145)
    at_the_end = lambda q, above=1.1, dam=12000.0: ras_read.near_its_peak(SimpleNamespace(face_flow=np.column_stack([np.zeros(145), above * q, q]), dam_flow=np.full(145, dam)))  # noqa: E731
    assert at_the_end(2500 + 1000 * t / 12) and not at_the_end(2500 + 1000 * np.exp(-(((t - 10) / 1.5) ** 2)))
    assert not at_the_end(2500 + 100 * t / 12)  # a rise that is nothing beside the flood at the dam
    assert not at_the_end(2500 + 1000 * t / 12, above=0.95)  # no more comes: what a closed road lets through is as large as it will get

    run = one.hms_run(one())
    first = session.sheet(run, "ras").values()["sdf_hours"]
    monkeypatch.setattr(ras_read, "near_its_peak", lambda pl: pl.sid == "sdf_no_breach" and pl.t_hr[-1] < 1.5 * first)
    said = []
    meta = ras_model.run_model(run, said.append, PROG, http=object())
    hours = {p.sid: p.hours for p in fake["plans"]}
    assert hours["sdf_no_breach"] == hours["sdf"] == 2 * first and sum(f"again for {2 * first:g} hours" in x for x in said) == 1  # the breach comes with the same storm
    assert f"The design flood run with the dam intact was made {2 * first:g} hours long, so that the flood gets through." in meta["notes"]
    intact = next(p for p in fake["plans"] if p.sid == "sdf_no_breach")
    dt, q = intact.pool_inflow
    assert len(q) * dt / 60 >= 2 * first and q[int(first * 60 / dt) + 1:].min() < q[int(first * 60 / dt)]  # the storm's own flow goes on, it is not held
    session.edit(one.path, run, "ras", {"sdf_hours": first + 1})  # a length the engineer chose is kept
    said.clear()
    ras_model.run_model(one.hms_run(one()), said.append, PROG, http=object())
    assert not any("again for" in x for x in said)


def test_without_the_time_to_settle_the_first_minutes_do_not_count(one, fake):  # noqa: F811
    session.edit(one.path, one.hms_run(one()), "ras", {"warmup_hr": 0})
    run = one.hms_run(one())
    b, plans, prj, _ = ras_model.write_model(run, http=object())
    sdf = next(k for k, p in enumerate(plans, 1) if p.sid == "sdf")
    assert "UNET DtIC= 0 " in prj.with_suffix(f".p{sdf:02d}").read_text()
    r = ras1d_run.compute(PROG, prj, sdf, plans[sdf - 1], b, [("fv", 4.0)], 1, print)
    raw = ras1d_run.read(ras_run.compute(PROG, prj, sdf, 1, print), "sdf", b.scene, None)
    k = int(np.searchsorted(r.t_hr, r.t_hr[0] + 0.25))
    assert np.array_equal(r.face_flow[k:], raw.face_flow[k:]) and np.array_equal(r.top, raw.top) and (r.face_flow[:k] == r.face_flow[k]).all()
    # HEC-RAS's first guess of the water, gone after a few minutes, is not the flood
    top, when = raw.top[5], raw.top_hr[5]
    raw.face_flow[:2, 5], raw.wse[:2, 5], raw.top[5], raw.top_hr[5] = 1e6, top + 9.0, top + 9.0, raw.t_hr[0]
    ras1d_run.skip_start(raw)
    assert raw.face_flow[:, 5].max() < 1e6 and raw.top[5] == pytest.approx(top) and raw.top_hr[5] == pytest.approx(when)


def side_valley(g, a, c, floor, wide=160.0, long=1500.0):
    """Cut a side valley into the terrain, from the river to past the left ends of two sections. Returns (its mouth, its direction, the river's)."""
    out = (a.line[0] - a.line[-1]) / np.hypot(*(a.line[0] - a.line[-1]))
    middle, along = (a.line[0] + c.line[0]) / 2, (c.line[0] - a.line[0]) / np.hypot(*(c.line[0] - a.line[0]))
    for t in np.arange(-np.hypot(*(a.at - a.line[0])), long, 5.0):
        for w in np.arange(-wide / 2, wide / 2 + 1, 5.0):
            p = middle + t * out + w * along
            r_, c_ = int((g.y1 - p[1]) / g.step), int((p[0] - g.x0) / g.step)
            g.z[r_, c_] = min(g.z[r_, c_], floor)
    return middle, out, along


def test_a_side_valley_is_storage_beside_the_nearest_sections(one):
    run = one.hms_run(one())
    b = ras1d.build(run, session.sheet(run, "ras"), http=object())
    v = b.scene.valley
    top = np.array([x.low + 14.0 for x in v])
    side_valley(b.ground, v[6], v[7], top[6] - 5.0)
    assert ras1d._side_storage(v, top, b.ground, np.array([x.low for x in v])) > 4.0
    have = [i for i, x in enumerate(v) if x.side is not None and x.side[-1, 0] > 50]
    assert {6, 7} <= set(have) and all(abs(v[i].s - (v[6].s + v[7].s) / 2) < 1000 for i in have)
    stored = 0.0  # at 5 ft over its floor: the valley's 160 by 1,500 ft
    for i in have:
        w, z = v[i].side.T
        long = (v[i - 1].lengths[2] + v[i].lengths[2]) / 2
        stored += np.trapezoid(np.clip(top[6] - z, 0, None), w) * long
    assert stored == pytest.approx(160 * 1500 * 5.0, rel=0.25)
    text = ras1d_files._section(v[have[0]], b.scene, "now")
    n = int(text[text.index(next(x for x in text if x.startswith("#Sta/Elev")))].split("=")[1])
    assert n == len(v[have[0]].sta) + len(v[have[0]].side) + 2 <= 500 and any(x.startswith("#XS Ineff=") for x in text)
    assert not any("USF" in x for x in text)
    v[have[0]].loss = (0.5, 0.3)  # at a road bank
    text = ras1d_files._section(v[have[0]], b.scene, "now")
    assert text[text.index("Exp/Cntr=0.3,0.1") - 1] == "Exp/Cntr(USF)=0.5,0.3"


def test_the_water_on_a_wide_plain_comes_from_a_stretch_of_the_river_not_from_one_section():
    """At a dam in Indiana the last section of the 1D model stood for 335 acres of a plain. That made it 21 miles wide, and the solution swung."""
    # the river runs south for 3,000 ft and turns east; the plain lies outside the bend, all of it nearest to the section at the corner
    def at(s, a, b):
        x = section(s, 100.0 - 0.001 * s, 300.0)
        x.line, x.mid = np.array([a, b], float), 300.0
        return x

    v = [at(500.0 * k, (-300, -500 * k), (300, -500 * k)) for k in range(6)] + [at(3000.0, (-212, -3212), (212, -2788))] + [at(3000.0 + 500 * k, (500 * k, -3300), (500 * k, -2700)) for k in range(1, 7)]
    for a, c in zip(v, v[1:]):
        a.lengths = (c.s - a.s,) * 3
    X, Y = np.meshgrid(np.arange(-4000, 4000, 20.0) + 10, np.arange(1000, -8000, -20.0) - 10)
    plain = (X < -150) & (Y < -3150) & (np.hypot(X + 212, Y + 3212) < 3000)
    river = shapely.contains_xy(shapely.unary_union([ras1d.between(a, b) for a, b in zip(v, v[1:])]), X, Y)
    gr = ground.Ground(np.where(plain, 100.0, np.where(river, 94.0, 130.0)), -4000.0, 1000.0, 20.0, 26918)
    top, low = np.array([x.low + 10.0 for x in v]), np.array([x.low for x in v])

    def stored(roads=(), past=None):
        for x in v:
            x.side = None
        acres = ras1d._side_storage(v, top, gr, low, past, roads)
        w = np.array([0.0 if x.side is None else x.side[-1, 0] for x in v])
        long = np.array([((v[i - 1].lengths[2] if i else 0.0) + x.lengths[2]) / 2 for i, x in enumerate(v)])
        return acres, w, float((w * long).sum()) / 43560.0

    acres, w, held = stored()
    assert acres == pytest.approx(np.pi / 4 * 3000**2 / 43560, rel=0.06) and held == pytest.approx(acres, rel=0.01)
    assert w.max() < 3000 and w[6] > 0.9 * w.max() and (w > 500).sum() >= 9  # all at the corner it would be 14,000 ft
    assert min(np.diff(x.side[:, 0]).min() for x in v if x.side is not None) > 0.3  # HEC-RAS refuses two points at one place
    v[8].bank = True  # an open road: the water beside it stands as high as above it or below it, not as in the opening
    acres, there, held = stored()
    assert held == pytest.approx(acres, rel=0.01) and there[8] == 0 and there[7] > 1.2 * w[7]
    v[8].bank = False
    acres, w, held = stored(roads=[2750.0])  # no water comes from above a road
    assert held == pytest.approx(acres, rel=0.01) and (w[:6] == 0).all() and w[6:].min() > 150
    assert stored(past=shapely.box(-4000, -8000, 4000, -4000))[0] < 0.55 * acres  # nor any that lies past the end of the model

    # below the road two sections stand close together, and HEC-RAS counts the first of them for a few feet of the river
    pair, whole = at(3022.0, (-196, -3228), (228, -2804)), (list(v), top, low)
    pair.behind, pair.lengths, v[5].lengths, v[6].lengths = True, (478.0,) * 3, (34.0,) * 3, (22.0,) * 3
    v.insert(7, pair)
    top, low = np.insert(top, 7, pair.low + 10.0), np.insert(low, 7, pair.low)
    acres, w, held = stored(roads=[2750.0])
    assert held == pytest.approx(acres, rel=0.02) and w[6] == pytest.approx(w[7], rel=0.02) and 0 < w[6] < 3 * w[8], w
    v[:], top, low = whole
    v[5].lengths = v[6].lengths = (500.0,) * 3

    # where the terrain ends on that plain, OpenEAP gets more of it
    assert ras1d.past_the_terrain(v, top, gr).is_empty
    short = ground.Ground(gr.z[:, 100:], -2000.0, 1000.0, 20.0, 26918)
    more = ras1d.past_the_terrain(v, top, short)
    rest = shapely.Point(-212, -3212).buffer(3000).intersection(shapely.box(-4000, -8000, -2000, -3150))  # the part of the plain that is missing
    assert more.intersection(rest).area > 0.99 * rest.area and more.bounds[0] > -300 - ras1d.SIDE_FT and more.bounds[2] < 1500
    assert ras1d.past_the_terrain(v, top, short, shapely.box(-8000, -9000, 4000, -3150)).is_empty  # past the end of the model none is needed


def straight(low, half=300.0, apart=500.0):
    """Sections across a river that runs south, `half` feet to both sides of it, with these streambeds."""
    v = [section(apart * k, float(z), half) for k, z in enumerate(low)]
    for k, x in enumerate(v):
        x.line, x.lengths, x.mid = np.array([(-half, -apart * k), (half, -apart * k)]), (apart,) * 3, half
    return v


def terrain(z_of, x=(-7000, 3000), y=(3000, -6000), step=20.0):
    X, Y = np.meshgrid(np.arange(*x, step) + step / 2, np.arange(y[0], y[1], -step) - step / 2)
    return ground.Ground(z_of(X, Y).astype("float32"), float(x[0]), float(y[0]), step, 26918)


def inside(shape, *points):
    return [bool(shape.covers(shapely.Point(p))) for p in points]


def high(sides, *points):
    """How high the water stands at places in the side valleys."""
    return sides.at(sides.high, np.array(points, float))


def lasting(top, hours=1e4):
    """A flood that stands this high at each section for so long."""
    t, up = np.linspace(0.0, hours, 9), np.r_[0.0, np.ones(7), 0.0][:, None]
    return SimpleNamespace(top=top, t_hr=t, wse=top - 30.0 * (1 - up), face_flow=1e6 * up * np.ones(len(top)))


def test_a_valley_that_meets_the_stream_at_the_foot_of_the_dam_fills_beside_the_dam():
    """In Ohio such a valley was cut off in a straight line along the first cross section, 17 ft deep in the breach flood."""
    v = straight(100.0 - 0.001 * np.arange(7) * 500)
    top, dam = np.array([x.low + 10.0 for x in v]), np.array([(-250.0, 150.0), (0.0, 150.0), (250.0, 150.0)])
    out = np.array([-1.0, 0.6]) / np.hypot(1.0, 0.6)  # the valley runs up beside the reservoir

    def z(X, Y):
        along, off = (X + 200) * out[0] + (Y - 0) * out[1], np.abs((X + 200) * out[1] - (Y - 0) * out[0])
        side = np.where((along > 0) & (off < 120), 104.0 + 0.004 * np.clip(along, 0, None), 130.0)
        river = np.where((np.abs(X) < 300) & (Y < 150), 100.0, 130.0)
        pool = np.where((np.abs(X) < 200) & (Y > 180), 90.0, 130.0)  # an empty reservoir, lower than the flood
        return np.minimum(np.minimum(side, river), pool)

    gr, far = terrain(z), np.array([-200.0, 0.0]) + 1300 * out
    s = ras1d.side_valleys(v, top, gr, None, dam)
    assert inside(s.ground, far, (0, 600)) == [True, False]
    assert high(s, far) == pytest.approx(top[0], abs=0.05) and s.at(s.cell, far[None])[0] == 0
    assert inside(s.ground, np.array([-200.0, 0.0]) + 1700 * out) == [False]  # the ground rises above the water there
    alone = terrain(lambda X, Y: np.where((np.abs(X) < 200) & (Y < 150), 100.0, 130.0))
    assert ras1d.side_valleys(v, top, alone, None, dam).ground.is_empty
    assert inside(ras1d.side_valleys(v, top, alone, None, dam, foot=True).ground, (0, 75), (0, 170)) == [True, False]  # drawn as far as the dam
    b = SimpleNamespace(scene=SimpleNamespace(valley=v, dam_line=dam, past=None), ground=gr)
    acres = ras1d._side_storage(v, top, gr, np.array([x.low for x in v]), None, (), dam)
    assert acres == pytest.approx(1500 * 240 / 43560, rel=0.25) and v[0].side is not None  # and the model has room for that water
    assert ras1d.Water.of(b, lasting(top, 2.0)).stays.flood == pytest.approx(1e6 * 7200 * 7 / 8, rel=0.1)


def test_a_valley_behind_a_ridge_takes_its_water_from_where_it_joins_the_river():
    """The nearest cross section stands on the other side of the ridge, where the river is higher."""
    v = straight(100.0 - 0.005 * np.arange(10) * 500)
    top = np.array([x.low + 10.0 for x in v])

    def z(X, Y):  # beside the river from 1,000 to 4,300 ft down, open to it only at its lower end
        side = np.where((X > -900) & (X < -600) & (Y < -1000) & (Y > -4300), 80.0 + 0.005 * (Y + 4000), 130.0)
        mouth = np.where((X > -900) & (X < -300) & (Y < -4000) & (Y > -4300), 80.0, 130.0)
        return np.minimum(np.minimum(side, mouth), np.where(np.abs(X) < 300, 100.0 + 0.005 * Y, 130.0))

    s = ras1d.side_valleys(v, top, terrain(z))
    assert inside(s.ground, (-750, -3500), (-750, -2600), (-750, -1500)) == [True, True, False]  # the river at the mouth is at 89 ft, and the floor at the last place at 92.5
    assert high(s, (-750, -3000)) == pytest.approx(90.0, abs=1.1)  # beside the ridge it is at 95


def test_a_valley_behind_a_low_ridge_is_not_filled_at_once():
    """At a dam in Kansas the flood stood a foot or two over such a ridge. The 1D model filled the whole valley behind it to the river's level, and the flood came out 25% smaller than in 2D."""
    v = straight(100.0 - 0.005 * np.arange(10) * 500)
    top = np.array([x.low + 10.0 for x in v])

    def z(X, Y, ridge=1.0):
        river = 100.0 + 0.005 * Y
        side = np.where((X > -900) & (X < -600) & (Y < -1000) & (Y > -4300), 80.0 + 0.005 * (Y + 4000), 130.0)  # 15 ft lower than the river's water
        mouth = np.where((X > -900) & (X < -300) & (Y < -4000) & (Y > -4300), 80.0, 130.0)
        over = np.where((X >= -600) & (X <= -300) & (Y < -1000) & (Y > -4300), river + 10.0 - ridge, 130.0)
        return np.minimum.reduce([side, mouth, over, np.where(np.abs(X) < 300, river, 130.0)])

    def level(gr, *y):
        return high(ras1d.side_valleys(v, top, gr), *((-750, q) for q in y))

    assert level(terrain(z), -1500, -2000) == pytest.approx([92.5 + 1.0, 90.0 + 1.0], abs=0.25)  # a foot deep, as over the ridge; the river beside it is at 102.5 and 100 ft
    assert level(terrain(z), -3000, -3600) == pytest.approx([89.3, 89.3], abs=0.9)  # as high as the river at the mouth, at 90 ft at its upper end and at 88.5 ft at the lower one
    assert level(terrain(lambda X, Y: z(X, Y, ridge=9.0)), -1500, -3000) == pytest.approx([101.5, 94.0], abs=0.3)  # hardly a ridge
    acres = [ras1d._side_storage(v, top, terrain(lambda X, Y, r=r: z(X, Y, ridge=r)), np.array([x.low for x in v])) and sum(
        np.trapezoid(np.clip(t - x.side[:, 1], 0, None), x.side[:, 0]) * x.lengths[1] for x, t in zip(v, top) if x.side is not None) / 43560 for r in (1.0, 9.0)]
    assert acres[0] < 0.55 * acres[1], acres
    # the longer the flood lasts the more of it gets over the ridge, into the strips of the model and on the map
    sc = SimpleNamespace(valley=v, dam_line=np.array([(-250.0, 150.0), (250.0, 150.0)]), past=None, river_line=np.array([(0.0, 300.0), (0.0, 200.0), (0.0, 0.0), (0.0, -4500.0)]))
    shut = terrain(lambda X, Y: np.where((X < -300) & (X > -600) & (Y < -4000), 130.0, z(X, Y)))  # without the mouth
    short, long = (lasting(top, hr) for hr in (0.1, 100.0))
    strips = [ras1d._side_storage(v, top, shut, np.array([x.low for x in v]), stays=ras1d.stays_of(pl, v)) for pl in (short, long)]
    drawn = [ras1d_run.Depth1D(pl, shut, sc).sides.ground.area / 43560 for pl in (short, long)]
    assert strips[0] < 0.6 * strips[1] and drawn[0] < 0.6 * drawn[1], (strips, drawn)


def test_the_strip_of_a_hollow_holds_the_water_that_stands_over_the_ridge():
    v = straight(np.full(10, 100.0))
    top = np.full(10, 110.0)
    beside = lambda X, Y: np.where((Y < -1500) & (Y > -3000), np.where(X > -600, 107.0, 100.0 + 0.005 * (-600 - X)), 130.0)  # noqa: E731  # a ridge 3 ft under the water, and behind it ground that rises out of it 2,000 ft away
    ras1d._side_storage(v, top, terrain(lambda X, Y: np.where(np.abs(X) < 300, 100.0, np.where(X > 0, 130.0, beside(X, Y)))), np.array([x.low for x in v]))
    holds = sum(np.trapezoid(np.clip(110.0 - x.side[:, 1], 0, None), x.side[:, 0]) * x.lengths[1] for x in v if x.side is not None)
    assert holds == pytest.approx((300 * 3 + 1400 * 3 + 600 * 1.5) * 1500, rel=0.05)


def test_a_low_pocket_beside_a_steep_stream_is_not_left_dry():
    """Lower than the streambed beside it, but joined to the flood further down. In Vermont such a pocket stood dry in the middle of the flood, 20 ft under it."""
    low = np.array([140.0, 130.0, 120.0, 110.0, 100.0, 99.0, 98.0, 97.0])
    v = straight(low)
    top = np.maximum(low + 8.0, 112.0)  # the flood stands level behind a road further down

    def z(X, Y):
        pocket = np.where((X > -900) & (X <= -300) & (Y < -900) & (Y > -2600), 103.0, 160.0)
        pit = np.where((X > -700) & (X < -600) & (Y < -1000) & (Y > -1100), 95.0, 160.0)  # nothing leads out of it
        away = np.where((X <= -300) & (Y < -400) & (Y > -500), 125.0, 160.0)  # a valley of its own that falls away from the river
        away = np.minimum(away, np.where((X < -1200) & (Y < -400) & (Y > -3000), 60.0, 160.0))
        return np.minimum.reduce([pocket, pit, away, np.where(np.abs(X) < 300, np.interp(-Y, 500.0 * np.arange(8), low), 160.0)])

    s = ras1d.side_valleys(v, top, terrain(z))
    assert inside(s.ground, (-600, -1000), (-600, -2300), (-650, -1050)) == [True, True, True]
    assert high(s, (-600, -950), (-650, -1050)) == pytest.approx(115.0, abs=1.0)  # the river beside it falls from 130 to 112 ft, and as much runs back into it as comes in further up
    assert high(s, (-2000, -1500)) == pytest.approx(60.0 + 8.0, abs=0.5)  # what runs away there is no deeper than the river that it comes from


def test_a_creek_narrower_than_the_pixels_of_the_ground_still_fills_the_valley_beside_it():
    low = 100.0 - np.arange(8)
    v = straight(low)
    s = ras1d.side_valleys(v, low + 10.0, terrain(lambda X, Y: np.where((X < 0) & (X > -2500) & (Y < -1200) & (Y > -1400), 99.0, 160.0)))  # none of the creek itself is in the terrain
    assert high(s, (-1500, -1300), (-2400, -1300)) == pytest.approx(107.5, abs=0.3)


def test_a_quarry_beside_the_river_fills_but_a_hillside_that_falls_away_does_not():
    """Both are lower than the streambed at every cross section near them. In New Hampshire a hillside was drawn 134 ft under water."""
    # the river stands 2 ft over the ridge between it and the hillside
    low = 200.0 - 0.02 * np.arange(8) * 500
    v = straight(low)
    top = low + 8.0

    def z(X, Y):
        river = np.where(np.abs(X) < 300, 200.0 + 0.02 * Y, 230.0)
        quarry = np.where((X > 200) & (X < 900) & (Y < -1000) & (Y > -1700), 60.0, 230.0)
        hill = np.where((X < -300) & (Y < -300) & (Y > -3200), 206.0 + 0.02 * Y - 0.05 * np.clip(-360 - X, 0, None), 230.0)
        return np.minimum.reduce([river, quarry, hill])

    s = ras1d.side_valleys(v, top, terrain(z))
    assert inside(s.ground, (600, -1350), (850, -1650)) == [True, True] and high(s, (600, -1350)) == pytest.approx(208 - 27, abs=2)  # the river stands at 188 ft where it runs in and at 174 ft where it runs out
    hill = lambda x, y: 206.0 + 0.02 * y - 0.05 * (-360 - x)  # noqa: E731
    assert high(s, (-1000, -1500), (-3000, -1500)) == pytest.approx([hill(-1000, -1500) + 2.4, hill(-3000, -1500) + 2.4], abs=0.5)  # 2 to 3 ft deep down the whole hillside, not as high as the river
    # and only as far as the water goes that gets over the ridge
    gone = [ras1d.side_valleys(v, top, terrain(z), stays=ras1d.stays_of(lasting(top, hr), v)).ground.intersection(shapely.box(-9000, -3200, -300, -300)).area for hr in (0.2, 2.0, 200.0)]
    assert 0.02 * gone[2] < gone[0] < 0.3 * gone[2] and gone[0] < 0.5 * gone[1] < gone[2]


def test_behind_a_bank_inside_the_sections_the_map_shows_the_water_that_comes_through_its_gap():
    """HEC-RAS has one level across the whole valley. Beside the sections the water behind the bank stood lower, so the map ended in a straight line where the sections end."""
    v = straight(100.0 - 0.005 * np.arange(10) * 500)
    top = np.array([x.low + 10.0 for x in v])

    def z(X, Y):
        bed = 100.0 + 0.005 * Y
        bank = (X > 100) & (X < 160) & ((Y > -3500) | (Y < -3600))
        return np.where((X > -300) & (X < 1500) & (Y > -4500), np.where(bank, bed + 20.0, bed), 130.0)

    gr, sc = terrain(z), SimpleNamespace(valley=v, dam_line=np.array([(-250.0, 150.0), (250.0, 150.0)]), past=None, river_line=np.array([(0.0, 300.0), (0.0, 200.0), (0.0, 0.0), (0.0, -4500.0)]))
    d = ras1d_run.Depth1D(lasting(top), gr, sc)
    gap = 110.0 - 0.005 * 3550
    river, behind, beside = (d.surface(np.array([(x, -2500.0), (x, -3000.0), (x, -4200.0)])) for x in (0.0, 250.0, 600.0))
    assert river == pytest.approx([97.5, 95.0, 89.0], abs=0.1)
    assert behind == pytest.approx([gap, gap, 89.0], abs=0.3) and beside == pytest.approx(behind, abs=0.3)
    dry = d.surface(np.array([(250.0, -1000.0), (600.0, -1000.0)]))  # the ground lies above the water at the gap
    assert not (dry > gr.at(np.array([(250.0, -1000.0), (600.0, -1000.0)]))).any()
    # without a bank the levels are those of HEC-RAS
    flat = ras1d_run.Depth1D(lasting(top), terrain(lambda X, Y: np.where((X > 100) & (X < 160), 100.0 + 0.005 * Y, z(X, Y))), sc)
    assert flat.sides.banks is None and flat.surface(np.array([(250.0, -1000.0)])) == pytest.approx([105.0], abs=0.1)


def test_behind_a_low_bank_the_flood_stands_as_high_as_in_the_river():
    """With the flood deep over such a bank the maps in 1D still filled the plain behind it like a pond, at one level. In HEC-RAS's 2D floods of 55 dams the river and the plain are one there."""
    v = straight(100.0 - 0.001 * np.arange(13) * 500, half=1500.0)
    look = lasting(np.array([x.low + 10.0 for x in v]))
    sc = SimpleNamespace(valley=v, dam_line=np.array([(-1600.0, 150.0), (1600.0, 150.0)]), past=None, river_line=np.array([(0.0, 300.0), (0.0, 200.0), (0.0, 0.0), (0.0, -6000.0)]))

    def lower(bank, *y, x=-1000.0):
        """How much lower than the river the water stands on the plain, which lies 3 ft lower than the riverbed, behind a bank of this height. The plain rises to the west from -1,100 ft on."""
        def z(X, Y):
            ground = np.where(X < -300, 97.0 + 0.05 * np.clip(-1100 - X, 0, None), 100.0) + 0.001 * Y
            return np.where((np.abs(X) > 1500) | (Y > 100), 130.0, np.where(np.abs(X + 250) < 50, 100.0 + 0.001 * Y + bank, ground))

        d, p = ras1d_run.Depth1D(look, terrain(z, x=(-2500, 2500), y=(500, -7000)), sc), np.array([(x, q) for q in y])
        return 110.0 + 0.001 * p[:, 1] - d.surface(p)

    assert lower(1.0, -500, -1500, -3000, -5500) == pytest.approx([0.6, 0.0, 0.0, 0.0], abs=0.15)  # 9 ft of water over the bank. A pond would stand 2.1 and 1.1 ft lower than the river at the first two
    assert lower(9.7, -500, -1500, -3000, -5500) == pytest.approx([3.2, 2.05, 0.6, 0.0], abs=0.15)  # inches over the bank: nearly a pond, 3.5, 2.5 and 1.0 ft lower
    assert lower(1.0, -500, -1500, x=-1290.0) == pytest.approx([0.6, 0.0], abs=0.15)  # as high at the edge of the plain, whose ground rises over the bank there
    assert lower(1.0, -500, -1500, x=-1330.0) == pytest.approx([1.1, 0.0], abs=0.15) and lower(9.7, -500, x=-1330.0) == np.inf  # and a little further up, where a pond would leave the ground dry


def test_where_a_drawn_flood_goes_on_past_the_model_it_is_found():
    v = straight(100.0 - 0.001 * np.arange(9) * 500)
    top = np.array([x.low + 10.0 for x in v])

    def z(long, floor=100.0):  # a side valley of this length across the river from 1,900 to 2,300 ft down
        return lambda X, Y: np.minimum(np.where((X < 0) & (X > -300 - long) & (Y < -1900) & (Y > -2300), floor, 130.0), np.where(np.abs(X) < 300, 100.0 + 0.001 * Y, 130.0))

    def look(gr):
        sc = SimpleNamespace(valley=v, dam_line=np.array([(-250.0, 150.0), (250.0, 150.0)]), past=None, river_line=np.array([(0.0, 300.0), (0.0, 200.0), (0.0, 0.0), (0.0, -4000.0)]))
        x = object.__new__(ras1d_run.Places1D)
        x.pl, x.s, x.sea, x.depth = lasting(top), np.array([q.s for q in v]), shapely.Polygon(), ras1d_run.Depth1D(lasting(top), gr, sc)
        return x, ras_read.goes_on(x.depth, x.depth.limit(), x.ends())

    x, (cut,) = look(terrain(z(6500.0)))
    line, wet, level = cut
    assert 250 < np.hypot(*np.diff(line, axis=0).T).sum() < 480 and np.abs(line.mean(axis=0) - (-300 - ras1d.SIDE_FT, -2100)).max() < 60
    assert level.mean() == pytest.approx(108.0, abs=0.3) and (x.depth.cell(wet) == 4).all()
    assert look(terrain(z(3000.0)))[1] == []  # the ground ends it there
    cut, = look(terrain(z(6500.0), x=(-2000, 3000)))[1]  # and here the terrain
    assert cut[0][:, 0].max() < -1900


def test_beside_the_last_section_the_flood_goes_on_past_the_models_end():
    """In Michigan a creek comes out on the plain of the Kalamazoo River, and the model ends there. The map drew the edges of its flood on that plain as shores, dead straight over half a mile, because the outline is cut at the model's end on
    purpose. But the line on the map for that end is the last cross section, and these edges lay beside it."""
    v = straight(100.0 - 0.001 * np.arange(9) * 500)
    v[8].line = np.array([(-300.0, -4000.0), (0.0, -4200.0), (300.0, -4000.0)])  # with a bend, as they stand in a wide valley
    gr = terrain(lambda X, Y: np.where((Y < -3500) & (np.abs(X) < 1500), 94.0, np.where(np.abs(X) < 300, 100.0 + 0.001 * Y, 130.0)))
    past = shapely.box(-9000, -9000, 9000, -4000).difference(shapely.Polygon(v[8].line))
    for beyond in (None, past):
        sc = SimpleNamespace(valley=v, dam_line=np.array([(-250.0, 150.0), (250.0, 150.0)]), past=beyond, river_line=np.array([(0.0, 300.0), (0.0, 200.0), (0.0, 0.0), (0.0, -4200.0)]))
        x = object.__new__(ras1d_run.Places1D)
        x.pl, x.s, x.sea = lasting(np.array([q.low + 10.0 for q in v])), np.array([q.s for q in v]), shapely.Polygon()
        x.depth = ras1d_run.Depth1D(x.pl, gr, sc)
        assert x.depth.limit().bounds[0] < -1400 and x.depth.limit().bounds[2] > 1400
        ends = sorted((line for line, _, _ in ras_read.goes_on(x.depth, x.depth.limit(), x.ends())), key=lambda q: q[:, 0].mean())
        assert len(ends) == 2 and all(900 < np.hypot(*np.diff(q, axis=0).T).sum() < 1300 for q in ends)  # one on each side of the last section, and none along it
        assert ends[0][:, 0].max() < -300 < 300 < ends[1][:, 0].min() and all(np.abs(q[:, 1] + 4000).max() < 60 for q in ends)


@pytest.mark.parametrize("off", [0.0, 5.0, 9.0, 13.0, 17.0])  # where the ends of the sections lie in the pixels beside them, which are 20 ft wide and begin at the end that stands furthest out
def test_no_place_beside_the_ends_of_the_sections_falls_out_of_the_flood(off):
    """In Kentucky a bridge stood 43 ft from the stream, 2 ft past the straight line between the ends of two cross sections. The map had it under water, and the plan said "not reached": the grid of the sections' ground ended before it,
    and that of the water beside them began behind it."""
    v = straight(100.0 - 0.001 * np.arange(9) * 500)
    v[8].line = v[8].line - [[off, 0.0], [0.0, 0.0]]
    top = np.array([x.low + 10.0 for x in v])
    gr = terrain(lambda X, Y: np.minimum(np.where((X < 0) & (X > -1500) & (Y < -1900) & (Y > -2300), 100.0, 130.0), np.where(np.abs(X) < 300, 100.0 + 0.001 * Y, 130.0)))
    sc = SimpleNamespace(valley=v, dam_line=np.array([(-250.0, 150.0), (250.0, 150.0)]), past=None, river_line=np.array([(0.0, 300.0), (0.0, 200.0), (0.0, 0.0), (0.0, -4000.0)]))
    d = ras1d_run.Depth1D(lasting(top), gr, sc)
    at = np.array([(x, y) for x in np.arange(-340.0, -280.0, 1.0) for y in (-1950.0, -2100.0, -2250.0)])
    assert (d.cell(at) == 4).all() and (d.at(at) > 7.5).all()  # 8 ft over the side valley, 10 over the river's
    assert d.limit().covers(shapely.multipoints(at)) and d.area.covers(shapely.multipoints(at))
    x0, y0, x1, y1 = d.limit().bounds
    drawn = np.random.default_rng(3).uniform((x0, y0), (x1, y1), (40000, 2))
    drawn = drawn[shapely.contains_xy(d.limit(), *drawn.T)]
    assert len(drawn) > 5000 and (d.cell(drawn) >= 0).all()  # also where the drawn line rounds a corner
    away = np.array([(-340.0, -1500.0), (-340.0, -2700.0), (320.0, -2100.0)])  # beside the flood, where no water gets to
    assert (d.cell(away) == -1).all()


def test_sections_stand_closer_where_the_streambed_drops():
    """A dam's stream in Indiana falls 5 ft over the bank of the Great Miami River. With one section 200 ft above that place and one 300 ft below it the flow between them swung."""
    X, Y = np.meshgrid(np.arange(-1000, 1000, 10.0) + 5, np.arange(0, -9000, -10.0) - 5)
    z = 100 + 0.001 * Y + np.clip(np.abs(X) - 300, 0, None) * 0.3 - 5.0 * np.clip((-Y - 5000) / 75, 0, 1)
    z = np.where(np.abs(Y + 2500) < 20, 112.0, z)  # a bank across the stream is no drop
    river = np.column_stack((np.zeros(86), np.arange(0, -8501, -100.0)))
    secs = [{"station_ft": s, "left_ft": 320.0, "right_ft": 320.0, "depth_ft": 12.0} for s in range(0, 9000, 1000)]
    v = ras1d.Valley(river, river, secs, ground.Ground(z.astype("float32"), -1000.0, 0.0, 10.0, 26918), 0.3, 500.0)
    own = ras1d.closer(v, 100.0, 8400.0, 500.0, 100.0)
    assert own(5040.0) == pytest.approx(100, abs=5) and own(2500.0) == own(7500.0) == 500 and own(4500.0) == pytest.approx(own(5575.0), abs=40) and 150 < own(4500.0) < 300
    at = ras1d.places(8400.0, 100.0, 500.0, [], [], closer=own)
    near = at[(at > 4800) & (at < 5300)]
    assert len(near) >= 4 and np.diff(near).max() <= 130 and np.diff(at[at < 3500]).max() == 500 and len(at) - len(ras1d.places(8400.0, 100.0, 500.0, [], [])) <= 8
    w = np.diff(at[1:-1])
    assert (w[1:] / w[:-1]).max() < 1.3 and (w[1:] / w[:-1]).min() > 0.6
    here = ras1d.closer(v, 100.0, 8400.0, 500.0, 100.0, [(1500.0, 2500.0)])  # where the flow of a run swung
    assert here(1500.0) == here(2500.0) == 100 and 150 < here(2800.0) < 200 and here(5040.0) == own(5040.0)
    assert ras1d.closer(v, 100.0, 8400.0, 500.0, 5000.0)(5040.0) == 500 and ras1d.closer(v, 100.0, 8400.0, 60.0, 100.0)(5040.0) == 60  # as the user wants it


def test_no_section_stands_on_what_covers_the_stream():
    """In Coatesville, Pennsylvania, a section stood on a mill yard that covers the creek, 6 ft over its bed, and the water stood 2.5 ft too high there. No list of roads has that yard."""
    from openeap.hec import ground

    X, Y = np.meshgrid(np.arange(-1000, 1000, 10.0) + 5, np.arange(0, -9000, -10.0) - 5)
    floor = 100 + 0.001 * Y + np.clip(np.abs(X) - 300, 0, None) * 0.3 - 5.0 * np.clip((-Y - 6500) / 75, 0, 1)  # with a drop at 6,500 ft, which is no cover
    z = floor - 5.0 * (np.abs(X) < 25)
    for at, half in ((3000, 30), (4700, 175), (7600, 600), (8380, 60)):
        z = np.where(np.abs(Y + at) < half, np.maximum(z, floor + 1.0), z)
    river = np.column_stack((np.zeros(86), np.arange(0, -8501, -100.0)))
    secs = [{"station_ft": s, "left_ft": 320.0, "right_ft": 320.0, "depth_ft": 12.0} for s in range(0, 9000, 1000)]
    v = ras1d.Valley(river, river, secs, ground.Ground(z.astype("float32"), -1000.0, 0.0, 10.0, 26918), 0.3, 500.0)
    at = np.array([100.0, 1000.0, 2000.0, 3010.0, 3700.0, 4100.0, 4600.0, 5100.0, 5800.0, 6500.0, 6600.0, 7300.0, 7600.0, 7900.0, 8400.0])
    new = ras1d.on_the_bed(v, at)
    moved = {a: b for a, b in zip(at, new) if a != b}
    assert set(moved) == {3010.0, 4600.0} and 30 < abs(moved[3010.0] - 3000) < 100 and moved[4600.0] <= 4525  # a farm road, and a yard 350 ft long. One of 1,200 ft can't be got around, and stays
    assert ras1d.on_the_bed(v, at, stay={3010.0})[3] == 3010.0 and ras1d.on_the_bed(v, at, keep_off=[3080.0])[3] < 2970  # a road that is modeled; a known crossing beside it
    assert 8200 < ras1d.lower_end(v, 100.0, 8400.0) < 8320 and ras1d.lower_end(v, 100.0, 8100.0) == 8100.0


def test_a_road_bank_gets_a_section_along_its_top():
    # a valley running south, 600 ft wide, with a bank 12 ft high across it that runs 30 degrees off square, open for 60 ft at the stream
    from openeap.hec import banks, ground

    X, Y = np.meshgrid(np.arange(-3000, 3000, 5.0) + 2.5, np.arange(0, -8000, -5.0) - 2.5)
    z = 100 + 0.001 * Y + np.clip(np.abs(X) - 300, 0, None) * 0.3 - 4.0 * (np.abs(X) < 20)
    turn = np.radians(30)
    off = (X * np.sin(turn) + (Y + 4000) * np.cos(turn))
    z = np.where((np.abs(off) < 20) & (np.abs(X) > 30), np.maximum(z, 108.0), z)
    g = ground.Ground(z.astype("float32"), -3000.0, 0.0, 5.0, 2248)
    river = np.array([(0.0, y) for y in np.arange(0, -7901, -100.0)])
    secs = [{"station_ft": s, "left_ft": 320.0, "right_ft": 320.0, "depth_ft": 15.0} for s in range(0, 8000, 1000)]
    v = ras1d.Valley(river, river, secs, g, 0.3, 500.0)
    b = banks.find(g, v, 3990.0, 3.0)[0]
    p, a, h = b.line[b.at], b.angle, b.height
    left = np.array([-np.sin(a), np.cos(a)])
    assert h > 6 and np.degrees(np.arccos(abs(left @ [np.cos(turn), -np.sin(turn)]))) < 6
    t, zz, *_ = v.reach(p, a, 3990.0)
    zz = ras1d.along_the_top(v, p, a, t, zz, b.line)
    x = np.abs(p[0] - t * np.sin(a))
    assert zz[(x > 45) & (x < 250)].min() > 107 and zz.min() < 97 and b.gap == pytest.approx(65, abs=15)
    assert banks.find(g, v, 2000.0, 3.0)[0] is None
    at = ras1d.places(7900.0, 100.0, 500.0, [], [], on=[3990.0])
    assert 3990.0 in at and np.diff(at[at > 2000]).min() >= 300
    lines = ras1d.cut_lines(v, at, fixed={3990.0: (p, a)})
    assert any(s == 3990.0 and (q == p).all() and w == a for s, q, w in lines) and len(lines) >= len(at) - 2


def bent_valley(points, half=700.0, step=100.0):
    """A valley with a flat floor, 700 ft wide to both sides of a stream that runs through these points, and walls beside it."""
    from openeap.hec import ground

    line = LineString(points)
    river = np.array([line.interpolate(q).coords[0] for q in np.arange(0.0, line.length + 1.0, step)])
    x0, y0, x1, y1 = line.buffer(2500.0).bounds
    X, Y = np.meshgrid(np.arange(x0, x1, 10.0) + 5.0, np.arange(y1, y0, -10.0) - 5.0)
    away = shapely.distance(line, shapely.points(X, Y))
    along = shapely.line_locate_point(line, shapely.points(X, Y))
    z = 100.0 - 0.002 * along + np.clip(away - half, 0, None) * 0.3 - 4.0 * (away < 20)
    g = ground.Ground(z.astype("float32"), x0, y1, 10.0, 2248)
    secs = [{"station_ft": s, "left_ft": half + 40.0, "right_ft": half + 40.0, "depth_ft": 12.0} for s in np.arange(0.0, line.length, 1000.0)]
    return ras1d.Valley(river, river, secs, g, 0.3, 500.0), line.length


def laid_out(v, at, fixed=None):
    """(the sections, how far each may go, their lines on the map)"""
    lines = ras1d.cut_lines(v, at, fixed=fixed)
    likes = np.array([(t[0], -t[-1]) for t in (v.reach(p, a, s)[0] for s, p, a in lines)])
    most = ras1d.short_of_crossing(lines, ras1d.side_limits(lines, likes), fixed or {})
    left = [np.array([-np.sin(a), np.cos(a)]) for _, _, a in lines]
    return lines, likes, most, [LineString([p + e[0] * u, p - e[1] * u]) for (_, p, _), u, e in zip(lines, left, most)]


def test_sections_stand_square_to_the_valley_also_where_its_stream_winds():
    """In Kansas a stream went to and fro through its plain, 6,000 ft on 2,570 ft of valley. All sections there went, because each stood behind the one before it in some loop."""
    from openeap.hec import ground

    y = np.arange(0.0, 12000.0, 10.0)
    line = LineString(np.column_stack([1500.0 * np.sin(2 * np.pi * y / 3000.0) * np.clip(y / 1500.0, 0, 1), -y]))
    river = np.array([line.interpolate(q).coords[0] for q in np.arange(0.0, line.length, 100.0)])
    X, Y = np.meshgrid(np.arange(-5000, 5000, 20.0) + 10.0, np.arange(1000, -13000, -20.0) - 10.0)
    z = 100.0 + 0.002 * Y + np.clip(np.abs(X) - 2500, 0, None) * 0.3 - 4.0 * (shapely.distance(line, shapely.points(X, Y)) < 30)
    secs = [{"station_ft": s, "left_ft": 2500.0, "right_ft": 2500.0, "depth_ft": 12.0} for s in np.arange(0.0, line.length, 1000.0)]
    v = ras1d.Valley(river, river, secs, ground.Ground(z.astype("float32"), -5000.0, 1000.0, 20.0, 2248), 0.3, 500.0)
    at = ras1d.places(line.length - 200.0, 100.0, 500.0, [], [])
    assert line.length > 2 * 11900
    lines, likes, most, whole = laid_out(v, at)
    s, P, a = np.array([q[0] for q in lines]), np.array([q[1] for q in lines]), np.degrees([q[2] for q in lines])
    inner = (P[:, 1] < -2000) & (P[:, 1] > -10000)
    assert np.abs((a + 90 + 180) % 360 - 180)[inner].max() < 25 and (np.diff(s) > 0).all()
    assert np.abs(np.diff(P[:, 1])).max() < 1.7 * 500 and np.diff(P[:, 1]).max() < 0  # one below the other, and no long stretch without any
    assert not any(a.crosses(b) for i, a in enumerate(whole) for b in whole[i + 1:]) and np.median(most) > 1000


def test_a_road_stays_where_the_valley_bends_and_so_do_the_sections_around_it():
    """At 14 of 68 blocked roads the two sections along it crossed others in a bend and went, and the road was missing in the model. Later the others went, and a mile was left without any."""
    v, end = bent_valley([(0, 0), (5000, 0), (6000, -1000), (6000, -6000)])
    at = ras1d.places(end - 100.0, 100.0, 400.0, [], [], on=[6500.0, 6560.0])
    skew = -np.pi / 2 + np.radians(40)  # the road runs 40 degrees off square, right below the bend
    fixed = {s: (v.stream_at(s)[0], skew) for s in (6500.0, 6560.0)}
    lines, likes, most, whole = laid_out(v, at, fixed)
    s = np.array([x for x, *_ in lines])
    assert set(fixed) <= set(s) and len(lines) >= len(at) - 2 and np.diff(s).max() < 1.6 * np.diff(at).max()
    assert not any(a.crosses(b) for i, a in enumerate(whole) for b in whole[i + 1:])
    road = [i for i, x in enumerate(s) if x in fixed]
    assert all(lines[i][2] == pytest.approx(skew) for i in road)
    assert (most[road] == likes[road]).all()  # the bank holds the water back as far as it goes
    off = [abs(a - v.heading(x)) for x, _, a in lines if x not in fixed]
    assert np.degrees(max(off)) <= 35.1 and np.median(most) > 700  # nearly all of them reach over the whole floor


def test_no_sections_stand_behind_each_other_in_a_loop_of_the_stream():
    v, end = bent_valley([(0, 0), (3000, 0), (3000, 350), (2650, 350), (2650, 700), (3350, 700), (3350, 0), (8000, 0)])
    at = ras1d.places(end - 100.0, 100.0, 300.0, [], [])
    lines, _, _, whole = laid_out(v, at)
    down = [(q - p) @ [np.cos((a + b) / 2), np.sin((a + b) / 2)] for (_, p, a), (_, q, b) in zip(lines[:-1], lines[1:])]
    assert min(down) > 20 and lines[0][0] == at[0] and lines[-1][0] == at[-1]
    assert not any(a.crosses(b) for i, a in enumerate(whole) for b in whole[i + 1:])
    assert 25 <= len(lines) <= len(at) - 5  # the loop is 2,100 ft of stream on 350 ft of valley


def test_a_loop_that_only_the_map_has_adds_no_wrong_way_between_two_sections():
    """In Nebraska the map's stream runs 440 ft around a loop that the lidar doesn't show. The model had 77 ft of river between two sections that stand 301 ft apart."""
    from openeap.hec import ground

    drawn = LineString([(0, 0), (3000, 0), (3000, 400), (3400, 400), (3400, 0), (8000, 0)])
    river = np.array([drawn.interpolate(q).coords[0] for q in np.arange(0.0, drawn.length + 1.0, 50.0)])
    stream = np.column_stack([np.arange(0.0, 8001.0, 50.0), np.zeros(161)])
    secs = [{"station_ft": s, "left_ft": 700.0, "right_ft": 700.0, "depth_ft": 12.0} for s in np.arange(0.0, drawn.length, 1000.0)]
    v = ras1d.Valley(river, stream, secs, ground.Ground(np.zeros((200, 900), "float32"), -500.0, 1000.0, 10.0, 2248), 0.3, 500.0)
    assert v.stream_at(3000.0)[1] == pytest.approx(3000.0)
    assert v.along(np.array([3150.0, 0.0]), 3000.0) == pytest.approx(3150.0)
    for s in (500.0, 2500.0, 5000.0, 8000.0):
        assert v.along(v.stream_at(s)[0], s) == pytest.approx(v.stream_at(s)[1], abs=0.5)


def test_a_section_that_a_road_has_turned_does_not_stand_behind_it():
    """In Minnesota the last section but one stood 96 ft above the one before it. The stream turns back there, and the road right above had turned both of them."""
    v, end = bent_valley([(0, 0), (1900, 90), (2110, -120), (2270, -860), (2680, -460), (2910, -620), (3510, -620)])
    at = ras1d.places(end - 100.0, 100.0, 400.0, [], [], on=[1900.0, 1960.0])
    fixed = {s: (v.stream_at(s)[0], v.heading(1900.0) + np.radians(44)) for s in (1900.0, 1960.0)}
    lines = laid_out(v, at, fixed)[0]
    down = [(q - p) @ [np.cos((a + b) / 2), np.sin((a + b) / 2)] for (_, p, a), (_, q, b) in zip(lines[:-1], lines[1:])]
    assert min(down) > 0 and set(fixed) <= {s for s, *_ in lines} and len(lines) >= len(at) - 3


def test_a_road_is_measured_where_the_lidars_stream_crosses_it_not_the_maps():
    """In Iowa the stream on the national map lies up to 400 ft beside the real one. The road was closed there, beside its open bridge."""
    from openeap.hec import banks, ground

    X, Y = np.meshgrid(np.arange(-3000, 3000, 5.0) + 2.5, np.arange(0, -8000, -5.0) - 2.5)
    z = 100 + 0.001 * Y + np.clip(np.abs(X) - 600, 0, None) * 0.3 - 4.0 * (np.abs(X) < 20)
    z = np.where((np.abs(Y + 4000) < 20) & (np.abs(X) > 30), np.maximum(z, 108.0), z)
    g = ground.Ground(z.astype("float32"), -3000.0, 0.0, 5.0, 2248)
    real = np.array([(0.0, y) for y in np.arange(0, -7901, -100.0)])
    # 350 ft to the west, and where it meets the road it runs along with it for a while
    drawn = np.array([(-350.0, 0.0), (-350.0, -3850.0), (-450.0, -3960.0), (-300.0, -4040.0), (-350.0, -4150.0), (-350.0, -7900.0)])
    secs = [{"station_ft": s, "left_ft": 620.0, "right_ft": 620.0, "depth_ft": 15.0} for s in range(0, 8000, 1000)]
    road = np.array([(-1500.0, -4000.0), (1500.0, -4000.0)])
    for channel in (real, drawn):  # with the lidar's stream, and as it would be if the lidar showed none
        b, why = banks.find(g, ras1d.Valley(drawn, channel, secs, g, 0.3, 500.0), 4000.0, 3.0, road)
        if channel is real:
            assert not why and b.gap == pytest.approx(60, abs=15) and abs(b.line[b.at][0]) < 40 and b.height > 6
        else:
            assert b is None or b.gap == 0  # beside its opening the road is a solid bank


def test_the_water_in_the_lidar_ends_where_the_ground_rises():
    """The lidar sees a river's water as level ground. On the Naugatuck River in Connecticut the curve's 88 ft channel had 134 ft of water in it."""
    sta = np.arange(0.0, 501.0, 5.0)
    z = np.where(np.abs(sta - 250) <= 70, 100.2, 104.0)
    z[50] = 100.0
    assert ras1d.water_at(sta, z, 250.0) == (180.0, 320.0)
    narrow = np.where(sta == 250.0, 100.0, 104.0)
    assert ras1d.water_at(sta, narrow, 250.0) == (250.0, 250.0)
    assert ras1d.water_at(sta, np.full_like(sta, 100.0), 250.0) == (0.0, 500.0)  # all of it level: the caller holds it to so many times the curve's width


def test_the_breach_goes_through_what_is_left_of_the_dams_foot(one, monkeypatch):
    """In Arkansas the first section lay on the toe of the dam, 6 ft above the valley floor. The flood stood behind it, and the run went unstable once the reservoir was nearly empty."""
    sta = np.arange(-300.0, 301.0, 1.0)
    z = np.where(np.abs(sta) < 5, 102.5, 108.0 + np.clip(np.abs(sta) - 200, 0, None))
    s, down = ras1d.poured_out(sta, z, 0.0, 101.5, 35.0, 0.5)
    at = lambda x: float(np.interp(x, s, down))  # noqa: E731
    assert at(-35) == at(0) == at(35) == 101.5 and at(36) == pytest.approx(103.5) and at(60) == 108.0 and (down <= np.interp(s, sta, z) + 1e-9).all()
    near = sta >= -40  # in Alabama (AL01079) the side of the valley stands closer to the stream than the breach is wide
    s, down = ras1d.poured_out(sta[near], np.where(sta < -38, 160.0, z)[near], 0.0, 101.5, 35.0, 0.5)
    assert down[0] == 160.0 and at(-35) == 101.5  # the hill stays, else the flood stands above the end of the section

    def fetch(area, epsg, step, http, say=lambda s: None, workers=4):
        """The test dam's valley with the ground raised by 6 ft along the foot of the dam."""
        g = dem(area, epsg, step, http)
        r, c = np.indices(g.z.shape)
        lat = Transformer.from_crs(epsg, 4326, always_xy=True).transform((g.x0 + (c + .5) * g.step).ravel(), (g.y1 - (r + .5) * g.step).ravel())[1]
        y = ((lat - TR.LAT) * 111_320 / 0.3048).reshape(g.z.shape)
        g.z[(y > -260) & (y < -40)] += 6.0
        return g

    monkeypatch.setattr(ground, "fetch", fetch)
    run = one.hms_run(one())
    sheet = session.sheet(run, "ras")
    half = {}
    for clears in (True, False):
        sheet.var("breach_floor").value = clears
        b = ras1d.build(run, sheet, http=object())
        x = b.scene.valley[0]
        ground_at = np.interp(np.linspace(sum(x.banks) / 2 - 30, sum(x.banks) / 2 + 30, 13), x.sta, x.z)
        half[clears] = float(ground_at.max() - run.project.breach_bottom - b.datum)
        assert any(n.startswith("The foot of the dam still lies") for n in b.notes) == clears
    assert half[True] < 0.5 and half[False] > 4.0


def test_only_the_first_section_goes_down_to_a_breach_under_the_ground(one, falling):
    """In Oklahoma the record puts the streambed 7 ft under the ground below the dam. With the second section cut down as well, the pond above the first closed road held 17 acre-feet instead of 7."""
    y = yaml.safe_load(one.path.read_text())
    y["dam"]["streambed_elev_ft"] = y["dam"].get("streambed_elev_ft", 0.0) - 5.0
    one.path.write_text(yaml.safe_dump(y))
    run = one.hms_run(one())
    b = ras1d.build(run, session.sheet(run, "ras"), http=object())
    bottom, (x, y) = run.project.breach_bottom + b.datum, b.scene.valley[:2]
    assert y.s - x.s <= ras1d.POUR_FT
    at = lambda x, side: float(np.interp(x.banks[1] + side, x.sta, x.z))  # noqa: E731
    assert at(x, -5.0) == pytest.approx(bottom, abs=0.3) and at(y, 10.0) > bottom + 3 and y.bed == pytest.approx(bottom, abs=0.3)  # in the second one only the channel
    assert np.ptp(y.banks) < np.ptp(x.banks)


def test_where_the_ground_falls_right_below_the_dam_the_first_two_sections_are_alike(one, monkeypatch):
    """In Pennsylvania the ground falls 7 ft in the 22 ft between them. The water shot through the first one, 5 ft lower than in the second, the flow jumped to and fro from step to step, and HEC-RAS let 30,800 cfs out of
    the dam where its own breach formula gives 23,700. With the same ground in both it let out what the formula gives."""
    def fetch(area, epsg, step, http, say=lambda s: None, workers=4):
        g = dem(area, epsg, step, http)
        r, c = np.indices(g.z.shape)
        lat = Transformer.from_crs(epsg, 4326, always_xy=True).transform((g.x0 + (c + .5) * g.step).ravel(), (g.y1 - (r + .5) * g.step).ravel())[1]
        y = ((lat - TR.LAT) * 111_320 / 0.3048).reshape(g.z.shape)
        g.z[(y > -201) & (y < -40)] += 7.0  # down to a line between the two
        return g

    monkeypatch.setattr(ground, "fetch", fetch)
    run = one.hms_run(one())
    sheet = session.sheet(run, "ras")
    sheet.var("breach_floor").value, sheet.var("toe_ft").value, sheet.var("toe_ft").changed = False, 180.0, True  # the first section stays where it is
    x, y = ras1d.build(run, sheet, http=object()).scene.valley[:2]
    north = Transformer.from_crs(int(sheet.get("epsg")), 4326, always_xy=True)
    at = [(north.transform(*q.line.mean(axis=0))[1] - TR.LAT) * 111_320 / 0.3048 for q in (x, y)]
    assert y.behind and at[1] < -201.0 < at[0], at  # the ground falls between the two
    room = lambda q: float(np.trapezoid(np.maximum(y.z.min() + 12.0 - q.z, 0.0), q.sta))  # noqa: E731
    assert room(x) == pytest.approx(room(y), rel=0.1)


def test_the_channel_lies_in_the_middle_of_level_water():
    """Water is level in the lidar. Of all its places, as low as each other, the first one was taken for the bed, and at 65 dams one section in five had its channel more than a quarter of its width beside
    the stream."""
    sta = np.arange(0.0, 1001.0, 10.0)
    water = lambda a, b: np.where((sta >= a) & (sta <= b), 100.0, 104.0)  # noqa: E731
    assert ras1d.middle_of_the_channel(sta, water(250, 750), 500.0, 100.0) == 500.0  # wide water: at the stream's own line
    assert [ras1d.middle_of_the_channel(sta, water(250, 750), at, 100.0) for at in (270.0, 230.0, 770.0)] == [300.0, 300.0, 700.0]  # close to the shore, or beside it: all of the channel in the water
    assert ras1d.middle_of_the_channel(sta, water(480, 540), 470.0, 100.0) == 510.0  # less wide than the channel
    assert ras1d.middle_of_the_channel(sta, np.minimum(water(410, 430), water(550, 750)), 500.0, 100.0) == 600.0  # the nearer one of two arms
    assert ras1d.middle_of_the_channel(sta, 100.0 + 0.1 * np.abs(sta - 530.0), 500.0, 100.0) == 530.0 == ras1d.middle_of_the_channel(sta, 100.0 + 0.1 * np.abs(sta - 530.0), 495.0, 10.0)  # the lowest ground


def test_the_streams_bed_is_where_the_ground_goes_on_falling_beside_its_line():
    sta = np.arange(0.0, 1010.0, 10.0)
    bank = np.where(sta < 400, 20.0, np.where(sta < 470, 4.0, np.where(sta < 550, 9.0 + 0.002 * (sta - 470), 10.0 + 0.1 * (sta - 550))))  # a river 70 ft wide, its bank 5 ft higher, and there the line of a creek
    assert ras1d.where_the_bed_is(sta, bank, 540.0) == 460.0 and ras1d.where_the_bed_is(sta, bank, 430.0) == 430.0  # the nearest of the lowest places; and the bed is at the line already
    ridge = np.where(sta == 480, 10.0, bank)
    shallow, far = np.maximum(bank, 7.6), np.where((sta > 230) & (sta < 470), 9.0, np.where((sta > 150) & (sta <= 230), 4.0, bank))
    assert [ras1d.where_the_bed_is(sta, z, 540.0) for z in (ridge, shallow, far)] == [540.0] * 3  # behind a rise, hardly lower, too far away


def test_where_the_dams_creek_comes_out_into_a_river_the_channel_is_the_rivers(one, monkeypatch):
    """The stream's line still runs over the river's bank there. With the channel on the bank and the river's bed as low ground that carries nothing, HEC-RAS had no way on for the everyday flow: at a dam in West Virginia it
    emptied that place below nothing every two minutes, and no solver and no step got through the flood."""
    def fetch(area, epsg, step, http, say=lambda s: None, workers=4):
        g = dem(area, epsg, step, http)
        r, c = np.indices(g.z.shape)
        lon, lat = Transformer.from_crs(epsg, 4326, always_xy=True).transform((g.x0 + (c + .5) * g.step).ravel(), (g.y1 - (r + .5) * g.step).ravel())
        x, y = ((np.asarray(lon) - TR.LON) * 111_320 * np.cos(np.radians(TR.LAT)) / 0.3048).reshape(g.z.shape), ((np.asarray(lat) - TR.LAT) * 111_320 / 0.3048).reshape(g.z.shape)
        near = (y > -1500) & (y < -300)
        line = TR.dem_ft(np.full(x.size, TR.LON), np.asarray(lat)).reshape(x.shape)
        for a, e, ft in ((0, 210, 0.0), (40, 80, 0.2), (210, 290, 5.0)):  # flat ground, in it the last of the creek, and the river, which lies too far from the mapped stream for its line to move over there
            there = near & (x > a) & (x <= e)
            g.z[there] = line[there] - ft
        return g

    monkeypatch.setattr(ground, "fetch", fetch)
    run = one.hms_run(one())
    b = ras1d.build(run, session.sheet(run, "ras"), http=object())
    there = [x for x in b.scene.valley if 450.0 < x.s < 1_400.0]
    assert len(there) >= 3
    for x in there:
        bed = x.sta[x.z < 298.0]
        assert bed.min() <= x.mid <= bed.max() and x.banks[0] < x.mid < x.banks[1] and not any(a < bed.max() and bed.min() < e for a, e, _ in x.ineffective), (x.s, x.mid, x.ineffective)


def test_a_dam_with_one_breach_only_has_a_model_too(one):
    run = one.hms_run(one())
    sheet = session.sheet(run, "ras")
    sheet.vars = [x for x in sheet.vars if not x.key.startswith("sdf_bottom")]
    assert len(ras1d.build(run, sheet, http=object()).scene.sections) > 10


def test_a_road_that_runs_down_along_the_valley_does_not_dive_under_the_stream():
    """In Pennsylvania HEC-RAS refused a road whose profile, taken from its own line, went on below the bed of the next section."""
    from types import SimpleNamespace

    x = SimpleNamespace(sta=np.array([0.0, 100.0, 200.0, 300.0]), z=np.array([110.0, 95.0, 94.0, 111.0]))
    s, top = ras1d._over_ground((np.array([-50.0, 50.0, 150.0, 350.0]), np.array([108.0, 104.0, 90.0, 88.0])), x)
    assert s.tolist() == [-50.0, 0.0, 50.0, 100.0, 150.0, 200.0, 300.0, 350.0]
    assert (top >= np.interp(s, x.sta, x.z) + 0.2 - 1e-9).all() and top[2] == 104.0 and top[4] == pytest.approx(94.7) and top[6] == pytest.approx(111.2)


def test_a_low_place_behind_a_rise_does_not_open_a_blocked_road():
    """In North Carolina a road ran on, behind a rise, to ground 9 ft lower than its bank at the stream, and lower than the streambed. The 1D model left the blocked road out: "water gets past at any
    level". In 2D it held 8 ft of water. The flood gets to such a place only over the road itself."""
    from openeap.hec import road_ground, roads

    y, x = np.mgrid[-5:-3000:-10, -1495:1500:10].astype(float)  # the stream runs south at x = 0, the road lies across it at y = -1500
    crest, channel = np.array([(-1200.0, -1500.0), (0.0, -1500.0), (1200.0, -1500.0)]), np.array([(0.0, -100.0), (0.0, -2900.0)])

    def model(rise, ditch=False):
        z = np.where(np.abs(x) < 15, 96.0, 100.0 + 0.004 * np.abs(x))
        z[np.abs(y + 1500) < 25] = 108.0
        z[(np.abs(x - 400) < 60) & (y > -1900)] = rise  # beside the stream, from the head of the valley to below the road
        z[(x > 600) & (x < 900) & (np.abs(y + 1500) < 60)] = 94.0  # the low place
        if ditch:
            z[(x > 0) & (x < 900) & (np.abs(y + 1450) < 20)] = 94.0
            z[(x > 600) & (x < 900) & (y < (-1500 if ditch == "through" else -2900))] = 94.0
        gr = ground.Ground(z.astype("float32"), -1500.0, 0.0, 10.0, 0)
        way = roads.Way(roads.Road("hwy", "Hwy 9", "road", 1500.0, (0.0, -1500.0), -np.pi / 2, 12.0, 108.0, 96.0, 108.0), "wall")
        up, down = (ras1d.Section(s, f"{9000 - s:.0f}", np.array([(-1000.0, -s), (1000.0, -s)]), 1000.0, np.array([0.0, 1.0, 1999.0, 2000.0]), np.array([120.0, 96.0, 96.0, 120.0]), (950.0, 1050.0),
                                  [(0.0, 0.05)], (160.0,) * 3) for s in (1420.0, 1580.0))
        nodes = ras1d._nodes([ras1d._Span(way, 1500.0, crest, 1, {-1: 80.0, 1: 80.0})], [up, down], gr, channel, 0.0, 9000.0)
        return nodes, road_ground.as_met(gr, crest, *road_ground.profile(gr, crest), np.array([0.0, -1420.0]), np.array([0.0, -1580.0]))

    nodes, met = model(rise=112.0)
    assert len(nodes) == 1 and nodes[0].way.top == pytest.approx(108.0, abs=0.1) and not nodes[0].brim
    assert met.min() == pytest.approx(108.0, abs=0.1) and met[np.abs(np.linspace(0, 2400, len(met)) - 1950) < 100].min() == pytest.approx(112.0, abs=0.1)
    nodes, met = model(rise=100.0)  # no rise: the water gets there before it stands at the road's top
    assert len(nodes) == 1 and nodes[0].way.top == pytest.approx(101.3, abs=0.2) == met.min()  # over the last of that ground beside the stream
    assert not model(rise=112.0, ditch="through")[0]  # a ditch along the road takes it there at any level, and another one away from it
    nodes, met = model(rise=112.0, ditch="to it")  # a hollow below the road fills first
    assert len(nodes) == 1 and nodes[0].way.top == pytest.approx(102.4, abs=0.2) == met.min()


@pytest.mark.parametrize("side", [90.0, -90.0])  # up the valley, down the valley
def test_the_line_of_a_crest_that_has_left_its_bank_opens_no_gap_in_it(side):
    """At a railroad in Maryland the line found along the top of the bank left it for a spur beside it, and dipped 22 ft on the way. The flood ran through a gap that is not there."""
    from openeap.hec import road_ground, roads

    y, x = np.mgrid[-5:-3000:-10, -1495:1500:10].astype(float)
    z = np.where(np.abs(x) < 15, 96.0, 100.0 + 0.004 * np.abs(x) + 0.001 * (y + 3000))
    z[np.abs(y + 1500) < 15] = 120.0
    gr = ground.Ground(z.astype("float32"), -1500.0, 0.0, 10.0, 0)
    line = np.array([(-1200.0, 0.0), (0.0, 0.0), (500.0, 0.0), (580.0, side), (800.0, side), (880.0, 0.0), (1200.0, 0.0)]) + [0.0, -1500.0]
    along, top = road_ground.profile(gr, line)
    assert top.min() < 105.0
    met = road_ground.as_met(gr, line, along, top, np.array([0.0, -1420.0]), np.array([0.0, -1580.0]))
    assert met.min() == pytest.approx(120.0, abs=0.1) and met.max() < 121.0
    road = roads.Road("rail", "Railroad", "railroad", 1500.0, (0.0, -1500.0), -np.pi / 2, 20.0, 120.0, 100.0, 120.0, crest=[tuple(p) for p in line], mid=1)
    assert road_ground.lowest(gr, road, 1000.0, 1000.0)[0] == pytest.approx(120.0, abs=0.1)
    z[(np.abs(x - 690) < 20) & (np.abs(y + 1500) < 200)] = 103.0  # a real gap in the bank stays one
    gr = ground.Ground(z.astype("float32"), -1500.0, 0.0, 10.0, 0)
    met = road_ground.as_met(gr, line, *road_ground.profile(gr, line), np.array([0.0, -1420.0]), np.array([0.0, -1580.0]))
    assert met.min() == pytest.approx(103.0, abs=1.6)


def test_a_section_stands_close_behind_the_dam_and_behind_every_road(one):
    """HEC-RAS's finite volume solver lets the water start from rest behind a structure, and that costs about 1 + L2 / L1 velocity heads (L1: across the structure, L2: from there to the next section). In a made-up
    channel, 200 ft wide with a weir in it, 10,000 cfs stood 12.7 ft deep right below the weir with 22 and 322 ft, 10.0 ft with 22 and 44 ft, and 9.1 ft with the finite difference solver, as steady flow does."""
    run = one.hms_run(one())
    sc = ras1d.build(run, session.sheet(run, "ras"), http=object()).scene
    _, dam, first, near, third = sc.sections[:5]
    assert near.behind and [x.rs for x in sc.valley if x.behind] == [near.rs]
    assert sc.dam_width_ft == pytest.approx(min(float(session.sheet(run, "ras").values()["dam_width_ft"]), 20.0))  # HEC-RAS refuses a dam wider than the stretch it stands in
    assert dam.lengths[1] == ras1d.ACROSS_FT and first.lengths[1] == pytest.approx(ras1d.ACROSS_FT, rel=0.3) and near.lengths[1] > 2 * ras1d.ACROSS_FT
    assert not LineString(near.line).intersects(LineString(first.line)) and not LineString(near.line).intersects(LineString(third.line))

    val, lines = SimpleNamespace(channel=np.array([(0.0, 0.0), (0.0, -3000.0)])), [(s, np.array([0.0, -s]), a) for s, a in ((100.0, -1.5), (400.0, -1.3), (460.0, -1.4), (800.0, -1.6))]
    out, new = ras1d.close_behind(val, lines, {100.0: 22.0, 400.0: 50.0, 460.0: 34.0, 800.0: 34.0})
    assert [s for s, *_ in out] == [100.0, 122.0, 400.0, 460.0, 494.0, 800.0] and new == {122.0, 494.0}  # not where the next one is as near already, nor past the last one
    assert out[1][1] == pytest.approx([0.0, -122.0], abs=2.0) and out[1][2] == -1.5  # as the one before it


def test_the_section_close_behind_a_road_is_as_wide_as_the_road():
    """In Minnesota the stream turns by 33 degrees behind a blocked road. The section close behind the road met the road's line after half its width, and the water stood a foot too high there."""
    left = lambda a: np.array([-np.sin(a), np.cos(a)])  # noqa: E731
    val, down = SimpleNamespace(channel=np.array([(0.0, 0.0), (400.0, 0.0), (1200.0, 520.0)])), 0.58
    lines = [(0.0, np.array([0.0, 0.0]), 0.0), (370.0, np.array([370.0, 0.0]), down), (900.0, np.array([820.0, 273.0]), down)]
    out, new = ras1d.close_behind(val, lines, {0.0: 35.0})
    assert [s for s, *_ in out] == [0.0, 35.0, 370.0, 900.0] and new == {35.0} and out[1][2] == 0.0 and out[1][1] == pytest.approx([35.0, 0.0])
    ends = np.array([[1160.0, 470.0], [1160.0, 470.0], [1000.0, 400.0], [1000.0, 700.0]])
    most = ras1d.short_of_crossing(out, ends, {0.0}, new)
    assert most[:2].tolist() == ends[:2].tolist()  # the road and the section behind it go all the way, and the next one ends short of that
    assert most[2, 0] == pytest.approx(335.0 / np.sin(down) - 10.0, abs=1.0) and most[2, 1] == 400.0
    assert ras1d.short_of_crossing(out, ends, {0.0, 370.0}, new)[1, 0] == pytest.approx(335.0 / np.tan(down) - 10.0, abs=1.0)  # another road goes before it
    near = [lines[0], (90.0, np.array([90.0, 0.0]), down)]  # so near that the next one would lose too much: then between the two, and across neither
    (_, a, _), (_, b, turned), (_, c, _) = ras1d.close_behind(val, near, {0.0: 35.0})[0]
    assert 0.0 < turned < down and 0.0 < b[0] < 90.0
    line = lambda p, a, e: LineString([p + e[0] * left(a), p - e[1] * left(a)])  # noqa: E731
    assert not line(b, turned, (140.0, 140.0)).intersects(line(c, down, (140.0, 140.0)))


def test_one_more_section_stands_close_above_an_open_road():
    """HEC-RAS's finite volume solver gives a weir the level of the whole stretch above it, so the one halfway up to the next cross section. At Jones Mill Road below Lake Needwood that let twice as much through as
    the creek brought. The few feet before the weir ran dry, and HEC-RAS stopped after 18 seconds."""
    val, lines = SimpleNamespace(channel=np.array([(0.0, 0.0), (0.0, -3000.0)])), [(s, np.array([0.0, -s]), a) for s, a in ((100.0, -1.5), (400.0, -1.3), (445.0, -1.4), (800.0, -1.6))]
    out, new = ras1d.close_above(val, lines, {100.0: 34.0, 445.0: 34.0, 800.0: 34.0})
    assert [s for s, *_ in out] == [100.0, 400.0, 445.0, 766.0, 800.0] and new == {766.0}  # not above the first one, nor where the one before is as near already
    assert out[3][1] == pytest.approx([0.0, -766.0], abs=2.0) and out[3][2] == -1.6  # as the one at the road
    left, down = lambda a: np.array([-np.sin(a), np.cos(a)]), 0.58  # noqa: E731
    val = SimpleNamespace(channel=np.array([(0.0, 0.0), (400.0, 0.0), (1200.0, 520.0)]))
    near = [(370.0, np.array([370.0, 0.0]), 0.0), (460.0, np.array([450.3, 32.7]), down)]  # right below a bend: with a direction between the two, and across neither
    (_, a, _), (at, b, turned), (_, c, _) = ras1d.close_above(val, near, {460.0: 35.0})[0]
    assert at == 425.0 and 0.0 < turned < down and 370.0 < b[0] < 450.0
    line = lambda p, a, e: LineString([p + e * left(a), p - e * left(a)])  # noqa: E731
    assert not line(b, turned, 120.0).intersects(line(c, down, 120.0)) and not line(b, turned, 120.0).intersects(line(a, 0.0, 120.0))


def test_the_channel_is_cut_through_what_covers_the_stream():
    """Above a railroad in Maryland the creek runs under a parkway, and the section between them stood 13 ft over its bed. OpenEAP's own check called it wrong on a user's computer."""
    def sections(*beds, bank=()):
        return [ras1d.Section(500.0 * i, f"{9000 - 500 * i}", np.array([(0.0, 0.0), (400.0, 0.0)]), 200.0, np.array([0.0, 180.0, 200.0, 220.0, 400.0]), np.array([b + 30.0, b + 5.0, b, b + 5.0, b + 30.0]),
                              (180.0, 220.0), [(0.0, 0.05)], bank=i in bank) for i, b in enumerate(beds)]

    out = sections(80.0, 100.0, 99.0, 98.5, 111.5, 110.0, 98.0, 97.0)
    assert [round(d, 1) for _, d in ras1d.open_covers(out)] == [13.0, 11.5] and [x.bed for x in out] == [80.0, 100.0, 99.0, 98.5, 98.5, 98.5, 98.0, 97.0]
    assert out[4].z[0] == 141.5 and np.interp([181.0, 219.0], out[4].sta, out[4].z).max() == 98.5 and (np.diff(out[4].sta) > 0).all()  # its sides stay
    for beds in ((80.0, 100.0, 95.0, 90.0, 85.0, 80.0), (80.0, 100.0, 99.0, 100.5, 98.0, 97.0)):  # a steep stream, a riffle
        assert not ras1d.open_covers(sections(*beds))
    assert not ras1d.open_covers(sections(80.0, 100.0, 99.0, 111.0, 98.0, 97.0, bank=[3]))  # along the top of a road, which has an opening of its own


def test_the_length_taken_from_a_road_goes_past_the_sections_close_to_it():
    from openeap.hec import roads

    y, x = np.mgrid[-5:-3000:-10, -1495:1500:10].astype(float)
    z = np.where(np.abs(x) < 15, 96.0, 100.0 + 0.004 * np.abs(x))
    z[np.abs(y + 1500) < 25] = 108.0
    gr, crest, channel = ground.Ground(z.astype("float32"), -1500.0, 0.0, 10.0, 0), np.array([(-1200.0, -1500.0), (0.0, -1500.0), (1200.0, -1500.0)]), np.array([(0.0, -100.0), (0.0, -2900.0)])
    way = roads.Way(roads.Road("hwy", "Hwy 9", "road", 1500.0, (0.0, -1500.0), -np.pi / 2, 12.0, 108.0, 96.0, 108.0), "wall")
    for behind in (True, False):
        at = (1200.0, 1420.0, 1580.0, 1614.0 if behind else 1880.0, 1900.0)
        out = [ras1d.Section(s, f"{9000 - s:.0f}", np.array([(-1000.0, -s), (1000.0, -s)]), 1000.0, np.array([0.0, 1.0, 1999.0, 2000.0]), np.array([120.0, 96.0, 96.0, 120.0]), (950.0, 1050.0), [(0.0, 0.05)],
                             (max(t - s, 0.0),) * 3, behind=behind and s == 1614.0) for s, t in zip(at, [*at[1:], 0.0])]
        ras1d._nodes([ras1d._Span(way, 1500.0, crest, 1, {-1: 80.0, 1: 80.0})], out, gr, channel, 0.0, 9000.0)
        assert [x.lengths[1] for x in out] == pytest.approx([283.0, 34.0, 34.0, 349.0, 0.0] if behind else [283.0, 34.0, 363.0, 20.0, 0.0])
    at = (1200.0, 1386.0, 1420.0, 1580.0, 1900.0)  # one close above it, as at an open road
    out = [ras1d.Section(s, f"{9000 - s:.0f}", np.array([(-1000.0, -s), (1000.0, -s)]), 1000.0, np.array([0.0, 1.0, 1999.0, 2000.0]), np.array([120.0, 96.0, 96.0, 120.0]), (950.0, 1050.0), [(0.0, 0.05)],
                         (max(t - s, 0.0),) * 3, above=s == 1386.0) for s, t in zip(at, [*at[1:], 0.0])]
    ras1d._nodes([ras1d._Span(way, 1500.0, crest, 1, {-1: 80.0, 1: 80.0})], out, gr, channel, 0.0, 9000.0)
    assert [x.lengths[1] for x in out] == pytest.approx([249.0, 34.0, 34.0, 383.0, 0.0])


def closed(falls, how="wall", weirs=(), still=(), **parts):
    """A road 108 ft high on flat ground at 100 ft, where a stream runs 4 ft deep in its bed and falls so many feet under the road. still: ground that holds still water in the section above it."""
    y, x = np.mgrid[-5:-3000:-10, -1495:1500:10].astype(float)
    z = np.where(np.abs(x) < 15, np.where(y > -1500, 96.0, 96.0 - falls), 100.0)
    z[np.abs(y + 1500) < 25] = 108.0 + 0.004 * np.abs(x[np.abs(y + 1500) < 25])
    if how == "open":
        z[(np.abs(y + 1500) < 25) & (np.abs(x) < 15)] = 96.0
    crest, channel = np.array([(-1200.0, -1500.0), (0.0, -1500.0), (1200.0, -1500.0)]), np.array([(0.0, -100.0), (0.0, -2900.0)])
    way = roads.Way(roads.Road("hwy", "Hwy 9", "road", 1500.0, (0.0, -1500.0), -np.pi / 2, 12.0, 108.0, 96.0, 108.0), how, parts=parts)
    up, down = (ras1d.Section(s, f"{9000 - s:.0f}", np.array([(-1000.0, -s), (1000.0, -s)]), 1000.0, np.array([0.0, 1.0, 970.0, 985.0, 1015.0, 1030.0, 1999.0, 2000.0]),
                              np.array([120.0, 100.0, 100.0, bed, bed, 100.0, 100.0, 120.0]), (970.0, 1030.0), [(0.0, 0.05)], (160.0,) * 3) for s, bed in ((1420.0, 96.0), (1580.0, 96.0 - falls)))
    up.ineffective, up.lasts = list(still), True
    k, = ras1d._nodes([ras1d._Span(way, 1500.0, crest, 1, {-1: 80.0, 1: 80.0})], [up, down], ground.Ground(z.astype("float32"), -1500.0, 0.0, 10.0, 0), channel, 0.0, 9000.0, weirs)
    return k


def test_still_ground_above_a_blocked_road_opens_with_the_road():
    """In Arkansas a road bends up the valley past the straight cross section above it. The ground between the two was still up to 100 ft over everything, HEC-RAS let nothing over 350 of the road's 670 ft, and the
    pond stood up to 2.8 ft too high."""
    never = [(0.0, 400.0, 220.0), (900.0, 960.0, 105.0), (1500.0, 2000.0, 220.0)]
    (a, b, left), low, (c, d, right) = closed(9.0, still=never).up.ineffective
    assert (a, b, c, d) == (0.0, 400.0, 1500.0, 2000.0) and low == never[1]  # the road stands 108.2 to 108.3 ft high in the middle and rises to both sides
    assert left == pytest.approx(108.0 + 0.004 * 600.0, abs=0.15) and right == pytest.approx(108.0 + 0.004 * 500.0, abs=0.15)
    assert closed(9.0, "structure", still=never, kind="bridge", width_ft=30.0, height_ft=6.0, bottom_ft=96.2, length_ft=40.0).up.ineffective[0][2] == left
    assert closed(9.0, "open", still=never, kind="bridge", width_ft=30.0, height_ft=6.0).up.ineffective == never


def test_openeap_names_the_roads_whose_ponds_hec_ras_did_not_write():
    """An older HEC-RAS may not write the levels of its solver's cells. Then the water above a road where the stream falls steeply can be feet higher than it says."""
    steep, flat, weir = closed(15.0), closed(1.0), closed(15.0, weirs={"hwy"})
    names = lambda *seen: ras1d_run.unseen_ponds([SimpleNamespace(no_cells=x) for x in seen], SimpleNamespace(nodes=[steep, flat, weir]))  # noqa: E731
    assert names(False, True) == ["Hwy 9"] and names(False, False) == []


@pytest.mark.parametrize("unknown", [True, False])
def test_openeap_says_when_it_does_not_know_a_version_s_result_files_in_full(one, fake, monkeypatch, unknown):  # noqa: F811
    """With HEC-RAS 6.2 it found no tables of the solver's cells, because they have another name there. It kept silent and took HEC-RAS's own account of the water, which names some percent where nothing is lost."""
    monkeypatch.setattr(ras_read, "uncounted", lambda f: unknown)
    meta = ras_model.run_model(one.hms_run(one()), lambda s: None, PROG, http=object())
    told = [x for x in meta["look"] if "does not find all of HEC-RAS" in x]
    assert len(told) == unknown and all("less than usual" in x and x in meta["notes"] for x in told)


def test_a_blocked_road_can_stand_in_the_model_as_a_weir_across_the_river():
    """Where HEC-RAS holds too much water above a closed bridge. The river's own flow gets past it by a rating curve, and stands above the road where it did before the flood."""
    from openeap.hec import road_tables

    k = closed(15.0, weirs={"hwy"})
    assert k.weir and k.inline and k.shut and not closed(15.0).weir and not closed(15.0, weirs={"other"}).weir
    assert not closed(15.0, "open", weirs={"hwy"}, kind="bridge", width_ft=30.0, height_ft=6.0).weir and not closed(15.0, "open", weirs={"hwy"}).weir and not closed(15.0, "structure", weirs={"hwy"}, kind="curve", curve=[(97.0, 0.0), (108.0, 50.0)]).weir
    k.outlet = road_tables.outlet(k, 12.0, 20.0)
    top = float(k.top_up[1].min())
    assert k.outlet == [(96.05, 0.0), (97.5, 12.0), (round(top, 2), 22.0), (round(top + 200.0, 2), 22.44)]  # 1.5 ft deep. A level stretch would leave it open how high the river stands at first
    assert road_tables.outlet(k, 12.0, 14.0)[2][1] == 18.0
    lines = road_files.node(k)
    at = next(i for i, x in enumerate(lines) if x.startswith("#Inline Weir SE="))
    crest = np.array([float(lines[at + 1 + n // 10][8 * (n % 10):][:8]) for n in range(2 * int(lines[at].split("=")[1]))]).reshape(-1, 2)
    assert lines[0].startswith("Type RM Length L Ch R = 5 ,7501") and np.interp([500.0, 1000.0, 1800.0], *crest.T) == pytest.approx(np.interp([500.0, 1000.0, 1800.0], *k.top_up), abs=0.05)
    n = next(i for i, x in enumerate(lines) if x.startswith("IW Outlet Rating Curve="))
    assert lines[n] == "IW Outlet Rating Curve= 4 ,False" and [float(x) for x in lines[n + 1].split()][:4] == [96.05, 0.0, 97.5, 12.0]
    low = closed(15.0, weirs={"hwy"})
    low.top_up[1][:] = 97.0  # a road one foot above the bed
    assert road_tables.outlet(low, 12.0, 14.0)[1] == (96.7, 12.0)


def test_the_lines_of_a_road_and_of_the_ground_never_meet_in_a_point():
    """In Indiana the road left the ground exactly at a point of its own line. HEC-RAS put its own point there too ("station/elevation points out of order ... 92.00 92.00") and stopped."""
    x = SimpleNamespace(sta=np.array([60.0, 70.0, 80.0, 100.0, 110.0, 200.0]), z=np.array([641.95, 640.3, 640.3, 637.65, 636.57, 636.0]))
    s, top = ras1d._over_ground((np.array([60.0, 92.0, 96.4, 113.6, 200.0]), np.array([638.7, 638.71, 638.46, 638.22, 638.0])), x)
    line = np.array(road_files.simple(s, top)).T
    at = np.unique(np.r_[line[0], x.sta])
    assert (np.interp(at, *line) > np.interp(at, x.sta, x.z) + 0.05).all()


def _in_the_file(sta_z, kind="#Sta/Elev="):
    from openeap.hec.ras_files import pairs

    return [f"{kind} {len(sta_z)} ", *pairs(sta_z, 5, 8)]


def _read(lines, kind="#Inline Weir SE="):
    from openeap.hec.their_model import _numbers

    i = next(k for k, x in enumerate(lines) if x.startswith(kind))
    return np.array(_numbers(lines[i + 1:], 8, 2 * int(lines[i].split("=")[1]))).reshape(-1, 2)


def test_the_line_of_an_open_road_passes_no_point_of_the_ground_at_almost_its_level():
    """At a road in West Virginia it lay 0.00005 ft over a point of the cross section above it. HEC-RAS put the crossing of the two lines on that point ("station/elevation points out of order ... 675.00 675.00") and refused the whole
    model. With one point of the road a thousandth of a foot higher or lower it took it."""
    ground = [(0, 1790.0), (640, 1708.2), (660, 1707.19), (665, 1708.14), (670, 1708.14), (675, 1708.01), (690, 1707.5), (1370, 1790.0)]
    road = [(0, 1722.61), (643.5, 1708.63), (681.1, 1707.89), (1069.1, 1707.89), (1370, 1786.98)]
    file = lambda crest: [*_in_the_file(ground), "Type RM Length L Ch R = 5 ,33176   ,,,", *_in_the_file(crest, "#Inline Weir SE="), "IW Dist,WD,Coef,Skew,MaxSub,Min_El,Is_Ogee,SpillHt,DesHd", ""]  # noqa: E731
    got = ras1d_files.clear_of_points(file(road))
    assert _read(got) == pytest.approx(np.array(road) + [0.0, 0.01]) and _read(got, "#Sta/Elev=") == pytest.approx(np.array(ground)) and len(got) == len(file(road))
    at = np.array([x for x, _ in ground])
    assert np.abs(np.interp(at, *np.array(road, float).T) - np.interp(at, *np.array(ground, float).T)).min() == pytest.approx(0.00005, abs=0.00001)
    for z in (1707.88, 1707.891, 1707.90):
        there = file([(x, z if x == 681.1 else y) for x, y in road])
        assert ras1d_files.clear_of_points(there) == there
    same = file([*road[:2], (675, 1708.01), *road[2:]])  # exactly the same level: HEC-RAS takes it
    assert ras1d_files.clear_of_points(same) == same


def test_the_geometry_file_is_looked_over_for_such_places(one, fake, monkeypatch):  # noqa: F811
    run = one.hms_run(one())
    ras_model.run_model(run, lambda s: None, PROG, http=object())
    monkeypatch.setattr(ras1d_files, "clear_of_points", lambda lines: ["looked over", *lines])
    assert ras1d_files.geometry(fake["built"].scene, "6.60").startswith("looked over\nGeom Title=")


def test_a_flow_that_jumps_up_and_down_is_told_from_a_flood():
    """The run of the Indiana dam finished with a volume error of 0.8% and no word about the flow at one section, which jumped by thousands of cfs from minute to minute."""
    t = np.arange(0, 361) / 60.0
    wave = lambda at, up, down, high: high * np.where(t < at, np.exp(-((t - at) / up) ** 2), np.exp(-((t - at) / down) ** 2))  # noqa: E731
    flood, two, sharp = 200 + wave(2.0, 0.5, 1.0, 8000), 200 + wave(1.5, 0.3, 0.5, 8000) + wave(4.0, 0.4, 0.5, 6000), 200 + wave(1.0, 0.02, 0.3, 9000)
    jumps = flood + np.where((t > 2) & (t < 4), 1500.0 * np.sin(np.arange(361) * 2.1), 0.0)
    run = lambda *q: SimpleNamespace(t_hr=t, face_flow=np.column_stack(q))  # noqa: E731
    assert ras1d_run.swings(run(flood, two, sharp))[0] < 0.25
    much, at = ras1d_run.swings(run(flood, jumps, jumps, sharp))
    assert much > 5 * ras1d_run.WORST_SWINGS and at == 1
    assert ras1d_run.swings(run(flood, jumps, flood))[0] < 0.25  # one section between two calm ones: right above a road that the pond has just reached
    assert ras1d_run.swings(run(flood, 100.0 + 90.0 * np.sin(np.arange(361) * 2.1)))[0] < 0.1  # a brook beside a flood does not count
    assert ras1d_run.swings(run(flood, flood + 350.0 * np.sin(np.arange(361) * 2.1)))[0] < 0.1  # nor hunting by 4% of the flood, however long: in Oklahoma that cost an hour of new runs


def test_from_where_to_where_a_flow_swings_and_whether_closer_sections_can_help():
    t = np.arange(0, 361) / 60.0
    flood = 600 * np.exp(-((t - 2.0) / 1.5) ** 2) + 20
    q = np.column_stack([flood + k * np.where(t > 2.5, 150.0 * np.sin(t * 2 * np.pi / 0.4), 0.0) for k in (0, 0, 0.1, 0.8, 1.0, 0.9, 0.2, 0, 0)])
    pl, at = SimpleNamespace(t_hr=t, face_flow=q), lambda gap: SimpleNamespace(valley=[SimpleNamespace(s=1000.0 + gap * k) for k in range(9)])
    assert ras1d_run.swings(pl)[0] > ras1d_run.WORST_SWINGS and ras1d_run.sparse(pl, at(400.0), 100.0) == (1800.0, 3400.0)
    assert ras1d_run.sparse(pl, at(120.0), 100.0) is None  # they stand close together already
    assert ras1d_run.sparse(SimpleNamespace(t_hr=t, face_flow=np.column_stack([flood] * 9)), at(400.0), 100.0) is None
    fema = at(400.0)
    for x in fema.valley[2:]:
        x.theirs = "a section of FEMA's"
    assert ras1d_run.sparse(pl, fema, 100.0) is None  # none is put between two of these
    fema.valley[4].theirs = None
    assert ras1d_run.sparse(pl, fema, 100.0) == (1800.0, 3400.0)


def test_what_was_not_stable_in_the_first_look_is_tried_last_and_not_given_up():
    """At a dam in Ohio finite volume broke down in the first look, whose sections were too short. The real runs then had finite difference only, and that broke down for the sunny-day flood."""
    all4 = [("fv", 4.0), ("fv", 1), ("fd", 4.0), ("fd", 1)]
    after = lambda *ways: ras1d_run.after_look(all4, list(ways), ("fv", 12.0))  # noqa: E731
    assert after(("fv", 12.0), *all4) == all4
    assert after(*all4[1:]) == [("fv", 1), ("fd", 4.0), ("fd", 1), ("fv", 4.0)]
    assert after(*all4[2:]) == [("fd", 4.0), ("fd", 1), ("fv", 4.0), ("fv", 1)]
    # a second look that works with finite volume brings it back to the front
    assert ras1d_run.after_look(all4, [("fv", 12.0), *after(*all4[2:])], ("fv", 12.0)) == all4


@pytest.mark.parametrize("why, helps", [("Unsteady Went Unstable. It says: ...", True), ("HEC-RAS did not finish the plan: it wrote no results. It refused the data: RS:17441 BR", False),
                                        ("HEC-RAS stood still at 3% for 20 minutes", True), ("Unsteady failed to run. It says: --PROGRAM ABORTED--", True), ("Ras.exe was not found", False)])
def test_another_solver_is_tried_only_where_it_can_help(why, helps):
    assert ras1d_run.another_way_may_help(why) is helps


def test_a_section_ends_on_the_ridge_to_the_next_valley_while_the_flood_stays_below_it():
    # beside the stream a ridge 20 ft high, and behind it another valley, 15 ft lower than this one
    from openeap.hec import ground

    X, Y = np.meshgrid(np.arange(-3000, 3000, 5.0) + 2.5, np.arange(0, -8000, -5.0) - 2.5)
    z = np.interp(X, [-3000, -300, -20, 20, 200, 500, 900, 1400, 1800, 2990], [900, 105, 100, 100, 104, 120, 85, 85, 130, 300]) - 2.0 * (np.abs(X) < 20)
    g = ground.Ground(z.astype("float32"), -3000.0, 0.0, 5.0, 2248)
    river = np.array([(0.0, y) for y in np.arange(0, -7901, -100.0)])
    secs = [{"station_ft": s, "left_ft": 1200.0, "right_ft": 320.0, "depth_ft": 18.0} for s in range(0, 8000, 1000)]

    def ends(water=None):
        v = ras1d.Valley(river, river, secs, g, 0.3, 500.0, 1.0, None if water is None else ras1d.Water(np.array([0.0, 8000.0]), np.array([water, water])))
        t, zz, left, right = v.reach(np.array([0.0, -3990.0]), -np.pi / 2, 3990.0)
        return t[0], zz.min(), left

    assert ends()[0] == pytest.approx(500, abs=10) and ends()[1] >= 97 and not ends()[2]  # 98 + 18 ft of water stay under the ridge
    assert ends(118.0)[0] == pytest.approx(500, abs=10)
    far, low, _ = ends(121.0)  # over the ridge: the ground behind it belongs to the flood
    assert far > 1700 and low < 86


def test_a_ridge_ends_no_section_where_the_flood_gets_behind_it():
    """In Iowa the shoulder of a closed road's bank did, half a foot over the flood below that road: 270 ft in a valley of 1,800 ft. The water above the road stood 7 ft higher than in 2D."""
    v = straight(100.0 - 0.0002 * np.arange(13) * 500, half=1500.0)
    river = np.array([(0.0, y) for y in np.arange(0, -6001, -100.0)])
    sc = SimpleNamespace(valley=v, dam_line=np.array([(-1600.0, 150.0), (1600.0, 150.0)]), past=None, river_line=np.array([(0.0, 300.0), (0.0, 200.0), (0.0, 0.0), (0.0, -6000.0)]))
    secs = [{"station_ft": s, "left_ft": 1500.0, "right_ft": 1500.0, "depth_ft": 8.0} for s in range(0, 6001, 1000)]

    def west(first, last, high=8.8, end=8.0):
        """How far the section 3,000 ft down the river goes to the west, with the flood of the look before and without it. A bank of this height runs beside the river from the first to the last of these distances, and the
        ground behind it lies 3 ft lower than the riverbed. end: how deep the river is over the last 1,000 ft."""
        def z(X, Y):
            plain = np.where(X < -300, 97.0, 100.0) + 0.0002 * Y
            bank = (np.abs(X + 250) < 50) & (-Y >= first) & (-Y <= last)
            return np.where((np.abs(X) > 1500) | (Y > 100), 130.0, np.where(bank, 100.0 + 0.0002 * Y + high, plain))

        gr = terrain(z, x=(-2500, 2500), y=(500, -7000))
        look = lasting(np.array([x.low + (8.0 if x.s < 5000 else end) for x in v]), 100.0)
        water = ras1d.Water.of(SimpleNamespace(scene=sc, ground=gr, tide=None), look)
        assert np.isnan(water.on(np.array([(-250.0, -3000.0)]))) == (high > 8.0)  # on top of the bank
        return [-ras1d.Valley(river, river, secs, gr, 0.3, 500.0, 1.0, w).reach(np.array([0.0, -3000.0]), -np.pi / 2, 3000.0)[0][-1] for w in (water, ras1d.Water(water.s, water.top))]

    edge, ridge = pytest.approx(1500, abs=50), pytest.approx(250, abs=60)
    assert west(2800, 3200) == [edge, ridge]  # a bank of 400 ft: the flood comes around it from above and below
    assert west(-200, 6500) == [ridge, ridge]  # one beside the whole river, which no water gets over
    assert west(-200, 5400) == [edge, ridge]  # one that lets the river in 2,400 ft further down, where it stands half a foot lower
    assert west(-200, 5400, end=5.0) == [ridge, ridge]  # or more than 3 ft lower: that water has nothing to do with the river's here
    assert west(2800, 3200, high=7.0) == [edge, edge]  # the flood stands over the bank


def section(s, low, half, n=0.05, deep=20.0, mid=0.0, **kw):
    """A section across a valley with walls: flat for `half` feet to both sides."""
    sta, z = np.array([-half - 1.0, -half, half, half + 1.0]) + mid, np.array([low + deep, low, low, low + deep])
    return ras1d.Section(s, f"{9000 - s:.0f}", np.array([(sta[0], -s), (sta[-1], -s)]), mid, sta, z, (sta[1], sta[2]), [(sta[0], n)], **kw)


def test_where_a_narrow_valley_opens_the_sections_grow_no_faster_than_a_flood_spreads():
    # one section of 7,000 ft between two of 600 ft made HEC-RAS start with 90,000 cfs where the river carries 4,000
    lines = [(s, np.array([0.0, -s]), -np.pi / 2) for s in (0.0, 500.0, 1000.0, 1400.0, 4000.0)]
    likes = np.array([(200, 300), (3000, 300), (4000, 300), (250, 300), (5000, 300)], float)
    most = ras1d.side_limits(lines, likes)
    assert (most[:, 1] == 300).all() and most[0, 0] == 200 and most[3, 0] == 250
    # the ends lie further apart than the middles where the section opens, so that the limit is a little over 1 to 1 there
    assert 700 <= most[1, 0] < 800 and 650 <= most[2, 0] < 750 and 2850 <= most[4, 0] < 4000
    assert np.array_equal(ras1d.side_limits(lines, np.full((5, 2), 400.0)), np.full((5, 2), 400.0))


def test_a_section_cut_short_ends_at_a_wall():
    from openeap.hec import ground

    X, Y = np.meshgrid(np.arange(-3000, 3000, 5.0) + 2.5, np.arange(0, -8000, -5.0) - 2.5)
    z = 100 + np.clip(np.abs(X) - 20, 0, None) * 0.002 - 4.0 * (np.abs(X) < 20)  # a plain
    g = ground.Ground(z.astype("float32"), -3000.0, 0.0, 5.0, 2248)
    river = np.array([(0.0, y) for y in np.arange(0, -7901, -100.0)])
    v = ras1d.Valley(river, river, [{"station_ft": s, "left_ft": 1500.0, "right_ft": 1500.0, "depth_ft": 10.0} for s in range(0, 8000, 1000)], g, 0.3, 500.0, 1.0)
    here = (np.array([0.0, -3990.0]), -np.pi / 2, 3990.0)
    t, zz, left, right = v.reach(*here)
    assert t[0] > 2000 and t[-1] < -2000 and left and right and zz[[0, -1]].max() < 106  # it finds no ground high enough
    t, zz, left, right = v.reach(*here, (600.0, 5000.0))
    assert t[0] == pytest.approx(600, abs=6) and zz[0] >= 96 + 10 + 5 and zz[1] < 102 and not left  # the ground goes on there, and holds water beside the river
    assert t[-1] < -2000 and right


def test_the_river_before_the_flood_stands_where_steady_flow_puts_it():
    down, n, q, half = 0.002, 0.05, 3000.0, 100.0
    v = [section(float(s), 100 - down * s, half, n, lengths=(500.0, 500.0, 500.0)) for s in range(0, 8000, 500)]
    deep = ras1d.low_water(v, lambda s: q, down) - np.array([x.low for x in v])
    normal = 6.0
    for _ in range(50):  # Manning's equation for this channel
        normal *= (q / (1.486 / n * 2 * half * normal * (2 * half * normal / (2 * half + 2 * normal)) ** (2 / 3) * down**0.5)) ** 0.6
    assert deep == pytest.approx(np.full(len(v), normal), abs=0.12)
    # water backs up behind a narrow place, and stands at critical depth where the bed drops
    v[10] = section(5000.0, v[10].low, 25.0, n, lengths=(500.0, 500.0, 500.0))
    back = ras1d.low_water(v, lambda s: q, down) - np.array([x.low for x in v])
    assert back[9] > normal + 0.5 and back[0] < back[9] and back[12] == pytest.approx(normal, abs=0.12)
    v = [section(float(s), 100 - down * s - (20.0 if s > 3000 else 0.0), half, n, lengths=(500.0, 500.0, 500.0)) for s in range(0, 8000, 500)]
    assert (ras1d.low_water(v, lambda s: q, down) - np.array([x.low for x in v]))[6] == pytest.approx(((q / (2 * half)) ** 2 / 32.2) ** (1 / 3), abs=0.1)
    # one section ends in the next valley, 60 ft lower, behind a hill. Its water was looked for down there, and all sections above it stood 30 ft deep in the river
    v = [section(float(s), 100 - down * s, half, n, lengths=(500.0, 500.0, 500.0)) for s in range(0, 8000, 500)]
    x = v[10]
    x.sta, x.z, x.ineffective = np.r_[x.sta, 300.0, 301.0], np.r_[x.z, 30.0, 110.0], [(half + 1.0, 301.0, x.bed + 20.0)]
    assert ras1d.low_water(v, lambda s: q, down) - np.array([x.bed for x in v]) == pytest.approx(np.full(len(v), normal), abs=0.2)


def test_low_ground_that_1d_starts_with_full_is_named_with_what_it_holds(one, monkeypatch):
    """Along a creek between levees in Nebraska it was 14,000 acre-feet, 89% of what the reservoir holds."""
    run = one.hms_run(one())
    build = lambda: ras1d.build(run, session.sheet(run, "ras"), http=object())  # noqa: E731
    b = build()
    assert not [n for n in b.notes if "is full before the flood" in n]
    holds, long = max(q for _, q in ras_scene._storage(run, 0.0)), b.scene.valley[-1].s
    monkeypatch.setattr(ras1d, "_fill", lambda x, level: 0.2 * 43560.0 * holds / long)
    note, = [n for n in build().notes if "is full before the flood" in n]
    share = int(note.split("acre-feet, ")[1].split("%")[0])
    assert 12 <= share <= 24 and "2D" in note and f"{session.sheet(run, 'ras').values()['pilot_cfs']:,.0f} cfs" in note, note


def test_ground_the_river_fills_beforehand_is_no_room_for_the_flood(one):
    """HEC-RAS counts the water in a pond beside the river at the start by the levels of its sections, and later by the level between two of them: up to 5% of the flood came from nowhere."""
    x = section(0.0, 100.0, 200.0)
    x.sta, x.z = np.array([0.0, 1, 200, 201, 205, 206, 400, 401]), np.array([120.0, 100, 100, 108, 108, 102, 102, 120])
    x.ineffective = [(203.0, 401.0, 108.0)]
    assert ras1d._fill(x, 104.0) == pytest.approx(2.0 * 194 + 2.0, abs=2.0)  # square feet
    assert x.z.tolist() == [120, 100, 100, 108, 108, 104, 104, 120]
    ras1d._fill(x, 130.0)  # never over the ridge
    assert x.z.tolist() == [120, 100, 100, 108, 108, pytest.approx(107.9), pytest.approx(107.9), 120]

    run = one.hms_run(one())
    b = ras1d.build(run, session.sheet(run, "ras"), http=object())
    v = b.scene.valley
    side_valley(b.ground, v[6], v[7], v[6].low + 1.0)
    top = np.array([x.low + 14.0 for x in v])
    low = np.array([x.low + 6.0 for x in v])
    ras1d._side_storage(v, top, b.ground, low)
    assert v[6].side is not None and all(x.side[:, 1].min() >= w - 1e-6 for x, w in zip(v, low) if x.side is not None)


def test_low_ground_beside_the_stream_opens_with_all_its_depth_and_beside_a_road_only_with_the_water_above(one):
    """In Illinois the pond above a blocked road stood for hours at the level at which 2,000 ft of low ground began to carry flow, and the flow there jumped to twice the flood again and again."""
    run = one.hms_run(one())
    b = ras1d.build(run, session.sheet(run, "ras"), http=object())
    x = section(0.0, 100.0, 50.0)
    x.sta, x.z, x.banks = np.array([0.0, 1, 50, 51, 60, 61, 400, 401]), np.array([130.0, 100, 100, 108, 108, 104, 104, 130]), (1.0, 51.0)
    x.ineffective = [(60.0, 401.0, 108.0)]

    def area(level):
        z, a, k, _ = ras1d._hydraulics(x)
        return float(np.interp(level, z, a)), float(np.interp(level, z, k))

    def flags():
        lines = ras1d_files._section(x, b.scene, "now")
        return lines[lines.index("Permanent Ineff=") + 1].split()

    alone = 49.5 * 9.0 + 9.5
    assert flags() == ["F"] and area(107.9)[0] == pytest.approx(49.5 * 7.9, rel=0.02) and area(109.0)[0] == pytest.approx(alone + 340 * 5.0, rel=0.02)
    before = area(108.1)[1]
    x.lasts = True
    assert flags() == ["T"] and area(109.0)[0] == pytest.approx(alone + 340 * 1.0, rel=0.02) and area(108.1)[1] < before
    x.side = np.array([[0.0, 105.0], [800.0, 109.0]])
    x.lasts = False
    assert flags() == ["F", "T"]  # the ground of the side valleys only stores water


def test_a_wide_flat_that_carries_nothing_yet_is_not_filled_with_the_rivers_own_water():
    """Ground that opens late because it is flat, not because a ridge shuts it off: the river before the flood does not stand on it."""
    x = section(0.0, 100.0, 50.0)
    x.sta, x.z, x.banks = np.array([0.0, 1, 50, 51, 400, 401]), np.array([130.0, 100, 100, 104, 104, 130]), (1.0, 51.0)
    x.ineffective = [(51.0, 400.0, 106.0)]
    ras1d._fill(x, 105.0)
    assert x.z.tolist() == [130, 100, 100, 104, 104, 130]


def test_a_side_stream_comes_in_clear_of_a_road_and_on_its_own_side():
    # HEC-RAS 6.6: "Lateral inflows cannot be within one cross section of an internal boundary (bridge/Culvert/...)"
    from types import SimpleNamespace

    v = [section(float(s), 100 - 0.002 * s, 100.0) for s in range(0, 10000, 500)]
    road = [SimpleNamespace(up=v[8], down=v[9])]  # between 4,000 and 4,500 ft
    at = lambda s, nodes=road: ras1d._joins(v, nodes, s)  # noqa: E731
    assert at(4100.0, []) == 8 and at(-20.0, []) == 1 and at(9900.0, []) == 18  # never at the two ends
    assert [at(s) for s in (3400.0, 4100.0, 4240.0)] == [6, 6, 6]  # above the road, so that the road has to pass it
    assert [at(s) for s in (4260.0, 4700.0, 5100.0, 5600.0)] == [10, 10, 10, 11]
    two = road + [SimpleNamespace(up=v[10], down=v[11])]  # no section is free between the two: the nearest one that is
    assert at(4900.0, two) in (6, 12)


def test_a_curved_road_bank_keeps_its_height_and_its_opening():
    from openeap.hec import banks, ground

    # the road swings 35 ft up and down the valley; the mound just above it stands higher but lets the water by
    X, Y = np.meshgrid(np.arange(-3000, 3000, 5.0) + 2.5, np.arange(0, -8000, -5.0) - 2.5)
    z = 100 + 0.001 * Y + np.clip(np.abs(X) - 300, 0, None) * 0.3 - 4.0 * (np.abs(X) < 20)
    z = np.where((np.abs(X - 170) < 50) & (np.abs(Y + 3930) < 25), 140.0, z)
    off = Y + 4000 - 35 * np.sin(X / 90)
    z = np.where((np.abs(off) < 15) & (np.abs(X) > 30), np.maximum(z, 112.0), z)
    g = ground.Ground(z.astype("float32"), -3000.0, 0.0, 5.0, 2248)
    river = np.array([(0.0, y) for y in np.arange(0, -7901, -100.0)])
    secs = [{"station_ft": s, "left_ft": 320.0, "right_ft": 320.0, "depth_ft": 18.0} for s in range(0, 8000, 1000)]
    v = ras1d.Valley(river, river, secs, g, 0.3, 500.0)
    b = banks.find(g, v, 3990.0, 3.0)[0]
    p, a, h = b.line[b.at], b.angle, b.height
    assert h > 5 and abs(p[1] + 4000) < 45
    t, zz, *_ = v.reach(p, a, 3990.0)
    road = ras1d.along_the_top(v, p, a, t, zz, b.line)
    x = np.abs(p[0] - t * np.sin(a))
    beside = (x > 45) & (x < 300)
    assert (zz[beside] < 105).any() and road[beside].min() > 111 and road[x < 20].max() < 97


def test_a_section_along_an_open_road_goes_as_far_as_the_valley_does():
    """At a highway in Oklahoma the bank stood over the flood beside the opening and ran low over the plain further out. The section along its top ended at the opening, 160 ft wide in a valley of 3,800 ft,
    and held back a third of the flood."""
    from openeap.hec import ground

    X, Y = np.meshgrid(np.arange(-3000, 3000, 5.0) + 2.5, np.arange(0, -8000, -5.0) - 2.5)
    z = 100 + 0.001 * Y - 4.0 * (np.abs(X) < 20) + np.clip(-X - 300, 0, None) * 0.3 + np.clip(X - 2000, 0, None) * 0.3
    z = np.where((np.abs(Y + 4000) < 15) & (np.abs(X) > 30), np.maximum(z, np.interp(np.abs(X), [300, 500], [125.0, 98.0])), z)
    river = np.array([(0.0, y) for y in np.arange(0, -7901, -100.0)])
    secs = [{"station_ft": s, "left_ft": 1500.0, "right_ft": 1500.0, "depth_ft": 15.0} for s in range(0, 8000, 1000)]
    v = ras1d.Valley(river, river, secs, ground.Ground(z.astype("float32"), -3000.0, 0.0, 5.0, 2248), 0.3, 500.0)
    p, above, down = np.array([0.0, -4000.0]), np.array([0.0, -3850.0]), -np.pi / 2
    t, *_ = v.reach(p, down, 4000.0)
    assert np.ptp(t) < 150  # the fill on both sides of the opening
    t, ground_, *low = ras1d.reach_beside(v, p, down, 4000.0, above)
    x = p[0] - t * np.sin(down)
    assert x.min() == pytest.approx(-370, abs=20) and x.max() == pytest.approx(2070, abs=20) and not any(low), (x.min(), x.max(), low)
    assert ground_[np.abs(x) < 15].max() < 93 and ground_[(x > 40) & (x < 290)].min() > 120 and ground_[(x > 520) & (x < 1990)].max() < 99 and ground_[[0, -1]].min() > 114
    t, *_ = ras1d.reach_beside(v, p, down, 4000.0, above, (900.0, 200.0))  # no further than the sections beside it allow
    assert sorted(np.abs([t[0], t[-1]])) == pytest.approx([200, 900], abs=6)


def test_the_sections_beside_a_road_stand_where_its_fill_has_ended():
    """In Minnesota the fill of a road with a ramp beside it was 140 ft wide on one side. The section 60 ft below the crest stood on it, 9 ft above the stream, and HEC-RAS refused the road's opening.
    At 9 of 54 blocked roads one of the two sections stood on the fill."""
    y = 2000.0 - (np.arange(400) + 0.5) * 5.0  # the river runs south at x = 1000, the road's crest lies at y = 1000
    z = np.broadcast_to((100.0 + 0.002 * (y - 1000.0))[:, None], (400, 400)).copy()
    z += 0.05 * np.abs((np.arange(400) + 0.5) * 5.0 - 1000.0)
    fill = (y < 1045) & (y > 862)
    z[fill] = np.maximum(z[fill], 109.0)
    gr = ground.Ground(z, 0.0, 2000.0, 5.0, 2264)
    road = roads.Road("ramp", "Ramp Rd", "road", 5000.0, (1000.0, 1000.0), -np.pi / 2, 9.0, 109.0, 100.0, 109.0)
    river, crest = np.array([(1000.0, 1900.0), (1000.0, 100.0)]), np.array([1000.0, 1000.0])
    feet = ras1d._feet(gr, river, road, crest, 0.0, 40.0, 250.0)
    assert feet[-1] == 60.0 and 130 <= feet[1] <= 160
    assert ras1d._feet(gr, river, road, crest, 0.0, 40.0, 90.0)[1] <= 90  # another road is close: no further than halfway to it
    ramp = (y < 940) & (y > 800)  # a second road 60 ft below, 3 ft high: no place for a section either, though it is low against the first one
    lower = np.where(fill[:, None], z, np.where(ramp[:, None], np.maximum(z, 103.0), z))
    assert ras1d._feet(ground.Ground(lower, 0.0, 2000.0, 5.0, 2264), river, road, crest, 0.0, 40.0, 250.0)[1] >= 200
    z[fill | (y < 862)] = np.maximum(z[fill | (y < 862)], 108.0)  # it never ends: there is no better place than the lowest
    assert 60 <= ras1d._feet(gr, river, road, crest, 0.0, 40.0, 250.0)[1] <= 250


def test_the_section_below_a_road_has_as_much_room_as_the_valley_a_little_further_on():
    """In Maryland the fill of a road had ended at the stream 100 ft below its crest, and went on beside it. The section there had half the room of the one 36 ft further on, and where the flood fell over the road
    into it the flow swung between 0 and 200,000 cfs."""
    y, x = 2000.0 - (np.arange(400) + 0.5) * 5.0, (np.arange(400) + 0.5) * 5.0  # as above; the creek runs in a gap of the fill, 100 ft wide
    z = np.broadcast_to((100.0 + 0.002 * (y - 1000.0))[:, None], (400, 400)) + 0.03 * np.abs(x - 1000.0)
    fill = ((y < 1045) & (y > 940))[:, None] | ((y <= 940) & (y > 850))[:, None] & (np.abs(x - 1000.0) > 50.0)
    gr = ground.Ground(np.where(fill, np.maximum(z, 115.0), z), 0.0, 2000.0, 5.0, 2264)
    road = roads.Road("fill", "Fill Rd", "road", 5000.0, (1000.0, 1000.0), -np.pi / 2, 15.0, 115.0, 100.0, 115.0)
    river, line = np.array([(1000.0, 1900.0), (1000.0, 100.0)]), np.array([(xx, 1000.0) for xx in np.arange(500.0, 1501.0, 20.0)])
    stream = ras1d._feet(gr, river, road, line[25], 0.0, 40.0, 250.0)
    assert stream[1] == 67.5 == stream[-1]
    assert 140.0 <= ras1d._feet(gr, river, road, line[25], 0.0, 40.0, 250.0, line)[1] <= 160.0
    assert ras1d._feet(gr, river, road, line[25], 0.0, 40.0, 100.0, line)[1] <= 100.0  # no room to get off it before the next road


def test_a_section_has_a_roughness_from_its_first_station_on():
    """HEC-RAS refused a model in New Hampshire where the stream runs along the foot of the hill, at the very end of the section."""
    runs = [(0.0, 0.15), (200.0, 0.04)]
    assert ras1d._with_channel(runs, (1.0, 118.1), 0.045) == [(0.0, 0.15), (1.0, 0.045), (118.1, 0.15), (200.0, 0.04)]
    assert ras1d._with_channel(runs, (90.0, 118.1), 0.045) == [(0.0, 0.15), (90.0, 0.045), (118.1, 0.15), (200.0, 0.04)]


def test_arrival_times_go_down_the_valley_in_order():
    from openeap.hec import ras_read

    nan = np.nan
    arr, up = ras_read._in_order(np.array([0.1, 1.0, 6.7, 5.9, nan, 7.0, nan]), np.array([1.0, 2.0, 1.0, nan, nan, 3.0, nan]))
    assert np.allclose(arr, [0.1, 1.0, 5.9, 5.9, nan, 7.0, nan], equal_nan=True) and np.allclose(up, [1.0, 2.0, 1.8, nan, nan, 3.0, nan], equal_nan=True)
    # in 2D no more than half an hour: a wrong early time far down must not become the time of the whole valley, and the gate asks about it
    late = np.array([0.1, 1.0, 3.0, 2.9, nan, 2.8, 0.2])
    arr, up = ras_read._in_order(late, np.ones(7), ras_read.SOONER_HR)
    assert np.allclose(arr, [0.1, 1.0, 2.8, 2.8, nan, 2.8, 0.2], equal_nan=True) and np.allclose(up, [1.0, 1.0, 1.2, 1.1, nan, 1.0, 1.0], equal_nan=True) and late[2] == 3.0


def test_a_jump_of_the_flow_at_one_section_is_not_the_floods_peak_there():
    """Above a blocked railroad in Pennsylvania the flow jumped from 158 to 417 cfs for a quarter of an hour, at one section only."""
    x = object.__new__(ras1d_run.Places1D)
    x.s, q = np.arange(4) * 500.0, np.array([[8.0, 8.0, 8.0, 8.0], [427.0, 150.0, 60.0, 40.0], [160.0, 158.0, 417.0, 65.0], [120.0, 157.0, 158.0, 156.0]])
    x.pl = SimpleNamespace(face_flow=q.astype("f4"))
    assert x.flow(1000.0).tolist() == [8.0, 60.0, 158.0, 158.0]
    assert [x.flow(s).max() for s in x.s] == [427.0, 158.0, 158.0, 156.0]  # the first section has none above it that could tell


def test_the_places_of_the_sections():
    at = ras1d.places(5280.0, 170.0, 500.0, [2000.0], [1320.0, 2640.0, 3960.0])
    assert at[0] == 170 and at[-1] == 5280 and (np.diff(at) > 30).all() and {1320.0, 2640.0, 3960.0} <= set(at) and np.abs(at - 2000).min() >= 75
    assert ras1d.spacing(20, 0.001) == 500 and ras1d.spacing(5, 0.004) == 200 and ras1d.spacing(1, 0.1) == 100
    assert ras1d_files._head(5, "123") == "Type RM Length L Ch R = 5 ,123     ,,,"


# ------------------------------------------------------------------ the question, everywhere it is asked


@pytest.fixture
def unasked(dam):  # noqa: F811
    dam.hms_run(dam())
    y = yaml.safe_load(dam.path.read_text())
    del y["models"]["ras"]["method"]
    dam.path.write_text(yaml.safe_dump(y))
    return dam


def answer(d):
    return ((yaml.safe_load(d.path.read_text()).get("models") or {}).get("ras") or {}).get("method")


def test_the_terminal_asks(unasked):
    r = CliRunner().invoke(main, ["models", str(unasked.path), "--offline"], input="\n\n1D\n\n")
    assert r.output.index("Do you want a 1D or a 2D model?") < r.output.index("OpenEAP suggests this one") < r.output.index("Distance between cross sections"), r.output
    assert "Cell size" not in r.output and answer(unasked) == "1d"
    r = CliRunner().invoke(main, ["models", str(unasked.path), "--offline", "--set", "ras:method=2d", "--list", "ras"])
    assert r.exit_code == 0 and answer(unasked) == "2d" and "Cell size" in r.output


def test_a_run_without_an_answer_stops_before_hec_hms(unasked, monkeypatch):
    from openeap.hec import hms_model, programs

    monkeypatch.setattr(programs, "find_hms", lambda: PROG)
    monkeypatch.setattr(programs, "find_ras", lambda: PROG)
    monkeypatch.setattr(hms_model, "run_model", lambda *a, **k: pytest.fail("HEC-HMS ran"))
    r = CliRunner().invoke(main, ["models", str(unasked.path), "--offline", "--run", "all"])
    assert r.exit_code == 1 and "1D or a 2D model? Choose first" in r.output, r.output


def test_the_web_page_asks_before_it_shows_the_list(unasked, monkeypatch):
    pytest.importorskip("streamlit")
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    import openeap.project as P

    monkeypatch.setenv("OPENEAP_PROJECT", str(unasked.path))
    monkeypatch.setenv("OPENEAP_OFFLINE", "1")
    at = AppTest.from_file(str(Path(P.__file__).with_name("webui.py")), default_timeout=60)
    at.session_state["path"] = str(unasked.path)
    at.run()
    at.sidebar.radio[0].set_value("2. HEC models").run()
    assert not at.exception, at.exception
    q = next(x for x in at.radio if x.label == "Do you want a 1D or a 2D model?")
    assert q.value is None and "Cell size" not in {t.label for t in at.text_input} and "Run HEC-RAS" not in {b.label for b in at.button}
    go = next(b for b in at.button if b.label == "Go on")
    assert go.disabled
    q.set_value("1d").run()
    next(b for b in at.button if b.label == "Go on").click().run()
    assert not at.exception and answer(unasked) == "1d"
    assert "Distance between cross sections" in {t.label for t in at.text_input} and "Run HEC-RAS" in {b.label for b in at.button}


def test_the_agent_leaves_the_choice_to_the_engineer(unasked, fake, monkeypatch):  # noqa: F811
    from openeap.agent import EAPAgent

    seen = []

    def engineer(sheet, explanation):
        seen.append(bool(sheet.open))
        return {"changes": {"method": "1d"}, "run": True} if sheet.open else {"changes": {"xs_spacing_ft": 250}, "run": True}

    ag = EAPAgent(unasked.hms_run(unasked()), lambda *a: {"decision": "deferred"}, client=object(), variables_callback=engineer, project_file=unasked.path)
    got = ag.dispatch("hec_variables", {"program": "ras"})["variables"]
    assert [v["key"] for v in got if v.get("engineer_must_choose")] == ["method"]
    r = ag.dispatch("review_hec_variables", {"program": "ras", "explanation": "x"})
    assert seen == [True, False] and r["engineer_said_run"] and answer(unasked) == "1d" and len(r["changes"]) == 2  # they saw the 1D list too
    y = yaml.safe_load(unasked.path.read_text())
    del y["models"]["ras"]["method"]
    unasked.path.write_text(yaml.safe_dump(y))
    ag = EAPAgent(unasked.hms_run(unasked()), lambda *a: {}, client=object(), variables_callback=lambda *a: {"changes": {}, "run": True}, project_file=unasked.path)
    r = ag.dispatch("review_hec_variables", {"program": "ras", "explanation": "x"})
    assert "has not answered" in r["error"] and not r["engineer_said_run"]


def test_the_model_has_as_much_room_beside_the_channel_as_the_valley():
    """HEC-RAS multiplies the length beside the channel with the mean of two flow areas. From the middle of one overbank to the middle of the next is too far where a wide section follows a narrow one: the
    1D models of 18 dams held 4 to 25% more water between their sections than the valley, and their floods got too small on the way down."""
    def at(y, left, right, turn=0.0):  # across a stream that runs down the y axis, with the channel 20 ft wide
        u = np.array([np.cos(turn), np.sin(turn)])
        line = np.array([[0.0, y] - (left + 10.0) * u, [0.0, y] + (right + 10.0) * u])
        return ras1d.Section(-y, "1", line, left + 10.0, np.array([0.0, left + right + 20.0]), np.zeros(2), (left, left + 20.0), [(0.0, 0.05)])

    wide, narrow = at(0.0, 1000.0, 300.0), at(-500.0, 200.0, 300.0)
    assert ras1d.beside_channel(wide, narrow, 0) == pytest.approx(500.0) and ras1d.beside_channel(wide, narrow, 1) == pytest.approx(500.0)
    # in a bend to the right the left side is the longer one, and both together have the ground between the lines
    bend = at(-500.0, 1000.0, 300.0, turn=0.3)
    left, right = (ras1d.beside_channel(wide, bend, k) for k in (0, 1))
    assert right < 500.0 < left
    assert left * 1000.0 + right * 300.0 == pytest.approx(ras1d.between(wide, bend).area - 20.0 * 500.0, rel=0.02)


def test_the_opening_of_a_bank_and_how_much_water_it_passes():
    from openeap.hec import openings as OP

    sta = np.array([0.0, 200.0, 201.0, 249.0, 250.0, 450.0])  # 48 ft wide and 60 ft deep between vertical sides
    z = np.array([160.0, 160.0, 100.0, 100.0, 160.0, 160.0])
    x = np.arange(0.0, 451.0, 5.0)
    assert ras1d.slot(x, np.interp(x, sta, z), 225.0, 160.0, 150.0) == (200.0, 250.0)
    assert ras1d.slot(x, np.interp(x, sta, z), 225.0, 160.0, 40.0) is None  # too wide to be all stream
    assert ras1d.slot(x, np.full(len(x), 100.0), 225.0, 160.0, 150.0) is None  # no bank
    # the mapped stream can meet the bank beside the opening, and the channel must stand in the opening all the same: at the railroad below Lake Needwood it stood on top of the bank, 165 ft away
    ground = np.interp(x, sta, z)
    assert ras1d.opening_at(x, ground, 225.0, 160.0) == 225.0 and ras1d.opening_at(x, ground, 390.0, 160.0) == pytest.approx(248.0, abs=4.0)
    two = np.where(np.abs(x - 600.0) < 20.0, 95.0, np.interp(x, sta, z))  # an underpass of a street further along the road
    assert ras1d.opening_at(x, two, 390.0, 160.0) == pytest.approx(248.0, abs=6.0)
    assert ras1d.opening_at(x, np.full(len(x), 160.0), 390.0, 160.0) == 390.0  # nothing is open
    b = OP.Bank(5280.0, sta, z, np.array([0.0, 1000.0]), np.array([110.0, 110.0]))
    # critical flow through a rectangle: q = sqrt(g) (2/3 E)^1.5 for each foot of width
    by_hand = 48.0 * np.sqrt(32.174) * (2 / 3 * 54.0) ** 1.5
    assert OP.can_pass(b, 154.0) == pytest.approx(by_hand, rel=0.02)
    assert OP.can_pass(b, 154.0, 130.0) == pytest.approx(OP.can_pass(b, 154.0), rel=0.001)  # the water below stands under critical depth
    assert OP.can_pass(b, 154.0, 150.0) == pytest.approx(48.0 * 50 * np.sqrt(2 * 32.174 * 4), rel=0.02)  # it holds the flow back
    assert OP.can_pass(b, 99.0) == 0.0
    assert OP.pond_for(b, by_hand, 140.0, -np.inf) == pytest.approx(154.0, abs=0.5)
