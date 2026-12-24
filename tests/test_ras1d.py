"""The 1D HEC-RAS model: the question, the cross sections, the files and what comes back. fake_ras.py stands in for HEC-RAS."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely
import yaml
from click.testing import CliRunner
from pyproj import Transformer
from shapely.geometry import LineString

import test_research as TR
from openeap.cli import main
from openeap.gates import Status
from openeap.hec import ground, ras1d, ras1d_files, ras1d_run, ras_files, ras_model, ras_read, ras_run, ras_scene, road_files, roads, session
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
    assert "UNET 1D Methodology=Finite Volume" in p and "D2" not in p and "Run PostProcess= 1" in p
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
    # a pit behind the flood's edge stays dry
    g, pl.top = b.ground, pl.top - 6.0
    p = a.line[0] + 0.03 * (a.line[-1] - a.line[0]) + 0.4 * (c.at - a.at)
    r_, c_ = int((g.y1 - p[1]) / g.step), int((p[0] - g.x0) / g.step)
    g.z[r_, c_] = pl.top[5] - 10
    dep = ras1d_run.Depth1D(pl, g, b.scene)
    assert dep.surface(p[None])[0] - g.at(p[None])[0] > 5 and dep.at(p[None])[0] == 0 and dep.at(a.at[None] + 0.1 * (c.at - a.at))[0] > 5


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


def test_water_over_the_end_of_a_section_makes_the_sections_longer(one, fake, monkeypatch):  # noqa: F811
    run = one.hms_run(one())
    seen, computed = [], []
    real, go = ras1d.build, ras_run.compute

    def build(run, sheet, http, say, water, more, case=""):
        seen.append((more, water, real(run, sheet, http, say, water, more, case)))
        return seen[-1][2]

    monkeypatch.setattr(ras1d, "build", build)
    monkeypatch.setattr(ras_run, "compute", lambda prog, prj, i, *a: computed.append(i) or go(prog, prj, i, *a))
    monkeypatch.setattr(ras1d_run, "over_the_ends", lambda pl, sc: [3] if len(seen) < 2 else [])
    meta = ras_model.run_model(run, lambda s: None, PROG, http=object())
    assert [x[0] for x in seen] == [1.0, 1.8, 1.8] and seen[0][1] is None and not any("rises above the ends" in n for n in meta["notes"])
    assert computed == [2, 2, 3, 1, 2]  # two quick looks at the largest flood, then each run once
    for x in seen[1][2].scene.valley[2:-2]:
        assert x.open_end[0] or x.z[0] >= seen[1][1].at(x.s) + 4.0 - 1.0


def test_the_channel_below_the_dam_goes_down_to_the_streambed(one):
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
    assert f"UNET MaxInSteps= {round(3 * 3600 / step)} " in text and f"UNET DtIC= {step / 3600:.8g} " in text and "UNET WFX= 3 " in text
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


def test_a_river_that_first_flows_backwards_out_of_a_pond_settles_too():
    q = np.column_stack([np.r_[-6.0, -4.0, 1.0, 3.0, np.full(6, 4.0), 900.0, 400.0], np.r_[np.linspace(40, 4, 10), 800.0, 300.0]])
    pl = SimpleNamespace(face_flow=q.copy(), wse=100 + q / 100, top=(100 + q / 100).max(axis=0), top_hr=np.zeros(2), t_hr=np.arange(12) / 12, dam_flow=q[:, 0], outlet_flow=q[:, 1])
    ras1d_run.settle(pl, [4.0, 4.0])
    assert np.array_equal(pl.face_flow[:, 0], q[:, 0]) and pl.face_flow[0, 1] < 6 and pl.face_flow[10, 1] == 800.0


def test_2d_is_suggested_where_the_stream_is_too_steep_for_1d():
    def reach(bed):
        return SimpleNamespace(sections=[{"depth_ft": 30.0, "station_ft": 1320.0 * i, "ground_ft": z} for i, z in enumerate(bed)], corridor_area_sqft=300.0 * 40 * 5280, length_mi=40.0, flood={})

    gentle = np.linspace(600, 200, 161)
    assert RS.suggest_method(None, reach(gentle))[0] == "1d"  # long and narrow
    how, why = RS.suggest_method(None, reach(np.where(np.arange(161) > 1, gentle - 135.0, gentle)))
    assert how == "2d" and "Between river mile 0.2 and 0.5 the stream falls 138 ft, 10 ft in every 100" in why and "1 in 10" in why


def test_the_river_settles_before_every_run(one, fake):  # noqa: F811
    run = one.hms_run(one())
    b, plans, prj, _ = ras_model.write_model(run, http=object())
    for i, p in enumerate(plans, 1):
        steps = round(3 * 3600 / ras_files.seconds_of(p.interval))
        assert p.one.warmup_hr == 3 and f"UNET MaxInSteps= {steps} " in prj.with_suffix(f".p{i:02d}").read_text()
        if p.sid != "sunny_day":  # meanwhile the reservoir gets what the dam lets go, or the first inflow held for hours would fill it before the storm starts
            assert p.pool_inflow[1][0] == pytest.approx(p.start_flow_cfs + b.scene.pilot_cfs) and p.pool_inflow[1][1] != pytest.approx(p.pool_inflow[1][0])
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


def test_a_storm_whose_flood_is_not_through_yet_goes_on_for_longer(one, fake, monkeypatch):  # noqa: F811
    """At a dam on the plain of the Great Miami River the intact dam's flood still rose at the lower end when its run stopped."""
    t = np.linspace(0, 12, 145)
    at_the_end = lambda q, dam=12000.0: ras_read.near_its_peak(SimpleNamespace(face_flow=np.column_stack([np.zeros(145), q]), dam_flow=np.full(145, dam)))  # noqa: E731
    assert at_the_end(2500 + 1000 * t / 12) and not at_the_end(2500 + 1000 * np.exp(-(((t - 10) / 1.5) ** 2)))
    assert not at_the_end(2500 + 100 * t / 12)  # a rise that is nothing beside the flood at the dam

    run = one.hms_run(one())
    first = session.sheet(run, "ras").values()["sdf_hours"]
    monkeypatch.setattr(ras_read, "near_its_peak", lambda pl: pl.sid == "sdf_no_breach" and pl.t_hr[-1] < 1.5 * first)
    said = []
    meta = ras_model.run_model(run, said.append, PROG, http=object())
    hours = {p.sid: p.hours for p in fake["plans"]}
    assert hours["sdf_no_breach"] == 2 * first and hours["sdf"] == first and any(f"again for {2 * first:g} hours" in x for x in said)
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
    assert have and set(have) <= {5, 6, 7, 8}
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
        x.line = np.array([a, b], float)
        return x

    v = [at(500.0 * k, (-300, -500 * k), (300, -500 * k)) for k in range(6)] + [at(3000.0, (-212, -3212), (212, -2788))] + [at(3000.0 + 500 * k, (500 * k, -3300), (500 * k, -2700)) for k in range(1, 7)]
    for a, c in zip(v, v[1:]):
        a.lengths = (c.s - a.s,) * 3
    X, Y = np.meshgrid(np.arange(-4000, 4000, 20.0) + 10, np.arange(1000, -8000, -20.0) - 10)
    plain = (X < -150) & (Y < -3150) & (np.hypot(X + 212, Y + 3212) < 3000)
    gr = ground.Ground(np.where(plain, 100.0, 130.0), -4000.0, 1000.0, 20.0, 26918)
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
        x.line, x.lengths = np.array([(-half, -apart * k), (half, -apart * k)]), (apart,) * 3
    return v


def terrain(z_of, x=(-7000, 3000), y=(3000, -6000), step=20.0):
    X, Y = np.meshgrid(np.arange(*x, step) + step / 2, np.arange(y[0], y[1], -step) - step / 2)
    return ground.Ground(z_of(X, Y).astype("float32"), float(x[0]), float(y[0]), step, 26918)


def inside(shape, *points):
    return [bool(shape.covers(shapely.Point(p))) for p in points]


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
    s = ras1d.side_valleys(v, top, gr, ras1d._along(v), None, dam)
    assert inside(s.ground, far, (0, 600)) == [True, False]
    assert s.level[s.nearest(far[None])][0] == pytest.approx(top[0]) and s.cell[s.nearest(far[None])][0] == 0
    assert inside(s.ground, np.array([-200.0, 0.0]) + 1700 * out) == [False]  # the ground rises above the water there
    alone = terrain(lambda X, Y: np.where((np.abs(X) < 200) & (Y < 150), 100.0, 130.0))
    assert ras1d.side_valleys(v, top, alone, ras1d._along(v), None, dam).ground.is_empty
    assert inside(ras1d.side_valleys(v, top, alone, ras1d._along(v), None, dam, foot=True).ground, (0, 75), (0, 170)) == [True, False]  # drawn as far as the dam
    b = SimpleNamespace(scene=SimpleNamespace(valley=v, dam_line=dam, past=None), ground=gr)
    acres = ras1d._side_storage(v, top, gr, np.array([x.low for x in v]), None, (), dam)
    assert acres == pytest.approx(1500 * 240 / 43560, rel=0.25) and v[0].side is not None  # and the model has room for that water
    assert ras1d.Water.of(b, top) is not None


def test_a_valley_behind_a_ridge_takes_its_water_from_where_it_joins_the_river():
    """The nearest cross section stands on the other side of the ridge, where the river is higher."""
    v = straight(100.0 - 0.005 * np.arange(10) * 500)
    top = np.array([x.low + 10.0 for x in v])

    def z(X, Y):  # beside the river from 1,000 to 4,300 ft down, open to it only at its lower end
        side = np.where((X > -900) & (X < -600) & (Y < -1000) & (Y > -4300), 80.0 + 0.005 * (Y + 4000), 130.0)
        mouth = np.where((X > -900) & (X < -300) & (Y < -4000) & (Y > -4300), 80.0, 130.0)
        return np.minimum(np.minimum(side, mouth), np.where(np.abs(X) < 300, 100.0 + 0.005 * Y, 130.0))

    s = ras1d.side_valleys(v, top, terrain(z), ras1d._along(v))
    assert inside(s.ground, (-750, -3500), (-750, -2600), (-750, -1500)) == [True, True, False]  # the river at the mouth is at 89 ft, and the floor at the last place at 92.5
    assert s.level[s.nearest(np.array([(-750.0, -3000.0)]))][0] == pytest.approx(90.0, abs=1.1)  # beside the ridge it is at 95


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

    s = ras1d.side_valleys(v, top, terrain(z), ras1d._along(v))
    assert inside(s.ground, (-600, -1000), (-600, -2300), (-650, -1050), (-2000, -1500)) == [True, True, True, False]
    assert s.level[s.nearest(np.array([(-600.0, -950.0)]))][0] == pytest.approx(114.0, abs=1.0)  # where the stream comes down to the pocket's floor, not the 128 ft of the stream beside it


def test_a_quarry_beside_the_river_fills_but_a_hillside_that_falls_away_does_not():
    """Both are lower than the streambed at every cross section near them. In New Hampshire a hillside was drawn 134 ft under water."""
    low = 200.0 - 0.02 * np.arange(8) * 500
    v = straight(low)
    top = low + 8.0

    def z(X, Y):
        river = np.where(np.abs(X) < 300, 200.0 + 0.02 * Y, 230.0)
        quarry = np.where((X > 200) & (X < 900) & (Y < -1000) & (Y > -1700), 60.0, 230.0)
        beside = np.where((X > -900) & (X < -600) & (Y < -300) & (Y > -3200), 120.0, 230.0)  # behind a ridge, open to the river above and below
        ends = np.where((X > -900) & (X < -250) & (((Y < -300) & (Y > -500)) | ((Y < -3000) & (Y > -3200))), 120.0, 230.0)
        return np.minimum.reduce([river, quarry, beside, ends])

    s = ras1d.side_valleys(v, top, terrain(z), ras1d._along(v))
    assert inside(s.ground, (600, -1350), (850, -1650), (-750, -1000)) == [True, True, False]
    assert s.level[s.nearest(np.array([(600.0, -1350.0)]))][0] == pytest.approx(208 - 27, abs=2)


def test_where_a_drawn_flood_goes_on_past_the_model_it_is_found():
    v = straight(100.0 - 0.001 * np.arange(9) * 500)
    top = np.array([x.low + 10.0 for x in v])

    def z(long, floor=100.0):  # a side valley of this length across the river from 1,900 to 2,300 ft down
        return lambda X, Y: np.minimum(np.where((X < 0) & (X > -300 - long) & (Y < -1900) & (Y > -2300), floor, 130.0), np.where(np.abs(X) < 300, 100.0 + 0.001 * Y, 130.0))

    def look(gr):
        sc = SimpleNamespace(valley=v, dam_line=np.array([(-250.0, 150.0), (250.0, 150.0)]), past=None, river_line=np.array([(0.0, 300.0), (0.0, 200.0), (0.0, 0.0), (0.0, -4000.0)]))
        x = object.__new__(ras1d_run.Places1D)
        x.pl, x.s, x.depth = SimpleNamespace(top=top), np.array([q.s for q in v]), ras1d_run.Depth1D(SimpleNamespace(top=top), gr, sc)
        return x, ras_read.goes_on(x.depth, x.depth.limit(), x.ends())

    x, (cut,) = look(terrain(z(6500.0)))
    line, wet, level = cut
    assert 250 < np.hypot(*np.diff(line, axis=0).T).sum() < 480 and np.abs(line.mean(axis=0) - (-300 - ras1d.SIDE_FT, -2100)).max() < 60
    assert level.mean() == pytest.approx(108.0, abs=0.3) and (x.depth.cell(wet) == 4).all()
    assert look(terrain(z(3000.0)))[1] == []  # the ground ends it there
    cut, = look(terrain(z(6500.0), x=(-2000, 3000)))[1]  # and here the terrain
    assert cut[0][:, 0].max() < -1900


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


def test_the_breach_goes_through_what_is_left_of_the_dams_foot(one, monkeypatch):
    """In Arkansas the first section lay on the toe of the dam, 6 ft above the valley floor. The flood stood behind it, and the run went unstable once the reservoir was nearly empty."""
    sta = np.arange(-300.0, 301.0, 1.0)
    z = np.where(np.abs(sta) < 5, 102.5, 108.0 + np.clip(np.abs(sta) - 200, 0, None))
    s, down = ras1d.poured_out(sta, z, 0.0, 101.5, 35.0, 0.5)
    at = lambda x: float(np.interp(x, s, down))  # noqa: E731
    assert at(-35) == at(0) == at(35) == 101.5 and at(36) == pytest.approx(103.5) and at(60) == 108.0 and (down <= np.interp(s, sta, z) + 1e-9).all()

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


def test_the_lines_of_a_road_and_of_the_ground_never_meet_in_a_point():
    """In Indiana the road left the ground exactly at a point of its own line. HEC-RAS put its own point there too ("station/elevation points out of order ... 92.00 92.00") and stopped."""
    x = SimpleNamespace(sta=np.array([60.0, 70.0, 80.0, 100.0, 110.0, 200.0]), z=np.array([641.95, 640.3, 640.3, 637.65, 636.57, 636.0]))
    s, top = ras1d._over_ground((np.array([60.0, 92.0, 96.4, 113.6, 200.0]), np.array([638.7, 638.71, 638.46, 638.22, 638.0])), x)
    line = np.array(road_files.simple(s, top)).T
    at = np.unique(np.r_[line[0], x.sta])
    assert (np.interp(at, *line) > np.interp(at, x.sta, x.z) + 0.05).all()


def test_a_flow_that_jumps_up_and_down_is_told_from_a_flood():
    """The run of the Indiana dam finished with a volume error of 0.8% and no word about the flow at one section, which jumped by thousands of cfs from minute to minute."""
    t = np.arange(0, 361) / 60.0
    wave = lambda at, up, down, high: high * np.where(t < at, np.exp(-((t - at) / up) ** 2), np.exp(-((t - at) / down) ** 2))  # noqa: E731
    flood, two, sharp = 200 + wave(2.0, 0.5, 1.0, 8000), 200 + wave(1.5, 0.3, 0.5, 8000) + wave(4.0, 0.4, 0.5, 6000), 200 + wave(1.0, 0.02, 0.3, 9000)
    jumps = flood + np.where((t > 2) & (t < 4), 1500.0 * np.sin(np.arange(361) * 2.1), 0.0)
    run = lambda *q: SimpleNamespace(t_hr=t, face_flow=np.column_stack(q))  # noqa: E731
    assert ras1d_run.swings(run(flood, two, sharp))[0] < 0.25
    much, at = ras1d_run.swings(run(flood, jumps, sharp))
    assert much > 5 * ras1d_run.WORST_SWINGS and at == 1
    assert ras1d_run.swings(run(flood, 100.0 + 90.0 * np.sin(np.arange(361) * 2.1)))[0] < 0.1  # a brook beside a flood does not count
    assert ras1d_run.swings(run(flood, flood + 350.0 * np.sin(np.arange(361) * 2.1)))[0] < 0.1  # nor hunting by 4% of the flood, however long: in Oklahoma that cost an hour of new runs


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


def test_ground_the_river_fills_beforehand_is_no_room_for_the_flood(one):
    """HEC-RAS counts the water in a pond beside the river at the start by the levels of its sections, and later by the level between two of them: up to 5% of the flood came from nowhere."""
    x = section(0.0, 100.0, 200.0)
    x.sta, x.z = np.array([0.0, 1, 200, 201, 205, 206, 400, 401]), np.array([120.0, 100, 100, 108, 108, 102, 102, 120])
    x.ineffective = [(203.0, 401.0, 108.0)]
    ras1d._fill(x, 104.0)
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
    z[fill | (y < 862)] = np.maximum(z[fill | (y < 862)], 108.0)  # it never ends: there is no better place than the lowest
    assert 60 <= ras1d._feet(gr, river, road, crest, 0.0, 40.0, 250.0)[1] <= 250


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


def test_the_opening_of_a_bank_and_how_much_water_it_passes():
    from openeap.hec import openings as OP

    sta = np.array([0.0, 200.0, 201.0, 249.0, 250.0, 450.0])  # 48 ft wide and 60 ft deep between vertical sides
    z = np.array([160.0, 160.0, 100.0, 100.0, 160.0, 160.0])
    x = np.arange(0.0, 451.0, 5.0)
    assert ras1d.slot(x, np.interp(x, sta, z), 225.0, 160.0, 150.0) == (200.0, 250.0)
    assert ras1d.slot(x, np.interp(x, sta, z), 225.0, 160.0, 40.0) is None  # too wide to be all stream
    assert ras1d.slot(x, np.full(len(x), 100.0), 225.0, 160.0, 150.0) is None  # no bank
    b = OP.Bank(5280.0, sta, z, np.array([0.0, 1000.0]), np.array([110.0, 110.0]))
    # critical flow through a rectangle: q = sqrt(g) (2/3 E)^1.5 for each foot of width
    by_hand = 48.0 * np.sqrt(32.174) * (2 / 3 * 54.0) ** 1.5
    assert OP.can_pass(b, 154.0) == pytest.approx(by_hand, rel=0.02)
    assert OP.can_pass(b, 154.0, 130.0) == pytest.approx(OP.can_pass(b, 154.0), rel=0.001)  # the water below stands under critical depth
    assert OP.can_pass(b, 154.0, 150.0) == pytest.approx(48.0 * 50 * np.sqrt(2 * 32.174 * 4), rel=0.02)  # it holds the flow back
    assert OP.can_pass(b, 99.0) == 0.0
    assert OP.pond_for(b, by_hand, 140.0, -np.inf) == pytest.approx(154.0, abs=0.5)
