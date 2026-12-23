"""The 1D HEC-RAS model: the question, the cross sections, the files and what comes back. fake_ras.py stands in for HEC-RAS."""

import numpy as np
import pytest
import shapely
import yaml
from click.testing import CliRunner
from shapely.geometry import LineString

from openeap.cli import main
from openeap.gates import Status
from openeap.hec import ras1d, ras1d_files, ras1d_run, ras_model, ras_run, ras_scene, session
from openeap.hec.hms_model import HecError
from openeap.pipeline import stage_hydraulics
from test_hec_models import PROG, dam, fake  # noqa: F401 - the fixtures
from test_research import researched  # noqa: F401 - the fixture


@pytest.fixture
def one(dam):  # noqa: F811
    session.edit(dam.path, dam.hms_run(dam()), "ras", {"method": "1d"})
    return dam


def test_openeap_asks_1d_or_2d_and_runs_nothing_until_it_is_answered(dam, fake):  # noqa: F811
    y = yaml.safe_load(dam.path.read_text())
    del y["models"]
    dam.path.write_text(yaml.safe_dump(y))
    run = dam.hms_run(dam())
    s = session.sheet(run, "ras")
    q, = s.open
    assert s.vars[0] is q and q.label == "Do you want a 1D or a 2D model?" and set(q.choices) == {"1d", "2d"} and "ft wide" in q.why
    with pytest.raises(HecError, match="1D or a 2D model"):
        ras_model.run_model(run, lambda s: None, PROG, http=object())
    assert not fake
    session.edit(dam.path, run, "ras", {"method": q.suggested})  # the suggestion counts as an answer once the user picks it
    assert yaml.safe_load(dam.path.read_text())["models"]["ras"] == {"method": q.suggested}
    assert not session.sheet(dam.hms_run(dam()), "ras").open


def test_each_kind_of_model_has_its_own_variables(one):
    s = session.sheet(one.hms_run(one()), "ras")
    keys = {v.key for v in s.vars}
    assert {"xs_spacing_ft", "xs_rise", "near_dam_n", "pilot_cfs", "solver", "step_s", "theta", "htab_ft", "sdf_bottom_width_ft", "channel_n",
            "sunny_day_hours"} <= keys
    assert not keys & {"cell_ft", "equation", "courant_max", "eddy", "breach_floor", "inflow_slope"}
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
    want = [x["station_ft"] for x in ras_scene.Reach.of(run).sections[1:-1]]
    assert np.mean([np.abs(s - w).min() < 1 for w in want]) > 0.7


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
    assert "UNET 1D Methodology=Finite Volume" in p and "D2" not in p
    session.edit(one.path, run, "ras", {"solver": "fd"})
    _, _, prj, _ = ras_model.write_model(one.hms_run(one()), http=object())
    p = prj.with_suffix(f".p{i:02d}").read_text()
    assert "UNET Froude Reduction=True" in p and "UNET 1D Methodology=Finite Difference" in p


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

    def build(run, sheet, http, say, water, more):
        seen.append((more, water, real(run, sheet, http, say, water, more)))
        return seen[-1][2]

    monkeypatch.setattr(ras1d, "build", build)
    monkeypatch.setattr(ras_run, "compute", lambda prog, prj, i, *a: computed.append(i) or go(prog, prj, i, *a))
    monkeypatch.setattr(ras1d_run, "over_the_ends", lambda pl, sc: [3] if len(seen) < 2 else [])
    meta = ras_model.run_model(run, lambda s: None, PROG, http=object())
    assert [x[0] for x in seen] == [1.0, 1.8, 1.8] and seen[0][1] is None and not any("rises above the ends" in n for n in meta["notes"])
    assert computed == [2, 2, 3, 1, 2]  # two quick looks at the largest flood, then each run once
    s, top = seen[1][1]
    for x in seen[1][2].scene.valley[2:-2]:
        assert x.open_end[0] or x.z[0] >= np.interp(x.s, s, top) + 4.0 - 1.0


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
    assert "UNET MaxInSteps= 2160 " in text and "UNET DtIC= 0.0027777778 " in text and "UNET WFX= 3 " in text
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


def test_only_the_sunny_day_run_settles_first(one, fake):  # noqa: F811
    run = one.hms_run(one())
    _, plans, prj, _ = ras_model.write_model(run, http=object())
    for i, p in enumerate(plans, 1):
        text = prj.with_suffix(f".p{i:02d}").read_text()
        dry = p.sid == "sunny_day"
        assert (p.one.warmup_hr > 0) == dry and ("UNET MaxInSteps= 2160 " in text) == dry and ("UNET DtIC= 0 " in text) != dry
    # a storm whose flow falls at first and rises again keeps all of its flood
    b, sdf = fake["built"], next(k for k, p in enumerate(plans, 1) if p.sid == "sdf")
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
    assert ras1d._side_storage(v, top, b.ground) > 4.0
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


def test_a_road_bank_gets_a_section_along_its_top():
    # a valley running south, 600 ft wide, with a bank 12 ft high across it that runs 30 degrees off square, open for 60 ft at the stream
    from openeap.hec import ground

    X, Y = np.meshgrid(np.arange(-3000, 3000, 5.0) + 2.5, np.arange(0, -8000, -5.0) - 2.5)
    z = 100 + 0.001 * Y + np.clip(np.abs(X) - 300, 0, None) * 0.3 - 4.0 * (np.abs(X) < 20)
    turn = np.radians(30)
    off = (X * np.sin(turn) + (Y + 4000) * np.cos(turn))
    z = np.where((np.abs(off) < 20) & (np.abs(X) > 30), np.maximum(z, 108.0), z)
    g = ground.Ground(z.astype("float32"), -3000.0, 0.0, 5.0, 2248)
    river = np.array([(0.0, y) for y in np.arange(0, -7901, -100.0)])
    secs = [{"station_ft": s, "left_ft": 320.0, "right_ft": 320.0, "depth_ft": 15.0} for s in range(0, 8000, 1000)]
    v = ras1d.Valley(river, river, secs, g, 0.3, 500.0)
    p, a, h, over = ras1d.road_bank(v, 3990.0)
    left = np.array([-np.sin(a), np.cos(a)])
    assert h > 6 and np.degrees(np.arccos(abs(left @ [np.cos(turn), -np.sin(turn)]))) < 6
    t, zz, *_ = v.reach(p, a, 3990.0)
    assert zz[(np.abs(t) > 60) & (np.abs(t) < 250)].min() > 107 and zz.min() < 97
    assert ras1d.road_bank(v, 2000.0) is None
    at = ras1d.places(7900.0, 100.0, 500.0, [], [], on=[3990.0])
    assert 3990.0 in at and np.diff(at[at > 2000]).min() >= 300
    lines = ras1d.cut_lines(v, at, fixed={3990.0: (p, a)})
    assert any(s == 3990.0 and q is p for s, q, _ in lines) and len(lines) >= len(at) - 2


def test_a_curved_road_bank_keeps_its_height_and_its_opening():
    from openeap.hec import ground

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
    p, a, h, over = ras1d.road_bank(v, 3990.0)
    assert h > 5 and abs(p[1] + 4000) < 45
    t, zz, *_ = v.reach(p, a, 3990.0)
    road = ras1d.along_the_top(v, p, a, t, zz, h)
    beside = (np.abs(t) > 60) & (np.abs(t) < 300)
    assert (zz[beside] < 105).any() and road[beside].min() > 111 and road[np.abs(t) < 25].max() < 97


def test_arrival_times_go_down_the_valley_in_order():
    from openeap.hec import ras_read

    nan = np.nan
    arr, up = ras_read._in_order(np.array([0.1, 1.0, 6.7, 5.9, nan, 7.0, nan]), np.array([1.0, 2.0, 1.0, nan, nan, 3.0, nan]))
    assert np.allclose(arr, [0.1, 1.0, 5.9, 5.9, nan, 7.0, nan], equal_nan=True) and np.allclose(up, [1.0, 2.0, 1.8, nan, nan, 3.0, nan], equal_nan=True)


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
    del y["models"]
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
    del y["models"]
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
