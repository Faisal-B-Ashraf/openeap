"""FEMA's flow held in the solver of the dam failure (held.py, bug 346)."""

import math
from types import SimpleNamespace as NS

import numpy as np
import pytest
from test_hec_models import PROG, dam, fake, researched  # noqa: F401 - the fixtures

from openeap.hec import fema_check, held, ras1d_run, ras_files, ras_model, ras_read, road_tables, their_model
from openeap.hec.hms_model import HecError



def scene(many=12, bridge=5):
    """Sections 500 ft apart below a dam with its crest at 200 ft. bridge: FEMA has one below this section."""
    valley = [NS(s=20.0 + 500.0 * i, rs=str(100 - i), theirs=NS(after=[["a bridge"]] if i == bridge else [])) for i in range(many)]
    return NS(valley=valley, nodes=[], dam_profile=[(0.0, 210.0), (50.0, 200.0), (100.0, 210.0)], elev_volume=[(150.0, 0.0), (210.0, 900.0)], pilot_cfs=3.0, dam_rs="105", sections=[NS(rs="110"), NS(rs="106"), *valley])


def test_femas_flow_comes_in_above_the_section_that_has_it():
    sc = scene()
    at = lambda i: sc.valley[i].s  # noqa: E731
    side = held.comes_in(sc, [(0.0, 1000.0), (at(2), 1000.2), (at(4), 1300.0), (at(6), 1500.0), (at(9), 1200.0)])
    # all of it below the dam but for the 3 cfs that run out of the reservoir, each growth one section above, but below the bridge on its own side: HEC-RAS takes no flow within one section of a structure. Where FEMA's flow
    # gets smaller some goes out
    assert side == {"99": 997.0, "97": 300.0, "93": 200.0, "92": -300.0}
    assert held.comes_in(sc, [(at(3), 700.0)]) == {"99": 697.0}  # above FEMA's first section its flow is there already
    assert held.comes_in(sc, [(at(3), 700.0), (at(11), 900.0)]) == {"99": 697.0, "90": 200.0}
    assert held.comes_in(scene(5, 1), [(0.0, 700.0)]) == {"97": 697.0} and held.comes_in(scene(4, 1), [(0.0, 700.0)]) == {}
    assert held.comes_in(sc, [(at(3), 700.0), (at(11), 900.0)], low=True) == {"98": 697.0, "90": 200.0} and held.comes_in(sc, [(at(1), 700.0)], low=True) == {"99": 697.0}  # or right above FEMA's first section


def test_the_roads_above_which_the_solver_has_another_level_are_named():
    """A miss that is there below a road, too, came up the river, and the roughness of the sections there is to answer for it. The report names what the road itself adds (SC01285)."""
    at = lambda rs, s, level, ground, **k: NS(s=s, theirs=NS(rs=rs, after=[], closed=False, known=(level, 5481.0), z=np.array([ground + 9.0, ground, ground + 9.0]), **k) if rs else None)  # noqa: E731
    valley = [at("71012", 0.0, 280.0, 262.0), at("64247", 1000.0, 273.33, 260.0), at("64201", 1046.0, 269.44, 258.0), at("60000", 3000.0, 268.0, 255.0), at("59950", 3050.0, 267.9, 255.0), at("", 5000.0, 0.0, 0.0)]
    valley[1].theirs.after = [["a culvert"]]
    valley[3].theirs.after = [["a bridge"]]
    got = lambda *wse, there=True: held.Held(np.array([x.s for x in valley]), np.array(wse), np.full(6, there), 0.0, np.zeros(6))  # noqa: E731
    assert held.above_the_roads(NS(valley=valley), got(281.0, 275.22, 269.68, 268.6, 268.5, 260.0)) == [["64247", 1000.0, 1.89]]  # the bridge farther down holds nothing back: 0.6 ft on both sides
    assert held.above_the_roads(NS(valley=valley), got(280.0, 273.5, 269.44, 267.5, 267.9, 260.0)) == [["60000", 3000.0, -0.5]]
    assert held.above_the_roads(NS(valley=valley), got(281.0, 275.22, 269.68, 268.6, 268.5, 260.0, there=False)) == []  # another flow than FEMA's
    valley[3].theirs.after, valley[3].theirs.closed = [], True  # a road that the user has closed
    assert [q[0] for q in held.above_the_roads(NS(valley=valley), got(281.0, 273.3, 269.4, 270.0, 268.0, 260.0))] == ["60000"]
    valley[1].theirs.known = None
    assert held.above_the_roads(NS(valley=valley), got(281.0, 275.22, 269.68, 268.0, 267.9, 260.0)) == []


def test_the_flow_is_held_until_the_river_stands_still(monkeypatch, tmp_path):
    sc, plans, said = scene(), [], []
    v = {"step_s": 5, "theta": 1.0, "cores": 0, "submergence_exponent": 2.0, "solver": "fv", "ws_tol_ft": 0.02, "max_iterations": 20, "warmup_hr": 3.0}
    sheet = NS(var=lambda k: NS(changed=False))
    monkeypatch.setattr(road_tables, "size", lambda sc, plans: None)
    monkeypatch.setattr(their_model, "size", lambda sc, plans, water: None)
    monkeypatch.setattr(ras_files, "write", lambda sc, plans, out, version: out / "openeap.prj")

    def compute(prog, prj, i, pl, b, tries, timeout_s, say, stands):
        plans.append((pl.hours, pl.pool_start_elev, pl.pool_inflow[1][0], {k: q[1][0] for k, q in pl.side_inflows.items()}, pl.one.solver, prj.parent.name, tries[0], len(pl.pool_inflow[1])))
        t = np.arange(0.0, pl.hours + 0.1, 1 / 6)
        rises = np.interp(t, [0.0, 7.0], [0.0, 2.1])  # 0.3 ft an hour, and then nothing any more
        r = NS(t_hr=t, wse=100.0 + np.outer(rises, np.ones(len(sc.valley))), face_flow=np.full((len(t), len(sc.valley)), 1000.0))
        assert stands(r) == (pl.hours > 7.9)
        return r

    monkeypatch.setattr(ras1d_run, "compute", compute)
    go = lambda top=120.0: held.hold(NS(scene=sc), v, sheet, PROG, tmp_path / "held", [(0.0, 1000.0)], np.full(12, top), None, 60.0, said.append)  # noqa: E731
    h = go()
    assert [p[0] for p in plans] == [held.SHORTEST_HR, 3 * held.SHORTEST_HR] and h.wse[0] == pytest.approx(102.1) and h.moves_ft == 0.0
    assert h.there.tolist() == [False] * 3 + [True] * 9  # it is let in at the second section, and at the third its level is that of water that gets going
    assert plans[0][1:] == (195.0, 3.0, {"99": 997.0}, "fv", "held", ("fv", 5.0), held.LONGEST_HR + 2)  # the reservoir stands below the dam's crest
    go(203.0)
    assert plans[-1][1] == 203.0  # below a low dam FEMA's flood stands over the crest, and nothing runs over it to either side
    assert said == ["Running HEC-RAS with FEMA's 100-year flow held in the solver of the dam failure"] * 2
    sc.valley = [NS(s=5280.0 * i, rs=str(100 - i), theirs=None) for i in range(12)]
    plans.clear()
    go()
    assert plans[0][0] == math.ceil(11 * held.HOURS_A_MILE) and plans[0][0] == plans[-1][0]
    assert not go().swings.any()

    def restless(prog, prj, i, pl, b, tries, timeout_s, say, stands):  # as above a steep drop of the bed below a dam in Iowa (IA01052): up and down by 5.6 ft every three hours
        plans.append((pl.hours,))
        t = np.arange(0.0, pl.hours + 0.1, 1 / 6)
        wse = np.full((len(t), 12), 100.0)
        wse[:, 5], wse[:, 6] = 1088.8 + 2.8 * np.sin(2 * np.pi * t / 3), 1087.0 + 0.04 * np.sin(2 * np.pi * t / 3)
        wse[:, 7] = 90.0 + 0.2 * t  # on its way
        r = NS(t_hr=t, wse=wse)
        assert not stands(r)
        return r

    monkeypatch.setattr(ras1d_run, "compute", restless)
    h = go()
    assert h.swings[5] == pytest.approx(5.6, abs=0.1) and h.wse[5] == pytest.approx(1088.8, abs=0.1) and h.moves_ft > 1.0 and not np.delete(h.swings, 5).any()
    assert h.wse[7] == pytest.approx(90.0 + 0.2 * plans[-1][0]) and h.at(np.array([5280.0 * 5, 0.0]))[2].tolist() == [h.swings[5], 0.0]
    monkeypatch.setattr(ras1d_run, "compute", lambda *a, **k: (_ for _ in ()).throw(HecError("The run went unstable.")))
    assert go() is None and "did not hold FEMA's flow in the solver of the dam failure (The run went unstable.). The comparison is the one of steady flow" in said[-1]
    monkeypatch.setattr(held, "comes_in", lambda *a, **k: {})
    assert go() is None and "every section stands beside a structure" in said[-1]


def test_a_flow_that_makes_hec_ras_unstable_rises_slowly(monkeypatch, tmp_path):
    """Below a dam in South Carolina (SC00231) HEC-RAS's finite volume solver went unstable in its first seconds, with all of FEMA's flow in the river at once. OpenEAP went over to the finite difference solver without a word, for which FEMA's
    roughness is not made. With a flow that begins with a tenth and rises for two hours the first solver gets through."""
    sc, plans, said = scene(), [], []
    v, sheet = {"step_s": 6, "theta": 1.0, "cores": 0, "submergence_exponent": 2.0, "solver": "fv", "ws_tol_ft": 0.02, "max_iterations": 20, "warmup_hr": 3.0}, NS(var=lambda k: NS(changed=k == only))
    for of, name in ((road_tables, "size"), (their_model, "size")):
        monkeypatch.setattr(of, name, lambda *a: None)
    monkeypatch.setattr(ras_files, "write", lambda sc, plans, out, version: out / "openeap.prj")

    def compute(prog, prj, i, pl, b, tries, timeout_s, say, stands):
        (q,) = [x[1][:4].tolist() for x in pl.side_inflows.values()]
        way = (tries[0][0], q[0] < q[-1])
        plans.append((*way, pl.hours, q, {x[0] for x in tries}))
        if way not in gets_through:
            raise HecError("HEC-RAS did not finish the plan: Unsteady Went Unstable")
        t = np.arange(0.0, pl.hours + 0.1, 0.5)
        return NS(t_hr=t, wse=np.full((len(t), 12), 100.0))

    monkeypatch.setattr(ras1d_run, "compute", compute)
    go = lambda: held.hold(NS(scene=sc), v, sheet, PROG, tmp_path / "held", [(0.0, 1000.0)], np.full(12, 120.0), None, 60.0, said.append)  # noqa: E731
    only, gets_through = "", [("fv", True), ("fd", False)]
    h = go()
    assert h.wse[0] == 100.0 and [p[:3] for p in plans] == [("fv", False, held.SHORTEST_HR), ("fv", True, held.SHORTEST_HR + 2)] and h.there.tolist() == [False] * 3 + [True] * 9
    assert plans[0][3] == [997.0] * 4 and plans[1][3] == pytest.approx([99.7, 548.35, 997.0, 997.0]) and plans[0][4] == plans[1][4] == {"fv"}
    assert "with all of that flow in the river from the first moment on (HEC-RAS did not finish the plan: Unsteady Went Unstable). Letting the flow rise slowly" in said[-1] and len(said) == 2
    plans.clear()
    gets_through.pop(0)
    assert go().wse[0] == 100.0 and [p[:2] for p in plans] == [("fv", False), ("fv", True), ("fd", False)] and said[-1].endswith("Trying its other solver")
    plans.clear()
    only = "solver"  # the user has chosen it
    assert go() is None and [p[:2] for p in plans] == [("fv", False), ("fv", True)] and said[-1].endswith("The comparison is the one of steady flow")


def test_femas_flow_must_run_down_the_river(monkeypatch, tmp_path):
    """A dam in Ohio (OH00515) stands on a creek shortly above the Great Miami River. HEC-RAS stood still with all of FEMA's 22,700 cfs running up that creek and over the dam into the lake, and a few hundred cfs in the river: at 0 of 40
    sections within half a foot of FEMA's, 40 of 40 in steady flow. Let in right above FEMA's first section it runs down the river."""
    sc, said, came = scene(), [], []
    v, sheet = {"step_s": 5, "theta": 1.0, "cores": 0, "submergence_exponent": 2.0, "solver": "fv", "ws_tol_ft": 0.02, "max_iterations": 20, "warmup_hr": 3.0}, NS(var=lambda k: NS(changed=False))
    for of, name in ((road_tables, "size"), (their_model, "size")):
        monkeypatch.setattr(of, name, lambda *a: None)
    monkeypatch.setattr(ras_files, "write", lambda sc, plans, out, version: out / "openeap.prj")
    up = np.array([-21640.0] * 2 + [310.0] * 10)
    right = lambda first: np.where(np.arange(12) > first, 22700.0, 3.0)  # noqa: E731

    def compute(prog, prj, i, pl, b, tries, timeout_s, say, stands):
        came.append(list(pl.side_inflows))
        r = NS(t_hr=np.arange(0.0, pl.hours + 0.1, 0.5), wse=np.full((2 * pl.hours + 1, 12), 100.0))
        r.face_flow = np.tile(q(100 - int(came[-1][0])), (len(r.t_hr), 1))
        assert stands(r) == (r.face_flow[0, -1] > 1000)
        return r

    monkeypatch.setattr(ras1d_run, "compute", compute)
    go = lambda: held.hold(NS(scene=sc), v, sheet, PROG, tmp_path / "held", [(sc.valley[8].s, 22700.0)], np.full(12, 120.0), None, 60.0, said.append, lambda s: 21500.0)  # noqa: E731
    q = lambda first: up if first < 3 else right(first)  # noqa: E731
    h = go()
    assert came == [["99"], ["93"]] and h.there.tolist() == [False] * 9 + [True] * 3  # at the first section that has it the water only gets going
    assert "in its solution that flow does not run down the river). Letting it in right above FEMA's first cross section" in said[1] and len(said) == 3
    q = lambda first: up  # noqa: E731
    assert go() is None and "does not run down the river). The comparison is the one of steady flow" in said[-1]
    q = lambda first: np.where(np.arange(12) == 10, 0.7, 1.0) * right(first)  # noqa: E731
    assert go().there.tolist() == [False] * 3 + [True] * 7 + [False, True]  # and where a single section has another flow, only that one doesn't count


def test_a_held_flow_that_stands_still_is_taken_whatever_its_steps_were(monkeypatch, tmp_path):
    """Below a dam in Indiana (IN00578) HEC-RAS left every other step before the level at one section below a bridge had settled. All levels stood still, and at 27 of 27 sections within half a foot of FEMA's."""
    ways, said, looked_at, prj = [], [], [], tmp_path / "openeap.prj"
    prj.with_suffix(".p01.hdf").write_bytes(b"")
    r = NS(unsolved=ras_read.Unsolved(50.0, 0.8), ws_error_ft=0.0, volume_error_pct=0.0, hec_volume_pct=0.0, t_hr=np.array([0.0, 12.0, 24.0]), face_flow=np.array([[1654.0] * 4, [900.0] * 4, [900.0] * 4]), wse=np.full((3, 4), 100.0))
    pl = NS(sid="fema", title="FEMA's 100-year flood", geometry=1, breach=None, one=NS(warmup_hr=3.0), interval="")
    monkeypatch.setattr(ras1d_run, "_write", lambda prog, prj, i, pl, b, *way: ways.append(way))
    for of, name, gives in ((ras1d_run.kept_tables, "take", None), (ras1d_run.kept_runs, "flood", (r, False)), (ras1d_run.kept_runs, "back", None), (ras1d_run.kept_tables, "mark", ""), (ras1d_run.ras1d_files, "first_flows", [0, 0]), (road_tables, "held_up", []),
                            (road_tables, "Tries", NS(next=lambda bad, wse: [], now=lambda: [], passed_over=lambda hdf: [])), (ras1d_run.falls, "seen", []), (ras1d_run.falls, "wanted", None), (ras1d_run, "swings", (0.0, 0)), (ras1d_run.timing, "plan_s", 1.0)):
        monkeypatch.setattr(of, name, lambda *a, gives=gives, **k: gives)
    monkeypatch.setattr(road_tables, "wrong", lambda hdf, sc, flows, *_: looked_at.append(flows[:, 0].tolist()) or [])
    go = lambda **k: ras1d_run.compute(PROG, prj, 1, pl, NS(scene=NS(falls={}, valley=[NS(s=0.0)]), datum=0.0), [("fv", 6.0), ("fv", 2.0), ("fd", 6.0)], 60.0, said.append, **k)  # noqa: E731
    assert go(stands=lambda x: x is r) is r and ways == [("fv", 6.0)] and not said
    # nor does a road's table have to reach the flow that ran there at the first moment only: below a dam in South Carolina (SC00100) HEC-RAS made four tables for that, each one larger, and a quarter of an hour went by with each
    assert looked_at == [[900.0]] and go() is r and looked_at[1] == [1654.0, 900.0, 900.0]
    ways.clear()
    said.clear()
    assert go(stands=lambda x: False) is r and [w for w in ways[:3]] == [("fv", 6.0), ("fv", 2.0), ("fd", 6.0)] and "50% of its steps left before the water levels had settled" in said[0]


def test_the_projects_comparison_takes_its_levels_from_the_solver_of_the_dam_failure(dam, fake, monkeypatch):  # noqa: F811
    """FEMA's levels came out of steady flow at 32 of 32 sections below a dam in Iowa (IA02944), and out of the solver that a dam failure runs on at 20. The search for the right file stays with steady flow, as in FEMA's study."""
    run, asked = dam.hms_run(dam()), []
    line = fema_check.Reach.of(run).line
    study = fema_check.Study("Middle River", "FEMA", [fema_check.StudySection(str(i), 100.0, 900.0, line=[[p[0] - 0.01, p[1]], [p[0] + 0.01, p[1]]], stream="Middle River") for i, p in enumerate(line[1:5], 1)])
    monkeypatch.setattr(fema_check.ras_run, "compute", lambda prog, prj, i, timeout_s, say: prj.with_suffix(".p01.hdf"))

    def read_steady(hdf, sc):
        n = len(sc.valley)
        return fema_check.Steady(np.array([0.0, 1.0]), np.full((2, n), 99.0), np.full((2, n), 900.0), np.full(n, 99.02))

    def hold(b, v, sheet, prog, out, steps, top, water, timeout_s, say, flow):
        asked.append((out.name, round(steps[0][1]), top[0]))
        assert flow(5280.0) == 900.0
        i = np.delete(np.arange(len(b.scene.valley)), 1)  # laid out anew for this look's water, one section above FEMA's first one is gone, as below a dam in Iowa (IA00807)
        return held.Held(np.array([b.scene.valley[k].s for k in i]), np.full(len(i), 98.0), i < len(b.scene.valley) - 2, 0.01, np.full(len(i), up))

    up = 0.0
    monkeypatch.setattr(fema_check, "read_steady", read_steady)
    monkeypatch.setattr(held, "hold", hold)
    go = lambda **k: fema_check.run_1d(run, study, PROG, http=object(), farthest_mi=5.0, **k)  # noqa: E731
    d = go()
    assert not asked and d["solver"] == "steady" and {x["model_ft"] for x in d["table"]} == {99.0} and not any("steady_ft" in x for x in d["table"])
    d = go(used=True)
    assert len(run.cache.pop(fema_check.HELD).valley) == len(d["profile"])  # its bridges have the tables that came out right (fema_check.check)
    assert asked == [("held", 900.0, 99.0)] and d["solver"] == "unsteady" and d["table"][0]["model_ft"] == 98.0 and {x["steady_ft"] for x in d["table"]} == {99.0}
    assert all(x["counts"] and x["moves_with_the_end_ft"] == 0.02 for x in d["table"])  # whether the lower end holds a level is asked of steady flow
    assert d["profile"][0][2] == 98.0 and d["profile"][-1][2] == 99.0 and not any("swings_ft" in x for x in d["table"])  # where FEMA's flow could not come in, steady flow has it
    up = 1.4  # HEC-RAS never comes to rest: 97.3 to 98.7 ft where FEMA has 100, so 97.3 counts
    d = go(used=True)
    assert {(x["model_ft"], x["diff_ft"], x["swings_ft"]) for x in d["table"]} == {(97.3, -2.7, 1.4)}
    assert "never came to rest in that solver although the flow stood still. It went up and down by up to 1.4 ft" in fema_check.in_words({"their_model": True, "table": [{**x, "way": "1d"} for x in d["table"]], "method": "1d"}, run.limits["fema_validation"])
    monkeypatch.setattr(held, "hold", lambda *a: None)
    run.cache.pop(fema_check.HELD)
    d = go(used=True)
    assert d["solver"] == "steady" and {x["model_ft"] for x in d["table"]} == {99.0} and fema_check.HELD not in run.cache
    limits = run.limits["fema_validation"]
    says = lambda **k: fema_check.in_words({"their_model": True, "table": [{**x, "way": "1d"} for x in d["table"]], "method": "1d", **k}, limits)  # noqa: E731
    assert "with FEMA's flow held in it until the river stands still" in says(solver="unsteady") and "did not hold FEMA's flow in the solver" in says(solver="steady")
    assert "solver" not in says() and "solver" not in says(solver="steady", method="2d")
    # on a steep creek the two solvers can differ by more than FEMA's half foot, although the file is the right one
    row = lambda i, off, was: {"xs": str(i), "river_mile": float(i), "fema_ft": 100.0, "model_ft": 100.0 + off, "diff_ft": off, "steady_ft": 100.0 + was, "way": "1d", "counts": True}  # noqa: E731
    said = lambda *rows: fema_check.in_words({"their_model": True, "method": "1d", "solver": "unsteady", "table": list(rows)}, limits)  # noqa: E731
    close, off = [row(i, 0.2, 0.1) for i in range(1, 6)], [row(i, 1.4, 0.1) for i in range(6, 9)]
    assert "In steady flow, as FEMA computes its levels, 8 of 8 are that close on the same cross sections." in said(*close, *off)
    assert "In steady flow" not in said(*close, off[0]) and "In steady flow" not in said(*close, *[{**x, "steady_ft": 101.0} for x in off])
    assert ras_model.one_d({"solver": "fv", "ws_tol_ft": 0.02, "max_iterations": 20, "warmup_hr": 3.0}, "9").dam_at[2] == "9"
