"""The tables HEC-RAS makes of the roads in a 1D model: large enough for the flood, without a wrong level, and looked at in anybody's model."""

import re
from dataclasses import replace
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from scipy.spatial import cKDTree

import fake_ras
from openeap.expert import checks, signs
from openeap.expert.case import Case
from openeap.hec import falls, kept_runs, kept_tables, ras1d, ras1d_files, ras1d_run, ras_model, ras_read, ras_run, ras_scene, road_files, road_ground, road_tables
from openeap.hec import ground as G
from openeap.hec.hms_model import HecError
from test_hec_models import PROG, dam, fake  # noqa: F401 - the fixtures
from test_research import researched  # noqa: F401 - the fixture
from test_roads import answer, banks, measured  # noqa: F401 - the fixture

# a road below a dam in Pennsylvania, blocked, as HEC-RAS 6.6 tabulated it: with a 3 by 1.5 ft box under it, and with a bridge opening of 4 by 2 ft
BOX = [(101, 1191.3), (125, 1200.7), (149, 1212.0), (154, 1212.9), (244, 1213.9), (386, 1214.6), (610, 1215.2), (966, 1226.9), (1528, 1226.9), (2417, 1226.9), (3823, 1226.9), (6049, 1226.9),
       (9569, 1226.9), (15138, 1226.9), (23948, 1227.8), (37886, 1231.7), (59935, 1235.5), (94817, 1245.6), (150000, 1252.3), (151000, 1262.7)]
BRIDGE = [(112, 1201.7), (133, 1212.7), (189, 1213.7), (268, 1214.2), (381, 1214.6), (542, 1215.1), (770, 1215.7), (1094, 1216.3), (1555, 1217.1), (2210, 1217.9), (3141, 1218.9), (4463, 1220.0), (6343, 1221.4),
          (9015, 1222.9), (12811, 1224.6), (18207, 1226.5), (25875, 1228.9), (36772, 1231.8), (52260, 1235.4), (74269, 1239.7), (105548, 1244.5), (150000, 1251.1), (151000, 1262.7)]


def test_a_level_that_stands_still_too_high_is_found():
    one, = road_tables.wrong_steps(*np.array(BOX, float).T)
    assert (one.lo, one.hi, one.level) == (966, 15138, 1226.9) and one.over_ft == pytest.approx(10.1, abs=0.3)
    assert road_tables.wrong_steps(*np.array(BRIDGE, float).T) == []
    long_road = np.array([(q, 100 + (q / (2.6 * 9000)) ** (2 / 3)) for q in np.geomspace(5, 20000, 30)])  # inches deep over a mile and a half of road: nothing wrong there
    assert road_tables.wrong_steps(*long_road.T) == []


# FEMA's bridge of a highway below a dam in Tennessee (TN18731), as HEC-RAS 6.6 tabulated it for a dam failure
TWO_STANDS = [(45023, 571.91), (47400, 572.75), (50350, 573.41), (53484, 573.75), (56813, 574.0), (60348, 574.18), (64104, 574.28), (68094, 574.31), (72332, 574.31), (76834, 574.31), (81616, 574.31), (86696, 574.31),
              (92092, 586.06), (97823, 586.06), (103912, 586.06), (110379, 586.06), (117249, 587.16), (124546, 587.16), (132297, 587.16), (140531, 587.16), (149278, 587.16), (158569, 587.16), (159569, 591.8)]


def test_two_wrong_levels_one_above_the_other_are_found():
    """Neither stands while the flow grows by half, so the table counted as right, and the flood jumped up and down above the bridge."""
    one, = road_tables.wrong_steps(*np.array(TWO_STANDS, float).T)
    assert (one.lo, one.hi, one.level) == (92092, 158569, 586.06) and one.over_ft == pytest.approx(10.0, abs=0.2) and one.matters(111100) and one.at_peak(111100)
    lower = np.array(TWO_STANDS[:12] + [(92092, 574.4), (97823, 574.6), (103912, 574.8), (110379, 575.0)], float)  # as it is before them, and a little higher after that: a wide road deep under water
    assert road_tables.wrong_steps(*lower.T) == []


# the same bridge in another trial, with other points
CLIMBS = [(46792, 572.54), (51253, 573.54), (56139, 573.93), (61491, 574.23), (67353, 574.28), (73773, 574.28), (80806, 574.28), (88509, 574.28), (96947, 580.93), (106189, 583.83), (116312, 586.73), (127400, 586.73), (139545, 586.73),
          (152848, 586.73), (167419, 586.73), (183379, 586.73), (200861, 586.73), (220009, 586.73), (240982, 586.73), (263955, 586.73), (289118, 587.24), (290118, 601.2)]


def test_a_level_that_climbs_to_the_wrong_one_over_some_points():
    """The flood came to 100,800 cfs there and stood 2 ft too high, on the way up to the wrong level. OpenEAP took the point before that level for right, 9.5 ft up the climb, and said nothing."""
    q, z = np.array(CLIMBS, float).T
    one, = road_tables.wrong_steps(q, z, crest=571.66)
    assert (one.begins, one.lo, one.hi, one.level) == (88509, 116312, 263955, 586.73) and one.over_ft == pytest.approx(9.45, abs=0.05) and one.matters(100800) and not one.matters(88000)
    one, = road_tables.wrong_steps(q, z)  # where the road's crest is not known, only the last point counts
    assert one.begins == 106189 and not one.matters(100800)
    assert road_tables.wrong_steps(q, z, crest=585.0)[0].begins == 106189  # below a crest the level may climb as steeply as it likes: all of the water goes through the opening
    assert road_tables.wrong_steps(q, z, crest=575.0)[0].begins == 96947
    more = [(100, 90.0), (1000, 101.0), (1100, 105.0), (1210, 105.6), (1331, 105.61), (2200, 105.61), (2420, 105.9), (3000, 107.0)]  # the last point before it is right up at it, and only the climb tells
    assert not road_tables.wrong_steps(*np.array(more).T) and [(s.begins, s.lo) for s in road_tables.wrong_steps(*np.array(more).T, crest=100.0)] == [(1000, 1210)]


# a road with a dip, 1,500 ft long, and an opening under it
ROAD = np.array([0.0, 500, 1000, 1500]), np.array([104.0, 100, 100, 103])


def passes(level, tail=-1e9):
    """What the opening and the road let through."""
    head = np.clip(level - np.interp(np.linspace(0, 1500, 801), *ROAD), 0.0, None)
    return 1300.0 * np.sqrt(max(level - max(95.0, tail), 0.0)) + 2.6 * 1500 / 800 * float((head**1.5).sum()) * (1.0 - max(min((tail - 100.0) / max(level - 100.0, 1e-9), 1.0), 0.0) ** 9) ** 0.385


def its_table(spoiled=(), above=6.0, tails=(97.0, 99.0, 101.0, 103.0, 106.0, 109.0), climbs=0):
    """The right table of that road, and one in which these points (from, to) stand too high by so much. climbs: so many points before them lie on the way up."""
    def stands(q, tail=-1e9):
        lo, hi = max(tail, 95.0), 140.0
        for _ in range(50):
            y = (lo + hi) / 2
            lo, hi = (y, hi) if passes(y, tail) < q else (lo, y)
        return hi

    q = np.r_[0.0, np.geomspace(300.0, 90000.0, 30)]
    right = np.array([stands(x) for x in q])
    end = np.r_[q, q[-1] + 1000.0], np.r_[right, right[-1] + 5.0]  # HEC-RAS's last point is always one like that
    wrong = end[1].copy()
    if spoiled:
        i, j = spoiled
        wrong[i:j + 1] = max(right[i] + above, 0.0)
        wrong[i - climbs - 1:i + 1] = np.linspace(wrong[i - climbs - 1], wrong[i], climbs + 2)
        wrong = np.maximum.accumulate(wrong)
        wrong[-1] = max(wrong[-1], wrong[-2] + 5.0)
    below, whole = [], []
    for tail in tails:
        x = np.unique(np.r_[0.0, np.geomspace(300.0, 90000.0, 60)])
        z = np.array([max(stands(v, tail), stands(v), tail) for v in x])
        whole.append((x, z))
        meets = np.flatnonzero(np.interp(x, end[0], wrong) >= z)  # there HEC-RAS ends such a curve
        n = int(meets[0]) + 1 if len(meets) else len(x)
        below.append((x[:n], np.r_[z[:n - 1], z[n - 1]]))
    return road_tables.Table("River Reach (500)", "500", end[0], wrong, below, 100.0), end[1], whole


@pytest.mark.parametrize("spoiled, climbs", [((22, 29), 0), ((22, 30), 0), ((15, 21), 0), ((20, 29), 2), ((22, 30), 3)])
def test_a_table_without_its_wrong_levels_is_near_the_right_one(spoiled, climbs):
    """At a highway in Tennessee every table of HEC-RAS had the same wrong level. It held the water above the road 6 ft too high and kept back so much of the flood that it came out more than a foot too low below the road."""
    t, right, whole = its_table(spoiled, climbs=climbs)
    assert [s.begins for s in t.steps()] == [t.q[spoiled[0] - climbs - 1]] and abs(t.z - right)[:-1].max() > 5
    own = road_tables.without_wrong(t, ROAD, 2.6)
    q, z = np.transpose(own.free)
    assert np.array_equal(q, t.q) and np.all(np.diff(z) >= 0) and not road_tables.wrong_steps(q, z)
    same = t.z == right
    assert np.array_equal(z[:-1][same[:-1]], right[:-1][same[:-1]]) and abs(z - right)[:-1].max() < 0.3  # what HEC-RAS had right stays as it is
    for (x, y), had, mine in zip(whole, t.below, own.below):
        mine = np.transpose(mine)
        assert mine[:, :len(had[0])].tolist() == [had[0].tolist(), had[1].tolist()] and np.all(np.diff(mine[1]) >= 0)
        assert abs(np.maximum(np.interp(x, *mine), np.interp(x, q, z)) - y).max() < 0.35
    assert own.wrong == tuple(t.steps()) and own.rs == "500" and not own.evenly


def test_where_nothing_tells_the_right_levels_a_table_stays_as_it_is():
    assert road_tables.without_wrong(its_table()[0], ROAD, 2.6) is None  # nothing wrong in it
    q, z = np.geomspace(100, 90000, 25), np.r_[np.linspace(90, 96, 12), np.full(12, 108.0), 115.0]  # the last right level is far below the road's crest, and no other one follows
    assert road_tables.without_wrong(t := road_tables.Table("", "500", q, z), ROAD, 2.6) is None and t.steps()
    z[-6:] = np.r_[np.linspace(109, 111, 5), 116.0]
    own = np.transpose(road_tables.without_wrong(road_tables.Table("", "500", q, z), ROAD, 2.6).free)
    assert np.array_equal(own[1][-6:], z[-6:]) and np.all(np.diff(own[1]) > 0)  # with right ones after it there is a way between them
    assert road_tables.without_wrong(road_tables.Table("", "500", q, z), ROAD, 2.6).evenly


def test_the_lines_of_a_table_that_the_model_gives():
    """As HEC-RAS writes them itself: a file of FEMA's below a dam in Nevada (NV00147) has such tables, beside the switch that takes them."""
    own = road_tables.Given("500", ((0.0, 5053.5), (281.85083, 5054.7), (112740.328125, 5082.24853515625)), (((0.0, 5054.0), (300.0, 5054.25)), ((0.0, 5060.0), (90000.0, 5060.125))))
    assert own.lines() == ["BC Use User HTab Curves=-1", "BC User HTab FreeFlow(D)= 3 ", "               0          5053.5       281.85083          5054.7", "   112740.328125     5082.248535",
                           "BC User HTab Sub Curve(D)= 2 ", "               0            5054             300         5054.25", "BC User HTab Sub Curve(D)= 2 ", "               0            5060           90000        5060.125"]


def test_hec_ras_has_to_run_on_the_table_that_it_was_given():
    """6.6 has it in its results point by point. A version that reads the file in another way would run the flood on levels that nobody has looked at."""
    t, *_ = its_table((22, 29))
    own = road_tables.without_wrong(t, ROAD, 2.6)
    its = lambda free, below: road_tables.Table(t.name, t.rs, *np.transpose(free), [tuple(np.transpose(c)) for c in below])  # noqa: E731
    near = [(q * 1.00001, z + 0.0001) for q, z in own.free]
    assert own.taken(its(own.free, own.below)) and own.taken(its(near, own.below)) and not own.taken(t)
    assert not own.taken(its([(q, z + 0.05) for q, z in own.free], own.below)) and not own.taken(its(own.free[:-1], own.below)) and not own.taken(its(own.free, own.below[:-1]))
    assert not own.taken(its(own.free, [own.below[0], *own.below[2:], own.below[1]])) and not own.taken(its([(1.01 * q, z) for q, z in own.free], own.below))


def test_several_roads_are_told_in_one_sentence():
    """At a dam in Ohio five of FEMA's bridges stood in one sentence, each with "FEMA's bridge" and "miles below the dam", and after them "counts on ground beside it"."""
    first, double, last = (f"FEMA's bridge {x} miles below the dam" for x in ("3.36", "5.18", "6.24"))
    told, R = road_tables.said, road_tables
    assert told([first], R.BACK) == f"HEC-RAS's table for {first} {R.BACK}"
    assert told([double, double], R.DRY) == f"HEC-RAS's table for {double} {R.DRY}"  # two openings in one road
    assert told([first, double, double, last], R.DRY).startswith("HEC-RAS's tables for FEMA's bridges 3.36, 5.18 and 6.24 miles below the dam count on ground beside them that")
    assert told([first, "Mill Road", last], R.REFUSED).startswith("HEC-RAS's tables for Mill Road and FEMA's bridges 3.36 and 6.24 miles below the dam were given without their wrong parts")
    assert told(["Mill Road", first], R.PASSED_OVER).startswith(f"HEC-RAS's tables for Mill Road and {first} were given")
    assert told(["Mill Road", "County Road 9"], R.BACK) == "HEC-RAS's tables for Mill Road and County Road 9 did not get better that way. Going back to the best ones"


def test_a_wrong_level_counts_from_the_last_right_flow_on(banks, fake):  # noqa: F811
    """HEC-RAS draws straight up to a wrong level from the point before it. With other points in that table the design flood brought 93,233 cfs to that highway, the wrong level began at 93,340, and OpenEAP called the table right.
    The water stood 6 ft too high above the bridge, and the flow could not grow past it."""
    one, = road_tables.wrong_steps(*np.array(TWO_STANDS, float).T)
    assert one.begins == 86696 and one.off(111100) == one.over_ft
    assert not one.matters(80000) and one.off(80000) == 0 and not one.matters(86900) and one.off(86900) == pytest.approx(0.4, abs=0.1)
    assert one.matters(92000) and one.at_peak(92000) and one.off(92000) == pytest.approx(0.983 * one.over_ft, abs=0.01)
    run, _ = answer(banks, method="1d", roads="blocked")
    ras_model.run_model(run, lambda s: None, PROG, http=object())
    sc, hdf = fake["built"].scene, next((ras_model.folder(run) / "model_1d").glob("*.p01.hdf"))
    k, flows = sc.nodes[0], np.full((60, len(sc.valley)), 100.0)
    with h5py.File(hdf, "r+") as f:
        g = f[f"Geometry/Structures/Property Tables/River, Below dam ({k.rs})"]
        del g["Info"], g["Values"]
        g["Info"], g["Values"] = np.array([[0, len(TWO_STANDS)]]), np.array(TWO_STANDS, float)
    i = next(i for i, x in enumerate(sc.valley) if x is k.up)
    for flow, off in ((86900.0, None), (92000.0, 0.983 * one.over_ft), (111100.0, one.over_ft)):
        flows[20:40, i] = flow
        found, wse = road_tables.wrong(hdf, sc, flows), np.full(flows.shape, 579.6)
        assert bool(found) == (off is not None)
        if found:
            wse[30, i] = 586.2  # the road lies under water, and the water below it stands at 579.6 ft
            (_, (deep,), _), = road_tables.wrong(hdf, sc, flows, None, np.inf, wse)
            assert deep.high_ft == pytest.approx(6.6) and deep.comes == flow
            (road, (step,), far), = found
            assert road is k and far == pytest.approx(off, abs=0.01) and step.comes == flow and step.high_ft == pytest.approx(off, abs=0.01)
            level = np.column_stack(([570.0, 586.2, 584.0], [569.0, 579.6, 579.0], [560.0, 561.0, 562.0]))
            assert road_tables.over_below(level, 0) == pytest.approx(6.6)  # at its highest, 586.2 ft
            assert road_tables.over_below(level, 2) == np.inf and road_tables.over_below(np.full((3, 3), np.nan), 0) == np.inf


def test_the_table_holds_the_largest_flood_that_can_come(banks):  # noqa: F811
    run, _ = answer(banks, method="1d", roads="blocked")
    b, plans, prj, _ = ras_model.write_model(run, http=object())
    text = prj.with_suffix(".g01").read_text().splitlines()
    assert len(b.scene.nodes) == 3
    beside = [x for k in b.scene.nodes for x in (k.up, k.down)]
    at = [x.s for x in b.scene.valley]
    behind = [b.scene.valley[at.index(k.down.s) + 1] for k in b.scene.nodes]  # the section close behind each road is treated like the two at the road
    at_dam = b.scene.valley[:2]  # and so are the first two below the dam
    assert all(x.lasts for x in [*at_dam, *beside, *behind]) and sum(x.lasts for x in b.scene.valley) == len(at_dam) + len(beside) + len(behind)
    for k in b.scene.nodes:
        i = next(n for n, x in enumerate(text) if x.startswith("Type RM Length L Ch R = 3 ") and x.split(",")[1].strip() == k.rs)  # a bridge with a tiny opening, no culvert
        most, high = (float(next(x for x in text[i:] if x.startswith(f"BC HTab {w}=")).split("=")[1]) for w in ("MaxFlow", "HWMax"))
        sdf = next(p for p in plans if p.sid == "sdf")
        h = sdf.breach.trigger_elev - sdf.breach.bottom_elev
        assert most >= 0.95 * (2.6 * sdf.breach.bottom_width_ft * h**1.5 + sdf.pool_inflow[1].max())
        assert high >= road_tables.over_road(*k.top_up, most, road_files.WEIR) + 9.9
        assert high >= max(ras1d_level(k.up, most), ras1d_level(k.down, most))


def test_the_largest_flow_at_femas_bridges_counts_the_other_dams_that_fail():
    """The tables of FEMA's bridges were sized without the roads of the list, and a run with another dam that fails ended with KeyError: that dam is one of them."""
    from types import SimpleNamespace as NS

    a, b, c, d = (NS(rs=rs) for rs in ("40", "30", "20", "10"))
    fails = NS(trigger_elev=110.0, bottom_elev=100.0, weir_coef=2.6, bottom_width_ft=50.0, left_slope=1.0, right_slope=1.0)
    pl = NS(pool_inflow=(np.zeros(2), np.array([100.0, 500.0])), breach=None, side_inflows={}, others=[(("River", "Reach", "29"), fails)])
    sc, more = NS(sections=[a, b, c, d], nodes=[NS(rs="29", up=b)]), road_tables.ROOM
    above, below = road_tables.most(sc, [pl], [NS(rs="40", up=a), NS(rs="20", up=c)])
    assert above == 500.0 * more and below == pytest.approx(more * (500.0 + road_tables.through(fails, 110.0 + road_tables.OVER_FT))) and below > 5000
    assert road_tables.most(sc, [pl]) == [500.0 * more]  # at that dam itself only what comes from above


def test_a_flood_without_a_breach_stays_below_the_end_of_a_table():
    """From the last point of a bridge's table HEC-RAS draws straight up to its highest level. FEMA's 100-year flow came exactly there at two bridges in Nebraska (NE01690) and stood 3.8 and 3.7 ft too high above them, over
    a mile of the river. What a breach is counted with is far more than it lets go."""
    from types import SimpleNamespace as NS

    q = np.array([0.0, 6000.0])
    sc, up = NS(sections=[NS(rs=rs) for rs in ("40", "30", "20")], nodes=[]), NS(rs="30")
    held = NS(pool_inflow=(60, np.array([3.0])), breach=None, side_inflows={"30": (60, q)}, others=[])
    fails = NS(pool_inflow=(60, q), pool_start_elev=0.0, breach=NS(trigger_elev=20.0, bottom_elev=0.0, weir_coef=2.6, bottom_width_ft=60.0, left_slope=1.0, right_slope=1.0), side_inflows={}, others=[])
    assert road_tables.most(sc, [held], [NS(up=up)])[0] >= 1.15 * 6003.0
    assert road_tables.most(sc, [held, fails], [NS(up=up)]) == [road_tables.dam_flow(fails)]


def ras1d_level(x, q):
    """Steady flow at a section with the ground's own fall."""
    from openeap.hec.ras1d import _hydraulics

    z, _, k, _ = _hydraulics(x, 150.0)
    return float(np.interp(q / 0.004**0.5, k, z))


def test_the_weir_equation_over_a_road():
    level = road_tables.over_road(np.array([0.0, 100.0]), np.array([50.0, 50.0]), 2.6 * 100 * 8**1.5, 2.6)
    assert level == pytest.approx(58, abs=0.05)


def test_a_wrong_table_is_made_again_with_other_points(banks, fake, monkeypatch):  # noqa: F811
    run, _ = answer(banks, method="1d", roads="blocked")
    seen, said = [], []

    def curve(k):
        q, z = smooth(k)
        seen.append((k.rs, k.most))
        if k.rs == seen[0][0] and k.most == seen[0][1]:  # with the first largest flow one point comes out 9 ft too high, and the table holds that level
            z = z.copy()
            z[8:] = np.maximum(z[8:], z[8] + 9.0)
        return q, z

    smooth = fake_ras.road_curve
    monkeypatch.setattr(fake_ras, "road_curve", curve)
    ras_model.run_model(run, said.append, PROG, http=object())
    again = [x for x in said if "ft too high. Running it again" in x]
    assert len(again) == 1 and "State Hwy 9" in again[0]
    mine = [m for rs, m in seen if rs == seen[0][0]]
    assert mine[-1] == pytest.approx(1.35 * mine[0], rel=0.06)
    assert len({m for rs, m in seen if rs == seen[1][0]}) == 1  # the other roads keep theirs
    prj = ras_model.model_folder(run, "1d") / "openeap.g01"
    assert f"BC HTab MaxFlow={mine[-1]:.0f}" in prj.read_text()


def stays_wrong(monkeypatch):
    """The first road's table gets the same wrong level whatever its points are."""
    smooth, seen = fake_ras.road_curve, []

    def curve(k):
        q, z = smooth(k)
        seen.append(k.rs)
        if k.rs == seen[0]:
            z = z.copy()
            z[8:-1] = np.maximum(z[8:-1], z[8] + 9.0)
            z[-1] = max(z[-1], z[-2] + 5.0)
        return q, z

    monkeypatch.setattr(fake_ras, "road_curve", curve)


def test_a_given_table_brings_no_more_tries_with_other_points(monkeypatch):
    """A flood gets four of those. They cost a run each, a road that OpenEAP can not give a table to has none left after them."""
    from types import SimpleNamespace as NS

    monkeypatch.setattr(road_tables, "resize", lambda sc, k, q: vars(k).update(most=q, given=()))
    a, b, weir = (NS(rs=rs, way=None, inline=rs == "100", top_up=ROAD, most=90000.0, high=120.0, given=()) for rs in ("500", "300", "100"))
    t, tries = its_table((22, 29))[0], road_tables.Tries(NS(nodes=[a, b, weir], valley=[], no_own=set()), left=1)
    then = lambda k: [how for _, how, _ in tries.next([(k, [replace(s, of=replace(t, rs=k.rs)) for s in t.steps()], 6.0)])]  # noqa: E731
    assert then(a) == ["with other points in that table"] and then(a) == [road_tables.GIVEN] == then(b) and then(weir) == [] and tries.left == 0
    assert [len(k.given) for k in (a, b, weir)] == [1, 1, 0] and weir.most == 90000.0


def test_a_table_that_stays_wrong_goes_into_the_model_without_that_part(banks, fake, monkeypatch):  # noqa: F811
    """The same level comes back with other points, so it is HEC-RAS's way with this road, and more of them would not help. HEC-RAS takes a table from the geometry file."""
    run, _ = answer(banks, method="1d", roads="blocked")
    stays_wrong(monkeypatch)
    said = []
    meta = ras_model.run_model(run, said.append, PROG, http=object())
    again = [x for x in said if "ft too high. Running it again" in x]
    assert ["without that part of it" in x for x in again] == [False, True] and all("State Hwy 9" in x for x in again)  # in the first flood. The others have it
    prj = ras_model.model_folder(run, "1d") / "openeap.g01"
    k = fake["built"].scene.nodes[0]
    assert prj.read_text().count("BC Use User HTab Curves=-1") == 1 and len(k.given) == 1 and not road_tables.wrong_steps(*fake_ras.given(prj, k.rs).T)
    assert not any("still holds" in x for x in meta["notes"])
    told, = (x for x in meta["notes"] if "user curves" in x)
    assert told.startswith("State Hwy 9") and re.search(r"from [\d,]+ to [\d,]+ cfs, about \d\.\d ft too high", told) and told.endswith("the change does nothing.")
    assert "the levels rise as those over a weir with the road's profile, up to the next right one. Whoever changes" in told


def test_hec_ras_does_not_get_through_with_a_table_from_the_model(banks, fake, monkeypatch):  # noqa: F811
    run, _ = answer(banks, method="1d", roads="blocked")
    stays_wrong(monkeypatch)
    said, hec = [], ras_run.compute

    def compute(prog, prj, i, limit, say):
        if "BC Use User HTab Curves=-1" in prj.with_suffix(".g01").read_text():
            raise HecError("HEC-RAS did not finish the plan: Error processing geometry")
        return hec(prog, prj, i, limit, say)

    monkeypatch.setattr(ras_run, "compute", compute)
    meta = ras_model.run_model(run, said.append, PROG, http=object())
    assert sum("did not get through this flood with it" in x for x in said) == 1 and not any("Trying again with" in x for x in said)  # the next floods need not try it
    assert "BC Use User HTab Curves=-1" not in (ras_model.model_folder(run, "1d") / "openeap.g01").read_text()
    assert any("still holds the water above the road" in x for x in meta["notes"]) and not any("user curves" in x for x in meta["notes"])


def test_a_later_flood_that_does_not_get_through_with_such_a_table(banks, fake, monkeypatch):  # noqa: F811
    """The first flood ran with it, so the next one has it from the start. When no way of computing helps there, HEC-RAS gets its own table back before OpenEAP gives up."""
    run, _ = answer(banks, method="1d", roads="blocked")
    stays_wrong(monkeypatch)
    said, hec, through, runs = [], ras_run.compute, [], []

    def compute(prog, prj, i, limit, say):
        given = "BC Use User HTab Curves=-1" in prj.with_suffix(".g01").read_text()
        runs.append((i, given, [x for x in prj.with_suffix(f".p{i:02d}").read_text().splitlines() if x.startswith(("Computation Interval=", "UNET 1D Methodology="))]))
        if given and through and i not in through:
            raise HecError("HEC-RAS did not finish the plan: Unsteady Went Unstable")
        r = hec(prog, prj, i, limit, say)
        through.extend([i] if given else [])
        return r

    monkeypatch.setattr(ras_run, "compute", compute)
    meta = ras_model.run_model(run, said.append, PROG, http=object())
    back, = (n for n, x in enumerate(said) if "did not get through this flood with it" in x)
    assert any("Trying again with" in x for x in said[:back]) and not any("Trying again with" in x for x in said[back:]) and len(through) == 1
    late, = {i for i, given, _ in runs if given} - set(through)
    ways = [(given, how) for i, given, how in runs if i == late]
    assert [given for given, _ in ways[:5]] == [True] * 4 + [False] and len({str(how) for _, how in ways[:4]}) == 4 and ways[4][1] == ways[0][1]  # every other way first, and then the first one again
    assert "BC Use User HTab Curves=-1" not in (ras_model.model_folder(run, "1d") / "openeap.g01").read_text() and any("still holds the water above the road" in x for x in meta["notes"])


def test_a_table_that_stays_wrong_is_told(banks, fake, monkeypatch):  # noqa: F811
    run, _ = answer(banks, method="1d", roads="blocked")
    stays_wrong(monkeypatch)
    said = []
    monkeypatch.setattr(fake_ras, "given", lambda *a: None)  # a version of HEC-RAS that passes over the table in the file
    meta = ras_model.run_model(run, said.append, PROG, http=object())
    assert [("without that part of it" in x, "did not take it as it stands in the file" in x) for x in said if "Running it again" in x or "Going back" in x] == [(False, False), (True, False), (False, True), (False, False), (False, False)]
    assert "BC Use User HTab Curves=-1" not in (ras_model.model_folder(run, "1d") / "openeap.g01").read_text() and not any("user curves" in x for x in meta["notes"])
    told = [x for x in meta["notes"] if "still holds the water above the road" in x]
    assert told and all("State Hwy 9" in x and re.search(r"The depths behind the road are too large by up to \d\.\d ft|so its highest water there is right", x) for x in told)
    assert all(0.5 < float(re.search(r"by up to (\d\.\d) ft", x).group(1)) <= 9.0 for x in told if "by up to" in x)


def cut_off(k, share=0.2):
    """HEC-RAS's table for this road as far as that share of the flow asked for: the next level did not fit under the highest one named."""
    q, z = fake_ras.whole_curve(k)
    n = int(np.searchsorted(q, share * k.most))
    return np.r_[q[:n], 1.01 * q[n - 1]], np.r_[z[:n], k.high]


def test_a_table_that_ends_below_the_flood_is_made_again(banks, fake, monkeypatch):  # noqa: F811
    run, _ = answer(banks, method="1d", roads="blocked")
    said, first = [], {}
    monkeypatch.setattr(fake_ras, "whole_curve", fake_ras.road_curve, raising=False)
    monkeypatch.setattr(fake_ras, "road_curve", lambda k: cut_off(k) if "State Hwy 9" in k.way.road.name and k.most == first.setdefault(k.rs, k.most) else fake_ras.whole_curve(k))
    meta = ras_model.run_model(run, said.append, PROG, http=object())
    again = [x for x in said if "Past its end HEC-RAS guesses the water above the road. Running it again with other points in that table" in x]
    assert again and all(x.startswith("HEC-RAS's table for State Hwy 9") and " cfs come to it." in x for x in again)
    assert not any("HEC-RAS's table for" in n for n in meta["notes"])  # the new one holds the flood


@pytest.mark.parametrize("helps", [True, False])
def test_a_run_that_breaks_off_at_a_table_that_ends_too_early(banks, fake, monkeypatch, helps):  # noqa: F811
    """Below a dam in South Carolina (SC00100) the table of FEMA's culvert ended at 792 of 1,566 cfs, and HEC-RAS broke the run off within its first minute with every way of computing. OpenEAP tried them all, and did not name the culvert."""
    run, _ = answer(banks, method="1d", roads="blocked")
    said, first, hec, tried = [], {}, ras_run.compute, []
    ends = lambda k: "State Hwy 9" in k.way.road.name and (k.most == first.setdefault(k.rs, k.most) or not helps)  # noqa: E731
    monkeypatch.setattr(fake_ras, "whole_curve", fake_ras.road_curve, raising=False)
    monkeypatch.setattr(fake_ras, "road_curve", lambda k: cut_off(k) if ends(k) else fake_ras.whole_curve(k))

    def compute(prog, prj, i, limit, say):
        out = hec(prog, prj, i, limit, say)
        text = prj.with_suffix(f".p{i:02d}").read_text()
        tried.append((i, re.search(r"UNET 1D Methodology=(.*)", text).group(1), re.search(r"Computation Interval=(.*)", text).group(1)))
        if short := [k.rs for k in fake["built"].scene.nodes if ends(k)]:
            prj.with_suffix(f".p{i:02d}.computeMsgs.txt").write_text("*****  Warning!  Extrapolated above/beyond Rating Curve (Bridge/Culvert/etc.)  *****\n\n"
                                                                     + "".join(f"    At River   River      Reach   Below dam      R.S.   {rs}\n" for rs in short))
            raise HecError("HEC-RAS did not finish the plan: Unsteady Went Unstable")
        return out

    monkeypatch.setattr(ras_run, "compute", compute)
    if not helps:
        with pytest.raises(HecError, match=r"Unsteady Went Unstable HEC-RAS's table for State Hwy 9.* ends at [\d,]+ cfs, and up to [\d,]+ cfs come to it"):
            ras_model.run_model(run, said.append, PROG, http=object())
        return
    ras_model.run_model(run, said.append, PROG, http=object())
    assert any("Running it again with other points in that table" in x for x in said) and not any("Trying again with" in x for x in said)
    assert len({how for _, *how in map(list, tried) for how in [tuple(how)]}) <= 2  # the look's way and the flood's own: no other one for its sake


def test_single_outputs_of_an_unstable_run_ask_for_no_other_table(banks, fake):  # noqa: F811
    """In Indiana (IN00578) one output had 1.8 million cfs at a bridge where the flood had 18,000. OpenEAP made three other tables for such flows, and the flood took half an hour instead of three minutes."""
    run, _ = answer(banks, method="1d", roads="blocked")
    ras_model.run_model(run, lambda s: None, PROG, http=object())
    sc = fake["built"].scene
    k, hdf = sc.nodes[0], next((ras_model.folder(run) / "model_1d").glob("*.p01.hdf"))
    flows = np.full((60, len(sc.valley)), 100.0)
    ends = lambda q, every=1.0: [(node.rs, steps[0].hi) for node, steps, _ in road_tables.wrong(hdf, sc, q, every_min=every) if steps[0].ends]  # noqa: E731
    assert ends(flows) == []
    i = next(i for i, x in enumerate(sc.valley) if x is k.up)
    flows[30:32, i] = -1.8e9, 1.8e9
    assert ends(flows) == [] and ends(flows, 5.0) == ends(flows, np.inf) == [(k.rs, 1.8e9)]  # with a result every 5 minutes it can be a sharp flood
    flows[32, i] = 1.7e9
    assert ends(flows) == [(k.rs, 1.8e9)]  # that much stands
    assert road_tables._comes(np.array([0.0, 0.0, 9000.0, 8000.0, 7000.0, 100.0]), 1.0) == 9000.0 and road_tables._comes(np.array([5.0, 900.0]), 1.0) == 900.0  # a sharp wave right below a dam, and a steady flow


def test_a_flood_with_one_impossible_output_is_not_computed_again_for_a_table(banks, fake, monkeypatch):  # noqa: F811
    run, _ = answer(banks, method="1d", roads="blocked")
    said, read, every = [], ras1d_run.read, []

    def spiked(*a):
        r = read(*a)
        r.face_flow[len(r.t_hr) // 2] = 1e9
        every.append(round(60 * float(np.diff(r.t_hr).min()), 3))
        return r

    monkeypatch.setattr(ras1d_run, "read", spiked)
    ras_model.run_model(run, said.append, PROG, http=object())
    assert set(every) == {1.0} and not any("cfs come to it" in x for x in said)


@pytest.mark.parametrize("room, weirs, breaks", [(True, True, False), (False, False, False), (False, False, True)])
def test_a_flood_that_goes_back_to_an_earlier_run_takes_the_tables_of_that_run_along(banks, fake, monkeypatch, room, weirs, breaks):  # noqa: F811
    """In Indiana the design flood with the dam intact went back to its best run, and the model kept the bridge table of a later one. With the dam failing it ran on that, and stood 2.6 ft lower above that bridge."""
    run, _ = answer(banks, method="1d", roads="blocked")
    b, plans, prj, _ = ras_model.write_model(run, http=object())
    i = next(k for k, p in enumerate(plans, 1) if p.sid == "sdf_no_breach")
    pl, marks, said, read, compute = plans[i - 1], [], [], ras1d_run.read, ras_run.compute
    said_by_hec = prj.with_suffix(f".p{i:02d}.computeMsgs.txt")
    monkeypatch.setattr(kept_runs, "ROOM_GB", 0.0 if room else 1e9)  # whether finished floods can be kept
    monkeypatch.setattr(falls, "wanted", lambda *a: None)
    if weirs:
        falls.give(b.scene, pl, i, {b.scene.valley[3].rs: falls.Weir(2.0, 0.4)}, prj, ras_run.version_text(PROG))

    def computed(prog, prj, i, limit, say):
        marks.append(kept_tables.mark(prj, pl.geometry))
        hdf = compute(prog, prj, i, limit, say)
        said_by_hec.write_text(f"run {len(marks)}")
        if breaks and len(marks) == 3:
            raise HecError("HEC-RAS did not finish the plan: Unsteady Went Unstable.")
        return hdf

    def reads(*a):
        r = read(*a)
        r.unsolved = ras_read.Unsolved(0.4, 3.0, 0.4, 5, [1.5, 9.0, 1.9][len(marks) - 1])
        return r

    def other(self, bad, water=None):
        if len(marks) != 2:
            return []
        self.sc.nodes[0].most *= 2
        if weirs:
            falls.give(b.scene, pl, i, {}, prj, ras_run.version_text(PROG))
        return [(self.sc.nodes[0], "with other points in that table", None)]

    monkeypatch.setattr(ras_run, "compute", computed)
    monkeypatch.setattr(ras1d_run, "read", reads)
    monkeypatch.setattr(road_tables.Tries, "next", other)
    was, number = b.scene.nodes[0].most, pl.geometry
    r = ras1d_run.compute(PROG, prj, i, pl, b, [("fv", 5.0), ("fv", 1.0)], 1, said.append)
    assert len(marks) == 3 and marks[0] == marks[1] != marks[2] and r.unsolved.top_ft == 1.5 and any("OpenEAP keeps that run" in x for x in said)
    assert b.scene.nodes[0].most == was and f"BC HTab MaxFlow={was:.0f}" in prj.with_suffix(".g01").read_text() and f"BC HTab MaxFlow={2 * was:.0f}" not in prj.with_suffix(".g01").read_text()
    assert pl.geometry == number == (1 + i if weirs else 1) and kept_tables.mark(prj, number) == marks[0] and bool(b.scene.falls.get(pl.sid)) == weirs
    assert kept_runs._here(prj, i) == kept_runs.mark(PROG, prj, i) and "Computation Interval=5SEC" in prj.with_suffix(f".p{i:02d}").read_text()  # known as the results of this model, for the checks and the next start
    assert (said_by_hec.read_text() if said_by_hec.exists() else "") == ("run 1" if room else "")  # never the words about another run


@pytest.mark.parametrize("through", [True, False])
def test_the_two_design_floods_run_on_the_same_tables(banks, fake, monkeypatch, through):  # noqa: F811
    """What a failure adds is the one flood less the other. Where only the later one gets another table for a road, that difference is the table's as well."""
    run, _ = answer(banks, method="1d", roads="blocked")
    said, ran, results, left, compute, read = [], [], [], {}, ras_run.compute, ras1d_run.read

    def computed(prog, prj, i, limit, say):
        if not any("1 of 3" in x for x in said):  # a first look
            return compute(prog, prj, i, limit, say)
        ran.append((i, float(re.search(r"BC HTab MaxFlow=(\S+)", prj.with_suffix(".g01").read_text()).group(1))))
        if not through and i == 1 and results:
            raise HecError("HEC-RAS did not finish the plan: Unsteady Went Unstable.")
        hdf = compute(prog, prj, i, limit, say)
        if i == 1:
            results.append((hdf.read_bytes(), prj.with_suffix(".p01").read_bytes()))
        return hdf

    def reads(*a):
        r = read(*a)
        r.volume_error_pct = 0.001 * len(ran)  # which run the results are of
        return r

    def other(self, bad, water=None):
        left[len(ran)] = self.left
        if [i for i, _ in ran] not in ([3, 1, 2], [3, 1, 2, 2, 1]):  # the first run of the flood with the failure, and the second one of the flood without: ground beside a road that it does not reach
            return []
        self.sc.nodes[0].most *= 2
        return [(self.sc.nodes[0], "with other points in that table", None)]

    monkeypatch.setattr(ras_run, "compute", computed)
    monkeypatch.setattr(ras1d_run, "read", reads)
    monkeypatch.setattr(road_tables.Tries, "next", other)
    meta = ras_model.run_model(run, said.append, PROG, http=object())
    model, was = ras_model.folder(run) / "model_1d", ran[0][1]
    told, = [x for x in said if "needed another of HEC-RAS's tables for" in x]
    assert "Running that one once more with the same table, so that the two can be compared" in told and fake["built"].scene.nodes[0].way.road.name in told
    assert ran[:5] == [(3, was), (1, was), (2, was), (2, 2 * was), (1, 2 * was)] and (ran[5:] == [(1, 4 * was)] if through else {i for i, _ in ran[5:]} == {1})
    assert fake["built"].scene.nodes[0].most == 2 * was and f"BC HTab MaxFlow={2 * was:.0f}" in (model / "openeap.g01").read_text()  # as the flood with the failure left it
    same = (model / "openeap.p01.hdf").read_bytes(), (model / "openeap.p01").read_bytes()
    assert same == results[-1] and len(results) == (3 if through else 1) and not (model / "openeap.p01.first").exists()
    assert any("OpenEAP keeps the results from before" in x for x in said) != through and any("are not the same in the" in x for x in meta["notes"]) != through
    assert meta["summary"]["sdf_no_breach"]["volume_error_pct"] == (0.006 if through else 0.002) and meta["summary"]["sdf"]["volume_error_pct"] == 0.004
    assert all((k > 4) == (n == 0) for k, n in left.items() if k)  # no other tables than those of the flood with the failure


def test_which_tables_end_too_early():
    t = road_tables.Table("a culvert", "9", np.array([0.0, 784.0, 792.0]), np.array([256.2, 261.93, 267.7]))
    assert road_tables.ends_early(t, 792.0) is None and road_tables.ends_early(None, 1305.0) is None
    s = road_tables.ends_early(t, 1305.0)
    assert (s.lo, s.hi, s.level, s.ends) == (792.0, 1305.0, 261.93, True) and s.matters(1305.0) and s.at_peak(1305.0)  # the last level that HEC-RAS found, not the end of the way up to thousands of feet
    k = Bridge({(False, 0): [(792.0, 1305.0, 261.93, road_tables.ENDS_FT, None, True)], (True, 0): [(792.0, 1305.0, 261.93, road_tables.ENDS_FT, None, True)]})
    out, bad = tried(road_tables.Tries(None), 1305.0, k)
    assert out == [[(False, 0)], [(True, 0)], [(True, 1)]] and not bad  # the energy equation alone, then other points


class Bridge:
    """One of FEMA's, with the wrong steps that each of its tables has: (energy equation alone, times its points were moved): [(lo, hi, level, over)]."""

    def __init__(self, each, first=(960.9, 4e5)):
        self.rs, self.each, self.first = "5", each, first
        self.up, self.down = SimpleNamespace(theirs=theirs(False), table=first), None

    @property
    def state(self):
        return self.up.theirs.alone, round((self.up.table[0] - self.first[0]) / 5.0)

    @property
    def beside(self):
        return self.up.theirs, self.down

    @beside.setter
    def beside(self, x):
        self.up.theirs, self.down = x

    def more(self, times, level=None, water=None, deep=False):
        if not self.up.theirs.alone:
            self.up.theirs = theirs(True)
            return "with the energy equation alone"
        self.up.table = (self.up.table[0] + 5.0, times * self.up.table[1])
        return "with other points"


def theirs(alone):
    return SimpleNamespace(alone=alone, over=False, past=None, drowned=False, flat=False)


def test_a_table_is_held_against_femas_flood_in_steady_flow():
    """Below a dam in Nevada (NV00147) HEC-RAS's table had FEMA's 7,709 cfs 3 ft too high above a bridge deep under water, and no level in it stood still. The levels were FEMA's for miles, but 3 ft too high above that bridge."""
    q = np.array([0.0, 4000.0, 8000.0])
    t = road_tables.Table("a bridge", "9", q, np.array([90.0, 96.0, 100.0]), [(q, np.array([tail, tail + 1.0, tail + 3.0])) for tail in (98.0, 102.0)])
    at = lambda above, below=(100.0, 8000.0), roads=1: SimpleNamespace(beside=(SimpleNamespace(known=above, after=[["a road"]] * roads), below and SimpleNamespace(known=below)))  # noqa: E731
    s = road_tables.against_steady(t, at((100.6, 8000.0)), 5000.0)
    assert (s.lo, s.hi, s.level, s.steady) == (8000.0, 8000.0, 103.0, 100.6) and s.over_ft == pytest.approx(2.4) and not t.steps()
    assert road_tables.against_steady(t, at((105.0, 8000.0)), 5000.0).over_ft == pytest.approx(2.0)  # too low counts as well
    assert road_tables.against_steady(t, at((103.0 - 0.9 * road_tables.KNOWN_FT, 8000.0)), 5000.0) is None  # as good as the same
    for k, peak in ((at((100.6, 8000.0)), 3000.0), (at((100.6, 8100.0)), 8000.0), (at((100.6, 8000.0), roads=2), 8000.0), (at(None), 8000.0), (at((100.6, 8000.0), None), 8000.0), (at((100.6, 8000.0), None), 8000.0)):
        assert road_tables.against_steady(t, k, peak) is None  # a small flood, more than the table holds, two roads in one place, nothing to hold it against
    assert road_tables.against_steady(None, at((100.6, 8000.0)), 8000.0) is None


def tried(tries, peak, *roads):
    """The states of the roads at each run of one flood."""
    out = []
    while len(out) < 12:
        out.append([k.state for k in roads])
        bad = []
        for k in roads:
            steps = [road_tables.Step(*x) for x in k.each.get(k.state, ())]
            if steps := [s for s in steps if s.matters(peak)]:
                bad.append((k, steps, max(s.over_ft * (1.0 if s.at_peak(peak) else 0.25) for s in steps)))
        if not (new := tries.next(sorted(bad, key=lambda x: -x[2]))):
            return out, bad
        if new[0][2] is None:
            out.append("back")
    raise AssertionError(out)


def test_each_road_ends_with_the_best_of_its_tables():
    """A bridge in Kansas, at the peak of 126,154 cfs: FEMA's equations 6.8 ft off at 25,442 cfs, the energy equation alone 0.7 ft at the peak, and with other points the first step was there again. OpenEAP stopped with that one."""
    kansas = {(False, 0): [(25442, 41021, 949.6, 6.8)], (True, 0): [(102650, 155783, 956.3, 0.7)], (True, 1): [(25486, 40137, 949.6, 6.3), (99544, 156766, 956.1, 0.8)]}
    out, bad = tried(road_tables.Tries(None), 126154.0, k := Bridge(kansas))
    assert out == [[(False, 0)], [(True, 0)], [(True, 1)], "back", [(True, 0)]] and bad[0][2] == 0.7  # the step at 100,000 cfs comes back with other points: HEC-RAS's way
    assert k.up.table == (960.9, 4e5)
    chance = lambda n: [(3000.0 * 1.3**n, 9000.0, 940.0, 2.0)]  # noqa: E731 (never at the same flow)
    out, _ = tried(road_tables.Tries(None), 8000.0, Bridge({(False, 0): chance(0), (True, 0): chance(1), (True, 1): chance(2)}))
    assert out == [[(False, 0)], [(True, 0)], [(True, 1)], [(True, 2)]]  # the first table without one stays
    always = {(False, 0): [(1000.0, 9000.0, 940.0, 2.0)], **{(True, n): [(1300.0 * 1.3**n, 9000.0, 940.0, 2.0)] for n in range(6)}}
    always[(True, 1)] = [(3300.0, 9000.0, 930.0, 0.9)]
    out, _ = tried(road_tables.Tries(None), 8000.0, Bridge(always))
    assert out == [[(False, 0)], [(True, 0)], [(True, 1)], [(True, 2)], [(True, 3)], "back", [(True, 1)]]  # no more than TRIES others, and the best of them
    same = {(a, n): [(505.0, 7362.0 * 1.06**n, 976.7, 1.7)] for a in (False, True) for n in range(9)}
    out, _ = tried(road_tables.Tries(None), 6000.0, Bridge(same))
    assert out == [[(False, 0)], [(True, 0)], [(True, 1)]]  # as good as the others, so the flood is not computed once more
    assert tried(road_tables.Tries(None, 0), 126154.0, Bridge(kansas))[0] == [[(False, 0)]]  # a first look


def test_a_road_with_a_good_table_keeps_it_while_another_one_gets_new_ones():
    a = Bridge({(False, 0): [(3000, 9000, 940.0, 2.0)], (True, 0): [(5000, 9000, 944.0, 3.0)], (True, 1): [(4000, 9000, 942.0, 2.5)]})
    b = Bridge({(False, 0): [(3000, 9000, 840.0, 1.0)]})
    b.rs = "9"
    out, bad = tried(road_tables.Tries(None), 8000.0, a, b)
    assert out == [[(False, 0), (False, 0)], [(True, 0), (True, 0)], [(True, 1), (True, 0)], [(True, 2), (True, 0)]] and not bad


def test_a_blocked_road_as_a_weir_starts_with_the_river_low_above_it(banks):  # noqa: F811
    run, _ = answer(banks, method="1d", roads="blocked")
    keys = [k.way.road.key for k in ras_model.write_model(run, http=object())[0].scene.nodes]
    b, plans, prj, _ = ras_model.write_model(run, http=object(), weirs={keys[1]})
    k, = (x for x in b.scene.nodes if x.weir)
    first = [ras1d_files.first_flows(b.scene, p)[road_tables.at(b.scene, k)] for p in plans]
    assert k is b.scene.nodes[1] and k.way.road.key == keys[1] and k.outlet[1][1] == pytest.approx(min(first), abs=0.01) and k.outlet[2][1] >= 1.1 * max(first) - 0.01
    text = prj.with_suffix(".g01").read_text().splitlines()
    kinds = {x.split(",")[1].strip(): x.split("=")[1].split(",")[0].strip() for x in text if x.startswith("Type RM Length L Ch R = ")}
    assert [kinds[x.rs] for x in b.scene.nodes] == ["3", "5", "3"] and sum(x.startswith("IW Outlet Rating Curve=") for x in text) == 1
    for i in range(1, len(plans) + 1):
        dam_, here = (x.split(",") for x in prj.with_suffix(f".u{i:02d}").read_text().splitlines() if x.startswith("Initial RRR Elev="))
        assert here[2].strip() == k.up.rs and float(here[3]) == pytest.approx(k.outlet[1][0], abs=0.02) and dam_[2].strip() == b.scene.sections[1].rs


def stretch(rise, bed=96.0, half=1000.0, bank=4.0):
    """Two cross sections 400 ft apart above a road: a channel 30 ft wide in flat ground. rise: how much higher the upper one lies."""
    sta = np.array([0.0, 1.0, half - 30.0, half - 15.0, half + 15.0, half + 30.0, 2 * half - 1.0, 2 * half])
    return [ras1d.Section(s, "", np.zeros((2, 2)), half, sta, np.array([140.0, bed + bank, bed + bank, bed, bed, bed + bank, bed + bank, 140.0]) + up, (half - 30.0, half + 30.0), [(0.0, 0.05)], (400.0,) * 3)
            for s, up in ((1000.0, rise), (1400.0, 0.0))]


def test_how_high_steady_flow_stands_above_a_road():
    """The water in the last stretch above a high road lies level with its pond. On a steep stream it stands feet higher there, and no solver is to blame for it: in New Hampshire 8 ft in 500."""
    assert road_tables.pond_over(*stretch(0.4), 5000.0, 112.0) == pytest.approx(112.0, abs=0.06)
    low, steep = road_tables.pond_over(*stretch(0.4), 5000.0, 101.0), road_tables.pond_over(*stretch(8.0), 5000.0, 101.0)
    assert low > 101.2 and steep > low + 2.5  # half of the way up to the next section
    assert road_tables.pond_over(*stretch(0.4), 20000.0, 90.0) > 100.5  # a road under the bed holds nothing: the water stands at critical depth at least


def test_a_pond_that_the_solver_holds_up_is_found(tmp_path, monkeypatch):
    import h5py

    h5py.File(tmp_path / "p.hdf", "w").close()
    crest = np.array([0.0, 2000.0]), np.array([108.0, 108.0])
    q = np.geomspace(5.0, 50000.0, 60)
    table = np.r_[0.5, 2.0, q], np.r_[97.0, 99.0, 108.0 + (q / 5200.0) ** (2 / 3)]  # the river's own flow runs through the small opening at the bottom
    monkeypatch.setattr(road_tables, "read", lambda f: {"7500": road_tables.Table("x", "7500", *table)})
    over = 108.0 + (5000.0 / 5200.0) ** (2 / 3)

    def seen(pond, rise=0.4, falls=15.0, flow=5000.0, below=85.0, later=20.0, **how):
        above, up = stretch(rise)
        down = stretch(0.0, 96.0 - falls)[1]
        k = SimpleNamespace(**{"up": up, "down": down, "rs": "7500", "shut": True, "weir": False, "top_up": crest, "way": SimpleNamespace(parts={"kind": "wall"}), **how})
        run = SimpleNamespace(wse=np.array([[97.0, 97.0, 82.0], [pond + 0.1, pond, below], [98.0, 98.0, 82.0]]), face_flow=np.array([[10.0] * 3, [flow] * 3, [later] * 3]))
        got = road_tables.held_up(tmp_path / "p.hdf", SimpleNamespace(nodes=[k], valley=[above, up, down]), run)
        assert all(n is k for n, _ in got)
        return [round(high, 1) for _, high in got]

    assert seen(over + 3.4) == [3.4] and seen(over + 0.6) == []
    assert seen(over + 3.4, falls=2.5) == [] and seen(over + 3.4, weir=True) == seen(over + 3.4, shut=False) == []  # hardly a fall; a weir already; an open road
    assert seen(over + 3.4, way=SimpleNamespace(parts={"kind": "curve"})) == []  # what somebody typed in stays
    assert seen(over + 3.4, below=over + 3.0) == []  # the water below the road holds it
    assert seen(108.2, flow=1.0) == []  # the flood does not reach the road's top
    assert seen(over + 1.6, rise=12.0) == [] and seen(over + 1.6) == [1.6]  # a steep stream
    assert seen(over + 3.4, below=over + 3.0, later=6000.0) == []  # it held it when the pond stood highest, and the largest flow came when that was gone
    assert seen(over + 3.4, later=3000.0) == [3.4] and seen(over + 3.4, later=50000.0) == []  # the flood needs that level a little later. In New York it stood highest at 42,000 cfs, and 70,000 came


def held(monkeypatch, high=3.4):
    """As if HEC-RAS held so much water too much above one of the roads as long as it is a closed bridge. Returns the models that are built."""
    built, real = [], ras1d.build
    monkeypatch.setattr(ras1d, "build", lambda *a: built.append(real(*a)) or built[-1])
    monkeypatch.setattr(road_tables, "held_up", lambda hdf, sc, r: [(k, high) for k in sc.nodes[1:2] if not k.weir])
    return built


def test_a_road_that_hec_ras_holds_too_much_water_above_becomes_a_weir(banks, fake, monkeypatch):  # noqa: F811
    """At a dam in South Carolina the pond above a blocked road stood 3.4 ft too high, and 13% of the flood's peak were missing further down."""
    run, _ = answer(banks, method="1d", roads="blocked")
    built, said = held(monkeypatch), []
    meta = ras_model.run_model(run, said.append, PROG, http=object())
    assert [[k.weir for k in b.scene.nodes] for b in built[-2:]] == [[False] * 3, [False, True, False]]
    name = built[-1].scene.nodes[1].way.road.name
    assert sum(x.startswith(f"HEC-RAS holds the water above {name} 3.4 ft higher") for x in said) == 1 and sum(n.startswith(f"{name}: this model has a weir across the river there") for n in meta["notes"]) == 1
    assert not any("Going back" in x for x in said) and not any("holds the water above" in n for n in meta["notes"])
    assert sum("peak flow at the dam" in x for x in said) == 3  # the first flood shows it, and then each of them is computed once


@pytest.mark.parametrize("why", ["it breaks off", "it swings"])
def test_where_hec_ras_does_not_get_through_with_the_weir_the_bridge_comes_back(banks, fake, monkeypatch, why):  # noqa: F811
    run, _ = answer(banks, method="1d", roads="blocked")
    built, said, hec, tried = held(monkeypatch), [], ras_run.compute, []
    weir = lambda: any(k.weir for k in built[-1].scene.nodes)  # noqa: E731

    def compute(prog, prj, i, limit, say):
        if weir():
            tried.append(i)
            if why == "it breaks off":
                raise HecError("HEC-RAS did not finish the plan: Unsteady Went Unstable")
        return hec(prog, prj, i, limit, say)

    monkeypatch.setattr(ras_run, "compute", compute)
    if why == "it swings":
        monkeypatch.setattr(ras1d_run, "swings", lambda pl: (1.3 if weir() else 0.0, 4))
        monkeypatch.setattr(ras1d_run, "sparse", lambda pl, scene, closest_ft: None)
    meta = ras_model.run_model(run, said.append, PROG, http=object())
    assert len(tried) == 2 and not weir()  # with both intervals, and with no other solver for its sake
    name = built[-1].scene.nodes[1].way.road.name
    assert sum("Going back to a closed bridge there" in x for x in said) == 1 and not any("this model has a weir across the river" in n for n in meta["notes"])
    told = [n for n in meta["notes"] if f"HEC-RAS holds the water above {name} about 3.4 ft higher" in n]
    assert len(told) == 3 and all("the flood below it can be too small" in n for n in told)  # in each run
    assert not any("not stable with" in n for n in meta["notes"])  # the bridge runs as it did before


def test_the_checks_name_both_troubles_in_anybodys_model():
    c = Case(kind="1d", s=np.array([0.0, 5000.0, 10000.0]), t=np.arange(4.0), flow=np.ones((4, 3)), level=np.ones((4, 3)))
    c.mesh = {"stations": ["300", "200", "100"], "roads": [{"rs": "150", "s_ft": 5200.0, "table_cfs": 151000.0, "flow_cfs": 26000.0, "top_ft": 1262.7, "step": [966, 15138, 1226.9, 10.1]},
                                                          {"rs": "120", "s_ft": 8000.0, "table_cfs": 1022.0, "flow_cfs": 26000.0, "top_ft": 1222.0, "step": None}]}
    z = signs.signs(c)
    assert z["roads.table_over"] > 0.3 and z["roads.table_room"] == pytest.approx(np.log(1022 / 26000))
    found = {f.id: f for f in checks.examine(c, z)}
    assert {"road_table_step", "road_table_short"} <= set(found)
    assert "river station 150" in found["road_table_step"].says and "1,226.9" in found["road_table_step"].says.replace("1226.9", "1,226.9")
    assert "right below that" not in found["road_table_step"].says
    assert "ends at 1,0" in found["road_table_short"].says and "26,000 cfs" in found["road_table_short"].says


def two_lines(path, up, down, method=1, still=(), above=()):
    """A file of HEC-RAS with one bridge. up, down: ([(station, ground)] of the section on that side, [(station, level)] of the road there). method: 1 pressure and weir flow, 0 the energy equation. HEC-RAS's own "Method" is another thing (it is 0 at most of FEMA's bridges).
    still: (from, to, elevation, permanent) of ineffective areas in the lower section; above: in the upper one."""
    import h5py

    place, count = [("River", "S16"), ("Reach", "S16"), ("RS", "S8")], ["US BR Weir Profile (Index)", "US BR Weir Profile (Count)", "DS BR Weir Profile (Index)", "DS BR Weir Profile (Count)"]
    with h5py.File(path, "w") as f:
        for name, k in (("Geometry/Cross Sections/Station Elevation Values", 0), ("Geometry/Structures/Profile Data", 1)):
            f[name] = np.vstack([up[k], down[k]]).astype("f4")
        f["Geometry/Cross Sections/Station Elevation Info"] = np.array([(0, len(up[0])), (len(up[0]), len(down[0]))], "i4")
        f["Geometry/Cross Sections/Attributes"] = np.array([(b"Creek", b"Upper", b"200"), (b"Creek", b"Upper", b"100")], place)
        if still or above:
            f["Geometry/Cross Sections/Ineffective Info"] = np.array([(0, len(above)), (len(above), len(still))], "i4")
            f["Geometry/Cross Sections/Ineffective Blocks"] = np.array([*above, *still], [("Left Sta", "f4"), ("Right Sta", "f4"), ("Elevation", "f4"), ("Permanent", "u1")])
        f["Geometry/Structures/Attributes"] = np.array([(b"Creek, Upper (150)", b"Creek", b"Upper", b"200", b"Creek", b"Upper", b"100")],
                                                       [("Groupname", "S40"), *((f"{s} {k}", t) for s in ("US", "DS") for k, t in place)])
        f["Geometry/Structures/Table Info"] = np.array([(0, len(up[1]), len(up[1]), len(down[1]))], [(k, "i4") for k in count])
        f["Geometry/Structures/Bridge Coefficient Attributes"] = np.array([(0, 0, not method)], [(k, "i4") for k in ("Structure ID", "Method", "Use High Standard Step")])
    return h5py.File(path, "r")


def test_a_road_of_which_hec_ras_counts_only_a_part_is_found(tmp_path):
    """Tried with HEC-RAS 6.6: a road 1,000 ft long above a valley 400 ft wide lets as much over as one of 400 ft."""
    from openeap.expert.case import _part_of_road

    long = ([(0, 100), (1000, 100)], [(0, 120), (1000, 120)])
    with two_lines(tmp_path / "a.hdf", long, ([(0, 95), (400, 95)], [(0, 120), (400, 120)])) as f:
        lines = road_tables.crests(f)["Creek, Upper (150)"]
    p = _part_of_road(lines, 1.0, 124.0, 100.0)
    assert p["cfs"] == pytest.approx(2.6 * 400 * 8) and p["whole_cfs"] == pytest.approx(2.6 * 1000 * 8) and (p["ft"], p["whole_ft"]) == (400, 1000)
    assert p["high_ft"] == pytest.approx(4 - 4 * 0.4 ** (2 / 3), abs=0.02)
    assert _part_of_road(lines, 1.0, 124.0, 123.0) is None  # the water below the road holds the water above it
    assert _part_of_road(lines, 1 / 0.3048, 124.0 / 0.3048, 100.0 / 0.3048)["high_ft"] == pytest.approx(p["high_ft"] / 0.3048, rel=0.01)
    # the road runs on below, but over ground that is higher than its crest
    with two_lines(tmp_path / "b.hdf", long, ([(0, 95), (700, 95), (701, 130), (1000, 130)], long[1])) as f:
        assert _part_of_road(road_tables.crests(f)["Creek, Upper (150)"], 1.0, 124.0, 100.0)["ft"] == pytest.approx(700, abs=1)
    # ineffective areas below the road: a permanent one takes its share up to its level, the other kind all of it until the water stands above its level
    for n, (still, cfs) in enumerate((((0, 500, 122, 1), 500 * 8 + 500 * 2**1.5), ((0, 500, 130, 1), 500 * 8), ((0, 500, 122, 0), None), ((0, 500, 125, 0), 500 * 8), ((0, 500, 119, 1), None),
                                      ((0, 500, np.nan, 0), 500 * 8), ((0, 500, np.nan, 1), 500 * 8))):  # without a level it never carries flow
        with two_lines(tmp_path / f"e{n}.hdf", long, long, still=[still]) as f:
            q = _part_of_road(road_tables.crests(f)["Creek, Upper (150)"], 1.0, 124.0, 100.0)
        assert q is None if cfs is None else q["cfs"] == pytest.approx(2.6 * cfs, rel=0.005)
        with two_lines(tmp_path / f"o{n}.hdf", long, long, above=[still]) as f:  # and so do those above it. In Arkansas OpenEAP's own model had one 100 ft over a road that bends up the valley
            p = _part_of_road(road_tables.crests(f)["Creek, Upper (150)"], 1.0, 124.0, 100.0)
        assert p is None if cfs is None else (p["cfs"], p["whole_cfs"], p["high_ft"]) == pytest.approx((q["cfs"], 2.6 * 1000 * 8, q["high_ft"]), rel=0.005)
    with two_lines(tmp_path / "c.hdf", long, long) as f:
        assert _part_of_road(road_tables.crests(f)["Creek, Upper (150)"], 1.0, 124.0, 100.0) is None
    with two_lines(tmp_path / "d.hdf", long, ([(0, 95), (400, 95)], [(0, 120), (400, 120)]), method=0) as f:
        assert road_tables.crests(f) == {} and list(road_tables.crests(f, every=True)) == ["Creek, Upper (150)"]
    with h5py.File(tmp_path / "d.hdf", "r+") as f:  # a table knows the crest of its road, whatever counts the flow over it
        for name in ("Creek, Upper (150)", "Creek, Upper (90)"):
            f[f"Geometry/Structures/Property Tables/{name}/Info"], f[f"Geometry/Structures/Property Tables/{name}/Values"] = np.array([[0, 3]]), np.array([[0, 100.0], [10, 110], [20, 121]])
        assert {k: t.crest for k, t in road_tables.read(f).items()} == {"150": 120.0, "90": np.inf}


LOW = ([(0, 90), (1000, 90)], [(0, 120), (400, 100), (600, 100), (1000, 120)])  # a valley, and a road across it with a low part of 200 ft
CUT_OFF = [(0.0, 90.0), (60.0, 98.0), (130.0, 115.4), (270.0, 120.8), (790.0, 126.3), (1129.0, 154.8)]  # about what HEC-RAS had for New Circle Road


def weir(level):
    """What that road lets over by the weir formula, foot by foot."""
    return 2.6 * float((np.clip(level - np.interp(np.arange(1000.0), *np.array(LOW[1], float).T), 0, None) ** 1.5).sum())


def table_of(path, curve, unit=1.0):
    """HEC-RAS's table for that road as OpenEAP reads it from a file. unit: of the model, in feet."""
    two = tuple([(a / unit, b / unit) for a, b in k] for k in LOW)
    two_lines(path, two, two).close()
    with h5py.File(path, "r+") as f:
        g = "Geometry/Structures/Property Tables/Creek, Upper (150)"
        f[f"{g}/Info"], f[f"{g}/Values"] = np.array([[0, len(curve)]]), np.array([(q / unit**3, z / unit) for q, z in curve])
    with h5py.File(path, "r") as f:
        return road_tables.read(f)["150"]


def test_a_road_that_lets_hardly_any_water_over_is_found(tmp_path):
    """At a highway in Lexington, Kentucky (KY00209) HEC-RAS cut the table off at 1,129 cfs. The flood of a dam failure stood 21 ft over the road's low part, 260 cfs went on, and everything below the highway looked dry. What came to the
    road stayed within its table, so the check for tables that end too early had nothing to say."""
    t = table_of(tmp_path / "cut.hdf", CUT_OFF)
    assert t.crest == 100.0 and road_tables.ends_early(t, 260.0) is None and not t.steps()
    assert road_tables.shut_off(t, 121.2) == pytest.approx((309.7, weir(121.2)), rel=0.01) and weir(121.2) > 100_000
    assert road_tables.shut_off(t) == road_tables.shut_off(t, 140.0) == pytest.approx((790.0, weir(126.3)), rel=0.01)  # past the last level that HEC-RAS found the table says nothing
    assert road_tables.shut_off(t, 101.5) is None  # the flood hardly reaches the road
    metre = 1 / 0.3048
    assert road_tables.shut_off(table_of(tmp_path / "metres.hdf", CUT_OFF, metre), 121.2 / metre, metre) == pytest.approx((309.7, weir(121.2)), rel=0.02)
    right = [(0.0, 90.0), *((weir(z), z) for z in (101.0, 104.0, 110.0, 115.0, 120.0))]
    assert road_tables.shut_off(table_of(tmp_path / "right.hdf", right)) is None
    half = table_of(tmp_path / "half.hdf", [(0.44 * q, z) for q, z in right])  # the least at a road that HEC-RAS counts as it should, 22 ft under a flood in Kentucky
    assert road_tables.shut_off(half) is None
    end = table_of(tmp_path / "end.hdf", [*right, (1.01 * weir(120.0), 145.0), (1.02 * weir(120.0), 146.0)])  # wrong at its end only, which a small flood does not reach
    assert road_tables.shut_off(end) is not None and road_tables.shut_off(end, 119.0) is None
    assert road_tables.shut_off(None) is None and road_tables.shut_off(road_tables.Table("a road", "9", t.q, t.z)) is None  # a file that lacks the road's crest


def test_a_flood_that_stops_at_a_road_is_told(banks, fake, monkeypatch):  # noqa: F811
    run, _ = answer(banks, method="1d", roads="blocked")
    said, tops, whole = [], {}, fake_ras.road_curve

    def curve(k):
        q, z = whole(k)
        road = np.interp(np.arange(k.top_up[0][0], k.top_up[0][-1]), *k.top_up)
        road = tops[f"River, Below dam ({k.rs})"] = road - road.min() + k.up.low + 2.0  # low enough for every made-up flood to run over it
        return q, road.min() + (6 if "State Hwy 9" in k.way.road.name else 1) * (z - z[0])  # its table holds the flood, with the water far too high

    monkeypatch.setattr(fake_ras, "road_curve", curve)
    monkeypatch.setattr(road_tables, "crests", lambda f, every=False: {n: (None, None, z) for n, z in tops.items()} if every else {})
    meta = ras_model.run_model(run, said.append, PROG, http=object())
    again = [x for x in said if "So hardly any of the flood gets over that road. Running it again with other points in that table" in x]
    assert again and all(x.startswith("HEC-RAS's table for State Hwy 9") for x in again)
    told = [x for x in meta["notes"] if "however high the flood stands above it" in x]
    assert all("hardly any water over State Hwy 9" in x and "the places below it get hardly any of the flood" in x and "Use 2D for this dam." in x for x in told)
    assert {x.split(" run HEC-RAS")[0] for x in told} == {"In the sunny-day breach", "In the design flood, dam intact", "In the design flood breach"} and len(set(told)) == len(told)
    assert len(again) <= 2 * len(told)  # once in the first look and once in the run: another table with the same fault, and it stays as it is


def test_the_checks_name_a_road_that_lets_hardly_any_water_over():
    c = Case(kind="1d", s=np.array([0.0, 5000.0, 10000.0]), t=np.arange(4.0), flow=np.ones((4, 3)), level=np.ones((4, 3)))
    road = {"rs": "150", "s_ft": 5200.0, "table_cfs": 1129.0, "flow_cfs": 260.0, "top_ft": 994.7, "step": None, "part": None, "under": None, "shut": {"table_cfs": 260.0, "crest_cfs": 37669.0, "over_ft": 21.2}}
    c.mesh = {"stations": ["300", "200", "100"], "roads": [road]}
    asked = lambda: [f for f in checks.examine(c, signs.signs(c)) if f.id == "road_part"]  # noqa: E731
    one, = asked()
    assert one.severity == "wrong" and "hardly any water over the road at river station 150 (0.98 miles below the dam)" in one.says and "holds 260 cfs there" in one.says and "lets 37,700 cfs over" in one.says
    assert "stands 21.2 ft over the lowest point of the road" in one.says and one.fixes is not None and one.places[0].says == "0.95 miles below the dam (river station 200)"
    c.along["path_s"], c.mesh["path_rs"] = np.array([0.0, 5000.0, 5200.0, 5260.0, 10000.0]), ["300", "200", "150.5", "149.5", "100"]  # the section above the road is none of the measured ones
    assert asked()[0].places[0].says == "0.98 miles below the dam (river station 150.5)"
    road["shut"] = None
    assert not asked()


def test_the_checks_ask_about_a_road_that_counts_only_in_part():
    c = Case(kind="1d", s=np.array([0.0, 5000.0, 10000.0]), t=np.arange(4.0), flow=np.ones((4, 3)), level=np.ones((4, 3)))
    road = {"rs": "150", "s_ft": 5200.0, "table_cfs": 151000.0, "flow_cfs": 39100.0, "top_ft": 1262.7, "step": None, "part": {"whole_cfs": 51000.0, "cfs": 38600.0, "whole_ft": 1327.0, "ft": 826.0, "high_ft": 1.1}}
    c.mesh = {"stations": ["300", "200", "100"], "roads": [road]}
    asked = lambda: [f for f in checks.examine(c, signs.signs(c)) if f.id == "road_part"]  # noqa: E731
    one, = asked()
    assert one.severity == "check" and "only 826 ft of the road at river station 150 (0.98 miles below the dam)" in one.says and "over 1,327 ft of it" in one.says
    assert "38,600 cfs" in one.says and "51,000 cfs" in one.says and one.fixes is not None
    road["part"]["ft"] = 1327.0  # as long, but FEMA's section has ground there that carries no flow up to a level above the road (IA02944 in Iowa). It said "only 975 ft of the road ..., and the flood runs over 975 ft of it"
    one, = asked()
    assert "runs over 1,327 ft of the road at river station 150" in one.says and "as if the road stood higher there" in one.says and "only 1,327 ft" not in one.says
    road["flow_cfs"] = 390000.0  # nearly all of the flood goes through the bridge
    assert not asked()
    road.update(flow_cfs=39100.0, part=None)
    assert not asked()


def test_the_checks_tell_how_high_the_pond_above_a_road_stands_where_the_stream_falls():
    c = Case(kind="1d", s=np.array([0.0, 5000.0, 10000.0]), t=np.arange(4.0), flow=np.ones((4, 3)), level=np.ones((4, 3)))
    pond = {"pond_ft": 492.1, "written_ft": 484.7, "falls_ft": 22.1, "high_ft": 3.4, "flow_cfs": 11000.0}
    road = {"rs": "150", "s_ft": 5200.0, "table_cfs": 151000.0, "flow_cfs": 11000.0, "top_ft": 1262.7, "step": None, "part": None, "under": pond}
    c.mesh = {"stations": ["300", "200", "100"], "roads": [road, {**road, "rs": "120", "under": {**pond, "written_ft": 480.0, "high_ft": 0.2}}]}
    asked = lambda: [f for f in checks.examine(c, signs.signs(c)) if f.id == "fall_under_road"]  # noqa: E731
    one, = asked()  # the pond that stands too high comes first
    assert one.severity == "check" and "river station 150 (0.98 miles below the dam) HEC-RAS writes 7.4 ft less water than stands there" in one.says and "bed falls 22.1 ft under this road" in one.says
    assert "stands 3.4 ft higher than 11,000 cfs over this road need" in one.says and "the flood further down can be too small" in one.says and one.fixes is not None
    pond.update(high_ft=0.4, falls_ft=0.3)
    c.mesh["roads"].pop()
    one, = asked()
    assert one.severity == "note" and "OpenEAP goes by the pond" in one.says and "bed falls" not in one.says and "over this road need" not in one.says
    road["under"] = None
    assert not asked()


def test_a_wrong_level_at_small_flows_only_gets_a_note():
    """At a dam in Kansas a road's table was 4 ft too high from 371 to 598 cfs, and the flood there was twenty times larger. Four more runs did not cure it."""
    low = road_tables.Step(371, 598, 1240.8, 4.2)
    assert not low.matters(12000) and low.matters(2500) and not low.matters(300)
    c = Case(kind="1d", s=np.array([0.0, 5000.0]), t=np.arange(4.0), flow=np.ones((4, 2)), level=np.ones((4, 2)))
    assert low.at_peak(600) and not low.at_peak(2500)
    for flow, severity in ((12000.0, "note"), (2500.0, "wrong")):
        c.mesh = {"stations": ["300", "200"], "roads": [{"rs": "150", "s_ft": 5200.0, "table_cfs": 30000.0, "flow_cfs": flow, "top_ft": 1262.7, "step": [low.lo, low.hi, low.level, low.over_ft]}]}
        z = signs.signs(c)
        one, = (f for f in checks.examine(c, z) if f.id == "road_table_step")
        assert one.severity == severity and ("before the flood comes" in one.says) == (severity == "note") == (z["roads.table_over"] == 0)


def test_a_flood_that_ends_right_below_a_wrong_level_is_asked_about():
    """With the water below the road at 579.6 ft the 586.2 ft above it are 6.6 ft too high at most, however far the table is off."""
    c = Case(kind="1d", s=np.array([0.0, 5000.0, 10000.0]), t=np.arange(4.0), flow=np.ones((4, 3)), level=np.tile([590.0, 586.2, 579.6], (4, 1)))
    for flow, off, high, severity in ((93233.0, 10.1, 6.6, "wrong"), (87400.0, 1.3, 1.3, "check"), (111000.0, 10.3, 6.6, "wrong")):
        c.mesh = {"stations": ["300", "200", "100"], "roads": [{"rs": "150", "s_ft": 5200.0, "table_cfs": 214161.0, "flow_cfs": flow, "top_ft": 586.5, "step": [93340.0, 214161.0, 586.45, 10.3], "off_ft": off}]}
        z = signs.signs(c)
        one, = (f for f in checks.examine(c, z) if f.id == "road_table_step")
        assert one.severity == severity and z["roads.table_over"] > 0 and f"stands up to {high:.1f} ft too high" in one.says
        assert ("right below that" in one.says) == ("keeps the flow from growing past it" in one.says) == (flow < 93340)
    c.level[:, 2] = 586.0  # the water below the road stands as high, so its table holds nothing back
    one, = (f for f in checks.examine(c) if f.id == "road_table_step")
    assert one.severity == "note"


@pytest.mark.parametrize("stands, severity", [(1248.0, "note"), (1240.9, "wrong")])
def test_water_that_is_backed_up_from_below_does_not_come_by_the_wrong_level(stands, severity):
    """In HEC's own dam break a bridge's table is 4 ft too high up to the flood's peak flow, but the river below holds the water another 7 ft higher."""
    t, s = np.linspace(0, 12, 121), np.arange(0.0, 20001.0, 1000.0)
    flow = np.repeat(500 + 9500 * np.exp(-((t - 5) / 2) ** 2)[:, None], len(s), axis=1)
    c = Case(kind="1d", t=t, s=s, flow=flow, level=np.full(flow.shape, 1230.0))
    c.level[60, 5] = stands
    c.along.update(path_s=s, path_bed=1230.0 - s / 200, width=np.full(len(s), 300.0))
    c.mesh = {"stations": [str(int(20000 - x)) for x in s], "roads": [{"rs": "14900", "s_ft": 5000.0, "table_cfs": 30000.0, "flow_cfs": 10000.0, "top_ft": 1262.7, "step": [6000.0, 9800.0, 1240.8, 4.2]}]}
    one, = (f for f in checks.examine(c) if f.id == "road_table_step")
    assert one.severity == severity and ("7.2 ft above that, because the water below the road backs it up" in one.says) == (severity == "note")


def test_a_wrong_level_that_the_flood_grows_past_counts_by_the_water_it_holds_back():
    """In HEC's own example of a dam break a bridge's table stands 4 ft too high from 108,000 to 166,000 cfs, and the flood there reaches 326,000 cfs and lasts for days."""
    t, s = np.arange(0.0, 48.1, 0.5), np.linspace(0.0, 60000.0, 61)

    def seen(hours, peak=326000.0, slope=0.0006):
        c = Case(kind="1d", s=s, t=t, flow=np.repeat(1000.0 + peak * np.exp(-(((t - 20.0) / hours) ** 2))[:, None], len(s), axis=1))
        c.level = np.where(s < 59500.0, 574.9, 565.0) * np.ones_like(c.flow)
        c.along.update(path_s=s, path_bed=600.0 - slope * s, width=np.full(len(s), 3000.0))
        c.mesh = {"stations": [str(k) for k in range(len(s))], "roads": [{"rs": "21324", "s_ft": 59500.0, "table_cfs": 601000.0, "flow_cfs": peak, "top_ft": 590.0, "step": [108321, 166177, 574.8, 4.0]}]}
        one, = (f for f in checks.examine(c) if f.id == "road_table_step")
        return one

    one = seen(6.0)
    assert one.severity == "note" and "where the table is right again" in one.says and "less than 2%" in one.says
    assert seen(0.02).severity == "wrong"  # a flood of a few minutes has to fill that first
    high = seen(6.0, peak=150000.0)
    assert high.severity == "wrong" and "stands up to 4.0 ft too high" in high.says  # the flood is highest right there


def test_the_first_flows_of_a_run_are_read_from_its_flow_file(banks):  # noqa: F811
    from openeap.expert.texts import first_flows

    run, _ = answer(banks, method="1d", roads="blocked")
    b, plans, _, _ = ras_model.write_model(run, http=object())
    got = first_flows(ras1d_files.flow(b.scene, plans[0], "6.60"))
    q = ras1d_files.first_flows(b.scene, plans[0])
    assert got[0]["river"] == "River" and got[0]["flow"] == pytest.approx(q[0], rel=0.01) and got[-1]["flow"] == pytest.approx(q[-1], rel=0.01)


def test_the_profile_of_a_road_is_as_long_as_its_line():
    """HEC-RAS refuses a connection whose weir profile and line differ by more than a foot."""
    gr = G.Ground(np.fromfunction(lambda r, c: 100.0 + 0.01 * c, (80, 80)), 0.0, 800.0, 10.0, 2248)
    for line in ([[55.0, 400.0], [702.3, 431.9]], [[60.0, 90.0], [333.3, 305.1], [741.7, 700.2]]):
        p = np.array(line)
        x, z = road_ground.profile(gr, p)
        assert x[0] == 0 and x[-1] == pytest.approx(np.hypot(*np.diff(p, axis=0).T).sum(), abs=0.06) and len(x) == len(z)


def test_a_long_road_has_no_more_points_than_hec_ras_takes(banks, monkeypatch):  # noqa: F811
    """"Weir data has more than 500 points the station elevation points. There is a limit of 500 points.": HEC-RAS refused every model of a dam in Arkansas, because of a railroad with a crest miles long."""
    x = np.arange(0.0, 20001.0, 10.0)
    z = 318.0 + np.cumsum(np.random.default_rng(3).normal(0.0, 0.15, len(x)))
    few = np.array(road_files.simple(x, z, 0.1, [7003.3]))
    assert len(np.array(road_files.LineString(np.c_[x, z]).simplify(0.1).coords)) > 700 and len(few) <= 498 and few[0, 0] == 0.0 and few[-1, 0] == 20000.0 and 7003.3 in few[:, 0]
    assert np.abs(np.interp(x, *few.T) - z).max() < 0.5
    assert road_files.simple(x[:200], z[:200]) == [(float(a), round(float(b), 2)) for a, b in road_files.LineString(np.c_[x, z][:200]).simplify(0.1).coords]  # a short one follows the lidar as before
    # a bridge under such a road: its deck too, which has to be shut down to below the ground beside the opening
    measured(banks, roads="each")
    run, s = answer(banks, road_state_hwy_9="structure", road_state_hwy_9_kind="bridge", road_bank_at_mile_1_72="blocked", road_test_railway="blocked")
    k = next(k for k in ras_scene.build(run, s, http=object()).scene.links if k.way.parts.get("kind") == "bridge")
    ground = np.c_[x, z - 15.0 + 3.0 * np.sin(x / 37.0)]
    made, deck = [], road_files.deck
    monkeypatch.setattr(road_files, "deck", lambda *a: made.append(deck(*a)) or made[-1])
    rows = road_files.connection(replace(k, sta=x, z=z, at=7003.3, above=ground, below=ground - [0.0, 1.0], line=np.array([[0.0, 0.0], [20000.0, 0.0]])))
    st, hi, lo = (np.array(q) for q in made[0])
    count = [int(r.split(",")[4]) for r, before in zip(rows[1:], rows) if before.startswith("Conn BR: Deck")]
    beside = np.abs(x - 7003.3) > k.way.parts["width_ft"] / 2
    assert count == [len(st)] and len(st) <= 500 and np.abs(np.interp(x, st, hi) - z).max() < 0.5 and (np.interp(x[beside], st, lo) < ground[beside, 1] - 1.0).all()
    assert all(int(r.split("=")[1].split(",")[-1]) <= 500 for r in rows if " SE=" in r)
    # a stream that crosses the road at an angle: 110 ft up the valley its bed lies 60 ft beside the opening, and the ground in front of the opening is a bank. The opening still starts at the bed
    wide, bed, sta = k.way.parts["width_ft"], min(k.low), np.arange(0.0, 1000.0, 5.0)
    bank = np.c_[sta, np.where(np.abs(sta - 560.0) < 30.0, bed, bed + 12.0)]
    rows = road_files.connection(replace(k, sta=sta, z=np.full(len(sta), bed + 20.0), at=500.0, above=bank, below=bank, line=np.array([[0.0, 0.0], [995.0, 0.0]])))
    i = next(i for i, r in enumerate(rows) if r.startswith("Conn BR: XS SE=1"))
    v = []
    while not rows[i + 1].startswith("Conn"):
        i, v = i + 1, v + [float(rows[i + 1][j:j + 8]) for j in range(0, len(rows[i + 1]), 8)]
    in_front = np.interp(np.linspace(500 - wide / 2 + 1, 500 + wide / 2 - 1, 9), v[::2], v[1::2])
    assert in_front.max() <= bed + 0.51 and np.interp(300.0, v[::2], v[1::2]) > bed + 11.0


def test_a_bridge_is_no_longer_than_its_opening_and_the_road_goes_on_beside_it(banks):  # noqa: F811
    """HEC-RAS takes one level below a whole connection. Along a long road the water in the fields kept the bridge from passing its flow. The road beside it is blocked like any other one."""
    measured(banks, roads="each")
    run, s = answer(banks, road_state_hwy_9="structure", road_state_hwy_9_kind="bridge", road_bank_at_mile_1_72="blocked", road_test_railway="blocked")
    b = ras_scene.build(run, s, http=object())
    k = next(k for k in b.scene.links if k.way.how == "structure")
    beside = [q for q in b.scene.links if q.way.road.key == k.way.road.key and q is not k]
    pairs = lambda q: set(cKDTree(b.scene.cells).query((q.line[:-1] + q.line[1:]) / 2, 2)[1].ravel())  # noqa: E731
    assert beside and all(q.way.how == "wall" and not q.drowned and not pairs(q) & pairs(k) for q in beside)  # HEC-RAS lets no weir share a cell with a bridge
    # nothing flows through a face on top of the road's fill, so the fill is out of the opening. The road's own profile goes on over it
    gr, part = b.ground, road_files.LineString(k.line)
    under = [float(gr.at(np.array(part.interpolate(k.at + d).coords))[0]) for d in np.linspace(-0.4, 0.4, 7) * k.way.parts["width_ft"]]
    assert max(under) < max(k.low) + 1.5 and np.interp(k.at, k.sta, k.z) > max(k.low) + 8.0
    u = np.arange(0.0, 2001.0, 100.0)
    long = replace(k, line=np.c_[u, 0.0 * u], sta=u, z=900.0 + u / 100.0, at=1010.0, above=np.c_[u, 0.0 * u], below=np.c_[u, 0.0 * u])
    rows = np.array([[x, y] for x in np.arange(50.0, 2000.0, 100.0) for y in (-150.0, -50.0, 50.0)])
    left, right, bridge = road_files.short([replace(long, name="2 SW Wanamaker R")], 100.0, rows)  # cut off at 16 letters
    half = k.way.parts["width_ft"] / 2 + 100.0
    a, z = bridge.line[0, 0], bridge.line[-1, 0]
    assert a <= 1010.0 - half < a + 100.0 and z - 100.0 < 1010.0 + half <= z and bridge.at == 1010.0 - a and bridge.name == "2 SW Wanamaker R"
    assert left.line[-1, 0] == a and right.line[0, 0] == z and len({left.name, right.name, bridge.name}) == 3 and max(len(x.name) for x in (left, right, bridge)) <= 16
    assert np.interp(1010.0 - a, bridge.sta, bridge.z) == pytest.approx(910.1) and left.z[-1] == bridge.z[0] and right.z[0] == bridge.z[-1]
    assert all("Conn OverFlow Method 2D=False" in road_files.connection(q) for q in (left, bridge))
    # where the road bends right beside the bridge, one cell lies on two of its sides
    bent = replace(long, line=np.r_[np.c_[u[u <= z], 0.0 * u[u <= z]], [[z, -100.0]], np.c_[u[u > z], np.full((u > z).sum(), -100.0)]])
    bent = replace(bent, sta=np.r_[0.0, np.cumsum(np.hypot(*np.diff(bent.line, axis=0).T))], z=np.full(len(bent.line), 910.0))
    left, right, bridge = road_files.short([bent], 100.0, rows)
    assert np.array_equal(right.line[0], [z, -100.0]) and np.array_equal(bridge.line[-1], [z, 0.0]) and np.array_equal(left.line[-1], bridge.line[0])


def test_a_blocked_road_lets_the_rivers_own_flow_through(banks):  # noqa: F811
    """Without a way out for it, the flow a 1D model needs in the river filled the ground above a blocked bank before the flood came."""
    run, _ = answer(banks, method="1d", roads="blocked")
    b, plans, prj, _ = ras_model.write_model(run, http=object())
    for k in b.scene.nodes:
        wide, tall = k.leak
        bed = max(k.up.bed, k.down.bed)
        height = float(k.top_up[1].min()) - bed
        first = min(ras1d_files.first_flows(b.scene, pl)[road_tables.at(b.scene, k)] for pl in plans)
        assert k.stands == pytest.approx(min(max(0.1 * height, 1.5), 3.0)) and 4 <= wide <= road_tables.WIDEST_FT and tall >= max(1.3 * k.stands, 2.0) - 0.06  # higher than the water in it: that runs through freely
        for x in (k.up, k.down):
            at = np.linspace(x.mid - wide / 2, x.mid + wide / 2, 200)
            assert 3.0 * wide * np.mean(np.clip(bed + k.stands - np.interp(at, x.sta, x.z), 0, None) ** 1.5) >= 0.95 * first
        flood = road_tables.dam_flow(next(p for p in plans if p.sid == "sunny_day"))
        assert road_files.LEAK_FLOW * wide * tall * (64.4 * height) ** 0.5 < 0.06 * flood  # what leaks through while the road stands under water is small
        assert any(x.startswith("BR Coef=") and ",0.34,0.34," in x for x in road_files.node(k))  # one coefficient for both of HEC-RAS's formulas, or the level above the road jumps


def test_the_leak_of_a_blocked_road_is_measured_on_the_ground_of_the_creek():
    """Below a dam in Oklahoma the creek is a narrow V. A quarter of the opening was left in it, that part lay under the creek's own water, and the pond above the road was full before the flood."""
    flat, v = ([-200.0, -30.0, -29.0, 29.0, 30.0, 200.0], [120.0, 110.0, 100.0, 100.0, 110.0, 120.0]), ([-200.0, -8.0, 0.0, 8.0, 200.0], [120.0, 106.0, 100.0, 106.0, 120.0])
    at = lambda s, z: SimpleNamespace(sta=np.array(s), z=np.array(z), bed=100.0, mid=0.0)  # noqa: E731
    road = lambda up, down: SimpleNamespace(up=at(*up), down=at(*down), top_up=(np.array([-200.0, 200.0]), np.array([117.0, 117.0])))  # noqa: E731
    wide, tall, deep = road_tables.leak(road(flat, flat), 20.0)
    assert (wide, deep) == (4.0, pytest.approx(1.7)) and tall == pytest.approx(1.3 * 1.7, abs=0.06)
    for q in (20.0, 70.0):
        wide, tall, deep = road_tables.leak(road(flat, v), q)
        x = np.linspace(-wide / 2, wide / 2, 400)
        assert 3.0 * wide * np.mean(np.clip(deep - 0.75 * np.abs(x), 0, None) ** 1.5) >= 0.97 * q and tall >= 1.3 * deep - 0.06  # the V lets it through, too
    assert deep > 3.0 and road_tables.leak(road(flat, flat), 9000.0)[0] == road_tables.WIDEST_FT
    # where the river stands deep below the road by itself, the opening lies under its water and stays small: one that reached above 9 ft of it let 616 cfs through a closed road in Nebraska
    for q, water in ((5.0, 109.0), (20.0, 106.0), (20.0, 125.0)):
        wide, tall, deep = road_tables.leak(road(flat, v), q, water=water)
        x = np.linspace(-wide / 2, wide / 2, 400)
        lets = road_files.LEAK_FLOW * wide * np.mean(np.clip(tall - 0.75 * np.abs(x), 0, None)) * (64.4 * road_tables.PRESS_FT) ** 0.5
        assert q * 0.98 <= lets < max(1.6 * q, 10.0) and deep == pytest.approx(water - 100.0 + road_tables.PRESS_FT) and tall <= 3.0


def test_the_opening_of_a_road_stands_in_the_stream_not_in_lower_ground_beside_it(banks):  # noqa: F811
    """Below a dam in Ohio the sections beside a railroad ended in lower ground half a mile from the stream, and HEC-RAS refused an opening that lay under the stream's bed."""
    from openeap.hec.ras1d import _fill

    run, _ = answer(banks, method="1d", roads="blocked")
    b, _, _, _ = ras_model.write_model(run, http=object())
    k = b.scene.nodes[0]
    beds, stands = [x.bed for x in (k.up, k.down)], road_tables.standing(k)
    for x in (k.up, k.down):
        x.z = np.r_[x.z[:-1], x.bed - 12.0]
        assert x.low == x.bed - 12.0
    assert [x.bed for x in (k.up, k.down)] == beds and road_tables.standing(k) == stands
    lines = road_files.node(k)
    n = int(lines[5].split(",")[4])
    lows = " ".join(lines[6 + 2 * -(-n // 10): 6 + 3 * -(-n // 10)]).split()
    assert max(map(float, lows)) == pytest.approx(max(beds) + k.leak[1], abs=0.02)
    # and before the run starts, the river fills such ground to the very end of the section, as far as the ridge before it keeps the river away
    x = k.up
    x.ineffective = [(x.sta[-3], x.sta[-1], x.bed + 9.0)]
    ridge = x.z[(x.sta >= x.banks[1]) & (x.sta < x.sta[-1])].max()
    _fill(x, x.bed + 2.0)
    assert x.low == pytest.approx(x.bed) and x.z[-1] == pytest.approx(min(x.bed + 2.0, ridge - 0.1))


def test_road_names_that_hec_ras_takes():
    """HEC-RAS 6.2: "the connection name has fore slashes(/) in it", and the model does not start."""
    from types import SimpleNamespace as NS

    names = ["Norbeck Rd / State Hwy 28", "E West Hwy / State Hwy 410", "W Beach Dr NW", "Calle Peñón, Ramal 2", "St. Mary's Rd", "/ I-495", "東", "Co Rte 28/7", "O'Brien Rd (Co. 5)", "Old " + "/" * 30]
    made = [road_files.link_name(i, NS(road=NS(name=n))) for i, n in enumerate(names, 1)]
    assert made[:9] == ["1 Norbeck Rd - S", "2 E West Hwy - S", "3 W Beach Dr NW", "4 Calle Penon Ra", "5 St. Mary's Rd", "6 - I-495", "7", "8 Co Rte 28-7", "9 O'Brien Rd Co."]
    assert len(set(made)) == len(names) and not any(set("/,") & set(x) or len(x) > 16 for x in made)


def test_the_river_stands_a_little_higher_above_a_blocked_road(banks):  # noqa: F811
    from openeap.hec.ras1d import low_water

    run, _ = answer(banks, method="1d", roads="blocked")
    b, _, _, _ = ras_model.write_model(run, http=object())
    out = b.scene.valley
    i = next(n for n, x in enumerate(out) if x is b.scene.nodes[0].up)
    free, held = (low_water(out, lambda s: 100.0, 0.004, held=h) for h in (None, {i: out[i].low + 5.0}))
    assert held[i] == pytest.approx(out[i].low + 5.0, abs=0.06) and (held[:i + 1] >= free[:i + 1] - 0.3).all() and np.allclose(held[i + 1:], free[i + 1:])


def test_a_geometry_is_known_again_whenever_it_was_written(tmp_path):
    """HEC-RAS's tables of closed roads take minutes, and runs on the same ground can share them. The times that stand in every geometry file must not keep them from it."""
    from openeap.hec import kept_tables

    prj, marks = tmp_path / "openeap.prj", []
    for when, n in (("10:23:05", "0.035"), ("10:41:18", "0.035"), ("10:41:18", "0.35")):
        prj.with_suffix(".g01").write_bytes(f"Type RM Length L Ch R = 1 ,29108   ,400,400,400\r\nNode Last Edited Time=Dec/25/2026 {when}\r\n#Mann= 1 , 0 , 0\r\n       0   {n}       0\r\n".encode())
        marks.append(kept_tables.mark(prj))
    assert marks[0] == marks[1] != marks[2]
    assert not kept_tables.have(prj) and not kept_tables.take(prj)
    kept_tables.keep(prj)  # without HEC-RAS's own file there is nothing to keep, and nothing breaks
    assert not kept_tables.have(prj)
    for i in range(kept_tables.KEEP + 3):
        prj.with_suffix(".g01").write_text(f"#Mann= {i}\n")
        prj.with_suffix(".g01.hdf").write_text(f"tables {i}")
        kept_tables.keep(prj)
    assert kept_tables.have(prj) and len(list((tmp_path / kept_tables.FOLDER).iterdir())) == kept_tables.KEEP
    prj.with_suffix(".g01.hdf").unlink()
    assert kept_tables.take(prj) and prj.with_suffix(".g01.hdf").read_text() == f"tables {kept_tables.KEEP + 2}"
