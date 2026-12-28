"""The tables HEC-RAS makes of the roads in a 1D model: large enough for the flood, without a wrong level, and looked at in anybody's model."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree

import fake_ras
from openeap.expert import checks, signs
from openeap.expert.case import Case
from openeap.hec import ras1d, ras1d_files, ras1d_run, ras_model, ras_run, ras_scene, road_files, road_ground, road_tables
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


def test_a_table_that_stays_wrong_is_told(banks, fake, monkeypatch):  # noqa: F811
    run, _ = answer(banks, method="1d", roads="blocked")
    smooth, seen, said = fake_ras.road_curve, [], []

    def curve(k):
        q, z = smooth(k)
        seen.append(k.rs)
        if k.rs == seen[0]:
            z = z.copy()
            z[8:] = np.maximum(z[8:], z[8] + 9.0)
        return q, z

    monkeypatch.setattr(fake_ras, "road_curve", curve)
    meta = ras_model.run_model(run, said.append, PROG, http=object())
    assert sum("ft too high. Running it again" in x for x in said) == 3  # once for each flood. The same level comes back, so it is HEC-RAS's way with this road, and more runs would not help
    told = [x for x in meta["notes"] if "still holds the water above the road" in x]
    assert told and all("State Hwy 9" in x and "too large by as much" in x for x in told)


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
    assert "ends at 1,0" in found["road_table_short"].says and "26,000 cfs" in found["road_table_short"].says


def two_lines(path, up, down, method=1, still=(), above=()):
    """A file of HEC-RAS with one bridge. up, down: ([(station, ground)] of the section on that side, [(station, level)] of the road there). method: 1 pressure and weir flow, 0 the energy equation.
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
        f["Geometry/Structures/Bridge Coefficient Attributes"] = np.array([(0, method)], [("Structure ID", "i4"), ("Method", "i4")])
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
    for n, (still, cfs) in enumerate((((0, 500, 122, 1), 500 * 8 + 500 * 2**1.5), ((0, 500, 130, 1), 500 * 8), ((0, 500, 122, 0), None), ((0, 500, 125, 0), 500 * 8), ((0, 500, 119, 1), None))):
        with two_lines(tmp_path / f"e{n}.hdf", long, long, still=[still]) as f:
            q = _part_of_road(road_tables.crests(f)["Creek, Upper (150)"], 1.0, 124.0, 100.0)
        assert q is None if cfs is None else q["cfs"] == pytest.approx(2.6 * cfs, rel=0.005)
        with two_lines(tmp_path / f"o{n}.hdf", long, long, above=[still]) as f:  # and so do those above it. In Arkansas OpenEAP's own model had one 100 ft over a road that bends up the valley
            p = _part_of_road(road_tables.crests(f)["Creek, Upper (150)"], 1.0, 124.0, 100.0)
        assert p is None if cfs is None else (p["cfs"], p["whole_cfs"], p["high_ft"]) == pytest.approx((q["cfs"], 2.6 * 1000 * 8, q["high_ft"]), rel=0.005)
    with two_lines(tmp_path / "c.hdf", long, long) as f:
        assert _part_of_road(road_tables.crests(f)["Creek, Upper (150)"], 1.0, 124.0, 100.0) is None
    with two_lines(tmp_path / "d.hdf", long, ([(0, 95), (400, 95)], [(0, 120), (400, 120)]), method=0) as f:
        assert road_tables.crests(f) == {}


def test_the_checks_ask_about_a_road_that_counts_only_in_part():
    c = Case(kind="1d", s=np.array([0.0, 5000.0, 10000.0]), t=np.arange(4.0), flow=np.ones((4, 3)), level=np.ones((4, 3)))
    road = {"rs": "150", "s_ft": 5200.0, "table_cfs": 151000.0, "flow_cfs": 39100.0, "top_ft": 1262.7, "step": None, "part": {"whole_cfs": 51000.0, "cfs": 38600.0, "whole_ft": 1327.0, "ft": 826.0, "high_ft": 1.1}}
    c.mesh = {"stations": ["300", "200", "100"], "roads": [road]}
    asked = lambda: [f for f in checks.examine(c, signs.signs(c)) if f.id == "road_part"]  # noqa: E731
    one, = asked()
    assert one.severity == "check" and "only 826 ft of the road at river station 150 (0.98 miles below the dam)" in one.says and "over 1,327 ft of it" in one.says
    assert "38,600 cfs" in one.says and "51,000 cfs" in one.says and one.fixes is not None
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
        c.level = np.ones_like(c.flow)
        c.along.update(path_s=s, path_bed=600.0 - slope * s, width=np.full(len(s), 3000.0))
        c.mesh = {"stations": [str(k) for k in range(len(s))], "roads": [{"rs": "21324", "s_ft": 59500.0, "table_cfs": 601000.0, "flow_cfs": peak, "top_ft": 590.0, "step": [108321, 166177, 574.8, 4.0]}]}
        one, = (f for f in checks.examine(c) if f.id == "road_table_step")
        return one

    one = seen(6.0)
    assert one.severity == "note" and "where the table is right again" in one.says and "less than 2%" in one.says
    assert seen(0.02).severity == "wrong"  # a flood of a few minutes has to fill that first
    assert seen(6.0, peak=150000.0).severity == "wrong"  # the flood is highest right there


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
