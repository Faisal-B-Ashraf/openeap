"""The tables HEC-RAS makes of the roads in a 1D model: large enough for the flood, without a wrong level, and looked at in anybody's model."""

import numpy as np
import pytest

import fake_ras
from openeap.expert import checks, signs
from openeap.expert.case import Case
from openeap.hec import ras1d_files, ras_model, road_files, road_ground, road_tables
from openeap.hec import ground as G
from test_hec_models import PROG, dam, fake  # noqa: F401 - the fixtures
from test_research import researched  # noqa: F401 - the fixture
from test_roads import answer, banks  # noqa: F401 - the fixture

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
    assert all(x.lasts for x in beside) and sum(x.lasts for x in b.scene.valley) == len(beside)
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
    assert sum("ft too high. Running it again" in x for x in said) >= road_tables.TRIES
    told = [x for x in meta["notes"] if "still holds the water above the road" in x]
    assert told and all("State Hwy 9" in x and "too large by as much" in x for x in told)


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

def test_a_blocked_road_lets_the_rivers_own_flow_through(banks):  # noqa: F811
    """Without a way out for it, the flow a 1D model needs in the river filled the ground above a blocked bank before the flood came."""
    run, _ = answer(banks, method="1d", roads="blocked")
    b, plans, prj, _ = ras_model.write_model(run, http=object())
    for k in b.scene.nodes:
        wide, tall = k.leak
        height = float(k.top_up[1].min()) - max(k.up.bed, k.down.bed)
        first = min(ras1d_files.first_flows(b.scene, pl)[road_tables.at(b.scene, k)] for pl in plans)
        assert wide >= 4 and tall == pytest.approx(0.8 * min(0.25 * height, 5.0), abs=0.06)
        assert 3.0 * wide * (tall / 0.8) ** 1.5 >= 0.98 * first
        flood = road_tables.dam_flow(next(p for p in plans if p.sid == "sunny_day"))
        assert 0.5 * wide * tall * (64.4 * height) ** 0.5 < 0.06 * flood  # what leaks through while the road stands under water is small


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


def test_the_river_stands_a_little_higher_above_a_blocked_road(banks):  # noqa: F811
    from openeap.hec.ras1d import low_water

    run, _ = answer(banks, method="1d", roads="blocked")
    b, _, _, _ = ras_model.write_model(run, http=object())
    out = b.scene.valley
    i = next(n for n, x in enumerate(out) if x is b.scene.nodes[0].up)
    free, held = (low_water(out, lambda s: 100.0, 0.004, held=h) for h in (None, {i: out[i].low + 5.0}))
    assert held[i] == pytest.approx(out[i].low + 5.0, abs=0.06) and (held[:i + 1] >= free[:i + 1] - 0.3).all() and np.allclose(held[i + 1:], free[i + 1:])


def test_road_names_that_hec_ras_takes():
    """HEC-RAS 6.2: "the connection name has fore slashes(/) in it", and the model does not start."""
    from types import SimpleNamespace as NS

    names = ["Norbeck Rd / State Hwy 28", "E West Hwy / State Hwy 410", "W Beach Dr NW", "Calle Peñón, Ramal 2", "St. Mary's Rd", "/ I-495", "東"]
    made = [road_files.link_name(i, NS(road=NS(name=n))) for i, n in enumerate(names, 1)]
    assert made == ["1 Norbeck Rd - S", "2 E West Hwy - S", "3 W Beach Dr NW", "4 Calle Penon Ra", "5 St. Mary's Rd", "6 - I-495", "7"]
    assert len(set(made)) == len(names) and not any(set("/,") & set(x) or len(x) > 16 for x in made)
