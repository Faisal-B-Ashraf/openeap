"""Other dams on the stream that fail too, inside the HEC-RAS model: found in the lidar, dug, filled, broken and reported.
A made-up dam stands across the valley 8,000 ft below the test dam. HEC-RAS itself is stood in for (fake_ras.py)."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import test_research as TR
from openeap.expert import checks, fixes
from openeap.expert.finding import Finding
from openeap.gates import GateReport, Status
from openeap.expert import context
from openeap.hec import dams_above, ground, other_dams, other_dams_results, ras1d, ras_files, ras_model, ras_scene, road_tables, roads, session
from openeap.pipeline import Run, breach_scenarios, stage_hydraulics
from openeap.project import Project
from test_expert import wave_1d
from test_hec_models import PROG, dam, fake  # noqa: F401 - the fixtures
from test_research import researched  # noqa: F401 - the fixture

AT, TOP, POND, NOTCH = -8000.0, 245.0, 240.0, 242.5  # feet north of the test dam, the crest, the water behind it and a low place in the crest (NAVD88); the bed there is at 220
MILL = {"name": "Old Mill Dam", "include": True, "latitude": TR.LAT + AT * 0.3048 / 111_320, "longitude": TR.LON, "height_ft": 25, "max_storage_acft": 160, "normal_storage_acft": 110,
        "crest_length_ft": 480, "surface_area_acres": 12, "max_discharge_cfs": 900, "dam_type": "Earth"}


def level(x, y):
    """The test dam's valley, falling 1 ft in 100 below the dam, with a second dam and its pond."""
    walls = 0.25 * np.maximum(np.abs(x) - 150.0, 0.0)
    above = np.where(y > 60, np.maximum(330.0, 300 + walls), np.maximum(350.0 - 20.0 * np.clip((np.abs(y) - 30) / 30, 0, 1), 300 + walls))
    bed = 300.0 + 0.01 * np.minimum(y, 0.0) + walls
    below = np.maximum(bed, 350.0 - (np.abs(y) - 30) / 30 * 50)
    d = y - AT
    bank = np.where((x > 160) & (x < 200), NOTCH, TOP) - np.maximum(np.abs(d) - 10.0, 0.0) / 2.5
    z = np.where(y > -30, above, below)
    z = np.where((d > 0) & (y < -1000), np.maximum(z, POND), z)
    return np.where(np.abs(d) < 80, np.maximum(z, bank), z)


@pytest.fixture
def two(dam, monkeypatch):  # noqa: F811
    """The run of the test dam with the second one, HEC-HMS done. two(**changes of its record)."""
    def dem(area, epsg, step, http, say=lambda s: None, workers=4):
        from pyproj import Transformer

        x0, y0, x1, y1 = area.bounds
        X, Y = np.meshgrid(np.arange(x0, x1, 10.0) + 5.0, np.arange(y1, y0, -10.0) - 5.0)
        z = level(*TR.local_ft(*Transformer.from_crs(epsg, 4326, always_xy=True).transform(X.ravel(), Y.ravel()))).reshape(X.shape)
        return ground.Ground(z.astype("float32"), x0, y1, 10.0, epsg)

    monkeypatch.setattr(ground, "fetch", dem)

    def go(ras=None, more=None, **changes):
        y = yaml.safe_load(dam.path.read_text())
        y["cascade_dams"] = {"old_mill": {**MILL, **changes}, **(more or {})}
        y["models"]["ras"].update({"length_mi": 1.9, **(ras or {})})
        dam.path.write_text(yaml.safe_dump(y))
        run = dam.hms_run(dam())
        roads.measured(run, ras_scene.Reach.of(run), session.sheet(run, "ras").values(), object())
        return run

    return go


def test_the_second_dam_is_found_with_its_water_and_goes_on_the_list(two):
    run = two()
    s = session.sheet(run, "ras")
    rows = roads.measured(run, ras_scene.Reach.of(run), s.values(), object())
    mill = [r for r in rows if r.kind == "dam"]
    assert len(mill) == 1 and "old_mill" not in [x["key"] for x in roads.not_found(run)]  # two other small ones on the inventory's list are not in the ground
    r = mill[0]
    assert (r.name, r.dam["key"]) == ("Old Mill Dam", "old_mill") and r.mile == pytest.approx(1.52, abs=0.03) and r.dam["away_ft"] < 50
    assert 24.5 < r.level - r.bed < 27.5 and r.dam["water"] == pytest.approx(r.level - 5, abs=0.1) and r.dam["acres"] == pytest.approx(17.4, abs=1)
    assert r.dam["low_cfs"] == pytest.approx(2.6 * 40 * 2.5**1.5, rel=0.3)  # the notch in its top
    v = s.values()
    assert v["cascade_old_mill_spillway_cfs"] == 900 and v["cascade_old_mill_trigger_ft"] == pytest.approx(r.level, abs=0.1) and v["cascade_old_mill_storage_acft"] == 110
    assert v["cascade_old_mill_bottom_ft"] == pytest.approx(TOP - 25 - 300, abs=0.2) and v["cascade_old_mill_bottom_width_ft"] > 5
    assert not [k for k in v if k.startswith("road_") and "mill" in k]  # it is no road to be asked about


def test_a_dam_that_holds_has_no_breach_on_the_list(two):
    v = session.sheet(two(include=False), "ras").values()
    assert "cascade_old_mill_spillway_cfs" in v and "cascade_old_mill_trigger_ft" not in v and "cascade_old_mill_storage_acft" not in v


@pytest.mark.parametrize("record, said", [({}, "on record"), ({"normal_storage_acft": None}, "A third of its area times its depth")])
def test_the_lake_of_a_dam_that_holds_has_a_floor_in_a_1d_model(two, record, said):
    """At a dam in Ohio (OH00197) another one stands a mile further down. The lidar shows its lake as flat ground, so in the 1D model the river's own 6.5 cfs ran over it as a film of water an inch deep, to a rating curve that begins at that
    same level. HEC-RAS broke off there with every solver and time step, 45 minutes into the run and long before the storm."""
    run = two(ras={"method": "1d"}, include=False, **record)
    row = next(x for x in session.sheet(run, "ras").vars if x.key == "cascade_old_mill_storage_acft")
    assert row.value == (pytest.approx(17.4 * 20 / 3, rel=0.1) if record else 110) and said in row.why and row.advanced and "film of water" in row.why
    b, _ = _site(run, "1d")
    k = next(k for k in b.scene.nodes if k.way.road.kind == "dam")
    assert k.way.dam is None and "holds" in k.way.said and not k.brim
    assert 219 <= k.up.bed < POND - 12  # the ground right below the dam is at 220, less a little
    assert k.curve[0] == (pytest.approx(POND - 300, abs=0.1), 0.0)  # and the water still stands where the lidar shows it
    x, y = k.way.road.at
    assert np.nanmin(b.ground.at(np.array([[x, y + d] for d in range(60, 400, 20)]))) >= POND - 0.1  # as on the maps: they tell how deep a flood stands over the lake


def test_a_2d_model_leaves_the_lake_of_a_dam_that_holds_as_the_lidar_shows_it(two):
    """Its cells would start empty, and the flood would have to fill that lake before it goes on."""
    b, _ = _site(two(include=False), "2d")
    w = next(w for w in b.ways if w.road.kind == "dam")
    x, y = w.road.at
    assert "lake" not in w.parts and not b.scene.fills and np.nanmin(b.ground.at(np.array([[x, y + d] for d in range(60, 400, 20)]))) >= POND - 0.1


def test_a_dam_that_holds_a_full_pond_back_stays_in_a_1d_model(two, monkeypatch):
    """In South Carolina the water of the second pond stands 0.9 ft below the lowest place on its dam. OpenEAP took that dam for a road in the bed of the stream and left it out."""
    monkeypatch.setitem(globals(), "POND", 242.0)  # the notch in its top is at 242.5
    run = two(ras={"method": "1d", "cascade_old_mill_storage_acft": 0}, include=False)  # 0: its lake stays as the lidar shows it
    for spills in (True, False):  # the dam with its spillway, and a closed road in its place
        if not spills:
            monkeypatch.setattr(other_dams, "way", lambda s, run, reach, r: roads.Way(r, "wall", said="blocked", by="you"))
        b, plans, prj, _ = ras_model.write_model(run, http=object())
        k = next(k for k in b.scene.nodes if abs(k.up.s - 8000) < 400)
        assert k.brim and not k.shut and k.up.bed == pytest.approx(242.0, abs=0.3) and k.down.bed < 222
        text = prj.with_suffix(".g01").read_bytes().decode()
        part = text[text.index(f",{k.rs:<8},,,"):].split("Type RM Length")[0]
        assert "#Inline Weir SE=" in part and "Deck Dist" not in part and ("IW Outlet Rating Curve" in part) == spills
        assert min(float(q[1].min()) for q in (k.top_up, k.top_down)) > k.up.bed + 0.1


def test_the_lake_of_a_dam_below_begins_at_its_own_level_where_other_streams_join(two):
    """In Indiana a creek with 6 cfs runs into a river, and 14 miles further down stands Lake Lemon Dam. Its rating curve let out the creek's flow alone, so HEC-RAS filled that lake to the top of the dam before every flood, 16 ft too
    high."""
    run = two(ras={"method": "1d"}, include=False)
    sheet = session.sheet(run, "ras")
    reach, v = ras_scene.Reach.of(run), sheet.values()
    r = next(k for k in roads.measured(run, reach, v, object()) if k.kind == "dam")
    reach.side_streams = []
    alone = other_dams.own_flow(reach, r, v)
    sides = [{"name": "River", "river_mile": r.mile - 0.5, "mean_flow_cfs": 80.0}, {"name": "Brook", "river_mile": r.mile - 0.1, "mean_flow_cfs": 5.0},
             {"name": "Large River", "river_mile": r.mile - 0.1, "mean_flow_cfs": 900.0, "receiving_river": True}, {"name": "Below", "river_mile": r.mile + 0.4, "mean_flow_cfs": 40.0}]
    reach.side_streams = sides
    assert other_dams.own_flow(reach, r, v) == pytest.approx(alone + 85.0)  # the water of a receiving river is in the ground already, and what joins below the dam does not come to it
    curve = other_dams.way(sheet, run, reach, r).parts["curve"]
    assert curve[0][1] == 0 and curve[1][0] == pytest.approx(curve[0][0] + 0.5) and curve[1][1] == pytest.approx(1.5 * (alone + 85.0), abs=0.1)


def test_the_spillway_of_a_dam_below_is_in_a_1d_model_where_the_low_places_on_its_line_are_not(two, monkeypatch):
    """Past the end of Lake Lemon Dam the line of its crest runs over an arm of its own lake, as if 103,640 cfs got out there. That was taken off the 33,500 cfs on record for its spillway, and in the 1D model, whose cross section ends
    before the arm, the dam had no spillway at all."""
    run = two(ras={"method": "1d"}, include=False)
    measured = roads.measured

    def with_an_arm(*a, **k):
        rows = measured(*a, **k)
        for r in rows:
            if r.kind == "dam":
                r.dam["low_cfs"] = 5000
        return rows

    monkeypatch.setattr(roads, "measured", with_an_arm)
    b, plans, prj, _ = ras_model.write_model(run, http=object())
    k = next(k for k in b.scene.nodes if k.way.road.kind == "dam")
    top = k.way.road.level
    at_top = lambda curve: float(np.interp(top, *np.array(curve).T))  # noqa: E731
    river = 1.5 * k.way.parts["spillway"][-1]
    assert at_top(k.way.parts["curve"]) == pytest.approx(river, abs=1.0)  # as 2D has it, where the low places are in the ground
    over = 2.6 * float((np.clip(top + k.off - k.top_up[1], 0, None) ** 1.5 * np.gradient(k.top_up[0])).sum())
    assert 300 < over < 700 and at_top(k.curve) == pytest.approx(900 - over + river, abs=5.0)  # the 900 cfs on record, less what the notch in its crest lets over
    lines = prj.with_suffix(".g01").read_text().split(f",{k.rs:<8},,,", 1)[1].split("IW Outlet Rating Curve=", 1)[1].splitlines()
    n = int(lines[0].split(",")[0])
    numbers = [float(x[i:i + 8]) for x in lines[1:1 + -(-n // 5)] for i in range(0, len(x.rstrip()), 8)]
    assert numbers[1::2] == pytest.approx([q for _, q in k.curve], abs=0.1) and numbers[::2] == pytest.approx([z + k.off for z, _ in k.curve], abs=0.01)
    assert other_dams.beside_its_top(roads.Way(k.way.road, "wall"), *k.top_up, k.off) == []


def test_a_dam_below_that_fails_in_a_1d_model_waits_for_the_flood_at_the_level_that_this_model_has(two):
    """The level that the storm alone brings to it came from the crest line in the ground, and the 1D model has the part of it between the ends of the cross section."""
    b, _ = _site(two(ras={"method": "1d"}), "1d")
    k = next(k for k in b.scene.nodes if k.way.dam is not None)
    k.top_up = tuple(x[(k.top_up[0] > 150) & (k.top_up[0] < k.top_up[0][-1] - 150)] for x in k.top_up)  # a much shorter crest than the ground has
    high = other_dams.carries(k.way, 3000.0, b.datum, k)
    over = 2.6 * float((np.clip(high + b.datum - k.top_up[1], 0, None) ** 1.5 * np.gradient(k.top_up[0])).sum())
    assert over + float(np.interp(high, *np.array(k.curve).T)) == pytest.approx(3000.0, rel=0.01) and high > other_dams.carries(k.way, 3000.0, b.datum) + 0.2
    (_, br), = other_dams.breaches(b.scene, "sdf", b.datum, "linear", lambda mile: 3000.0, ("River", "Below dam"))
    assert br.trigger_elev - b.datum == pytest.approx(max(k.way.dam.trigger, high + other_dams.WAVE_FT), abs=0.02)


def test_a_lake_that_stands_as_high_as_its_dam_is_water(two, monkeypatch):
    """Ravine Lake in New Jersey runs over all 315 ft of its dam. Only ground below the top of the dam counted as water, so the dam was taken for a road or a bank and left out, and nothing said so."""
    monkeypatch.setitem(globals(), "POND", TOP + 0.1)
    monkeypatch.setitem(globals(), "NOTCH", TOP)
    run = two(height_ft=45)  # the lidar shows 0.6 of that, which counts only for a dam with a lake
    mill = next(r for r in roads.measured(run, ras_scene.Reach.of(run), session.sheet(run, "ras").values(), object()) if r.kind == "dam")
    assert other_dams.runs_over(mill) and mill.dam["water"] == pytest.approx(TOP + 0.1 - 300, abs=0.05) and mill.dam["acres"] > 15
    s = session.sheet(run, "ras")
    v, says = s.values(), {q.key: q.why for q in s.vars}
    assert v["cascade_old_mill_spillway_cfs"] == 0 and "the whole dam is its spillway" in says["cascade_old_mill_spillway_cfs"] and "900 cfs on record are that water" in says["cascade_old_mill_spillway_cfs"]
    assert v["cascade_old_mill_trigger_ft"] == pytest.approx(TOP + 1.1 - 300, abs=0.1) and v["cascade_old_mill_storage_acft"] == 110  # not at its top: it would fail before any flood came
    b, (plans, _) = _site(run, "2d")
    (_, br), = next(p for p in plans if p.sid == "sunny_day").others
    assert br.trigger_elev - b.datum == pytest.approx(TOP + 1.1 - 300, abs=0.1)
    monkeypatch.setattr(other_dams, "FLAT_SHARE", 1.1)  # were it no water, it would be a bank with 0.6 of the height on record
    assert "old_mill" in [x["key"] for x in roads.not_found(two(height_ft=45.5))]


def test_a_dam_that_the_lidar_does_not_show_is_named(two):
    run = two(height_ft=90)  # 25 ft is all there is
    assert "lidar shows no dam" in next(x["why"] for x in roads.not_found(run) if x["key"] == "old_mill")


def test_a_stopped_flood_where_such_a_dam_is_on_record_names_it(two, fake):  # noqa: F811
    """The troubleshooter said that OpenEAP knows no other dam at the place, with the dam on the inventory's list. And nothing said that a dam which is taken to hold is not in the model."""
    from openeap.expert import doctor

    run = two(height_ft=90, include=False)
    ras_model.run_model(run, prog=PROG, http=object())
    mile = next(x["mile"] for x in roads.not_found(run) if x["key"] == "old_mill")
    stops = lambda at, **n: Finding("flood_stopped", "check", "Something stops it.", run="sunny_day", numbers={"mile": at, "expected": 9000.0, "has": 2000.0, "road": 0.0, **n})  # noqa: E731
    here, away, foot = doctor._at_dams(run, [stops(mile + 0.02), stops(mile - 0.5), stops(mile, ground=1.0)])
    assert here.about == "old_mill" and "Old Mill Dam stands there on record" in here.says and "lidar shows no dam" in here.says and not away.about and not foot.about
    first, second = (fixes.with_fixes([f], doctor.desk(run))[0].fixes[0].label for f in (here, away))
    assert first.startswith("Check the height and the place on record") and second.startswith("Find out what stands there")
    c = next(c for c in stage_hydraulics(run).checks if c.id == "hydraulics.cascade.old_mill")
    assert c.status == Status.INFO and "don't have it as a dam" in c.message


def _site(run, method):
    s = session.sheet(run, "ras")
    b = (ras1d.build if method == "1d" else ras_scene.build)(run, s, object())
    from openeap.hec import hms_model

    return b, ras_model.make_plans(run, s.values(), b, hms_model.current(run)[0])


@pytest.mark.parametrize("method", ["2d", "1d"])
def test_its_breach_is_in_both_floods_with_a_failure(two, method):
    run = two(ras={"method": method})
    b, (plans, notes) = _site(run, method)
    way = next(w for w in b.ways if w.road.kind == "dam")
    f = way.dam
    pond = f.water
    assert pond is not None and pond.level == pytest.approx(POND, abs=0.1) and f.holds == pytest.approx(110, rel=0.03)  # the bed is dug as deep as the storage on record asks for
    z = b.ground.z[pond.rows, pond.cols]
    assert z.min() < POND - 8 and z.min() >= 219 and (POND - z).sum() * b.ground.step**2 / 43560 == pytest.approx(f.holds, rel=0.05)
    by = {p.sid: p for p in plans}
    assert [len(by[k].others) for k in ("sunny_day", "sdf", "sdf_no_breach")] == [1, 1, 0]
    name = other_dams_results.name_in(b.scene, way)
    where, br = by["sunny_day"].others[0]
    assert (where if method == "2d" else where[-1]) == name and br.trigger_elev == pytest.approx(TOP, abs=0.3) and br.bottom_elev == pytest.approx(220, abs=1.6) and not br.piping
    assert [ras_files.plan(by[k], 1, "6.60").count("Breach Loc=") for k in ("sunny_day", "sdf_no_breach")] == [2, 0]
    if method == "2d":
        assert [i.name for i in b.scene.fills] == [f"Fill {name}"[:32]] and by["sunny_day"].warmup_hr >= 2
        steps, q = by["sunny_day"].side_inflows[f"Fill {name}"[:32]]
        assert steps == 1 and q[0] > 0 and not q[1:].any() and q[0] * other_dams.RAMP * by["sunny_day"].warmup_hr * 3600 / 43560 == pytest.approx(f.holds, rel=0.01)
        at = b.ground.at(np.array([way.road.at]) + 0.0)
        assert float(at[0]) == pytest.approx(br.bottom_elev, abs=2.5)  # the breach's way is cut through the dam
    else:
        k = next(k for k in b.scene.nodes if k.way is way)
        assert k.up.bed <= br.bottom_elev and k.way.parts["kind"] == "dam" and float(np.interp(k.up.mid, *k.top_up)) == pytest.approx(TOP, abs=0.3)  # the breach's way in the ground is not in its crest


def test_a_dam_that_the_storm_alone_overtops_waits_for_the_flood(two):
    run = two(max_discharge_cfs=0)
    b, (plans, notes) = _site(run, "2d")
    way = next(w for w in b.ways if w.road.kind == "dam")
    top, high = way.road.level, other_dams.carries(way, 3000.0, b.datum)
    assert high == pytest.approx(top + (3000 / 2.6 / 480) ** (2 / 3), abs=1.0) and other_dams.carries(way, 0.5, b.datum) < top
    sunny, storm = (next(p for p in plans if p.sid == k).others[0][1].trigger_elev for k in ("sunny_day", "sdf"))
    assert storm > sunny + other_dams.WAVE_FT and way.dam.starts["sdf"] == pytest.approx(storm - b.datum, abs=0.01)
    said = [n for n in notes if "design storm alone" in n]
    assert len(said) == 1 and "Old Mill Dam" in said[0] and "It could fail earlier" in said[0]
    way.dam.waits = False
    assert other_dams.breaches(b.scene, "sdf", b.datum, "linear", lambda mile: 3000.0)[0][1].trigger_elev == pytest.approx(sunny, abs=0.01) and not other_dams.early(b.ways, "sdf", "Upper Dam")


def test_the_tables_of_roads_below_it_have_room_for_both_floods():
    br = ras_files.Breach(0, 40, 220, 1, 1, False, 0.3, 2.6, 245)
    pl = SimpleNamespace(pool_inflow=(5, np.array([100.0])), pool_start_elev=340, breach=ras_files.Breach(0, 60, 300, 1, 1, True, 0.5, 2.6, 330), side_inflows={}, others=[(("River", "Below dam", "50"), br)])
    secs = [SimpleNamespace(rs=str(x)) for x in (90, 60, 40, 20)]
    nodes = [SimpleNamespace(rs=r, up=secs[i]) for r, i in (("70", 0), ("50", 1), ("30", 2))]
    above, there, below = road_tables.most(SimpleNamespace(sections=secs, nodes=nodes), [pl])
    assert above == there == pytest.approx(road_tables.dam_flow(pl)) and below == pytest.approx(above + 2.6 * 28**1.5 * (40 + 0.8 * 28))


def test_the_runs_say_what_it_did_and_the_gate_asks(two, fake, monkeypatch):  # noqa: F811
    run = two()
    ras_model.run_model(run, prog=PROG, http=object())
    rep = stage_hydraulics(run)
    R = run.cache["ras"]
    assert R.meta["cascade_dams"] == ["old_mill"] and {r["scenario"]: r["fails"] for r in R.other_dams} == {"sunny_day": "yes", "sdf": "yes", "sdf_no_breach": "no"}
    assert not [r for r in R.roads if "Mill Dam" in r["road"]]
    sunny = next(r for r in R.other_dams if r["scenario"] == "sunny_day")
    assert sunny["over_top_ft"] == pytest.approx(1.5, abs=0.1) and 0 < sunny["breach_hr"] < sunny["peak_hr"] + 0.2 and sunny["peak_flow_cfs"] > 100
    by = {c.id: c for c in rep.checks}
    assert by["hydraulics.cascade"].status == Status.PASS and "minutes after" in by["hydraulics.cascade.old_mill"].message
    # the stand-in brings the water 1.5 ft over its top in the design flood too, and there the storm alone brings more
    assert by["hydraulics.cascade.old_mill"].value == "held under water" and "say no to" in by["hydraulics.cascade.old_mill"].message
    assert "Old Mill Dam in the sunny-day flood only" in other_dams_results.includes(R.other_dams, {"old_mill": "Old Mill Dam"}, R.scenarios)


ROW = {"scenario": "sunny_day", "key": "a", "dam": "Mill Dam", "river_mile": 1.0, "top_ft": 100.0, "highest_ft": 98.0, "over_top_ft": 0.0, "over_top_from_hr": None, "fails": "yes", "breach_hr": None, "peak_flow_cfs": 900.0,
       "peak_hr": 0.5}


@pytest.mark.parametrize("rows,status,says", [
    ([ROW], Status.WARN, "never brings its water high enough"),
    ([{**ROW, "breach_hr": 0.2, "over_top_ft": 1.0}], Status.INFO, "it fails 12 minutes after Upper Dam and 900 cfs"),
    ([{**ROW, "fails": "no", "highest_ft": 102.0, "over_top_ft": 2.0}], Status.WARN, "Does it fail too?"),
    ([{**ROW, "fails": "no"}], Status.INFO, "2.0 ft below its top and it holds"),
    ([{**ROW, "fails": "no", "scenario": "sdf_no_breach", "over_top_ft": 2.0}], Status.WARN, "even if Upper Dam holds"),
    ([{**ROW, "fails": "no", "over_top_ft": 1.2, "runs_over": "yes"}], Status.INFO, "water runs over all of it at any time"),  # no earth dam that a flood overtops
    ([{**ROW, "fails": "no", "over_top_ft": 9.0, "runs_over": "yes"}], Status.WARN, "not made for a flood so deep"),
])
def test_the_gate_about_each_dam(rows, status, says):
    rep = GateReport("hydraulics")
    other_dams_results.gate(rep, rows, {}, "Upper Dam")
    assert [c.status for c in rep.checks] == [status] and says in rep.checks[0].message


def test_the_maps_say_in_which_flood_it_fails():
    broke = {**ROW, "breach_hr": 0.2}
    both = [broke, {**broke, "scenario": "sdf"}]
    say = lambda rows: other_dams_results.includes(rows, {"a": "Mill Dam"}, ["sunny_day", "sdf"])  # noqa: E731
    assert say(both) == "Includes the cascade failure of Mill Dam."
    assert "in the sunny-day flood only" in say([broke, {**ROW, "scenario": "sdf"}])
    assert "no flood here brings its water that high" in say([ROW, {**ROW, "scenario": "sdf"}]) and say([{**ROW, "fails": "no"}]) == ""


def test_a_railway_close_by_is_not_taken_for_the_dam(monkeypatch):
    bank = other_dams.Found(SimpleNamespace(), 0.0, 268.0, 250.0, 370.0)  # 18 ft high
    monkeypatch.setattr(other_dams, "water_behind", lambda *a: None)
    assert not other_dams._like(None, bank, 30.0, 40.0) and other_dams._like(None, bank, 20.0, 40.0)
    monkeypatch.setattr(other_dams, "water_behind", lambda *a: SimpleNamespace(acres=20.0))
    assert other_dams._like(None, bank, 30.0, 40.0)  # it holds half of the water on record: the ground below it lies high


def test_the_troubleshooter_asks_about_a_dam_that_the_flood_runs_over(two, fake):  # noqa: F811
    from openeap.expert import checks, doctor

    run = two(include=False)
    ras_model.run_model(run, prog=PROG, http=object())
    stops = Finding("flood_stopped", "check", "Something stops it.", run="sunny_day", numbers={"mile": 1.55, "expected": 9000.0, "has": 2000.0})
    away = Finding("flood_stopped", "check", "Something else stops it.", run="sunny_day", numbers={"mile": 0.7, "expected": 9000.0, "has": 2000.0})
    got = doctor._at_dams(run, [stops, away])
    assert [f.id for f in got] == ["flood_stopped", "dam_overtopped"] and got[0] is away and got[1].about == "old_mill"
    assert "Old Mill Dam (mile 1.51) is taken to hold" in got[1].says and "1.5 ft deep over its top" in got[1].says
    past = next(r["peak_flow_cfs"] for r in other_dams_results.read(ras_model.results(run)) if r["scenario"] == "sunny_day")  # the number that the lines about this dam have, not one from further down
    assert f"In the sunny-day flood it holds much of the water back: 9,000 cfs come to it and {checks.cfs(past)} get past" in got[1].says
    rep = GateReport("hydraulics")
    rep.add("hydraulics.cascade.old_mill", "hydraulics", Status.WARN, "Old Mill Dam is taken to hold, but the flood runs over it.")
    doctor._lines(rep, got)
    assert [c.id for c in rep.checks] == ["hydraulics.cascade.old_mill", "expert.flood_stopped"]  # the gate asks once about each dam
    fix = fixes.with_fixes(got[1:], doctor.desk(run))[0].fixes[0]
    assert fix.label.startswith("It fails too")
    path = Path(run.project.root) / "project.yaml"
    said = session.edit(path, run, "ras", {"cascade_dams.old_mill.include": True})
    again = Run(Project.load(path), run.outdir, offline=True)
    assert said[0].endswith("does it fail too? yes") and session.sheet(again, "ras").var("cascade_dams.old_mill.include").besides == "Your answer. Until somebody answers, OpenEAP takes no."
    assert again.project.cascade_dams["old_mill"].include is True and "cascade_old_mill_trigger_ft" in session.sheet(again, "ras").values()


# ------------------------------------------------------------------ dams above this one


def _above(two, **said):
    """The test dam with Upper Dam, 3.4 miles above it, failing too."""
    return two(include=False, more={"XX00003": {"include": True, **said}})


def test_a_dam_above_that_fails_fills_the_reservoir_first(two):
    run = _above(two, max_storage_acft=6000)
    v = session.sheet(run, "ras").values()
    assert v["cascade_dams.XX00003.include"] is True and v["above_xx00003_acft"] == 6000 and v["above_xx00003_lag_hr"] == pytest.approx(0.68, abs=0.03)
    ws = dams_above.waves(run, v)
    assert len(ws) == 1 and ws[0].acft == pytest.approx(6000, rel=0.01) and ws[0].peak == pytest.approx(v["above_xx00003_peak_cfs"], rel=0.01)
    b, (plans, notes) = _site(run, "2d")
    by, d = {p.sid: p for p in plans}, run.project.dam
    sunny = dams_above.sunny(run, v, 30.0, 6.0)
    assert sunny.highest_ft > d.crest and 0.7 < sunny.tops_hr < 3
    p = by["sunny_day"]
    assert p.breach.trigger_elev == pytest.approx(d.crest + b.datum, abs=0.02) and not p.breach.piping and p.hours == pytest.approx(v["sunny_day_hours"] + sunny.tops_hr, abs=0.01)
    dt, q = p.pool_inflow
    assert dt == 1 and np.trapezoid(q) * dt * 60 / 43560 == pytest.approx(6000, rel=0.01) and q[0] < 100  # it takes a while to come
    storm, intact = by["sdf"].pool_inflow[1], by["sdf_no_breach"].pool_inflow[1]
    assert (np.trapezoid(storm) - np.trapezoid(intact)) * by["sdf"].pool_inflow[0] * 60 / 43560 == pytest.approx(6000, rel=0.01)  # where the dams hold, nothing comes from above
    said = [n for n in notes if "Its breach brings 6,000 acre-feet" in n]
    assert len(said) == 1 and "UPPER DAM" in said[0] and "fails then" in said[0]
    # the troubleshooter expects the same: in Ohio it asked why HEC-RAS gets another flood than HEC-HMS gives
    known = {sid: context.from_run(run, sid) for sid in ("sunny_day", "sdf", "sdf_no_breach")}
    want = known["sdf"]["storm"]
    dt, q = by["sdf"].pool_inflow
    assert max(want["inflow"]) == pytest.approx(max(q), rel=0.02)
    more = np.trapezoid(want["inflow"], want["t"]) - np.trapezoid(known["sdf_no_breach"]["storm"]["inflow"], want["t"])
    assert more * 3600 / 43560 == pytest.approx(6000, rel=0.02)
    assert known["sunny_day"]["breach"]["mode"] == "overtopping" and known["sunny_day"]["breach"]["pool_ft"] == pytest.approx(d.crest + b.datum, abs=0.02)
    # and on a sunny day it took that flood for a storm larger than any on record
    want = known["sunny_day"]["above"]
    assert want["acft"] == pytest.approx(6000, rel=0.01) and want["peak_cfs"] == pytest.approx(max(p.pool_inflow[1]), rel=0.001) and "peak_cfs" not in known["sdf"]["above"]
    dt, q = p.pool_inflow
    for above, k, says in (({}, 1.0, ["inflow_units"]), ({"above": want}, 1.0, []), ({"above": want}, 0.6, ["inflow_other"])):
        c = wave_1d()
        c.series["pool_in"] = np.interp(c.t, np.arange(len(q)) * dt / 60, k * np.asarray(q, float))
        c.known.update(above, dam={**c.known["dam"], "sqmi": 1.0})
        assert [f.id for f in checks.examine(c) if f.id.startswith("inflow")] == says


def test_this_dam_fails_at_its_highest_pool_where_the_flood_from_above_does_not_reach_its_top(two):
    run = _above(two, max_storage_acft=600, normal_storage_acft=500)
    v = session.sheet(run, "ras").values()
    b, (plans, notes) = _site(run, "2d")
    p, wave = next(p for p in plans if p.sid == "sunny_day"), dams_above.sunny(run, v, 30.0, 6.0)
    rise, pool = wave.highest_ft - 30.0, p.breach.trigger_elev - b.datum
    assert wave.tops_hr is None and rise > 1 and p.breach.piping
    assert pool == pytest.approx(wave.highest_ft - max(0.05 * rise, 0.1), abs=0.03)  # a little before the highest level, which HEC-RAS may miss by some inches
    ft, late = wave.fails(v)
    assert ft + b.datum == pytest.approx(p.breach.trigger_elev, abs=0.02) and p.hours == pytest.approx(v["sunny_day_hours"] + late, abs=0.01) and v["above_xx00003_lag_hr"] < late < 6
    dt, q = p.pool_inflow
    assert (len(q) - 1) * dt / 60 >= p.hours  # a flow for the whole run
    assert any("fails when its reservoir stands highest" in n for n in notes)
    case, = (c for c in breach_scenarios(run) if c["id"] == "sunny_day")
    assert case["failure_elev"] == pytest.approx(ft, abs=0.01) and case["mode"] == "piping" and case["label"].endswith(f"piping failure after UPPER DAM failed, with the pool at {ft:,.1f} ft")
    # the other way is a choice
    run.project.models.ras["above_sunny_day"] = "start"
    case, = (c for c in breach_scenarios(run) if c["id"] == "sunny_day")
    assert case["failure_elev"] == 30.0 and case["after"] is None
    v = session.sheet(run, "ras").values()
    b, (plans, notes) = _site(run, "2d")
    p = next(p for p in plans if p.sid == "sunny_day")
    assert wave.fails(v) is None and p.breach.trigger_elev - b.datum <= 30.0 and p.hours == v["sunny_day_hours"]
    assert any("under the top of" in n and "comes on top" in n for n in notes)


def test_the_breach_is_worked_out_for_the_reservoir_that_the_dam_above_has_filled(two, fake):  # noqa: F811
    """In Michigan 180 acre-feet stood behind a dam when it failed, on the day that the dam above it fails first. Its breach was worked out for the 57 of the normal pool: half as wide, and with 2,500 cfs for 6,800."""
    alone = two(include=False).record
    run = _above(two, max_storage_acft=6000)
    now, was, d = (lambda k: run.record.get(f"breach.sunny_day.{k}")), (lambda k: alone.get(f"breach.sunny_day.{k}")), run.project.dam
    assert (was("failure_pool_elev_ft"), was("calm_pool_elev_ft"), was("mode")) == (30.0, None, "piping")
    assert (now("failure_pool_elev_ft"), now("mode")) == (d.crest, "overtopping") and now("vw_acft") == pytest.approx(run.reservoir().elev_storage(d.crest), abs=1) and now("vw_acft") > 1.5 * was("vw_acft")
    assert (now("calm_pool_elev_ft"), now("calm_acft")) == (30.0, was("vw_acft"))
    assert now("selected_bavg_ft") > 1.2 * was("selected_bavg_ft") and now("peak_outflow_cfs") > 2 * was("peak_outflow_cfs")
    assert run.cache["breach"]["sunny_day"]["scenario"]["label"] == "Sunny-day (fair weather) overtopping failure after UPPER DAM failed"
    s = session.sheet(run, "ras")
    starts = s.var("sunny_day_trigger_ft")
    assert starts.value == 29.9 and "filled the reservoir to about 50.0 ft" in starts.why and s.var("sunny_day_mode").why == "The flood from above goes over the dam."
    assert context.from_run(run, "sunny_day")["breach"]["volume_acft"] == pytest.approx(was("vw_acft") + 6000, rel=0.01)  # each of the two is counted once

    ras_model.run_model(run, prog=PROG, http=object())
    stage_hydraulics(run)
    run.record.put("breach.sunny_day.peak_outflow_cfs", run.record.get("ras.sunny_day.peak_at_dam_cfs") / 1.6)
    c = next(c for c in stage_hydraulics(run).checks if c.id == "hydraulics.sunny_day.peak_vs_screening")
    assert c.status == Status.WARN and "HEC-RAS has the water of UPPER DAM in it, which failed before" in c.message


def test_a_flood_from_above_that_hardly_shows_changes_nothing(two):
    v = session.sheet(run := _above(two, max_storage_acft=2, normal_storage_acft=1), "ras").values()
    assert dams_above.sunny(run, v, 30.0, 6.0).fails(v) is None


def test_a_change_of_the_flood_from_above_keeps_its_volume(two):
    run = _above(two)
    v = session.sheet(run, "ras").values()
    a, b = dams_above.waves(run, v)[0], dams_above.waves(run, {**v, "above_xx00003_peak_cfs": 2 * v["above_xx00003_peak_cfs"]})[0]
    assert b.peak == pytest.approx(2 * a.peak, rel=1e-6) and b.acft == pytest.approx(a.acft, rel=1e-3) and b.peak_hr == pytest.approx(a.peak_hr / 2, rel=0.01)
