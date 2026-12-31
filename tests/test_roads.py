"""The roads below the dam: found in the lidar, asked about, and built into the HEC-RAS models."""

import re
import shutil
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from click.testing import CliRunner
from shapely.geometry import LineString

import test_research as TR
from openeap.cli import main
from openeap.expert import entries
from openeap.hec import ground, ras_model, ras_scene, road_ground, roads, session
from openeap.hec.hms_model import HecError
from openeap.research.evidence import EvidenceLog
from test_hec_models import PROG, dam, dem, fake  # noqa: F401 - the fixtures
from test_research import researched  # noqa: F401 - the fixture

FT = 111_320 / 0.3048  # in a degree of latitude
BANKS = {-0.01 * FT: "Mill Rd", -0.03 * FT: "railroad", -0.025 * FT: "a bank that no map names"}


@pytest.fixture
def banks(dam, monkeypatch):  # noqa: F811
    """The test dam with three banks across its valley, about 18 ft above the stream. The lidar shows a fourth crossing, a bridge, as open already."""
    from pyproj import Transformer

    def fetch(area, epsg, step, http, say=lambda s: None, workers=4):
        g = dem(area, epsg, step, http)
        r, c = np.indices(g.z.shape)
        lat = Transformer.from_crs(epsg, 4326, always_xy=True).transform((g.x0 + (c + .5) * g.step).ravel(), (g.y1 - (r + .5) * g.step).ravel())[1]
        y = ((lat - TR.LAT) * FT).reshape(g.z.shape)
        g.z[y < -60] += 0.006 * (y[y < -60] + 60)  # the river falls
        for at in BANKS:
            g.z[np.abs(y - at) < 45] = np.maximum(g.z[np.abs(y - at) < 45], 318.0 + 0.004 * at)
        return g

    monkeypatch.setattr(ground, "fetch", fetch)
    dam.hms_run(dam())
    return dam


def answer(d, **own):
    """The project with these answers about the roads, None to take one away, and the variable list it then has."""
    y = yaml.safe_load(d.path.read_text())
    ras = y["models"]["ras"]
    for k, x in own.items():
        ras.pop(k, None) if x is None else ras.update({k: x})
    d.path.write_text(yaml.safe_dump(y))
    run = d.hms_run(d())
    return run, session.sheet(run, "ras")


def crossings(d, rows, without=(), bare=False):
    """What the look-up says about the roads that cross the river: these, or None when it failed. without: facts that it did not find either. bare: forget what the lidar showed."""
    ev = EvidenceLog.load(d.path.parent / "research" / "facts.json")
    ev.facts = [x for x in ev.facts if x.key not in (*without, *(() if rows == "same" else ("downstream.road_crossings",)))]
    if isinstance(rows, list):
        ev.add(key="downstream.road_crossings", value=rows, source="test", url="https://example.com/roads")
    ev.save()
    if bare:
        shutil.rmtree(d.path.parent / "out" / "hec" / "ras", ignore_errors=True)


def measured(d, **own):
    run, s = answer(d, **own)
    roads.measured(run, ras_scene.Reach.of(run), s.values(), object())
    return run, session.sheet(run, "ras")


def test_the_lidar_shows_which_roads_can_hold_the_flood_back(banks):
    run, s = answer(banks)
    rows = roads.measured(run, ras_scene.Reach.of(run), s.values(), object())
    assert [(r.key, r.kind, r.mile) for r in rows] == [("state_hwy_9", "road", 0.69), ("bank_at_mile_1_72", "bank", 1.72), ("test_railway", "railroad", 2.07)]
    assert all(r.over - r.bed == pytest.approx(18, abs=0.5) and r.gap == 0 for r in rows)
    assert not [r for r in rows if "CREEK" in r.name]  # open in the lidar already: nothing to ask
    v = s.values()
    assert roads.measured(run, ras_scene.Reach.of(run), v, ras_scene.NO_FETCH) == rows  # from disk
    why = session.sheet(run, "ras").var("roads").why
    assert why.startswith("3 banks across the valley") and "At one crossing the lidar shows no road bank across the valley" in why and roads.without_bank(run) in roads.summary([], run)
    assert roads.measured(run, ras_scene.Reach.of(run), {**v, "length_mi": 1.0}, ras_scene.NO_FETCH) is None  # another river: not measured yet


def test_no_run_starts_before_the_roads_are_answered(banks, fake):  # noqa: F811
    run, s = answer(banks, roads=None)
    q, = s.open
    assert q.key == "roads" and q.suggested == "blocked" and set(q.choices) == {"blocked", "bridges", "open", "both", "each"} and "cross the river below the dam" in q.why
    with pytest.raises(HecError, match="open or blocked"):
        ras_model.run_model(run, lambda s: None, PROG, http=object())
    assert not fake
    run, s = answer(banks, roads="each")  # the roads cannot be named before the lidar is here
    assert roads.waiting(s) and not s.open
    with pytest.raises(HecError, match="State Hwy 9 / Mill Rd, river mile 0.69.*Test Railway"):
        ras_model.run_model(run, lambda s: None, PROG, http=object())
    assert not fake


def test_an_answer_from_an_older_project_still_counts(banks):
    _, s = answer(banks, roads=None, culverts="closed")
    assert not s.open and s.get("roads") == "blocked"
    _, s = answer(banks, culverts="open")
    assert not s.open and s.get("roads") == "open"


def test_what_each_answer_does_to_the_ground(banks, monkeypatch):
    monkeypatch.setattr(ras_scene, "BIG_STREAM_SQMI", 1000.0)  # a small stream: only a bridge on record or a railroad stands for more than a culvert
    run, s = measured(banks, roads="blocked")
    to = ras_scene.projection(int(s.get("epsg")))
    stream = np.array(to.transform(TR.LON, TR.LAT - 0.01))

    def low(b, at=stream):
        z = b.ground.at(at + np.column_stack([np.arange(-200, 201, 5.0), np.zeros(81)]))
        return 5 * int((z < z.max() - 8).sum())  # how wide the gap in the bank is

    b = ras_scene.build(run, s, http=object())
    assert [w.how for w in b.ways] == ["wall"] * 3 and low(b) == 0 and any("3 road banks are blocked" in n for n in b.notes), b.notes
    assert len(b.scene.links) == 3  # water that runs over a road is computed with the weir equation
    run, s = answer(banks, roads="bridges")  # one bridge on record, one railroad; nobody knows about the third
    b = ras_scene.build(run, s, http=object())
    assert [w.how for w in b.ways] == ["open", "wall", "open"] and low(b) > 0
    run, s = answer(banks, roads="open", opening_ft=60)
    b = ras_scene.build(run, s, http=object())
    assert [(w.how, w.width, w.by) for w in b.ways] == [("open", 60, "you")] * 3 and low(b) == pytest.approx(60, abs=15)


def test_road_by_road_with_a_culvert_and_a_bridge(banks):
    run, s = measured(banks, roads="each")
    assert [v.key for v in s.open] == ["road_state_hwy_9", "road_bank_at_mile_1_72", "road_test_railway"] and all(v.link.startswith("https://") for v in s.open)
    run, s = answer(banks, road_state_hwy_9="structure", road_bank_at_mile_1_72="structure", road_bank_at_mile_1_72_kind="box", road_bank_at_mile_1_72_width_ft=10, road_test_railway="blocked")
    assert not s.open
    kind = s.var("road_state_hwy_9_kind")
    assert kind.value == "bridge" and kind.source == "National Bridge Inventory"
    b = ras_scene.build(run, s, http=object())
    bridge, box, wall = b.ways
    assert (bridge.how, box.how, wall.how) == ("structure", "structure", "wall") and "10 ft wide" in box.said and box.by == "you" and "height of each barrel" in box.guesses
    assert "width of each barrel" not in box.guesses and any("Guessed: " in n for n in b.notes)
    # the road surface of a study counts along its own road, and where the lidar has a gap (their_model.crossings)
    w, line, i = next(t for t in b.site.crests if t[0].road.key == "state_hwy_9")
    off, level = float(s.get("datum_offset_ft")), w.road.level + 6.0
    w = replace(w, parts={**w.parts, "road": [(-200.0, level), (200.0, level)], "on": (-200.0, 60.0)})
    (k,), _ = road_ground.links(b.ground, [(w, line, i)], ras_scene.Polygon(b.scene.perimeter), b.scene.cells, b.scene.cell_ft, off)
    x, z = k.sta - k.at, k.z - off
    assert z[(x > -190) & (x < 50)] == pytest.approx(level) and z[(x > 70) & (x < 190)].max() < level - 4.0


def test_a_rating_curve_has_to_make_sense(banks):
    measured(banks, roads="each")
    answer(banks, road_state_hwy_9="structure", road_state_hwy_9_kind="curve", road_bank_at_mile_1_72="blocked", road_test_railway="blocked")
    run, s = answer(banks)
    assert [v.key for v in s.open] == ["road_state_hwy_9_curve"]
    for bad in ("nonsense", "300:0", "300:0, 299:50", "300:50, 301:20"):
        with pytest.raises(ValueError, match="rating curve"):
            session.edit(banks.path, run, "ras", {"road_state_hwy_9_curve": bad})
    session.edit(banks.path, run, "ras", {"road_state_hwy_9_curve": "290:0, 295:1,200, 300:3000"})
    run, s = answer(banks)
    way = roads.decide(s, run, ras_scene.Reach.of(run), roads.measured(run, ras_scene.Reach.of(run), s.values(), ras_scene.NO_FETCH))[0]
    assert not s.open and way.parts["curve"] == [(290.0, 0.0), (295.0, 1200.0), (300.0, 3000.0)] and "3,000 cfs" in way.said


def test_an_opening_never_begins_below_the_ground_of_its_cells(banks):
    """HEC-RAS refused a gate that stood 0.6 ft lower than the lidar's ground below the road, and a rating curve without its place on the road."""
    from openeap.hec import road_files

    measured(banks, roads="each")
    run, s = answer(banks, road_state_hwy_9="structure", road_state_hwy_9_kind="gate", road_bank_at_mile_1_72="structure", road_bank_at_mile_1_72_kind="curve", road_test_railway="blocked")
    datum, bed = float(s.get("datum_offset_ft")), s.var("road_state_hwy_9_bottom_ft").suggested
    curve = [round(r.bed - 1.0 + a, 1) for r in roads.measured(run, ras_scene.Reach.of(run), s.values(), ras_scene.NO_FETCH) if r.key == "bank_at_mile_1_72" for a in (0, 5, 10)]
    run, s = answer(banks, road_state_hwy_9_bottom_ft=round(bed - 1.5, 1), road_state_hwy_9_count=6, road_state_hwy_9_width_ft=20, road_bank_at_mile_1_72_curve=f"{curve[0]}:0, {curve[1]}:900, {curve[2]}:2500")
    b = ras_scene.build(run, s, http=object())
    gate, rated = b.scene.links[:2]
    for k, first, wide in ((gate, bed - 1.5, 120.0), (rated, curve[0], 10.0)):
        assert road_files.ends(k.way, k.off) == (pytest.approx(first + datum, abs=0.06),) * 2
        line, reached = road_ground.LineString(k.line), set()
        for a in np.linspace(k.at - wide / 2, k.at + wide / 2, 13):
            p, q = (np.array(line.interpolate(a + e).coords[0]) for e in (0.0, 1.0))
            for side in (5.0, -5.0):
                reached.add(int(np.argmin(np.hypot(*(b.scene.cells - p - side * np.array([(q - p)[1], -(q - p)[0]])).T))))
        assert len(reached) >= 2 and (b.ground.between(b.scene.cells[sorted(reached)]) < first + datum).all()  # as HEC-RAS reads it
    said = "\n".join(road_files.connection(rated))
    assert f"Conn Outlet Rating Curve= 3 ,False,{rated.at:.1f},10" in said and "Conn Gate Name" in "\n".join(road_files.connection(gate))


def test_the_first_look_has_every_blocked_road_of_the_final_mesh(banks):
    """In Ohio a highway stood 1,000 ft above the end of the model, too close for the large cells of the first look. The flood behind it came out 10 ft too low there, and in the end it stood
    against the edge of the mesh."""
    measured(banks, roads="blocked", cell_ft=200, length_mi=2.2)
    run, s = answer(banks)
    look, final = (ras_scene.build(run, s, http=object(), look=x) for x in (True, False))
    end = ras_scene.LineString(look.river).length - next(w.road.s for w in look.ways if w.road.key == "test_railway")
    assert 3 * 200 < end < 3 * look.scene.cell_ft and look.scene.cell_ft >= 400
    for b in (look, final):
        assert any(n.startswith("3 road and railroad banks across the valley have cell faces") for n in b.notes)
        line = ras_scene.LineString(next(q for w, q, _ in b.site.crests if w.road.key == "test_railway")).intersection(ras_scene.Polygon(b.scene.perimeter).buffer(-0.6 * b.scene.cell_ft))
        for a in np.linspace(0.3, 0.7, 5):  # no cell lies on the crest: the nearest centers stand half a cell to either side of it
            near = np.sort(np.hypot(*(b.scene.cells - np.array(line.interpolate(a, normalized=True).coords[0])).T))[:2]
            assert near[0] > 0.45 * b.scene.cell_ft and near[1] < 0.8 * b.scene.cell_ft
    run, s = answer(banks, cell_ft=100)  # smaller cells for the run itself: the first look keeps its size
    assert 200 <= ras_scene.build(run, s, http=object(), look=True).scene.cell_ft <= look.scene.cell_ft


def test_a_road_that_the_mesh_has_no_room_for_is_not_called_blocked(banks):
    """In Nebraska a road stood 330 ft below the foot of the dam. The notes said it was blocked, but the 2D cells had no faces along its bank, and the flood ran through it. Later they said that it runs
    through, while the closed bank in the terrain held a half of the breach's flow back."""
    measured(banks, roads="blocked", cell_ft=300, length_mi=2.2)
    run, s = answer(banks)
    b = ras_scene.build(run, s, http=object())
    assert [w.road.key for w in b.ways] == ["state_hwy_9", "bank_at_mile_1_72"] and any(n.startswith("2 road banks are blocked") for n in b.notes)
    note = next(n for n in b.notes if n.startswith("No room in the mesh for the bank of"))
    gone, = b.site.lost
    end = ras_scene.LineString(b.river).length - gone.road.s
    level, at = gone.road.level + b.datum, np.array(gone.road.at)
    assert gone.road.key == "test_railway" and all(w.road.key != "test_railway" for w, _, _ in b.site.crests)
    ring = at + 25.0 * np.column_stack([np.cos(np.arange(0, 6.3, 0.2)), np.sin(np.arange(0, 6.3, 0.2))])
    assert np.nanmin(b.ground.at(ring)) < level - 5.0 and "open in the terrain, as wide as the stream" in note
    assert "(mile 2.07)" in note and "larger rather than smaller" in note and f"Cells of {end / 3 // 5 * 5:g} ft have room for it" in note
    run, s = answer(banks, cell_ft=end / 3 // 5 * 5)
    b = ras_scene.build(run, s, http=object())
    assert len(b.ways) == 3 and not b.site.lost and np.nanmin(b.ground.at(ring)) > level - 1.0


def test_a_culvert_that_does_not_fit_is_asked_about_before_the_run(banks):
    from openeap.expert import cards, doctor

    measured(banks, roads="each")
    k = "road_state_hwy_9"
    run, s = answer(banks, **{k: "structure", f"{k}_kind": "pipe", f"{k}_width_ft": 36, "road_bank_at_mile_1_72": "blocked", "road_test_railway": "blocked"})
    f, = doctor.entered(run)
    assert f.id == "entry_units" and "36 inches are 3 ft" in f.says and "18 ft above the stream" in f.says
    cards.answer(banks.path, run, f, cards.options(f)[0])
    run, s = answer(banks)
    assert s.get(f"{k}_width_ft") == 3.0 and not doctor.entered(run)
    run, s = answer(banks, **{f"{k}_kind": "box", f"{k}_width_ft": 12, f"{k}_height_ft": 25})
    f, = doctor.entered(run)
    assert f.id == "road_fit" and "does not fit under it" in f.says
    datum = float(s.get("datum_offset_ft"))
    bed = s.var(f"{k}_bottom_ft").suggested
    run, s = answer(banks, **{f"{k}_height_ft": 8, f"{k}_bottom_ft": round(bed + datum, 1)})
    f, = doctor.entered(run)
    assert f.id == "entry_datum" and f.fixes[0].changes["ras"][f"{k}_bottom_ft"] == pytest.approx(bed, abs=0.06)
    run, s = answer(banks, **{f"{k}_bottom_ft": round(bed + 60, 1)})
    f, = doctor.entered(run)
    assert f.id == "road_fit" and "ft above the road" in f.says
    run, s = answer(banks, **{f"{k}_bottom_ft": round(bed + 1, 1)})
    assert not doctor.entered(run)


def test_a_low_place_far_along_the_road_does_not_make_the_bridge_too_high(banks, monkeypatch):
    """At 34 of 245 roads the height that OpenEAP itself fills in for a bridge failed this check: it held it against the lowest place of the road, a quarter of a mile away, not against the road at the stream."""
    from openeap.expert import doctor
    from openeap.hec import roads as RD

    measured(banks, roads="each")
    known = RD.measured
    monkeypatch.setattr(RD, "measured", lambda *a, **k: [replace(r, over=r.bed + 7.0) for r in known(*a, **k)])
    k = "road_state_hwy_9"
    run, s = answer(banks, **{k: "structure", f"{k}_kind": "bridge", "road_bank_at_mile_1_72": "blocked", "road_test_railway": "blocked"})
    assert s.get(f"{k}_height_ft") > 12.0 and not doctor.entered(run)
    run, s = answer(banks, **{f"{k}_height_ft": 25})
    f, = doctor.entered(run)
    assert f.id == "road_fit" and "the road stands only 18 ft above the stream" in f.says


def test_debris_takes_part_of_the_opening(banks):
    measured(banks, roads="each")
    base = dict(road_state_hwy_9="structure", road_state_hwy_9_kind="pipe", road_state_hwy_9_width_ft=6, road_bank_at_mile_1_72="blocked", road_test_railway="blocked")
    for share, how, wide in ((0, "structure", 6.0), (75, "structure", 3.0), (100, "wall", 0.0)):
        run, s = answer(banks, **base, road_state_hwy_9_clogged_pct=share)
        w = roads.decide(s, run, ras_scene.Reach.of(run), roads.measured(run, ras_scene.Reach.of(run), s.values(), ras_scene.NO_FETCH))[0]
        assert w.how == how and w.parts.get("width_ft", 0.0) == pytest.approx(wide), share  # a pipe loses area, so its diameter shrinks with the root


def test_both_ways_are_two_models(banks):
    run, s = measured(banks, roads="both")
    rows = roads.measured(run, ras_scene.Reach.of(run), s.values(), ras_scene.NO_FETCH)
    assert roads.cases(s.values(), rows) == ["blocked", "open"]
    ways = {c: roads.decide(s, run, ras_scene.Reach.of(run), rows, c) for c in ("blocked", "open")}
    assert {c: [w.how for w in x] for c, x in ways.items()} == {"blocked": ["wall"] * 3, "open": ["open"] * 3}
    assert all(20.0 <= w.stream <= 200.0 and w.stream == pytest.approx(roads.stream_ft(run, ras_scene.Reach.of(run), w.road), abs=5.0) for x in ways.values() for w in x)  # what an opening is cut with
    run, s = answer(banks, roads="each", road_state_hwy_9="both", road_bank_at_mile_1_72="blocked", road_test_railway="open")
    assert roads.cases(s.values(), rows) == ["blocked", "open"]
    hows = {c: [w.how for w in roads.decide(s, run, ras_scene.Reach.of(run), rows, c)] for c in ("blocked", "open")}
    assert hows == {"blocked": ["wall", "wall", "open"], "open": ["open", "wall", "open"]}
    run, s = answer(banks, road_state_hwy_9_kind="box")  # the open one can be the real culvert
    assert [w.how for w in roads.decide(s, run, ras_scene.Reach.of(run), rows, "open")] == ["structure", "wall", "open"]


# ------------------------------------------------------------------ what comes back


def test_the_report_says_what_stood_at_each_road(banks, fake):  # noqa: F811
    from openeap.eap.build import _all_known_numbers  # noqa: F401 - the EAP can be built with this data
    from openeap.hec import road_report
    from openeap.hec.ras import load_results
    from openeap.pipeline import stage_hydraulics

    measured(banks, roads="each")
    run, _ = answer(banks, road_state_hwy_9="blocked", road_bank_at_mile_1_72="structure", road_bank_at_mile_1_72_kind="box", road_test_railway="open")
    ras_model.run_model(run, lambda s: None, PROG, http=object())
    rows = load_results(ras_model.results(run)).roads
    assert {(r["road"], r["scenario"]) for r in rows} >= {("State Hwy 9 / Mill Rd", "sunny_day"), ("Test Railway", "sdf")} and len({r["road"] for r in rows}) == 3
    assert all(r["level_above_ft"] is not None and r["peak_flow_cfs"] > 0 for r in rows), rows
    c = {c.id: c for c in stage_hydraulics(run).checks}["hydraulics.crossings"]
    assert c.status.value == "SIGNOFF" and "State Hwy 9 / Mill Rd (mile 0.69) blocked" in c.message and "height of each barrel" in c.message
    (_, says), (_, head, body), (_, assumed), (_, what), (_, floods, did) = road_report.blocks(rows, 1000.0)
    assert "ran twice" not in says and len(body) == len(did) == 3 and len(head) == len(body[0]) == 4 and len(floods) == len(did[0]) == 8
    assert body[0][:3] == ["State Hwy 9 / Mill Rd", "0.69", "blocked"] and float(body[0][3].replace(",", "")) == pytest.approx(1000 + rows[0]["road_ft"], abs=0.06) and head[3].endswith("NAVD88)")
    assert "(assumed)" in body[1][2] and "height of each barrel" in assumed and "Held back is how much higher" in what and floods[2] == "Sunny-day breach: largest flow (cfs)"


def test_a_road_stands_at_the_same_river_mile_in_every_table_of_the_plan():
    """At Three Mile Reservoir in Iowa, Creamery Rd stood at mile 0.95 in the table of places and at 0.85 in the table of roads, US Hwy 34 at 11.59 and 11.27."""
    from types import SimpleNamespace as At

    from openeap.hec import road_report

    row = lambda road, mile, s="sdf": {"road": road, "river_mile": mile, "scenario": s}  # noqa: E731
    places = [At(name=n, kind=k, river_mile=m) for n, k, m in (("Creamery Rd crossing", "road crossing", 0.95), ("FM bridge (RM 0.96)", "road crossing", 0.96), ("US Hwy 34 / US Hwy 169 crossing", "road crossing", 11.59),
                                                                ("Bnsf rail crossing", "railroad crossing", 12.59), ("Mill Rd crossing", "road crossing", 3.1), ("School", "school", None))]
    miles = lambda rows: [r["river_mile"] for r in road_report.on_the_map(rows, places)]  # noqa: E731
    assert miles([row("Creamery Rd", 0.85), row("Creamery Rd", 0.85, "sunny_day"), row("US Hwy 34 / US Hwy 169", 11.27), row("Bnsf", 12.3), row("Bank that the road map does not name", 4.0)]) == [0.95, 0.95, 11.59, 12.59, 4.0]
    assert miles([row("Mill Rd", 3.0), row("Mill Rd", 3.3)]) == [3.0, 3.3]  # two crossings of one road never become one
    assert miles([row("Mill Rd", 3.0), row("Mill Rd", 7.3)]) == [3.1, 7.3] and road_report.on_the_map([], places) == []


def test_a_closed_road_can_end_the_flood_inside_the_model():
    """Below a dry dam in South Carolina (SCD04139) Saint Andrews Rd took all of the design flood, 1.6 miles before the model's end. The numbers are those of its run in 2D."""
    from types import SimpleNamespace as At

    from openeap.gates import GateReport, Status
    from openeap.hec import road_report
    from openeap.pipeline import _model_end

    wall = "blocked: water gets past only by running over it"
    road = lambda name, mile, above, below, over, s="sdf", what=wall: dict(road=name, river_mile=mile, scenario=s, what=what, level_above_ft=above, level_below_ft=below, bed_above_ft=-52.7, bed_fall_ft=0.0,  # noqa: E731
                                                                             over_road_ft=over, road_ft=-23.0)
    down = lambda *deep: [{"river_mile": m, "max_depth_ft": d, "peak_wse_ft": 10.0 - 3 * m + d} for m, d in zip((1.7, 1.95, 2.2, 2.45, 3.7), deep)]  # noqa: E731
    floods = {"sdf": down(24.6, 29.3, 0.0, 0.0, 0.0), "sdf_no_breach": down(24.0, 28.7, 0.0, 0.0, 0.0), "sunny_day": down(0.0, 0.0, 0.0, 0.0, 0.0)}
    roads = [road("Fernandina Rd", 2.05, -24.0, -24.0, 13.6), road("Saint Andrews Rd", 2.13, -24.0, -44.2, 0.0), road("Saint Andrews Rd", 2.13, -42.7, -43.9, 0.0, "sunny_day"), road("I-20", 2.81, -74.2, -75.1, 0.0)]
    run = lambda **k: At(meta={"run_by": "OpenEAP"}, **{"scenarios": floods, "roads": roads, **k})  # noqa: E731
    end = road_report.ends_inside(run())
    assert end[:3] == (1.95, 2.2, 3.7) and end.road["road"] == "Saint Andrews Rd" and end.road["head_ft"] == 20.2
    # the flood runs over the road, or through it in another run: then it is not the road that ends it
    assert road_report.ends_inside(run(roads=[*roads, road("Saint Andrews Rd", 2.13, -22.0, -44.2, 1.0)])).road is None
    assert road_report.ends_inside(run(roads=[*roads, road("Saint Andrews Rd", 2.13, -24.0, -44.2, 0.0, what="open, 20 ft wide")])).road is None
    assert road_report.ends_inside(run(scenarios={**floods, "sunny_day": down(3.0, 2.0, 1.5, 1.0, 0.4)})) is None  # one of the floods goes on to the end
    assert road_report.ends_inside(run(scenarios={"sdf": [{"river_mile": m} for m in (0.0, 3.7)]})) is None  # somebody else's results without depths

    def says(r):
        rep = GateReport(stage="hydraulics")
        why = _model_end(rep, r, 2.0)
        return rep.checks[0], why

    (c, why), (free, usual) = says(run()), says(run(roads=[]))
    assert c.status == Status.PASS and "because Saint Andrews Rd (river mile 2.1) is blocked and holds the water back" in c.message and why == "no flood arrives in this model, because Saint Andrews Rd is blocked and holds it back"
    assert "blocked" not in free.message and usual == "the dam's failure adds little to the flood"


def test_roads_that_ran_both_ways_are_told_in_one_sentence():
    """It read "Mill Rd (mile 1.1) blocked: blocked and open: open, 20 ft wide"."""
    from types import SimpleNamespace

    from openeap.hec import road_report

    said, wall = [], "blocked: water gets past only by running over it"
    rows = [dict(run=run, road=road, river_mile=mile, what=what, guessed="width" if "20 ft" in what else "")
            for run, road, mile, what in (("blocked", "Mill Rd", 1.1, wall), ("blocked", "Main St", 2.0, "box culvert 6 by 4 ft"), ("open", "Mill Rd", 1.1, "open, 20 ft wide"), ("open", "Main St", 2.0, "box culvert 6 by 4 ft"))]
    road_report.gate(SimpleNamespace(add=lambda id, stage, status, text, ref, value: said.append(text)), rows)
    road_report.gate(SimpleNamespace(add=lambda id, stage, status, text, ref, value: said.append(text)), [{**r, "run": ""} for r in rows[:1]])
    assert said == ["2 road or railroad banks across the valley in the model, computed with the roads blocked and with the roads open: Mill Rd (mile 1.1) open, 20 ft wide; "
                    "Main St (mile 2) box culvert 6 by 4 ft both times. Assumed by OpenEAP, because no public record has it: Mill Rd (mile 1.1): width. Enter the real sizes, or accept them.",
                    "1 road or railroad bank across the valley in the model: Mill Rd (mile 1.1) blocked."]


def test_what_holds_with_the_roads_blocked_and_open_is_told_once(banks, fake):  # noqa: F811
    from openeap.eap import build
    from openeap.hec import road_report
    from openeap.hec.ras import load_results

    measured(banks, roads="both")
    run, _ = answer(banks, roads="both")
    notes = ras_model.run_model(run, lambda s: None, PROG, http=object())["notes"]
    one = {way: {x[len(way):] for x in notes if x.startswith(way)} for way in ("Roads blocked: ", "Roads open: ")}
    assert all(one.values()) and not one["Roads blocked: "] & one["Roads open: "] and len(notes) == len(set(notes)) > sum(map(len, one.values()))
    (_, says), (_, head, body), *_, (_, _, did) = road_report.blocks(load_results(ras_model.results(run)).roads)
    assert "ran twice" in says and head[2:4] == ["Roads blocked", "Roads open"] and len(body) == 3 and len(did) == 6  # what stood there in one row, what the floods did in two
    assert all(b[2] == "blocked" and b[3].startswith("open") for b in body) and did[0][0].endswith(" (blocked)") and did[1][0].endswith(" (open)")
    # a road that has a place in one of the two models alone had an empty cell there: a railway in Michigan, which stands as in FEMA's model when it can't be blocked
    rows = load_results(ras_model.results(run)).roads
    _, (_, _, less), *_ = road_report.blocks([r for r in rows if r["road"] != body[-1][0] or r["run"] == "open"])
    assert less[:-1] == body[:-1] and less[-1][2] == "not in this model, no room for it" and less[-1][3:] == body[-1][3:]
    (kind, told), = build._two_ways(load_results(ras_model.results(run)))
    assert kind == "p" and "takes the worse of the two" in told and "can come from different runs" in told


def at_places(banks, *more):
    """The results of a run with three places on its list: a road that stands in the model, one that does not, and a home. more: further ones, as (name, miles below the first road, kind, feet east of the stream)."""
    from openeap.hec.ras import load_results

    run, _ = measured(banks, roads="blocked")
    way = roads.decide(session.sheet(run, "ras"), run, ras_scene.Reach.of(run), roads.measured(run, ras_scene.Reach.of(run), session.sheet(run, "ras").values(), object()))[0]
    y = yaml.safe_load(banks.path.read_text())
    place = lambda name, mile, kind, aside=0.0: {"name": name, "latitude": TR.LAT - mile * 5280 / FT, "longitude": float(TR.LON + aside / (FT * np.cos(np.radians(TR.LAT)))), "river_mile": mile, "kind": kind}  # noqa: E731
    y["downstream"] = [place("State Hwy 9 crossing", way.road.mile, "road crossing"), place("Long Bridge Rd crossing", 1.2, "road crossing"), place("The Millers", 1.3, "home"),
                       *(place(name, way.road.mile + below, kind, *aside) for name, below, kind, *aside in more)]
    banks.path.write_text(yaml.safe_dump(y))
    run = banks.hms_run(banks())
    ras_model.run_model(run, lambda s: None, PROG, http=object())
    return load_results(ras_model.results(run))


def test_a_road_under_water_has_the_arrival_of_the_river_right_above_it(banks, fake, monkeypatch):  # noqa: F811
    """Roads under 2 to 5 ft of water stood in the plan without an arrival, as if the dam's failure did not reach them: the level was held against the road's own surface, at the cell or section nearest to
    it, which can stand below the road."""
    from openeap.hec import road_results

    monkeypatch.setattr(road_results, "depth_over", lambda *a: 2.0)
    R = at_places(banks)
    for sid in ("sdf", "sunny_day"):
        on = next(r for r in R.structures if r["over"] == "road" and r["scenario"] == sid)
        near = [r["arrival_hr"] for r in R.scenarios[sid] if abs(r["river_mile"] - on["river_mile"]) < 0.3]
        assert on["max_depth_ft"] == 2.0 and on["arrival_hr"] is not None and min(near) <= on["arrival_hr"] <= max(near)


def test_a_crossing_does_not_take_the_level_of_another_road(banks, fake):  # noqa: F811
    """A railroad bridge in Indiana was listed with 17 ft of water over it. The lidar shows no bank of the railroad there, and the nearest one was that of a low road 250 ft further down."""
    from types import SimpleNamespace as NS

    from openeap.hec import road_results

    way = lambda name, ft, kind="road": NS(road=NS(name=name, kind=kind, at=(0.0, float(ft))))  # noqa: E731
    at = lambda name, *ways, rail=False: getattr(getattr(road_results.at_road(list(ways), np.zeros(2), name, rail), "road", None), "name", None)  # noqa: E731
    low, twin, bank, dam = way("Indian Hill Rd", 249), way("S-40-1677 bridge", 111), way("Bank that the road map does not name", 40, "bank"), way("Windsor Lake Dam", 4, "dam")
    assert at("Canadian National Rlwy rail crossing (RM 7.42)", low, rail=True) is None and at("Indian Hill Rd crossing (RM 7.47)", low) == "Indian Hill Rd"
    assert at("State Hwy 9 crossing", way("Mill Ln", 20), way("US Hwy 5 / State Hwy 9", 226)) == "US Hwy 5 / State Hwy 9"  # its own, also where another one is nearer
    assert at("State Hwy 9 crossing", way("State Hwy 9", 251)) is None is at("State Hwy 9 crossing")
    assert at("Oneil Ct crossing", twin) == "S-40-1677 bridge" and at("S-40-1677 bridge (RM 2)", way("Oneil Ct", 119)) == "Oneil Ct"  # one road, on the road map and in the National Bridge Inventory
    assert at("Oneil Ct crossing", way("S-40-2439 bridge", 142)) is None is at("Mulberry St crossing", way("State Rte 91", 101))  # two roads
    assert at("Martin St crossing", bank) == bank.road.name == at("Railroad crossing", bank, rail=True) and at("Chatsworth Rd crossing", dam) == "Windsor Lake Dam"  # its bank, and the dam that it runs on
    assert at("Farrow Rd crossing", way("Norfolk Southern Rlwy", 30, "railroad")) is None is at("Csx rail crossing", way("Preston Hwy bridge", 60), rail=True)
    assert at("Old Mill Rd crossing", way("Low dam in FEMA's model", 10, "weir")) is None and at("Old Mill Rd crossing", way("Low dam", 10, "weir"), way("Mill Rd", 60)) == "Mill Rd"
    R = at_places(banks, ("Old Mill Rd crossing", 0.03, "road crossing"), ("Rail crossing (RM 1)", 0.0, "railroad crossing"))
    over, deep = ({r["structure"]: r[k] for r in R.structures if r["scenario"] == "sdf"} for k in ("over", "max_depth_ft"))
    assert over["State Hwy 9 crossing"] == "road" and over["Old Mill Rd crossing"] == "streambed" == over["Rail crossing (RM 1)"] and deep["Old Mill Rd crossing"] > deep["State Hwy 9 crossing"]


def test_a_depth_under_a_bridge_is_not_taken_for_water_on_the_road(banks, fake):  # noqa: F811
    """At an interstate in South Carolina the plan said 15.8 ft of water, and nothing told that this was the river under the bridge."""
    from openeap.eap import build

    R = at_places(banks)
    assert {r["structure"]: r["over"] for r in R.structures} == {"State Hwy 9 crossing": "road", "Long Bridge Rd crossing": "streambed", "The Millers": ""}
    assert build._two_ways(R) == [] == build._two_ways(None)  # it ran once
    says = build._at_places(R, ["sdf", "sunny_day"])
    names = [[r[0] for r in b[2]] for b in says if b[0] == "table"]
    assert names == 2 * [["State Hwy 9 crossing", "Long Bridge Rd crossing *", "The Millers"]]
    assert [b[1].startswith("* Depth over the streambed where the road crosses the stream, not over the road. The road's own level is not known there") for b in says if b[0] == "p"] == [False, True, False]  # said once


def test_a_bridge_whose_point_on_the_map_lies_on_the_bank_has_the_water_under_it(banks, fake):  # noqa: F811
    """In West Virginia three bridges were "not reached", though the flood ran 3 to 9 ft deep in the stream under them. The road map has its crossings some feet beside the stream, there on the high bank."""
    side = (150.0, 280.0, 900.0)
    R = at_places(banks, *((f"Hill Rd {ft:.0f} crossing", 0.4, "road crossing", ft) for ft in (0.0, *side)), ("Up the hill", 0.4, "home", 280.0))
    for sid in ("sdf", "sunny_day"):
        rows = {r["structure"]: r for r in R.structures if r["scenario"] == sid}
        there = rows["Hill Rd 0 crossing"]
        assert there["over"] == "streambed" and there["max_depth_ft"] > 1.0 and there["arrival_hr"] is not None
        assert all({**rows[f"Hill Rd {ft:.0f} crossing"], "structure": ""} == {**there, "structure": ""} for ft in side[:2])
        assert rows["Hill Rd 900 crossing"]["over"] == "ground"  # it crosses something else
        assert rows["Up the hill"]["over"] == "" and rows["Up the hill"]["max_depth_ft"] < there["max_depth_ft"]
        near = min(R.scenarios[sid], key=lambda r: abs(r["river_mile"] - there["river_mile"]))
        assert there["max_depth_ft"] == pytest.approx(near["max_depth_ft"], abs=0.5)


def test_a_place_past_the_end_of_the_model_is_not_called_dry(banks, fake):  # noqa: F811
    """In West Virginia a highway a quarter mile past the last cross section was "not reached" in the plan. The flood went on there, and nobody had computed it."""
    R = at_places(banks)
    road, end = (next(r["river_mile"] for r in R.structures if r["structure"] == "State Hwy 9 crossing"), max(r["river_mile"] for r in R.scenarios["sdf"]))
    R = at_places(banks, ("Before the end crossing", end - 0.1 - road, "road crossing"), ("Past the end crossing", end + 0.15 - road, "road crossing"), ("Home past the end", end + 0.15 - road, "home"))
    for sid in ("sdf", "sunny_day"):
        rows = {r["structure"]: r for r in R.structures if r["scenario"] == sid}
        assert rows["Before the end crossing"]["max_depth_ft"] > 1.0
        assert "Past the end crossing" not in rows and "Home past the end" not in rows


def test_a_place_that_only_one_flood_covers_is_named_under_the_table_of_the_other(banks, fake):  # noqa: F811
    """In Michigan the last crossing stands a little past the end of the model. The design flood covers it, and in the table of the sunny day it was missing without a word."""
    from openeap.eap import build

    R = at_places(banks)
    under = lambda: [b[1] for b in build._at_places(R, ["sdf", "sunny_day"]) if b[0] == "p" and b[1].startswith("Not in")]  # noqa: E731
    without = lambda name, sid: [r for r in R.structures if (r["structure"], r["scenario"]) != (name, sid)]  # noqa: E731
    assert under() == []
    for r in R.structures:
        if r["structure"] == "The Millers":
            r["river_mile"] = max(x["river_mile"] for x in R.scenarios["sunny_day"]) + 0.05
    R.structures = without("The Millers", "sunny_day")
    past = "Not in this table: The Millers. It lies further down than the model goes, and what this flood does there was not computed. That does not mean that the flood stops before it."
    assert under() == [past]
    R.structures = without("State Hwy 9 crossing", "sdf")  # results that somebody else brought
    assert under() == ["Not in this table: State Hwy 9 crossing. The results hold no depth there for this flood.", past]


def test_a_blocked_road_that_holds_the_flood_is_named():
    from openeap.hec import road_report

    row = dict(scenario="sdf", road="Mill Rd", river_mile=0.7, what="blocked: water gets past only by running over it", guessed="", level_above_ft=30.0, level_below_ft=24.0)
    assert road_report.holds([row])[0]["head_ft"] == 6.0
    assert road_report.holds([{**row, "bed_fall_ft": 1.5}])[0]["head_ft"] == 4.5 and not road_report.holds([{**row, "bed_fall_ft": 5.0}])  # a steep valley: the water stands as deep below the road as above it
    assert not road_report.holds([{**row, "level_below_ft": 29.0}])  # the flood runs so deep over it that it hardly matters
    assert not road_report.holds([{**row, "run": "blocked"}, {**row, "run": "open", "what": "open, 40 ft wide"}])  # it was run open too
    # South Carolina: the bank of a pond over a fall of 24 ft, with 6 ft from the streambed to its top. The water runs 3 ft deep over it, and stands 9 ft deep above and 8 ft below, in a gorge
    fall = {**row, "road_ft": -44.5, "level_above_ft": -41.6, "level_below_ft": -67.4, "bed_above_ft": -50.9, "bed_fall_ft": 24.0}
    assert road_report.holds([fall])[0]["head_ft"] == 6.4 and road_report.holds([{**fall, "level_above_ft": -46.0}])[0]["head_ft"] == 4.9  # the pond is not full yet
    assert not road_report.holds([{**fall, "level_below_ft": -49.0, "bed_fall_ft": 6.0}])  # no fall that parts the two waters
    assert road_report.held({**fall, "what": "open, 26 ft wide"}) == pytest.approx(1.8)


def test_openeap_offers_both_ways_where_the_answer_matters(banks, monkeypatch):
    from openeap.expert import cards, doctor
    from openeap.expert.fixes import with_fixes
    from openeap.hec import road_report

    row = dict(scenario="sunny_day", key="state_hwy_9", road="State Hwy 9 / Mill Rd", river_mile=0.69, what="blocked: water gets past only by running over it", guessed="", peak_flow_cfs=9000.0,
               road_ft=3.4, level_above_ft=9.0, level_below_ft=1.0)
    monkeypatch.setattr(road_report, "read", lambda folder: [row])
    run, _ = measured(banks, roads="blocked")
    f, = with_fixes(doctor.held(run), doctor.desk(run))
    assert f.fixes[0].changes == {"ras": {"roads": "both"}} and "holds the water back by 8 ft" in f.says and "sunny-day breach" in f.says
    cards.answer(banks.path, run, f, cards.options(f)[0])
    assert session.sheet(banks.hms_run(banks()), "ras").get("roads") == "both"
    run, _ = answer(banks, roads="each", road_state_hwy_9="blocked", road_bank_at_mile_1_72="blocked", road_test_railway="open")
    f, = with_fixes(doctor.held(run), doctor.desk(run))
    assert f.fixes[0].changes == {"ras": {"road_state_hwy_9": "both"}}


def mesh_across(crest, level):
    """Three rows of five cells of 100 ft, and a stream to the east through the middle one. A bank stands along `crest`, 20 ft high but for a gap of 12 ft in the lower row. level: of the water by row, in all cells.
    Through every side of a cell between two columns run 10, 20 and 40 cfs, by rows from the north, and in the second hour twice that."""
    from openeap.hec import ras_read

    cells = [(100.0 * i, 100.0 * (1 - j)) for j in range(3) for i in range(5)]
    faces = [(5 * j + i, 5 * j + i + 1) for j in range(3) for i in range(4)] + [(5 * j + i, 5 * j + i + 5) for j in range(2) for i in range(5)] + [(4, 15)]  # the last one leads out of the mesh
    faces[1] = faces[1][::-1]  # HEC-RAS writes some of them the other way around
    toward = np.ones(len(faces))
    toward[2] = -1.0
    q = np.array([{0: 10.0, 1: 20.0, 2: 40.0}[k // 4] if k < 12 else 0.0 for k in range(len(faces))])
    q[1], q[2], q[-1] = -q[1], -q[2], 500.0
    m = ras_read.Mesh(np.array([*cells, (450.0, 100.0)]), np.zeros(16), np.array(faces), toward, np.arange(16) < 15)
    look = ras_read.Places.__new__(ras_read.Places)
    look.pl = SimpleNamespace(mesh=m, face_flow=np.array([q, 2 * q], "float32"), wse=np.array([[*np.repeat(level, 5), 0.0]] * 2))
    look.sc = SimpleNamespace(cell_ft=100.0)
    look.depth = SimpleNamespace(ground=SimpleNamespace(at=lambda p: np.where(p[:, 1] < -60, 12.0, 20.0)))
    return look


@pytest.mark.parametrize("x", [150.0, 180.0, 210.0])  # on the sides of the cells, inside the cells above it, and inside those below it
def test_what_runs_through_a_bank_is_told_from_what_runs_over_it(x):
    crest = [(x, 200.0), (x, -200.0)]
    count = lambda *level, crest=crest: [q.tolist() for q in mesh_across(crest, level).across(crest)]  # noqa: E731
    assert count(15.0, 15.0, 15.0) == [[30.0, 60.0], [40.0, 80.0]]  # the water stands over the gap alone
    assert count(15.0, 21.0, 11.0) == [[50.0, 100.0], [20.0, 40.0]]
    assert count(25.0, 25.0, 25.0) == [[0.0, 0.0], [70.0, 140.0]]
    assert count(15.0, 15.0, 15.0, crest=crest[::-1]) == [[-30.0, -60.0], [-40.0, -80.0]]  # up the valley
    short = [(x, 200.0), (x, 40.0)]
    assert count(15.0, 15.0, 15.0, crest=short) == [[10.0, 20.0], [0.0, 0.0]]  # the rest gets around its end
    assert count(15.0, 15.0, 15.0, crest=[(x, 200.0), (x, 80.0), (x + 30.0, 80.0), (x + 30.0, 200.0)]) == [[0.0, 0.0], [0.0, 0.0]]  # it turns back


def test_the_roads_file_says_what_runs_through_a_bank_and_what_gets_around_it():
    """Above Reno OpenEAP said that the flood runs through the bank of Interstate 80. It ran along that bank and got past a quarter of a mile from the stream."""
    from openeap.hec import road_results
    from openeap.hec.roads import Way

    def row(level, crest=((150.0, 200.0), (150.0, -200.0)), how="wall", past=(70.0, 140.0), beside=15.0, over=20.0):
        look = mesh_across(crest, level)
        look.pl.t_hr, look.pl.top = np.array([1.0, 2.0]), np.full(16, beside)
        look.pl.wse[:, 7] = beside
        look.beside, look.flow = (lambda s, crest: (7, 9)), (lambda s: np.array(past))
        road = SimpleNamespace(kind="road", s=1000.0, key="mill_rd", name="Mill Rd", mile=0.19, crest=list(crest))
        r, = road_results.rows("sdf", [Way(road, how, top=over)], look.pl, look, 0.0, 0.0)
        return r["through_cfs"], r["around_cfs"]

    assert row((15.0, 15.0, 15.0)) == (60, 80)  # what runs over a gap in the bank gets around the road too while that is dry at the stream
    assert row((15.0, 25.0, 15.0), beside=25.0) == (20, 0)  # and here it stands over the road
    assert row((15.0, 15.0, 15.0), past=(300.0, 500.0)) == (60, 440)
    assert row((15.0, 15.0, 15.0), how="open") == row((15.0, 15.0, 15.0), how="structure") == row((15.0, 15.0, 15.0), crest=()) == ("", "")


def test_the_plan_says_where_a_flood_flows_around_a_road():
    from openeap.hec import road_report

    said, wall = [], "blocked: water gets past only by running over it"
    row = dict(scenario="sdf", road="I-80", river_mile=2.6, what=wall, guessed="", peak_flow_cfs=13719.0, around_cfs=13388.0, through_cfs=331.0, road_ft=-380.1, level_above_ft=-403.8, level_below_ft=-419.9, over_road_ft=0.0, over_from_hr=None)
    rep = SimpleNamespace(add=lambda id, stage, status, text, ref, value: said.append((text, value)))
    road_report.gate(rep, [row, {**row, "scenario": "sunny_day"}, {**row, "road": "Conway Ln", "river_mile": 0.75, "around_cfs": 5000.0}, {**row, "road": "E 2nd St", "river_mile": 4.11}])
    road_report.gate(rep, [{**row, "around_cfs": 90.0, "peak_flow_cfs": 95.0}, {**row, "around_cfs": None}])  # next to nothing, and results of an older version
    assert "Water gets around I-80 (mile 2.6) and E 2nd St (mile 4.11). What gets past there does so where the bank ends or lies lower" in said[0][0] and "gets around" not in said[1][0] and "gets around" not in said[0][1]
    *_, (_, what), (_, _, did) = road_report.blocks([row])
    assert did[0][-1] == "dry, flows around" and "Where water flows around a road" in what
    *_, (_, what), (_, _, did) = road_report.blocks([{**row, "around_cfs": 5000.0}])
    assert did[0][-1] == "dry" and "flows around" not in what
    *_, (_, _, did) = road_report.blocks([{**row, "over_road_ft": 1.2, "over_from_hr": 0.5}])
    assert did[0][-1] == "1.2 from 0:30, most flows around"


def test_water_that_runs_through_a_blocked_bank_in_2d_is_named(banks, monkeypatch):
    """Tennessee, a plain grid without cell sides along the banks: 4,500 of 10,100 cfs ran through the bank of a highway, and none in the unaltered model."""
    from openeap.expert import doctor
    from openeap.expert.fixes import with_fixes
    from openeap.hec import road_report

    row = dict(scenario="sunny_day", key="state_hwy_9", road="State Hwy 9 / Mill Rd", river_mile=0.69, what="blocked: water gets past only by running over it", guessed="", peak_flow_cfs=8000.0,
               through_cfs=4500.0, road_ft=13.4, level_above_ft=9.0, level_below_ft=8.5)
    rows, peaks = [row], {"sunny_day": 9000.0, "sdf": 30000.0}
    monkeypatch.setattr(road_report, "read", lambda folder: rows)
    run, _ = answer(banks, method="2d", roads="blocked", bank_faces=False)
    f, = with_fixes(doctor.leaking(run, peaks), doctor.desk(run))
    assert f.id == "bank_leaks" and f.severity == "wrong" and "4,500 cfs of the 8,000 cfs that get past State Hwy 9 / Mill Rd (mile 0.69), which is blocked in this model, run through its bank below its top" in f.says
    assert f.fixes[0].changes == {"ras": {"bank_faces": None}}
    rows.append({**row, "scenario": "sdf", "road": "Test Railway", "key": "test_railway", "peak_flow_cfs": 20000.0, "through_cfs": 9000.0})
    f, = doctor.leaking(run, peaks)
    assert "9,000 cfs of the 20,000 cfs that get past Test Railway" in f.says and f.says.endswith("The same at State Hwy 9 / Mill Rd.") and f.run == "sdf"
    # a small part of the water, or next to nothing of the dam's flood, the road is open, or the results are of an older version
    for sound in ({"through_cfs": 1500.0}, {"peak_flow_cfs": 700.0, "through_cfs": 170.0}, {"what": "open, 40 ft wide"}, {"run": "open"}, {"through_cfs": None}):
        rows[:] = [{**row, **sound}]
        assert doctor.leaking(run, peaks) == []


def test_a_road_that_stops_the_flood_is_asked_about_once_and_by_its_name(banks, monkeypatch):
    from openeap.expert import doctor
    from openeap.expert.finding import Finding, Place
    from openeap.expert.fixes import with_fixes
    from openeap.hec import ras_scene, road_report

    row = dict(scenario="sunny_day", key="state_hwy_9", road="State Hwy 9 / Mill Rd", river_mile=0.69, what="blocked: water gets past only by running over it", guessed="", peak_flow_cfs=300.0,
               road_ft=3.4, level_above_ft=9.0, level_below_ft=1.0)
    rows = [row]
    monkeypatch.setattr(road_report, "read", lambda folder: rows)
    run, _ = measured(banks, roads="blocked")
    stop = Finding("flood_stopped", "check", "Something across the valley stops most of this flood.", run="sunny_day", numbers={"has": 300.0, "expected": 9000.0, "mile": 0.72})
    f, = doctor._at_roads(run, [stop])
    assert f.id == "road_holds" and "9,000 cfs come to State Hwy 9 / Mill Rd and only 300 cfs get past, so the maps show little flood below it" in f.says and "holds the water back by 8 ft" in f.says
    stop.numbers["ground"] = 7.0  # Kansas: the ground right below the dam holds it, and the road is only near by
    first, road = doctor._at_roads(run, [stop])
    assert first is stop and road.id == "road_holds" and "9,000 cfs" not in road.says
    stop.numbers["ground"] = 0.0
    stop.numbers["has"] = 4200.0
    assert "only 4,200 cfs get past, so the maps show a smaller flood below it" in doctor._at_roads(run, [stop])[0].says
    stop.numbers["has"] = 300.0
    stop.numbers |= {"mile": 0.95, "pond": 0.4}  # an interstate in Arkansas: what little leaves the pond above it does so 900 ft beside the crossing
    rows.append({**row, "scenario": "sdf", "level_above_ft": 14.0})  # and the design flood stands higher against it
    f, = doctor._at_roads(run, [stop])
    assert "In the sunny-day breach 9,000 cfs come to State Hwy 9 / Mill Rd and only 300 cfs get past" in f.says and "holds the water back by 13 ft in the design flood" in f.says
    rows[:] = [{**r, "run": "blocked"} for r in rows]
    rows += [{**r, "run": "open", "what": "open, 40 ft wide", "level_below_ft": r["level_above_ft"]} for r in rows[:2]]  # run open too: the maps hold the worse of the two
    assert doctor._at_roads(run, [stop]) == []
    # FEMA's own model has a bridge there. It stands in the model with the roads open alone. The question about the closed one said that the bridge has "the opening that FEMA's model gives it"
    assert doctor._at_roads(run, [stop], {"open": [0.68, 1.02]}) == []
    for r in rows[2:]:
        r["what"] = "open, as in FEMA's model"
    f, = doctor._at_roads(run, [replace(stop, numbers={**stop.numbers, "mile": 0.72}, evidence=[doctor.OPEN_MODEL])], {"open": [0.68, 1.02]})
    assert "9,000 cfs come to State Hwy 9 / Mill Rd, FEMA's bridge 0.68 miles below the dam, and only 300 cfs get past" in f.says and "has the opening that FEMA's model gives it" in f.says
    stop.numbers |= {"mile": 1.5, "pond": 1.1}  # something else stands there
    assert doctor._at_roads(run, [stop]) == [stop] and with_fixes([stop], doctor.desk(run))[0].fixes[0].changes == {"ras": {"roads": "both"}}
    stop.numbers |= {"road": 0.0}  # South Carolina: the dam of a private pond, which no answer about roads opens
    x, y = ras_scene.projection(int(session.sheet(run, "ras").get("epsg"))).transform(-82.4321, 34.7654)
    stop.places = [Place("1.5 miles below the dam", 1.5, x, y)]
    way, = with_fixes([stop], doctor.desk(run))[0].fixes
    assert not way.changes and "If it is a dam, enter it in guided setup" in way.by_hand and "(34.76540, -82.43210 on any map)" in way.by_hand
    stop.places = []  # a run measured before places had coordinates
    assert "at this place. If it is a dam" in with_fixes([stop], doctor.desk(run))[0].fixes[0].by_hand


def test_an_open_road_is_not_called_closed(banks, monkeypatch):
    """Connecticut, 1D, every road set to open: the question about a flood that got much smaller blamed "a closed road", and offered nothing but to keep the run. What held the water was an opening of 20 ft, which
    OpenEAP had guessed from the width of the stream."""
    from openeap.expert import cards, doctor
    from openeap.expert.finding import Finding, Place
    from openeap.expert.fixes import with_fixes
    from openeap.hec import other_dams_results, road_report

    row = dict(scenario="sunny_day", key="state_hwy_9", road="State Hwy 9 / Mill Rd", river_mile=0.69, what="open, 20 ft wide", by="the width of the stream", guessed="width", peak_flow_cfs=1300.0,
               road_ft=9.4, level_above_ft=9.0, level_below_ft=3.5, bed_fall_ft=1.5)
    rail = {**row, "key": "test_railway", "road": "Test Railway", "river_mile": 2.07, "level_above_ft": 11.0}
    rows = [row, {**row, "scenario": "sdf", "level_above_ft": 8.0}]
    monkeypatch.setattr(road_report, "read", lambda folder: rows)
    run, _ = measured(banks, roads="open")
    look = lambda *found: with_fixes(doctor._at_roads(run, list(found)), doctor.desk(run))  # noqa: E731
    stop = Finding("flood_stopped", "check", "Something across the valley stops most of this flood. A closed road does that.", run="sunny_day", numbers={"has": 1300.0, "expected": 2700.0, "mile": 0.72, "road": 1.0},
                   places=[Place("0.72 miles below the dam (river station 9000)", 0.72)])

    f, = look(stop)
    assert f.id == "road_holds" and "In the sunny-day breach 2,700 cfs come to State Hwy 9 / Mill Rd and only 1,300 cfs get past, so the maps show a smaller flood below it. " in f.says
    assert "State Hwy 9 / Mill Rd (mile 0.69) is open in this model, 20 ft wide, and holds the water back by 4 ft in the sunny-day breach. That width is a guess" in f.says and "closed" not in f.says and "blocked" not in f.says
    assert not f.fixes[0].changes and "'Road by road'" in f.fixes[0].by_hand and "opening under this road" in f.fixes[0].by_hand and [o.label for o in cards.options(f)] == ["Keep it as it is"]
    assert look()[0].says.startswith("State Hwy 9")  # also where nothing stops the flood: the guess rules the levels above the road and the flood below it
    rows.append(rail)
    f, = look()
    assert f.says.startswith("Test Railway (mile 2.07) is open in this model, 20 ft wide, and holds the water back by 6 ft") and "Those widths are guesses" in f.says and "under each of these roads" in f.fixes[0].by_hand
    assert f.about == "test_railway state_hwy_9" and f.numbers["has"] == 6.0
    run, _ = answer(banks, roads="each", road_state_hwy_9="open", road_bank_at_mile_1_72="blocked", road_test_railway="open")
    assert look()[0].fixes[0].by_hand.startswith("Press 'Change the roads'")

    rows[:] = [{**row, "what": "open, 125 ft wide and cut down to the stream: the opening in the lidar ends 2 ft above it", "by": "the lidar", "guessed": ""}]  # nothing is guessed: the bank beside the opening holds it
    f, = look(stop)
    assert f.id == "flood_stopped" and "The road is open in this model, 125 ft wide, as the lidar shows it. The rest of its bank stands in HEC-RAS" in f.says and "closed" not in f.says and f.about == "state_hwy_9"
    assert f.fixes[0].label == "If the bank can wash out, enter a wider opening" and f.numbers["has"] == 1300.0 and look() == []
    f, = with_fixes(doctor._at_roads(run, [stop], {"": [0.31, 0.7]}), doctor.desk(run))  # a bridge of FEMA's own model stands there. No list of roads has it, and no answer about roads changes it
    assert f.id == "flood_stopped" and "2,700 cfs come to FEMA's bridge 0.7 miles below the dam and only 1,300 cfs get past" in f.says and "closed" not in f.says and "another dam" not in f.says
    assert not f.fixes[0].changes and "'Delete Bridge and/or Culvert'" in f.fixes[0].by_hand
    rows[:] = [{**rows[0], "scenario": "sdf"}, {**rows[0], "level_above_ft": 6.0}]  # so it does in the larger flood, and not in the one that is asked about
    assert "It is not the road there" in look(stop)[0].says

    rows[:] = [{**row, "level_above_ft": 6.0}]  # it holds back 1 ft, and the flood gets smaller for another reason
    f, = look(stop)
    assert f.id == "flood_stopped" and "2,700 cfs come to a place 0.72 miles below the dam (river station 9000) and only 1,300 cfs get past" in f.says and "It is not the road there: State Hwy 9 / Mill Rd (mile 0.69) is open in this "
    assert "holds the water back by less than 2 ft" in f.says and "closed" not in f.says and "OpenEAP knows no other dam at this place" in f.fixes[0].by_hand
    rows[:] = [{**row, "what": "blocked: water gets past only by running over it", "guessed": "", "level_above_ft": 6.0}]
    assert "is blocked in this model, and holds the water back by less than 2 ft" in look(stop)[0].says
    fall = dict(level_above_ft=6.0, bed_above_ft=4.0, bed_fall_ft=2.0)  # the stream falls right below the road, so the water there says nothing about the water above
    rows[:] = [{**row, **fall}]
    f, = look(stop)
    assert f.id == "flood_stopped" and "State Hwy 9 / Mill Rd (mile 0.69) is open in this model, 20 ft wide, and the streambed falls by 2 ft there. Either its opening is too narrow" in f.says and "not the road" not in f.says
    assert f.fixes[0].label == "Enter how wide the opening really is" and "opening under this road" in f.fixes[0].by_hand
    rows[:] = [{**row, **fall, "by": "you", "guessed": ""}]
    assert look(stop)[0].fixes[0].label == "If the bank can wash out, enter a wider opening"
    rows[:] = [{**row, **fall, "what": "blocked: water gets past only by running over it", "guessed": "", "road_ft": 7.5}]
    f, = look(stop)
    assert f.id == "road_holds" and "holds the water back by 2 ft in the sunny-day breach. The model has it blocked" in f.says and "1,300 cfs get past" in f.says
    rows[:] = [{**row, "level_above_ft": None}]  # results of an older version
    assert look(stop) == [stop]
    rows[:] = [{**row, "level_above_ft": 6.0}]  # Connecticut: a road with a bank a little higher up, and at the place itself one without
    assert "It is not the road there: State Hwy 9 / Mill Rd" in look(replace(stop, numbers={**stop.numbers, "pond": 0.5}))[0].says
    assert "It is not the road there: the lidar shows no bank under it" in look(replace(stop, numbers={**stop.numbers, "pond": 0.7}))[0].says
    rows[:] = [{**row, "level_above_ft": 6.0}, {**row, "key": "mill_rd_2", "road": "Mill Rd, other roadway", "river_mile": 0.66, "level_above_ft": 12.0}, {**row, "scenario": "sdf", "river_mile": 0.67, "level_above_ft": 30.0}]
    f, = look(stop)  # Kentucky: of a highway's two roadways the second one holds the pond above both
    assert f.id == "road_holds" and "come to Mill Rd, other roadway and only 1,300 cfs get past" in f.says
    rows[:] = [rail]  # the road map has a road there, and the lidar shows no bank under it
    f, g = look(stop)
    assert f.id == "flood_stopped" and "It is not the road there: the lidar shows no bank under it. Either the valley is so wide there" in f.says and g.id == "road_holds" and "1,300 cfs" not in g.says
    assert "OpenEAP knows no other dam at this place" in f.fixes[0].by_hand
    unknown = replace(stop, numbers={**stop.numbers, "road": 0.0})
    assert look(unknown)[0] is unknown and "OpenEAP knows no road and no other dam at this place" in unknown.fixes[0].by_hand
    monkeypatch.setattr(other_dams_results, "read", lambda folder: [{"river_mile": 0.7}])  # another dam of the model stands there: _at_dams asks about it
    assert look(stop)[0] is stop


def test_a_guessed_opening_is_asked_about_where_the_roads_ran_both_ways(banks, monkeypatch):
    """The maps then hold the worse of the two floods, and the one with the roads open is as small below the road as the guess makes it."""
    from openeap.expert import doctor
    from openeap.expert.finding import Finding
    from openeap.hec import road_report

    row = dict(scenario="sunny_day", key="state_hwy_9", road="State Hwy 9 / Mill Rd", river_mile=0.69, peak_flow_cfs=1300.0, road_ft=9.4, level_above_ft=14.0, level_below_ft=3.5)
    shut = {**row, "run": "blocked", "what": "blocked: water gets past only by running over it", "by": "you", "guessed": ""}
    open_ = {**row, "run": "open", "what": "open, 20 ft wide", "by": "the width of the stream", "guessed": "width", "level_above_ft": 9.0}
    rows = [shut, open_]
    monkeypatch.setattr(road_report, "read", lambda folder: rows)
    run, _ = measured(banks, roads="both")
    stop = lambda *evidence, **n: Finding("flood_stopped", "check", "A closed road does that.", list(evidence), run="sunny_day", numbers={"has": 300.0, "expected": 2700.0, "mile": 0.72, "road": 1.0, **n})  # noqa: E731
    f, = doctor._at_roads(run, [stop()])
    assert f.id == "road_holds" and "300 cfs" not in f.says and "is open in this model, 20 ft wide, and holds the water back by 6 ft" in f.says  # so little gets past in the model with the road blocked
    f, = doctor._at_roads(run, [stop(), stop(doctor.OPEN_MODEL, has=1300.0)])
    assert "2,700 cfs come to State Hwy 9 / Mill Rd and only 1,300 cfs get past" in f.says
    rows[1] = {**open_, "level_above_ft": 4.0}
    assert doctor._at_roads(run, [stop(), stop(doctor.OPEN_MODEL, has=1300.0)]) == []


def test_the_question_says_what_the_water_against_the_dam_does():
    """Where a closed road ponds the flood up to the dam, most of it gets past the road in the end. "24,991 cfs come to it and only 23,399 get past, so the maps show a smaller flood" missed the point."""
    from openeap.expert import doctor
    from openeap.expert.finding import Finding

    f = Finding("flood_stopped", "check", "", run="sdf", numbers={"has": 23399.0, "expected": 24991.0, "at_dam": 24991.0, "free": 41000.0})
    assert doctor._past(f, "Mill Rd") == "In the design flood breach the water above Mill Rd stands against the dam, so the breach lets out 25,000 cfs at most, where 41,000 cfs would come with nothing below it. "
    f.numbers["has"] = 5000.0
    says = doctor._past(f, "Mill Rd")
    assert "25,000 cfs come to Mill Rd and only 5,000 cfs get past, so the maps show little flood below it. The water above Mill Rd stands against the dam" in says


def test_the_checks_know_where_the_stream_map_counts_which_mile(banks):
    import numpy as np

    from openeap.expert import context
    from openeap.hec import ras_scene

    run, _ = measured(banks, roads="blocked")
    reach, river = ras_scene.Reach.of(run), np.array(context.from_run(run, "sunny_day")["reach"]["river"])
    to = ras_scene.projection(int(session.sheet(run, "ras").get("epsg")))
    assert river[0, 2] == 0.0 and (np.diff(river[:, 2]) > 0).all() and len(reach.crossings) > 1
    for c in reach.crossings:  # a road lies where the line has its mile
        x, y = to.transform(c["longitude"], c["latitude"])
        assert np.hypot(np.interp(c["river_mile"], river[:, 2], river[:, 0]) - x, np.interp(c["river_mile"], river[:, 2], river[:, 1]) - y) < 60.0


# ------------------------------------------------------------------ the question, everywhere it is asked


def test_where_no_road_crosses_openeap_looks_in_the_lidar_and_asks_only_about_what_it_finds(banks, monkeypatch):
    pytest.importorskip("streamlit")
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    import openeap.project as P

    crossings(banks, [])
    run, s = answer(banks, roads=None)
    wait = s.var("roads_wait")
    assert roads.waiting(s) and not s.open and "No road or railroad on the map crosses the river" in wait.why and "asks only if there is one" in wait.why
    monkeypatch.setenv("OPENEAP_PROJECT", str(banks.path))
    monkeypatch.setenv("OPENEAP_OFFLINE", "1")
    at = AppTest.from_file(str(Path(P.__file__).with_name("webui.py")), default_timeout=60)
    at.session_state["path"] = str(banks.path)
    at.run()
    at.sidebar.radio[0].set_value("2. HEC models").run()
    assert not at.exception and "Look in the lidar" in {b.label for b in at.button} and not any("roads" in x.label for x in at.radio)
    run, s = measured(banks)  # three banks that no map names
    assert [v.key for v in s.open] == ["roads"] and s.var("roads").why.startswith("3 banks across the valley can hold the flood back: Bank that the road map does not name")
    crossings(banks, [], bare=True)
    monkeypatch.setattr(ground, "fetch", dem)
    said = []
    run = banks.hms_run(banks())
    roads.measure(run, said.append, object())
    s = session.sheet(run, "ras")
    assert not s.open and not roads.waiting(s) and s.var("roads").kind == "note" and s.get("roads") == "no road crosses", s.var("roads")
    assert any("No bank across the valley can hold the flood back" in x for x in said), said


def test_roads_that_could_not_be_looked_up_are_not_taken_for_none(banks):
    crossings(banks, None)
    run, s = answer(banks, roads=None)
    v, = s.open
    assert v.key == "without_roads" and "look-up failed" in v.label and "openeap research" in v.why
    assert "OpenEAP suggests" not in s.unanswered() and "go_on" in s.unanswered()
    run, s = measured(banks, without_roads="go_on")
    assert [v.key for v in s.open] == ["roads"]  # the lidar shows the banks all the same
    assert any("were not known" in x for x in roads.summary([], run))
    run, s = answer(banks, roads="blocked")
    crossings(banks, [])
    run, s = answer(banks)
    assert s.get("roads") == "blocked" and not s.open and not entries.look({"ras": s}) and not any("were not known" in x for x in roads.summary([], run))  # looked up since


def test_the_roads_wait_until_the_lidar_and_the_project_are_tied(banks):
    # the terminal measured without end, because nothing can be measured without the tie, and the list where it is entered never came
    crossings(banks, "same", without=("dam.crest_elev_navd88_ft", "dam.line", "reservoir.shape", "project.datum_offset_ft"))
    run, s = answer(banks, roads="each")
    assert s.get("datum_offset_ft") is None and s.var("roads_wait") and not roads.waiting(s)
    run, s = answer(banks, method="2d")
    session.edit(banks.path, run, "ras", {"datum_offset_ft": 300.0})
    assert roads.waiting(session.sheet(banks.hms_run(banks()), "ras"))


def test_an_answer_about_the_roads_stays_on_the_list_while_nothing_is_measured(banks):
    crossings(banks, [], without=("dam.crest_elev_navd88_ft", "dam.line", "reservoir.shape", "project.datum_offset_ft"))
    run, s = answer(banks, roads=None)
    assert s.var("roads_wait") and "roads" not in s.values()
    run, s = answer(banks, roads="both")
    assert s.get("roads") == "both" and "roads_wait" not in s.values()


def test_the_terminal_goes_through_the_roads(banks):
    measured(banks, roads="blocked")
    answer(banks, roads=None)
    r = CliRunner().invoke(main, ["models", str(banks.path), "--offline"], input="\neach\n1\n3\n1\n2\n10\n6\n\n\n\n2\n\n")  # road by road; the box culvert's number, width and height; debris none
    y = yaml.safe_load(banks.path.read_text())["models"]["ras"]
    assert "3 banks across the valley can hold the flood back" in r.output and y["roads"] == "each", r.output
    assert (y["road_state_hwy_9"], y["road_bank_at_mile_1_72"], y["road_test_railway"]) == ("blocked", "structure", "open"), r.output
    assert (y["road_bank_at_mile_1_72_count"], y["road_bank_at_mile_1_72_width_ft"], y["road_bank_at_mile_1_72_height_ft"]) == (2, 10, 6), r.output
    assert "2 x box culvert, 10 ft wide and 6 ft high" in r.output


def test_the_web_page_shows_all_roads_at_once(banks, monkeypatch):
    pytest.importorskip("streamlit")
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    import openeap.project as P

    measured(banks, roads="each")
    monkeypatch.setenv("OPENEAP_PROJECT", str(banks.path))
    monkeypatch.setenv("OPENEAP_OFFLINE", "1")
    at = AppTest.from_file(str(Path(P.__file__).with_name("webui.py")), default_timeout=60)
    at.session_state["path"] = str(banks.path)
    at.run()
    at.sidebar.radio[0].set_value("2. HEC models").run()
    assert not at.exception
    mine = [x for x in at.radio if "river mile" in x.label]
    assert len(mine) == 3 and all(x.value == "blocked" for x in mine)
    mine[0].set_value("structure").run()
    assert not at.exception and yaml.safe_load(banks.path.read_text())["models"]["ras"]["road_state_hwy_9"] == "structure"
    assert "Clear width between the abutments, piers included" in {x.label for x in at.text_input}
    next(b for b in at.button if b.label == "Go on with 2 blocked roads").click().run()
    y = yaml.safe_load(banks.path.read_text())["models"]["ras"]
    assert not at.exception and y["road_bank_at_mile_1_72"] == y["road_test_railway"] == "blocked"
    assert "Run HEC-RAS" in {b.label for b in at.button} and "Change the roads" in {b.label for b in at.button}


def test_the_levels_of_a_blocked_road_start_above_the_stream_when_a_section_ends_on_low_ground(banks):
    # the road runs on over a ridge down into the next valley, where the ground is lower than this stream: HEC-RAS stopped at the start
    from openeap.hec import ras1d, road_files

    run, s = answer(banks, method="1d", roads="blocked")
    roads.measured(run, ras_scene.Reach.of(run), s.values(), object())
    k = ras1d.build(run, s, object()).scene.nodes[0]
    level = lambda: float(next(x for x in road_files.node(k) if x.startswith("BC HTab HWMax=")).split("=")[1])  # noqa: E731
    bed, over = k.up.low, k.way.road.over + k.off
    assert level() > over
    k.up.z = np.r_[k.up.z[:-1], bed - 20.0]
    assert level() > over > bed


def test_a_first_look_has_smaller_tables_for_the_roads_and_the_real_runs_have_not(banks):
    """HEC-RAS works some ten seconds on the table of each blocked road, and a first look at the highest water does without most of its points."""
    from openeap.hec import ras_model

    run, _ = answer(banks, method="1d", roads="blocked")
    size = ("BC HTab FreeFlow Pts= 40 ", "BC HTab Sub Flow Curves= 20 ", "BC HTab Sub Flow Pts= 20 ")
    for look in (True, False):
        b, _, prj, _ = ras_model.write_model(run, http=object(), look=look)
        lines = prj.with_suffix(".g01").read_text().splitlines()
        at = [i for i, x in enumerate(lines) if x.startswith("BC HTab HWMax=")]
        assert len(at) == len(b.scene.nodes) > 0 and all((tuple(lines[i - 3:i]) == size) is look for i in at)


def test_a_hollow_close_behind_a_blocked_road_does_not_switch_on_with_all_of_its_depth(banks, monkeypatch):
    """In Pennsylvania a hollow of 212 by 20 ft lies beside the creek below a blocked road. In the section close behind that road it carried flow from its ridge on: the flow area grew by two thirds at once, and the
    solution did not settle at 244 steps of the design flood."""
    from openeap.hec import ras1d, ras1d_files

    run, s = answer(banks, method="1d", roads="blocked")
    roads.measured(run, ras_scene.Reach.of(run), s.values(), object())
    beside = []
    monkeypatch.setattr(ras1d, "still_ground", lambda sta, z, n, b, way=None, road=False, loops=(): beside.append(road) or [(float(sta[0]), float(b[0]) - 50.0, 460.0)])
    sc = ras1d.build(run, s, object()).scene
    after = {id(k.down): sc.valley[sc.valley.index(k.down) + 1] for k in sc.nodes}
    near = [x for x in sc.valley if x.behind]
    assert len(after) >= 2 and near[1:] == list(after.values())  # the first one stands behind the dam

    def flags(x):
        lines = ras1d_files._section(x, sc, "now")
        return lines[lines.index("Permanent Ineff=") + 1].split()[0]

    assert {flags(x) for x in near} == {flags(k.down) for k in sc.nodes} == {"T"}
    # nor right below the dam: in Tennessee a flat of 350 ft there switched off when the falling flood passed that level, and no solver and no step got over it. Everywhere else it does
    assert [flags(x) for x in sc.valley[:2]] == ["T", "T"] and sc.valley[1].behind and flags(next(x for x in sc.valley[2:] if not x.lasts)) == "F"
    assert sum(beside) == 3 * len(after)  # the two sections at each road, and the one close behind it


def test_the_first_section_below_a_road_has_nothing_of_its_fill_in_it(banks, monkeypatch):
    """In Maryland and in Minnesota it had half the room of the next one 36 ft further on, because the fill went on beside the stream. The flood fell over the road into it and swung between the two."""
    from pyproj import Transformer

    from openeap.hec import ras1d

    plain, mill, bare = ground.fetch, -0.01 * FT, []  # bare: the terrain without the fill

    def fetch(area, epsg, step, http, *a, **k):
        g = plain(area, epsg, step, http, *a, **k)
        r, c = np.indices(g.z.shape)
        lon, lat = Transformer.from_crs(epsg, 4326, always_xy=True).transform((g.x0 + (c + .5) * g.step).ravel(), (g.y1 - (r + .5) * g.step).ravel())
        x, y = (((q - q0) * FT * f).reshape(g.z.shape) for q, q0, f in ((lon, TR.LON, np.cos(np.radians(TR.LAT))), (lat, TR.LAT, 1.0)))
        bare.append(ground.Ground(g.z.copy(), g.x0, g.y1, g.step, g.epsg))
        beside = (y < mill) & (y > mill - 75.0) & (x > 50.0)  # at the stream the fill ends 45 ft from the crest, and 30 ft further on beside it
        g.z[beside] = np.maximum(g.z[beside], 299.0)  # 4 ft under the crest and 13 ft over the stream
        return g

    monkeypatch.setattr(ground, "fetch", fetch)
    monkeypatch.setattr(ras1d, "_feet", lambda *a: {-1: 60.0, 1: 60.0})
    run, s = answer(banks, method="1d", roads="blocked")
    roads.measured(run, ras_scene.Reach.of(run), s.values(), object())
    b = ras1d.build(run, s, object())
    first = min(b.scene.nodes, key=lambda k: k.down.s).down
    q, e = np.arange(0.0, first.sta[-1], 5.0), (first.line[-1] - first.line[0]) / np.hypot(*(first.line[-1] - first.line[0]))
    at = first.line[0] + q[:, None] * e
    under, valley, has = b.ground.at(at), bare[-1].at(at), np.interp(q, first.sta, first.z)
    fill = under - valley > 5.0
    assert fill.sum() > 10 and has == pytest.approx(valley, abs=1.5)


def test_a_road_has_its_whole_crest_on_its_lower_side_too(banks, monkeypatch):
    """HEC-RAS works out the flow over a road with its upper and with its lower line, each as far as its own section reaches, above that section's ground and the level of its ineffective areas, and takes the
    smaller flow (tried with 6.6). The valley below a high bank is often much narrower than the pond above it: below Lake Needwood 39,000 cfs passed over a railroad in 1D, and 55,000 cfs in 2D."""
    from pyproj import Transformer

    from openeap.hec import ras1d, ras1d_files, road_files

    plain, mill = ground.fetch, -0.01 * FT

    def fetch(area, epsg, step, http, *a, **k):
        g = plain(area, epsg, step, http, *a, **k)
        r, c = np.indices(g.z.shape)
        lon, lat = Transformer.from_crs(epsg, 4326, always_xy=True).transform((g.x0 + (c + .5) * g.step).ravel(), (g.y1 - (r + .5) * g.step).ravel())
        x, y = (((q - q0) * FT * f).reshape(g.z.shape) for q, q0, f in ((lon, TR.LON, np.cos(np.radians(TR.LAT))), (lat, TR.LAT, 1.0)))
        g.z[(y < mill - 60.0) & (abs(x) > 150.0)] += 40.0  # a gorge from the foot of the bank on
        return g

    monkeypatch.setattr(ground, "fetch", fetch)
    run, s = answer(banks, method="1d", roads="blocked")
    roads.measured(run, ras_scene.Reach.of(run), s.values(), object())
    sc = ras1d.build(run, s, object()).scene
    k = min(sc.nodes, key=lambda q: q.up.s)

    def numbers(lines, n, width=8):
        out = [float(x[i:i + width]) for x in lines for i in range(0, len(x.rstrip()), width) if x[i:i + width].strip()]
        return np.array(out[:n])

    def over(level, whole=True):
        """By HEC-RAS's rule: (by the upper line, by the lower line), from the text of the model."""
        road = road_files.node(k)
        i = next(j for j, q in enumerate(road) if q.startswith("Deck Dist")) + 1
        points, i, flows = [int(v) for v in road[i].split(",")[4:6]], i + 1, []
        for n, x in zip(points, (k.up, k.down)):
            rows = -(-n // 10)
            sta, top = numbers(road[i:i + rows], n), numbers(road[i + rows:i + 2 * rows], n)
            i += 3 * rows
            text = ras1d_files._section(x, sc, "now")
            j = next(m for m, q in enumerate(text) if q.startswith("#Sta/Elev"))
            both = 2 * int(text[j].split("=")[1])
            g = numbers(text[j + 1:j + 1 + -(-both // 10)], both).reshape(-1, 2)
            at = np.arange(g[0, 0], g[-1, 0], 0.5)
            crest = np.maximum(np.interp(at, sta, top, left=np.inf, right=np.inf), np.interp(at, *g.T))
            if "Permanent Ineff=" in text:
                m = next(m for m, q in enumerate(text) if q.startswith("#XS Ineff"))
                still = numbers(text[m + 1:text.index("Permanent Ineff=")], 3 * int(text[m].split("=")[1].split(",")[0])).reshape(-1, 3)
                assert set(text[text.index("Permanent Ineff=") + 1].split()) == {"T"} and len(still) <= 10
                for a, b, z in still:
                    crest = np.where((at >= a) & (at <= b), np.maximum(crest, z), crest)
            flows.append(1.3 * float(np.sum(np.clip(level - crest, 0.0, None) ** 1.5)))
        return flows

    low = float(k.top_up[1].min())
    for deep in (1.0, 3.0, 6.0):
        up, down = over(low + deep)
        assert down == pytest.approx(up, rel=0.03) and up > 500.0
    assert k.down.crest[-1, 0] > 100.0
    text = ras1d_files._section(k.down, sc, "now")
    blocks = text[next(m for m, q in enumerate(text) if q.startswith("#XS Ineff")) + 1:text.index("Permanent Ineff=")]
    still = numbers(blocks, 99).reshape(-1, 3)
    a, b, level = next(q for q in still if q[0] == pytest.approx(k.down.sta[-1], abs=0.1))
    assert b >= a + k.down.crest[-1, 0] and level == pytest.approx(k.down.crest[0, 1], abs=0.01)  # that strip holds water up to the road, and counts from there on
    k.down.crest = None
    up, down = over(low + 6.0)
    assert down < 0.8 * up  # so it was


def test_a_road_no_higher_than_the_bed_is_left_out_of_a_1d_model(banks, monkeypatch):
    """Two low roads in Pennsylvania, one of them slantwise across the stream: HEC-RAS stopped at the start with ERROR AT BRIDGE."""
    from openeap.hec import ras1d

    run, s = answer(banks, method="1d", roads="blocked")
    roads.measured(run, ras_scene.Reach.of(run), s.values(), object())
    said = lambda b: [n for n in b.notes if "no higher than the bed of the stream" in n]  # noqa: E731
    b = ras1d.build(run, s, object())
    assert b.scene.nodes and not said(b)
    monkeypatch.setattr(ras1d, "HOLDS_FT", 30.0)  # as if these banks of 18 ft were that low
    b = ras1d.build(run, s, object())
    assert not b.scene.nodes and len(said(b)) == 1 and "water gets past at any level" in said(b)[0]


def test_a_narrow_opening_is_a_weir_of_its_shape_in_1d_too(banks):
    """In a single narrow cross section the finite volume solver holds the water as high as above it, as if nothing had to be spent on speeding it up. In a test valley with a bank across it, whose levels are
    known from a fine 2D grid, the water above an opening 60 ft wide stood 15 ft high instead of 20 that way. At a railroad in Pennsylvania 1.75 times as much went through as fits."""
    from openeap.hec import ras1d, ras1d_files, timing

    run, s = measured(banks, method="1d", roads="open", opening_ft=60)
    look = ras1d.build(run, s, object())
    nodes, off = look.scene.nodes, look.datum
    assert len(nodes) == 3 and not any(x.bank for x in look.scene.valley) and not any("squeezes" in n for n in look.notes)  # nobody knows yet which of them hold the flood back
    text = ras1d_files.geometry(look.scene, "6.60")
    assert all(k.inline and not k.shut for k in nodes) and text.count("#Inline Weir SE=") == 4  # with the dam's; no bridge, so no tables to work out
    for k in nodes:
        sta, z = k.top_up
        deep = z < k.way.road.level + off - 4.0
        assert z.min() == pytest.approx(max(k.up.bed, k.down.bed), abs=1.5) and np.trapezoid(deep.astype(float), sta) == pytest.approx(60, abs=25), (k.way.road.name, z.min(), k.up.bed)
        assert k.way.over == k.way.road.over and k.up.bed < k.way.road.over + off - 5.0  # its top is still where the water runs over the road
    plan = SimpleNamespace(sid="sdf", interval="5SEC", hours=10.0, one=SimpleNamespace(warmup_hr=3.0))
    assert timing.plan_s(look, plan, fresh=True) == timing.plan_s(look, plan)
    assert len(look.banks) == 3 and len(look.ways) == 3 and all(b.z.min() < b.z.max() - 5.0 for b in look.banks)  # the gate still holds the flow at each against what fits

    def built(share=0.3, above=9.0, **own):
        """The final model after a look in which the water stood so many feet over the bed above each road, and at that share of it below."""
        at = sorted((k.up.s, k.up.bed + above) for k in nodes) + sorted((k.down.s, max(k.up.bed, k.down.bed) + share * above) for k in nodes)
        at = np.array(sorted(at))
        run, s = answer(banks, **{"opening_ft": 60, "through_roads": "each", **own})  # an answer stays in the project
        b = ras1d.build(run, s, object(), water=ras1d.Water(*at.T))
        return len(b.scene.nodes), sum(x.bank for x in b.scene.valley), [n for n in b.notes if n.startswith("The flood squeezes")]

    weirs, tops, (note,) = built()
    assert (weirs, tops) == (3, 0) and "A cross section along the top of a road" in note and all(15 <= int(q) <= 40 for q in re.findall(r"(\d+)%", note)), (weirs, tops, note)
    assert built(share=0.95) == (0, 3, [])  # the water stands nearly as high below: the cross section comes closer
    assert built(above=60.0)[:2] == (0, 3)  # deep over the roads, which then leave most of the valley open
    assert built(share=0.95, through_roads="weir")[:2] == (3, 0) and built(through_roads="section") == (0, 3, [])


def test_a_model_that_stays_unstable_gets_its_open_roads_as_cross_sections(banks, fake, monkeypatch):  # noqa: F811
    from openeap.hec import ras_run

    good, stood = ras_run.compute, []

    def compute(prog, prj, i, limit, say):
        text = prj.with_suffix(".g01").read_text()
        stood.append(len(re.findall(r"Type RM Length L Ch R = 5 ", text)) - 1)  # but the dam
        if stood[-1]:
            raise HecError("HEC-RAS did not finish the plan: Unsteady Went Unstable.")
        return good(prog, prj, i, limit, say)

    monkeypatch.setattr(ras_run, "compute", compute)
    answer(banks, method="1d", roads="open")
    said = []
    meta = ras_model.run_model(banks.hms_run(banks()), said.append, PROG, http=object())
    assert stood[0] == 3 and stood[-1] == 0 and stood.count(0) > 3, stood
    assert sum("open roads stand in the model as a weir with the shape of its opening. So this model has a cross section along the top of the road" in x for x in meta["notes"]) == 1, meta["notes"]
    assert any("Computing it once more with a cross section along the top of the road" in x for x in said)
    answer(banks, method="1d", roads="open", through_roads="weir")  # what somebody chose stays
    with pytest.raises(HecError, match="Unstable"):
        ras_model.run_model(banks.hms_run(banks()), said.append, PROG, http=object())


def test_an_open_road_has_its_opening_over_the_stream_of_the_section_above():
    """HEC-RAS lets water over a weir only where it stands over the ground of the section above it. At a highway in Pennsylvania the opening lay 45 ft beside the channel, over the side of the valley."""
    from openeap.hec import ras1d

    valley = np.array([0.0, 580.0, 610.0, 618.0, 642.0, 650.0, 700.0, 1200.0]), np.array([1140.0, 1090.0, 1074.0, 1063.0, 1063.0, 1072.0, 1080.0, 1140.0])
    above = ras1d.Section(476.0, "29124", np.array([(0.0, 0.0), (1200.0, 0.0)]), 630.0, *valley, (618.0, 642.0), [(0.0, 0.05)])
    sta, crest = np.array([0.0, 200.0, 672.0, 677.0, 687.0, 692.0, 1200.0]), np.array([1120.0, 1132.0, 1127.9, 1063.2, 1063.2, 1127.6, 1126.8])

    def passes(by, h):  # over the crest, where it is higher than the ground
        x = np.arange(0, 1200, 0.5)
        return 2.6 * 0.5 * (np.clip(h - np.maximum(np.interp(x - by, sta, crest), np.interp(x, *valley)), 0, None) ** 1.5).sum()

    by = ras1d.over_the_channel(sta, crest, above, 1127.0)
    assert -65 < by < -35 and passes(by, 1080.0) > 5 * passes(0.0, 1080.0), (by, passes(by, 1080.0), passes(0.0, 1080.0))
    assert ras1d.over_the_channel(sta - 52.0, crest, above, 1127.0) == 0.0  # it stands right already
    # a road that is low all along, on a plain: nothing to gain
    flat = ras1d.Section(476.0, "29124", np.array([(0.0, 0.0), (1200.0, 0.0)]), 600.0, np.array([0.0, 1.0, 1199.0, 1200.0]), np.array([130.0, 100.0, 100.0, 130.0]), (590.0, 610.0), [(0.0, 0.05)])
    assert ras1d.over_the_channel(np.array([0.0, 300.0, 310.0, 330.0, 340.0, 1200.0]), np.array([108.0, 108.0, 101.0, 101.0, 108.0, 108.0]), flat, 108.0) == 0.0


def test_the_ground_right_above_an_open_road_lies_under_its_opening():
    """HEC-RAS lets as much over a weir as the water above it asks for, and that water has to come through the section above first. At Randolph Road below Lake Needwood humps beside the creek left it half of the
    opening's room. On a calm river HEC-RAS stopped there with "1D Solution went unstable" at every interval over 1 second."""
    from openeap.hec import ras1d

    sta = np.array([0.0, 880.0, 915.0, 920.0, 925.0, 940.0, 941.8, 945.0, 955.0, 960.0, 1000.0, 1415.0])
    z = np.array([283.7, 236.0, 228.87, 227.95, 228.6, 228.04, 228.36, 228.93, 228.43, 229.39, 233.0, 276.9])
    x = ras1d.Section(100.0, "44466", np.array([(0.0, 0.0), (1415.0, 0.0)]), 920.0, sta, z, (898.2, 941.8), [(0.0, 0.05)])
    road = np.array([0.0, 200.0, 880.0, 895.0, 915.0, 920.0, 955.0, 960.0, 970.0, 980.0, 1415.0]), np.array([283.7, 266.1, 245.4, 244.1, 228.18, 228.15, 228.15, 229.35, 234.9, 245.8, 276.9])
    ras1d.room_above(x, *road)
    at = np.arange(0.0, 1415.0, 0.5)
    before, now, crest = np.interp(at, sta, z), np.interp(at, x.sta, x.z), np.interp(at, *road)
    low = (at > 912.0) & (at < 962.0)
    assert (crest - now)[low].min() > 0.9 and (crest - before)[low].min() < 0.0 and (now <= before + 0.06).all()
    assert np.abs(now - before)[(at < 905.0) | (at > 1000.0)].max() < 0.06 and {898.2, 941.8} <= set(x.sta) and x.sta[-1] == 1415.0 and now.min() == pytest.approx(227.15, abs=0.02)


def test_an_open_road_gets_a_second_cross_section_close_above_it(banks):
    """So that HEC-RAS gives the weir the level at the road and not the one halfway up to the next section."""
    from openeap.hec import ras1d

    run, s = measured(banks, method="1d", roads="open", opening_ft=60, through_roads="weir")
    sc = ras1d.build(run, s, object()).scene
    v = sc.valley
    assert len(sc.nodes) == 3 and sum(x.above for x in v) == 3
    for k in sc.nodes:
        i = next(n for n, x in enumerate(v) if x is k.up)
        near, before = v[i - 1], v[i - 2]
        assert near.above and near.lasts and before.lengths[1] > 60.0
        assert k.up.s - near.s == pytest.approx(k.up.lengths[1], abs=0.5) and k.up.lengths[1] - 0.5 < near.lengths[1] < 40.0  # as far as the road is wide. The stream need not lie at the same place in both
        assert np.ptp(near.sta) == pytest.approx(np.ptp(k.up.sta), abs=20.0) and near.bed == pytest.approx(k.up.bed, abs=0.1)  # as wide as the one at the road, on the same ground
        sta, crest = k.top_up
        low = crest < crest.min() + 2.0
        assert all((crest - np.interp(sta, x.sta, x.z))[low].min() > 0.9 for x in (near, k.up))  # with room for all the water that the opening takes
        assert not LineString(near.line).intersects(LineString(k.up.line)) and not LineString(near.line).intersects(LineString(before.line))
    run, s = answer(banks, roads="blocked")
    assert not any(x.above for x in ras1d.build(run, s, object()).scene.valley)  # a road that holds the water back has a pond above it, and that is level


def test_the_loss_at_an_open_road_works_on_the_water_in_its_opening(banks):
    """In Illinois it worked on the water of the whole plain above the road, and that rocked to and fro against it, by 20,000 cfs."""
    from openeap.hec import ras1d, ras1d_files

    run, s = answer(banks, method="1d", roads="open", through_roads="section")
    sc = ras1d.build(run, s, object()).scene
    tops = [x for x in sc.valley if x.bank]
    assert tops and all(x.loss == (0.8, 0.8) if x.bank else x.loss is None for x in sc.valley)  # one number for both, because HEC-RAS 6.6 mixes the two up
    assert ras1d_files.geometry(sc, "6.60").count("Exp/Cntr(USF)=0.8,0.8") == len(tops)
    run, s = answer(banks, bank_expansion=0.9, bank_contraction=0.6)
    assert {x.loss for x in ras1d.build(run, s, object()).scene.valley if x.bank} == {(1.0, 1.0)}  # HEC-RAS takes no more than 1


def test_the_water_over_a_road_is_measured_from_the_road_in_the_model(banks):
    """In Arkansas the table of roads said 8 ft over the highway where the water hardly reached it: its level came from the edge of a wide opening and not from the road."""
    from types import SimpleNamespace as NS

    from openeap.hec import ras1d, road_results

    for method in ("1d", "2d"):
        run, s = answer(banks, method=method, roads="blocked")
        roads.measured(run, ras_scene.Reach.of(run), s.values(), object())
        b = (ras1d if method == "1d" else ras_scene).build(run, s, object())
        got = b.scene.nodes if method == "1d" else b.scene.links
        assert len(got) == 3
        for k in got:
            top = float((k.top_up[1] if method == "1d" else k.z).min()) - k.off
            assert k.way.over == pytest.approx(top, abs=0.01) and k.way.road.over == pytest.approx(top, abs=0.6), (method, k.way.road)
        k = got[0]
        pl = NS(wse=np.array([[1.0, 0.0], [1.5, 0.0], [3.0, 0.0]]) + k.way.over + k.off - 1.2, top=np.array([1.9, 0.0]) + k.way.over + k.off, t_hr=np.array([0.0, 1.0, 2.0]), mesh=NS(low=np.array([80.0, 78.5])))
        row, = road_results.rows("sdf", [k.way], pl, NS(beside=lambda s, crest: (0, 1), flow=lambda s: np.array([1.0, 2.0, 3.0])), k.off, 0.5)
        assert (row["road_ft"], row["over_road_ft"], row["over_from_hr"], row["bed_fall_ft"]) == (round(k.way.over, 1), pytest.approx(1.9, abs=0.05), 0.5, 1.5) and row["bed_above_ft"] == round(80.0 - k.off, 1)


def test_the_everyday_flow_over_a_low_road_is_not_taken_for_the_flood():
    """A plan had a road at mile 10 under water from 1:20 on, and the flood there at 10:00: the stream's everyday flow stood within an inch of its top."""
    from openeap.hec import road_results

    first = lambda *up: road_results._flooded_from(np.array(up), 10.0)  # noqa: E731
    assert first(9.95, 10.02, 10.15, 10.25, 10.9, 11.3) == 4
    assert first(10.4, 10.4, 11.5, 12.0) == 2  # closed, in the river's own way
    assert first(10.4, 10.4, 10.7) == 0  # the flood adds next to nothing to that
    assert first(5.0, 10.05, 10.2) == 2 and first(5.0, 5.0, 9.0) is None


def test_a_road_with_its_lowest_place_away_from_the_stream_says_where(banks):
    r = roads.Road("k", "Mill Rd", "road", 5280.0, (0.0, 0.0), 0.0, 9.0, 20.0, 0.0, over=12.0, low_ft=-480.0, gap=40.0)
    assert "12.0 ft, 12 ft above the streambed, 480 ft to the right of the stream" in roads.about(r)
    r.low_ft = 60.0
    assert "to the left" not in roads.about(r)


def test_a_road_that_the_flood_drowns_is_computed_with_the_2d_equations(banks):
    """Two blocked roads in Pennsylvania stood 31 ft under the design flood. By HEC-RAS's weir formula the flow over them jumped by more than the whole flood from step to step, and with the exponent
    that steadies it the water above them stood up to a foot too high."""
    from openeap.hec import road_files

    run, s = measured(banks, roads="blocked")
    b = ras_scene.build(run, s, http=object())
    ways = sorted(b.ways, key=lambda w: w.road.s)
    keys, top, y = [w.road.key for w in ways], [w.over + b.datum for w in ways], [w.road.at[1] for w in ways]  # the river runs south
    x0, y0, x1, y1 = ras_scene.Polygon(b.scene.perimeter).bounds
    X, Y = np.meshgrid(np.arange(x0, x1, 200.0), np.arange(y0, y1, 200.0))

    def seen(*beside):
        """The highest water, with these heights over the first two roads: above the first, below it, above the second, below it. The third stands deep under water."""
        level = np.select([Y > y[0], Y > (y[0] + y[1]) / 2, Y > y[1], Y > (y[1] + y[2]) / 2, Y > y[2]], [*(top[i // 2] + h for i, h in enumerate(beside)), top[2] + 9.0], top[2] + 8.9)
        return np.column_stack([X.ravel(), Y.ravel()]), level.ravel(), 200.0

    def built(high, **own):
        run, s = answer(banks, **own)
        g = ras_scene.build(run, s, http=object(), seen=ras_scene.FirstLook(ras_scene.Polygon(b.scene.perimeter), high=high))
        flags = [k.drowned for k in g.scene.links]
        assert [f"Conn OverFlow Method 2D={x}" in road_files.connection(k) for k, x in zip(g.scene.links, flags)] == [True] * 3
        return flags, [n for n in g.notes if n.startswith("The flood drowns")]

    deep = seen(10.0, 9.5, 8.0, 2.0)
    flags, (note,) = built(ras_scene.Highest(*deep, frozenset(keys[:2])))  # the first look had no room for the third road, so nobody knows how the water stands there
    assert flags == [True, False, False] and f"drowns {ways[0].road.name}: below the road the water stands at 95% of its height above" in note, note
    flags, (note,) = built(ras_scene.Highest(*deep, frozenset(keys)))
    assert flags == [True, False, True] and f"{ways[0].road.name} and {ways[2].road.name}: below these roads the water stands at 95% and 99%" in note, note
    assert built(ras_scene.Highest(*deep, frozenset(keys)), drowned_pct=97)[0] == [False, False, True]
    north = Y.ravel() > y[0]  # above the first road, where the flood is highest an hour before it is below
    hours = np.stack([deep[1] - np.where(north, 0.0, 4.0), deep[1] - np.where(north, 1.0, 0.0)])
    flags, (note,) = built(ras_scene.Highest(*deep, frozenset(keys), np.arange(len(north)), hours))
    assert flags == [False, False, True] and "the water stands at 99% of its height above" in note, note  # 5.5 of 10 ft over the first road while the most water runs over it
    assert built(None, drowned_pct=None) == ([False] * 3, [])  # no first look
    assert built(ras_scene.Highest(*seen(-2.0, -5.0, -3.0, -9.0), frozenset(keys[:2]))) == ([False] * 3, [])  # dry roads
    assert built(ras_scene.Highest(*deep, frozenset(keys)), over_roads="weir") == ([False] * 3, []) and built(None, over_roads="2d") == ([True] * 3, [])
    run, s = answer(banks, over_roads=None)
    high, dry = (ras_scene.Highest(*a, frozenset(keys)) for a in (deep, seen(-2.0, -5.0, -3.0, -9.0)))
    area = ras_scene.LineString(b.river).buffer(300.0)
    g = ras_scene.build(run, s, http=object(), seen=ras_scene.FirstLook(ras_scene.Polygon(b.scene.perimeter), high=high), sunny=(area, 50.0, 100.0, dry))
    assert g.scene.links[0].drowned and not g.sunny.scene.links[0].drowned  # the sunny-day flood on its own mesh is a smaller one
    g = ras_scene.own_mesh(run, g, area, 50.0, 100.0, high, lambda s: None)
    assert g.scene.links[0].drowned and [n for n in g.notes if n.startswith("In the mesh of the sunny-day flood: The flood drowns")]


def test_an_opening_that_holds_the_flood_back_is_a_weir_of_its_shape(banks):
    """HEC-RAS's 2D equations take the whole drop at a bank across one row of cell faces, as if nothing had to be spent on speeding the water up. Under the railroad below Lake Needwood they sent 1.5 times
    as much water through a narrow opening as can pass there, and the water above it stood 5 to 9 ft too low."""
    from openeap.hec import road_files

    run, s = measured(banks, roads="open", opening_ft=60)
    look = ras_scene.build(run, s, http=object(), look=True)
    assert len(look.scene.links) == 3  # nobody knows yet which of them hold the flood back
    ways = sorted(look.ways, key=lambda w: w.road.s)
    keys, bed, y = [w.road.key for w in ways], [w.road.bed + look.datum for w in ways], [w.road.at[1] for w in ways]  # the river runs south
    x0, y0, x1, y1 = ras_scene.Polygon(look.scene.perimeter).bounds
    X, Y = np.meshgrid(np.arange(x0, x1, 100.0), np.arange(y0, y1, 100.0))

    def built(below=8.7, **own):
        level = np.select([Y > y[0], Y > (y[0] + y[1]) / 2, Y > y[1], Y > (y[1] + y[2]) / 2, Y > y[2]], [bed[0] + 12.0, bed[0] + 3.0, bed[1] + 9.0, bed[1] + below, bed[2] + 9.0], bed[2] + 1.0)
        high = ras_scene.Highest(np.column_stack([X.ravel(), Y.ravel()]), level.ravel(), 100.0, frozenset(keys))
        run, s = answer(banks, **{"roads": "open", "opening_ft": 60, "over_roads": "each", **own})  # an answer stays in the project
        g = ras_scene.build(run, s, http=object(), seen=ras_scene.FirstLook(ras_scene.Polygon(look.scene.perimeter), high=high))
        return g, [k.way.road.key for k in g.scene.links], [n for n in g.notes if n.startswith("The flood squeezes")]

    g, there, (note,) = built()
    assert there == [keys[0], keys[2]] and f"the openings of {ways[0].road.name} and {ways[2].road.name}" in note and "Water over a road" in note, (there, note)
    k = g.scene.links[0]
    text = road_files.connection(k)
    n = next(i for i, x in enumerate(text) if x.startswith("Conn Weir SE="))
    wide = float(np.diff(k.sta)[(k.z[:-1] + k.z[1:]) / 2 < g.ways[0].over + g.datum - 3.0].sum())
    assert "Conn OverFlow Method 2D=False" in text and k.z.min() == pytest.approx(bed[0], abs=1.5) and wide == pytest.approx(60, abs=20) and int(text[n].split("=")[1]) >= 4, (k.z.min(), bed[0], wide)
    assert g.ways[0].over > ways[0].road.bed + 5.0  # its top is still where the water runs over the road
    for cell_side in (1, -1):  # HEC-RAS refuses a crest below the ground of the cells beside it
        (p,), (up,) = road_ground._across(ras_scene.LineString(k.line), np.array([k.at]))
        near = g.scene.cells[np.argmin(np.hypot(*(g.scene.cells - p - cell_side * 0.5 * g.scene.cell_ft * up).T))]
        spots = near + np.stack(np.meshgrid(np.arange(-g.scene.cell_ft / 2, g.scene.cell_ft / 2, 2.5), np.arange(-g.scene.cell_ft / 2, g.scene.cell_ft / 2, 2.5)), axis=-1).reshape(-1, 2)
        assert np.nanmin(g.ground.at(spots)) < k.z.min() + 0.05
    assert built(over_roads="weir")[1] == keys and built(over_roads="2d")[1] == []
    assert built(below=7.5)[1] == keys and built(below=7.5, opening_ft=250)[1] == []  # several cells wide: the 2D equations see how the water gets through
    assert built(below=7.5, opening_ft=60, drowned_pct=65)[1] == [keys[0], keys[2]]  # 83% of the height above: the answer about drowned roads moves the line for open ones too


def test_the_flow_over_a_structure_is_counted_once():
    """By the 2D equations the cell faces under a structure carry the water over it already, and HEC-RAS lists that water with what goes through gates and culverts besides. It was added to the faces, so
    the flood came out 44% too large at a road in Pennsylvania."""
    import h5py

    from openeap.hec import ras_read

    with h5py.File("x", "w", driver="core", backing_store=False) as f:
        f["Dam/Headwater Cells"], f["Dam/Tailwater Cells"] = np.array([0, 2, 0]), np.array([1, 3, 1])  # one face holds two pieces of the crest
        f["Dam/HW TW Segments/Flow"] = np.array([[10.0, 20.0, 1.0, 0.0], [30.0, 50.0, 2.0, 0.0]])
        for own in ([0.0, 0.0], [9.0, -18.0]):  # by the weir formula, by the 2D equations with 4 cfs through a gate
            flow = np.array([[*own, 7.0], [*own, 7.0]])
            ras_read.through_structures(f, flow, np.array([[0, 1], [3, 2], [1, 3]]), np.array([1.0, 1.0, 1.0]))
            assert flow.tolist() == [[11.0, -20.0, 7.0], [32.0, -50.0, 7.0]]


def test_a_low_place_behind_a_ridge_counts_from_the_ridge():
    """The road's line runs on past a ridge into the next valley: the water above the road does not get there before it stands as high as the ridge."""
    X, Y = np.meshgrid(np.arange(-1500, 1500, 5.0) + 2.5, np.arange(1000, -1000, -5.0) - 2.5)
    valley = 100 + np.clip(np.abs(X) - 100, 0, None) * 0.1
    ridge = np.maximum(valley - 60 * np.exp(-(((X + 900) / 250) ** 2)), 100 + 25 * np.exp(-(((X + 500) / 60) ** 2)))
    z = np.where(np.abs(Y) < 15, np.maximum(ridge, np.where(X > -600, 118.0, 0.0)), ridge)
    r = roads.Road("k", "Mill Rd", "road", 1000.0, (0.0, 0.0), -np.pi / 2, 18.0, 118.0, 100.0, crest=[(1100.0 - 10 * k, 0.0) for k in range(221)], mid=110)
    level, where = road_ground.lowest(ground.Ground(z.astype("float32"), -1500.0, 1000.0, 5.0, 2248), r, 1100.0, 1100.0)
    assert level == pytest.approx(118.0, abs=0.3) and abs(where) < 550, (level, where, z.min())


def _crossed(stream, half=12.0, step=5.0, fall=0.003, drop=0.0, road_line=((800.0, 0.0), (-800.0, 0.0))):
    """(ground, a road 18 ft high across a valley at y = 0 or along this line, its crest) with a stream along these points from north to south. half: of the bank's width. drop: how far the stream falls
    right at the road."""
    y, x = np.mgrid[900 - step / 2:-900:-step, -900 + step / 2:900:step]
    line = LineString(stream)
    p = road_ground.shapely.points(x, y)
    far, along = road_ground.shapely.distance(line, p), road_ground.shapely.line_locate_point(line, p)
    bed = 103.0 - fall * along - drop * (y < 0)
    z = bed + np.clip(0.5 * (far - 10.0), 0.0, 4.0) + 0.004 * far
    way = LineString(road_line)
    z = np.where(road_ground.shapely.distance(way, p) <= half, 118.0, z)
    crest = np.array([way.interpolate(s).coords[0] for s in np.arange(0.0, way.length + 1.0, 50.0)])  # from left to right looking downstream
    at = np.array(line.intersection(way).coords[0])
    low = 103.0 - fall * line.project(road_ground.Point(at))
    road = roads.Road("hwy", "Hwy 9", "road", 900.0, tuple(at), -np.pi / 2, 14.0, 118.0, low - drop, 118.0, crest=[tuple(q) for q in crest], mid=int(np.argmin(np.hypot(*(crest - at).T))))
    return ground.Ground(z, -900.0, 900.0, step, 0), road, crest


STRAIGHT = np.array([(0.0, 900.0), (0.0, -900.0)])
BEND = [(500.0, 900.0), (500.0, 70.0), (80.0, 70.0), (0.0, 0.0), (-80.0, -70.0), (300.0, -110.0), (300.0, -900.0)]


@pytest.mark.parametrize("stream, half", [([(0.0, 900.0), (0.0, -900.0)], 12.0), ([(0.0, 900.0), (0.0, -900.0)], 45.0), ([(-700.0, 900.0), (700.0, -900.0)], 12.0),
                                          ([(-900.0, 900.0), (900.0, -900.0)], 55.0), (BEND, 15.0), ([(0.0, 900.0), (0.0, -900.0)], 130.0)],
                         ids=["narrow bank", "wide bank", "askew", "askew under a wide bank", "in a bend", "several roadways on one bank"])
@pytest.mark.parametrize("gap", [0.0, 100.0], ids=["culvert", "another opening in the lidar"])
def test_an_open_road_is_open_down_to_the_stream(stream, half, gap):
    """In Lancaster, Ohio, a highway set to open stayed shut: both ends of the cut lay on the same side of its narrow bank. The river stood 8 to 10 ft too high above it, and nothing said so. Of 551 open
    roads below 131 dams 52 held the stream back by more than 2.5 ft."""
    gr, road, crest = _crossed(stream, half)
    x = crest[road.mid][0]
    if gap:
        Y, X = np.mgrid[897.5:-900:-5, -897.5:900:5]
        gr.z[(np.abs(X - x) <= gap / 2) & (np.abs(Y) <= half)] = road.bed + 0.5
        road.gap = gap
    way = roads.Way(road, "open", 60.0, keep=False, stream=20.0)
    before = gr.z.copy()
    (w, line, i), = road_ground.shape(gr, np.array(stream), [way], 0.0)
    assert w is way and i == road.mid
    along, z = road_ground.profile(gr, line)
    at = 800.0 - x
    assert z[np.abs(along - at) <= 5.0].max() < road.bed + 1.0 and 5.0 * int((z < 109.0).sum()) == pytest.approx(60.0, abs=15.0)
    assert road.bed + (3.5 if len(stream) == 2 and not stream[0][0] and not gap else 0.0) < z[z < 109.0].max() < road.bed + 5.0  # beside the stream it ends on the valley's ground, as under a bridge
    above, below = (np.array(LineString(stream).interpolate(LineString(stream).project(road_ground.Point(x, 0.0)) + s).coords[0]) for s in (-300.0, 300.0))
    assert ras_scene.spill_level(gr, above, below) < road.bed + 2.0  # and the water gets from the stream above to the stream below
    if not gap:
        far = np.abs(np.arange(897.5, -900, -5)) > half + 65.0
        assert (gr.z <= before).all() and 5.0 * (gr.z < before)[far].sum(axis=1).max() <= 30.0  # past the road's fill the plain beside the stream stays as it is
        for y in (half - 5.0, 5.0 - half):
            assert 5.0 * int((gr.at([(x + e, y) for e in range(-150, 151, 5)]) < 109.0).sum()) == pytest.approx(60.0, abs=15.0)  # and all of the fill is gone


def test_an_opening_leads_to_the_stream_beside_the_road():
    """Not to lower ground that is not the stream's: in a pit beside it, in a ditch far along the road, or on the other side of a road that bends."""
    X, Y = np.meshgrid(np.arange(-897.5, 900, 5), np.arange(897.5, -900, -5))
    straight = [(0.0, 900.0), (0.0, -900.0)]

    def opened(change=lambda z: None, wide=60.0, **how):
        gr, road, crest = _crossed(straight, 20.0, **how)
        change(gr.z)
        before = gr.z.copy()
        road_ground.shape(gr, np.array(straight), [roads.Way(road, "open", wide, keep=False, stream=20.0)], 0.0)
        assert ras_scene.spill_level(gr, np.array([0.0, 80.0]), np.array([0.0, -300.0])) < 102.0
        return gr, before

    def pit(z):
        z[(np.abs(X - 90) < 30) & (np.abs(Y - 60) < 30)] = 90.0

    def ditch(z):
        z[(np.abs(X - 260) < 25) & (np.abs(Y - 45) < 15)] = 92.0

    for change in (pit, ditch):
        gr, before = opened(change)
        assert (gr.z == before)[(np.abs(Y) > 45) | (np.abs(X) > 45)].all()
    bent = ((800.0, 160.0), (110.0, 160.0), (30.0, 0.0), (-30.0, 0.0), (-110.0, 160.0), (-800.0, 160.0))  # the look up the valley has ground on the lower side of the road in it
    gr, before = opened(lambda z: z.__setitem__((np.abs(X - 90) < 10) & (np.abs(Y - 45) < 15), 95.0), wide=200.0, road_line=bent)
    line = LineString(bent)
    on = np.array([line.interpolate(line.length / 2 + s).coords[0] for s in np.arange(-90.0, 91.0, 5.0)])
    assert gr.at(on).max() < 105.0 and gr.at(on).min() < 101.0  # the whole width is open, and so it is where the road bends


def test_the_stream_need_not_pass_in_the_middle_of_an_opening():
    """At a bridge of 315 ft in Ohio the stream runs near one end. The opening lies where the road's is, not in the middle over the stream."""
    gr, road, crest = _crossed([(0.0, 900.0), (0.0, -900.0)], 45.0)
    road.mid += 1  # 50 ft to the right looking downstream
    road_ground.shape(gr, STRAIGHT, [roads.Way(road, "open", 200.0, keep=False, stream=20.0)], 0.0)
    for y in (0.0, 40.0, -40.0):
        x = np.arange(-300.0, 301.0, 5.0)
        z = gr.at(np.column_stack([x, np.full(len(x), y)]))
        assert x[z < 109.0].min() == pytest.approx(-150.0, abs=10.0) and x[z < 109.0].max() == pytest.approx(50.0, abs=10.0)
    assert ras_scene.spill_level(gr, np.array([0.0, 200.0]), np.array([0.0, -200.0])) < road.bed + 1.0


def test_an_opening_follows_a_stream_that_falls_at_the_road():
    """Below an old mill the stream lies 8 ft lower. The opening begins at the bed above the road and ends at the bed below it."""
    gr, road, crest = _crossed([(0.0, 900.0), (0.0, -900.0)], 20.0, drop=8.0)
    road_ground.shape(gr, STRAIGHT, [roads.Way(road, "open", 60.0, keep=False, stream=20.0)], 0.0)
    z = gr.at([(0.0, y) for y in (60.0, 17.0, 7.0, -7.0, -17.0, -60.0)])
    assert (np.diff(z) < 0).all() and z[1:5] == pytest.approx([99.1, 97.5, 95.1, 93.5], abs=0.5)
    assert gr.at([(25.0, 60.0), (25.0, 17.0), (25.0, -17.0), (25.0, -60.0)]) == pytest.approx([104.0, 102.8, 97.3, 96.0], abs=0.7)  # and so does the ground beside it, as the valley does
    gr, road, crest = _crossed([(0.0, 900.0), (0.0, -900.0)], 20.0, drop=8.0)
    X, Y = np.meshgrid(np.arange(-897.5, 900, 5), np.arange(897.5, -900, -5))
    gr.z[(np.abs(X) < 8) & (Y < -20) & (Y > -30)] = 88.0  # the pool under the old fall
    before = gr.z.copy()
    road_ground.shape(gr, STRAIGHT, [roads.Way(road, "open", 60.0, keep=False, stream=20.0)], 0.0)
    assert (gr.z <= before).all()  # opening a road fills nothing


@pytest.mark.filterwarnings("error")
def test_an_opening_beside_ground_that_the_lidar_does_not_show():
    """Beside the road there is no lidar for 150 ft, or none at all. The opening then leads to the stream where it is seen again, or the road stays as it is."""
    Y = np.arange(897.5, -900, -5)
    for far, opened in ((150.0, True), (2000.0, False)):
        gr, road, crest = _crossed([(0.0, 900.0), (0.0, -900.0)], 20.0)
        gr.z[(Y < -22) & (Y > -far)] = np.nan
        before = gr.z.copy()
        way = roads.Way(road, "open", 60.0, said="open, 60 ft wide", keep=False, stream=20.0)
        road_ground.shape(gr, STRAIGHT, [way], 0.0)
        assert (gr.at([(0.0, 0.0)])[0] < road.bed + 1.0) == opened and (np.isnan(gr.z) == np.isnan(before)).all()
        assert way.said == ("open, 60 ft wide" if opened else "open, but the stream is not to be found on both sides of it in the lidar: the model has its bank as the lidar shows it")


@pytest.mark.parametrize("side", [-1, 1], ids=["below", "above"])
def test_an_opening_goes_on_through_the_other_roadway(side):
    """Two roadways of one highway, or a road and its ramp, are one road in the list. At L Street in Nebraska the opening ended in the hollow between the two, and the river stood 7 ft too high."""
    X, Y = np.meshgrid(np.arange(-897.5, 900, 5), np.arange(897.5, -900, -5))

    def shaped(high, **how):
        gr, road, crest = _crossed(STRAIGHT, 20.0)
        gr.z[np.abs(Y - side * 130) <= 20] = road.bed + high
        way = roads.Way(road, **{"how": "open", "width": 60.0, "said": "open, 60 ft wide", "keep": False, "stream": 20.0, **how})
        if way.keep:
            gr.z[(np.abs(X) <= 30) & (np.abs(Y) <= 20)] = road.bed
        before = gr.z.copy()
        road_ground.shape(gr, STRAIGHT, [way], 0.0)
        assert (gr.z <= before).all()
        wide = [5.0 * int((gr.at([(x, y) for x in range(-150, 151, 5)]) < road.bed + h - 6.0).sum()) for y, h in ((0.0, 18.0), (side * 130.0, high))]
        return gr, way, wide, ras_scene.spill_level(gr, np.array([0.0, 300.0]), np.array([0.0, -300.0])) - gr.at([(0.0, 300.0)])[0], before

    gr, way, wide, held, _ = shaped(17.0)
    assert held < 0.7 and wide == pytest.approx([60.0, 60.0], abs=15.0) and way.said == f"open, 60 ft wide, and so is the bank 130 ft {'above' if side > 0 else 'below'} it"
    gr, way, wide, held, _ = shaped(9.0)  # half as high as the road: another bank, and only the stream goes through it
    assert held < 0.7 and wide == pytest.approx([60.0, 25.0], abs=15.0) and way.said == "open, 60 ft wide"
    gr, way, wide, held, before = shaped(17.0, keep=True)  # the lidar shows the road open, but not its other roadway
    assert held < 0.7 and wide == pytest.approx([60.0, 60.0], abs=15.0) and way.keep and "and so is the bank 130 ft" in way.said and (gr.z == before)[(np.abs(Y) <= 20) & (np.abs(X) > 15)].all()
    gr, way, wide, held, before = shaped(17.0, how="structure", said="a culvert", parts={"kind": "circular"})
    assert held > 10 and wide == pytest.approx([0.0, 25.0], abs=10.0) and way.said == f"a culvert; the bank 130 ft {'above' if side > 0 else 'below'} it is open" and (gr.z == before)[np.abs(Y) <= 20].all()
    gr, way, wide, held, before = shaped(17.0, how="wall", said="blocked")
    assert way.said == "blocked" and (gr.z == before).all()


def test_the_other_roadway_stands_above_the_road_on_a_steep_stream():
    """So close to the road the stream has come down 2 ft from the other bank."""
    gr, road, crest = _crossed(STRAIGHT, 20.0)
    Y = np.arange(897.5, -900, -5)
    gr.z[Y > 60] += 0.02 * (Y[Y > 60] - 60.0)[:, None]
    gr.z[np.abs(Y - 130) <= 20] = 117.0
    way = roads.Way(road, "open", 60.0, said="open, 60 ft wide", keep=False, stream=20.0)
    road_ground.shape(gr, STRAIGHT, [way], 0.0)
    assert ras_scene.spill_level(gr, np.array([0.0, 200.0]), np.array([0.0, -300.0])) < gr.at([(0.0, 200.0)])[0] + 0.5 and way.said == "open, 60 ft wide, and so is the bank 130 ft above it"


@pytest.mark.parametrize("bed, stream, end", [
    (lambda y: 0.4 * ((y > 0) & (y < 300)), 20.0, 40.0), (lambda y: -0.08 * np.maximum(y - 60, 0.0), 20.0, 75.0), (lambda y: 0.0 * y, 60.0, 40.0), (lambda y: 15.0 * (np.abs(np.abs(y) - 620) < 20), 20.0, 40.0),
    (lambda y: -30.0 * (np.abs(y + 800) < 20), 20.0, 40.0), (lambda y: -0.003 * y - 30.0 * (np.abs(y + 800) < 20), 20.0, 40.0)],
    ids=["over a flat riffle", "on a steep stream", "over a narrow stream in the lidar", "between other banks", "below a deep pool", "below a deep pool of a stream that falls"])
def test_an_opening_ends_where_the_stream_is_down_at_its_bed(bed, stream, end):
    """What the bed does further away is not the road's. y: feet down the stream."""
    gr, road, crest = _crossed(STRAIGHT, 15.0, fall=0.0)
    Y = np.arange(897.5, -900, -5)
    gr.z[np.abs(Y) > 20] += bed(-Y[np.abs(Y) > 20])[:, None]
    before = gr.z.copy()
    road_ground.shape(gr, STRAIGHT, [roads.Way(road, "open", 60.0, keep=False, stream=stream)], 0.0)
    assert (gr.z == before)[np.abs(Y) > end].all() and gr.at([(0.0, 0.0)])[0] < road.bed + 0.5


@pytest.mark.parametrize("side", [-1, 1], ids=["below", "above"])
@pytest.mark.parametrize("keep", [False, True], ids=["cut open", "open in the lidar"])
def test_an_opening_goes_on_to_where_the_fill_ends(side, keep):
    """At an interchange in Connecticut the stream runs through a pipe under 900 ft of fill. The opening ended on it, 20 ft over the stream, and so did the cross sections beside the road."""
    X, Y = np.meshgrid(np.arange(-897.5, 900, 5), np.arange(897.5, -900, -5))
    for beside, high, beyond in ((18.0, 18.0, 18.0), (8.0, 8.0, 8.0), (8.0, 18.0, 18.0), (5.0, 18.0, 18.0), (5.0, 18.0, 12.0)):  # as high as the road, or lower, or lower only beside it
        gr, road, crest = _crossed(STRAIGHT, 15.0)
        for level, from_, to in ((beside, 15, 200), (high, 200, 260), (beyond, 260, 620)):
            gr.z[(side * Y > from_) & (side * Y < to)] = road.bed + level
        if keep:
            gr.z[(np.abs(X) <= 30) & (np.abs(Y) <= 15)] = road.bed + 0.5
        way = roads.Way(road, "open", 60.0, said="open, 60 ft wide", keep=keep, stream=20.0)
        before = gr.z.copy()
        road_ground.shape(gr, STRAIGHT, [way], 0.0)
        assert ras_scene.spill_level(gr, np.array([0.0, 750.0]), np.array([0.0, -750.0])) < gr.at([(0.0, 750.0)])[0] + 0.7 and way.said.startswith("open, 60 ft wide")
        assert (gr.z == before)[(np.abs(X) > 60) | (np.abs(Y) > 750)].all()
        whole = (side * Y[:, 0] > (30 if beside > 6 else 230)) & (side * Y[:, 0] < 590)  # water gets over the lowest part anyway
        assert keep or ((gr.z < before)[whole].sum(axis=1) * 5 >= 55).all()


def test_an_opening_is_as_deep_as_the_ground_close_to_the_road():
    """Behind the next bank the valley can lie lower."""
    gr, road, crest = _crossed(STRAIGHT, 15.0)
    Y = np.arange(897.5, -900, -5)
    gr.z[Y < -90] -= 6.0
    gr.z[np.abs(Y + 80) <= 10] = 118.0
    ways = [roads.Way(road, "open", 60.0, keep=False, stream=20.0), _other_road(road, [(x, -80.0) for x, _ in crest], -80.0, how="wall", said="blocked")]
    road_ground.shape(gr, STRAIGHT, ways, 0.0)
    assert gr.at([(x, y) for x in (-22.0, 22.0) for y in (-10.0, 0.0, 10.0)]) == pytest.approx(road.bed + 4.0, abs=0.5)


def test_the_other_roadway_is_no_levee_where_the_map_is_off():
    """In a steep valley the stream on the map can run up on the hillside and never get to the ground behind the other roadway. Water between the two has no other way out."""
    X, Y = np.meshgrid(np.arange(-897.5, 900, 5), np.arange(897.5, -900, -5))
    gr, road, crest = _crossed(STRAIGHT, 20.0)
    gr.z[np.abs(Y + 130) <= 20] = 117.0
    gr.z = np.maximum(gr.z, road.bed + 0.3 * (np.abs(X) - 20.0))
    way = roads.Way(road, "open", 60.0, said="open, 60 ft wide", keep=False, stream=20.0)
    road_ground.shape(gr, STRAIGHT + [120.0, 0.0], [way], 0.0)
    assert ras_scene.spill_level(gr, np.array([0.0, 300.0]), np.array([0.0, -300.0])) < road.bed + 1.5 and way.said == "open, 60 ft wide, and so is the bank 130 ft below it"


@pytest.mark.parametrize("first", [0, 1])
def test_an_opening_ends_before_the_next_road(first):
    """Whether that one is open is its own question."""
    gr, road, crest = _crossed(STRAIGHT, 15.0)
    Y = np.arange(897.5, -900, -5)
    gr.z[np.abs(Y + 110) <= 15] = 118.0
    other = roads.Road("rail", "Railroad", "railroad", 1010.0, (0.0, -110.0), -np.pi / 2, 18.0, 118.0, road.bed, 118.0, crest=[(x, -110.0) for x, _ in crest], mid=road.mid)
    ways = [roads.Way(road, "open", 60.0, said="open, 60 ft wide", keep=False, stream=20.0), roads.Way(other, "wall")]
    road_ground.shape(gr, STRAIGHT, ways[::-1] if first else ways, 0.0)
    assert gr.at([(0.0, 0.0)])[0] < road.bed + 1.0 and gr.at([(x, -110.0) for x in range(-800, 801, 5)]).min() == 118.0
    assert ways[0].said == "open, 60 ft wide" and ras_scene.spill_level(gr, np.array([0.0, 300.0]), np.array([0.0, -60.0])) < road.bed + 1.5
    ways = [roads.Way(road, "open", 60.0, said="open, 60 ft wide", keep=False, stream=20.0), roads.Way(other, "open", 40.0, said="open, 40 ft wide", keep=False, stream=20.0)]
    road_ground.shape(gr, STRAIGHT, ways, 0.0)
    assert [w.said for w in ways] == ["open, 60 ft wide", "open, 40 ft wide"] and ras_scene.spill_level(gr, np.array([0.0, 300.0]), np.array([0.0, -300.0])) < road.bed + 1.5


def _other_road(road, crest, y, **how):
    at = np.array(LineString(crest).interpolate(LineString(crest).project(road_ground.Point(0.0, y))).coords[0])
    other = roads.Road("other", "Hwy 9", "road", road.s + 110.0, tuple(at), -np.pi / 2, 18.0, 118.0, road.bed, 118.0, crest=[tuple(q) for q in crest], mid=int(np.argmin(np.hypot(*(np.asarray(crest) - at).T))))
    return roads.Way(other, **{"how": "open", "width": 40.0, "said": "open, 40 ft wide", "keep": False, "stream": 20.0, **how})


def test_a_closed_bank_ends_an_opening_only_where_it_stands_in_the_stream():
    """The line along its top runs on into the side of the valley, and can come back over the stream where no bank is."""
    Y = np.arange(897.5, -900, -5)
    gr, road, crest = _crossed(STRAIGHT, 20.0)
    gr.z[np.abs(Y + 130) <= 20] = 117.0  # the other roadway of the open road
    gr.z[np.abs(Y + 380) <= 15] = 118.0
    line = [(x, -380.0) for x in range(800, -301, -50)] + [(-300.0, y) for y in range(-330, -79, 50)] + [(x, -80.0) for x in range(-250, 301, 50)]
    ways = [roads.Way(road, "open", 60.0, said="open, 60 ft wide", keep=False, stream=20.0), _other_road(road, line, -380.0, how="wall", said="blocked")]
    road_ground.shape(gr, STRAIGHT, ways, 0.0)
    assert ways[0].said == "open, 60 ft wide, and so is the bank 130 ft below it" and (gr.z[np.abs(Y + 380) <= 15] == 118.0).all()
    assert ras_scene.spill_level(gr, np.array([0.0, 300.0]), np.array([0.0, -300.0])) < road.bed + 1.5


def test_an_opening_leaves_a_closed_bank_beside_it_whole(monkeypatch):
    """A ramp comes down to the stream at an acute angle, and has an answer of its own."""
    monkeypatch.setattr("openeap.hec.ras_cover.channel_line", lambda gr, river: river)
    gr, road, crest = _crossed(STRAIGHT, 15.0)
    X, Y = np.meshgrid(np.arange(-897.5, 900, 5), np.arange(897.5, -900, -5))
    line = [(x, 1.2 * x - 90.0) for x in range(700, -651, -50)]
    ramp = road_ground.shapely.distance(LineString(line), road_ground.shapely.points(X, Y)) <= 15
    gr.z[ramp] = 118.0
    ways = [roads.Way(road, "open", 100.0, keep=False, stream=20.0), _other_road(road, line, -90.0, how="wall", said="blocked")]
    road_ground.shape(gr, STRAIGHT, ways, 0.0)
    assert (gr.z[ramp] == 118.0).all() and ras_scene.spill_level(gr, np.array([0.0, 300.0]), np.array([0.0, -40.0])) < road.bed + 1.5


@pytest.mark.parametrize("first", [0, 1])
def test_two_open_roads_can_share_one_fill(first):
    """The lanes of a turnpike in Kentucky are two roads in the list, 137 ft apart on the same fill. Between them the lidar shows no low ground, and both openings ended there, 13 ft over the stream."""
    Y = np.arange(897.5, -900, -5)

    def shaped(**how):
        gr, road, crest = _crossed(STRAIGHT, 15.0)
        gr.z[(Y <= 15) & (Y >= -125)] = 118.0
        ways = [roads.Way(road, "open", 60.0, said="open, 60 ft wide", keep=False, stream=20.0), _other_road(road, [(x, -110.0) for x, _ in crest], -110.0, **how)]
        road_ground.shape(gr, STRAIGHT, ways[::-1] if first else ways, 0.0)
        wide = [5.0 * int((gr.at([(x, y) for x in range(-150, 151, 5)]) < 110.0).sum()) for y in (0.0, -55.0, -110.0)]
        return gr, [w.said for w in ways], wide, [round(ras_scene.spill_level(gr, np.array([0.0, 300.0]), np.array([0.0, y])) - road.bed, 1) for y in (-80.0, -300.0)]

    gr, said, wide, held = shaped()
    assert max(held) < 1.5 and wide == pytest.approx([60.0, 60.0, 40.0], abs=10.0) and said == ["open, 60 ft wide", "open, 40 ft wide"]  # each as wide as its own answer says
    gr, said, wide, held = shaped(how="structure", said="a culvert", parts={"kind": "circular"})
    assert held[0] < 1.5 and held[1] > 17.0 and wide[2] == 0.0 and said == ["open, 60 ft wide", "a culvert"]  # the stream comes as far as the culvert
    gr, said, wide, held = shaped(how="wall", said="blocked")
    assert held[1] > 17.0 and (gr.z == 118.0)[np.abs(Y + 110) <= 15].all() and said == ["open, 60 ft wide", "blocked"]


@pytest.mark.parametrize("first", [0, 1])
def test_two_open_roads_can_meet_at_the_stream(first):
    """Where the lines of two banks cross each other close to the stream, as at a street in Nebraska, neither may close the other's opening."""
    gr, road, crest = _crossed(STRAIGHT, 15.0)
    X, Y = np.meshgrid(np.arange(-897.5, 900, 5), np.arange(897.5, -900, -5))
    gr.z[np.abs(X + Y - 30) <= 21] = 118.0
    ways = [roads.Way(road, "open", 60.0, keep=False, stream=20.0), _other_road(road, [(800.0 - k, k - 770.0) for k in range(0, 1601, 50)], 30.0)]
    road_ground.shape(gr, STRAIGHT, ways[::-1] if first else ways, 0.0)
    assert ras_scene.spill_level(gr, np.array([0.0, 300.0]), np.array([0.0, -300.0])) < road.bed + 1.5
    assert 5.0 * int((gr.at([(x, 0.0) for x in range(-150, 151, 5)]) < 110.0).sum()) == pytest.approx(60.0, abs=10.0)


def test_an_opening_at_a_bank_that_winds_along_the_stream():
    """Where the stream meets such a bank, its line can run from right to left."""
    gr, road, crest = _crossed(STRAIGHT, 15.0)
    road.crest, road.mid = road.crest[::-1], len(crest) - 1 - road.mid
    way = roads.Way(road, "open", 60.0, said="open, 60 ft wide", keep=False, stream=20.0)
    road_ground.shape(gr, STRAIGHT, [way], 0.0)
    assert ras_scene.spill_level(gr, np.array([0.0, 300.0]), np.array([0.0, -300.0])) < road.bed + 1.5 and way.said == "open, 60 ft wide"


@pytest.mark.parametrize("side", [-1, 1], ids=["below", "above"])
@pytest.mark.parametrize("keep", [False, True], ids=["cut open", "open in the lidar"])
def test_no_hump_stays_in_the_stream_close_to_an_open_road(side, keep):
    """At a highway in Kansas a hump of 4 ft lay in the stream 100 ft below the bridge. A stream's bed does not rise on its way down."""
    X, Y = np.meshgrid(np.arange(-897.5, 900, 5), np.arange(897.5, -900, -5))
    for away, high, held in ((90.0, 4.0, 0.5), (90.0, 2.6, 0.5), (220.0, 4.0, 4.0)):  # what lies further away is not the road's
        gr, road, crest = _crossed(STRAIGHT, 15.0)
        hump = np.abs(Y - side * away) <= 10
        gr.z[hump] = np.maximum(gr.z[hump], road.bed + high)
        if keep:
            gr.z[(np.abs(X) <= 30) & (np.abs(Y) <= 15)] = road.bed
        before = gr.z.copy()
        way = roads.Way(road, "open", 60.0, said="open, 60 ft wide", keep=keep, stream=20.0)
        road_ground.shape(gr, STRAIGHT, [way], 0.0)
        assert ras_scene.spill_level(gr, np.array([0.0, 300.0]), np.array([0.0, -300.0])) - max(gr.at([(0.0, 300.0), (0.0, -300.0)])) == pytest.approx(held, abs=1.2 if held > 1 else 0.6)
        assert way.said == "open, 60 ft wide" and way.keep == keep and (gr.z == before)[hump & (np.abs(X) > 25)].all()


def test_an_opening_leaves_a_levee_alone(monkeypatch):
    """A canal between levees, and behind them land that lies a little lower. There the stream's way in the lidar can leave the canal. At a highway in Nebraska the opening then went through the levee."""
    X, Y = np.meshgrid(np.arange(-897.5, 900, 5), np.arange(897.5, -900, -5))
    gr, road, crest = _crossed(STRAIGHT, 20.0)
    beside, levee = np.abs(X) > 60, (np.abs(X) > 20) & (np.abs(X) <= 60)
    gr.z = np.where(np.abs(Y) <= 20, 118.0, np.where(levee, 113.0, 103.0 - 0.003 * (900 - Y) - 1.5 * beside))
    before = gr.z.copy()
    over = [[(0.0, 900.0), (0.0, -y), (110.0, -y - 60.0), (110.0, -900.0)] for y in (110.0, 45.0)] + [[(110.0, 900.0), (110.0, y + 60.0), (0.0, y), (0.0, -900.0)] for y in (110.0, 45.0)]
    for way, hump in [(way, hump) for way in over for hump in (0.0, 4.0)]:
        gr.z = before.copy()
        gr.z[(np.abs(X) <= 20) & (np.abs(np.abs(Y) - 200) <= 10)] += hump  # the canal is not free of humps itself
        monkeypatch.setattr("openeap.hec.ras_cover.channel_line", lambda gr, river: np.array(way))
        road_ground.shape(gr, STRAIGHT, [roads.Way(road, "open", 40.0, keep=False, stream=20.0)], 0.0)
        assert (gr.z == before)[levee & (np.abs(Y) > 50)].all() and gr.at([(0.0, 0.0)])[0] < road.bed + 1.0
        assert ras_scene.spill_level(gr, np.array([0.0, 300.0]), np.array([0.0, -300.0])) < road.bed + 1.5 + hump


def test_an_opening_that_ends_above_the_stream_is_cut_down_to_it():
    """The lidar can hold a part of a bridge's deck. At a highway in Connecticut the bottom of the opening lay 18 ft over the stream, and OpenEAP took it for an open bridge."""
    def shaped(bottom, drop=0.0, step=5.0, wide=40.0):
        gr, road, crest = _crossed([(0.0, 900.0), (0.0, -900.0)], 25.0, step, drop=drop)
        Y, X = np.mgrid[900 - step / 2:-900:-step, -900 + step / 2:900:step]
        gr.z[(np.abs(X) <= wide / 2) & (np.abs(Y) <= 25.0)] = bottom
        road.gap = wide
        way = roads.Way(road, "open", wide, said=f"open, {wide:.0f} ft wide", by="the lidar", keep=True, stream=50.0)
        before = gr.z.copy()
        (_, line, i), = road_ground.shape(gr, STRAIGHT, [way], 0.0)
        along, z = road_ground.profile(gr, line)
        return way, road, float(z[np.abs(along - 800.0) <= 10.0].max()), bool((gr.z == before).all())

    way, road, low, same = shaped(108.0)
    assert not way.keep and way.width == 50.0 and low < road.bed + 1.0 and way.said == "open, 50 ft wide and cut down to the stream: the opening in the lidar ends 8 ft above it"
    way, road, low, same = shaped(101.0)
    assert way.keep and same and way.said == "open, 40 ft wide"
    way, road, low, same = shaped(103.3)  # not worth another width, but a stream's bed does not rise so much
    assert way.keep and low < road.bed + 1.0 and way.said == "open, 40 ft wide and cut down to the stream: the opening in the lidar ends 3 ft above it"
    way, road, low, same = shaped(101.0, drop=8.0)  # the stream itself falls right below the road, as at an old mill: its bed above the road is what the opening has to reach
    assert way.keep and same and low - road.bed > 6.0
    way, road, low, same = shaped(118.0)  # narrow enough to be lost on the ground that the model has
    assert not way.keep and low < road.bed + 1.0 and way.said == "open, 50 ft wide"


def test_a_bridge_belongs_to_the_road_at_its_spot_whatever_the_inventory_calls_it(monkeypatch):
    """Iowa's inventory has "FM" where the map has Creamery Rd. The bridge stood beside its own road as a second place, and the road was offered no size for its bridge."""
    from openeap.research import downstream as D

    class Creek:  # straight along x = 0, in feet
        s = np.array([0.0, 52800.0])
        fr = SimpleNamespace(xy=lambda points: 1e5 * np.array(points, float).reshape(-1, 2))
        bbox_chunks = staticmethod(lambda per, flood: [(0, 0, 1, 1)])

        def test(self, points, margin_ft):
            xy = self.fr.xy(points)
            return None, xy[:, 1] / 5280, xy[:, 0], None

    def bridge(number, carries, x, y, year=1969):
        return {"attributes": {"STRUCTURE_NUMBER_008": number, "FACILITY_CARRIED_007": carries, "FEATURES_DESC_006A": "TEST CREEK", "SERVICE_UND_042B": "5", "YEAR_BUILT_027": year, "STRUCTURE_LEN_MT_049": 30.48},
                "geometry": {"x": x / 1e5, "y": y / 1e5}}

    on_record = [bridge("1", "FM", 10, 5098), bridge("2", "TRAIL", 5, 10060), bridge("3", "OAK ST", 0, 10020), bridge("4", "FM", 0, 20400)]
    monkeypatch.setattr(D, "_arcgis", lambda http, url, params: on_record)
    roads = [{"name": f"{n} crossing", "kind": "road crossing", "longitude": 0.0, "latitude": y / 1e5} for n, y in (("Creamery Rd", 5000), ("Oak St", 10000), ("Elm St", 20000))]
    alone = D.bridges(None, Creek(), {}, roads, "Test Creek")
    creamery, oak, elm = roads
    assert [b["number"] for b in creamery["bridges"]] == ["1"] and creamery["bridges"][0]["length_ft"] == 100 and "carrying FM over TEST CREEK, built 1969" in creamery["note"]
    assert [b["number"] for b in oak["bridges"]] == ["3"] and "bridges" not in elm  # a road that has its bridge takes no second one, and 400 ft is another place
    assert [(b["name"], b["river_mile"]) for b in alone] == [("TRAIL bridge", 1.91), ("FM bridge", 3.86)]
