"""The roads below the dam: found in the lidar, asked about, and built into the HEC-RAS models."""

import numpy as np
import pytest
import yaml
from click.testing import CliRunner

import test_research as TR
from openeap.cli import main
from openeap.hec import ground, ras_model, ras_scene, road_ground, roads, session
from openeap.hec.hms_model import HecError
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
    assert [w.how for w in b.ways] == ["open", "wall", "open"] and low(b) > 0 and len(b.scene.links) == 1
    run, s = answer(banks, roads="open", opening_ft=60)
    b = ras_scene.build(run, s, http=object())
    assert [(w.how, w.width, w.by) for w in b.ways] == [("open", 60, "you")] * 3 and low(b) == pytest.approx(60, abs=15) and not b.scene.links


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
    """In Nebraska a road stood 330 ft below the foot of the dam. The notes said it was blocked, but the 2D cells had no faces along its bank, and the flood ran through it."""
    measured(banks, roads="blocked", cell_ft=300, length_mi=2.2)
    run, s = answer(banks)
    b = ras_scene.build(run, s, http=object())
    assert [w.road.key for w in b.ways] == ["state_hwy_9", "bank_at_mile_1_72"] and any(n.startswith("2 road banks are blocked") for n in b.notes)
    note = next(n for n in b.notes if n.startswith("No room in the mesh for the bank of"))
    end = ras_scene.LineString(b.river).length - next(w.road.s for w, _, _ in b.site.crests if w.road.key == "test_railway")
    assert "(mile 2.07)" in note and "larger rather than smaller" in note and f"Cells of {end / 3 // 5 * 5:g} ft have room for it" in note
    run, s = answer(banks, cell_ft=end / 3 // 5 * 5)
    assert len(ras_scene.build(run, s, http=object()).ways) == 3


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
    hows = {c: [w.how for w in roads.decide(s, run, ras_scene.Reach.of(run), rows, c)] for c in ("blocked", "open")}
    assert hows == {"blocked": ["wall"] * 3, "open": ["open"] * 3}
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
    (_, says), (_, head, body) = road_report.blocks(rows)
    assert "Both ways" not in says and len(body) == 6 and len(head) == len(body[0])


def test_a_blocked_road_that_holds_the_flood_is_named():
    from openeap.hec import road_report

    row = dict(scenario="sdf", road="Mill Rd", river_mile=0.7, what="blocked: water gets past only by running over it", guessed="", level_above_ft=30.0, level_below_ft=24.0)
    assert road_report.holds([row])[0]["head_ft"] == 6.0
    assert not road_report.holds([{**row, "level_below_ft": 29.0}])  # the flood runs so deep over it that it hardly matters
    assert not road_report.holds([{**row, "run": "blocked"}, {**row, "run": "open", "what": "open, 40 ft wide"}])  # it was run open too


def test_openeap_offers_both_ways_where_the_answer_matters(banks, monkeypatch):
    from openeap.expert import cards, doctor
    from openeap.expert.fixes import with_fixes
    from openeap.hec import road_report

    row = dict(scenario="sunny_day", key="state_hwy_9", road="State Hwy 9 / Mill Rd", river_mile=0.69, what="blocked: water gets past only by running over it", guessed="", peak_flow_cfs=9000.0,
               road_ft=3.4, level_above_ft=9.0, level_below_ft=1.0)
    monkeypatch.setattr(road_report, "read", lambda folder: [row])
    run, _ = measured(banks, roads="blocked")
    f, = with_fixes(doctor.held(run), doctor.desk(run))
    assert f.fixes[0].changes == {"ras": {"roads": "both"}} and "8 ft higher" in f.says and "sunny-day breach" in f.says
    cards.answer(banks.path, run, f, cards.options(f)[0])
    assert session.sheet(banks.hms_run(banks()), "ras").get("roads") == "both"
    run, _ = answer(banks, roads="each", road_state_hwy_9="blocked", road_bank_at_mile_1_72="blocked", road_test_railway="open")
    f, = with_fixes(doctor.held(run), doctor.desk(run))
    assert f.fixes[0].changes == {"ras": {"road_state_hwy_9": "both"}}


def test_a_road_that_stops_the_flood_is_asked_about_once_and_by_its_name(banks, monkeypatch):
    from openeap.expert import doctor
    from openeap.expert.finding import Finding
    from openeap.expert.fixes import with_fixes
    from openeap.hec import road_report

    row = dict(scenario="sunny_day", key="state_hwy_9", road="State Hwy 9 / Mill Rd", river_mile=0.69, what="blocked: water gets past only by running over it", guessed="", peak_flow_cfs=300.0,
               road_ft=3.4, level_above_ft=9.0, level_below_ft=1.0)
    rows = [row]
    monkeypatch.setattr(road_report, "read", lambda folder: rows)
    run, _ = measured(banks, roads="blocked")
    stop = Finding("flood_stopped", "check", "Something across the valley stops most of this flood.", run="sunny_day", numbers={"has": 300.0, "expected": 9000.0, "mile": 0.72})
    f, = doctor._at_roads(run, [stop])
    assert f.id == "road_holds" and "9,000 cfs come to State Hwy 9 / Mill Rd and only 300 cfs get past" in f.says and "8 ft higher" in f.says
    stop.numbers |= {"mile": 0.95, "pond": 0.4}  # an interstate in Arkansas: what little leaves the pond above it does so 900 ft beside the crossing
    rows.append({**row, "scenario": "sdf", "level_above_ft": 14.0})  # and the design flood stands higher against it
    f, = doctor._at_roads(run, [stop])
    assert "In the sunny-day breach 9,000 cfs come to State Hwy 9 / Mill Rd and only 300 cfs get past" in f.says and "13 ft higher above it than below in the design flood" in f.says
    rows += [{**r, "run": "open", "what": "open, 40 ft wide", "level_below_ft": r["level_above_ft"]} for r in rows[:2]]  # run open too: the maps hold the worse of the two
    assert doctor._at_roads(run, [stop]) == []
    stop.numbers |= {"mile": 1.5, "pond": 1.1}  # something else stands there
    assert doctor._at_roads(run, [stop]) == [stop] and with_fixes([stop], doctor.desk(run))[0].fixes[0].changes == {"ras": {"roads": "both"}}
    stop.numbers |= {"road": 0.0}  # South Carolina: the dam of a private pond, which no answer about roads opens
    assert not any(x.changes for x in with_fixes([stop], doctor.desk(run))[0].fixes) and "another dam" in with_fixes([stop], doctor.desk(run))[0].fixes[0].by_hand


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


def test_the_loss_at_an_open_road_works_on_the_water_in_its_opening(banks):
    """In Illinois it worked on the water of the whole plain above the road, and that rocked to and fro against it, by 20,000 cfs."""
    from openeap.hec import ras1d, ras1d_files

    run, s = answer(banks, method="1d", roads="open")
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
        pl = NS(wse=np.array([[1.0, 0.0], [1.5, 0.0], [3.0, 0.0]]) + k.way.over + k.off - 1.2, top=np.array([1.9, 0.0]) + k.way.over + k.off, t_hr=np.array([0.0, 1.0, 2.0]))
        row, = road_results.rows("sdf", [k.way], pl, NS(beside=lambda s: (0, 1), flow=lambda s: np.array([1.0, 2.0, 3.0])), k.off, 0.5)
        assert (row["road_ft"], row["over_road_ft"], row["over_from_hr"]) == (round(k.way.over, 1), pytest.approx(1.9, abs=0.05), 0.5)


def test_a_road_with_its_lowest_place_away_from_the_stream_says_where(banks):
    r = roads.Road("k", "Mill Rd", "road", 5280.0, (0.0, 0.0), 0.0, 9.0, 20.0, 0.0, over=12.0, low_ft=-480.0, gap=40.0)
    assert "12.0 ft, 12 ft above the streambed, 480 ft to the right of the stream" in roads.about(r)
    r.low_ft = 60.0
    assert "to the left" not in roads.about(r)


def test_a_low_place_behind_a_ridge_counts_from_the_ridge():
    """The road's line runs on past a ridge into the next valley: the water above the road does not get there before it stands as high as the ridge."""
    X, Y = np.meshgrid(np.arange(-1500, 1500, 5.0) + 2.5, np.arange(1000, -1000, -5.0) - 2.5)
    valley = 100 + np.clip(np.abs(X) - 100, 0, None) * 0.1
    ridge = np.maximum(valley - 60 * np.exp(-(((X + 900) / 250) ** 2)), 100 + 25 * np.exp(-(((X + 500) / 60) ** 2)))
    z = np.where(np.abs(Y) < 15, np.maximum(ridge, np.where(X > -600, 118.0, 0.0)), ridge)
    r = roads.Road("k", "Mill Rd", "road", 1000.0, (0.0, 0.0), -np.pi / 2, 18.0, 118.0, 100.0, crest=[(1100.0 - 10 * k, 0.0) for k in range(221)], mid=110)
    level, where = road_ground.lowest(ground.Ground(z.astype("float32"), -1500.0, 1000.0, 5.0, 2248), r, 1100.0, 1100.0)
    assert level == pytest.approx(118.0, abs=0.3) and abs(where) < 550, (level, where, z.min())
