"""A dam on a creek that the national stream map does not have: the dam, its creek and its watershed out of the lidar, the way of the flood to the mapped river, and what the search and the gates make of it."""

import math
from types import SimpleNamespace as NS

import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon

from openeap.gates import Status
from openeap.pipeline import Run, _far_apart, _own_stream, _which_stream, stage_research
from openeap.research import flow_length as FL
from openeap.research import own_stream as OS
from openeap.research import place as PL
from openeap.research import record_area as RA
from openeap.research import sources as S
from openeap.research import tributaries as TR
from openeap.research.evidence import EvidenceLog
from openeap.research.collect import FLOOD_STEPS, OWN_STEP, collect
from test_overland import KM, Fan, place, stream
from test_research import LAT, LON, M_LON, NID, fake_nid, make_project

M = 0.3048
RIVER, TOP, WIDE = 5_000.0, -6_000.0, 5_000.0  # feet south of the dam: the river, which runs from west to east, and the top of the creek's valley. Creeks lie so far apart
SQMI = -TOP * WIDE / 5280**2  # what drains to the dam: 1.08 square miles


def hills(x, s, dam=True):
    """Creeks run south side by side with 2% into a river that falls 0.1% to the east. Across the one at x = 0 stands a dam 50 ft high with a lake 30 ft deep, and a spillway 5 ft below its top at the left end."""
    across = np.mod(x + WIDE / 2, WIDE) - WIDE / 2
    walls = 0.25 * np.maximum(np.abs(across) - 60.0, 0.0) + 0.06 * np.abs(across - 9.0)  # lowest where the middle of a cell lies: two cells side by side and equally deep would lead the water down in two streams
    z = np.where(s < RIVER, 370.0 - 0.02 * np.abs(s - TOP) - np.minimum(0.001 * x, 5.0) * (s > 0), 0.0) + walls
    if dam:
        ours = np.abs(x) < WIDE / 2
        crest = np.where((across > 180) & (across < 240), 295.0, 300.0) - np.maximum(np.abs(s) - 10.0, 0.0) / 2.5
        z = np.where(ours & (np.abs(s) < 150), np.maximum(z, crest), z)
        z = np.where(ours & (s < -10) & (s > -2_000), np.maximum(z, 280.0), z)
    return np.where(s < RIVER - 100, z, 150.0 - 0.001 * x + 0.05 * np.maximum(s - RIVER - 200, 0))


LOW = [stream(800, "Long River", (-40_000, RIVER), (-20_000, RIVER), into=801, sqkm=60.0), stream(805, "Far Brook", (-20_000, 9_000), (-20_000, RIVER), into=801, sqkm=20.0),
       stream(801, "Long River", (-20_000, RIVER), (9_000, RIVER), into=802, sqkm=90.0), stream(803, "Mill Creek", (9_000, 11_000), (9_000, RIVER), into=802, sqkm=26.0),
       stream(802, "Long River", (9_000, RIVER), (40_000, RIVER), into=900, sqkm=120.0)]


class Hills(Fan):
    """The web services there. The dam's point lies on the land that drains to the piece `at` of the mapped streams, whose watershed is a square of so many square miles to the north-west of its lower end."""

    def __init__(self, ground=hills, streams=LOW, at=801, basin_sqmi=34.7):
        super().__init__(ground, streams)
        self.on, self.basin_sqmi = at, basin_sqmi

    def get_json(self, url, params=None):
        if url.endswith("/comid/position"):
            return {"features": [{"properties": {"identifier": str(self.on)}, "geometry": self.streams[self.on]["geometry"]}]}
        if url.endswith("/basin"):
            x, s = ((self.streams[self.on]["geometry"]["coordinates"][-1][0] - LON) * M_LON / M, (LAT - self.streams[self.on]["geometry"]["coordinates"][-1][1]) * 111_320 / M)
            a = math.sqrt(self.basin_sqmi) * 5280
            return {"features": [{"geometry": {"type": "Polygon", "coordinates": [[place(x, s), place(x, s - a), place(x - a, s - a), place(x - a, s), place(x, s)]]}}]}
        if "/navigation/UM/flowlines" in url:
            return {"features": [{"properties": {"nhdplus_comid": self.on}, "geometry": self.streams[self.on]["geometry"]}]}
        if "/navigation/UM/ref_dams" in url:
            return {"features": [{"properties": {"name": "Dam on the Long River", "identifier": "9"}, "geometry": {"type": "Point", "coordinates": place(-15_000, RIVER)}}]}
        if "/navigation/DM/ref_dams" in url:
            return {"features": [{"properties": {"name": n, "identifier": n}, "geometry": {"type": "Point", "coordinates": place(x, RIVER)}} for n, x in (("Weir above", -5_000), ("Weir below", 3_000))]}
        if "/navigation/DM/nwissite" in url:
            return {"features": [{"properties": {"identifier": n, "name": n}, "geometry": {"type": "Point", "coordinates": place(x, RIVER)}} for n, x in (("Gage above", -5_000), ("Gage below", 3_000))]}
        return super().get_json(url, params)


def feet(lonlat) -> np.ndarray:
    """Feet east and south of the dam."""
    a = np.asarray(lonlat, float).reshape(-1, 2)
    return np.column_stack(((a[:, 0] - LON) * M_LON / M, (LAT - a[:, 1]) * 111_320 / M))


def searched(http, record=1.1, lon=LON, lat=LAT, seen=True, wider=1.0, reach=6.0):
    dr, to = OS.around(http, lon, lat, record, "MD", wider)
    dam = OS.find(http, dr, to, lon, lat, 520.0, 50.0, record, "MD", None) if seen else None
    down = S.nldi_navigate(http, http.on, "DM", "flowlines", reach * KM)
    return OS.look(http, dr, to, lon, lat, dam, 520.0, 50.0, record, down, http.basin_sqmi, reach)


@pytest.fixture(scope="module")
def own():
    return searched(Hills())


def test_the_lidar_gives_the_dams_own_stream_and_its_watershed(own):
    assert own.dam["sure"] and own.dam["off_ft"] < 60 and own.dam["crest_ft"] == pytest.approx(300, abs=1)
    assert own.sqmi == pytest.approx(SQMI, rel=0.04)
    land = Polygon(feet(own.land["coordinates"][0]))
    assert land.area / 5280**2 == pytest.approx(own.sqmi, rel=0.02) and land.buffer(80).contains(LineString([(0, -5_700), (0, -200)])) and not land.contains(Point(0, 400)) and not land.contains(Point(WIDE, -3_000))
    assert 6_000 < own.path_ft < 9_500  # down the side of the valley and then along it
    assert OS.closer(own, 1.1, 34.7) and OS.believed(own, 1.1, 34.7)


def test_whose_watershed_tells_more(own):
    """The map's goes down to the next confluence, so the dam's is a part of it. But the map can have the brook beside the dam's stream."""
    assert OS.closer(own, 1.1, 1.97) and not OS.closer(own, 1.9, 1.97) and OS.closer(own, None, 1.97) and not OS.closer(own, 1.1, 1.1)
    assert OS.closer(own, 1.1, 0.2) and not OS.closer(own, 1.1, 0.9) and not OS.closer(own, 4.0, 0.2) and not OS.closer(own, None, 0.2)


@pytest.mark.parametrize("mapped", [0.3, 1.1])
def test_the_watershed_of_a_dam_on_its_own_stream_is_never_the_maps(tmp_path, monkeypatch, mapped):
    """The inventory's point lies on the land of a mapped stream, which is smaller than the dam's or as large."""
    http = Hills(basin_sqmi=mapped)
    fake_nid(monkeypatch, {"XX00001": {**NID["XX00001"], "drainageArea": 1.1}})
    p = make_project(tmp_path)
    p.dam.crest_length_ft, p.dam.height_ft, p.dam.drainage_area_sqmi, p.reach_mi = 520.0, 50.0, 1.1, 6.0
    run = Run(p, tmp_path / "out")
    collect(p, run.evidence(), http, printer=lambda s: None)
    ev = run.evidence()
    assert ev.first(OS.FACT) and ev.first(OS.LAND)["area_sqmi"] == pytest.approx(SQMI, rel=0.04) and measured(ev) == pytest.approx(SQMI, rel=0.04)


def test_the_way_from_the_dam_goes_down_its_creek_and_then_along_the_mapped_river(own):
    line = feet(own.line)
    assert own.off_map and own.comid == 801 and own.comids == [801, 802] and own.mile == pytest.approx(RIVER / 5280, abs=0.05)
    creek = line[(line[:, 1] > 200) & (line[:, 1] < RIVER - 200)]
    assert len(creek) and np.abs(creek[:, 0]).max() < 120  # in the bed, and not out over the spillway's side of the valley
    assert line[0][1] < -3_000 and line[-1] == pytest.approx([40_000, RIVER], abs=30) and feet(own.rest)[0] == pytest.approx([0, RIVER], abs=80)
    assert feet(own.upper)[[0, -1]] == pytest.approx(np.array([[-20_000, RIVER], [0, RIVER]]), abs=80) and own.share == pytest.approx(20 / 29, abs=0.01)


def test_where_the_map_has_the_creek_only_the_watershed_can_be_the_lidars():
    """The map's watershed goes down to the river, three quarters of a mile below the dam."""
    creek = [stream(700, "Dry Creek", (0, -4_000), (0, RIVER), into=802, sqkm=5.0), stream(802, "Long River", (0, RIVER), (40_000, RIVER), into=900, sqkm=120.0)]
    got = searched(Hills(streams=creek, at=700, basin_sqmi=1.97))
    assert not got.off_map and not got.line and got.sqmi == pytest.approx(SQMI, rel=0.04)
    assert OS.closer(got, 1.1, 1.97) and not OS.closer(got, 1.9, 1.97)  # the record says which of the two
    beside = [stream(700, "Dry Creek", (350, -4_000), (350, RIVER), into=802, sqkm=5.0), creek[1]]  # drawn 350 ft beside its bed: still the same creek
    assert not searched(Hills(streams=beside, at=700, basin_sqmi=1.97)).off_map
    below = [stream(700, "Dry Creek", (0, 2_000), (0, RIVER), into=802, sqkm=5.0), creek[1]]  # the map's creek begins below the dam
    got = searched(Hills(streams=below, at=700, basin_sqmi=1.97))
    assert got.off_map and got.comid == 700 and got.mile == pytest.approx(2_000 / 5280, abs=0.05) and not got.upper and got.beside is None


def test_the_mapped_stream_has_to_come_through_the_lidars_watershed():
    """At a dam in New York the lidar's water leaves a lake upstream to the other side, and only a fifth of the watershed was left. Where no record says how large it is, the map's counts then."""
    creek = [stream(700, "Dry Creek", (0, -4_000), (0, RIVER), into=802, sqkm=5.0), stream(802, "Long River", (0, RIVER), (40_000, RIVER), into=900, sqkm=120.0)]
    http = Hills(streams=creek, at=700, basin_sqmi=1.97)
    got, there = searched(http), S.nldi_navigate(http, 700, "UM", "flowlines", 1000.0)
    assert OS.agrees(got, 700, there, LON, LAT)  # what lies below the dam does not count
    beyond = stream(699, "Dry Creek", (9_000, -9_000), (0, -4_000), into=700, sqkm=4.0)
    assert not OS.agrees(got, 700, [*there, beyond], LON, LAT)


def test_a_dam_beside_a_river_does_not_stand_on_it():
    """The creek comes to the river right below the dam. The river drains far more, so what lies above that place joins there."""
    river = [stream(801, "Long River", (-20_000, 400), (9_000, 400), into=802, sqkm=90.0), LOW[-1]]
    got = searched(Hills(streams=river))
    assert got.off_map and got.way_ft < OS.OFF_MAP_FT and got.comid == 801 and feet(got.upper)[-1] == pytest.approx([0, 400], abs=80)


def test_a_dam_that_the_lidar_does_not_show_gets_the_stream_with_the_area_on_record():
    http = Hills(lambda x, s: hills(x, s, dam=False))
    lon, lat = place(700, 100)  # beside the creek
    got = searched(http, record=1.1, lon=lon, lat=lat, seen=False)
    assert got.dam is None and got.off_map and got.sqmi == pytest.approx(1.1, rel=0.36) and got.comid == 801
    assert OS.as_fact(http, got)["by"] == "the area on record"
    assert OS.believed(got, 1.1, 34.7) and OS.believed(got, 1.1, 1.6) and not OS.believed(got, 1.1, 1.3)  # with the mapped stream's area as near to the record, nothing speaks for this one
    assert searched(http, record=9.0, lon=lon, lat=lat, seen=False) is None and searched(http, record=None, lon=lon, lat=lat, seen=False) is None  # no such stream there, and nothing on record


def test_the_area_on_record_does_not_lead_away_from_the_stream_at_the_dam():
    """A lake in Tennessee: 0.65 square miles drain to it, 1.15 stand on record, and the next valley has 1.26. The lidar shows no dam as long as the one on record."""
    r, c = np.mgrid[0:150, 0:72]
    z = 100.0 - 0.1 * r + np.where(c > 24, 0.5 * np.abs(c - 60), np.abs(c - 16.0))  # two valleys side by side, 1,540 ft from bed to bed, the right one nearly twice as wide
    dr = OS.Drainage(NS(z=z, step=35.0, x0=0.0, y1=150 * 35.0))
    here, there = 100 * 72 + 16, 100 * 72 + 60
    small, large = (float(dr.cells[k] * dr.each) for k in (here, there))
    left, right = dr.xy([here, there])
    assert 1.7 < large / small < 1.9
    assert OS.by_area(dr, right, large) == there and OS.by_area(dr, left, small) == here
    assert OS.by_area(dr, left + [200.0, 0.0], large) == -1  # the point lies at the smaller stream, and that one does not have the area on record
    assert OS.by_area(dr, left + [900.0, 0.0], large) == there  # halfway between the two the area says which one


def test_a_watershed_that_goes_on_beyond_the_ground_is_none():
    http = Hills()
    assert searched(http, record=1.1, wider=0.55) is None  # its top lies 6,000 ft away, and the ground ends after 5,100
    got = searched(http, record=0.2, wider=1.0)
    assert got is not None and got.sqmi == pytest.approx(SQMI, rel=0.04)


def test_the_mapped_stream_brings_the_water_of_its_own_land():
    """The river begins on the map 8,000 ft above the place where the dam's creek comes to it."""
    river = [stream(801, "Long River", (-8_000, RIVER), (9_000, RIVER), into=802, sqkm=26.0), LOW[-1]]
    got = searched(Hills(streams=river, basin_sqmi=10.0), record=1.1, wider=1.6)
    if got.beside is not None:  # creeks from the west come to it, and the ground there is not whole
        assert got.beside["sqmi"] > 0.5
    own = OS.as_fact(Hills(streams=river, basin_sqmi=10.0), got)
    by = OS.by_the_map(Hills(streams=river, basin_sqmi=10.0), own)
    assert by["sqmi"] == pytest.approx((10.0 - SQMI) * 8 / 17, rel=0.05) and by["mean_flow_cfs"] == pytest.approx(5.2 * by["sqmi"] / 10.04, rel=0.05)
    near = [stream(801, "Long River", (-900, RIVER), (9_000, RIVER), into=802, sqkm=26.0), LOW[-1]]
    assert OS.by_the_map(Hills(streams=near), OS.as_fact(Hills(streams=near), searched(Hills(streams=near)))) is None


def test_the_way_of_water_over_a_grid():
    """Down to the lowest neighbor, out of a hollow over its lowest rim, and off the edge."""
    z = np.array([[9.0, 9, 9, 9, 9, 9], [9, 7, 6, 7, 8, 9], [9, 6, 3, 6, 5, 4], [9, 7, 6, 7, 8, 9], [9, 9, 9, 9, 9, 9]])
    to, order = OS._into(z)
    k = lambda r, c: r * 6 + c  # noqa: E731
    way = [k(1, 1)]
    while to[way[-1]] >= 0:
        way.append(int(to[way[-1]]))
    assert way == [k(1, 1), k(2, 2), k(2, 3), k(2, 4), k(2, 5)]  # into the hollow of 3 ft, over its rim of 6 ft, and out at 4 ft
    assert sorted(order.tolist()) == list(range(30)) and all(to[c] < 0 or order.tolist().index(to[c]) < order.tolist().index(c) for c in range(30))
    dr = OS.Drainage(NS(z=z, step=1_000.0, x0=0.0, y1=5_000.0))  # cells so large have no banks
    inside, far = dr.above([k(2, 3)])
    assert inside.sum() == dr.cells[k(2, 3)] and inside[2, 2] and inside[1, 1] and not inside[2, 4] and dr.way(k(2, 3), up=True)[1] == k(2, 2) and dr.full[k(2, 2)] == 6 and dr.full[k(1, 1)] == 7
    assert dr.pool(np.array([k(2, 2), k(2, 3)])).tolist() == [k(2, 2), k(2, 3)] and dr.above([k(2, 2), k(2, 3)])[0].sum() == inside.sum()
    hole = z.copy()
    hole[2, 5] = np.nan  # no ground known there: the water runs out over it
    assert OS._into(hole)[0][k(2, 4)] == k(2, 5) and OS.Drainage(NS(z=hole, step=1_000.0, x0=0.0, y1=5_000.0)).cut(np.eye(5, 6, dtype=bool))


def test_water_passes_under_the_bank_of_a_road():
    """The lidar shows the bank and not its culvert. Over the rims the water behind it would leave to the side, into another valley."""
    r, c = np.mgrid[0:60, 0:80]
    z = 200.0 - 1.0 * r + 0.5 * np.abs(c - 40.3)
    z = np.where((r >= 30) & (r <= 32), np.maximum(z, 190.0 + 0.01 * np.abs(c - 60)), z)  # a bank 105 ft wide, lowest at column 60
    here = 29 * 80 + 40
    over, under = (OS._into(z, n)[0] for n in (0, 6))
    assert under[here] == 33 * 80 + 40 or z.ravel()[under[here]] < z.ravel()[here]
    way = [here]
    while over[way[-1]] >= 0 and way[-1] < 33 * 80:
        way.append(int(over[way[-1]]))
    assert max(k % 80 for k in way) >= 58
    dr = OS.Drainage(NS(z=z, step=35.0, x0=0.0, y1=2_100.0))
    down = dr.way(here)
    assert max(abs(k % 80 - 40) for k in down) <= 2 and dr.ft[here] == pytest.approx(math.dist(dr.xy([here])[0], dr.xy([down[1]])[0])) and dr.ft[here] > 100


def test_a_lake_that_runs_over_at_two_places_has_one_watershed():
    """The water of a flat lake leaves over its rim or over a low place of the dam: at two dams in Arkansas and New Hampshire only the ground behind one of them had counted."""
    r, c = np.mgrid[0:60, 0:60]
    z = 100.0 + 0.4 * (40 - r) + 0.8 * np.maximum(np.abs(c - 30) - 12, 0)
    z = np.where((r >= 20) & (r < 40), np.maximum(z, 104.0 + 0.01 * np.maximum(4 - np.maximum(40 - r, np.abs(c - 37)), 0)), z)  # the lake, a hair higher before the low place on the right
    z = np.where(r == 40, np.where(np.isin(c, (22, 38)), 104.0, 110.0), np.where(r > 40, 80.0 - 0.5 * r + 0.3 * np.abs(c - 30), z))
    dr = OS.Drainage(NS(z=z, step=1_000.0, x0=0.0, y1=60_000.0))
    here = np.array([39 * 60 + k for k in range(36, 40)])
    whole = dr.above(dr.pool(here))[0]
    assert dr.above(here)[0].sum() < 100 and whole[:20, 20:40].all() and not whole[41:].any()


def test_the_dam_on_the_dams_own_stream_counts_when_the_mapped_one_shows_none_as_good(monkeypatch):
    http = Hills()
    dr, to = OS.around(http, LON, LAT, 1.1, "MD")
    assert PL.look(http, LON, LAT, 520.0, 50.0, "MD") is None  # 5,000 ft to the river
    mine = OS.find(http, dr, to, LON, LAT, 520.0, 50.0, 1.1, "MD", None)
    assert mine["sure"] and OS.find(http, dr, to, LON, LAT, 520.0, 50.0, 1.1, "MD", mine) is None  # the same one, found on the mapped stream: nothing to add
    lon, lat = place(0, -900)  # a point in the lake
    away = OS.find(http, dr, to, lon, lat, 520.0, 50.0, 1.1, "MD", None)
    assert away["sure"] and away["off_ft"] == pytest.approx(900, abs=60) and abs(feet(away["middle"])[0][1]) < 60
    worse = {**mine, "sure": False, "clear": False, "crest_share": 0.4, "off_ft": 1_400}
    assert OS.find(http, dr, to, LON, LAT, 520.0, 50.0, 1.1, "MD", worse)["sure"]
    plain = {**mine, "crest_share": 0.6, "off_ft": PL.OFF_FT - 10}  # surely a dam, close to the point and with the right area: no other one counts, however good it looks
    assert OS.likely(plain, 50.0, plain["off_ft"], 1.1, 1.1) + 0.1 < OS.likely(mine, 50.0, mine["off_ft"], 1.1, 1.1) and OS.find(http, dr, to, LON, LAT, 520.0, 50.0, 1.1, "MD", plain) is None
    monkeypatch.setattr(PL, "look", lambda *a: worse)  # on finer ground it is no dam after all
    assert OS.find(http, dr, to, LON, LAT, 520.0, 50.0, 1.1, "MD", None) is None


# ------------------------------------------------------------------ the whole search

def measured(ev) -> float:
    """What drains to the dam by the search, and not by the inventory."""
    return [f.value for f in ev.get("dam.drainage_area_sqmi") if f.origin == "derived"][0]


@pytest.fixture
def found(tmp_path, monkeypatch):
    fake_nid(monkeypatch, {"XX00001": {**NID["XX00001"], "drainageArea": 1.1}})
    p = make_project(tmp_path)
    p.dam.crest_length_ft, p.dam.height_ft, p.dam.drainage_area_sqmi, p.reach_mi = 520.0, 50.0, 1.1, 6.0
    run = Run(p, tmp_path / "out")
    http = Hills()
    collect(p, run.evidence(), http, printer=lambda s: None)
    return run, http


def test_the_search_goes_by_the_dams_own_stream(found):
    run, _ = found
    ev = run.evidence()
    own, land = ev.first(OS.FACT), ev.first(OS.LAND)
    assert measured(ev) == pytest.approx(SQMI, rel=0.04) and ev.first("hydrology.hydraulic_length_ft") == round(land["path_ft"], -1)
    assert ev.first("watershed.nhdplus_comid") == 801 and [tuple(q) for q in ev.first("watershed.downstream_flowline")] == [tuple(q) for q in own["line"]]
    assert own["into"]["name"] == "Long River" and own["into"]["to_mile"] == pytest.approx(RIVER / 5280, abs=0.05) and own["by"] == "the dam"
    streams = {t["name"]: t for t in ev.first("downstream.side_streams")}
    river = streams["Long River"]
    assert river["comid"] == 800 and river["river_mile"] == own["into"]["to_mile"] and river["receiving_river"] and river["mainstem_area_above_sqmi"] == pytest.approx(SQMI, rel=0.04) and river["then"] == own["into"]["upper"]
    assert "Far Brook" in streams and "Mill Creek" in streams
    assert [x["name"] for x in ev.first("watershed.downstream_dams")] == ["Weir below"] and ev.first("watershed.upstream_dams") == [] and [x["name"] for x in ev.first("watershed.downstream_gages")] == ["Gage below"]


def test_a_new_cascade_answer_takes_the_same_stream_again(found):
    run, http = found
    ev = run.evidence()
    line, own = ev.first("watershed.downstream_flowline"), ev.first(OS.FACT)
    collect(run.project, ev, http, printer=lambda s: None, only=FLOOD_STEPS)
    assert OWN_STEP in FLOOD_STEPS and ev.first("watershed.downstream_flowline") == line and ev.first(OS.FACT) == own and len(ev.get(OS.FACT)) == 1


MAPPED = [stream(700, "Dry Creek", (0, -4_000), (0, RIVER), into=802, sqkm=5.0), stream(801, "Long River", (-20_000, RIVER), (0, RIVER), into=802, sqkm=90.0), stream(802, "Long River", (0, RIVER), (40_000, RIVER), into=900, sqkm=120.0)]


def test_a_later_search_forgets_what_no_longer_holds(found, monkeypatch):
    """The point was moved, or the map has the stream now."""
    run, http = found
    ev = run.evidence()
    http.streams = {f["properties"]["comid"]: f for f in MAPPED}
    http.on, http.basin_sqmi = 700, 1.97
    collect(run.project, ev, http, printer=lambda s: None)
    assert not ev.get(OS.FACT) and ev.first(OS.LAND)["mapped_sqmi"] == pytest.approx(1.97, rel=0.02) and ev.first("watershed.nhdplus_comid") == 700
    http.basin_sqmi = 1.1  # and the map's watershed fits as well as the lidar's
    collect(run.project, ev, http, printer=lambda s: None)
    assert not ev.get(OS.LAND) and measured(ev) == pytest.approx(1.1, rel=0.02) and [f.source for f in ev.get("dam.drainage_area_sqmi")] == ["USACE National Inventory of Dams", "USGS NLDI basin"]
    assert ev.first(OS.BESIDE) == pytest.approx(SQMI, rel=0.04)  # what the lidar has for the dam itself is kept beside it, for the question about the area
    [far] = ev.get("hydrology.hydraulic_length_ft")  # inside the map's watershed now, and not the lidar's
    assert far.source == "USGS 3DEP lidar (bare earth); USGS NLDI basin" and "by the map alone it would be" in far.note and FL.usual(far.value, 1.1)
    monkeypatch.setattr(S, "flow_length_ft", lambda *a: {"total_ft": 0.0, "channel_ft": 0.0, "extension_ft": 0.0})  # a stream service without the stream above the dam
    collect(run.project, ev, http, printer=lambda s: None)
    [same] = ev.get("hydrology.hydraulic_length_ft")
    assert same.value == far.value and same.source == far.source and not same.note
    monkeypatch.setattr(FL, "longest", lambda *a: (_ for _ in ()).throw(ValueError("no ground")))
    collect(run.project, ev, http, printer=lambda s: None)
    [rule] = ev.get("hydrology.hydraulic_length_ft")
    assert rule.value == pytest.approx(S.neh_flow_length_ft(1.1), rel=0.03) and "eq. 15-5" in rule.source and rule.url.endswith("NEH15.pdf") and "no ground" in rule.note
    http.basin_sqmi = 1.97
    collect(run.project, ev, http, printer=lambda s: None)
    assert ev.first(OS.LAND) and not ev.get(OS.BESIDE)  # the lidar's watershed is the dam's again


@pytest.mark.parametrize("stray", [False, True])
def test_without_a_record_the_engineer_compares_the_two_watersheds(tmp_path, monkeypatch, stray):
    fake_nid(monkeypatch, {"XX00001": {k: v for k, v in NID["XX00001"].items() if k != "drainageArea"}})
    p = make_project(tmp_path)
    p.dam.crest_length_ft, p.dam.height_ft, p.dam.drainage_area_sqmi, p.reach_mi = 520.0, 50.0, 1.97, 6.0
    p.input_sources["dam.drainage_area_sqmi"] = "research: USGS NLDI basin, https://api.water.usgs.gov (filled in automatically 2026-12-01)"
    assert OS.on_record(p) is None
    creek = stream(700, "Dry Creek", (9_000, -9_000), (0, -4_000), (0, RIVER), into=802, sqkm=5.0) if stray else MAPPED[0]
    http = Hills(streams=[creek, *MAPPED[1:]], at=700, basin_sqmi=1.97)
    run = Run(p, tmp_path / "out")
    collect(p, run.evidence(), http, printer=lambda s: None)
    checks = {c.id: c for c in stage_research(run).checks}
    if stray:  # the mapped creek comes from beyond the lidar's watershed
        assert not run.evidence().get(OS.LAND) and "research.watershed" not in checks and measured(run.evidence()) == pytest.approx(1.97, rel=0.02)
    else:
        assert measured(run.evidence()) == pytest.approx(SQMI, rel=0.04) and checks["research.watershed"].status == Status.SIGNOFF and "1.97 sq mi" in checks["research.watershed"].message
        p.input_sources["dam.drainage_area_sqmi"] = "nid: National Inventory of Dams XX00001"
        assert "research.watershed" not in {c.id for c in stage_research(run).checks}


@pytest.mark.parametrize("lake, taken", [(5.0, True), (40.0, False)])
def test_a_record_with_a_slipped_decimal_does_not_hide_the_dam(tmp_path, monkeypatch, lake, taken):
    """A dam in Indiana (IN00525) has 1.62 square miles on record, and 0.156 drain to it: the lidar shows it on a creek that the map lacks, with the lake on record. No creek near it has the area on record, so it was not found."""
    fake_nid(monkeypatch, {"XX00001": {**NID["XX00001"], "drainageArea": 10.8, "surfaceArea": lake}})
    p = make_project(tmp_path)
    p.dam.crest_length_ft, p.dam.height_ft, p.dam.drainage_area_sqmi, p.dam.surface_area_acres, p.reach_mi = 520.0, 50.0, 10.8, lake, 6.0
    run = Run(p, tmp_path / "out")
    collect(p, run.evidence(), Hills(), printer=lambda s: None)
    ev, checks = run.evidence(), {c.id: c for c in stage_research(run).checks}
    gate = checks["research.drainage_area"]
    if not taken:  # eight times its lake on record: it can be another dam, so the map's stream and watershed stay, and the engineer is asked about the place
        assert not (PL.known(ev) or {}).get("alone") and not ev.get(OS.FACT) and checks["research.which_stream"].status == Status.SIGNOFF and gate.status == Status.WARN
        return
    assert PL.known(ev)["alone"] and PL.known(ev)["sure"] and measured(ev) == pytest.approx(SQMI, rel=0.04) and ev.first(OS.FACT)["into"]["name"] == "Long River"
    assert gate.status == Status.SIGNOFF and "10.8 square miles, and OpenEAP measured 1.0" in gate.message and "10 times less" in gate.message and "small stream that the map lacks" in gate.message
    p.input_sources["dam.drainage_area_sqmi#reviewed"] = "2026-12-27"
    assert {c.id: c for c in stage_research(run).checks}["research.drainage_area"].status == Status.WARN
    p.dam.drainage_area_sqmi = 1.1  # taken over by the engineer: only the record says otherwise now
    gate = {c.id: c for c in stage_research(run).checks}["research.drainage_area"]
    assert gate.status == Status.WARN and "the project uses 1.1 sq mi, and the research found 10.8 sq mi (USACE National Inventory of Dams" in gate.message


def test_the_engineer_has_to_look_at_the_dams_own_stream(found):
    run, _ = found
    checks = {c.id: c for c in stage_research(run).checks}
    said = checks["research.own_stream"]
    assert said.status == Status.SIGNOFF and "comes to Long River 0.9 miles below the dam" in said.message and "research.which_stream" not in checks
    assert checks["research.drainage_area"].status == Status.PASS
    own = {**run.evidence().first(OS.FACT), "by": "the area on record"}
    assert "The lidar does not show the dam itself" in _own_stream(own, None)


def test_an_area_far_from_the_measured_one_is_asked_about():
    """The design flood is wrong by about as much as the area. One question is enough: not where another check asks about acres or about the stream."""
    dam = NS(longitude=LON, latitude=LAT, drainage_area_sqmi=1.1, height_ft=50.0)

    def ev(area, south=0, **more):
        log = EvidenceLog()
        log.add(key="watershed.downstream_flowline", value=[place(-9_000, south), place(9_000, south)], source="USGS NLDI", url="")
        log.add(key="dam.drainage_area_sqmi", value=1.1, source="USACE National Inventory of Dams", url="")
        log.add(key="dam.drainage_area_sqmi", value=area, source="USGS NLDI basin", url="https://x", origin="derived")
        for key, value in more.items():
            log.add(key=key.replace("__", "."), value=value, source="lidar", url="")
        return log

    said, url, numbers = _far_apart(ev(3.3), dam)
    assert "1.1 square miles, and OpenEAP measured 3.3, 3.0 times as much (USGS NLDI basin)" in said and "It goes down to the next confluence, so it can be too large." in said and url == "https://x" and numbers == [1.1, 3.3]
    assert "1.1 square miles, and OpenEAP measured 0.6, 1.8 times less" in (less := _far_apart(ev(0.6), dam)[0]) and "so the area of the dam can hardly be larger, unless it stands on another stream." in less
    assert "next confluence" not in _far_apart(ev(3.3, **{OS.LAND.replace(".", "__"): {"area_sqmi": 3.3}}), dam)[0]  # the lidar's ends at the dam
    also = lambda area, lidar: _far_apart(ev(area, dam__lidar_drainage_area_sqmi=lidar), dam)[0]  # noqa: E731
    assert "the lidar has about the same for the dam itself, 3.2. So the project's number is more likely wrong, or it leaves out the land above other dams." in also(3.3, 3.2)  # Nolan Creek Site 1, Texas: 3.5 on record, 5.38 on both maps
    assert "more likely wrong." in also(0.6, 0.6) and "so it can be too large. The lidar has 4.1 for the dam itself." in also(3.3, 4.1)
    assert _far_apart(ev(1.6), dam) is None and _far_apart(ev(0.6), dam) and _far_apart(EvidenceLog(), dam) is None
    assert _far_apart(ev(3.3, 2_000), dam) is None and _which_stream(ev(3.3, 2_000), dam, True)
    assert _far_apart(ev(3.3, 2_000, **{OS.FACT.replace(".", "__"): {"sqmi": 3.3}}), dam)  # that question is not asked about a stream that OpenEAP took from the lidar, so this one has to be (Grapevine Lake, Texas)
    assert _far_apart(ev(3.3, **{RA.ACRES.replace(".", "__"): {"record": 1.1}}), dam) is None


def test_a_dam_that_fits_no_stream_is_asked_about():
    dam, way = NS(longitude=LON, latitude=LAT, drainage_area_sqmi=1.1, height_ft=50.0), [place(-9_000, 2_000), place(9_000, 2_000)]

    def ev(area, s=0):
        log = EvidenceLog()
        log.add(key="watershed.downstream_flowline", value=[[x, y - s * M / 111_320] for x, y in way], source="USGS NLDI", url="")
        log.add(key="dam.drainage_area_sqmi", value=1.1, source="USACE National Inventory of Dams", url="")
        log.add(key="dam.drainage_area_sqmi", value=area, source="USGS NLDI basin", url="", origin="derived")
        return log

    also = ev(20.0)
    also.add(key="dam.line", value={"middle": place(0, 0), "left": place(200, 0), "right": place(-200, 0), "clear": True, "sure": True}, source="lidar", url="")
    assert "The lidar shows the dam near the point, but no stream there clearly has that area." in _which_stream(also, dam, True)
    said = _which_stream(ev(20.0), dam, True)
    assert "2,000 ft away" in said and "20.0 sq mi drain to that one" in said and "The project says 1.1 sq mi" in said
    assert not _which_stream(ev(1.3), dam, True) and not _which_stream(ev(20.0, -1_700), dam, True)  # the areas fit, or the stream passes by
    assert "No record has the dam's drainage area" in _which_stream(ev(1.1), dam, False) and not _which_stream(ev(1.1, -1_700), dam, False)


def test_what_the_map_said_before_is_no_record(tmp_path, monkeypatch):
    """Where no record has the watershed, guided setup fills in what the map said. A later search must not take that for the record."""
    fake_nid(monkeypatch)
    p = make_project(tmp_path)
    p.dam.crest_length_ft, p.dam.height_ft, p.dam.drainage_area_sqmi, p.reach_mi = 520.0, 50.0, 14.0, 6.0
    p.input_sources["dam.drainage_area_sqmi"] = "research: USGS NLDI basin (filled in automatically 2026-12-01)"
    run = Run(p, tmp_path / "out")
    collect(p, run.evidence(), Hills(), printer=lambda s: None, only=("The dam's place (USGS 3DEP lidar)", "USGS NLDI flow path", OWN_STEP, "Drainage area from NHDPlus basin"))
    assert measured(run.evidence()) == pytest.approx(SQMI, rel=0.04)


def test_what_a_mapped_piece_brings_flows_on_average():
    assert OS._mean_cfs({"qe_ma": 10.0, "totdasqkm": 2.0 / TR.SQKM_TO_SQMI}, 0.5) == 2.5 and OS._mean_cfs({}, 0.5) is None


def test_the_model_takes_the_mapped_river_only_down_to_the_place_where_the_dams_stream_comes_to_it(found, tmp_path):
    """The map has the river in one piece past that place, and all of it would lead the river's own water in too far down."""
    from pyproj import Transformer

    from openeap.hec import ras_scene

    run, _ = found
    river = next(t for t in run.evidence().first("downstream.side_streams") if t["name"] == "Long River")
    part = {**river, "line": run.evidence().first(OS.FACT)["into"]["upper"], "comid": 801, "then": []}
    rc = NS(run=NS(outdir=tmp_path, project=run.project, offline=True), side_streams=[part, {"comid": 805, "mouth": [LON, LAT]}])
    got = ras_scene._mapped_streams(rc, Transformer.from_crs(4326, 4326, always_xy=True), None)
    assert list(got) == ["801"] and got["801"].tolist() == [list(q) for q in part["line"]]
