"""The drainage area on record against the streams near the dam: a number in acres where square miles belong, and an inventory's point that lies on the land of another stream."""

import re
from types import SimpleNamespace as NS

import numpy as np
import pytest
from shapely.geometry import LineString, Point

from openeap.gates import GateReport, Status
from openeap.guide import engine as E
from openeap.pipeline import Run, _area_check, stage_research
from openeap.research import downstream as DS
from openeap.research import own_stream as OS
from openeap.research import place as PL
from openeap.research import record_area as RA
from openeap.research.collect import FLOOD_STEPS, RECORD_STEP, collect
from test_overland import place, stream
from test_own_stream import LOW, RIVER, SQMI, TOP, Hills, feet, hills, measured
from test_research import LAT, LON, NID, fake_nid, make_project

ACRES = 704.0  # 1.1 square miles
KM2 = 2.58999  # in a square mile


def dam(sqmi=ACRES, **kw) -> NS:
    return NS(**{"max_storage_acft": 3000.0, "height_ft": 50.0, "surface_area_acres": 50.0, "crest_length_ft": 520.0, "drainage_area_sqmi": sqmi, **kw})


def row(sqmi, off_ft, at=False, comid=1, name="") -> dict:
    return {"comid": comid, "name": name, "sqmi": sqmi, "off_ft": off_ft, "at": at}


# ------------------------------------------------------------------ the rules by themselves

def test_acres_give_themselves_away():
    """As square miles too much for the reservoir, as acres at least as large as the lake, and no stream near the dam that drains so much."""
    small, river = [row(0.9, 80, True)], [row(0.9, 80, True), row(650.0, 900)]
    assert RA.holds_in(dam(), ACRES) == pytest.approx(12 * 3000 / (ACRES * 640)) and RA.holds_in(dam(max_storage_acft=None), ACRES) is None
    assert RA.in_acres(small, dam(), ACRES) and RA.in_acres([], dam(), ACRES) and not RA.in_acres(river, dam(), ACRES)
    assert not RA.in_acres(small, dam(), 1.1) and not RA.in_acres(small, dam(), 40.0)  # 1.4 inches of runoff from 40 square miles: only a wrong point can explain that
    assert not RA.in_acres(small, dam(surface_area_acres=900.0), ACRES) and not RA.in_acres(small, dam(max_storage_acft=50_000.0), ACRES)  # a lake that is larger than its own watershed would be
    assert not RA.in_acres(small, dam(max_storage_acft=None), ACRES)


def test_outside_missouri_and_georgia_the_stream_at_the_point_has_to_fit_the_acres_better():
    """A dam on the Hudson: 5,092 square miles on record, 7,982 on the map. A low dam on a large river holds next to nothing of its runoff, too."""
    low = lambda sqmi, state, **kw: dam(sqmi, state=state, **{"max_storage_acft": 3_950.0, "height_ft": 22.5, "surface_area_acres": 350.0, **kw})  # noqa: E731
    hudson = [row(7982.0, 15, True), row(8.0, 900)]
    assert RA.may_be_acres(low(5092.0, "NY"), 5092.0) and not RA.in_acres(hudson, low(5092.0, "New York"), 5092.0) and RA.in_acres(hudson, low(5092.0, "Missouri"), 5092.0) and RA.in_acres(hudson, low(5092.0, "GA"), 5092.0)
    assert RA.in_acres([row(6.0, 60, True), row(7982.0, 900)], low(5092.0, "NY"), 5092.0) and RA.in_acres([], low(5092.0, "NY"), 5092.0)
    marquette = {"max_storage_acft": 600.0, "height_ft": 34.0, "surface_area_acres": 110.0}  # a lake that would take up two thirds of its own watershed
    assert not RA.may_be_acres(low(159.0, "MI", **marquette), 159.0) and RA.may_be_acres(low(159.0, "MO", **marquette), 159.0)


def test_a_large_river_a_mile_or_two_from_the_point():
    far = [stream(700, "Dry Creek", (0, -4_000), (0, RIVER), into=802, sqkm=5.0), stream(801, "Wide River", (-20_000, 10_000), (9_000, 10_000), into=802, sqkm=6_000 * KM2), stream(802, "Wide River", (9_000, 10_000), (40_000, 10_000), into=900, sqkm=6_100 * KM2)]
    http, of = Hills(streams=far, at=700), lambda state: dam(6003.0, state=state)
    got = RA.large_river(http, LON, LAT, of("WI"), 6003.0)
    assert got["comid"] == 801 and got["off_ft"] == pytest.approx(10_000, rel=0.01) and not got["at"]
    assert RA.large_river(http, LON, LAT, of("MO"), 6003.0) is None and RA.large_river(http, LON, LAT, of("WI"), 900.0) is None and RA.large_river(http, LON, LAT, of("WI"), 20_000.0) is None
    near = RA.near(http, LON, LAT, 520.0)
    assert [q["comid"] for q in near] == [700] and RA.in_acres(near, of("WI"), 6003.0) and not RA.in_acres([*near, got], of("WI"), 6003.0) and RA.other_stream([*near, got], 6003.0) == got


def test_the_mapped_stream_with_the_area_on_record():
    side, own, far = row(2.0, 60, True, 1), row(40.0, 800, comid=2), row(39.0, 2_900, comid=3)
    assert RA.other_stream([side, own, far], 41.0) == own and RA.other_stream([side, far], 41.0) == far
    assert RA.other_stream([side, own, far], 2.6) is None and RA.other_stream([row(38.0, 900, True), row(41.0, 100, comid=2)], 41.0) is None  # the stream at the point has it
    assert RA.other_stream([side, own, far], 90.0) is None and RA.other_stream([own], 41.0) is None
    assert RA.other_stream([row(1.1, 150, True), row(1.7, 4_600, comid=2)], 2.0) is None and RA.other_stream([row(6.8, 250, True), row(13.4, 4_400, comid=2)], 11.0) is None  # New Mexico and Nebraska: not a mile away for that
    assert RA.other_stream([row(11.5, 100, True), row(320.0, 2_100, comid=2)], 320.0)["comid"] == 2
    assert RA.far_ft(None) == 1500 and RA.far_ft(400) == 1500 and RA.far_ft(4_000) == 6_000 and RA.far_ft(30_000) == 12_000


def test_the_streams_near_a_point():
    """The one whose land holds the point counts however far away it runs, a side channel not at all: the map gives it the area of the whole river."""
    http = Hills(streams=[*LOW, stream(700, "Dry Creek", (900, -4_000), (900, RIVER), into=802, sqkm=5.0), stream(701, "Old Channel", (300, -4_000), (300, RIVER), into=802, sqkm=90.0, divergence=2),
                          stream(702, "", (1_600, -4_000), (1_600, RIVER), into=802, sqkm=7.0)])
    got = RA.near(http, LON, LAT, 520.0)
    assert [(q["comid"], q["at"], q["name"]) for q in got] == [(700, False, "Dry Creek"), (801, True, "Long River")]
    assert got[0]["off_ft"] == pytest.approx(900, abs=5) and got[1]["off_ft"] == pytest.approx(RIVER, abs=5) and got[1]["sqmi"] == pytest.approx(90 / KM2, abs=0.01)
    assert [q["comid"] for q in RA.near(http, LON, LAT, 1_200.0)] == [700, 702, 801]  # a long dam reaches farther


def test_the_next_valley_can_have_the_area_by_chance():
    """The lidar says to which stream near the dam's point so much land drains."""
    r, c = np.mgrid[0:150, 0:72]
    z = 100.0 - 0.1 * r + np.where(c > 24, 0.5 * np.abs(c - 60), np.abs(c - 16.0))  # two valleys side by side, 1,540 ft from bed to bed
    dr, same = OS.Drainage(NS(z=z, step=35.0, x0=0.0, y1=150 * 35.0)), NS(transform=lambda x, y: (x, y))
    left, right = dr.xy([100 * 72 + 16, 100 * 72 + 60])
    small = float(dr.cells[100 * 72 + 16] * dr.each)
    on = lambda x: [(x, 5_000.0), (x, 200.0)]  # noqa: E731 - a stream of the map
    assert RA.carries(dr, same, *left, small, on(left[0] + 150)) and not RA.carries(dr, same, *left, small, on(right[0]))
    assert RA.carries(dr, same, *left, 50.0, on(right[0]))  # nothing there has as much: the lidar cannot tell


def test_where_a_stream_passes_under_the_crest():
    v = {"left": place(250, 0), "right": place(-250, 0), "middle": place(0, 0)}
    assert feet([PL.under(v, [place(100, -900), place(100, 900)])])[0] == pytest.approx([100, 0], abs=1) and PL.under(v, [place(400, -900), place(400, 900)]) is None


def test_the_words_say_why():
    v = RA.reading([row(0.9, 80, True, name="Dry Creek")], dam(), ACRES)
    assert v["sqmi"] == 1.1 and not v["fits"] and v["largest"]["sqmi"] == 0.9
    said = RA.said(v)
    assert "gives 704 square miles" in said and "704 acres, which are 1.1 square miles" in said and "0.08 inches" in said and "drains 0.9" in said and "point can be wrong" in said and "measured" not in said
    RA.measured(v, 1.31, "the lidar", True)
    assert v["fits"] and "1.31 square miles drain to the dam by the lidar, which bears that out" in RA.said(v) and "point can be wrong" not in RA.said(v)
    RA.measured(v, 2.3, "the national map", True)
    assert not v["fits"] and "does not bear it out: 2.3 square miles by the national map" in RA.said(v)
    chance = RA.said(RA.reading([row(690.0, 80, True, name="Long River")], dam(), ACRES))
    assert "does not show the dam on Long River, to which 690 square miles drain" in chance and "largest stream" not in chance
    assert RA.still(v, 704.0) and not RA.still(v, 1.1) and not RA.still(None, 704.0) and not RA.still(v, None)
    assert [RA.number(x) for x in (24_882.4, 123.4, 40.0, 0.10234)] == ["24,882", "123", "40", "0.102"]


# ------------------------------------------------------------------ the whole search

class Two(Hills):
    """The creek on which the dam stands is mapped, and another stream runs beside it. A place lies on the land of the stream nearest to it, and each has the area that the map gives it."""

    def __init__(self, creek=(0.0, 40.0), brook=(900.0, 2.0), ground=hills):
        (x, a), (xx, b) = creek, brook
        super().__init__(ground, [stream(700, "Large Creek", (x, -9_000), (x, RIVER), into=802, sqkm=a * KM2), stream(705, "Side Brook", (xx, -4_000), (xx, RIVER), into=802, sqkm=b * KM2),
                                  stream(801, "Long River", (-20_000, RIVER), (0, RIVER), into=802, sqkm=900.0), stream(802, "Long River", (0, RIVER), (40_000, RIVER), into=900, sqkm=1_200.0)])

    def get_json(self, url, params=None):
        if url.endswith("/comid/position"):
            at = Point(*map(float, re.findall(r"-?[\d.]+", params["coords"])))
            self.on = min(self.streams, key=lambda k: LineString(self.streams[k]["geometry"]["coordinates"]).distance(at))
        if m := re.search(r"/comid/(\d+)/(?:basin|navigation/UM)", url):
            self.on = int(m[1])
        self.basin_sqmi = self.streams[self.on]["properties"]["totdasqkm"] / KM2
        return super().get_json(url, params)


def searched(tmp_path, monkeypatch, http, record, at=(0.0, 0.0), state="MO", length_ft=520.0, **sources):
    """(the project, its run) after the whole search. record: the drainage area of the inventory and of the project, at: the inventory's point, in feet east and south of the dam."""
    fake_nid(monkeypatch, {"XX00001": {**NID["XX00001"], "drainageArea": record}})
    lon, lat = place(*at)
    p = make_project(tmp_path, crest_length_ft=length_ft, drainage_area_sqmi=record, longitude=lon, latitude=lat, state=state)
    p.reach_mi = 6.0
    p.input_sources.update({RA.PATH: "nid: National Inventory of Dams XX00001", **sources})
    run = Run(p, tmp_path / "out")
    collect(p, run.evidence(), http, printer=lambda s: None)
    return p, run


def gates(run) -> dict:
    return {c.id: c for c in stage_research(run).checks}


@pytest.fixture(scope="module")
def missouri(tmp_path_factory):
    used, flows = [], DS.flood_day_side_flows
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(DS, "flood_day_side_flows", lambda project, *a, **k: used.append(project.dam.drainage_area_sqmi) or flows(project, *a, **k))
        p, run = searched(tmp_path_factory.mktemp("acres"), mp, Hills(), ACRES)
        assert used == [1.1] and p.dam.drainage_area_sqmi == ACRES  # the rest of the search goes by it, and the project stays as it is
        yield p, run


def test_the_search_reads_the_record_as_acres_and_goes_by_the_right_watershed(missouri):
    _, run = missouri
    ev = run.evidence()
    v = ev.first(RA.ACRES)
    assert v["record"] == ACRES and v["sqmi"] == 1.1 and v["by"] == "the lidar" and v["fits"] and v["measured_sqmi"] == pytest.approx(SQMI, rel=0.04)
    assert [(f.value, f.origin) for f in ev.get(RA.PATH)][0] == (1.1, "official_api") and "704 there, read as acres" in ev.get(RA.PATH)[0].method  # what the inventory has, in square miles
    assert measured(ev) == pytest.approx(SQMI, rel=0.04) and ev.first(OS.FACT)["by"] == "the dam" and not ev.get(RA.STREAM)


def test_the_gate_stands_until_somebody_has_looked(missouri):
    p, run = missouri
    said = gates(run)
    assert said["research.area_in_acres"].status == Status.FAIL and "dam.drainage_area_sqmi: 1.1" in said["research.area_in_acres"].message and "research.which_stream" not in said and not _intake(run)
    try:
        p.input_sources[f"{RA.PATH}#reviewed"] = "2026-12-27"
        assert gates(run)["research.area_in_acres"].status == Status.SIGNOFF  # kept by somebody's own decision
        del p.input_sources[f"{RA.PATH}#reviewed"]
        for value, status in ((1.1, Status.SIGNOFF), (1.6, Status.INFO)):
            p.dam.drainage_area_sqmi = value
            assert gates(run)["research.area_in_acres"].status == status
        p.dam.drainage_area_sqmi = 1.1
        assert gates(run)["research.drainage_area"].status == Status.PASS
    finally:
        p.dam.drainage_area_sqmi = ACRES


def _intake(run) -> list:
    rep = GateReport("intake")
    _area_check(run, rep)
    return rep.checks


def test_guided_setup_puts_it_right_or_asks(missouri):
    _, run = missouri
    ev, req = run.evidence(), next(q for q in E.load_catalog().items if q.path == RA.PATH)
    data = lambda src: {"dam": {"drainage_area_sqmi": ACRES}, "input_sources": {RA.PATH: src}}  # noqa: E731
    draft = E.Draft(data("nid: National Inventory of Dams XX00001"))
    asked = E.assess_item(req, draft, ev)
    assert asked.status == "conflict" and "Which one is right?" in asked.message and asked.suggestions[0].value == 1.1 and "704 acres" in asked.suggestions[0].source
    assert "1.1 sq mi" in E.settle_area(draft, ev) and draft.get(RA.PATH) == 1.1 and draft.sources[RA.PATH].startswith("nid:") and "OpenEAP reads that as acres" in draft.sources[RA.PATH]
    assert E.assess_item(req, draft, ev).status == "done" and not E.settle_area(draft, ev)
    typed, kept = E.Draft(data("engineer: the state's list")), E.Draft(data("nid: National Inventory of Dams XX00001"))
    kept.sources[f"{RA.PATH}#reviewed"] = "2026-12-27"
    assert not E.settle_area(typed, ev) and E.assess_item(req, typed, ev).status == "conflict" and not E.settle_area(kept, ev) and E.assess_item(req, kept, ev).status == "done"


def test_a_number_that_somebody_decided_for_stays(tmp_path, monkeypatch):
    p, run = searched(tmp_path, monkeypatch, Hills(), ACRES, **{f"{RA.PATH}#reviewed": "2026-12-27"})
    ev = run.evidence()
    assert ev.first(RA.ACRES)["record"] == ACRES and ev.get(RA.PATH)[0].value == ACRES and gates(run)["research.area_in_acres"].status == Status.SIGNOFF
    assert measured(ev) == pytest.approx(34.7, rel=0.02) and not ev.get(OS.FACT)  # and the search goes by it: the creek is far too small for that
    assert "research.which_stream" not in gates(run)  # one question for one matter


def test_a_reading_that_nothing_bears_out_only_asks(tmp_path, monkeypatch):
    """The lidar shows no dam: the point can be wrong as well."""
    p, run = searched(tmp_path, monkeypatch, Hills(lambda x, s: hills(x, s, dam=False)), ACRES)
    v = run.evidence().first(RA.ACRES)
    assert not v["fits"] and "cannot tell for certain whether the dam stands on it" in RA.said(v) and gates(run)["research.area_in_acres"].status == Status.SIGNOFF
    draft = E.Draft({"dam": {"drainage_area_sqmi": ACRES}, "input_sources": dict(p.input_sources)})
    assert not E.settle_area(draft, run.evidence()) and draft.get(RA.PATH) == ACRES


def test_in_other_states_the_lidar_finds_the_dam_that_has_acres_on_record(tmp_path, monkeypatch):
    """The point lies on the land of a river with 34.7 square miles, which is nearer to 704 square miles than to 1.1. Without the dam in the lidar the record stays as it is."""
    p, run = searched(tmp_path, monkeypatch, Hills(), ACRES, state="TX")
    assert run.evidence().first(RA.ACRES)["fits"] and measured(run.evidence()) == pytest.approx(SQMI, rel=0.04)
    p, run = searched(tmp_path, monkeypatch, Hills(lambda x, s: hills(x, s, dam=False)), ACRES, state="TX")
    assert not run.evidence().get(RA.ACRES)


def test_a_large_river_beside_the_point_keeps_its_square_miles(tmp_path, monkeypatch):
    """1,200 square miles on record and the point nearly two miles beside the river that drains them. The search follows that river then."""
    wide = stream(850, "Wide River", (-20_000, 10_000), (40_000, 10_000), into=999, sqkm=1_250 * KM2)
    for streams, acres in ((LOW, True), ([*LOW, wide], False)):
        p, run = searched(tmp_path, monkeypatch, Hills(lambda x, s: hills(x, s, dam=False), streams), 1200.0, state="TX")
        assert bool(run.evidence().get(RA.ACRES)) == acres and (run.evidence().first(RA.STREAM) or {}).get("name") == (None if acres else "Wide River")


def test_a_river_nearby_can_have_so_many_square_miles_by_chance(tmp_path, monkeypatch):
    """Howell Dam, Missouri: 65.5 acres on record, and a creek with 58 square miles runs 500 ft away. The lidar shows the dam on a brook beside it."""
    river = [LOW[0], LOW[1], stream(801, "Long River", (-20_000, RIVER), (9_000, RIVER), into=802, sqkm=650 * KM2), *LOW[3:]]
    p, run = searched(tmp_path, monkeypatch, Hills(streams=river), ACRES)
    v = run.evidence().first(RA.ACRES)
    assert v["fits"] and v["largest"]["name"] == "Long River" and "does not show the dam on Long River" in RA.said(v) and measured(run.evidence()) == pytest.approx(SQMI, rel=0.04)
    for http, sources in ((Hills(lambda x, s: hills(x, s, dam=False), river), {}), (Hills(streams=river), {f"{RA.PATH}#reviewed": "2026-12-27"})):
        p, run = searched(tmp_path, monkeypatch, http, ACRES, **sources)
        assert not run.evidence().get(RA.ACRES)  # no dam to be seen, or somebody has decided: then it is the river's


def test_a_project_in_acres_is_asked_about_before_any_search(tmp_path):
    p = make_project(tmp_path, drainage_area_sqmi=ACRES)
    run = Run(p, tmp_path / "out")
    (said,) = _intake(run)
    assert said.status == Status.WARN and "704 acres are 1.1 square miles" in said.message and "0.08 inches" in said.message
    p.dam.drainage_area_sqmi = 5.0
    assert not _intake(run)


def test_a_point_on_the_land_of_a_side_stream(tmp_path, monkeypatch):
    """Navarro Mills Lake, Texas: 320 square miles on record, 11.5 at the inventory's point, and the creek that the dam holds back half a mile away."""
    http = Two()
    p, run = searched(tmp_path, monkeypatch, http, 41.0, (800, 0))
    ev = run.evidence()
    v = ev.first(RA.STREAM)
    assert ev.first(PL.FACT)["sure"] and abs(feet(ev.first(PL.FACT)["middle"])[0][0]) < 60
    assert ev.first("watershed.nhdplus_comid") == v["comid"] == 700 and v["seen"] and v["point"]["comid"] == 705 and measured(ev) == pytest.approx(40.0, rel=0.03)
    assert np.abs(feet(ev.first("watershed.downstream_flowline"))[:2, 0]).max() < 5  # down the creek, and then along the river
    said = gates(run)["research.mapped_stream"]
    assert said.status == Status.INFO and "lies on the land of Side Brook (2 sq mi), but 41 sq mi drain to the dam on record. Large Creek, which passes 800 ft from the point" in said.message
    line = ev.first("watershed.downstream_flowline")
    collect(p, ev, http, printer=lambda s: None, only=FLOOD_STEPS)  # a cascade answer afterwards
    assert RECORD_STEP not in FLOOD_STEPS and ev.first("watershed.downstream_flowline") == line and ev.first(RA.STREAM) == v and len(ev.get(RA.STREAM)) == 1
    monkeypatch.setattr(p.dam, "drainage_area_sqmi", 2.0)
    fake_nid(monkeypatch, {"XX00001": {**NID["XX00001"], "drainageArea": 2.0}})
    collect(p, ev, http, printer=lambda s: None)  # the record is put right: the stream at the point has it
    assert not ev.get(RA.STREAM) and "research.mapped_stream" not in gates(run)


def test_a_dam_across_the_river_where_the_map_gives_the_ground_to_a_side_stream(tmp_path, monkeypatch):
    """Grapevine Lake, Texas: the creek with the 688 square miles on record passes under the dam, but the place there counted to the small stream at the inventory's point, and the flood set out with 1.7 square miles."""
    http = Two()
    answer = http.get_json
    http.get_json = lambda url, params=None: answer(url, {**params, "coords": "POINT({} {})".format(*place(900, 0))} if url.endswith("/comid/position") else params)
    ev = searched(tmp_path, monkeypatch, http, 41.0, (800, 0))[1].evidence()
    assert ev.first("watershed.nhdplus_comid") == ev.first(RA.STREAM)["comid"] == 700 and ev.first(RA.STREAM)["seen"] and measured(ev) == pytest.approx(40.0, rel=0.03)


def test_the_next_stream_with_the_area_on_record_is_told_where_the_point_lies_a_mile_beside_it(tmp_path, monkeypatch):
    """Tourist Park Dam in Marquette, Michigan: 159 square miles on record, and the Dead River runs a mile from the inventory's point."""
    http = Two((5_270.0, 40.0), (0.0, 2.0), lambda x, s: hills(x, s, dam=False))
    p, run = searched(tmp_path, monkeypatch, http, 41.0, (2_000, 0))
    ev = run.evidence()
    v, said = ev.first(RA.FURTHER), gates(run)
    assert not ev.get(RA.STREAM) and v["comid"] == 700 and v["off_ft"] == pytest.approx(3_270, abs=5) and feet(v["to"])[0] == pytest.approx([5_270, 0], abs=5)
    told = f"On the national map Large Creek has about the area on record (40 sq mi), and passes {v['off_ft']:,} ft from the point, nearest to it at {v['to'][1]:.5f}, {v['to'][0]:.5f}. Look at the point"
    assert told in said["research.which_stream"].message and "The lidar does not show the dam near the point, and no stream" in said["research.which_stream"].message
    assert RA.further(http, *place(2_000, 0), 200.0) is None
    monkeypatch.setattr(p.dam, "drainage_area_sqmi", 2.0)
    fake_nid(monkeypatch, {"XX00001": {**NID["XX00001"], "drainageArea": 2.0}})
    collect(p, ev, http, printer=lambda s: None)
    assert not ev.get(RA.FURTHER)


def broad(x, s):
    """A valley with two creeks 1,600 ft apart, and one dam across both, 2,200 ft long. The lake behind it stands at 280 ft and runs over a spillway at the dam's east end."""
    z = 370.0 - 0.02 * np.abs(s - TOP) + 0.25 * (np.maximum(-60 - x, 0) + np.maximum(x - 1_760, 0)) + 0.02 * np.minimum(np.abs(x - 9), np.abs(x - 1_609))
    crest = np.where((x > 1_800) & (x < 1_860), 295.0, 300.0) - np.maximum(np.abs(s) - 10.0, 0.0) / 2.5
    z = np.where(np.abs(s) < 150, np.maximum(z, crest), z)
    z = np.where((s < -10) & (s > -2_000), np.maximum(z, 280.0), z)
    return np.where(s < RIVER - 100, z, 150.0 - 0.001 * x + 0.05 * np.maximum(s - RIVER - 200, 0))


def test_one_square_mile_is_one():
    assert [RA.area(x) for x in (1.0, 0.9996, 1.01, 0.273, 3485.2)] == ["1 square mile", "1 square mile", "1.01 square miles", "0.273 square miles", "3,485 square miles"]


@pytest.mark.parametrize("along_the_creek, top", [(True, -4_000), (False, -4_000), (False, 900)])
def test_a_long_dam_that_only_a_shorter_line_shows_keeps_the_stream_with_the_area_on_record(tmp_path, monkeypatch, along_the_creek, top):
    """Balboa Lake Dam in Arkansas (AR01451) is 6,300 ft long. A line of 500 ft found it on the side stream at the inventory's point, with 0.8 square miles, and the creek with the 15.4 on record was forgotten. top: where the map's
    side stream begins, above the dam or below it."""
    http = Two((0.0, 40.0), (1_609.0, 2.0), broad)
    http.streams[705] = stream(705, "Side Brook", (1_609, top), (1_609, RIVER), into=802, sqkm=2.0 * KM2)
    look, far = PL.look, set()

    def looked(*a):
        if len(a) < 8:
            return look(*a)
        far.add(a[7])  # along that creek, with how far it may run from the point
        return look(*a) if along_the_creek else None

    monkeypatch.setattr(PL, "look", looked)
    p, run = searched(tmp_path, monkeypatch, http, 41.0, (1_650, 100), length_ft=4_000.0)
    v, seen = run.evidence().first(RA.STREAM), PL.known(run.evidence())
    assert far == {RA.far_ft(4_000.0)} == {6_000.0}  # by the length on record, however short the line is
    assert seen["sure"] and seen["by_ft"] == 500.0 and "alone" not in seen and feet(seen["middle"])[0] == pytest.approx([850, 0], abs=80) and feet(seen["stream"])[0] == pytest.approx([0, 0], abs=60)
    assert v["comid"] == 700 and v["seen"] and v["point"]["comid"] == 705 and measured(run.evidence()) == pytest.approx(40.0, rel=0.03)


@pytest.mark.parametrize("record,creek,brook,seen,follows,fact", [
    (41.0, (0.0, 40.0), (900.0, 2.0), False, 700, True),  # the lidar does not show the dam: the area on record says it, and somebody has to look
    (1.1, (0.0, 1.1), (150.0, 0.2), True, 700, True),  # both pass under the crest
    (1.1, (0.0, 1.1), (900.0, 0.2), False, 700, True),  # and the lidar has the area on that stream as well
    (1.1, (900.0, 1.1), (0.0, 0.2), True, 705, False),  # the dam stands on the stream at the point, whatever the other one has
    (1.1, (900.0, 1.1), (0.0, 0.2), False, 705, False),  # a stream beside it has the area by chance: the lidar has it on this one
    (41.0, (900.0, 40.0), (0.0, 2.0), True, 705, False),  # nor for a large one: the record is wrong then
])
def test_which_of_two_mapped_streams_is_the_dams(tmp_path, monkeypatch, record, creek, brook, seen, follows, fact):
    http = Two(creek, brook, hills if seen else lambda x, s: hills(x, s, dam=False))
    _, run = searched(tmp_path, monkeypatch, http, record, (brook[0] - (150 if brook[0] > 500 else 0), 0))
    ev = run.evidence()
    assert ev.first("watershed.nhdplus_comid") == follows and bool(ev.get(RA.STREAM)) == fact
    if fact:
        assert ev.first(RA.STREAM)["seen"] == seen and gates(run)["research.mapped_stream"].status == (Status.INFO if seen else Status.SIGNOFF)


def test_a_dam_below_the_place_where_two_streams_join(tmp_path, monkeypatch):
    """Three Creeks, Utah: a stream above the dam has the area on record, but the dam stands on the one that both make."""
    http = Two()
    http.streams = {f["properties"]["comid"]: f for f in (stream(700, "Lake Stream", (-900, -4_000), (0, -700), into=705, sqkm=11.8 * KM2), stream(705, "Three Creeks", (900, -4_000), (0, -700), (0, RIVER), into=802, sqkm=30.0 * KM2), LOW[-1])}
    _, run = searched(tmp_path, monkeypatch, http, 12.0)
    ev = run.evidence()
    assert RA.other_stream(RA.near(http, LON, LAT, 520.0), 12.0)["comid"] == 700 and ev.first("watershed.nhdplus_comid") == 705 and not ev.get(RA.STREAM)
