"""A mapped stream that ends on dry land below the dam, as above Palm Springs, Reno or El Paso: where a flood goes from there, and what the search, the gates, the model and the maps make of it."""

import json
import re
from types import SimpleNamespace as NS

import numpy as np
import pytest
from shapely.geometry import LineString, box

from openeap.eap import mapset, words
from openeap.gates import GateReport, Status
from openeap.hec import ras_scene, ras_settings
from openeap.hec.river_end import RiverEnd
from openeap.pipeline import Run, _model_end, _over_land, stage_research
from openeap.research import overland as OV
from openeap.research import sources as S
from openeap.research.collect import FLOOD_STEPS, OVERLAND_STEP, collect, derive_proposals
from test_research import LAT, LON, M_LON, NID, FakeHttp, dem_tif, fake_nid, make_project

KM, M = 1.609344, 0.3048
MOUTH, BANK, RIVER = 7_000.0, 10_500.0, 14_000.0  # feet south of the dam: the end of the creek on the map, a bank across the way, and a river that runs by from west to east
BOWL = 187.0  # the bottom of with_a_bowl


def place(x, s) -> list[float]:
    """Longitude and latitude so many feet east and south of the dam."""
    return [LON + x * M / M_LON, LAT - s * M / 111_320]


def fan(x, s):
    """The ground in feet. The creek falls 1% down to the mouth of its valley. The land is open from there on, and a swale leads to the south-east, over a bank 6 ft high, down to the river."""
    bed = 300.0 - 0.01 * s
    z = np.where(s < MOUTH, bed + 0.25 * np.maximum(np.abs(x) - 150, 0), bed + 0.02 * np.abs(x - (s - MOUTH)))
    z = np.where(np.abs(s - BANK) < 60, z + 6.0, z)
    return np.where(s < RIVER - 150, z, 150.0 - 0.001 * x + 0.05 * np.maximum(s - RIVER - 150, 0))


def with_a_lake(x, s):
    """The river comes into a lake and leaves it again."""
    return np.where((x > 10_000) & (x < 16_000) & (np.abs(s - RIVER) < 3_000), 140.0, fan(x, s))


def with_a_bowl(x, s):
    """In the swale lies low ground without a way out: 12 ft deep, with room for some 900 ac-ft."""
    return np.minimum(fan(x, s), BOWL + 12.0 * np.hypot(x - 2_000, s - 9_000) ** 2 / 1_500**2)


def stream(comid, name, *points, into=0, sqkm=5.0, **kw) -> dict:
    line = [place(*p) for p in points]
    return {"type": "Feature", "geometry": {"type": "LineString", "coordinates": line},
            "properties": {"comid": comid, "gnis_name": name, "hydroseq": comid * 10, "dnhydroseq": into * 10, "totdasqkm": sqkm, "divergence": 0, "terminalfl": 0, "tidal": 0, "pathlength": 900.0, "ftype": "StreamRiver",
                           "qe_ma": sqkm / 5, "lengthkm": sum(np.hypot(*np.subtract(p, q)) for p, q in zip(points, points[1:])) * M / 1000, **kw}}


CREEK = stream(123, "Dry Creek", (0, -400), (0, MOUTH), sqkm=13.0, terminalfl=1, pathlength=0.0)
STREAMS = [CREEK, stream(456, "Hill Brook", (-2_500, 2_500), (0, 4_000), into=123), stream(457, "Spring Brook", (-2_500, 6_000), (0, MOUTH), into=123),
           stream(700, "Valley Canal", (-9_000, 12_500), (9_000, 12_500), (30_000, 13_900), sqkm=0.0, ftype="CanalDitch"),
           stream(800, "Long River", (-40_000, RIVER), (-20_000, RIVER), into=801, sqkm=2480.0), stream(805, "Far Brook", (-20_000, 18_000), (-20_000, RIVER), into=801, sqkm=20.0, gnis_id="1234"),
           stream(804, "ESRI World Imagery, Bing maps. Area has been channelized.", (20_000, 9_000), (20_000, RIVER), into=806, sqkm=9.0, gnis_id=" "), stream(806, "Long River", (20_000, RIVER), (60_000, RIVER), into=900, sqkm=2620.0),
           stream(801, "Long River", (-20_000, RIVER), (9_000, RIVER), into=802, sqkm=2500.0), stream(802, "Long River", (9_000, RIVER), (20_000, RIVER), into=806, sqkm=2600.0),
           stream(803, "Mill Creek", (12_000, 20_000), (12_000, RIVER), into=802, sqkm=26.0)]


class Fan(FakeHttp):
    """The web services at the test dam, with other streams and another ground."""

    def __init__(self, ground=fan, streams=STREAMS):
        super().__init__(dem=lambda lon, lat: ground((lon - LON) * M_LON / M, (LAT - lat) * 111_320 / M))
        self.streams, self.boxes = {f["properties"]["comid"]: f for f in streams}, 0

    def below(self, comid: int) -> list[dict]:
        out = [self.streams[comid]]
        while (k := out[-1]["properties"]["dnhydroseq"] // 10) in self.streams:
            out.append(self.streams[k])
        return out

    def get_json(self, url, params=None):
        if m := re.search(r"/comid/(\d+)/navigation/DM/(\w+)$", url):
            if m[2] == "flowlines":
                return {"features": [{"properties": {"nhdplus_comid": f["properties"]["comid"]}, "geometry": f["geometry"]} for f in self.below(int(m[1]))]}
            there = {"ref_dams": {123: [("Test Dam", 0, 0)], 801: [("Mill Dam", -9_000, RIVER), ("River Weir", 9_500, RIVER)]}, "nwissite": {801: [("Long River at Bend", 8_000, RIVER)]}}[m[2]].get(int(m[1]), [])
            return {"features": [{"properties": {"name": name, "identifier": name}, "geometry": {"type": "Point", "coordinates": place(x, s)}} for name, x, s in there]}
        if "nhdflowline_network/items" in url:
            rows = list(self.streams.values())
            if "bbox" in params:
                self.boxes += 1
                rows = [f for f in rows if LineString(f["geometry"]["coordinates"]).intersects(box(*map(float, params["bbox"].split(","))))]
            else:
                key, ids = params["filter"].split(" IN ")
                rows = [f for f in rows if f["properties"][key] in json.loads(ids.replace("(", "[").replace(")", "]"))]
            return {"features": rows if params["offset"] == 0 else []}
        return super().get_json(url, params)

    def get_bytes(self, url, params=None):
        return dem_tif(*map(float, params["bbox"].split(",")), *map(int, params["size"].split(",")), params["bboxSR"], self.dem)


def way(http=None, reach=6.0, acft=400.0):
    http = http or Fan()
    down = S.nldi_navigate(http, 123, "DM", "flowlines", reach * KM)
    return OV.follow(http, S.flowline_coords(down), [f["properties"]["nhdplus_comid"] for f in down], LON, LAT, reach, acft, "MD")


def test_a_flood_goes_on_over_land_to_the_next_stream_that_leads_away():
    """Not down the brook that joins the creek at its end, not along the canal, and over the bank where the swale crosses it."""
    got = way()
    (over,) = got.stretches
    assert over["into"] == "stream" and over["name"] == "Long River" and over["comid"] == 801 and got.comids == [123, 801, 802, 806] and got.last == [801, 802, 806] and got.holds is None
    assert over["from_mile"] == pytest.approx(MOUTH / 5280, abs=0.01) and over["to_mile"] == pytest.approx((MOUTH + 2**0.5 * (RIVER - MOUTH)) / 5280, abs=0.08)
    assert over["bank_high"] == pytest.approx(6.0, abs=1.5) and over["bank_at_mile"] == pytest.approx((MOUTH + 2**0.5 * (BANK - MOUTH)) / 5280, abs=0.06)
    x, y = S.point_below(got.line, LON, LAT, 2.0)  # on the swale
    assert [x, y] == pytest.approx(place(2_515, MOUTH + 2_515), abs=0.0006) and S.length_below(got.line, LON, LAT) > 6.0
    assert OV.in_words(got) == f"from river mile {over['from_mile']:g}, where the mapped stream ends, to Long River at river mile {over['to_mile']:g}, over a bank {over['bank_high']:.0f} ft high at mile {over['bank_at_mile']:g}"


def test_only_a_stream_that_ends_on_dry_land_within_the_reach_needs_that():
    other = lambda **kw: [{**CREEK, "properties": {**CREEK["properties"], **kw}}, *STREAMS[1:]]  # noqa: E731
    assert way(Fan(streams=other(terminalfl=0))) is None  # the map goes on
    assert way(Fan(streams=other(tidal=1))) is None  # the sea
    assert way(reach=MOUTH / 5280 + 0.2) is None and way(reach=MOUTH / 5280 + 0.3) is not None
    with pytest.raises(ValueError, match="did not return the stream that ends here"):
        way(type("Deaf", (Fan,), {"get_json": lambda self, url, params=None: {"features": []} if "bbox" in (params or {}) else Fan.get_json(self, url, params)})())


def test_the_way_ends_with_the_reach_when_no_stream_comes_before():
    got = way(reach=2.5)
    assert [(x["into"], x["to_mile"]) for x in got.stretches] == [("", 2.5)] and got.last == [] and got.comids == [123] and S.length_below(got.line, LON, LAT) == pytest.approx(2.5, abs=0.02)
    assert re.search(r"to river mile 2\.5, where the studied reach ends, over a bank [56] ft high at mile 2\.2\d$", OV.in_words(got))


def test_a_lake_with_room_for_the_flood_is_the_end_of_its_way():
    """At its near shore, although the river leaves it again: below a dam at Lindon, Utah, the way first ran on through Utah Lake."""
    got = way(Fan(with_a_lake))
    shore = got.stretches[0]["to_mile"] + (9_500 - (RIVER - MOUTH)) / 5280  # with the flood in it the lake stands 500 ft up the river
    assert got.holds == {"level_ft": pytest.approx(140.5, abs=0.11), "acres": pytest.approx(800, abs=60), "acft": 400, "lake": True, "river_mile": pytest.approx(shore, abs=0.06)}
    assert got.last == [] and S.length_below(got.line, LON, LAT) == pytest.approx(got.holds["river_mile"], abs=0.02)
    assert way(Fan(with_a_lake), acft=5_000.0).holds is None  # too much for it
    assert way(Fan(with_a_lake), acft=300.0).holds and way(Fan(with_a_lake), reach=3.5, acft=300.0).holds is None  # it lies further down than the reach goes


def test_ground_that_the_lidar_does_not_have_is_no_lake():
    """Across the border. The river leads away there all the same."""
    http = Fan(lambda x, s: np.where(x > 12_000, np.nan, fan(x, s)), [*(f for f in STREAMS if f["properties"]["comid"] < 802), stream(802, "Long River", (9_000, RIVER), (20_000, RIVER), sqkm=2600.0)])
    got = way(http)
    assert got.holds is None and got.stretches[0]["name"] == "Long River"


def test_low_ground_without_a_way_out_holds_a_small_flood_and_a_large_one_leaves_it():
    pond = stream(650, "Pond Brook", (4_500, 8_000), (2_000, 9_000), terminalfl=1)  # ends in it, so it leads nowhere
    small, large = (way(Fan(with_a_bowl, [*STREAMS, pond]), acft=a) for a in (400.0, 3_000.0))
    assert small.stretches[-1]["into"] == "hollow" and small.last == [] and not small.holds["lake"] and small.holds["acft"] == 400
    assert BOWL + 6 < small.holds["level_ft"] < BOWL + 10 and small.holds["river_mile"] < 1.8  # 12 ft would hold 970 ac-ft
    assert large.holds is None and [x["name"] for x in large.stretches] == ["Long River"]


def test_only_a_stream_that_leads_away_to_lower_ground_leads_on():
    land = OV.Land.__new__(OV.Land)
    land.z, land.gr, land.to, land.numbers = np.array([[9.0, 1.0, 9.0]]), NS(x0=0.0, y1=100.0), NS(transform=lambda x, y: (x, y)), {70}  # 70: the stream that has ended

    def leads(into, level=5.0, reached=()):
        land.streams = [{"number": 10, "into": 20, "line": [(50, 50), (250, 50)]}, {"number": 20, "into": into, "line": [(250, 50), (150, 50)]}]
        land.by_number = {q["number"]: q for q in land.streams}
        return land.leads_on(1, level, reached)

    assert leads(0) and leads(99) and not leads(70)
    assert not leads(0, level=1.5) and not leads(0, reached={1})  # it ends as high as the water stands here, or under it


def test_the_way_of_water_over_a_grid():
    def run(z, enough=1e9, near=None, lake=None, leads=lambda i, level, reached: True):
        z = np.array(z, float)
        none = np.zeros(z.shape, int)
        return OV.downhill(z, z.shape[1] + 1, none if near is None else np.array(near), leads, enough, none if lake is None else np.array(lake))

    wall = [99.0] * 9
    two = [wall, [99, 5, 4, 6, 3, 2, 7, 1, 0], wall]  # two hollows: filled up to 7 ft both together hold 2 + 3 + 1 + 4 + 5 = 15
    out = run(two)
    assert out.into == "edge" and out.cells == list(range(10, 18))
    assert run(two, 15.5).into == "edge"
    held = run(two, 15.0)
    assert (held.into, held.level, held.cells[-1]) == ("hollow", 7.0, 14)  # in the deeper one
    assert run(two, 2.0).cells == [10, 11]  # the first alone
    side = [[99] * 5, [99, 5, 4, 3, 2], [99, 1, 9, 9, 9], [99] * 5]  # the lowest neighbor first, though the way over the top row is open, too
    assert run(side).cells == [6, 7, 8, 9] and run(side, enough=3.0).cells == [6, 11]
    near = [[0] * 9, [0, 1, 0, 0, 0, 2, 0, 0, 0], [0] * 9]
    met = run(two, near=near, leads=lambda i, level, reached: i == 2)
    assert (met.into, met.stream, met.cells[-1]) == ("stream", 2, 14)
    lake = run(two, 50.0, lake=[[0] * 9, [0, 0, 0, 0, 0, 60, 0, 0, 0], [0] * 9])
    assert (lake.into, lake.size) == ("lake", 60) and lake.level == pytest.approx(2 + 50 / 60)
    assert run([wall, [99, 5, 4, np.nan, 3, 2, 7, 1, 0], wall]).cells == [10, 11]  # no ground


@pytest.fixture
def found(tmp_path, monkeypatch):
    fake_nid(monkeypatch, {"XX00001": NID["XX00001"]})
    p = make_project(tmp_path, normal_pool_elev_ft=20.0)
    run, http, said = Run(p, tmp_path / "out", offline=True), Fan(), []
    ev = run.evidence()
    collect(p, ev, http, reach_mi=6.0, printer=said.append)
    derive_proposals(p, ev)
    ev.save()
    return NS(run=run, ev=ev, http=http, said=said)


def test_the_search_goes_on_below_the_end_of_the_mapped_stream(found):
    ev = found.ev
    assert any(OVERLAND_STEP in x and "✓" in x for x in found.said), found.said
    over = ev.first("downstream.overland")
    mile = over["stretches"][0]["to_mile"]
    assert mile == pytest.approx(3.2, abs=0.1) and "over land" in ev.get("downstream.overland")[0].note and ev.first("watershed.downstream_flowline") == over["line"]
    (path,) = ev.get("watershed.downstream_flowline")
    assert "to Long River" in path.method
    side = {t["name"]: t for t in ev.first("downstream.side_streams")}
    assert side["Hill Brook"]["river_mile"] == pytest.approx(4_000 / 5280, abs=0.02) and not side["Hill Brook"]["receiving_river"]
    river = side["Long River"]
    assert river["receiving_river"] and river["river_mile"] == side["Far Brook"]["river_mile"] == mile and river["mouth"] == river["then"][-1] == side["Far Brook"]["then"][-1]  # both join 5 miles further up
    assert river["then"][0] == pytest.approx(place(-20_000, RIVER), abs=1e-5) and S.miles_below(ev.first("watershed.downstream_flowline"), LON, LAT, *river["mouth"]) == (pytest.approx(mile, abs=0.01), pytest.approx(0.0, abs=150))
    assert "Unnamed tributary" in side and not any("ESRI" in k for k in side)  # a remark on the map in the place of a name
    assert side["Mill Creek"]["river_mile"] == pytest.approx(mile + (12_000 - 7_000) / 5280, abs=0.1) and not side["Mill Creek"]["receiving_river"]
    assert [x["name"] for x in ev.first("watershed.downstream_dams")] == ["River Weir"] and ev.first("watershed.downstream_dams")[0]["river_mile"] == pytest.approx(mile + 2_500 / 5280, abs=0.1)
    assert [x["name"] for x in ev.first("watershed.downstream_gages")] == ["Long River at Bend"]
    assert ev.first("downstream.river_end") is None and ev.first("downstream.screening_flood")["sections"][-1]["river_mile"] > 5.4


def test_a_new_cascade_answer_takes_the_same_way_again(found):
    assert found.http.boxes == 2  # around the dam's point, and around the end of the mapped stream
    again, was = Fan(), found.ev.first("watershed.downstream_flowline")
    collect(found.run.project, found.ev, again, reach_mi=6.0, only=FLOOD_STEPS, printer=lambda s: None)
    assert again.boxes == 0 and found.ev.first("watershed.downstream_flowline") == was and len(found.ev.get("downstream.overland")) == 1


def test_a_later_search_forgets_the_way_where_the_map_goes_on(found):
    fact = found.ev.get("downstream.overland")[0]
    for creek in ({**CREEK, "properties": {**CREEK["properties"], "terminalfl": 0}}, stream(123, "Dry Creek", (0, -400), (0, 40_000), sqkm=13.0)):  # it ends there for another reason, or is as long as the reach
        found.ev.facts = [*(f for f in found.ev.facts if f.key != fact.key), fact]
        collect(found.run.project, found.ev, Fan(streams=[creek, *STREAMS[1:]]), reach_mi=6.0, printer=lambda s: None)
        assert found.ev.first("downstream.overland") is None


def test_the_engineer_has_to_look_at_the_way(found):
    (check,) = [c for c in stage_research(found.run).checks if c.id == "research.overland"]
    assert check.status == Status.SIGNOFF and re.search(r"ends 1\.3 miles below the dam.* 1\.[89] miles over land, to Long River at river mile 3\.2\. On that way the water has to rise over a bank [56] ft high at river mile 2\.3", check.message)
    said = _over_land({"stretches": [{"into": "hollow", "name": "", "from_mile": 3.18, "to_mile": 3.47}], "holds": {"level_ft": 3925.7, "acres": 734, "acft": 8808, "lake": False, "river_mile": 3.45}})
    assert "0.3 miles over land, into low ground at river mile 3.5." in said and "ends at river mile 3.5 in low ground without a way out" in said and "3,925.7 ft NAVD88 there, on 734 acres" in said


def test_the_list_suggests_2d_where_the_flood_runs_over_land(found):
    reach = ras_scene.Reach.of(found.run)
    how, why = ras_settings.suggest_method(reach, 5.0)
    assert how == "2d" and "The stream on the map ends 1.3 miles below the dam" in why and "1.9 miles over land" in why
    assert "over land" not in ras_settings.suggest_method(reach, 1.3)[1]  # a model that ends above it
    reach.over = []
    assert "over land" not in ras_settings.suggest_method(reach, 5.0)[1]


def test_a_model_that_ends_with_the_map_is_too_short_and_one_at_a_lake_that_holds_the_flood_is_not():
    def ends(end):
        rep = GateReport(stage="hydraulics")
        one = lambda wse: [{"river_mile": 0.0, "peak_wse_ft": 50.0}, {"river_mile": 1.63, "peak_wse_ft": wse}]  # noqa: E731
        _model_end(rep, NS(meta={"run_by": "OpenEAP"}, scenarios={"sdf": one(14.0), "sdf_no_breach": one(9.0), "sunny_day": one(5.0)}), 2.0, None, end)
        return rep.checks[0]

    dry = ends(RiverEnd(1.64))
    assert dry.status == Status.WARN and "a flood goes on from there. Look up the official sources again" in dry.message
    for name in (OV.LAKE, OV.HOLLOW):
        assert ends(RiverEnd(1.64, lake=name, level_ft=4485.2)).status == Status.PASS and RiverEnd(1.64, lake=name).takes_all and RiverEnd(1.64, lake=name).says == f"runs into {name}"
    assert not RiverEnd(1.64, lake="Lake Erie").takes_all


def test_the_map_says_where_no_stream_is_mapped(found):
    way = found.ev.first("downstream.overland")["stretches"]
    assert mapset.over_land(way, None) == "The national map has no stream between river mile 1.3 and 3.2. The flood's way there comes from the lowest ground in the lidar"
    assert mapset.over_land(way, 2.0).startswith("The national map has no stream between river mile 1.3 and 2.0.") and mapset.over_land(way, 1.2) == mapset.over_land(None, 2.0) == ""
    fact = next(f for f in found.ev.facts if f.key == "downstream.overland")
    assert words._said(fact) == fact.note
