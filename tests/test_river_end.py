"""A river that ends in the sea below the dam: how OpenEAP finds that out, the tide as the water level at the model's lower end, and what the checks and the maps say there."""

import json
from types import SimpleNamespace as NS

import fake_ras
import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, shape

from openeap.eap import words
from openeap.gates import GateReport, Status
from openeap.hec import ground, ras1d, ras_files, ras_model, ras_read, ras_scene, session, shore
from openeap.hec.ground import Ground
from openeap.hec.hms_model import HecError
from openeap.hec.river_end import RiverEnd, with_room
from openeap.pipeline import _model_end, _places_covered
from openeap.plain import Said
from openeap.research import downstream as DS
from openeap.research import sources as S
from openeap.research import tides
from openeap.research.tributaries import river_end
from test_hec_models import dam  # noqa: F401 - the fixture
from test_research import LAT, LON, dem_ft, researched  # noqa: F401 - the fixture

LINE = [(LON, LAT + 0.01), (LON, LAT), (LON, LAT - 0.02), (LON, LAT - 0.04)]  # 2.76 miles below the dam
KM = 1.609344


def reach(*rows) -> list[dict]:
    """The mainstem's flowlines in NHDPlus: length, how far the lower end is from the end of the river, whether it is the last one, whether the tide reaches it."""
    return [dict(lengthkm=a, pathlength=b, terminalfl=c, tidal=d) for a, b, c, d in rows]


def test_the_end_of_the_river_comes_from_the_stream_map():
    miles = 0.04 * 111.2 / KM
    got = river_end(reach((3.0, 2.0, 0, 0), (1.5, 0.5, 0, 1), (0.5, 0.0, 1, 1)), LINE, LON, LAT)
    assert got == {"river_mile": pytest.approx(miles, abs=0.02), "in_reach": True, "tidal_from_mile": pytest.approx(miles - 2.0 / KM, abs=0.02)}
    lake = river_end(reach((3.0, 0.5, 0, 0), (0.5, 0.0, 1, 0)), LINE, LON, LAT)
    assert lake["in_reach"] and lake["tidal_from_mile"] is None  # a lake without an outlet
    on = river_end(reach((3.0, 13.0, 0, 0), (1.0, 12.0, 0, 1)), LINE, LON, LAT)  # the reach that was searched ends in the tidal river, 12 km above the sea
    assert not on["in_reach"] and on["river_mile"] == pytest.approx(miles + 12 / KM, abs=0.02) and on["tidal_from_mile"] == pytest.approx(miles - 1 / KM, abs=0.02)
    assert river_end(reach((3.0, 800.0, 0, 0), (1.0, 799.0, 0, 0)), LINE, LON, LAT) is None and river_end([{"comid": 1}], LINE, LON, LAT) is None
    assert river_end(reach((9.0, 0.0, 1, 1)), LINE, LON, LAT)["tidal_from_mile"] == 0.0  # the tide comes up to the dam


class Noaa:
    """NOAA's list of tide stations and their datums, as its web service answers."""

    def __init__(self, *stations):
        self.stations, self.asked = {str(i): s for i, s in enumerate(stations)}, []

    def get_json(self, url, params=None):
        self.asked.append(url)
        if url == f"{tides.STATIONS}.json":
            assert params == {"type": "datums"}
            return {"count": len(self.stations), "stations": [{"id": k, "name": s["name"], "lat": s["lat"], "lng": LON, "greatlakes": s.get("lake", False)} for k, s in self.stations.items()]}
        return self.stations[url.split("/")[-2]]["datums"]


def datums(**at) -> dict:
    return {"units": "feet", "epoch": "1983-2001", "max": 15.02, "maxdate": "20121030", "datums": [{"name": k, "description": k, "value": v} for k, v in at.items()]}


def test_high_tide_comes_from_the_nearest_station_that_is_tied_to_the_lidars_datum():
    near, tied = {"name": "Harbor", "lat": LAT, "datums": datums(MHHW=9.3, MLLW=1.0)}, {"name": "Bridgeport ", "lat": LAT + 0.1, "datums": datums(MHHW=9.3, MLLW=2.0, NAVD88=5.82)}
    lake, web = {"name": "Lake port", "lat": LAT, "lake": True, "datums": datums(MHHW=600.0, NAVD88=1.0)}, Noaa
    got = tides.high_tide(web(lake, {**tied, "lat": LAT + 0.5}, near, tied), LON, LAT)
    assert (got["station"], got["name"], got["high_tide_ft"], got["low_tide_ft"], got["highest_ft"], got["highest_on"]) == ("3", "Bridgeport", 3.48, -3.82, 9.2, "2012-10-30")
    assert got["miles"] == pytest.approx(6.9, abs=0.1) and got["url"].endswith("datums.html?id=3")
    metric = {**tied, "datums": {**datums(MHHW=3.0, NAVD88=2.0), "units": "metric", "max": None}}
    assert tides.high_tide(web(metric), LON, LAT)["high_tide_ft"] == pytest.approx(3.28) and tides.high_tide(web(metric), LON, LAT)["highest_ft"] is None
    for none in (web(near), web({**tied, "lat": LAT + 1.0}), web()):  # not tied to NAVD88, 69 miles away, no station at all
        with pytest.raises(Said, match="no tide station within 60 miles"):
            tides.high_tide(none, LON, LAT)


def test_a_great_lake_is_known_by_the_level_that_the_lidar_shows_at_the_rivers_end():
    def ends(lon, lat, *levels):
        asked = []
        got = tides.great_lake(lambda points: asked.extend(points) or [levels[min(i, len(levels) - 1)] for i in range(len(points))], lon, lat)
        assert len(asked) == 17 and max(S.polyline_length_ft([asked[0], p]) for p in asked[1:]) == pytest.approx(300.0, abs=1.0)
        return got and (got[0].name, got[0].high_ft, got[1])

    assert ends(-79.58, 42.34, 571.6) == ("Lake Erie", 573.4, 571.6)
    assert ends(-82.77, 42.59, 575.1) == ("Lake St. Clair", 576.3, 575.1) and ends(-83.46, 41.7, 575.1)[0] == "Lake Erie"  # the same level, another lake
    assert ends(-86.2, 43.1, 604.0, 590.0, 579.2) == ("Lake Michigan", 581.5, 579.2)  # the line ends on a bluff
    assert ends(-84.46, 45.66, 579.0)[0] == "Lake Huron" and ends(-87.4, 46.5, 602.0)[0] == "Lake Superior" and ends(-78.7, 43.34, 246.0)[0] == "Lake Ontario"
    assert ends(-85.4, 43.9, 880.0) is None and ends(-86.2, 43.1, None) is None  # a creek in Michigan that ends in a pond, and no lidar
    assert tides.by_the_lakes(-86.2, 43.1) and not tides.by_the_lakes(LON, LAT)


def test_the_last_section_stands_at_the_river_mouth():
    """The sections of the rough flood stand every quarter to half mile, so the model ended up to half a mile before the shore."""
    dem = lambda points: [dem_ft(x, y) for x, y in points]  # noqa: E731
    line = [[LON, LAT], [LON, LAT - 0.03]]
    ends = [DS.screening_flood(dem, line, LON, LAT, 50_000.0, reach_mi=4.0, volume_acft=3000, to_the_end=x)["sections"] for x in (False, True)]
    miles = 0.03 * 111.2 / KM
    assert ends[0][-1]["river_mile"] < miles - 0.1 and ends[1][-1]["river_mile"] == pytest.approx(miles - 50 / 5280, abs=0.02)
    short = DS.screening_flood(dem, line, LON, LAT, 50_000.0, reach_mi=1.0, volume_acft=3000, to_the_end=True)["sections"]
    assert short[-1]["river_mile"] <= 1.0  # a reach that stops before the river does


@pytest.mark.parametrize("way_ft, at", [(500.0, [150, 300, 450]), (1_500.0, [450, 900, 1_450]), (2_300.0, [690, 1_380, 2_250]), (6_000.0, [1_056, 2_376, 3_696, 5_016, 5_950])])
def test_sections_on_a_short_way_to_the_shore(way_ft, at):
    """Honeymoon Lake Dam (WA00203) stands 500 ft from Puget Sound. The first section stood 0.2 miles below every dam, so there was none at all, and no estimate of the flood."""
    dem = lambda points: [dem_ft(x, y) for x, y in points]  # noqa: E731
    line = [[LON, LAT], [LON, LAT - way_ft * 0.3048 / 111_200.0]]
    got = DS.screening_flood(dem, line, LON, LAT, 50_000.0, reach_mi=4.0, volume_acft=3000, to_the_end=True)["sections"]
    assert [s["station_ft"] for s in got] == pytest.approx(at, abs=0.004 * way_ft)


@pytest.fixture
def mouth(dam):  # noqa: F811
    """The test dam with a river that ends in the sea at the end of its mapped line, and high tide some feet over the bed there. lake: it ends in this one of the Great Lakes instead."""
    def make(over: float = 4.0, tidal=0.5, further: float = 0.0, lake: str = "", **ras):
        run = dam.hms_run(dam())
        r = ras_scene.Reach.of(run)
        end, ev, tidal = round(r.length_mi + further, 2), run.evidence(), None if lake else tidal
        ev.add(key="downstream.river_end", value={"river_mile": end, "in_reach": not further, "tidal_from_mile": tidal}, units="river miles below the dam", source="USGS NHDPlus V2", url="", method="", origin="derived",
               note=f"the river reaches the sea {end:g} mi below the dam; the tide comes up to mile {tidal}")
        if over is not None:
            low = min(s["ground_ft"] for s in r.sections[-2:])
            ev.add(key=f"downstream.{'lake_level' if lake else 'high_tide'}_navd88_ft", value=round(low + over, 2), units="ft NAVD88", source="NOAA CO-OPS tidal datums", url="", method="", origin="derived",
                   note=f"{lake}: its low water datum is 569.2 ft" if lake else "station 8467150 Bridgeport, CT")
        else:
            ev.facts[:] = [f for f in ev.facts if f.key != "downstream.high_tide_navd88_ft"]
        ev.save()
        run = dam.hms_run(dam())
        if ras:
            session.edit(dam.path, run, "ras", ras)
            run = dam.hms_run(dam())
        return run
    return make


def test_the_list_suggests_the_tide_where_the_river_ends_in_the_sea(mouth):
    s = session.sheet(mouth(), "ras")
    assert s.get("outlet") == "level" and s.var("outlet_level_ft").why.startswith("High tide: mean higher high water") and "8467150 Bridgeport" in s.var("outlet_level_ft").why
    assert "reaches the sea" in s.var("length_mi").why and s.var("outlet_slope").advanced and not s.unanswered()
    s = session.sheet(mouth(over=None), "ras")  # NOAA could not be asked: the user is told, and nothing is made up
    assert s.get("outlet") == "slope" and "found no tide station" in s.var("outlet").why and not any(v.key == "outlet_level_ft" for v in s.vars)
    s = session.sheet(mouth(over=None, tidal=None), "ras")
    assert s.get("outlet") == "slope" and "If it is a lake, choose a level that stays" in s.var("outlet").why
    s = session.sheet(mouth(lake="Lake Erie"), "ras")
    assert s.get("outlet") == "level" and "runs into Lake Erie" in s.var("outlet").why and "ordinary high water mark of Lake Erie" in s.var("outlet_level_ft").why and "large enough to hold it" in s.var("length_mi").why
    s = session.sheet(mouth(further=9.0), "ras")
    assert s.get("outlet") == "slope" and "Better model the river down to the sea" in s.var("outlet").why
    s = session.sheet(mouth(over=None, outlet="level"), "ras")
    assert [v.key for v in s.open] == ["outlet_level_ft"] and "The level that stays there" in s.unanswered()


def test_a_river_that_goes_on_keeps_its_slope(dam):  # noqa: F811
    run = dam.hms_run(dam())
    s = session.sheet(run, "ras")
    assert ras_scene.Reach.of(run).river_end is None and s.get("outlet") == "slope" and not s.var("outlet_slope").advanced


@pytest.mark.parametrize("kind", ["1d", "2d"])
def test_the_model_holds_the_sea_at_its_lower_end(mouth, kind):
    run = mouth(method=kind)
    b = (ras1d if kind == "1d" else ras_scene).build(run, session.sheet(run, "ras"), http=object())
    level = session.sheet(run, "ras").get("outlet_level_ft")
    assert b.scene.outlet_level == pytest.approx(level)
    rows = ras_files.way_out(b.scene.outlet_slope, b.scene.outlet_level, 5.2)
    assert rows[:2] == ["Interval=1HOUR", "Stage Hydrograph= 8 "] and rows[2].split() == [f"{level:g}"] * 8  # over the whole run, and an hour more
    ras_model.write_model(run, http=object())
    text = next(ras_model.model_folder(run, kind).glob("*.u01")).read_text()
    assert "Stage Hydrograph=" in text and "Friction Slope=" not in text and text.count(f"{level:g}") >= 8
    if kind == "2d":
        assert f",{level:.2f}" in next(x for x in text.splitlines() if x.startswith("Initial Storage Elev=Valley"))  # the ground that the tide reaches is under water from the start
        z = b.ground.at(shapely.get_coordinates(shapely.segmentize(LineString(b.scene.outlet_line), 10.0)))
        assert (z < level - 2.9).mean() > 0.5 and not ((z > level - 2.9) & (z < b.secs[-1]["wse_ft"])).any()  # no beach at the edge that would hold the flood back
    else:
        water = ras1d.low_water(b.scene.sections, lambda s: 5.0, b.scene.outlet_slope, sea=level)  # the river before the flood
        assert water[-1] == pytest.approx(level, abs=0.1) and b.scene.sections[-1].low < level


def test_the_sea_begins_at_the_edge_of_the_model():
    """HEC-RAS lets nothing out over ground that stands higher than the level at the boundary: the flood filled the valley behind a beach."""
    y, x = np.mgrid[0:100, 0:200]
    beach = np.full((100, 200), 5.0, "float32")
    beach[:, :30], beach[:, 95:105] = 40.0, -0.5  # a hill, and the river's bed
    g = Ground(beach.copy(), 0.0, 1000.0, 10.0, 32618)
    line = np.array([[0.0, 500.0], [2000.0, 500.0]])
    floor, deep = ras_scene._open_water(g, [line], 1.8, 12.0, 20_000.0, 40.0)
    assert floor == pytest.approx(-1.2) and deep == pytest.approx(6.2)
    changed = g.z != beach
    assert changed[:, 30:].any(axis=1).nonzero()[0].tolist() == list(range(46, 54)) and not changed[:, :30].any() and (g.z[46:54, 30:] == np.float32(floor)).all()
    floor, _ = ras_scene._open_water(Ground(beach.copy(), 0.0, 1000.0, 10.0, 32618), [line[:, :] * [0.3, 1.0]], 1.8, 12.0, 60_000.0, 40.0)  # 300 ft of it below the flood: no room at 3 ft
    assert floor < -8.0


def bay() -> tuple[Ground, np.ndarray]:
    """A creek that runs south into a bay, through a river mouth 1,200 ft wide. Beside it a pond behind the beach, and on the right another arm of the sea behind a neck of land. The tide stands at 1.8 ft."""
    x, y = np.meshgrid(np.arange(5.0, 9000.0, 10.0), np.arange(6995.0, 0.0, -10.0))
    wet = (y < 2000) | (abs(x - 4500) < 30) | (abs(x - 4500) < 600) & (y > 3500) & (y < 6000) | (x > 8000) & (y > 4000) | (x > 6000) & (x < 7200) & (y > 2200) & (y < 3400)
    return Ground(np.where(wet, 0.0, 10.0).astype("float32"), 0.0, 7000.0, 10.0, 32618), np.array([[4500.0, 6800.0], [4500.0, 1950.0]])


def test_open_water_is_told_from_the_river_mouth_and_from_ponds():
    g, river = bay()
    sea = shore.open_water(g, 1.8, river)
    has = lambda *p: bool(shapely.contains_xy(sea, *p))  # noqa: E731
    assert has(1000, 1000) and has(4500, 1000) and has(8600, 5500)  # the bay, and what runs out of the terrain on the other side of the neck
    assert not has(6600, 2800) and not has(4500, 4800) and not has(4500, 2500) and not has(2000, 3000)  # the pond, the wide river mouth, the creek, the land
    assert abs(shapely.area(sea.intersection(shapely.box(0, 0, 3000, 7000))) / (3000 * 2000) - 1) < 0.02 and sea.bounds[0] < -1000 and sea.bounds[1] < -1000  # where the terrain ends the sea goes on
    assert shore.open_water(g, -1.0, river).is_empty and shore.open_water(g, 20.0, river).is_empty and shore.left_out(shapely.Polygon(), river, 50.0).is_empty
    out = shore.left_out(sea, river, 50.0)  # two and a half cells along the shore stay in the model, and three beside the river
    assert not shapely.contains_xy(out, 1000, 1900) and shapely.contains_xy(out, 1000, 1850) and not shapely.contains_xy(out, 4600, 1850) and shapely.contains_xy(out, 4700, 1800) and not out.intersects(LineString(river))
    before = g.z.copy()
    shore.deepen(g, sea, -1.2)
    assert g.at([[1000, 1000], [6600, 2800], [2000, 3000]]) == pytest.approx([-1.2, 0.0, 10.0]) and (g.z <= before).all()


def test_the_crest_of_a_beach_is_the_way_that_lets_the_least_water_through():
    """A marsh between two hills, 3,000 ft wide, and in front of it a beach 8 ft high with a gap of 100 ft that the river bends through."""
    x, y = np.meshgrid(np.arange(5.0, 9000.0, 10.0), np.arange(6995.0, 0.0, -10.0))
    z = np.where(abs(x - 4500) > 1500, 40.0, 1.0)
    z = np.where((y < 2200) & (abs(x - 4500) < 1500) & (abs(x - 4700) > 50), 8.0, z)
    z[y < 2000] = 0.0
    g, river = Ground(z.astype("float32"), 0.0, 7000.0, 10.0, 32618), np.array([[4400.0, 6800.0], [4400.0, 2600.0], [4700.0, 2300.0], [4700.0, 1950.0]])
    sea = shore.open_water(g, 1.8, river)
    left, right = np.array([6000.0, 2500.0]), np.array([3000.0, 2500.0])  # the river runs south, so its left is in the east
    way = shore.beach(g, sea, river, left, right, 12.0)
    assert way[0, 0] >= 6000 and way[-1, 0] <= 3000 and way[0, 2] == way[-1, 2] == 40.0
    on = way[(way[:, 0] > 3000) & (way[:, 0] < 6000)]
    assert (on[:, 1] < 2210).all() and np.median(on[:, 2]) == 8.0 and 70 <= 10 * (on[:, 2] < 2).sum() <= 130
    t, ground_ = np.linspace(1500.0, -1500.0, 301), np.full(301, 1.0)  # a section across the marsh, looking south
    z = ras1d.over_the_beach(way, np.array([4500.0, 2500.0]), -np.pi / 2, t, ground_, 20.0)
    assert 60 <= 10 * (z < 2).sum() <= 160 and abs(t[z < 2].mean() - 200) < 30 and ras1d.over_the_beach(None, np.zeros(2), 0.0, t, ground_, 20.0) is ground_
    assert shore.beach(g, shapely.Polygon(), river, left, right, 12.0) is None and shore.beach(g, sea, river, left + [0, 3000.0], right + [0, 3000.0], 12.0) is None  # no sea, or miles away
    assert shore.beach(g, sea, river, left - [0, 800.0], right - [0, 800.0], 12.0) is None  # the last section stands in the bay, 300 ft past the beach


def test_the_level_of_the_sea_is_given_all_along_the_shore():
    g, river = bay()
    sea = shore.open_water(g, 1.8, river)
    mesh = shapely.box(2000, 1860, 7000, 6000)
    dam = np.array([[1990.0, 5000.0], [1990.0, 5500.0]])
    line, = ras_scene._shores(mesh, sea, [dam], 50.0)
    q = LineString(line)
    assert 5000 < q.length < 5400 and not q.intersects(mesh) and q.distance(mesh) == pytest.approx(5.0, abs=0.5) and max(line[:, 1]) < 2050  # round both corners, up to the beach
    side = np.array([[4000.0, 1850.0], [4500.0, 1850.0]])
    two = ras_scene._shores(mesh, sea, [dam, side], 50.0)  # another boundary line stands there
    assert len(two) == 2 and all(LineString(x).distance(LineString(side)) > 140 for x in two)
    assert not ras_scene._shores(mesh, shapely.Polygon(), [dam], 50.0) and not ras_scene._shores(shapely.box(2000, 3000, 7000, 6000), sea, [dam], 50.0)


@pytest.fixture
def beach(mouth, monkeypatch):
    """The test dam's river comes to a beach 3 ft over high tide, 100 ft past the last cross section, and runs through a gap in it into the sea."""
    def make(kind):
        run = mouth(method=kind)
        sheet = session.sheet(run, "ras")
        level, to, last, dry = sheet.get("outlet_level_ft"), ras_scene.projection(sheet.get("epsg")), ras_scene.Reach.of(run).sections[-1], ground.fetch
        mid = np.mean([to.transform(*last[k]) for k in ("left_edge", "right_edge")], axis=0)

        def fetch(*a, **k):
            g = dry(*a, **k)
            r, c = np.indices(g.z.shape)
            far, side = mid[1] - (g.y1 - (r + 0.5) * g.step), g.x0 + (c + 0.5) * g.step - mid[0]
            g.z[(far > 100) & (far < 400) & (abs(side) > 40)] = level + 3.0
            g.z[(far >= 400) | (far > 100) & (abs(side) <= 40)] = level - 2.0
            return g

        monkeypatch.setattr(ground, "fetch", fetch)
        return run, sheet, level, mid
    return make


def test_the_last_cross_section_has_the_height_of_the_beach(beach):
    """The flood has to get over it before it is in the sea. The section stands behind the beach, at the river's mouth on the map, and the 1D model let the water fall into the sea from there."""
    run, sheet, level, _ = beach("1d")
    b = ras1d.build(run, sheet, http=object())
    last, above = b.scene.sections[-1], b.scene.sections[-2]
    beside = lambda x: np.interp(x.mid + np.array([-200.0, -100.0, 100.0, 200.0]), x.sta, x.z)  # noqa: E731
    assert beside(last) == pytest.approx(level + 3.0, abs=0.05) and (beside(above) < level).all()
    assert last.low < level and any("stands a beach, up to" in x for x in b.notes)
    assert b.tide == level and b.sea.area > 1e6 and b.sea.distance(shapely.Point(last.at)) > 300  # the maps leave the sea out


def test_the_outline_of_a_flood_ends_at_the_shore():
    sea, flood = shapely.box(0, -2000, 3000, 0), shapely.box(1000, -100, 1200, 900)
    drawn = shapely.unary_union([flood, shapely.box(0, -190, 3000, 0), shapely.box(200, -190, 600, 40)])  # the strip of the bay that the model has, and a low place beside it
    assert shore.on_land(drawn, sea).bounds == (1000, 0, 1200, 900) and shore.on_land(drawn, shapely.Polygon()) is drawn


def test_a_2d_model_ends_at_the_shore(beach, tmp_path):
    """The mesh followed the flood out over the bay, because the lidar shows it lower than the flood; and where the last cross section stands before the beach, the beach was left out."""
    run, sheet, level, mid = beach("2d")
    b, plans, *_ = ras_model.write_model(run, http=object())
    mesh, cell = shapely.Polygon(b.scene.perimeter), b.scene.cell_ft
    ends = mid[1] - mesh.bounds[1]
    assert 400 + 1.5 * cell < ends < 400 + 4 * cell and not b.site.way.sea.is_empty and b.site.way.past.is_empty
    at = lambda q: b.ground.at(shapely.get_coordinates(shapely.segmentize(LineString(q), 10.0)))  # noqa: E731
    assert (at(b.scene.outlet_line) < level - 2.9).mean() > 0.97 and LineString(b.scene.outlet_line).length > 0.8 * (mesh.bounds[2] - mesh.bounds[0]) - 6 * cell
    assert at([mid + [-500.0, -250.0], mid + [-100.0, -250.0]]) == pytest.approx(level + 3.0)  # the beach stays as high as it is, and the flood has to get over it
    assert any("ends at the shore" in x for x in b.notes) and not any("begins at the edge of the model" in x for x in b.notes)
    look = ras_scene.build(run, sheet, http=object(), look=True)
    assert shapely.Polygon(look.scene.perimeter).bounds[1] > mid[1] - 400 - 4 * look.scene.cell_ft
    got = ras_read.read(fake_ras.write(tmp_path / "a.p01.hdf", b, plans[0], tmp_path / "a.g01.hdf"), plans[0].sid)
    ras_read.write_results({got.sid: got}, b, run, tmp_path / "results", "HEC-RAS", [])
    drawn = json.loads((tmp_path / "results" / f"inundation_{got.sid}.geojson").read_text())["features"]
    to = ras_scene.projection(b.epsg)
    flood = shapely.unary_union([shapely.transform(shape(x["geometry"]), lambda a: np.column_stack(to.transform(*a.T))) for x in drawn])
    assert ras_read.Depth(got, b.ground, mesh).limit().intersection(b.sea).area > 1e4 and flood.area > 1e5 and flood.intersection(b.sea.buffer(-0.5)).is_empty  # the maps show no flood on the bay (their corners are rounded to inches)


def test_the_tide_in_a_marsh_is_no_flood():
    """The ground that the sea reaches is under water from the start. That water stood at the edge of the mesh with more marsh behind it, so the mesh was made wider, and all floods were computed again."""
    # a valley floor at 10 ft from x = 0 to 1,000, beside it a marsh at 0 ft that goes on past the edge of the mesh at x = 2,000, between hills; the sea stands at 2 ft
    X, Y = np.meshgrid(np.arange(-1000, 5000, 20.0) + 10, np.arange(5000, -1000, -20.0) - 10)
    g = ground.Ground(np.where((X < 0) | (Y < 0) | (Y > 4000), 100.0, np.where(X < 1000, 10.0, 0.0)).astype("float32"), -1000.0, 5000.0, 20.0, 2263)
    cell = 200.0
    at = np.column_stack([a.ravel() for a in np.meshgrid(np.arange(100, 2000, cell), np.arange(100, 4000, cell))])
    n, no = len(at), {tuple(p): i for i, p in enumerate(at)}
    pairs = [(i, no[q]) for i, (x, y) in enumerate(at) for q in ((x + cell, y), (x, y + cell)) if q in no]
    rim = np.array([i for i, (x, y) in enumerate(at) if x in (100, 1900) or y in (100, 3900)])
    c = np.vstack([at, at[rim]])
    m = ras_read.Mesh(c, g.at(c), np.vstack([pairs, np.column_stack((rim, n + np.arange(len(rim))))]), np.ones(len(pairs) + len(rim)), np.r_[np.ones(n, bool), np.zeros(len(rim), bool)])
    sc = NS(cell_ft=cell, perimeter=np.array([(0, 0), (2000, 0), (2000, 4000), (0, 4000)], float), more_out=[], inflows=[], river=None, outlet_line=np.array([(0, 0), (1000, 0)], float),
            dam_line=np.array([(0, 4100), (500, 4100), (1000, 4100)], float), dam_side=shapely.box(-300, 4000, 1300, 5000), outlet_level=2.0)
    river, area = np.array([(500.0, 4000.0), (500.0, 0.0)]), shapely.Polygon(sc.perimeter)
    flood = lambda marsh: NS(mesh=m, top=np.where(c[:, 0] < 1000, 14.0, marsh))  # noqa: E731
    short = lambda pl, sc: {x for x, _ in c[ras_read.short_of_room(pl, sc, g)]}  # noqa: E731
    east = lambda pl, sc: (ras_read.wet_ground(pl, sc, river).bounds[2], ras_read.flood_ground(pl, sc, g, 0.5).bounds[2])  # noqa: E731
    still, on_a_river = flood(2.0), NS(**{**vars(sc), "outlet_level": None})
    assert short(still, on_a_river) == {1900.0} and min(east(still, on_a_river)) > 1900
    assert not short(still, sc) and max(east(still, sc)) < 1250
    raised = flood(3.5)  # the flood runs out into the marsh
    assert short(raised, sc) == {1900.0} and min(east(raised, sc)) > 1900
    # and the maps
    dep = ras_read.Depth(still, g, area, 2.0)
    assert dep.limit().bounds[2] < 1250 and dep.at([(500.0, 2000.0), (1700.0, 2000.0)]) == pytest.approx([4.0, 0.0])
    assert ras_read.Depth(still, g, area).limit().bounds[2] > 1950
    dep = ras_read.Depth(raised, g, area, 2.0)
    assert dep.limit().bounds[2] > 1950 and dep.at([(1700.0, 2000.0)]) == pytest.approx([3.5])


def test_a_level_under_the_riverbed_is_refused_or_raised():
    notes: list[str] = []
    assert ras_scene.outlet_level({"outlet": "slope"}, 10.0, notes) is None and ras_scene.outlet_level({"outlet": "level", "outlet_level_ft": 12.0}, 10.0, notes) == 12.0 and not notes
    assert ras_scene.outlet_level({"outlet": "level", "outlet_level_ft": 9.0}, 10.0, notes) == 10.5 and "holds 10.5 ft there" in notes[0]
    with pytest.raises(HecError, match="the riverbed there lies at 300.0 ft NAVD88"):  # typed on the project's own datum
        ras_scene.outlet_level({"outlet": "level", "outlet_level_ft": 3.48}, 300.0, notes)


def test_at_the_sea_the_river_is_long_enough():
    def ends(end, still=True):
        rep = GateReport(stage="hydraulics")
        one = lambda wse, arr=None: [{"river_mile": 0.0, "peak_wse_ft": 50.0}, {"river_mile": 1.63, "peak_wse_ft": wse, "arrival_hr": arr}]  # noqa: E731
        _model_end(rep, NS(meta={"run_by": "OpenEAP"}, scenarios={"sdf": one(14.0 if still else 9.5, 3.0), "sdf_no_breach": one(9.0), "sunny_day": one(5.0)}), 2.0, None, end)
        return rep.checks[0]

    sea = ends(RiverEnd(1.64, tidal_from=0.7))
    assert sea.status == Status.PASS and "reaches the sea. There the dam's failure still raises the design flood by 5.0 ft. FEMA P-946 ends the study" in sea.message
    dry, erie = ends(RiverEnd(1.64)), ends(RiverEnd(1.64, lake="Lake Erie", level_ft=573.4))
    assert dry.status == Status.WARN and "a flood goes on from there" in dry.message
    assert erie.status == Status.PASS and "reaches Lake Erie" in erie.message and "large enough to hold it" in erie.message
    assert ends(RiverEnd(4.0, tidal_from=0.7)).status == ends(RiverEnd(1.7, 0.7, in_reach=False)).status == ends(None).status == Status.WARN  # the sea is further down
    assert ends(None, still=False).status == Status.PASS


def test_the_check_for_a_river_that_is_too_short_is_silent_at_the_sea():
    from openeap.expert import checks
    from openeap.expert.case import Case

    def ask(end=None):
        t, s, runs = np.arange(4.0), np.array([0.0, 7000.0, 14256.0]), {}
        for sid, top in (("sdf", 6.0), ("sdf_no_breach", 0.0)):
            c = Case(kind="2d", t=t, s=s, flow=np.full((4, 3), 20000.0), level=np.full((4, 3), 100.0 + top), known={"flood": sid, "reach": {"river_end": end} if end else {}})
            c.along = {"bed": np.array([95.0, 92.0, 90.0]), "top": np.array([110.0, 105.0, 100.0]) + top, "q_peak": np.full(3, 20000.0)}
            runs[sid] = c
        return [f.id for f in checks.compare(runs)]

    assert ask() == ["river_too_short"] == ask({"mile": 6.0, "tidal_from": 1.0}) and ask({"mile": 2.71, "tidal_from": 1.0}) == []


@pytest.mark.parametrize("whose, said", [("", "FEMA's own HEC-RAS model"), ("yours", "the HEC-RAS model that you gave")])
def test_the_draft_says_where_the_river_is_not_openeaps_own(mouth, monkeypatch, whose, said):
    """The table of the model's settings named OpenEAP's roughness and distances alone, also where FEMA's cross sections stand."""
    from openeap.hec import level, ras_model

    run = mouth(method="1d")
    run.cache["ras"] = NS(meta={"run_by": "OpenEAP", "software": "HEC-RAS 6.6"})
    assert not any("roughness are those of" in a for a, _ in words.model_rows(run))
    monkeypatch.setattr(ras_model, "last", lambda run: {"fema_miles": [0.12, 2.61]})
    monkeypatch.setattr(level, "whose", lambda run: level.YOURS if whose else level.FEMAS)
    rows = words.model_rows(run)
    i = next(i for i, (a, _) in enumerate(rows) if a.endswith(f"roughness are those of {said}"))
    assert rows[i][1].startswith("mile 0.1 to mile 2.6. ") and "Length of river" in rows[i - 1][0] and "Distance between" in rows[i + 1][0]


def test_the_draft_names_the_length_that_the_runs_really_had(mouth):
    """OpenEAP makes a run longer where the flood still moves at its end. The plan named the hours on the list: 10 instead of 25 at a dam in South Carolina, 16 instead of 64 at one in Ohio."""
    run = mouth()
    run.cache["ras"] = NS(meta={"run_by": "OpenEAP", "software": "HEC-RAS 6.6"})
    listed = {a: b for a, b in words.model_rows(run)}
    hours = float(listed["Design flood runs: length"].split()[0])
    run.cache["ras"].meta["summary"] = {"sdf": {"hours": 2 * hours}, "sdf_no_breach": {"hours": 2 * hours}, "sunny_day": {"hours": float(listed["Sunny-day run: length"].split()[0])}}
    rows = {a: b for a, b in words.model_rows(run)}
    assert rows["Design flood runs: length"] == f"{2 * hours:g} hr. OpenEAP made them longer than the {hours:g} on the list, because the flood was still moving down the valley"
    assert rows["Sunny-day run: length"] == listed["Sunny-day run: length"]


def test_the_draft_names_the_interval_and_the_solver_that_the_runs_really_had(mouth):
    """HEC-RAS was not stable at 6 seconds at a dam in Indiana, and all floods ran with 2. The plan named the 6 on the list."""
    run = mouth(method="1d")
    run.cache["ras"] = NS(meta={"run_by": "OpenEAP", "software": "HEC-RAS 6.6"})
    listed = dict(words.model_rows(run))
    n = float(listed["Computation interval"].split()[0])
    summary = run.cache["ras"].meta["summary"] = {k: {"step_s": n, "solver": "fv"} for k in ("sunny_day", "sdf_no_breach", "sdf")}
    assert dict(words.model_rows(run)) == listed
    for x in summary.values():
        x.update(step_s=n / 2, solver="fd")
    rows = dict(words.model_rows(run))
    assert rows["Computation interval"] == f"{n / 2:g} s. The list has {n:g} s, and HEC-RAS was not stable with that"
    assert rows["Solution method"].startswith("Finite difference. The list has finite volume, and HEC-RAS")
    summary["sunny_day"]["step_s"] = n
    said = dict(words.model_rows(run))["Computation interval"]
    assert said.startswith(f"{n:g} s (sunny-day breach); {n / 2:g} s (design flood, dam intact, design flood breach). The list has {n:g} s")


def test_the_draft_names_what_sets_the_water_at_the_lower_end(mouth):
    run = mouth()
    run.cache["ras"] = NS(meta={"run_by": "OpenEAP", "software": "HEC-RAS 6.6"})
    rows = {a: b for a, b in words.model_rows(run)}
    assert rows["Water level at the downstream end"].startswith("A level that stays") and "ft NAVD88" in rows["The level that stays there"] and "Slope at the downstream end" not in rows
    run = mouth(outlet="slope")
    run.cache["ras"] = NS(meta={"run_by": "OpenEAP", "software": "HEC-RAS 6.6"})
    rows = {a: b for a, b in words.model_rows(run)}
    assert "Slope at the downstream end" in rows and "Water level at the downstream end" not in rows
    said = {f.key: (words.fact_name(f.key), words._said(f)) for f in run.evidence().facts if f.key.startswith(("downstream.river_end", "downstream.high_tide"))}
    assert said["downstream.river_end"][1].startswith("the river reaches the sea") and said["downstream.high_tide_navd88_ft"][0] == "The sea there at high tide (mean higher high water)"


# ---- open tidal water, far above the sea

HIGH, LOW = 2.0, -2.0  # the tide, ft NAVD88. Ground up to 1 ft is under water most of the time


class Lidar:
    """USGS 3DEP over a plain, as its web service answers. ground: from x and y in ft, east and north of the dam, to ft NAVD88."""

    def __init__(self, ground_):
        self.ground = ground_

    def get_bytes(self, url, params=None):
        from pyproj import Transformer
        from rasterio.io import MemoryFile
        from rasterio.transform import from_bounds

        assert url == ground.URL
        b, (w, h) = [float(v) for v in params["bbox"].split(",")], [int(v) for v in params["size"].split(",")]
        X, Y = np.meshgrid(np.linspace(b[0], b[2], 2 * w + 1)[1::2], np.linspace(b[3], b[1], 2 * h + 1)[1::2])
        at = DS.Frame(LON, LAT).xy(np.column_stack(Transformer.from_crs(int(params["bboxSR"]), 4326, always_xy=True).transform(X.ravel(), Y.ravel())))
        with MemoryFile() as m:
            with m.open(driver="GTiff", height=h, width=w, count=1, dtype="float32", nodata=-9999.0, crs=f"EPSG:{params['imageSR']}", transform=from_bounds(*b, w, h)) as f:
                f.write((self.ground(*at.T) * 0.3048).reshape(h, w).astype("float32"), 1)
            return m.read()


def rough(x, y, ft=1.8):
    """A marsh: hardly under the high tide, and never as flat as water."""
    return ft + 0.3 * np.sin(x / 90.0) * np.sin(y / 70.0)


def coast(x, y, bank=True, river=4000.0, water=-1.0):
    """A creek 100 ft wide that runs south to a cove, 1,400 ft across, behind the causeway of a railroad with a gap of 120 ft. Past it a river that runs east, and on its near shore a marsh in the west."""
    z = np.where((y < -15000) & (y > -21000) & (x < -2000), rough(x, y), 20.0)
    wet = (abs(x) < 50) | (y < -13600) & (y > -15000) & (abs(x) < 700) | (y < -15000) & (y > -15000 - river)
    wet &= ~((y < -15000) & (y > -15100) & (abs(x) > 60)) if bank else True
    z[wet] = water
    return z


def down_to(*points) -> list[tuple[float, float]]:
    """The mapped line through these places, ft east and north of the dam."""
    return [tuple(q) for q in DS.Frame(LON, LAT).lonlat([(0.0, 300.0), (0.0, 0.0), *points]).tolist()]


TIDE = {"high_tide_ft": HIGH, "low_tide_ft": LOW}
EAST = down_to((0, -17000), (30000, -17000))  # the creek, and then the middle of the river


def comes_out(ground_, line=EAST, tide=TIDE, **end):
    return tides.open_water(Lidar(ground_), line, LON, LAT, {"tidal_from_mile": 2.0, "in_reach": False, **end}, tide)


def test_a_creek_comes_out_into_a_tidal_river_past_the_causeway():
    got = comes_out(coast)
    shore, off = got["river_mile"] * 5280, got["widths"][0][0] * 5280
    assert shore == pytest.approx(15050, abs=60) and off == pytest.approx(15500, abs=60)  # not in the cove, and the model ends past the railroad
    at = DS.Frame(LON, LAT).xy([got["at"]])[0]
    assert abs(at[0]) < 60 and at[1] == pytest.approx(-off, abs=60)
    assert got["widths"][1][0] - got["widths"][0][0] == pytest.approx(0.25, abs=0.02) and all(w == pytest.approx(3900.0, abs=100.0) for _, w in got["widths"][2:])  # from bank to bank
    assert comes_out(lambda x, y: coast(x, y, bank=False))["river_mile"] * 5280 == pytest.approx(13600, abs=200)  # without it the cove belongs to the river


def test_only_wide_tidal_water_that_goes_on_is_open():
    assert comes_out(lambda x, y: coast(x, y, river=700.0)) is None  # the river is too narrow, and the cove too short
    assert comes_out(lambda x, y: coast(x, y, bank=False, river=700.0), down_to((0, -15350), (30000, -15350))) is None
    assert comes_out(lambda x, y: coast(x, y, water=5.0)) is None  # a lake that stands higher than the tide
    assert comes_out(lambda x, y: np.where((x > 3000) & (abs(y + 17000) < 1900), rough(x, y), coast(x, y))) is None  # past the first half mile a marsh
    harbor = down_to((0, -17000), (2500, -17000))  # half a mile of it, and then the coast
    assert comes_out(coast, harbor) is None and comes_out(coast, harbor, in_reach=True)["river_mile"] == comes_out(coast)["river_mile"]
    assert comes_out(coast, down_to((0, -10500))) is None  # the mapped line ends before the river
    assert comes_out(coast, tidal_from_mile=5.0)["river_mile"] == comes_out(coast)["river_mile"]  # the map calls only the middle of the river tidal


def test_water_that_the_lidar_saw_at_high_tide_is_flat_and_a_marsh_is_not():
    seen = comes_out(lambda x, y: coast(x, y, water=2.4))
    assert seen["river_mile"] == pytest.approx(comes_out(coast)["river_mile"], abs=0.03) and seen["widths"][5][1] == pytest.approx(3900.0, abs=100.0)
    assert comes_out(lambda x, y: np.where(coast(x, y) < 0, rough(x, y), coast(x, y))) is None
    unknown = comes_out(lambda x, y: np.where(y < -16000, np.nan, coast(x, y)))  # no lidar over the middle of the river
    assert unknown["river_mile"] == comes_out(coast)["river_mile"]


def test_open_tidal_water_has_the_name_of_the_river_that_the_stream_runs_into():
    big = lambda mile, name, receives=True, sqmi=9000.0: {"river_mile": mile, "name": name, "receiving_river": receives, "drainage_area_sqmi": sqmi}  # noqa: E731
    whose = lambda mile, wide, *streams: tides.whose({"river_mile": mile, "widths": [[mile + 0.1, wide]]}, list(streams))  # noqa: E731
    assert whose(3.4, 6800.0, big(1.0, "Mill River"), big(2.0, "Fishkill", False), big(5.4, "Hudson River")) == "Hudson River"  # on the map they meet in the middle of the Hudson
    assert whose(3.5, 6800.0, big(6.9, "Potomac River")) == "Potomac River" and whose(0.4, 900.0, big(6.3, "Potomac River")) == ""  # the second is an inlet of its own
    assert whose(1.36, 6840.0, big(1.97, "Unnamed tributary", sqmi=4.0), big(1.97, "Hudson River")) == "Hudson River"  # a dam in Westchester County: another stream comes in on that way
    assert whose(1.0, 1200.0, big(1.1, "Anacostia River", sqmi=170.0), big(3.9, "Potomac River")) == "Anacostia River"  # as wide as the Anacostia and not as the Potomac
    assert whose(9.0, 1000.0, big(0.7, "Rappahannock River")) == "Rappahannock River" and whose(9.0, 1000.0, big(0.7, "Unnamed tributary")) == whose(3.0, 5000.0) == ""


def test_the_model_ends_in_the_first_open_water_with_room_for_the_flood():
    sections = [{"river_mile": m, "breach_cfs": q, "q_cfs": 2 * q} for m, q in ((0.2, 50000), (0.45, 48000), (3.0, 36000), (3.5, 28000), (4.0, 18000), (4.5, 9000))]
    assert with_room([[3.5, 6800.0], [3.75, 8000.0]], sections) == (3.5, 6800.0, 28000.0)
    assert with_room([[3.5, 1000.0], [3.75, 1200.0], [4.2, 1500.0]], sections) == (4.5, 1500.0, pytest.approx(14400.0))  # down to the next section
    assert with_room([[3.5, 1000.0], [4.0, 1200.0]], sections) is None is with_room([], sections) and with_room([[4.9, 9000.0]], sections) is None and with_room([[3.5, 9000.0]], []) is None
    assert with_room([[0.1, 9000.0]], sections)[0] == 0.45  # a dam on the shore: two sections are the least
    also = [{**x, "cascade_cfs": 50000} for x in sections]  # another dam on the way fails too
    assert with_room([[3.5, 6800.0], [4.2, 6800.0]], also) == (4.5, 6800.0, pytest.approx(64400.0))


@pytest.fixture
def tidal(mouth, dam):  # noqa: F811
    """The test dam's stream comes out into the tidal Hudson at river mile `at`, 30 miles above the sea."""
    def make(at: float = 2.5, wide: float = 60000.0, **ras):
        run = mouth(further=30.0, tidal=1.0)
        ev, miles = run.evidence(), ras_scene.Reach.of(run).length_mi
        ev.add(key="downstream.open_water", value={"river_mile": round(at - 0.1, 2), "at": [LON, LAT], "widths": [[round(at + 0.25 * k, 2), wide] for k in range(int((miles - at) / 0.25) + 1)], "name": "Hudson River"},
               units="river miles below the dam; ft", source="USGS 3DEP lidar", url="", method="", origin="derived", note=f"the stream comes out into the tidal Hudson River {at - 0.1:g} mi below the dam")
        ev.save()
        run = dam.hms_run(dam())
        if ras:
            session.edit(dam.path, run, "ras", ras)
            run = dam.hms_run(dam())
        return run
    return make


def test_the_list_ends_the_model_where_the_stream_comes_out_into_the_tidal_river(tidal):
    run = tidal()
    end, s = ras_scene.Reach.of(run).river_end, session.sheet(run, "ras")
    miles = s.get("length_mi")
    assert end.wide_ft == 60000.0 and miles == end.mile and 2.45 <= miles < ras_scene.Reach.of(run).length_mi - 0.2 and end.water == "the tidal Hudson River"
    assert "To the tidal Hudson River. The stream comes out into it 2.4 miles below the dam" in s.var("length_mi").why and "large enough to hold it" in s.var("length_mi").why
    assert s.get("outlet") == "level" and "there the tide sets the level, not the stream" in s.var("outlet").why and "larger than that water" not in s.var("outlet").why
    assert s.get("outlet_level_ft") == end.level_ft and "8467150 Bridgeport" in s.var("outlet_level_ft").why and not s.unanswered()
    s = session.sheet(tidal(wide=900.0), "ras")  # too narrow for this flood: the model goes on, and the tide still sets the level at its end
    assert ras_scene.Reach.of(run).river_end.open(miles) and s.get("length_mi") == ras_scene.Reach.of(run).length_mi
    assert s.get("outlet") == "level" and "comes out into open tidal water 2.4 miles below the dam" in s.var("outlet").why and "larger than that water is sure to take in" in s.var("outlet").why
    s = session.sheet(tidal(length_mi=1.5), "ras")  # a shorter model ends in the tidal creek
    assert s.get("outlet") == "slope" and "Better model the river down to the tidal Hudson River, " in s.var("outlet").why and "High tide stands at" in s.var("outlet").why


def test_a_section_stands_where_the_stream_comes_out():
    dem = lambda points: [dem_ft(x, y) for x, y in points]  # noqa: E731
    miles = [[x["river_mile"] for x in DS.screening_flood(dem, [[LON, LAT], [LON, LAT - 0.05]], LON, LAT, 50_000.0, reach_mi=3.0, volume_acft=3000, also=m)["sections"]] for m in (None, 1.0, 1.33, 0.25, 9.0)]
    assert miles[0] == miles[3] == miles[4] and 1.0 in miles[1] and 0.95 not in miles[1] and len(miles[1]) == len(miles[0]) and 1.33 in miles[2] and len(miles[2]) == len(miles[0]) + 1


def test_the_gate_holds_the_flood_against_the_tidal_water():
    def ends(cfs, end=None, **meta):
        rep = GateReport(stage="hydraulics")
        one = lambda q, wse=2.0: [{"river_mile": 0.0, "peak_wse_ft": 50.0, "peak_flow_cfs": 9e4}, {"river_mile": 3.5, "peak_wse_ft": wse, "peak_flow_cfs": q}]  # noqa: E731
        _model_end(rep, NS(meta={"run_by": "OpenEAP", **meta}, scenarios={"sdf": one(cfs + 5000.0), "sdf_no_breach": one(5000.0), "sunny_day": one(8000.0)}), 2.0, None, end)
        return rep.checks[0]

    hudson = RiverEnd(3.5, 2.7, 2.04, wide_ft=3000.0, river="Hudson River", open_from=3.4)
    fine, full = ends(28000.0, hudson), ends(41000.0, hudson)
    assert fine.status == Status.PASS and "comes out into the tidal Hudson River. The failure brings at most 28,000 cfs there" in fine.message and "about 30,000 cfs or more" in fine.message
    assert full.status == Status.WARN and "at one level, so a rise does not show" in full.message and "raise Length of river modeled" in full.message
    given = ends(28000.0, None, outlet_level_ft=812.0)  # a lake that the user has named: the level is the same in every flood
    assert given.status == Status.INFO and "holds the water at 812 ft NAVD88" in given.message and "28,000 cfs" in given.message
    assert ends(28000.0).status == Status.PASS


def test_a_piece_of_the_coast_has_no_length_to_the_sea():
    rows = reach((3.0, 1.0, 0, 1), (1.0, 0.0, 1, 1)) + reach((11.0, -9999.0, 0, 0))
    assert river_end(rows, LINE, LON, LAT) == river_end(rows[:2], LINE, LON, LAT) and river_end(rows[2:], LINE, LON, LAT) is None


def test_places_past_the_end_of_the_model_need_no_results():
    place = lambda name, mile: NS(name=name, river_mile=mile, note="")  # noqa: E731
    p = NS(downstream=[place("Mill Rd", 1.0), place("Thruway", 5.8), place("Camp", None)])
    R = NS(structures=[{"structure": "Mill Rd"}, {"structure": "Camp"}], scenarios={"sdf": [{"river_mile": 0.0}, {"river_mile": 3.5}]})
    why = "the stream comes out into the tidal Hudson River, which has room for the flood"

    def said(p, why):
        rep = GateReport(stage="hydraulics")
        _places_covered(rep, p, R, why)
        return {c.id.split(".")[1]: c for c in rep.checks}, words.past_the_model(NS(reports={"hydraulics": rep}))

    got, beside = said(p, why)
    assert got["structures_covered"].status == Status.PASS and "All 2 downstream locations down to the end of the model" in got["structures_covered"].message
    assert got["structures_past_the_end"].status == Status.INFO and f"arrival time: Thruway. The model ends at river mile 3.5, where {why}." in got["structures_past_the_end"].message
    assert beside == {"Thruway": f"further down than the flood was computed: at river mile 3.5 {why}"}
    got, beside = said(p, "")  # the flood goes on past the end of the model
    assert got["structures_past_the_end"].status == Status.WARN and "Thruway. The model ends at river mile 3.5, and the flood goes on past it." in got["structures_past_the_end"].message
    assert beside == {"Thruway": "further down than the flood was computed: at river mile 3.5 the model ends, and the flood goes on past it"} and got["structures_covered"].status == Status.PASS
    assert said(p, "")[0].keys() == got.keys() and "structures_past_the_end" not in (none := said(NS(downstream=p.downstream[:1]), "")[0]) and none["structures_covered"].message == "All 1 downstream locations have results."
    got, _ = said(NS(downstream=[*p.downstream, place("School", 2.0)]), why)
    assert got["structures_covered"].status == Status.WARN and got["structures_covered"].message.endswith("for: School")
    assert words.past_the_model(NS(reports={})) == {}
