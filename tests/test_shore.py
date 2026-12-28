"""Dams near the sea or one of the Great Lakes. The national stream map draws the shore as if it were a river: it leads every river on along the beach, and a dam on a small creek there stands on no river of the map at all."""

import numpy as np
import pytest

from openeap.gates import Status
from openeap.pipeline import Run, _own_stream, stage_research
from openeap.research import own_stream as OS
from openeap.research import sources as S
from openeap.research import tides as TD
from openeap.research import tributaries as TR
from openeap.research.collect import collect
from openeap.research.record_area import PATH
from test_overland import CREEK, KM, MOUTH, STREAMS, Fan, place, stream, way
from test_own_stream import RIVER, SQMI, WIDE, Hills, feet, hills, searched
from test_research import LAT, LON, fake_nid, make_project

SHORE = [stream(901, "", (0, MOUTH), (9_000, MOUTH + 500), into=902, sqkm=0.0, ftype="Coastline", pathlength=-9999.0), stream(902, "", (9_000, MOUTH + 500), (60_000, MOUTH), into=903, sqkm=0.0, ftype="Coastline", pathlength=-9999.0),
         stream(905, "Neighbor Creek", (9_000, 2_000), (9_000, MOUTH + 500), into=902, sqkm=60.0)]
TO_SEA = [{**CREEK, "properties": {**CREEK["properties"], "dnhydroseq": 9010}}, *STREAMS[1:3], *SHORE]
TIDE = {"high_tide_ft": 200.0, "highest_ft": None, "station": "1", "name": "Harbor", "miles": 1.0, "url": "https://tidesandcurrents.noaa.gov", "epoch": ""}


def drawn_on(comid=901) -> list[dict]:
    """The shore a mile south of the dam, and nothing else on the map."""
    return [stream(comid, "", (-20_000, RIVER), (9_000, RIVER), into=902, sqkm=0.0, ftype="Coastline", pathlength=-9999.0), stream(902, "", (9_000, RIVER), (40_000, RIVER), into=903, sqkm=0.0, ftype="Coastline", pathlength=-9999.0),
            stream(905, "Neighbor Creek", (9_000, 1_000), (9_000, RIVER), into=902, sqkm=60.0)]


def look_up(tmp_path, monkeypatch, http, tide=TIDE, **kw):
    fake_nid(monkeypatch)
    monkeypatch.setattr(TD, "high_tide", lambda *a: tide)
    p = make_project(tmp_path, crest_length_ft=520.0, drainage_area_sqmi=1.1, **kw)
    p.reach_mi = 6.0
    run = Run(p, tmp_path / "out")
    collect(p, run.evidence(), http, printer=lambda s: None)
    return p, run, run.evidence()


# ------------------------------------------------------------------ a river that comes to the sea

def test_the_map_leads_a_river_on_along_the_shore():
    http = Fan(streams=TO_SEA)
    assert [f["properties"]["nhdplus_comid"] for f in S.nldi_navigate(http, 123, "DM", "flowlines", 10.0)] == [123, 901, 902]
    river, shore = TR.downstream(http, 123, 10.0)
    assert [[f["properties"]["nhdplus_comid"] for f in x] for x in (river, shore)] == [[123], [901, 902]]
    river, shore = TR.downstream(Fan(), 801, 10.0)
    assert [f["properties"]["nhdplus_comid"] for f in river] == [801, 802, 806] and not shore

    class Silent(Fan):
        def get_json(self, url, params=None):
            if "nhdflowline_network" in url:
                raise ConnectionError("no answer")
            return super().get_json(url, params)

    river, shore = TR.downstream(Silent(streams=TO_SEA), 123, 10.0)  # nobody can tell then. The step for the side streams says that the service is down
    assert len(river) == 3 and not shore


def test_what_runs_into_the_sea_beside_the_river_is_no_side_stream_of_it():
    http = Fan(streams=TO_SEA)
    line = S.flowline_coords(TR.downstream(http, 123, 10.0)[0])
    got = TR.find_side_streams(http, [123], line, LON, LAT)
    assert [t["name"] for t in got["side_streams"]] == ["Hill Brook", "Spring Brook"] and got["shore"]
    assert got["river_end"]["river_mile"] == pytest.approx(MOUTH / 5280, abs=0.01) and got["river_end"]["in_reach"]
    assert not TR.find_side_streams(Fan(), [123], line, LON, LAT)["shore"]  # there it ends on dry land
    assert way(Fan(streams=TO_SEA)) is None and way(Fan()) is not None  # and only from there does a flood go on over land


@pytest.mark.parametrize("lakes", [False, True])
def test_the_river_ends_in_the_sea_where_the_map_marks_no_tide(tmp_path, monkeypatch, lakes):
    """42 of the 376 rivers that come to the sea within 15 miles of a dam that needs a plan have no mark for the tide on their last piece."""
    monkeypatch.setattr(TD, "GREAT_LAKES", (TD.Lake("Lake Test", (LON - 1, LAT - 1, LON + 1, LAT + 1), 226.0, 230.0),) if lakes else ())
    p, run, ev = look_up(tmp_path, monkeypatch, Fan(streams=TO_SEA))
    end, (f,) = ev.first("downstream.river_end"), ev.get("downstream.river_end")
    assert end["in_reach"] and end["river_mile"] == pytest.approx(MOUTH / 5280, abs=0.02) and not ev.get("downstream.overland")
    if lakes:
        assert end["tidal_from_mile"] is None and ev.first("downstream.lake_level_navd88_ft") == 230.0 and "runs into one of the Great Lakes" in f.note and not ev.get("downstream.high_tide_navd88_ft")
    else:
        assert end["tidal_from_mile"] == end["river_mile"] and ev.first("downstream.high_tide_navd88_ft") == 200.0 and "reaches the sea" in f.note
    assert "down to the shore" in ev.get("watershed.downstream_flowline")[-1].method


def test_dams_and_gages_along_the_shore_are_not_below_the_dam(tmp_path, monkeypatch):
    class Listed(Fan):
        def get_json(self, url, params=None):
            if url.endswith(("/comid/123/navigation/DM/ref_dams", "/comid/123/navigation/DM/nwissite")):
                return {"features": [{"properties": {"name": n, "identifier": n}, "geometry": {"type": "Point", "coordinates": place(*at)}} for n, at in (("Mill", (100, 4_000)), ("Harbor", (30_000, MOUTH)))]}
            return super().get_json(url, params)

    _, _, ev = look_up(tmp_path, monkeypatch, Listed(streams=TO_SEA))
    assert [x["name"] for x in ev.first("watershed.downstream_dams")] == ["Mill"] == [x["name"] for x in ev.first("watershed.downstream_gages")]


# ------------------------------------------------------------------ a dam on a creek that the map does not have, and nothing else before the shore

def test_the_dams_own_creek_ends_at_the_shore():
    http = Hills(streams=drawn_on(), at=901, basin_sqmi=3_485.0)  # what the map takes for its watershed is all that comes to that shore
    dr, to = OS.around(http, LON, LAT, 1.1, "MD")
    dam = OS.find(http, dr, to, LON, LAT, 520.0, 50.0, 1.1, "MD", None)
    got = OS.look(http, dr, to, LON, LAT, dam, 520.0, 50.0, 1.1, TR.downstream(http, 901, 6 * KM)[1], 3_485.0, 6.0, True)
    line = feet(got.line)
    assert got.off_map and got.shore and got.comid == 901 and not got.comids and got.mile == pytest.approx(RIVER / 5280, abs=0.05) and got.sqmi == pytest.approx(SQMI, rel=0.04)
    assert line[-1] == pytest.approx([0, RIVER], abs=150) and np.abs(line[:, 0]).max() < 700  # and not on along the beach
    x = OS.as_fact(http, got)["into"]
    assert x["into"] == "shore" and OS.comes_to(x) == f"reaches the shore {x['to_mile']:g} mi below the dam" and "It reaches the shore 0.9 miles below the dam, and the study ends there." in _own_stream(OS.as_fact(http, got), None)
    beside = searched(Hills())  # the same dam with a mapped river there
    assert not beside.shore and OS.comes_to(OS.as_fact(http, beside)["into"]).startswith("comes to a mapped stream without a name") and "and the flood goes on down that one" in _own_stream(OS.as_fact(Hills(), beside), None)


def test_the_whole_search_at_a_dam_above_the_beach(tmp_path, monkeypatch):
    monkeypatch.setattr(TD, "GREAT_LAKES", ())
    p, run, ev = look_up(tmp_path, monkeypatch, Hills(streams=drawn_on(), at=901, basin_sqmi=3_485.0))
    assert not [m for m in ev.log if "a mistake of OpenEAP" in m], ev.log
    line, end = feet(ev.first("watershed.downstream_flowline")), ev.first("downstream.river_end")
    assert line[-1] == pytest.approx([0, RIVER], abs=150) and end["in_reach"] and end["river_mile"] == end["tidal_from_mile"] == pytest.approx(RIVER / 5280, abs=0.05)
    assert ev.first("downstream.side_streams") == [] and ev.first("downstream.high_tide_navd88_ft") == 200.0 and not ev.get("downstream.overland")
    assert [f.value for f in ev.get(PATH) if f.origin == "derived"] == [pytest.approx(SQMI, rel=0.04)]  # not the 3,485 square miles
    assert ev.first("downstream.reach_end_area_sqmi") == pytest.approx(SQMI, rel=0.04) and ev.first("downstream.locations")
    assert ev.first("watershed.downstream_dams") == [] and ev.first("watershed.upstream_dams") == [] and ev.first("watershed.downstream_gages") == []
    g = {c.id: c for c in stage_research(run).checks}["research.own_stream"]
    assert g.status == Status.SIGNOFF and "reaches the shore 0.9 miles below the dam" in g.message
    assert "the shore of the national map" in ev.get(OS.FACT)[0].method and "It reaches the shore" in ev.get(OS.FACT)[0].note and "runs there, by the lidar" in ev.get("watershed.downstream_flowline")[-1].method


def test_without_a_creek_in_the_lidar_there_is_no_way_for_the_flood(tmp_path, monkeypatch):
    """Better none than one along the beach."""
    monkeypatch.setattr(OS, "look", lambda *a: None)
    p, run, ev = look_up(tmp_path, monkeypatch, Hills(streams=drawn_on(), at=901, basin_sqmi=3_485.0))
    assert not ev.get("watershed.downstream_flowline") and not ev.get("downstream.locations") and not ev.get("downstream.river_end")
    assert not [f for f in ev.get(PATH) if f.origin == "derived"]
    gaps = {c.id: c for c in stage_research(run).checks}["research.gaps"].message
    assert "drains straight to the shore, so nobody knows yet which way a flood takes. Look on the satellite map whether the point is right" in gaps and "a mistake of OpenEAP" not in " ".join(ev.log)


def test_a_large_stream_on_record_is_not_looked_for_in_the_lidar(tmp_path, monkeypatch):
    fake_nid(monkeypatch)
    p = make_project(tmp_path, crest_length_ft=520.0, drainage_area_sqmi=159.0, max_storage_acft=90_000.0)
    run = Run(p, tmp_path / "out")
    collect(p, run.evidence(), Hills(streams=drawn_on(), at=901, basin_sqmi=3_485.0), printer=lambda s: None)
    ev = run.evidence()
    assert not ev.get("watershed.downstream_flowline") and "so large a stream as the one on record (159 sq mi) is on the map, and not at the dam's point" in " ".join(ev.log)


# ------------------------------------------------------------------ a creek that comes to the next mapped stream far away

def test_the_ground_is_looked_at_as_far_as_the_next_mapped_stream(tmp_path, monkeypatch):
    """Two miles away: beyond the ground that a watershed of a square mile takes. 147 of 3,407 dams that need a plan from New York to California stand nearly a mile or more from every mapped stream."""
    beyond = 12_000.0

    def ground(x, s):
        """The creek of hills, with a river 7,000 ft further down."""
        across = np.mod(x + WIDE / 2, WIDE) - WIDE / 2
        valley = 470.0 - 0.02 * (s + 6_000) + 0.25 * np.maximum(np.abs(across) - 60.0, 0.0) + 0.06 * np.abs(across - 9.0)
        return np.where(s < 200, hills(x, s) + 100, np.where(s < beyond - 100, valley, 100.0 - 0.001 * x + 0.05 * np.maximum(s - beyond - 200, 0)))

    http = Hills(ground, [stream(801, "Long River", (-20_000, beyond), (9_000, beyond), into=802, sqkm=90.0), stream(802, "Long River", (9_000, beyond), (40_000, beyond), into=900, sqkm=120.0)])
    assert not searched(http).line and searched(http, wider=1.6).line  # 1.8 miles of ground, and 2.9
    p, run, ev = look_up(tmp_path, monkeypatch, http)
    assert ev.first(OS.FACT)["into"]["to_mile"] == pytest.approx(beyond / 5280, abs=0.06) and feet(ev.first("watershed.downstream_flowline"))[-1] == pytest.approx([40_000, beyond], abs=60)
    monkeypatch.setattr(OS, "WIDER", (1.0,))
    (tmp_path / "b").mkdir()
    p, run, ev = look_up(tmp_path / "b", monkeypatch, http)
    assert not ev.get(OS.FACT) and "but not where it comes to a mapped one" in " ".join(ev.log)
