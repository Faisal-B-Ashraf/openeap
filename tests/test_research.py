"""Research stage: terrain analysis, official-source collection (fake HTTP), the research gate,
the research agent's provenance rules (fake client), FEMA validation and apply-research."""

import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import yaml
from click.testing import CliRunner

from openeap import net
from openeap.cli import main
from openeap.gates import Status
from openeap.hec import ground, ras_scene
from openeap.pipeline import Run, stage_intake, stage_research
import openeap.project as P
from openeap.project import DownstreamStructure, Project
from openeap.research import flow_length, reservoir
from openeap.research import sources as S
from openeap.research import tides
from openeap.research.agent import ResearchAgent
from openeap.research.collect import collect, derive_proposals
from openeap.research.evidence import EvidenceLog
from openeap.research.terrain import analyze_crest, foot, like_the_dam

LON, LAT = -77.0, 39.0
M_LON = 111_320 * math.cos(math.radians(LAT))


def local_ft(lon, lat):
    return (lon - LON) * M_LON / 0.3048, (lat - LAT) * 111_320 / 0.3048


def dem_ft(lon, lat):
    """Valley draining south. Dam crest (elev 350) along y = 0 between |x| < 250 ft with a 2 ft low spot
    at x = +60; reservoir flat at 330 upstream (y > 60) for 3,000 ft; streambed 300 downstream; valley walls rise. Takes one place or many at once."""
    x, y = local_ft(np.asarray(lon), np.asarray(lat))
    crest = np.where((x >= 40) & (x <= 80), 348.0, 350.0)
    along = np.select([np.abs(y) <= 30, y > 60, y > 30, y < -60], [crest, np.maximum(330.0, 330 + 0.02 * (y - 3000)), 330 + (60 - y) / 30 * 20, 300.0 - 0.002 * y], 300 + (y + 60) / 30 * 50)
    return np.maximum(along, 300 + 0.25 * np.maximum(np.abs(x) - 150, 0))


def sampler(points):
    return [dem_ft(x, y) for x, y in points]


def dem_tif(x0, y0, x1, y1, w, h, epsg, dem=dem_ft) -> bytes:
    """The valley over a box on a map projection, as the USGS service sends it."""
    from pyproj import Transformer
    from rasterio.io import MemoryFile
    from rasterio.transform import from_bounds

    dx, dy = (x1 - x0) / w, (y1 - y0) / h
    X, Y = np.meshgrid(x0 + dx * (np.arange(w) + 0.5), y1 - dy * (np.arange(h) + 0.5))
    z = dem(*Transformer.from_crs(epsg, 4326, always_xy=True).transform(X.ravel(), Y.ravel())).reshape(h, w) * 0.3048
    with MemoryFile() as m:
        with m.open(driver="GTiff", height=h, width=w, count=1, dtype="float32", crs=f"EPSG:{epsg}", transform=from_bounds(x0, y0, x1, y1, w, h)) as f:
            f.write(z.astype("float32"), 1)
        return m.read()


def test_a_hole_in_the_elevation_data_is_no_pool():
    """At a dam in Pennsylvania the national data has zeros in the middle of the reservoir, and the normal pool came out 1,867 ft below the streambed."""
    def holed(points):
        out = []
        for x, y in points:
            up = (y - LAT) * 111320 / 0.3048
            out.append(0.0 if 260 < up < 480 else 0.4 * dem_ft(x, y) if 220 < up <= 260 else dem_ft(x, y))
        return out

    ca = analyze_crest(holed, LON, LAT, (0.0, -1.0), crest_length_ft=400)
    assert ca.resolved and ca.crest_elev_ft == pytest.approx(350, abs=0.5) and ca.toe_elev_ft == pytest.approx(300, abs=1.5)
    assert ca.water_surface_ft is None or ca.water_surface_ft == pytest.approx(330, abs=0.2)


def test_crest_analysis_on_synthetic_dam():
    ca = analyze_crest(sampler, LON, LAT, (0.0, -1.0), crest_length_ft=400)
    assert ca.resolved, ca.problems
    assert ca.crest_elev_ft == pytest.approx(350, abs=0.5)
    assert ca.toe_elev_ft == pytest.approx(300, abs=1.5)
    assert ca.water_surface_ft == pytest.approx(330, abs=0.2)
    assert ca.crest_low_ft == pytest.approx(348, abs=0.2)
    assert 30 <= abs(ca.crest_low_offset_ft) <= 90


def test_a_bank_much_higher_or_lower_than_the_dam_on_record_is_something_else():
    """Where no line of the dam is clear, the profile at the inventory's point showed a hill 59 ft high for a dam of 23 ft (PA00560), and a road of 6 ft for one of 46 (SC02778)."""
    ca = analyze_crest(sampler, LON, LAT, (0.0, -1.0), 400.0)
    assert ca.resolved and ca.crest_above_toe_ft == pytest.approx(50, abs=1)
    assert all(like_the_dam(ca, x) is ca for x in (None, 0.0, 30.0, 50.0, 140.0))
    for high in (20.0, 180.0):
        no = like_the_dam(ca, high)
        assert not no.resolved and f"the dam is {high:.0f} ft high" in no.problems[0]


@pytest.mark.parametrize("falls, pit, berm, lowest", [(0.0, 0.0, 0.0, 50), (0.1, 0.0, 0.0, 83), (0.0, 14.0, 0.0, 64), (0.1, 0.0, 25.0, 80)])
def test_the_foot_of_the_dam_is_not_the_lowest_ground_further_down(falls, pit, berm, lowest):
    """At a dam in Colorado (CO01020) the creek falls steeply. The lowest ground within 600 ft lies 121 ft under the crest of a dam of 78 ft, and OpenEAP said that the dam has to be at least that high."""
    def ground(points):
        d = -np.array([local_ft(x, y)[1] for x, y in points])  # down the valley from a crest 20 ft wide at 350 ft, over a face of 1 to 3 with a level step halfway
        face = 350.0 - np.interp(d - 10.0, [0.0, 75.0, 75.0 + berm, 150.0 + berm], [0.0, 25.0, 25.0, 50.0])
        z = np.where(d > 160.0 + berm, 300.0 - falls * (d - 160.0 - berm), face) - np.where((d > 280) & (d < 330), pit, 0.0)
        return list(np.where(d < -10.0, np.maximum(350.0 + (d + 10.0) / 3.0, 320.0), z))

    ca = analyze_crest(ground, LON, LAT, (0.0, -1.0), 400.0, step_ft=12.5, near_ft=75.0)
    assert ca.resolved and ca.crest_above_toe_ft == pytest.approx(lowest, abs=1.5)
    high, down = foot(ca, 50.0)
    assert high == pytest.approx(51, abs=1.5) and down == pytest.approx(150 + berm, abs=20) and foot(ca, None) is not None


def test_a_hillside_has_no_foot_of_a_dam():
    ca = analyze_crest(lambda points: [350.0 - 0.08 * abs(local_ft(x, y)[1]) for x, y in points], LON, LAT, (0.0, -1.0), 400.0, step_ft=12.5, near_ft=75.0)
    assert ca.crest_above_toe_ft == pytest.approx(40, abs=1) and foot(ca, 40.0) is None


@pytest.mark.parametrize("above_foot, status, says", [
    (52.0, Status.PASS, "The ground goes on falling below the dam, whose foot lies 52.0 ft under the crest"), (70.0, Status.WARN, "70.0 ft above the foot of the dam, more than the project's 50 ft dam height. The height must be at least that"),
    (None, Status.WARN, "84.0 ft above the lowest surface within 600 ft downstream, more than the project's 50 ft dam height. Either the dam is higher than that, or the stream falls steeply right below it")])
def test_the_height_on_record_is_held_against_the_foot_of_the_dam(researched, above_foot, status, says):
    run, ev = researched
    assert ev.first("dam.crest_above_foot_ft") == pytest.approx(50, abs=1.5)
    ev.facts = [f for f in ev.facts if f.key not in ("dam.crest_above_toe_ft", "dam.crest_above_foot_ft")]
    for key, value in (("dam.crest_above_toe_ft", 84.0), ("dam.crest_above_foot_ft", above_foot)):
        if value is not None:
            ev.add(key=key, value=value, units="ft", source="USGS 3DEP lidar (bare earth)", url="https://elevation.nationalmap.gov", origin="derived")
    run.cache["evidence"] = ev
    c = {c.id: c for c in stage_research(run).checks}["research.height_lower_bound"]
    assert c.status is status and says in c.message, c.message


def test_crest_analysis_rejects_a_hillside_and_flags_tailwater():
    """NID point off the dam: the profile only rises. Lidar must say it did not find the dam."""
    def hill(points):
        return [400 + 0.06 * local_ft(x, y)[1] for x, y in points]
    ca = analyze_crest(hill, LON, LAT, (0.0, -1.0), crest_length_ft=400)
    assert not ca.resolved and "slope" in " ".join(ca.problems)

    def with_tailwater(points):  # 8 ft of water below the dam: lidar returns a flat 308 surface, not the 300 bed
        return [max(v, 308.0) if local_ft(x, y)[1] < -60 else v for v, (x, y) in zip(sampler(points), points)]
    ca = analyze_crest(with_tailwater, LON, LAT, (0.0, -1.0), crest_length_ft=400)
    assert ca.resolved and ca.toe_is_water
    assert ca.crest_above_toe_ft == pytest.approx(42, abs=0.5)  # a lower bound on the 50 ft dam


class FakeHttp(S.Http):
    def __init__(self, dem=dem_ft):
        super().__init__()
        self.dem = dem
        self.flow = [[LON, LAT + 0.001], [LON, LAT - 0.005], [LON, LAT - 0.02], [LON, LAT - 0.04]]

    def get_json(self, url, params=None):
        self.seen.append(url)
        if url.endswith("/comid/position"):
            return {"features": [{"properties": {"identifier": "123"}, "geometry": {"type": "LineString", "coordinates": self.flow[:2]}}]}
        if "/navigation/DM/flowlines" in url:  # two NHDPlus flowlines; a large river joins at the second
            return {"features": [{"properties": {"nhdplus_comid": 123}, "geometry": {"type": "LineString", "coordinates": self.flow[:3]}},
                                 {"properties": {"nhdplus_comid": 124}, "geometry": {"type": "LineString", "coordinates": self.flow[2:]}}]}
        if url.startswith("https://api.water.usgs.gov/fabric/pygeoapi/collections/nhdflowline_network/items"):
            if "bbox" in params:  # what lies around a place: the creek alone
                return {"features": [{**f, "geometry": g["geometry"]} for f, g in zip(self.nhd("comid IN (123,124)"), self.get_json("/navigation/DM/flowlines")["features"])] if params["offset"] == 0 else []}
            assert params["filter-lang"] == "cql-text" and params["f"] == "json"
            return {"features": self.nhd(params["filter"]) if params["offset"] == 0 else []}
        if "/navigation/DM/ref_dams" in url:
            return {"features": [
                {"properties": {"name": "Test Dam", "identifier": "1"}, "geometry": {"type": "Point", "coordinates": [LON, LAT]}},
                {"properties": {"name": "Lower Dam", "identifier": "2", "uri": "u"}, "geometry": {"type": "Point", "coordinates": [LON, LAT - 0.03]}}]}
        if "/navigation/UM/flowlines" in url:
            return {"features": [{"properties": {"nhdplus_comid": 123}, "geometry": {"type": "LineString", "coordinates": [[LON, LAT + 0.001], [LON, LAT]]}},
                                 {"properties": {"nhdplus_comid": 122}, "geometry": {"type": "LineString", "coordinates": [[LON, LAT + 0.03], [LON, LAT + 0.001]]}}]}
        if "/navigation/UM/ref_dams" in url:
            return {"features": [{"properties": {"name": "Upper Dam", "identifier": "3"}, "geometry": {"type": "Point", "coordinates": [LON, LAT + 0.05]}}]}
        if "/nwissite" in url:
            return {"features": [{"properties": {"identifier": "USGS-1", "name": "Gage"}}]}
        if url.endswith("/basin"):
            d = 0.0323  # square about 2.23 mi on a side, ~5.0 sq mi
            return {"features": [{"geometry": {"type": "Polygon", "coordinates": [[[LON, LAT], [LON + d / math.cos(math.radians(LAT)), LAT], [LON + d / math.cos(math.radians(LAT)), LAT + d], [LON, LAT + d], [LON, LAT]]]}}]}
        if "/NFHL/MapServer/0/" in url:
            return {"features": [{"attributes": {"STUDY_ID": "99999C"}}]}
        if "/NFHL/MapServer/3/" in url:
            return {"features": [{"attributes": {"FIRM_PAN": "99999C0100D", "EFF_DATE": 1159488000000}}]}
        if "/NFHL/MapServer/14/" in url:
            return {"features": [
                {"attributes": {"XS_LTR": "B", "WTR_NM": "TEST CREEK", "WSEL_REG": 312.0, "V_DATUM": "NAVD88", "STREAM_STN": 5000},
                 "geometry": {"paths": [[[LON - 0.001, LAT - 0.02], [LON, LAT - 0.02], [LON + 0.001, LAT - 0.02]]]}},
                {"attributes": {"XS_LTR": "A", "WTR_NM": "TEST CREEK", "WSEL_REG": 305.0, "V_DATUM": "NAVD88", "STREAM_STN": 1000},
                 "geometry": {"paths": [[[LON - 0.001, LAT - 0.04], [LON, LAT - 0.04], [LON + 0.001, LAT - 0.04]]]}}]}
        if "/NFHL/MapServer/28/" in url:
            return {"features": [{"attributes": {"FLD_ZONE": "AE", "ZONE_SUBTY": None}}]}
        if url.startswith("https://services2.arcgis.com/FiaPA4ga0iQKduv3/"):  # FEMA USA Structures, every chunk
            fs = [self.building(*b) for b in self.buildings]
            for f in fs if params["returnGeometry"] == "true" else []:  # the footprint, about 40 ft square
                x, y, d = f["attributes"]["LONGITUDE"], f["attributes"]["LATITUDE"], 0.00006
                f["geometry"] = {"rings": [[[x - d, y - d], [x - d, y + d], [x + d, y + d], [x + d, y - d], [x - d, y - d]]]}
            return {"features": fs}
        if url.startswith("https://tigerweb.geo.census.gov/"):  # the road network around the flood
            assert params["geometryType"] == "esriGeometryEnvelope"
            west = {"attributes": {"NAME": "Ridge Rd", "MTFCC": "S1400"},  # from Mill Rd's west end out of the area
                    "geometry": {"paths": [[[LON - 0.01, LAT - 0.01], [LON - 0.1, LAT - 0.01]]]}}
            return {"features": self.tiger(url) + ([west] if "/8/" in url else [])}
        if url.startswith("https://carto.nationalmap.gov/arcgis/rest/services/structures/MapServer/58/"):
            return {"features": [{"attributes": {"objectid": 1, "permanent_identifier": "s1", "name": "Valley Elementary",
                                                 "fcode": 73003, "address": "1 School Rd", "city": "Testville"},
                                  "geometry": {"x": LON + 0.0003, "y": LAT - 0.025}}]}
        if url.startswith("https://carto.nationalmap.gov/arcgis/rest/services/structures/MapServer/49/"):
            return {"features": [{"attributes": {"objectid": 2, "permanent_identifier": "h1", "name": "Hilltop Hospital",
                                                 "fcode": 80012}, "geometry": {"x": LON + 0.012, "y": LAT - 0.025}}]}
        if url.startswith("https://carto.nationalmap.gov/arcgis/rest/services/structures/MapServer/"):
            return {"features": []}
        if url.startswith("https://services.arcgis.com/xOi1kZaI0eWDREZv/"):  # National Bridge Inventory
            return {"features": [
                {"attributes": {"STRUCTURE_NUMBER_008": "B1", "FACILITY_CARRIED_007": "MILL RD", "FEATURES_DESC_006A": "TEST CREEK",
                                "YEAR_BUILT_027": 1931, "ADT_029": 4200, "SERVICE_UND_042B": "5"},
                 "geometry": {"x": LON + 0.0001, "y": LAT - 0.01}},
                {"attributes": {"STRUCTURE_NUMBER_008": "B2", "FACILITY_CARRIED_007": "CREEK LN", "FEATURES_DESC_006A": "TEST CREEK",
                                "YEAR_BUILT_027": 1960, "ADT_029": 300, "SERVICE_UND_042B": "5"},
                 "geometry": {"x": LON, "y": LAT - 0.02}},
                {"attributes": {"STRUCTURE_NUMBER_008": "B3", "FACILITY_CARRIED_007": "I-99", "FEATURES_DESC_006A": "MILL RD",
                                "SERVICE_UND_042B": "1"}, "geometry": {"x": LON, "y": LAT - 0.035}},
                # over the side stream, 560 ft from the Mill Rd crossing: neither its bridge nor a row of its own
                {"attributes": {"STRUCTURE_NUMBER_008": "B4", "FACILITY_CARRIED_007": "BROOK RD", "FEATURES_DESC_006A": "MILL BROOK",
                                "YEAR_BUILT_027": 1950, "SERVICE_UND_042B": "5"}, "geometry": {"x": LON + 0.002, "y": LAT - 0.0103}},
                # on the flow line but over a side stream that NHDPlus folds into the mainstem here
                {"attributes": {"STRUCTURE_NUMBER_008": "B5", "FACILITY_CARRIED_007": "OLD MILL WAY", "FEATURES_DESC_006A": "MILL BROOK",
                                "SERVICE_UND_042B": "5"}, "geometry": {"x": LON, "y": LAT - 0.033}}]}
        raise AssertionError(url)

    # FEMA USA Structures: (id, east offset deg, lat, occupancy, people). Two on the valley floor, one high on the
    # valley wall, one beyond the corridor
    buildings = [(1, 0.0004, LAT - 0.012, "Residential", 3), (2, -0.0004, LAT - 0.013, "Commercial", 9),
                 (3, 0.008, LAT - 0.0103, "Residential", 2), (4, 0.02, LAT - 0.012, "Residential", 2)]

    @staticmethod
    def building(oid, east, lat, occ, pop):
        return {"attributes": {"OBJECTID": oid, "BUILD_ID": oid, "OCC_CLS": occ, "PRIM_OCC": None, "PROP_ADDR": None,
                               "PROP_CITY": None, "LATITUDE": lat, "LONGITUDE": LON + east, "L_ADJ_ELEV": None,
                               "POP_MEDIAN": pop}}

    def tiger(self, url):
        """Census TIGERweb: a local road and a driveway crossing the creek, and a railroad."""
        def line(name, mtfcc, lat, half=0.01):
            return {"attributes": {"NAME": name, "MTFCC": mtfcc},
                    "geometry": {"paths": [[[LON - half, lat], [LON + half, lat]]]}}
        layer = int(url.split("/MapServer/")[1].split("/")[0])
        return {6: [line("State Hwy 9", "S1200", LAT - 0.01, 0.002)],  # a piece of the same road under its route name
                8: [line("Mill Rd", "S1400", LAT - 0.01), line("", "S1740", LAT - 0.015),
                    line("Dam Rd", "S1400", LAT - 0.0012)],  # along the toe of the dam
                9: [line("Test Railway", "R1011", LAT - 0.03), line("", "R1011", LAT - 0.03)]}.get(layer, [])

    @staticmethod
    def nhd(cql):
        """NHDPlus flowlines from the USGS Geospatial Fabric service: the mainstem, then the flowlines draining into it."""
        def line(comid, name, sqkm, dn, mouth_lat, east=0.02, **kw):
            return {"type": "Feature", "properties": {"COMID": comid, "GNIS_NAME": name, "TotDASqKm": sqkm, "DnHydroseq": dn,
                                                      "Hydroseq": comid * 10, "Divergence": 0, **kw},
                    "geometry": {"type": "LineString", "coordinates": [[LON + east, mouth_lat], [LON + 0.0003, mouth_lat]]}}
        if cql.startswith("comid IN"):
            assert cql == "comid IN (123,124)", cql
            return [{"properties": {"comid": 123, "hydroseq": 1000, "dnhydroseq": 999, "totdasqkm": 30.0, "gnis_name": "Test Creek"}},
                    {"properties": {"comid": 124, "hydroseq": 999, "dnhydroseq": 998, "totdasqkm": 1300.0, "gnis_name": "Big River"}}]
        if cql.startswith("hydroseq IN"):  # what the last piece runs into: nothing on the map, and so no shore
            return []
        assert cql == "dnhydroseq IN (1000,999)", cql
        return [line(456, "Mill Brook", 5.18, 1000, LAT - 0.015, QE_MA=3.2),  # 2.0 sq mi, joins about 1 mi below the dam
                line(457, "Upper Inlet", 3.0, 1000, LAT + 0.0008),  # joins above the dam: a reservoir inflow, not listed
                line(458, None, 0.1, 1000, LAT - 0.018),  # 0.04 sq mi: listed, too small to model
                line(460, "Middle Creek", 155.4, 999, LAT - 0.025),  # 60 sq mi: larger than the creek, small enough to model
                line(459, "Big River", 1250.0, 999, LAT - 0.03, QE_MA=900.0)]  # larger than the creek: receiving river

    def post_json(self, url, data):
        if url.startswith("https://tigerweb.geo.census.gov/"):
            assert data["geometryType"] == "esriGeometryPolyline"
            return {"features": self.tiger(url)}
        pts = json.loads(data["geometry"])["points"]
        return {"samples": [{"locationId": i, "value": self.dem(x, y) * 0.3048} for i, (x, y) in enumerate(pts)]}

    def get_bytes(self, url, params=None):
        """USGS 3DEP: the valley as a picture, in meters."""
        assert url == ground.URL, url
        self.seen.append(url)
        x0, y0, x1, y1 = (float(v) for v in params["bbox"].split(","))
        w, h = (int(v) for v in params["size"].split(","))
        return dem_tif(x0, y0, x1, y1, w, h, params["bboxSR"], self.dem)

    def get_text(self, url, params=None):
        """MRLC WCS text grid: deciduous forest (41) everywhere, 0.001 degree pixels; NOAA PFDS Atlas 14 table."""
        self.seen.append(url)
        if url.startswith("https://hdsc.nws.noaa.gov/"):
            return (Path(__file__).parents[1] / "examples" / "lake_needwood" / "inputs" / "atlas14_39.114_-77.1295.csv").read_text()
        assert url.startswith("https://www.mrlc.gov/geoserver/ows")
        p = dict(params)
        sub = [v for k, v in params if k == "subset"]
        y0, y1 = map(float, sub[0][4:-1].split(","))
        x0, x1 = map(float, sub[1][5:-1].split(","))
        a, c = 0.001, -0.001
        b, d = -180.0, 90.0
        col0, col1 = round((x0 - b) / a), round((x1 - b) / a)
        row0, row1 = round((y1 - d) / c), round((y0 - d) / c)
        assert p["coverageId"].startswith("mrlc_download__NLCD")
        head = (f"Grid range: GeneralGridEnvelope[{col0}..{col1}, {row0}..{row1}]\nGrid to world: PARAM_MT[\"Affine\", \n"
                f'  PARAMETER["elt_0_0", {a}], \n  PARAMETER["elt_0_2", {b}], \n  PARAMETER["elt_1_1", {c}], \n'
                f'  PARAMETER["elt_1_2", {d}]]\nContents:\nBand 0:\n')
        return head + "\n".join(" ".join(["41"] * (col1 - col0 + 1)) for _ in range(row1 - row0 + 1)) + "\n"

    def post_body(self, url, payload):
        """NRCS Soil Data Access: one map unit everywhere; its main component is B/D (dual group, so D)."""
        self.seen.append(url)
        q = payload["query"]
        if "SDA_Get_Mukey" in q:
            n = q.count("SDA_Get_Mukey")
            return {"Table": [["id", "mukey"]] + [[str(i), "1001"] for i in range(n)]}
        return {"Table": [["mukey", "comppct_r", "hydgrp"], ["1001", "60", "B/D"], ["1001", "30", "C"], ["1001", "10", None]]}


def make_project(tmp_path, **dam):
    d = dict(nid_id="XX00001", name="Test Dam", latitude=LAT, longitude=LON, river="Test Creek", year_completed=1960,
             hazard_class="High", height_ft=50, crest_length_ft=400, normal_storage_acft=310, max_storage_acft=3000,
             surface_area_acres=50, drainage_area_sqmi=5.0, normal_pool_elev_ft=30.0)
    d.update(dam)
    data = {"project": {"name": "t"}, "dam": d, "downstream": [{"name": "Town", "latitude": LAT - 0.03, "longitude": LON}]}
    (tmp_path / "project.yaml").write_text(yaml.safe_dump(data))
    return Project.load(tmp_path / "project.yaml")


# the National Inventory of Dams around the test dam: a mill dam the breach would overtop, an upstream lake, a farm pond on
# a side valley inside the watershed, a weir on the creek that NLDI misses, a saddle dike of the test dam, and a dam on
# another stream beside the creek
NID = {
    "XX00001": dict(name="TEST DAM", latitude=LAT, longitude=LON, damHeight=50, nidStorage=3000, drainageArea=5.0, hazardId=4),
    "XX00001S001": dict(name="TEST DAM DIKE", latitude=LAT - 0.004, longitude=LON, damHeight=30, nidStorage=3000),
    "XX00002": dict(name="LOWER MILL DAM", latitude=LAT - 0.0301, longitude=LON + 0.0004, damHeight=30, nidStorage=600,
                    maxStorage=600, normalStorage=400, maxDischarge=2500, damLength=350, surfaceArea=40, primaryDamTypeId=8,
                    hazardId=3, riverName="TEST CREEK", ownerNames="Mill Pond Association"),
    "XX00003": dict(name="UPPER DAM", latitude=LAT + 0.05, longitude=LON, damHeight=35, nidStorage=2500, maxStorage=2500,
                    normalStorage=1800, damLength=600, surfaceArea=120, primaryDamTypeId=9, hazardId=3, riverName="TEST CREEK"),
    "XX00004": dict(name="FARM POND DAM", latitude=LAT + 0.01, longitude=LON + 0.01, damHeight=12, nidStorage=20),
    "XX00005": dict(name="CREEK WEIR", latitude=LAT - 0.02, longitude=LON + 0.0005, damHeight=8, nidStorage=10, riverName="TEST CREEK"),
    "XX00006": dict(name="BROOK DAM", latitude=LAT - 0.015, longitude=LON + 0.0006, damHeight=40, nidStorage=900, riverName="MILL BROOK"),
}


def fake_nid(monkeypatch, records=None):
    from openeap.data import nid

    recs = {i: {"nidId": i, **r} for i, r in (records if records is not None else NID).items()}
    short = ("nidId", "name", "damHeight", "nidStorage", "riverName", "latitude", "longitude")
    monkeypatch.setattr(nid, "fetch_inventory", lambda i, c=None: recs[i])
    monkeypatch.setattr(nid, "query_nearby", lambda lat, lon, radius_mi=10.0: [
        {k: r.get(k) for k in short} for r in recs.values()
        if math.hypot((r["longitude"] - lon) * M_LON, (r["latitude"] - lat) * 111_320) <= radius_mi * 1609.344])


@pytest.fixture
def researched(tmp_path, monkeypatch):
    fake_nid(monkeypatch)
    p = make_project(tmp_path, normal_pool_elev_ft=20.0)
    run = Run(p, tmp_path / "out", offline=True)
    ev = run.evidence()
    collect(p, ev, FakeHttp(), printer=lambda s: None)
    derive_proposals(p, ev)
    ev.save()
    return run, ev


def test_collect_records_cited_facts(researched):
    run, ev = researched
    assert not [m for m in ev.log if "failed" in m], ev.log
    assert all(f.cited for f in ev.facts)
    assert ev.first("dam.crest_elev_navd88_ft") == pytest.approx(350, abs=0.5)
    assert ev.first("project.datum_offset_ft") == pytest.approx(300, abs=1.5)
    assert [x["name"] for x in ev.first("watershed.downstream_dams")] == ["Lower Dam"]
    assert [x["name"] for x in ev.first("watershed.upstream_dams")] == ["Upper Dam"]
    xs = ev.first("fema.lettered_xs")
    assert [x["xs"] for x in xs] == ["B", "A"] and xs[0]["river_mile"] < xs[1]["river_mile"]
    area = [f.value for f in ev.get("dam.drainage_area_sqmi") if f.origin == "derived"][0]
    assert area == pytest.approx(5.0, rel=0.05)
    [far] = ev.get("hydrology.hydraulic_length_ft")  # over the lidar's ground in the basin. The map's own: the NHDPlus channel (0.03 deg) plus its extension north to the basin divide (0.0323 - 0.03 deg)
    assert far.source.startswith("USGS 3DEP lidar") and flow_length.usual(far.value, area)
    assert float(far.note.split("it would be ")[1].split(" ft")[0].replace(",", "")) == pytest.approx((0.03 + 0.0023) * 111_320 / 0.3048, rel=0.02)
    assert ev.first("hydrology.watershed_slope_pct") > 0
    assert ev.first("hydrology.curve_number") == 77.0  # forest on a B/D soil (dual group as D): TR-55 woods, good, D
    assert ev.first("watershed.land_cover_pct") == {"Deciduous forest": 100.0} and ev.first("watershed.soil_group_pct") == {"D": 100.0}
    assert ev.first("dam.lidar_crest_check") == "resolved on the crest that the lidar shows" and ev.collector >= 10
    side = {t["name"]: t for t in ev.first("downstream.side_streams")}
    assert list(side) == ["Mill Brook", "Unnamed tributary", "Middle Creek", "Big River"]  # downstream order; the inlet above the dam is left out
    mill = side["Mill Brook"]
    assert mill["drainage_area_sqmi"] == 2.0 and mill["mean_flow_cfs"] == 3.2 and 0.9 < mill["river_mile"] < 1.1
    assert mill["curve_number"] == 77.0 and mill["hydraulic_length_ft"] > 0 and mill["watershed_slope_pct"] > 0
    assert side["Big River"]["receiving_river"] and "curve_number" not in side["Big River"]  # 482 sq mi: no storm
    assert side["Middle Creek"]["receiving_river"] and side["Middle Creek"]["curve_number"] == 77.0  # 60 sq mi: modeled
    assert side["Middle Creek"]["mainstem_area_above_sqmi"] == pytest.approx(11.58, abs=0.01)
    assert "curve_number" not in side["Unnamed tributary"]
    ids = {p.field for p in ev.proposals}
    assert {"datum_offset_ft", "dam.normal_pool_elev_ft", "downstream_dams_reviewed"} <= ids


@pytest.mark.parametrize("low, tidal, level", [(326.0, 0, 330.0), (340.0, 0, None), (326.0, 1, None)])  # a lake at the level of the river's end; one that stands higher; a river that the tide comes up
def test_the_level_of_a_great_lake_is_looked_up_where_the_river_ends_in_it(tmp_path, monkeypatch, low, tidal, level):
    fake_nid(monkeypatch)
    http, p = FakeHttp(), make_project(tmp_path)
    monkeypatch.setattr(tides, "GREAT_LAKES", (tides.Lake("Lake Test", (LON - 1, LAT - 1, LON + 1, LAT + 1), low, low + 4.0),))
    monkeypatch.setattr(tides, "high_tide", lambda *a: {"high_tide_ft": 3.5, "highest_ft": None, "station": "1", "name": "Harbor", "miles": 1.0, "url": "https://tidesandcurrents.noaa.gov", "epoch": ""})
    rows, last = http.nhd, lambda f: f["properties"]["comid"] == 124
    http.nhd = lambda cql: [{"properties": {**f["properties"], "lengthkm": 2.0, "pathlength": 0.0 if last(f) else 2.0, "terminalfl": int(last(f)), "tidal": tidal * last(f)}} for f in rows(cql)] if cql.startswith("comid IN") else rows(cql)
    ev = Run(p, tmp_path / "out", offline=True).evidence()
    collect(p, ev, http, printer=lambda s: None)
    end, on = ev.first("downstream.river_end"), ev.first("downstream.overland")
    assert not [m for m in ev.log if "failed" in m], ev.log
    if low == 340.0:  # no lake at the river's end: the flood goes on over land, here into low ground
        assert end["river_mile"] == on["holds"]["river_mile"] > on["stretches"][0]["from_mile"] and not ev.get("downstream.lake_level_navd88_ft")[0].note.startswith("Lake Test")
        return
    assert end["in_reach"] and on is None
    assert ev.first("downstream.lake_level_navd88_ft") == level and (ev.first("downstream.high_tide_navd88_ft") is not None) == bool(tidal)
    if level:
        f = ev.get("downstream.lake_level_navd88_ft")[0]
        assert f.cited and f.note.startswith("Lake Test: its low water datum is 326 ft, and the lidar shows 328.")


def test_the_tide_is_looked_up_where_the_stream_comes_out_into_open_tidal_water(tmp_path, monkeypatch):
    fake_nid(monkeypatch)
    asked, p = [], make_project(tmp_path)

    def high_tide(http, lon, lat):
        asked.append([lon, lat])
        return {"high_tide_ft": 290.0, "low_tide_ft": 286.0, "highest_ft": None, "highest_on": "", "station": "1", "name": "Harbor", "miles": 1.0, "url": "https://tidesandcurrents.noaa.gov", "epoch": ""}

    monkeypatch.setattr(tides, "high_tide", high_tide)
    http = FakeHttp(lambda x, y: np.where((np.asarray(y) < LAT - 0.014) & (np.abs(local_ft(np.asarray(x), LAT)[0]) < 3500), 285.0, dem_ft(x, y)))  # the valley opens to a river 7,000 ft wide about a mile below the dam
    rows, last = http.nhd, lambda f: f["properties"]["comid"] == 124
    http.nhd = lambda cql: [{"properties": {**f["properties"], "lengthkm": 2.0, "pathlength": 40.0 if last(f) else 42.0, "terminalfl": 0, "tidal": int(last(f))}} for f in rows(cql)] if cql.startswith("comid IN") else rows(cql)

    def look():
        ev = Run(p, tmp_path / "out", offline=True).evidence()
        collect(p, ev, http, printer=lambda s: None)
        assert not [m for m in ev.log if "failed" in m], ev.log
        ev.save()
        return ev, ev.first("downstream.open_water"), ev.get("downstream.high_tide_navd88_ft")

    ev, got, (tide,) = look()
    assert not ev.first("downstream.river_end")["in_reach"] and got["name"] == "Big River" and got["river_mile"] == pytest.approx(0.97, abs=0.03) and got["widths"][3][1] == pytest.approx(7000, abs=100)
    assert asked[-1] == got["at"] != asked[0] and tide.value == 290.0 and "1 mi from where the stream comes out into open tidal water" in tide.note
    assert ev.get("downstream.open_water")[0].note.startswith(f"the stream comes out into the tidal Big River {got['river_mile']:g} mi below the dam")
    assert got["widths"][0][0] in [x["river_mile"] for x in ev.first("downstream.screening_flood")["sections"]]
    http.dem = dem_ft  # the same again, with another lidar map that shows a narrow valley: what the first look had found goes
    ev, got, (tide,) = look()
    assert got is None and asked[-1] == asked[0] and "1 mi from the end of the river's mapped line" in tide.note


def test_a_side_channel_does_not_bring_the_rivers_water_twice():
    """Below mile 5 of the Savannah River an island splits it; the smaller channel comes back with a drainage area of 7,164 square miles, the river's own."""
    from openeap.research import tributaries as TR

    main = {1: {"totdasqkm": 18510.0}, 2: {"totdasqkm": 18555.0}, 3: {"totdasqkm": 18700.0}}
    above = {2: main[1], 3: main[2]}
    side = [{"comid": 7, "dnhydroseq": 2, "totdasqkm": 18553.0}, {"comid": 8, "dnhydroseq": 2, "totdasqkm": 40.0}, {"comid": 9, "dnhydroseq": 3, "totdasqkm": 120.0}]
    own = TR._own_areas(side, main, above)
    assert own[7] == pytest.approx(5.0 * TR.SQKM_TO_SQMI) and own[8] == pytest.approx(40 * TR.SQKM_TO_SQMI) and own[9] == pytest.approx(120 * TR.SQKM_TO_SQMI)
    assert [t["comid"] for t in TR.modeled([{"comid": 7, "drainage_area_sqmi": 1.9, "side_channel": True}, {"comid": 8, "drainage_area_sqmi": 15.4}])] == [8]


def test_downstream_locations_are_found_in_a_screening_corridor(researched):
    run, ev = researched
    flood = ev.first("downstream.screening_flood")
    secs = flood["sections"]
    # USBR (1982) is the largest regression for a 50 ft dam: 19.1 hw^1.85 (m, m3/s)
    assert flood["q_cfs"] == pytest.approx(19.1 * (50 * 0.3048) ** 1.85 / 0.3048 ** 3, rel=0.01)
    # 300 ft valley floor with 1:4 walls, n 0.08, slope 0.0005: about 47 ft deep and 690 ft wide below the dam
    assert secs[0]["depth_ft"] == pytest.approx(47, abs=1.5) and secs[0]["left_ft"] == pytest.approx(342, abs=10)
    # the 3,000 ac-ft breach hydrograph (42 min base) is routed down the valley: the peak falls by more than half
    rt = flood["routing"]
    assert set(rt) == {"froehlich_1995a", "macdonald_1984", "usbr_1982"} and rt["usbr_1982"]["base_time_min"] == pytest.approx(41.8, abs=0.5)
    qb = [x["breach_cfs"] for x in secs]
    assert all(a > b for a, b in zip(qb, qb[1:])) and qb[-1] < 0.5 * qb[0]
    # each regression's hydrograph is routed and the largest routed peak governs: never below any one of them
    assert qb[-1] == max(r["last_cfs"] for r in rt.values()) and all(x["governed_by"] in rt for x in secs)
    assert flood["base_cfs"] == 0 and flood["sections_dropped"] == []
    # flood day: the side streams' PMF peaks join below their confluences (Big River, 482 sq mi, is not modeled)
    side = {t["name"]: t for t in flood["side_flows"]}
    assert set(side) == {"Mill Brook", "Middle Creek"} and side["Mill Brook"]["river_mile"] == pytest.approx(1.04, abs=0.05)
    for x in secs:  # their hydrographs summed in time: no more than the sum of the peaks, no less than the largest
        joined = [t["peak_cfs"] for t in side.values() if t["river_mile"] <= x["river_mile"]]
        assert (max(joined) - 1 if joined else 0) <= x["side_cfs"] <= sum(joined) + 1
        assert x["q_cfs"] == pytest.approx(x["breach_cfs"] + x["side_cfs"], abs=1)
    above = [x for x in secs if x["river_mile"] < 1.0]  # above the first confluence: the breach alone
    assert all(20 < x["depth_ft"] < 50 and x["bounded"] for x in above), above
    assert all(320 < x["left_ft"] < 420 and x["left_ft"] == x["right_ft"] for x in above)
    assert secs[-1]["left_ft"] > above[-1]["left_ft"] and all(x["bounded"] for x in secs)
    ring = flood["outline"]  # the outline follows the flow line at the edges plus the 200 ft margin
    near = [x for x, y in ring if y > LAT - 0.004]
    assert max(abs(x - LON) for x in near) * M_LON / 0.3048 == pytest.approx(342 + 200, abs=15)
    from shapely.geometry import shape
    poly = shape(flood["polygon"])
    assert poly.is_valid and poly.bounds[3] == pytest.approx(LAT, abs=0.0002)  # drawn from the dam down
    assert secs[0]["river_mile"] == pytest.approx(0.2, abs=0.02) and secs[1]["river_mile"] - secs[0]["river_mile"] == pytest.approx(0.25, abs=0.01)
    locs = {x["name"]: x for x in ev.first("downstream.locations")}
    assert not any(n.startswith(("Mill Rd crossing", "State Hwy 9 crossing")) for n in locs)  # one crossing, both names
    mill = locs["State Hwy 9 / Mill Rd crossing"] if "State Hwy 9 / Mill Rd crossing" in locs else locs["Mill Rd / State Hwy 9 crossing"]
    assert mill["kind"] == "road crossing" and mill["river_mile"] == pytest.approx(0.69, abs=0.03)
    assert next(x for x in ev.first("downstream.road_crossings") if "Mill Rd" in x["name"])["bridges"][0]["number"] == "B1"
    assert not {k for x in locs.values() for k in x} - set(DownstreamStructure.model_fields)  # else the first gate asks for names that OpenEAP itself has written
    assert "NBI bridge B1" in mill["note"] and "built 1931" in mill["note"]
    course = next(x for x in ev.first("downstream.road_crossings") if "Mill Rd" in x["name"])["line"]  # of the longer piece, for finding its bank in the lidar
    assert [(x - LON) * M_LON / 0.3048 for x, _ in (course[0], course[-1])] == pytest.approx([-2000.0, 2000.0], abs=30) and "line" not in mill
    assert locs["CREEK LN bridge"]["kind"] == "road crossing"  # NBI bridge where TIGER has no crossing
    assert locs["Test Railway rail crossing"]["kind"] == "railroad crossing"
    assert not any("I-99" in n for n in locs)  # a bridge over a road, not the creek
    assert "B4" not in mill["note"] and not any(n.startswith(("BROOK RD", "OLD MILL WAY")) for n in locs)  # other streams
    assert "at the dam" in locs["Dam Rd crossing"]["note"] and "crest or toe road; closes in an emergency" in locs["Dam Rd crossing"]["note"]
    assert not any("Unnamed road" in n for n in locs)  # driveways are not listed
    school = locs["Valley Elementary"]
    assert school["kind"] == "school" and "1 School Rd" in school["note"]
    assert "Hilltop Hospital" not in locs  # 3,000 ft up the valley wall
    groups = [x for x in locs.values() if x["kind"] == "buildings"]
    assert len(groups) == 2 and sum(g["count"] for g in groups) == 2  # one each bank; the hillside and far ones are out
    assert {g["name"] for g in groups} == {"Buildings RM 0.5-1 left bank", "Buildings RM 0.5-1 right bank"}
    left = next(g for g in groups if "left" in g["name"])  # east of a south-flowing creek is its left bank
    right = next(g for g in groups if "right" in g["name"])
    assert left["population"] == 3 and "residential" in left["note"] and "under the screening water surface" in left["note"]
    assert right["population"] == 9 and "commercial" in right["note"]
    rms = [x["river_mile"] for x in ev.first("downstream.locations")]
    assert rms == sorted(rms)


def test_downstream_locations_fill_the_project_and_go_to_hec_ras(researched):
    from openeap.guide import engine as E
    from openeap.hec import ras

    run, ev = researched
    d = E.Draft.load(Path(run.project.root) / "project.yaml")
    assert not d.get("downstream") or d.get("downstream")[0]["name"] == "Town"
    d.data["downstream"] = None
    d.sources.pop("downstream", None)
    E.autofill(d)
    st = {s.req.path: s for s in E.assess(d)}
    assert st["downstream"].status == "done" and "filled in automatically" in st["downstream"].source
    d.save()
    p = Project.load(Path(run.project.root) / "project.yaml")
    assert any(s.kind == "buildings" and s.count == 1 for s in p.downstream)
    r = Run(p, run.outdir, offline=True)
    from openeap.pipeline import stage_intake
    c = next(c for c in stage_intake(r).checks if c.id == "intake.downstream_structures")
    assert c.status == Status.SIGNOFF and "screening" in c.message
    assert c.value["number of locations"] == len(p.downstream)
    p.downstream[0].name = "Another one"  # as many as before: the approval is for these places
    assert next(x for x in stage_intake(r).checks if x.id == c.id).value["list of locations"] != c.value["list of locations"]
    p.downstream[0].name = d.get("downstream")[0]["name"]
    assert next(x for x in stage_intake(r).checks if x.id == c.id).value == c.value
    files = [f.name for f in ras.write_setup(r, r.outdir / "hec")]
    assert "ras_downstream_locations.geojson" in files and "screening_corridor.geojson" in files
    pts = json.loads((r.outdir / "hec" / "ras_downstream_locations.geojson").read_text())
    assert {f["properties"]["name"] for f in pts["features"]} == {s.name for s in p.downstream}


def test_rerun_replaces_the_collectors_facts_even_when_their_source_changed(researched):
    run, ev = researched
    old = ev.get("downstream.side_streams")[0]
    old.source, old.url = "USGS NHDPlus V2 (WaterData GeoServer, NLDI)", "https://api.water.usgs.gov/geoserver/wmadata/ows"
    ev.add(key="dam.owner", value="County", source="county web page", url="https://example.org/dam", origin="web")
    collect(run.project, ev, FakeHttp(), printer=lambda s: None)
    side = ev.get("downstream.side_streams")
    assert len(side) == 1 and "Geospatial Fabric" in side[0].source  # the stale fact is gone
    assert ev.first("dam.owner") == "County"  # the web agent's facts stay
    assert len(ev.get("hydrology.hydraulic_length_ft")) == 1


def test_flow_length_runs_on_from_the_channel_head_to_the_divide():
    """Two NHDPlus flowlines digitized downstream in a 1 x 1 mile basin; the channel head is 0.2 mi below the divide."""
    deg = 5280 * 0.3048 / 111_320  # one mile of latitude
    k = 1 / math.cos(math.radians(LAT))
    sq = {"type": "Polygon", "coordinates": [[[LON, LAT], [LON + deg * k, LAT], [LON + deg * k, LAT + deg],
                                               [LON, LAT + deg], [LON, LAT]]]}
    x = LON + 0.5 * deg * k
    fl = [{"geometry": {"type": "LineString", "coordinates": [[x, LAT + 0.4 * deg], [x, LAT]]}},
          {"geometry": {"type": "LineString", "coordinates": [[x, LAT + 0.8 * deg], [x, LAT + 0.4 * deg]]}}]
    fx = S.flow_length_ft(fl, sq)
    assert fx["channel_ft"] == pytest.approx(0.8 * 5280, abs=20)
    assert fx["extension_ft"] == pytest.approx(0.2 * 5280, abs=20)
    assert fx["total_ft"] == pytest.approx(5280, abs=20)
    assert S.flow_length_ft(fl, None)["total_ft"] == fx["channel_ft"]  # no basin: channel only
    assert S.neh_flow_length_ft(1.0) == pytest.approx(209 * 640 ** 0.6)


def test_side_streams_get_the_design_storm_and_the_receiving_river_is_flagged(researched):
    from openeap.data import atlas14
    from openeap.hec import ras
    from openeap.pipeline import stage_hydrology

    run, ev = researched
    run.cache["ddf"] = atlas14.parse_csv((Path(__file__).parents[1] / "examples" / "lake_needwood" / "inputs" /
                                          "atlas14_39.114_-77.1295.csv").read_text())
    run.project.hydrology.lag_hr = 1.0
    run.project.dam.outlets = [P.Outlet(name="spillway", crest_elev_ft=30.0, length_ft=60.0)]
    rep = stage_hydrology(run)
    by = {c.id: c for c in rep.checks}
    assert by["hydrology.side_streams"].status == Status.SIGNOFF and "Largest: Middle Creek" in by["hydrology.side_streams"].message
    assert by["hydrology.receiving_river.459"].status == Status.WARN and by["hydrology.receiving_river.459"].message.startswith("The dam's stream joins the Big River (483 sq mi, larger than the stream it receives) at RM ")
    assert "Unnamed tributary" in by["hydrology.side_streams_not_modeled"].message
    rows = {r["name"]: r for r in run.record.get("side_streams")}
    mill, mid = rows["Mill Brook"], rows["Middle Creek"]
    assert mill["peak_cfs"] > 0 and mill["lag_hr"] > 0
    # the flood-day screening corridor used the same inflows: one stream, one number
    side = {t["name"]: t for t in ev.first("downstream.screening_flood")["side_flows"]}
    assert {k: v["peak_cfs"] for k, v in side.items()} == {k: rows[k]["peak_cfs"] for k in side} and len(side) == 2
    # one storm over the dam's watershed and the side stream: the PMP for the combined area at the confluence
    p_dam = run.record.get("pmp.p24_in")
    from openeap import pmp
    assert mill["storm_area_sqmi"] == pytest.approx(7.0) and mill["storm_in"] == pytest.approx(p_dam, abs=0.2)  # under 10 sq mi
    assert mill["storm_in"] == pytest.approx(pmp.hmr51_24hr(LAT - 0.015, LON + 0.0003, 7.0).depth_in, abs=0.1)  # read at the mouth
    assert mid["storm_area_sqmi"] == pytest.approx(71.6, abs=0.1) and 0.7 * p_dam < mid["storm_in"] < 0.95 * p_dam
    assert mid["storm_in"] == pytest.approx(pmp.hmr51_24hr(LAT - 0.025, LON + 0.0003, 71.6).depth_in, abs=0.1)
    assert "HMR-51 at the confluence" in mid["storm_basis"]
    # a receiving river small enough to model gets the storm, and the backwater warning stays
    msg = by["hydrology.receiving_river.460"].message
    assert by["hydrology.receiving_river.460"].status == Status.WARN and "backwater" in msg and "does not run" not in msg
    assert "does not run the dam's storm" in by["hydrology.receiving_river.459"].message
    assert "with and without the breach" in by["hydrology.side_streams"].message
    files = ras.write_setup(run, run.outdir / "hec")
    names = [f.name for f in files]
    assert "ras_side_streams.md" in names and "ras_side_stream_inflows.csv" in names
    head = (run.outdir / "hec" / "ras_side_stream_inflows.csv").read_text().splitlines()[0]
    assert head.startswith("time_hr,Mill Brook (RM ")
    import csv as _csv
    with open(run.outdir / "hec" / "ras_side_stream_inflows.csv") as f:
        cols = list(zip(*list(_csv.reader(f))[1:]))
    head_cols = head.split(",")
    for name, r in rows.items():  # the CSV carries the design-flood ratio already: its peaks are the table's
        if r.get("peak_cfs"):
            j = head_cols.index(f"{name} (RM {r['river_mile']:g}) cfs")
            assert max(float(v) for v in cols[j]) == pytest.approx(r["peak_cfs"], abs=0.6)
    assert "Sum of their peaks" not in by["hydrology.side_streams"].message
    assert "hydrology.side_streams_lag_range" in by and "Middle Creek" in by["hydrology.side_streams_lag_range"].message
    sheet = (run.outdir / "hec" / "ras_side_streams.md").read_text()
    assert "| Big River |" in sheet and "with and without the breach" in sheet and "| Storm (in) |" in sheet
    # 50% of the PMF (NYSDEC, existing High hazard dam): the side-stream flows are halved with the dam's flood
    run.project.hydrology.hazard_profile = "new_york_existing"
    rep = stage_hydrology(run)
    half = {r["name"]: r for r in run.record.get("side_streams")}
    assert run.record.get("sdf.requirement") == "50% of the PMF"
    assert half["Mill Brook"]["peak_cfs"] == pytest.approx(0.5 * mill["peak_cfs"], abs=1)
    with open(run.outdir / "side_stream_inflows.csv") as f:
        rows50 = list(_csv.reader(f))
    j = rows50[0].index(f"Mill Brook (RM {mill['river_mile']:g}) cfs")
    assert max(float(r[j]) for r in rows50[1:]) == pytest.approx(half["Mill Brook"]["peak_cfs"], abs=0.6)


def test_research_gate_findings(researched):
    run, ev = researched
    rep = stage_research(run)
    by = {c.id: c for c in rep.checks}
    assert by["research.provenance"].status == Status.PASS
    assert by["research.normal_pool"].status == Status.WARN  # project 20 ft vs lidar ~30 ft
    assert by["research.height_lower_bound"].status == Status.PASS  # crest 50 ft above the toe, height 50 ft
    assert "research.lidar_crest" not in by
    out = ev.first("reservoir.shape")["way_out"]
    assert out["ft"] == pytest.approx(348, abs=0.5) and abs(out["along_ft"]) < 90  # the low spot in the crest, 2 ft deep and 40 ft wide
    assert by["research.upstream_dams"].status == Status.INFO  # screened one by one: test_cascade.py
    assert by["research.downstream_dams"].status == Status.WARN
    assert by["research.fema_study"].status == Status.PASS
    assert by["research.storage_survey"].status == Status.WARN  # 1960 dam, no survey
    assert by["research.update.dam.normal_pool_elev_ft"].status == Status.SIGNOFF
    assert "Proposed project update: Normal pool elevation (project datum): " in by["research.update.dam.normal_pool_elev_ft"].message  # as guided setup calls it, not dam.normal_pool_elev_ft
    assert not rep.is_open(run.signoffs)


def test_what_official_data_filled_in_is_asked_about_once_and_in_words(researched):
    run, ev = researched
    was = next(x for x in ev.proposals if x.field == "datum_offset_ft")
    run.project.datum_offset_ft = was.value
    run.project.input_sources["datum_offset_ft"] = "research: USGS 3DEP lidar, https://epqs.nationalmap.gov/v1/docs (filled in automatically on 2026-12-25)"
    by = {c.id: c for c in stage_research(run).checks}
    c = by["research.auto.datum_offset_ft"]
    assert "research.update.datum_offset_ft" not in by and "research.update.dam.normal_pool_elev_ft" in by
    assert c.message.startswith("Offset from the project datum to NAVD88: ") and "filled in from official data (USGS 3DEP lidar)" in c.message and c.reference == "https://epqs.nationalmap.gov/v1/docs"


def test_normal_pool_derived_from_storage_is_checked(tmp_path, monkeypatch):
    """No normal pool in project.yaml: research compares the pool that the volumes point to with the lidar."""
    fake_nid(monkeypatch)
    p = make_project(tmp_path, normal_pool_elev_ft=None)
    run = Run(p, tmp_path / "out", offline=True)
    ev = run.evidence()
    collect(p, ev, FakeHttp(), printer=lambda s: None)
    derive_proposals(p, ev)
    assert p.dam.normal_pool_elev_ft is None  # proposals never change the project in place
    prop = next(x for x in ev.proposals if x.field == "dam.normal_pool_elev_ft")
    assert "that the volumes on record point to" in prop.reason
    rep = stage_research(run)
    c = next(c for c in rep.checks if c.id == "research.normal_pool")
    assert c.status == Status.WARN


def test_storage_fit_through_known_normal_pool():
    from openeap.hydrology import Reservoir
    from openeap.project import Dam
    d = Dam(nid_id="X", name="X", latitude=LAT, longitude=LON, hazard_class="High", height_ft=65, crest_length_ft=400,
            normal_storage_acft=600, max_storage_acft=7023, surface_area_acres=74, drainage_area_sqmi=12.8,
            normal_pool_elev_ft=21.9)
    r = Reservoir(d)
    assert r.elev_storage(21.9) == pytest.approx(600, rel=1e-6)
    assert r.elev_storage(65) == pytest.approx(7023, rel=1e-6)
    assert 2.0 < r.b < 2.5 and r.area_matched  # implied area about 62 acres vs 74


def test_http_retries_transient_errors(monkeypatch):
    import requests
    calls = []

    class R:
        status_code, url = 200, "https://x"
        def raise_for_status(self): pass
        def json(self): return {"ok": True}

    def fake(self, method, url, **kw):
        calls.append(any(isinstance(a, net.CompatAdapter) for a in self.adapters.values()))
        if len(calls) < 3:
            raise requests.exceptions.SSLError("EOF occurred in violation of protocol")
        return R()

    monkeypatch.setattr(requests.Session, "request", fake)
    h = S.Http(retries=3, backoff_s=0)
    assert h.get_json("https://x") == {"ok": True}
    assert calls == [False, True, True]  # after an SSL handshake failure it retries with the TLS 1.2 fallback


def test_untrusted_certificate_retries_with_the_os_trust_store(monkeypatch):
    """A company proxy root that is in Windows but not in certifi: retry with the OS trust store."""
    import requests
    calls = []

    class R:
        status_code, url, text = 200, "https://hdsc.nws.noaa.gov/x", "ok"
        def raise_for_status(self): pass
        def json(self): return {"ok": True}

    def fake(self, method, url, **kw):
        calls.append(any(isinstance(a, net.OSTrustAdapter) for a in self.adapters.values()))
        if not calls[-1]:
            raise requests.exceptions.SSLError("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: "
                                               "unable to get local issuer certificate")
        return R()

    monkeypatch.setattr(requests.Session, "request", fake)
    net._sessions.clear()
    assert net.get("https://hdsc.nws.noaa.gov/x").text == "ok"
    assert calls == [False, True]
    calls.clear()
    assert S.Http(retries=2, backoff_s=0).get_json("https://x") == {"ok": True}
    assert calls == [False, True]
    net._sessions.clear()


def test_rerun_clears_failed_step(researched):
    run, ev = researched
    ev.note("FEMA flood zone at downstream locations failed: SSLError: EOF")
    gap = next(c for c in stage_research(run).checks if c.id == "research.gaps")
    assert gap.message == "Not found in the research: FEMA flood zone at downstream locations. SSLError: EOF. What that means: FEMA's flood zones at the places below the dam are missing."
    assert gap.headline == "Not found in the research: FEMA flood zone at downstream locations"
    ev.note("FEMA flood zone at downstream locations ok")
    assert not any(c.id == "research.gaps" for c in stage_research(run).checks)


def test_the_research_of_an_older_openeap_is_brought_up_to_date(researched, monkeypatch):
    """The page looks everything up again by itself. On the command line a project from an older version went on with what that one had found, without a word."""
    from openeap.guide import engine, lookup, terminal
    from openeap.research.collect import COLLECTOR_VERSION

    run, ev = researched
    told, asked, again = lambda: [c.id for c in stage_research(run).checks if c.id == "research.older"], [], []
    project = Path(run.project.root) / "project.yaml"
    monkeypatch.setattr(lookup, "run_research", lambda draft, **k: again.append(draft.path))
    monkeypatch.setattr(engine, "next_question", lambda *a: None)  # none of the other questions
    for version, old in ((COLLECTOR_VERSION - 1, True), (COLLECTOR_VERSION, False)):
        ev.collector = version
        ev.save()
        assert bool(told()) == old
        asked.clear(), again.clear()
        terminal.run_terminal(project, prompt_fn=lambda *a, **k: "", confirm_fn=lambda text, **k: asked.append(text) or "looked this dam up" in text)
        assert bool(again) == old == any("An older OpenEAP looked this dam up" in x for x in asked)


def test_uncited_fact_fails(tmp_path):
    p = make_project(tmp_path)
    run = Run(p, tmp_path / "out", offline=True)
    ev = run.evidence()
    ev.add(key="dam.height_ft", value=51, source="somewhere", url="not a link")
    rep = stage_research(run)
    assert any(c.id == "research.provenance" and c.status == Status.FAIL for c in rep.checks)


def test_apply_research_applies_only_approved(researched):
    run, ev = researched
    proj = run.project.root + "/project.yaml"
    rep = stage_research(run)
    c = next(c for c in rep.checks if c.id == "research.update.datum_offset_ft")
    run.signoffs.record(c.id, "approve", "Test PE", value=c.value)
    res = CliRunner().invoke(main, ["apply-research", proj])
    assert res.exit_code == 0, res.output
    data = yaml.safe_load(open(proj))
    assert data["datum_offset_ft"] == pytest.approx(300, abs=1.5)
    assert data["dam"]["normal_pool_elev_ft"] == 20.0  # not approved, unchanged
    assert data["input_sources"]["datum_offset_ft"].startswith("research: USGS 3DEP lidar (bare earth), https://")


@pytest.mark.parametrize("normal, measured", [(0.1, True), (310.0, False)])
def test_a_dam_that_holds_back_floods_and_no_lake_is_measured_too(researched, monkeypatch, normal, measured):
    """A dry dam in Nebraska (NE09348) has 0.1 acre-feet on record for its normal pool and 4,465 at its top. The lidar shows no lake there, and none is missing."""
    from openeap.research import collect as C

    run, ev = researched
    run.project.dam.normal_storage_acft = normal
    monkeypatch.setattr(C.PL, "dam_at", lambda *a: {"crest_ft": 350.0, "water_ft": None})
    monkeypatch.setattr(C.RS, "look", lambda *a: {"measured": True, "rows": [], "water_ft": 300.0, "crest_ft": 350.0})
    monkeypatch.setattr(C.RS, "said", lambda v: "")
    collect(run.project, ev, FakeHttp(), printer=lambda s: None, only=("Reservoir's volume by level (USGS 3DEP lidar)",))
    assert (ev.first("reservoir.shape") is not None) == measured
    assert measured or "shows no lake behind the dam, and the record has one" in ev.failed()["Reservoir's volume by level (USGS 3DEP lidar)"]


def test_the_volume_of_the_reservoir_comes_from_the_lidar(researched):
    """The lake stands at 330 ft, the top of the dam at 350, and the valley ends 1,000 ft above the lake's end."""
    run, ev = researched
    v = ev.first("reservoir.shape")
    assert v["rows"][0][0] == 330.0 and v["rows"][12][0] == pytest.approx(350, abs=0.5)
    wide, long = 2 * (150 + 30 / 0.25), 2940.0  # the lake
    top = 2 * (150 + 50 / 0.25)
    room = ((wide + top) / 2 * 20 * long + top * 20 * 1000 / 2 * 0.93) / 43560  # the wedge above its end narrows a little
    assert v["rows"][12][2] == pytest.approx(room, rel=0.05)
    proj = run.project.root + "/project.yaml"
    rep = stage_intake(run)
    c = next(c for c in rep.checks if c.id == "intake.volume_at_top")
    assert c.status == Status.WARN and "The flood is computed with a curve through the volumes on the dam's record, which has 3,000" in c.message, c.message
    assert reservoir.to_check_with(run)[1:] == (3000.0, "record")  # a model is held against what the project computes with: the gate has asked which of the two is right
    c = next(c for c in stage_research(run).checks if c.id == "research.update.dam.stage_storage")
    run.project.dam.stage_storage = [[0.0, 0.0], [20.0, 310.0], [50.0, 3000.0]]  # the setup has filled in a table since, or somebody has entered one
    assert "research.update.dam.stage_storage" not in {c.id for c in stage_research(run).checks}
    run.project.dam.stage_storage = None
    run.signoffs.record(c.id, "approve", "Test PE", value=c.value)
    res = CliRunner().invoke(main, ["apply-research", proj])
    assert res.exit_code == 0 and "Stage-storage table" in res.output and "acre-feet at" in res.output, res.output
    run = Run(Project.load(proj), Path(run.outdir), offline=True)
    full = 310 + 10 * v["rows"][0][1] + v["rows"][12][2]  # the record's 310 belong to the normal pool, which stands 10 ft below the lake of that day in this project
    assert run.measured_volumes and run.reservoir().elev_storage(50.0) == pytest.approx(full, rel=0.01)
    assert reservoir.to_check_with(run)[1:] == (pytest.approx(full, rel=0.01), "lidar")
    assert run.reservoir().fit_note.startswith("stage-storage table from the ground above the lake in the USGS 3DEP lidar; below the lake: the 310 acre-feet on record")
    assert "research.update.dam.stage_storage" not in {c.id for c in stage_research(run).checks}  # it stands in the project now
    rep = stage_intake(run)
    c = next(c for c in rep.checks if c.id == "intake.volume_at_top")
    assert "The dam's record has 3,000" in c.message and "The flood is computed with the lidar's volumes" in c.message, c.message
    assert run.record.values["reservoir.storage_at_top_acft"]["value"] == pytest.approx(full, rel=0.01)
    from openeap.eap.build import _held, _lake
    from openeap.research.reservoir import acres
    from openeap.eap.words import source_rows

    assert _held(run, 50.0, "max_storage_acft") == f"{full:,.0f} ac-ft, as the flood is computed; 3,000 ac-ft on record"
    assert _held(run, 20.0, "normal_storage_acft") == "310 ac-ft"  # at the normal pool
    dry = NS(reservoir=run.reservoir, project=NS(input_sources={}, dam=NS(normal_storage_acft=0.0)))
    assert _held(dry, 20.0, "normal_storage_acft") == "310 ac-ft, as the flood is computed; none on record"
    assert _lake(run) == f"{v['rows'][0][1]:,.3g} acres in the lidar; 50 acres on record"  # the normal pool of this project stands lower than the lake did that day
    assert run.record.values["reservoir.mean_depth_normal_ft"]["value"] == pytest.approx(310 / v["rows"][0][1], abs=0.01)
    d = run.project.dam.model_copy(update={"normal_pool_elev_ft": 40.0})  # and here it stands halfway up from the lake to the top of the dam
    assert acres(ev, d, None) == pytest.approx((v["rows"][0][1] + v["rows"][12][1]) / 2, rel=0.05) and acres(None, d, None) is None
    row = next(r for r in source_rows(ev.facts) if r[0] == "Reservoir: water behind the dam by level, from the lidar")
    assert row[1].startswith(f"{v['rows'][12][2]:,.0f} acre-feet between the lake at 330.0 ft and the top of the dam at 350.0 ft NAVD88") and "[" not in row[1]


def test_a_volume_on_record_that_has_no_room_in_the_lake_is_asked_about_once(researched):
    """At a dam in Texas 235 of the 349 acre-feet on record fit into the lake that the lidar shows. The sign-off for the lidar's table said so, and then a gate warned that this table disagrees with the record."""
    run, ev = researched
    d, run.project.datum_offset_ft = run.project.dam, 300.0
    d.normal_pool_elev_ft = ev.first("reservoir.shape")["rows"][0][0] - 300.0  # the lake of the day of the flight
    d.normal_storage_acft, d.max_storage_acft = 9000.0, 12000.0
    rows, below = reservoir.of(ev, d, 300.0)
    assert "of the 9,000 acre-feet on record for normal pool only" in below
    d.stage_storage = [[float(a), float(b)] for a, b in rows]
    one = lambda: next(c for c in stage_intake(Run(run.project, Path(run.outdir), offline=True)).checks if c.id == "intake.normal_pool_storage")  # noqa: E731
    run.project.input_sources["dam.stage_storage"] = "user: from the dam's papers"
    c = one()
    assert c.status == Status.WARN and "is needed before routing" in c.message, c.message
    run.project.input_sources["dam.stage_storage"] = f"research: USGS 3DEP lidar (bare earth) above the lake; below the lake: {below}"
    c = one()
    assert c.status == Status.INFO and "the sign-off for that curve says why" in c.message, c.message


def test_a_busy_lidar_service_is_asked_again(monkeypatch):
    """Then it answers with ground that has no level anywhere, without an error. One such tile was a hole in the terrain, and that terrain was kept."""
    from shapely.geometry import box

    asked, empty = {}, 1

    class Busy:
        def get_bytes(self, url, params=None):
            x0, y0, x1, y1 = (float(v) for v in params["bbox"].split(","))
            asked[x0] = asked.get(x0, 0) + 1
            none = asked[x0] <= empty if x0 < 1.2e6 + 300 else False
            return dem_tif(x0, y0, x1, y1, *(int(v) for v in params["size"].split(",")), params["bboxSR"], lambda lon, lat: np.full(len(lon), -30000.0 if none else 100.0))

    monkeypatch.setattr(ground, "ASK_AGAIN_S", (0.0, 0.0))
    monkeypatch.setattr(ground, "TILE_PX", 60)
    area = box(1.2e6, 5.0e5, 1.2e6 + 600, 5.0e5 + 300)
    get = lambda: ground.fetch(area, 2248, 5.0, Busy()).z  # noqa: E731
    assert get() == pytest.approx(100.0, abs=0.01) and asked == {1.2e6: 2, 1.2e6 + 300: 1}
    asked.clear()
    empty = 9  # such as the sea, or the ground across the border
    z = get()
    assert np.isnan(z[:, :60]).all() and z[:, 60:] == pytest.approx(100.0, abs=0.01) and asked == {1.2e6: 3, 1.2e6 + 300: 1}
    with pytest.raises(ValueError, match="asked three times"):
        ground.fetch(box(1.2e6, 5.0e5, 1.2e6 + 250, 5.0e5 + 300), 2248, 5.0, Busy())


def test_the_lidar_service_is_asked_for_its_newest_survey(tmp_path, monkeypatch):
    """By itself it answers cells of 11 to 34 ft from flights up to about 2012, also where there is newer lidar. The lakes at dams in Ohio, Missouri and West Virginia lie 1.5 to 3.8 ft apart in the two."""
    from shapely.geometry import box

    asked = []

    class Service:
        knows = True

        def get_bytes(self, url, params=None):
            asked.append("LowPS" in params.get("mosaicRule", ""))
            if asked[-1] and not self.knows:
                return b'{"error":{"code":400,"message":"Unable to complete operation."}}'
            x0, y0, x1, y1 = (float(v) for v in params["bbox"].split(","))
            return dem_tif(x0, y0, x1, y1, *(int(v) for v in params["size"].split(",")), params["bboxSR"], lambda lon, lat: np.full(len(lon), 100.0))

    service = Service()
    for epsg, x, y, step, rule in ((2248, 1.2e6, 5.0e5, 3.0, False), (2248, 1.2e6, 5.0e5, 10.0, False), (2248, 1.2e6, 5.0e5, 12.0, True), (2248, 1.2e6, 5.0e5, 33.0, True), (2285, 1.2e6, 3.0e5, 9.0, False), (2285, 1.2e6, 3.0e5, 10.0, True)):
        asked.clear()  # in Maryland, and in the north of Washington, where the service's map draws the same cell larger
        assert ground.fetch(box(x, y, x + 600, y + 600), epsg, step, service).z == pytest.approx(100.0, abs=0.01) and asked == [rule], (epsg, step)
    service.knows = False  # the service may change one day
    asked.clear()
    area = box(1.2e6, 5.0e5, 1.2e6 + 600, 5.0e5 + 600)
    assert ground.fetch(area, 2248, 12.0, service).z == pytest.approx(100.0, abs=0.01) and asked == [True, False]
    monkeypatch.setattr(ras_scene, "folder", lambda run: tmp_path)  # what an older OpenEAP has downloaded for the same place counts only where it had the newest survey
    for step, again in ((10.0, False), (15.0, True)):
        was = hashlib.sha256(json.dumps([[1200000, 500000, 1200600, 500600], step, 2248]).encode()).hexdigest()[:12]
        (tmp_path / "ground").mkdir(exist_ok=True)
        ground.Ground(np.full((60, 60), 50.0, "float32"), 1.2e6, 5.0e5 + 600, step, 2248).save(tmp_path / "ground" / f"lidar_{was}.tif")
        assert np.nanmedian(ras_scene._lidar(None, area, 2248, step, service, print).z) == pytest.approx(100.0 if again else 50.0, abs=0.01)
        assert np.nanmedian(ras_scene._lidar(None, area, 2248, step, ras_scene.NO_FETCH, print).z) == pytest.approx(100.0 if again else 50.0, abs=0.01)  # and from the disk


def test_fema_validation(researched, tmp_path, monkeypatch):
    from openeap.hec import fema_check
    from openeap.hec.ras import RasResults
    from openeap.gates import GateReport
    from openeap.pipeline import _fema_validation

    run, ev = researched
    run.project.datum_offset_ft = 300.0
    xs = ev.first("fema.lettered_xs")
    # a profile that hits the FEMA WSELs exactly (312 at B, 305 at A)
    b, a = xs[0], xs[1]
    rows = [{"river_mile": mile, "peak_wse_ft": level} for mile, level in ((0.0, 12.1), (b["river_mile"], 12.0), (a["river_mile"], 5.0), (a["river_mile"] + 0.1, 4.9))]
    R = RasResults({}, {"q100_no_breach": rows})
    rep = GateReport("hydraulics")
    assert _fema_validation(run, rep, R) is None and rep.checks[-1].status == Status.WARN and "too few of FEMA's sections" in rep.checks[-1].message  # two say too little
    monkeypatch.setattr(fema_check, "FEWEST", 2)
    off = _fema_validation(run, rep, R)
    assert rep.checks[-1].status == Status.PASS and off.worst["diff_ft"] == pytest.approx(0.0, abs=0.01), rep.checks[-1].message
    for more, status in ((0.4, Status.PASS), (0.6, Status.WARN), (4.0, Status.FAIL)):  # half a foot is a match
        up = RasResults({}, {"q100_no_breach": [{**r, "peak_wse_ft": r["peak_wse_ft"] + more} for r in rows]})
        rep = GateReport("hydraulics")
        assert _fema_validation(run, rep, up).worst["diff_ft"] == pytest.approx(more, abs=0.01) and rep.checks[-1].status == status, more
    rep = GateReport("hydraulics")
    assert _fema_validation(run, rep, RasResults({}, {})) is None and rep.checks[-1].status == Status.WARN and "q100_no_breach" in rep.checks[-1].message


@pytest.mark.parametrize("off, status, by, says", [
    (None, "INFO", "OpenEAP", "not validated: no official source has confirmed them"),
    (None, "INFO", "", "not validated: nothing in this project shows"),
    ((0.1, 0.2, 0.3, 0.6, -0.7), "INFO", "OpenEAP", "not validated: fewer than 80% of the cross sections compared agree with the levels that FEMA has published (3 of 5 sections (60%) within 0.5 ft, 100% within 1 ft and 100% within 2 ft, the largest difference -0.7 ft at mile 0.5"),
    ((0.1,) * 79 + (0.6,) * 21, "INFO", "", "79 of 100 sections (79%)"),
    ((0.1, 0.1, 0.1, 0.1), "INFO", "OpenEAP", "not validated"),
    ((0.1, 0.2, 0.3, 0.5, 4.0), "PASS", "OpenEAP", "the largest difference +4.0 ft at mile 0.5 (FEMA's section 5)). That is a flood without a failure of the dam. The size and the time of the breach are estimates by formula, and no official source confirms the flood that comes from them"),
])
def test_only_an_official_source_validates_a_flood(off, status, by, says):
    """OpenEAP's own checks passing says only that they found none of the mistakes that they know."""
    from openeap.gates import GateReport, load_limits
    from openeap.hec.fema_check import Agreement
    from openeap.hec.ras import RasResults
    from openeap.pipeline import _validated

    rep = GateReport("hydraulics")
    rep.add("expert.checks", "hydraulics", Status.PASS, "nothing is open")
    got = off and Agreement([{"xs": str(i), "river_mile": i / 10, "diff_ft": d} for i, d in enumerate(off, 1)], load_limits()["fema_validation"])
    said = _validated(rep, RasResults({"run_by": by} if by else {}, {}), got)
    line = rep.checks[-1]
    assert (line.id, line.status, line.message) == ("hydraulics.validated", Status[status], said) and says in said
    assert ("not validated" in said) == (status == "INFO") == ("high water marks" in said)


class FakeMessages:
    def __init__(self, script):
        self.script, self.calls = script, []

    def create(self, **kw):
        self.calls.append(dict(kw, messages=list(kw["messages"])))
        return self.script[len(self.calls) - 1]


def tu(i, name, inp):
    return NS(type="tool_use", id=f"t{i}", name=name, input=inp)


def test_research_agent_provenance_rules(tmp_path):
    p = make_project(tmp_path)
    run = Run(p, tmp_path / "out", offline=True)
    page = "Test Dam ... The emergency spillway crest is at elevation 341.5 feet NGVD. ..."
    fetch = NS(type="web_fetch_tool_result", content=NS(type="web_fetch_result", url="https://state.gov/dam.pdf",
                                                         content=NS(source=NS(data=page))))
    script = [
        NS(stop_reason="tool_use", content=[fetch, tu(1, "record_fact", dict(key="spillway.emergency_crest_elev_ft", value=341.5, units="ft NGVD29",
                                                                              source="State report", url="https://state.gov/dam.pdf",
                                                                              quote="emergency spillway crest is at elevation 341.5 feet"))]),
        NS(stop_reason="tool_use", content=[tu(2, "record_fact", dict(key="dam.height_ft", value=99, units="ft", source="x",
                                                                       url="https://never-opened.example/x", quote="99 ft"))]),
        NS(stop_reason="tool_use", content=[tu(3, "record_fact", dict(key="dam.height_ft", value=99, units="ft", source="x",
                                                                       url="https://state.gov/dam.pdf", quote="height is 99 ft"))]),
        NS(stop_reason="tool_use", content=[tu(4, "propose_update", dict(field="dam.height_ft", value=99, reason="r", fact_keys=["dam.height_ft"]))]),
        NS(stop_reason="tool_use", content=[tu(5, "propose_update", dict(field="contacts", value=[], reason="r", fact_keys=["spillway.emergency_crest_elev_ft"]))]),
        NS(stop_reason="end_turn", content=[NS(type="text", text="Done.")]),
    ]
    fm = FakeMessages(script)
    ag = ResearchAgent(run, client=NS(beta=NS(messages=fm)))
    assert ag.run(printer=lambda s: None) == "Done."
    res = [json.loads(fm.calls[i]["messages"][-1]["content"][0]["content"]) for i in range(1, 6)]
    assert res[0]["accepted"] is True
    assert res[1]["accepted"] is False and "not opened" in res[1]["reason"]
    assert res[2]["accepted"] is False and "quote" in res[2]["reason"]
    assert res[3]["accepted"] is False  # no recorded dam.height_ft fact
    assert res[4]["accepted"] is False  # field not allowed
    ev = EvidenceLog.load(tmp_path / "research" / "facts.json")
    f = ev.get("spillway.emergency_crest_elev_ft")[0]
    assert f.origin == "web" and f.value == 341.5
    tools = {t["name"]: t for t in fm.calls[0]["tools"]}
    assert tools["web_search"]["type"] == "web_search_20260318" and tools["web_fetch"]["type"] == "web_fetch_20260318"
    rep = stage_research(run)
    assert any(c.id == "research.web_facts" and c.status == Status.SIGNOFF for c in rep.checks)


def test_nlcd_wcs_text_grid_parses_and_reads_points():
    from openeap.research.landcover import composite_cn, parse_wcs_text

    g = parse_wcs_text((Path(__file__).parent / "data" / "nlcd_wcs_sample.txt").read_text(encoding="iso-8859-1"))
    assert (g.col0, g.row0, len(g.rows), len(g.rows[0])) == (136593, 45353, 42, 35)
    assert g.at(-77.14233807, 39.13136604) is None  # top-left pixel is 0 (no data)
    assert g.at(-77.12784551, 39.13136604 + 6 * -0.00030639811) == 21  # row 7, last column
    assert g.at(-77.0, 39.0) is None  # outside the grid
    c = composite_cn([41, 41, 21, 11, None], ["B", "C/D", None, None, "B"])
    # woods B 55, woods D 77, open space with no soil group (D) 80, water 98; the point without land cover is skipped
    assert c.cn == round((55 + 77 + 80 + 98) / 4, 1) and c.points == 4 and c.skipped == 1
    assert round(c.assumed_soil_pct) == 33 and "no SSURGO soil group" in c.summary()
    assert "dual soil groups C/D 33% are taken as D (undrained" in c.summary()


def test_crest_search_moves_off_a_hillside_nid_point():
    """NID coordinates on the abutment hillside: the crest is found by stepping along the dam axis."""
    from openeap.research.collect import crest_candidates
    from openeap.research.terrain import analyze_crest, flow_direction

    def z(pts):
        out = []
        for x, y in pts:
            ex, ey = local_ft(x, y)
            out.append(360.0 + 0.05 * ey if abs(ex) > 250 else dem_ft(x, y))  # a hillside rising north beyond the dam end
        return out

    flow_line = [(LON, LAT + 0.001), (LON, LAT - 0.005), (LON, LAT - 0.02)]
    flow = flow_direction(flow_line, LON, LAT)
    nid_lon = LON + 300 * 0.3048 / (111_320 * math.cos(math.radians(LAT)))  # 300 ft east of the valley center
    assert not analyze_crest(z, nid_lon, LAT, flow, 400.0).resolved
    cands = crest_candidates(flow_line, nid_lon, LAT, flow)
    assert 0 < len(cands) <= 20
    found = next(c for c in cands if analyze_crest(z, c[0], c[1], flow, 400.0).resolved)
    assert "dam axis" in found[3]
    assert analyze_crest(z, found[0], found[1], flow, 400.0).crest_elev_ft == pytest.approx(350, abs=0.5)


def test_screening_flood_carries_base_flow_and_leaves_out_sections_off_the_channel():
    from openeap.research import downstream as DS

    line = [[LON, LAT], [LON, LAT - 0.04]]
    y_bad = -1.2 * 5280

    def dem(points):  # the valley, with a 1,200 ft wide fill across it at RM 1.2 (lidar of a road embankment)
        return [dem_ft(x, y) + (40.0 if abs(local_ft(x, y)[1] - y_bad) < 40 and abs(local_ft(x, y)[0]) < 1200 else 0.0)
                for x, y in points]

    peaks = {"a": 50_000.0, "b": 100_000.0}
    dry = DS.screening_flood(dem, line, LON, LAT, peaks, reach_mi=2.0, volume_acft=3000)
    wet = DS.screening_flood(dem, line, LON, LAT, peaks, reach_mi=2.0, volume_acft=3000, base_cfs=2000)
    assert dry["sections_dropped"] == [1.2] and all(abs(x["river_mile"] - 1.2) > 0.05 for x in dry["sections"])
    for a, b in zip(dry["sections"], wet["sections"]):
        assert b["q_cfs"] == pytest.approx(a["q_cfs"] + 2000, abs=1) and b["wse_ft"] > a["wse_ft"]
        assert a["left_ft"] >= 0 and a["right_ft"] >= 0
    assert wet["base_cfs"] == 2000 and dry["sections"][0]["governed_by"] == "b"


def test_a_steep_reach_keeps_its_first_sections():
    """1.5% fall: each section sits 20 ft above the next simply by being upstream, which is not a terrace."""
    from openeap.research import downstream as DS

    def steep(points):
        out = []
        for x, y in points:
            fx, fy = local_ft(x, y)
            out.append(300 - 0.015 * max(-fy, 0) + 0.25 * max(abs(fx) - 150, 0))
        return out

    fl = DS.screening_flood(steep, [[LON, LAT], [LON, LAT - 0.04]], LON, LAT, 50_000.0, reach_mi=2.0, volume_acft=3000)
    assert fl["sections_dropped"] == [] and fl["sections"][0]["river_mile"] == pytest.approx(0.2, abs=0.01)
    assert not any(x["channel_searched_wider"] for x in fl["sections"])


def test_the_flood_ends_where_the_mapped_stream_runs_into_a_hill():
    """White County, Tennessee: a creek sinks into a cave 3.7 miles below a dam. The stream map goes on through a mountain, and the flood was led over the top of it."""
    from openeap.research import downstream as DS

    line = [[LON, LAT], [LON, LAT - 0.06]]

    def dem(at, more):  # so much ground on the valley at so many feet below the dam
        return lambda points: [dem_ft(x, y) + float(np.interp(-local_ft(x, y)[1], at, more)) for x, y in points]

    fl = DS.screening_flood(dem([8000, 8600, 11000, 13000], [0, 200, 240, -60]), line, LON, LAT, 50_000.0, reach_mi=4.0, volume_acft=3000)
    hill, last = fl["hill"], fl["sections"][-1]
    assert last["river_mile"] == hill["river_mile"] == pytest.approx(8000 / 5280, abs=0.06) and last["station_ft"] < 8300
    assert (hill["floor_ft"], hill["top_ft"]) == (pytest.approx(312, abs=2), pytest.approx(560, abs=6)) and hill["top"]["station_ft"] == pytest.approx(11000, abs=300)
    assert hill["lake_ft"] == pytest.approx(348, abs=3)  # 3,000 acre-ft between the first section and the hill, in a valley 300 ft wide with sides of 1 in 4
    assert all(x["wse_ft"] >= hill["lake_ft"] for x in fl["sections"]) and min(lat for _, lat in fl["outline"]) > LAT - 0.0305
    for at, more in (([4000, 4001, 4080, 4081], [0, 40, 40, 0]),  # a road's fill
                     ([4000, 4001, 4700, 4701], [0, 30, 30, 0]),  # a long covered stretch
                     ([4000, 4500, 6000, 6500], [0, -60, -60, 0]),  # a quarry
                     ([3000, 13000], [0, 90])):  # lidar that tilts, 9 ft in 1,000
        assert "hill" not in DS.screening_flood(dem(at, more), line, LON, LAT, 50_000.0, reach_mi=4.0, volume_acft=3000), at


def test_bridges_are_matched_to_the_mainstem_by_name():
    from openeap.research.downstream import over_mainstem, same_road

    assert over_mainstem("ROCK CREEK", "Rock Creek") is True
    assert over_mainstem("ROCK CREEK TRIBUTARY", "Rock Creek") is False  # same road, other stream (Beach Dr)
    assert over_mainstem("MILL CREEK", "Rock Creek") is False  # "creek" alone is no match
    assert over_mainstem("TRIB TO KINDERHOOK CREEK", "Trib. Kinderhook Creek") is True
    assert over_mainstem("WATERWAY", "Rock Creek") is None
    for branch in ("NORTH BRANCH ROCK CREEK", "N. Br. Rock Creek", "Rock Creek, North Fork", "LITTLE ROCK CREEK"):
        assert over_mainstem(branch, ["Rock Creek"]) is False, branch  # a stream of its own
    assert over_mainstem("N BR PATAPSCO RIVER", "North Branch Patapsco River") is True
    assert over_mainstem("PATAPSCO RIVER", "North Branch Patapsco River") is True
    assert over_mainstem("WEST CANADA CREEK", "West Canada Creek") is True
    # below the confluence the flow path carries the other stream's name (NHDPlus GNIS names along the reach)
    assert over_mainstem("CLAVERACK CREEK", ["Taghkanic Creek", "Claverack Creek"]) is True
    assert same_road("I-495 / Capital Beltway", "IS 495 CAPITAL BELTWAY") and same_road("Co Rd 12 / Bells Pond Rd", "BELLS POND ROAD")
    assert not same_road("Garrett Park Rd", "BEACH DRIVE")


def test_side_stream_hydrographs_are_summed_in_time_not_by_peak():
    from openeap.research import downstream as DS

    t = np.arange(100)
    early = list(np.interp(t, [0, 10, 30], [0, 10_000, 0]))  # peaks at step 10
    late = list(np.interp(t, [0, 30, 40, 60], [0, 0, 10_000, 0]))  # rises after the first is over
    side = [{"name": "a", "river_mile": 0.3, "peak_cfs": 10_000, "hydrograph_cfs": early},
            {"name": "b", "river_mile": 0.6, "peak_cfs": 10_000, "hydrograph_cfs": late}]
    fl = DS.screening_flood(sampler, [[LON, LAT], [LON, LAT - 0.04]], LON, LAT, 50_000.0, reach_mi=1.0,
                            volume_acft=3000, side_flows=side)
    by = {x["river_mile"]: x["side_cfs"] for x in fl["sections"]}
    assert by[0.2] == 0 and by[0.45] == 10_000 and by[0.7] == pytest.approx(10_000, abs=1)  # not 20,000
    assert "hydrograph_cfs" not in fl["side_flows"][0]


def test_land_cover_comes_from_usgs_when_the_mrlc_server_is_down():
    import numpy as np
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin

    from openeap.research import landcover as LC

    class Down:
        up = True

        def get_text(self, url, params=None):
            raise OSError("500 Proxy Error")

        def get_bytes(self, url, params=None):
            assert url == LC.ANNUAL_WCS and dict(params)["time"].startswith("2021")
            if not self.up:
                return b"<html>Proxy Error</html>"
            z = np.full((40, 40), 41, "uint8")
            z[:, 20:] = 21
            z[0] = LC.ANNUAL_NONE
            with MemoryFile() as m:
                with m.open(driver="GTiff", height=40, width=40, count=1, dtype="uint8", crs="EPSG:4326", transform=from_origin(-77.105, 39.105, 0.00025, 0.00025)) as f:
                    f.write(z, 1)
                return m.read()

    http, used = Down(), {}
    assert LC.nlcd_at(http, [(-77.104, 39.1), (-77.0969, 39.1), (-77.104, 39.10495)], used=used) == [41, 21, None]
    assert list(used) == ["USGS Annual NLCD 2021 (Collection 1)"]
    http.up = False
    with pytest.raises(OSError, match="500"):  # both down: the first server's error is the one that is told
        LC.class_grid(http, (-77.11, 39.09, -77.10, 39.10))


def test_side_stream_line_runs_down_its_main_stem_to_the_mouth():
    from openeap.research import tributaries as TR

    def seg(comid, *xy):
        return {"properties": {"nhdplus_comid": str(comid)}, "geometry": {"type": "LineString", "coordinates": [list(p) for p in xy]}}

    class Nldi:
        def get_json(self, url, params=None):
            assert url.endswith("/comid/5/navigation/UM/flowlines") and params["distance"] == 8.0
            return {"features": [seg(9, (-77.03, 39.03), (-77.02, 39.02)), seg(5, (-77.01, 39.01), (-77.0, 39.0)), seg(7, (-77.02, 39.02), (-77.01, 39.01))]}

    assert TR.path_to_mouth(Nldi(), 5) == [(-77.03, 39.03), (-77.02, 39.02), (-77.01, 39.01), (-77.0, 39.0)]


@pytest.mark.parametrize("longer_ft, taken", [(0.5, 0), (900.0, 1)])
def test_of_two_roadways_of_one_road_every_computer_takes_the_same(monkeypatch, longer_ft, taken):
    """TIGER draws each roadway of a divided road, and of both the same length is looked at. The last digit of the two sums used to decide: below Lake Needwood a PC took another roadway of Norbeck Rd than the cloud did, and with
    the roads open the flood above it stood up to 3 ft apart."""
    from openeap.research import downstream as D

    def roadway(name, down_ft, half_ft):
        return {"attributes": {"NAME": name, "MTFCC": "S1200"}, "geometry": {"paths": [D.Frame(LON, LAT).lonlat(np.array([[x, -down_ft] for x in (-half_ft, 0.0, half_ft)])).tolist()]}}

    ways = [roadway("Norbeck Rd", 3000.0, 1000.0), roadway("Norbeck Rd", 3072.0, 1000.0 + longer_ft / 2)]
    monkeypatch.setattr(D, "_arcgis", lambda http, url, ask, post=False: ways if url.endswith("/6") else [])
    river = D.Frame(LON, LAT).lonlat(np.array([[1.0, 0.0], [1.0, -6000.0]])).tolist()
    (road,) = D.crossings(None, river, LON, LAT, 1.0)
    assert road["name"] == "Norbeck Rd crossing" and road["river_mile"] == pytest.approx(0.57, abs=0.011)
    assert D.Frame(LON, LAT).xy(road["line"])[1][1] == pytest.approx([-3000.0, -3072.0][taken], abs=1.0)
