"""Research stage: terrain analysis, official-source collection (fake HTTP), the research gate,
the research agent's provenance rules (fake client), FEMA validation and apply-research."""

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
from openeap.hec import ground
from openeap.pipeline import Run, stage_research
import openeap.project as P
from openeap.project import Project
from openeap.research import sources as S
from openeap.research.agent import ResearchAgent
from openeap.research.collect import collect, derive_proposals
from openeap.research.evidence import EvidenceLog
from openeap.research.terrain import analyze_crest

LON, LAT = -77.0, 39.0
M_LON = 111_320 * math.cos(math.radians(LAT))


def local_ft(lon, lat):
    return (lon - LON) * M_LON / 0.3048, (lat - LAT) * 111_320 / 0.3048


def dem_ft(lon, lat):
    """Valley draining south. Dam crest (elev 350) along y = 0 between |x| < 250 ft with a 2 ft low spot
    at x = +60; reservoir flat at 330 upstream (y > 60); streambed 300 downstream; valley walls rise."""
    x, y = local_ft(lon, lat)
    walls = 300 + 0.25 * max(abs(x) - 150, 0)
    if abs(y) <= 30:
        crest = 350 - (2.0 if 40 <= x <= 80 else 0.0)
        return max(crest, walls)
    if y > 30:
        return max(330.0, walls) if y > 60 else max(330 + (60 - y) / 30 * 20, walls)
    return max(300.0 + 0.002 * (-y), walls) if y < -60 else max(300 + (y + 60) / 30 * 50, walls)


def sampler(points):
    return [dem_ft(x, y) for x, y in points]


def dem_tif(x0, y0, x1, y1, w, h, epsg, dem=dem_ft) -> bytes:
    """The valley over a box on a map projection, as the USGS service sends it."""
    from pyproj import Transformer
    from rasterio.io import MemoryFile
    from rasterio.transform import from_bounds

    dx, dy = (x1 - x0) / w, (y1 - y0) / h
    X, Y = np.meshgrid(x0 + dx * (np.arange(w) + 0.5), y1 - dy * (np.arange(h) + 0.5))
    z = np.array([dem(*q) for q in zip(*Transformer.from_crs(epsg, 4326, always_xy=True).transform(X.ravel(), Y.ravel()))]).reshape(h, w) * 0.3048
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
            assert params["filter-lang"] == "cql-text" and params["f"] == "json"
            return {"features": self.nhd(params["filter"]) if params["offset"] == 0 else []}
        if "/navigation/DM/ref_dams" in url:
            return {"features": [
                {"properties": {"name": "Test Dam", "identifier": "1"}, "geometry": {"type": "Point", "coordinates": [LON, LAT]}},
                {"properties": {"name": "Lower Dam", "identifier": "2", "uri": "u"}, "geometry": {"type": "Point", "coordinates": [LON, LAT - 0.03]}}]}
        if "/navigation/UM/flowlines" in url:
            return {"features": [{"properties": {"nhdplus_comid": 122}, "geometry": {"type": "LineString", "coordinates": [[LON, LAT + 0.03], [LON, LAT + 0.001]]}}]}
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
             hazard_class="High", height_ft=50, crest_length_ft=400, normal_storage_acft=300, max_storage_acft=3000,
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
    # the NHDPlus channel (0.029 deg) plus its extension north to the basin divide (0.0323 - 0.03 deg)
    assert ev.first("hydrology.hydraulic_length_ft") == pytest.approx((0.029 + 0.0023) * 111_320 / 0.3048, rel=0.02)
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
    q = [x["q_cfs"] for x in secs]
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
    assert "NBI bridge B1" in mill["note"] and "built 1931" in mill["note"]
    course = next(x for x in ev.first("downstream.road_crossings") if "Mill Rd" in x["name"])["line"]  # of the longer piece, for finding its bank in the lidar
    assert [(x - LON) * M_LON / 0.3048 for x, _ in (course[0], course[-1])] == pytest.approx([-2000.0, 2000.0], abs=30) and "line" not in mill
    assert locs["CREEK LN bridge"]["kind"] == "road crossing"  # NBI bridge where TIGER has no crossing
    assert locs["Test Railway rail crossing"]["kind"] == "railroad crossing"
    assert not any("I-99" in n for n in locs)  # a bridge over a road, not the creek
    assert "B4" not in mill["note"] and not any(n.startswith(("BROOK RD", "OLD MILL WAY")) for n in locs)  # other streams
    assert "at the dam" in locs["Dam Rd crossing"]["note"]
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
    assert by["hydrology.receiving_river.459"].status == Status.WARN and "Big River" in by["hydrology.receiving_river.459"].message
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
    assert by["research.crest_low_point"].status == Status.WARN  # 2 ft low spot
    assert by["research.upstream_dams"].status == Status.INFO  # screened one by one: test_cascade.py
    assert by["research.downstream_dams"].status == Status.WARN
    assert by["research.fema_study"].status == Status.PASS
    assert by["research.storage_survey"].status == Status.WARN  # 1960 dam, no survey
    assert by["research.update.dam.normal_pool_elev_ft"].status == Status.SIGNOFF
    assert not rep.is_open(run.signoffs)


def test_normal_pool_derived_from_storage_is_checked(tmp_path, monkeypatch):
    """No normal pool in project.yaml: research compares the pool implied by the storage curve with lidar."""
    fake_nid(monkeypatch)
    p = make_project(tmp_path, normal_pool_elev_ft=None)
    run = Run(p, tmp_path / "out", offline=True)
    ev = run.evidence()
    collect(p, ev, FakeHttp(), printer=lambda s: None)
    derive_proposals(p, ev)
    assert p.dam.normal_pool_elev_ft is None  # proposals never change the project in place
    prop = next(x for x in ev.proposals if x.field == "dam.normal_pool_elev_ft")
    assert "implied by the storage curve" in prop.reason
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
    assert any(c.id == "research.gaps" for c in stage_research(run).checks)
    ev.note("FEMA flood zone at downstream locations ok")
    assert not any(c.id == "research.gaps" for c in stage_research(run).checks)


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


def test_fema_validation(researched, tmp_path):
    from openeap.hec.ras import RasResults
    from openeap.gates import GateReport
    from openeap.pipeline import _fema_validation

    run, ev = researched
    run.project.datum_offset_ft = 300.0
    xs = ev.first("fema.lettered_xs")
    rows = [{"river_mile": rm, "peak_wse_ft": 12.0 - 7.0 * rm / xs[-1]["river_mile"] * 1.0} for rm in np.linspace(0, xs[-1]["river_mile"] + 0.1, 6)]
    # build a profile that hits the FEMA WSELs exactly (312 at B, 305 at A)
    b, a = xs[0], xs[1]
    for r in rows:
        r["peak_wse_ft"] = float(np.interp(r["river_mile"], [b["river_mile"], a["river_mile"]], [12.0, 5.0],
                                           left=12.0 + 0.1, right=5.0 - 0.1))
    R = RasResults({}, {"q100_no_breach": rows})
    rep = GateReport("hydraulics")
    _fema_validation(run, rep, R)
    assert rep.checks[-1].status == Status.PASS, rep.checks[-1].message
    for r in rows:
        r["peak_wse_ft"] += 4.0
    rep = GateReport("hydraulics")
    _fema_validation(run, rep, R)
    assert rep.checks[-1].status == Status.FAIL
    rep = GateReport("hydraulics")
    _fema_validation(run, rep, RasResults({}, {}))
    assert rep.checks[-1].status == Status.WARN and "q100_no_breach" in rep.checks[-1].message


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
