"""Map sheets: scale per sheet, exact print scale, imagery sources, the map set (PDF, layers, web map, QGIS
project), county parcel files and the parcels question in guided setup."""

import io
import json
import math
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pytest

from openeap.eap import gisfiles, imagery as IM, sheets as SH
from test_research import researched  # noqa: F401 - the fixture

LON, LAT = -77.0, 39.0
KX = 111_320 * math.cos(math.radians(LAT)) / 0.3048
KY = 111_320 / 0.3048


def ll(x_ft, y_ft):
    return [LON + x_ft / KX, LAT + y_ft / KY]


def valley(length_mi=6.0, narrow=600.0, wide=6000.0, wide_from_mi=3.0):
    """A river running south; the flood is narrow for the first miles, then wide."""
    line = [ll(0, -y) for y in np.linspace(0, length_mi * 5280, 200)]
    left, right = [], []
    for y in np.linspace(0, length_mi * 5280, 100):
        w = narrow if y < wide_from_mi * 5280 else wide
        left.append(ll(-w / 2, -y))
        right.append(ll(w / 2, -y))
    poly = {"type": "Polygon", "coordinates": [left + right[::-1] + [left[0]]]}
    return line, poly


def test_each_sheet_gets_its_own_scale_and_busy_reaches_zoom_in():
    line, poly = valley()
    # a town: 30 labeled places along 2,700 ft of river from RM 4.5 (a mile of it holds all 30)
    town = [tuple(ll(dx, -4.5 * 5280 - dy)) for dx in (-400, 0, 400) for dy in range(0, 3000, 300)]
    plan = SH.plan(line, [poly], town, (LON, LAT), SH.Settings())
    index, det = plan[0], plan[1:]
    assert index.kind == "index" and all(s.kind == "detail" for s in det)
    # the sheets run from the dam to the end of the flood without gaps, each overlapping the next
    assert det[0].rm_from == 0 and det[-1].rm_to == pytest.approx(6.0, abs=0.05)
    assert all(b.rm_from < a.rm_to for a, b in zip(det, det[1:]))
    # the narrow reach holds a mile at a finer scale than the wide reach
    narrow = [s for s in det if s.rm_to <= 3.0]
    # (the last sheet only holds what is left of the flood, so it can be finer)
    wide = [s for s in det[:-1] if (s.rm_from + s.rm_to) / 2 >= 3.0 and "labeled places" not in s.why]
    assert narrow and wide and max(s.scale for s in narrow) < min(s.scale for s in wide)
    assert all(s.rm_to - s.rm_from >= 0.95 for s in narrow)
    # the town is drawn at a finer scale than open valley
    busy = [s for s in det if s.rm_from <= 4.7 <= s.rm_to]
    assert busy and min(s.scale for s in busy) < min(s.scale for s in wide) and "labeled places" in busy[0].why
    # the index sheet holds the whole flood
    x0, y0, x1, y1 = index.bbox()
    assert x0 < LON - 1500 / KX and x1 > LON + 1500 / KX and y0 < LAT - 6 * 5280 / KY and y1 > LAT


def test_the_engineer_can_fix_a_stretch_scale():
    line, poly = valley()
    st = SH.Settings(overrides=[{"from_rm": 0.0, "to_rm": 2.0, "scale": 200}])
    det = SH.plan(line, [poly], [], (LON, LAT), st)[1:]
    first = [s for s in det if s.rm_from < 2.0]
    assert first and all(s.scale == 200 and s.why == "scale set in project.yaml" for s in first)
    assert any(s.scale != 200 for s in det)


def _png(color=(40, 120, 60), w=40, h=30) -> bytes:
    import matplotlib.pyplot as plt

    a = np.zeros((h, w, 3), np.uint8)
    a[...] = color
    a[::5] = 200  # not blank
    buf = io.BytesIO()
    plt.imsave(buf, a, format="png")
    return buf.getvalue()


def test_imagery_prefers_the_state_service_and_falls_back_to_naip(tmp_path):
    asked = []

    def getter(url, params):
        asked.append(url)
        if "mdgeodata" in url:
            raise ConnectionError("down")
        assert params["bboxSR"] == 4326 and params["imageSR"] == 4326 and params["f"] == "image"
        return _png()

    img, credit, problems = IM.fetch((LON, LAT, LON + 0.01, LAT + 0.01), 400, 300, "MD", tmp_path, getter)
    assert img is not None and img.dtype == np.uint8 and "NAIP" in credit
    assert "mdgeodata" in asked[0] and "nationalmap" in asked[1] and "Maryland" in problems[0]
    assert [s.id for s in IM.for_state("NY")][0] == "ny_latest" and IM.for_state(None)[0].id == "usgs_naip"


def test_a_sheet_prints_at_its_exact_scale():
    line, poly = valley(2.0)
    plan = SH.plan(line, [poly], [], (LON, LAT))
    sh = plan[1]
    lay = SH.Layers(line=line, floods={"sdf": poly}, flood_labels={"sdf": "test"},
                    locations=[{"name": "Mill Rd crossing", "kind": "road crossing", "latitude": LAT - 0.005,
                                "longitude": LON, "river_mile": 0.35}])
    fig = SH.draw_sheet(sh, plan, lay, "sdf", {"dam": "Test Dam", "nid": "XX1", "dam_lonlat": (LON, LAT)})
    ax = fig.axes[0]
    pw, ph = SH.PAGE[sh.orient]
    width_in = ax.get_position().width * pw
    span_ft = ax.get_xlim()[1] - ax.get_xlim()[0]
    assert span_ft / width_in == pytest.approx(sh.scale, rel=1e-6)
    assert (ax.get_ylim()[1] - ax.get_ylim()[0]) / (ax.get_position().height * ph) == pytest.approx(sh.scale, rel=1e-6)
    texts = " ".join(t.get_text() for a in fig.axes for t in a.texts)
    assert f"SHEET 1 OF {len(plan) - 1}" in texts and f"1 in = {sh.scale:,} ft" in texts and "Mill Rd crossing" in " ".join(
        t.get_text() for t in ax.texts)


def test_county_parcels_in_state_plane_are_read_into_wgs84(tmp_path):
    import shapefile
    from pyproj import CRS, Transformer

    md = CRS.from_epsg(2248)  # NAD83 / Maryland (ftUS)
    tr = Transformer.from_crs(4326, md, always_xy=True)
    x, y = tr.transform(LON, LAT)
    shp = tmp_path / "parcels.shp"
    with shapefile.Writer(str(shp), shapeType=shapefile.POLYGON) as w:
        w.field("ACCTID", "C")
        w.field("OWNNAME1", "C")
        w.poly([[[x, y], [x, y + 300], [x + 300, y + 300], [x + 300, y], [x, y]]])
        w.record("0601234", "SOMEONE")
    (tmp_path / "parcels.prj").write_text(md.to_wkt("WKT1_ESRI"))
    z = tmp_path / "county.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for ext in ("shp", "shx", "dbf", "prj"):
            zf.write(tmp_path / f"parcels.{ext}", f"county/parcels.{ext}")
    fc = gisfiles.read(z, (LON - 0.1, LAT - 0.1, LON + 0.1, LAT + 0.1))
    (lon0, lat0) = fc["features"][0]["geometry"]["coordinates"][0][0]
    assert lon0 == pytest.approx(LON, abs=1e-5) and lat0 == pytest.approx(LAT, abs=1e-5)
    assert gisfiles.read(z, (LON + 1, LAT + 1, LON + 2, LAT + 2))["features"] == []


def test_the_map_set_from_the_screening_corridor(researched, tmp_path):
    from openeap.eap import mapset

    run, ev = researched
    ms = mapset.build_maps(run, imagery_getter=lambda url, params: _png())
    assert ms["is_screening"] and ms["sheets"][0].kind == "index"
    pdf = ms["screening"]["pdf"]
    assert pdf.exists() and pdf.read_bytes().count(b"/Type /Page") - pdf.read_bytes().count(b"/Type /Pages") == len(ms["sheets"])
    assert {"flood_screening", "flow_path", "locations", "buildings", "sheets", "dam"} <= set(ms["layers"])
    assert "NAIP" in " ".join(ms["credits"])
    html = ms["web"].read_text()
    assert "L.map(" in html and '"Town"' in html and "basemap.nationalmap.gov" in html
    root = ET.parse(ms["qgis"]).getroot()
    names = [e.text for e in root.iter("layername")]
    assert "Screening corridor (not an inundation map)" in names and "USGS aerial imagery (NAIP)" in names
    srcs = [e.text for e in root.iter("datasource")]
    assert all((ms["qgis"].parent / s).exists() for s in srcs if s.startswith("./"))


def test_parcels_are_asked_for_only_where_no_state_service_covers_the_county(researched):
    from openeap.guide import engine as E
    from openeap.guide.catalog import load_catalog

    run, ev = researched
    req = load_catalog().get("mapping.parcels_file")
    draft = E.Draft.load(run.project.path("project.yaml"))
    st = E.assess_item(req, draft, ev)
    assert st.status == "missing" and st.ask and "no public statewide parcel service" in st.message
    ev.add(key="downstream.parcels_status", origin="derived", source="NYS Tax Parcels Public", url="https://gis.ny.gov/parcels",
           value={"covered": False, "state": "NY", "county": "Columbia", "page": "https://gis.ny.gov/parcels",
                  "service": "NYS Tax Parcels Public", "count": 0})
    st = E.assess_item(req, draft, ev)
    assert "Columbia County" in st.message and "https://gis.ny.gov/parcels" in st.message
    ev.add(key="downstream.parcels", origin="official_api", source="Maryland parcel boundaries",
           url="https://planning.maryland.gov/", value={"type": "FeatureCollection", "features": [{"type": "Feature"}]})
    st = E.assess_item(req, draft, ev)
    assert st.status == "not_needed" and not st.ask
