"""Map sheets: scale per sheet, exact print scale, imagery sources, the map set (PDF, layers, web map, QGIS
project), county parcel files and the parcels question in guided setup."""

import io
import math
import re
import types
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pytest
from shapely.geometry import LineString, Polygon, box, mapping

from openeap.eap import gisfiles, imagery as IM, sheets as SH
from openeap.gates import Status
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
        assert params["bboxSR"] == 3857 and params["imageSR"] == 3857 and params["f"] == "image"
        return _png()

    # NID gives the state's full name; the registries are keyed by its code
    img, credit, problems = IM.fetch((LON, LAT, LON + 0.01, LAT + 0.01), 400, 300, "Maryland", tmp_path, getter)
    assert img is not None and img.dtype == np.uint8 and "NAIP" in credit
    # the state service is tried twice (busy servers time out), then NAIP
    assert ["mdgeodata" in u for u in asked] == [True, True, False] and "nationalmap" in asked[2]
    assert "Maryland" in problems[0] and len(problems) == 1
    assert [s.id for s in IM.for_state("New York")][0] == "ny_latest" == IM.for_state("NY")[0].id
    assert IM.for_state(None)[0].id == "usgs_naip" and IM.for_state("Ohio")[0].id == "usgs_naip"


def test_imagery_lines_up_with_the_sheet():
    """The photo is asked for in Web Mercator with the sheet's ground shape, so a point lands at the same place
    on the photo as on the sheet, edges included (a lon/lat request came back squashed north-south)."""
    import math

    from openeap.research.downstream import Frame

    for lat in (39.1, 42.3, 47.0):
        for scale, orient in ((400, "portrait"), (600, "landscape"), (4000, "portrait")):
            sh = SH.Sheet(1, "detail", scale, orient, (-77.0, lat), 0, 1, 0, "")
            bbox, w, h = sh.imagery_request()
            x0, y0, x1, y1 = IM.mercator_box(bbox)
            assert (x1 - x0) / (y1 - y0) == pytest.approx(w / h, rel=1e-3)  # square pixels, no stretch
            gw, gh = sh.ground_ft
            fr = Frame(*sh.center)
            for fx, fy in ((0.1, 0.95), (0.9, 0.05), (0.5, 0.5)):  # points near the corners, in sheet fractions
                lon, lat_ = fr.lonlat([[(fx - 0.5) * gw, (fy - 0.5) * gh]])[0]
                mx = IM.R_MERC * math.radians(lon)
                my = IM.R_MERC * math.log(math.tan(math.pi / 4 + math.radians(lat_) / 2))
                # where the point is on the photo, as a fraction, against where the sheet draws it
                err_x = ((mx - x0) / (x1 - x0) - fx) * gw
                err_y = ((my - y0) / (y1 - y0) - fy) * gh
                assert abs(err_x) < 0.02 * scale and abs(err_y) < 0.02 * scale, (lat, scale, fx, fy, err_x, err_y)


@pytest.mark.parametrize("fmt", ["png", "jpg"])
def test_a_state_photo_that_stops_at_the_state_line_is_filled_from_naip(tmp_path, fmt):
    def getter(url, params):
        w, h = map(int, params["size"].split(","))
        a = np.zeros((h, w, 4), np.uint8)
        a[..., :3] = (40, 120, 60) if "mdgeodata" in url else (150, 90, 30)
        a[::5, :, :3] = 200
        a[..., 3] = 255
        if "mdgeodata" in url:  # the south half is outside Maryland: transparent (PNG) or white fill (JPEG)
            a[h // 2:, :, 3] = 0
            a[h // 2:, :, :3] = 255
        buf = io.BytesIO()
        import matplotlib.pyplot as plt

        if fmt == "jpg" and "mdgeodata" in url:
            plt.imsave(buf, a[..., :3], format="jpg", pil_kwargs={"quality": 95})
        else:
            plt.imsave(buf, a, format="png")
        return buf.getvalue()

    img, credit, problems = IM.fetch((LON, LAT, LON + 0.01, LAT + 0.01), 400, 300, "Maryland", tmp_path, getter)
    assert np.abs(img[61, 201].astype(int) - (40, 120, 60)).max() <= 30 and tuple(img[251, 201]) == (150, 90, 30)
    assert credit.startswith("Imagery: Maryland six-inch") and "NAIP" in credit and not problems


def test_state_names_and_codes():
    from openeap import states
    from openeap.hydrology import profile_for_state
    from openeap.research.downstream import parcel_registry

    assert states.code("New York") == "NY" == states.code("ny") and states.code("maryland") == "MD"
    assert states.code("Atlantis") is None and states.name("MD") == "Maryland"
    assert profile_for_state("New York") == profile_for_state("NY") == "new_york_existing"
    assert {"MD", "NY"} <= set(parcel_registry())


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
    pdf = ms["set"]["pdf"]
    assert pdf.exists() and pdf.read_bytes().count(b"/Type /Page") - pdf.read_bytes().count(b"/Type /Pages") == len(ms["sheets"])
    assert {"flood_screening", "flow_path", "locations", "buildings", "sheets", "dam"} <= set(ms["layers"])
    assert "NAIP" in " ".join(ms["credits"])
    html = ms["web"].read_text()
    assert "L.map(" in html and '"Town"' in html and "basemap.nationalmap.gov" in html
    assert "Leaflet 1.9.4" in html and not re.search(r"<link|<script[^>]+src|url\(images", html)  # it opens without the internet, and runs no program from somebody else's server
    assert html.count("<script") == html.count("</script>") == 2
    assert "new ResizeObserver" in html  # behind a tab it has no size at first, and it showed the whole world when the tab was opened
    root = ET.parse(ms["qgis"]).getroot()
    names = [e.text for e in root.iter("layername")]
    assert "Screening corridor (not an inundation map)" in names and "USGS aerial imagery (NAIP)" in names
    assert root.findtext("properties/SpatialRefSys/ProjectionsEnabled") == "1" and root.find("projectCrs/spatialrefsys") is not None  # without the first QGIS 3.34 passes over the second, and the flood lies in degrees beside imagery in meters
    x0, y0, x1, y1 = (float(root.findtext(f"mapcanvas/extent/{k}")) for k in ("xmin", "ymin", "xmax", "ymax"))
    (south, west), (north, east) = (tuple(math.degrees(f) for f in (2 * math.atan(math.exp(y / 6378137)) - math.pi / 2, x / 6378137)) for x, y in ((x0, y0), (x1, y1)))
    lon, lat = run.project.dam.longitude, run.project.dam.latitude
    assert west < lon < east < west + 1 and south < lat < north < south + 1
    srcs = [e.text for e in root.iter("datasource")]
    assert all((ms["qgis"].parent / s).exists() for s in srcs if s.startswith("./"))


def test_sheets_on_which_nothing_has_changed_are_not_drawn_again(researched, monkeypatch):
    """On a PC the page "Run and review" took four to six minutes at each visit, for sheets that were there already."""
    import shutil

    from openeap.eap import kept_sheets, mapset, sheets

    run, _ = researched
    drawn, real = [], sheets.draw_sheet
    monkeypatch.setattr(sheets, "draw_sheet", lambda sheet, *a, **k: drawn.append(sheet.number) or real(sheet, *a, **k))

    def build(getter=lambda url, params: _png()):
        drawn.clear()
        return mapset.build_maps(run, imagery_getter=getter)

    first = build()
    files, n = [first["set"]["pdf"], *first["set"]["images"]], len(first["sheets"])
    was = [f.stat().st_mtime_ns for f in files]
    assert len(drawn) == n == len(first["set"]["images"])
    again = build()
    assert not drawn and again["set"] == first["set"] and again["credits"] == first["credits"] and [f.stat().st_mtime_ns for f in files] == was
    files[1].write_bytes(b"somebody wrote over it")
    build()
    assert len(drawn) == n
    run.project.dam.name = "Another Dam"  # it stands on every sheet
    build()
    assert len(drawn) == n
    build()
    assert not drawn

    def no_answer(url, params):
        raise OSError("no answer")

    run.project.dam.name = "A Third Dam"
    shutil.rmtree(run.outdir / "maps" / "cache")
    for _ in range(2):  # a picture that did not come is asked for again
        assert build(no_answer)["problems"] and len(drawn) == n
    assert build()["credits"] and len(drawn) == n
    build()
    assert not drawn
    assert kept_sheets.mark(object()) == "" != kept_sheets.mark(1) != kept_sheets.mark("1") and kept_sheets.mark({"a": 1, "b": 2}) != kept_sheets.mark({"b": 2, "a": 1})  # the order can be that of drawing


def test_the_map_on_the_page_opens_on_the_flood_and_not_on_the_whole_river(researched):
    """Above the Hudson a model ends after 3.5 miles, and the river's line goes on for 14.7: the flood lay in a corner of the map, under the legend."""
    from openeap.eap import webmap

    layer = lambda *g: {"features": [{"geometry": mapping(x)} for x in g]}  # noqa: E731
    dam = types.SimpleNamespace(longitude=-73.80, latitude=41.12)
    shown = {"flow_path": layer(LineString([(-73.80, 41.12), (-73.95, 40.90)])), "flood_sdf": layer(box(-73.84, 41.10, -73.81, 41.13), Polygon()), "flood_sunny_day": layer(box(-73.83, 41.09, -73.82, 41.11))}
    assert webmap.frame(shown, dam) == [[41.09, -73.84], [41.13, -73.80]]
    first = {"flow_path": shown["flow_path"], "flood_screening": shown["flood_sdf"]}  # before HEC-RAS has run
    assert webmap.frame(first, dam) == [[40.90, -73.95], [41.13, -73.80]]
    (south, west), (north, east) = webmap.frame({}, dam)
    assert south < 41.12 < north and west < -73.80 < east


def test_impacted_and_cut_off_homes_go_from_research_to_the_sheets_the_table_and_the_gis_layers(researched):
    """Two buildings stand on the valley floor. Another is dry on the hillside, on the east end of Mill Rd, whose
    only way out is west across the creek."""
    from openeap.eap import build, mapset
    from openeap.gates import GateReport

    run, ev = researched
    net = ev.first("downstream.road_network")
    assert net["count"] >= 3 and net["high"] == "roads_high.geojson"
    assert ev.first("downstream.footprints")["count"] == 3  # the fourth is over 500 ft from the flood and its roads
    ms = mapset.build_maps(run, imagery_getter=lambda url, params: _png())
    imp = ms["impacts"]
    assert imp.screening and imp.count("impacted") == 2 and imp.people() == 12
    home, = [r for r in imp.properties if r["status"] == "access"]
    assert "Mill Rd" in home["road"] or "State Hwy 9" in home["road"]
    assert home["why"] == ["cut off"] and "roads_cut_off" in ms["layers"]
    assert {"properties", "structures", "roads_closed"} <= set(ms["layers"])
    html = ms["web"].read_text()
    assert "Properties in the corridor" in html and '"number": 1' in html
    root = ET.parse(ms["qgis"]).getroot()
    assert "Impacted and cut-off properties" in [e.text for e in root.iter("layername")]
    assert [c.get("value") for c in root.iter("category")][:2] == ["impacted", "access"]
    rows = (run.outdir / "maps" / "impacted_properties.csv").read_text().splitlines()
    assert rows[0].startswith("number,status,address") and len(rows) == 1 + len(imp.properties) + len(imp.review)
    rep = GateReport("eap")
    build._impact_gates(run, ms, rep)
    c = next(c for c in rep.checks if c.id == "eap.impacted_properties")
    assert c.status == Status.INFO and "not a flood limit yet" in c.message  # nothing to sign before HEC-RAS results
    text = str(build._impact_blocks(run, ms))
    assert "Screening only" in text and "503.1.1" in text


def test_parcels_are_asked_for_only_where_no_state_service_covers_the_county(researched):
    from openeap.guide import engine as E
    from openeap.guide.catalog import load_catalog

    run, ev = researched
    req = load_catalog().get("mapping.parcels_file")
    draft = E.Draft.load(run.project.path("project.yaml"))
    st = E.assess_item(req, draft, ev)
    assert st.status == "missing" and st.ask and "no public statewide parcel service" in st.message
    # the state has a service but it was down for maintenance: research tries again, nothing is asked
    ev.add(key="downstream.parcels_status", origin="derived", source="Maryland parcel boundaries",
           url="https://planning.maryland.gov/", value={"covered": None, "state": "Maryland", "county": "Montgomery",
                                                        "service": "Maryland parcel boundaries", "count": 0,
                                                        "note": "the service did not answer (HTTPError: 503)"})
    st = E.assess_item(req, draft, ev)
    assert st.status == "will_fetch" and not st.ask and "503" in st.message
    ev.add(key="downstream.parcels_status", origin="derived", source="NYS Tax Parcels Public", url="https://gis.ny.gov/parcels",
           value={"covered": False, "state": "NY", "county": "Columbia", "page": "https://gis.ny.gov/parcels",
                  "service": "NYS Tax Parcels Public", "count": 0})
    st = E.assess_item(req, draft, ev)
    assert "Columbia County" in st.message and "https://gis.ny.gov/parcels" in st.message
    ev.add(key="downstream.parcels", origin="official_api", source="Maryland parcel boundaries",
           url="https://planning.maryland.gov/", value={"type": "FeatureCollection", "features": [{"type": "Feature"}]})
    st = E.assess_item(req, draft, ev)
    assert st.status == "not_needed" and not st.ask


@pytest.mark.parametrize("down", [False, "one", True])
def test_research_pulls_parcels_from_the_state_service(tmp_path, monkeypatch, down):
    """The state's second server is asked when the first is down. NID gives "Maryland": the parcels come from Maryland's service, owner names left out; a service that is
    down is reported as down (research tries again), not as a state with no service."""
    import requests
    from test_research import LAT as RLAT, LON as RLON, FakeHttp, fake_nid, make_project

    from openeap.pipeline import Run
    from openeap.research.collect import collect

    fake_nid(monkeypatch)
    asked, one_down = [], down == "one"
    down = down is True

    class Http(FakeHttp):
        def get_json(self, url, params=None):
            if url.startswith(("https://geodata.md.gov/", "https://mdgeodata.md.gov/")):
                asked.append(url)
                if down or (one_down and "//geodata" in url):
                    raise requests.HTTPError("503 Server Error: Service Unavailable")
                x0, x1, y0, y1 = RLON - 0.001, RLON + 0.001, RLAT - 0.011, RLAT - 0.009
                ring = [[x0, y0], [x0, y1], [x1, y1], [x1, y0], [x0, y0]]  # clockwise: an outer ring
                return {"features": [{"attributes": {"ACCTID": "16-001", "ADDRESS": "1 MAIN ST", "OWNNAME1": "A PERSON"},
                                      "geometry": {"rings": [ring]}}]}
            return super().get_json(url, params)

    p = make_project(tmp_path, normal_pool_elev_ft=20.0, state="Maryland", county="Montgomery")
    ev = Run(p, tmp_path / "out", offline=True).evidence()
    collect(p, ev, Http(), printer=lambda s: None)
    assert asked
    st = ev.first("downstream.parcels_status")
    if down:
        assert st["covered"] is None and "503" in st["note"] and not ev.get("downstream.parcels")
        assert any("Tax parcels" in m and "503" in m for m in ev.log)
        # the map build asks again, once the service is back
        from openeap.eap import mapset
        from openeap.research import sources as S

        run = Run(p, tmp_path / "out")
        run.cache["evidence"] = ev
        monkeypatch.setattr(S, "Http", lambda **kw: Http())
        mapset.retry_parcels(run)
        assert ev.first("downstream.parcels_status")["covered"] is None and mapset.parcels_for(run)[0] is None
        down = False
        mapset.retry_parcels(run)
        assert len(ev.get("downstream.parcels_status")) == 1 and ev.first("downstream.parcels_status")["covered"] is True
        assert len(mapset.parcels_for(run)[0]["features"]) == 1
        n = len(asked)
        mapset.retry_parcels(run)
        assert len(asked) == n  # and not again once it has answered
    else:
        feats = ev.first("downstream.parcels")["features"]
        assert st["covered"] is True and len(feats) == 1 and "did not answer" not in st["note"]
        assert any("mdgeodata" in u for u in asked) is one_down
        assert feats[0]["properties"] == {"ACCTID": "16-001", "ADDRESS": "1 MAIN ST"}


@pytest.mark.parametrize("shape", ["straight", "diagonal", "bend"])
def test_neighbouring_sheets_overlap_by_a_thin_strip_and_miss_no_flood(shape):
    from shapely.geometry import LineString, box
    from shapely.geometry import shape as as_shape
    from shapely.ops import unary_union

    if shape == "straight":
        line, poly = valley()
    else:
        if shape == "diagonal":  # running southeast with bends, a 2,400 ft wide flood
            xs = np.linspace(0, 20000, 200)
            ys = -(np.linspace(0, 26000, 200) + 1500 * np.sin(np.linspace(0, 6, 200)))
        else:  # south 3 miles, back northwest 3 miles, then south-southwest, meandering, a 3,000 ft wide flood
            turns = [(0, 0), (0, -15840), (-13000, -8000), (-17000, -28000)]
            path = np.array([(x0 + u * (x1 - x0), y0 + u * (y1 - y0)) for (x0, y0), (x1, y1) in zip(turns, turns[1:])
                             for u in np.linspace(0, 1, 200, endpoint=False)])
            xs, ys = path[:, 0] + 400 * np.sin(np.linspace(0, 40, len(path))), path[:, 1]
        line = [ll(x, y) for x, y in zip(xs, ys)]
        ring = LineString(list(zip(xs, ys))).buffer(1500 if shape == "bend" else 1200).exterior.coords
        poly = {"type": "Polygon", "coordinates": [[ll(x, y) for x, y in ring]]}
    plan = SH.plan(line, [poly], [], (LON, LAT), SH.Settings())
    det = plan[1:]
    frames = [box(*s.bbox()) for s in det]
    assert all(box(*plan[0].bbox()).contains(f) for f in frames)  # the index shows every sheet's frame whole
    # no sliver page: the last sheet holds at least a third of a mile of river or zooms in to fill its page
    assert det[-1].rm_to - det[-1].rm_from >= 0.33 or det[-1].scale < max(s.scale for s in det[:-1])
    for a, b in zip(frames, frames[1:]):
        shared = a.intersection(b).area / min(a.area, b.area)
        assert 0 < shared < 0.2, shared  # they touch, for the match line, but barely
    flood = as_shape(poly)
    assert flood.difference(unary_union(frames)).area < 1e-4 * flood.area


def test_scale_bars_read_round_figures():
    for scale in (100, 300, 500, 800, 1000, 2000, 3000, 5000, 8000, 10000, 20000):
        bar = SH._nice_bar(scale)
        assert bar < 5280 and bar % 50 == 0 or bar % 5280 == 0, (scale, bar)  # feet, or whole miles
        assert 1.0 * scale <= bar <= 3.0 * scale or scale >= 10000, (scale, bar)  # about 2 inches on paper


def test_a_match_line_on_the_page_edge_still_gets_its_tag():
    import matplotlib.pyplot as plt
    from shapely.geometry import LineString

    sheet = SH.Sheet(11, "detail", 600, "landscape", (LON, LAT))
    gw, gh = sheet.ground_ft
    fig, ax = plt.subplots()
    seg = LineString([(-gw / 2 + 10, gh / 2 - 5), (gw / 2 - 10, gh / 2 - 5)])  # along the top edge
    SH._match_line(ax, sheet, ("MATCH LINE: SEE SHEET 12", "SEE SHEET 12"), seg, (0.0, gh / 2 - 5), [])
    tags = [t.get_text() for t in ax.texts]
    plt.close(fig)
    assert tags and "SEE SHEET 12" in tags[0]


def test_many_homes_zoom_the_sheets_in():
    line = [ll(0, y) for y in range(0, -25001, -500)]  # a straight river with a flood 1,000 ft wide
    poly = {"type": "Polygon", "coordinates": [[ll(-500, 0), ll(500, 0), ll(500, -25000), ll(-500, -25000), ll(-500, 0)]]}
    far = SH.plan(line, [poly], [], (LON, LAT), SH.Settings())
    rng = np.random.default_rng(3)
    homes = [tuple(ll(x, y)) for x, y in zip(rng.uniform(-450, 450, 300), rng.uniform(-14000, -8000, 300))]
    near = SH.plan(line, [poly], [], (LON, LAT), SH.Settings(), homes)

    def on(plan):
        h = np.array(homes)
        return [((h[:, 0] > b[0]) & (h[:, 0] < b[2]) & (h[:, 1] > b[1]) & (h[:, 1] < b[3])).sum() for b in (s.bbox() for s in plan[1:])]

    assert max(on(far)) > 200 and max(on(near)) <= 140  # about the limit of 120: a page shows a little past its stretch
    zoomed = [s for s in near[1:] if "numbered properties" in s.why]
    assert zoomed and max(s.scale for s in zoomed) < max(s.scale for s in far[1:])
    assert near[1].scale == far[1].scale  # no homes there, no zoom
    few = SH.plan(line, [poly], [], (LON, LAT), SH.Settings(), homes[:60])
    assert [s.scale for s in few] == [s.scale for s in far]


@pytest.mark.parametrize("seed", [100, 105, 111])
def test_a_winding_river_with_many_homes_still_gets_sheets_that_barely_overlap(seed):
    """Tight bends put a zoomed-in page inside its neighbour; the planner pulls the two apart and loses no flood."""
    import shapely
    from shapely.geometry import LineString, Polygon, mapping

    from openeap.research.downstream import Frame

    r = np.random.default_rng(seed)
    head = np.clip(np.cumsum(r.normal(0, 0.2, 400)) + r.uniform(-1, 1), -2.2, 2.2)
    xy = np.vstack([[0, 0], np.cumsum(np.column_stack([np.sin(head), -np.cos(head)]) * 180, axis=0)])
    w = np.interp(np.arange(len(xy)), np.linspace(0, len(xy), 9), r.uniform(400, 2200, 9))
    lump = shapely.union_all([LineString(xy[i:i + 2]).buffer(w[i] / 2 + 100) for i in range(len(xy) - 1)])
    flood = Polygon(lump.exterior).simplify(20)
    at = [r.integers(20, len(xy) - 20) for _ in range(9)]
    homes = np.vstack([xy[i] + r.normal(0, 1, (r.integers(20, 150), 2)) * 600 for i in at])
    plan = SH.plan([ll(*p) for p in xy], [mapping(shapely.transform(flood, lambda a: np.array([ll(*p) for p in a])))], [],
                   (LON, LAT), SH.Settings(), [tuple(ll(*p)) for p in homes])
    fr = Frame(LON, LAT)
    det = [s for s in plan if s.kind == "detail"]
    assert [s.number for s in det] == list(range(1, len(det) + 1))
    river = [s for s in det if not s.access]
    boxes = [SH._frame_box(s, fr) for s in river]
    shares = [SH._share(a, b) for i, a in enumerate(boxes) for b in boxes[:i]]
    assert max(shares) <= SH.MAX_OVERLAP, sorted(shares)[-3:]
    assert all(SH._share(a, b) > 0 for a, b in zip(boxes, boxes[1:]))  # each still joins the next
    assert flood.difference(shapely.union_all([shapely.box(*b) for b in boxes])).area < 1e-4 * flood.area
    assert all(s.rm_from < s.rm_to for s in river)


def test_a_sheet_for_the_tip_of_a_side_valley_only_is_left_out():
    """The flood runs a little way up a side valley, just past the edge of the river's sheets: a neighbour moves over and shows it."""
    import shapely
    from shapely.geometry import box

    from openeap.research.downstream import Frame

    fr = Frame(LON, LAT)
    none = np.zeros((0, 2))

    def at(no, x, y):
        return SH.Sheet(no, "detail", 600, "portrait", tuple(ll(x, y)))

    w, h = at(1, 0, 0).ground_ft
    end = 1200 - 2 * h  # the river's flood fills two sheets
    flood = shapely.union_all([box(-400, end, 400, 0), box(400, -3200, 4000, -3000)])
    pts = np.vstack([SH._flood_grid(flood), shapely.get_coordinates(shapely.segmentize(flood.boundary, 50))])
    sheets = [at(1, 0, -h / 2 + 200), at(2, w * 0.8, -3100), at(3, 0, -h * 1.5 + 900)]
    assert w / 2 < 4000 < w  # the tip is off the river's sheets, and one of them can take it
    SH._absorb(sheets, fr, pts, none, none, SH.Settings())
    assert [s.number for s in sheets] == [1, 2] and sheets[0].moved
    boxes = shapely.union_all([box(*SH._frame_box(s, fr)) for s in sheets])
    assert flood.difference(boxes).area < 1
    # a side valley too long for that keeps its sheet
    far = shapely.union_all([box(-400, end, 400, 0), box(400, -3200, w * 1.2, -3000)])
    pts = np.vstack([SH._flood_grid(far), shapely.get_coordinates(shapely.segmentize(far.boundary, 50))])
    sheets = [at(1, 0, -h / 2 + 200), at(2, w * 0.8, -3100), at(3, 0, -h * 1.5 + 900)]
    SH._absorb(sheets, fr, pts, none, none, SH.Settings())
    assert len(sheets) == 3


def test_cut_off_homes_outside_the_flood_sheets_get_their_own():
    line = [ll(0, y) for y in range(0, -25001, -500)]
    poly = {"type": "Polygon", "coordinates": [[ll(-500, 0), ll(500, 0), ll(500, -25000), ll(-500, -25000), ll(-500, 0)]]}
    rng = np.random.default_rng(4)
    street = [tuple(ll(x, y)) for x, y in zip(rng.uniform(9000, 11000, 40), rng.uniform(-13000, -12000, 40))]
    lone = [tuple(ll(-12000, -5000))]
    base = SH.plan(line, [poly], [], (LON, LAT), SH.Settings())
    plan = SH.plan(line, [poly], [], (LON, LAT), SH.Settings(), street + lone)
    extra = [s for s in plan if s.access]
    assert len(extra) == 1 and extra[0].number == len(plan) - 1 and extra[0].why == "40 properties outside the flood that lose road access and stand on no other sheet"
    assert [(s.scale, s.center) for s in plan[1:-1]] == [(s.scale, s.center) for s in base[1:]]  # the flood's sheets are as they were
    b = extra[0].bbox()
    assert all(b[0] < x < b[2] and b[1] < y < b[3] for x, y in street)
    i = plan[0].bbox()  # the index holds the new frame too
    assert i[0] < b[0] and i[2] > b[2] and i[1] < b[1] and i[3] > b[3]
    # a street beside the flood's sheets: moved off center only as far as it takes, the homes well inside the page
    beside = [tuple(ll(x, y)) for x, y in zip(rng.uniform(3300, 4000, 30), rng.uniform(-13000, -12400, 30))]
    p2 = SH.plan(line, [poly], [], (LON, LAT), SH.Settings(), beside)
    from openeap.research.downstream import Frame

    fr, last = Frame(LON, LAT), p2[-1]
    if last.access:
        f, h = SH._frame_box(last, fr), fr.xy(beside)
        assert max(SH._share(f, SH._frame_box(s, fr)) for s in p2[1:-1]) <= 0.25
        off = np.abs(h.mean(axis=0) - [(f[0] + f[2]) / 2, (f[1] + f[3]) / 2]) / [(f[2] - f[0]) / 2, (f[3] - f[1]) / 2]
        assert off.max() < 0.6, off
    many = [tuple(ll(x, y)) for x, y in zip(rng.uniform(9000, 21000, 700), rng.uniform(-20000, -8000, 700))]
    split = [s for s in SH.plan(line, [poly], [], (LON, LAT), SH.Settings(), many) if s.access]
    bb = [s.bbox() for s in split]
    off = [p for p in many if not any(c[0] < p[0] < c[2] and c[1] < p[1] < c[3] for c in bb)]
    assert len(split) > 3 and len(off) <= 5, len(off)


def test_a_property_mostly_off_the_page_gets_no_number_there():
    import matplotlib.pyplot as plt
    from shapely.geometry import MultiPolygon, box, mapping
    from shapely import transform

    from openeap.eap.impacts import Impacts
    from openeap.research.downstream import Frame

    sheet = SH.Sheet(7, "detail", 300, "landscape", (LON, LAT))
    fr, (gw, _) = Frame(LON, LAT), sheet.ground_ft
    # one piece wholly off the page, one with a 4 ft sliver on it, and one on it
    off, sliver, on = (box(-gw / 2 - 900, 0, -gw / 2 - 500, 300), box(gw / 2 - 4, 0, gw / 2 + 300, 300), box(0, 0, 200, 200))
    row = {"no": 474, "status": "impacted", "geometry": mapping(transform(MultiPolygon([off, sliver, on]), fr.lonlat))}
    lay = SH.Layers(line=[], floods={}, flood_labels={}, locations=[], impacts=Impacts(properties=[row]))
    fig, ax = plt.subplots()
    tags = SH._draw_impacts(ax, sheet, lay, fr, box(*sheet.bbox()), set())
    plt.close(fig)
    assert len(tags) == 1 and tags[0][1] == pytest.approx((0, 0, 200, 200), abs=1)


def test_a_property_number_stands_beside_its_outline_and_never_alone():
    import matplotlib.pyplot as plt
    from shapely.geometry import Polygon, box

    sheet = SH.Sheet(1, "detail", 300, "landscape", (LON, LAT))
    # a long diagonal strip: the middle of its bounds' right side is far from the strip itself
    strip = Polygon([(-900, -900), (-800, -900), (900, 700), (900, 800), (800, 800), (-900, -800)])
    fig, ax = plt.subplots()
    placed = []
    assert SH._tag_properties(ax, [(474, strip.bounds, strip)], sheet, placed) == 0
    assert len(placed) == 1 and box(*placed[0]).distance(strip) < 0.06 * 300
    # every spot beside it taken: it goes in the count of numbers without room, not somewhere else
    assert SH._tag_properties(ax, [(475, strip.bounds, strip)], sheet, [strip.buffer(60).bounds]) == 1
    plt.close(fig)


def test_a_crowded_neighborhood_that_is_cut_off_gets_one_label():
    import matplotlib.pyplot as plt
    from shapely.geometry import box

    sheet = SH.Sheet(1, "detail", 600, "landscape", (LON, LAT))
    lots = [box(x, y, x + 80, y + 80) for x in range(0, 1000, 100) for y in range(0, 600, 100)]
    far = [box(-3000 + 700 * i, -2500, -2900 + 700 * i, -2400) for i in range(5)]  # cut off too, but one by one
    wet = box(1100, 0, 1200, 100)
    tags = [(i, g.bounds, g) for i, g in enumerate([*lots, *far, wet], 1)]
    status = {t[0]: "access" for t in tags} | {len(tags): "impacted"}
    fig, ax = plt.subplots()
    placed = [(400.0, 200.0, 700.0, 400.0)]
    left, n = SH._label_neighborhoods(ax, tags, status, sheet, placed)
    assert n == 60 and [t[0] for t in left] == [61, 62, 63, 64, 65, 66]
    assert [t.get_text() for t in ax.texts] == ["60 properties: dry, road access cut off"]
    r = placed[1]
    assert box(*r).distance(box(0, 0, 980, 580)) < 100 and not box(*r).intersects(box(*placed[0]))
    assert SH._label_neighborhoods(ax, tags[:14], status, sheet, placed) == (tags[:14], 0)  # a few keep their numbers
    plt.close(fig)


def test_a_sheet_of_cut_off_homes_lists_no_limit_it_does_not_show():
    import matplotlib.pyplot as plt

    line = [ll(0, y) for y in range(0, -25001, -500)]
    poly = {"type": "Polygon", "coordinates": [[ll(-500, 0), ll(500, 0), ll(500, -25000), ll(-500, -25000), ll(-500, 0)]]}
    lay = SH.Layers(line=line, floods={"sdf": poly}, flood_labels={"sdf": "SDF BREACH LIMIT"}, locations=[], screening=False,
                    printed=["sdf"])
    for x, names in ((9000, set()), (1500, {"SDF BREACH LIMIT", "Flow path (NHDPlus)"})):  # well clear of the flood, beside it
        sheet = SH.Sheet(4, "detail", 300, "landscape", tuple(ll(x, -5000)), 0.9, 1.0, access=True)
        fig = plt.figure(figsize=SH.PAGE["landscape"])
        SH._title_block(fig, sheet, [sheet], lay, "sdf", {"dam": "Test Dam"}, "", [], {"property:access"})
        leg = fig.axes[0].get_legend()
        got = {t.get_text() for t in leg.get_texts()} if leg else set()
        assert got == names, (x, got)
        assert any("lose road access" in t.get_text() for t in fig.axes[0].texts)
        plt.close(fig)


def test_the_title_block_text_never_overlaps(researched, monkeypatch):
    """Everything on at once: long credits, all symbols, a second dam, numbered places and untagged homes."""
    import matplotlib.pyplot as plt

    from openeap.eap.impacts import Impacts

    sheet = SH.Sheet(7, "detail", 600, "portrait", (LON, LAT), 7.5, 10.0)
    part = "Validated model, miles 0.1 to 1.5 only"
    for orient in ("portrait", "landscape"):
        sheet.orient = orient
        for screening, level in ((True, ""), (False, ""), (False, "Screening model, not validated"), (False, "Model on your own data, not validated"), (False, "Validated model, against an approximate FEMA study"), (False, part)):
            lay = SH.Layers(line=[], floods={}, confirmed=level.startswith("Validated"), level=level, flood_labels={"screening": "Screening corridor", "sdf": "SDF BREACH LIMIT",
                                                              "sunny_day": "SUNNY DAY BREACH LIMIT", "sdf_no_breach": "SDF, DAM INTACT, LIMIT"},
                            locations=[], screening=screening, printed=[] if screening else ["sdf", "sunny_day", "sdf_no_breach"],
                            buildings=[{"impacted": True}], impacts=Impacts(screening=screening), parcels={"features": []},
                            rule_line="Limits required by NYSDEC TOGS 3.1.5, Class C dam",
                            cascade_line="Includes the cascade failure of Croton Falls Dam and Muscoot Dam.")
            on = {"dam", "dam:fails", "dam:holds", "road crossing", "railroad crossing", "facility", "buildings",
                  "property:impacted", "property:access", "road:closed", "road:cut"}
            fig = plt.figure(figsize=SH.PAGE[orient])
            SH._title_block(fig, sheet, [sheet], lay, "screening", {"dam": "West Branch Dam", "nid": "NY00029",
                            "parcel_credit": "Parcels: NYS Tax Parcels Public (NYS ITS Geospatial Services)"},
                            "Imagery: Maryland six-inch aerial imagery (MD iMAP), with USGS NAIP where it has no coverage",
                            [f"{k} buildings, RM {k}.{k}, a place with a long name" for k in range(2, 14)], on, untagged=27)
            r = fig.canvas.get_renderer()
            ax = fig.axes[0]
            boxes = [(t.get_text()[:40], t.get_window_extent(r)) for t in ax.texts]
            boxes += [("legend", ax.get_legend().get_window_extent(r))]
            page = ax.get_window_extent(r)
            for i, (a, p) in enumerate(boxes):
                assert p.x0 >= page.x0 and p.x1 <= page.x1 + 1 and p.y0 >= page.y0 - 1 and p.y1 <= page.y1 + 1, (orient, screening, a)
                for b, q in boxes[i + 1:]:
                    assert min(p.x1, q.x1) - max(p.x0, q.x0) <= 1 or min(p.y1, q.y1) - max(p.y0, q.y0) <= 1.5, (orient, screening, a, b)
            assert any("27 had no room here" in t.get_text() for t in ax.texts)
            said = " ".join(t.get_text() for t in ax.texts)
            grade = ("Both are approximate" if lay.confirmed else "Both are approximate and not validated") + (f" ({level[0].lower()}{level[1:].removesuffix(', not validated')})" if level else "")
            assert (f"{grade}. Road crossings" in said and "Field verify structures." in said) != screening  # the whole of it, down to its last word
            plt.close(fig)


def test_the_legend_keeps_clear_of_the_edges_of_its_box():
    """On Windows matplotlib has wider letters than here, and measures them on the grid of a screen, where they are narrower than in the PDF: on the upright sheets of a draft made on a PC the legend reached both edges of its box."""
    import matplotlib.pyplot as plt

    sheet = SH.Sheet(1, "detail", 600, "portrait", (LON, LAT), 0.0, 1.2)
    names = {"sdf": "SDF BREACH LIMIT", "sunny_day": "SUNNY DAY BREACH LIMIT", "sdf_no_breach": "SDF, DAM INTACT, LIMIT"}
    for floods in (2, 3):
        for on in ({"dam", "road crossing", "section"}, {"dam", "road crossing", "section", "goes_on", "facility", "buildings"}):
            lay = SH.Layers(line=[], floods={}, flood_labels=dict(list(names.items())[:floods]), locations=[], screening=False, printed=list(names)[:floods], buildings=[{"impacted": True}], sections=[{"datum": "NAVD88"}],
                            rule_line="Limits required by FEMA P-946, high hazard dam")
            with plt.rc_context({"font.family": "DejaVu Sans", "text.hinting": "default", "figure.dpi": 100}):
                fig = plt.figure(figsize=SH.PAGE["portrait"])
                SH._title_block(fig, sheet, [sheet], lay, "sdf", {"dam": "Test Dam", "nid": "SC00695"}, "", [], on)
                plt.rcParams["text.hinting"] = "no_hinting"  # as wide as in the PDF
                fig.set_dpi(600)
                ax, r = fig.axes[0], fig.canvas.get_renderer()
                leg, (left, right) = ax.get_legend(), sorted(ax.transData.transform((q.get_xdata()[0], 0))[0] for q in ax.lines)
                has, page = leg.get_window_extent(r), ax.get_window_extent(r)
                assert min(has.x0 - left, right - has.x1) > 0.08 * 600 and page.y0 <= has.y0 and has.y1 <= page.y1 and leg.get_texts()[0].get_fontsize() >= 5.4, (floods, sorted(on), (has.x0 - left) / 600, leg.get_texts()[0].get_fontsize())
                plt.close(fig)


def test_a_page_that_was_moved_says_what_it_holds():
    """In a draft for a dam in New Hampshire sheet 6 held river mile 7.62 to 7.65, "most zoomed-in scale that holds a mile of river"."""
    from openeap.research.downstream import Frame

    fr, st = Frame(LON, LAT), SH.Settings()
    along = np.arange(-500.0, 30000.0, 50.0)
    river = np.column_stack([np.zeros(len(along)), -along])  # straight south from the dam
    page = lambda x, y, **kw: SH.Sheet(1, "detail", 600, "portrait", tuple(ll(x, y)), 1.0, 2.0, 0, **{"why": SH.A_MILE, "moved": True, **kw})  # noqa: E731
    top = SH._frame_box(page(0, 0), fr)[3]
    whole = page(0, -9000)
    corner, fixed, still = (page(0, top - 300, **kw) for kw in ({}, {"why": "scale set in project.yaml"}, {"moved": False}))  # only the first 300 ft below the dam
    SH._moved_pages([whole, corner, fixed, still], fr, river, along, st)
    assert whole.why == SH.A_MILE and whole.rm_to - whole.rm_from == pytest.approx(2 * top / 5280, abs=0.03)
    assert (corner.rm_from, corner.rm_to) == (0.0, pytest.approx(300 / 5280, abs=0.011)) and corner.why == "moved to the part of the flood that only this sheet shows"
    assert fixed.why == "scale set in project.yaml" and fixed.rm_to == corner.rm_to and (still.rm_from, still.rm_to, still.why) == (1.0, 2.0, SH.A_MILE)
    # the end of a side valley that comes in 9,500 ft below the dam, on a page without any river: "7.6 to 9.12" miles at 100 ft to the inch, in a draft for a dam in South Carolina
    valley = np.column_stack([np.arange(0.0, 12000.0, 100.0), np.full(120, -9500.0)])
    end = page(11000, -9500, moved=False)
    SH._moved_pages([whole, end], fr, river, along, st, np.vstack([river, valley]), np.concatenate([along, np.full(120, 9500.0)]))
    assert end.miles == "1.8" and "beside the river" in end.why and whole.why == SH.A_MILE and " to " in whole.miles


def test_a_mostly_empty_sheet_zooms_in():
    """A page that another one was moved onto shows only a corner of the flood by itself: it zooms in there and loses nothing."""
    import shapely
    from shapely.geometry import box

    from openeap.research.downstream import Frame

    fr = Frame(LON, LAT)
    sheets = [SH.Sheet(1, "detail", 600, "portrait", tuple(ll(-2000, 1500))), SH.Sheet(2, "detail", 600, "portrait", tuple(ll(0, -5500)))]
    top = SH._frame_box(sheets[1], fr)[3]
    flood = box(-600, -9000, 600, top + 1500)
    pts = np.vstack([SH._flood_grid(flood), shapely.get_coordinates(shapely.segmentize(flood.boundary, 50))])
    SH._tighten(sheets, fr, pts, SH.Settings())
    a, b = (box(*SH._frame_box(s, fr)) for s in sheets)
    assert sheets[0].scale < 600 and sheets[0].moved and "zoomed in" in sheets[0].why and sheets[1].scale == 600
    assert flood.difference(a.union(b)).area < 1 and a.intersects(b)
    fixed = [SH.Sheet(1, "detail", 600, "portrait", tuple(ll(-2000, 1500)), why="scale set in project.yaml"), sheets[1]]
    SH._tighten(fixed, fr, pts, SH.Settings())
    assert fixed[0].scale == 600


def test_the_close_up_below_the_dam_stays_where_a_coarse_sheet_shows_it_too():
    """Conewango Creek Site 16a, New York: the valley opens into one so wide that its sheet, 1 in = 1,500 ft, covered the first miles once more. The close-up of the first mile was left out, and the next one moved to a corner."""
    import shapely
    from shapely.geometry import box

    from openeap.research.downstream import Frame

    fr = Frame(LON, LAT)
    none, st = np.zeros((0, 2)), SH.Settings()
    flood = shapely.union_all([box(-700, -5500, 700, 200), box(-12700, -21000, 1500, -5500), box(-12700, -5500, -8000, 200)])
    pts = np.vstack([SH._flood_grid(flood), shapely.get_coordinates(shapely.segmentize(flood.boundary, 50))])
    wide = (-5400.0, -10400.0)
    for scale, stays in ((400, True), (1000, False)):  # one at 1,000 shows little that the one at 1,500 does not
        sheets = [SH.Sheet(1, "detail", scale, "portrait", tuple(ll(0, -2600)), 0.0, 1.0), SH.Sheet(2, "detail", 1500, "portrait", tuple(ll(*wide)), 0.0, 5.0)]
        assert SH._share(*(SH._frame_box(o, fr) for o in sheets)) > (0.8 if stays else 0.4)
        for step in (SH._spread, SH._absorb):
            step(sheets, fr, pts, none, none, st)
        SH._tighten(sheets, fr, pts, st)
        assert [o.scale for o in sheets] == ([400, 1500] if stays else [1500]), scale
        if stays:
            assert not sheets[0].moved and [o.number for o in sheets] == [1, 2]
            assert flood.difference(shapely.union_all([box(*SH._frame_box(o, fr)) for o in sheets])).area < 1
            # both sheets draw the same match line, across the close-up a quarter inch above its lower edge, where the river leaves it
            river = np.array([[0.0, 0.0], [0.0, -6000.0], [-9000.0, -9000.0], [-13000.0, -1000.0]])
            sta = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(river, axis=0).T))])
            x0, y0, x1, y1 = SH._frame_box(sheets[0], fr)
            sheets[0].rm_to = -y0 / 5280
            for one, other in (sheets, sheets[::-1]):
                f2 = Frame(*one.center)
                seg, at = SH._match_geom(one, other, f2, river + f2.xy([(LON, LAT)])[0], sta, 0.0)
                a, b = np.asarray(seg.coords) - f2.xy([(LON, LAT)])[0]
                assert abs(a[1] - (y0 + 100)) < 5 and abs(b[1] - a[1]) < 1 and abs(abs(b[0] - a[0]) - (x1 - x0)) < 5
                assert abs(at[0] - f2.xy([(LON, LAT)])[0][0]) < 5


@pytest.mark.parametrize("side", [1, -1])
def test_the_name_of_the_dam_stays_on_the_sheet_and_clear_of_the_places(side):
    """Beside the edge of its sheet the dam's name ran off the page, and its mark lay on the label of the road below it."""
    import matplotlib.pyplot as plt

    sheet = SH.Sheet(1, "detail", 400, "portrait", tuple(ll(-side * 1700, -2600)), 0.0, 1.0)  # the dam stands 340 ft from the frame, less than an inch
    line = [ll(0, -y) for y in range(0, 5001, 250)]
    lay = SH.Layers(line=line, floods={"sdf": {"type": "Polygon", "coordinates": [[ll(-300, 0), ll(300, 0), ll(300, -5000), ll(-300, -5000), ll(-300, 0)]]}}, flood_labels={"sdf": "SDF BREACH LIMIT"},
                    limit_style={"sdf": {"color": "red", "style": "-", "short": "SDF breach"}}, printed=["sdf"],
                    locations=[{"name": "Walker Rd crossing", "kind": "road crossing", "latitude": ll(0, -60)[1], "longitude": LON, "river_mile": 0.01, "results": {"sdf": {"max_depth_ft": 7.7, "arrival_hr": 0.2}}},
                               {"name": "Swamp Rd crossing", "kind": "road crossing", "latitude": ll(0, -3000)[1], "longitude": LON, "river_mile": 0.57, "results": {"sdf": {"max_depth_ft": 4.7, "arrival_hr": None}}}])
    fig = SH.draw_sheet(sheet, [sheet], lay, "sdf", {"dam": "Conewango Creek Site 16a Dam", "nid": "NY00557", "dam_lonlat": (LON, LAT)})
    ax, r = fig.axes[0], fig.canvas.get_renderer()
    said = {t.get_text().split("\n")[0]: t for t in ax.texts}
    page, name = ax.get_window_extent(r), said["Conewango Creek Site 16a Dam"].get_window_extent(r)
    road = said["Walker Rd crossing"].get_window_extent(r)
    assert page.x0 <= name.x0 and name.x1 <= page.x1
    assert min(name.x1, road.x1) - max(name.x0, road.x0) <= 1 or min(name.y1, road.y1) - max(name.y0, road.y0) <= 1
    assert "SDF breach 0:10, 7.7 ft" in said["Walker Rd crossing"].get_text()
    assert said["Swamp Rd crossing"].get_text().endswith("SDF breach 4.7 ft")  # the failure adds less than 1 ft there: no time, and no dash before the depth
    plt.close(fig)


def test_the_hour_of_the_peak_is_left_out_where_the_water_still_crept_up_at_the_end_of_the_run():
    """A sunny-day failure in New York ran for 47 hours, and 19 rows of its table had their "peak" at 47:00: a stream's everyday water filling a flat valley."""
    from openeap.eap import build, sections as XS

    row = lambda rm, arrival, peak, sid="sunny_day": {"scenario": sid, "river_mile": rm, "max_depth_ft": 1.5, "arrival_hr": arrival, "peak_hr": peak, "peak_flow_cfs": 90.0, "peak_wse_ft": 10.0, "duration_hr": None}  # noqa: E731
    place = lambda name, arrival, peak: {"structure": name, "scenario": "sunny_day", "river_mile": 1.0, "max_depth_ft": 0.8, "arrival_hr": arrival, "peak_hr": peak}  # noqa: E731
    R = types.SimpleNamespace(meta={"summary": {"sunny_day": {"hours": 47.0, "breach_start_hr": 0.001}, "sdf_no_breach": {"hours": 24.0}}},
                              scenarios={"sunny_day": [row(1.0, 0.4, 0.6), row(4.0, None, 21.5), row(8.0, None, 46.98), row(9.0, 30.0, 46.98)]},
                              structures=[place("Mill Rd", None, 46.98), place("Oak Rd", None, 20.0)])
    got = [s["cases"]["sunny_day"]["peak_hr"] for s in XS.collect(R, ["sunny_day"], None)]
    assert got == [0.6, 21.5, None, 46.98]  # where the flood itself comes that late, its hour stays
    assert not XS.creeping(R, "sdf_no_breach", row(1.0, None, 23.99, "sdf_no_breach"))
    said = build._section_blocks({"sections": XS.collect(R, ["sunny_day"], None), "section_names": {"sunny_day": "Sunny-day"}})
    assert "A dash under Peak: the water still crept up there when the run ended." in said[0][1] and said[1][2][2][:3] == ["8", "-", "-"]
    table = next(b[2] for b in build._at_places(R, ["sunny_day"]) if b[0] == "table")
    assert table[0][-2:] == ["-", "-"] and table[1][-2:] == ["-", "20:00"]
    R.meta = {}  # results that somebody else has brought in tell nothing about their run
    assert XS.collect(R, ["sunny_day"], None)[2]["cases"]["sunny_day"]["peak_hr"] == 46.98
