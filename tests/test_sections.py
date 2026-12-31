"""Cross sections with arrival times on the map sheets and in the EAP, from a results folder."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon

from openeap.eap import build, mapset
from openeap.eap import sections as XS
from openeap.pipeline import Run, stage_breach, stage_hydraulics, stage_hydrology, stage_intake
from openeap.project import Project

EX = Path(__file__).resolve().parents[1] / "examples" / "lake_needwood"


@pytest.fixture(scope="module")
def needwood(tmp_path_factory):
    dst = tmp_path_factory.mktemp("xs") / "lake"
    shutil.copytree(EX, dst, ignore=shutil.ignore_patterns("sample_output", "out"))
    run = Run(Project.load(dst / "project.yaml"), dst / "out", offline=True)
    for stage in (stage_intake, stage_hydrology, stage_breach, stage_hydraulics):
        stage(run)
    return run


def test_every_sheet_with_a_section_shows_times_and_depths_and_maps_can_be_made_twice(needwood, monkeypatch):
    drawn, draw = [], XS.draw
    monkeypatch.setattr(XS, "draw", lambda ax, sheet, *a: drawn.append((sheet.number, draw(ax, sheet, *a))) or drawn[-1][1])
    for _ in range(2):  # the second time over the files of the first
        (needwood.outdir / "maps" / "sheets_drawn.json").unlink(missing_ok=True)  # else the sheets stay, see eap/kept_sheets.py
        ms = mapset.build_maps(needwood)
    assert not [p for p in ms["problems"] if "failed" in p] and ms["set"]["pdf"].exists() and ms["gis"]
    miles = [s["river_mile"] for s in XS.collect(needwood.cache["ras"], ["sdf"], None)]
    sheets = {s.number: any(s.rm_from < m < s.rm_to for m in miles) for s in ms["sheets"] if s.kind == "detail"}  # the example's results end above the last sheet
    assert {n: bool(rm) for n, rm in drawn} == sheets and len(drawn) == 2 * len(sheets) and sum(sheets.values()) >= 4
    assert "cross_sections" in ms["layers"] and '"cross_sections"' in ms["web"].read_text() and "Cross sections" in ms["qgis"].read_text()
    blocks = build._section_blocks(ms)
    head, body = next(b[1:] for b in blocks if b[0] == "table")
    assert head[:2] == ["River mile", "Arrival (h:mm)"] and "Rise (ft)" in head and len(body) >= 3


def test_the_label_and_the_datum(needwood):
    secs = XS.collect(needwood.cache["ras"], ["sdf", "sunny_day"], 10.0)
    x = next(s for s in secs if s["river_mile"] == 4.0)
    raw = {sid: next(r for r in rows if r["river_mile"] == 4.0) for sid, rows in needwood.cache["ras"].scenarios.items()}
    assert x["datum"] == "NAVD88" and x["cases"]["sdf"]["peak_wse_ft"] == pytest.approx(raw["sdf"]["peak_wse_ft"] + 10, abs=0.06)
    assert x["cases"]["sdf"]["rise_ft"] == pytest.approx(raw["sdf"]["peak_wse_ft"] - raw["sdf_no_breach"]["peak_wse_ft"], abs=0.06)
    lines = XS.text(XS.rows(x, {"sdf": "SDF", "sunny_day": "Sunny-day"})).split("\n")
    assert lines[0].split() == ["RIVER", "MILE", "4", "SDF", "Sunny-day"] and len({len(v) for v in lines}) == 1
    assert next(v for v in lines if v.startswith("Above dam intact")).split()[-1] == "-"
    assert XS.collect(needwood.cache["ras"], ["sdf"], None)[0]["datum"] == "project datum"
    assert not any(v.startswith("Hours 1 ft up") for v in lines)  # these results do not say how long the water stays
    x["cases"]["sdf"]["duration_hr"] = 7.25
    row = next(v for v in XS.text(XS.rows(x, {"sdf": "SDF", "sunny_day": "Sunny-day"})).split("\n") if v.startswith("Hours 1 ft up"))
    assert row.split()[-2:] == ["7.2", "-"]


def test_the_eap_says_whose_results_and_what_kind_of_model(needwood):
    from types import SimpleNamespace as NS

    assert build._whose_results(needwood.cache["ras"]) == "the engineer-supplied HEC-RAS results" and build._how_drawn(needwood.cache["ras"]) == ""
    one, two = (NS(meta={"run_by": "OpenEAP", "method": m}) for m in ("1d", "2d"))
    assert "OpenEAP's own" in build._whose_results(one)
    assert "one-dimensional" in build._how_drawn(one) and "two-dimensional" in build._how_drawn(two)


def test_a_section_crosses_the_flood_at_the_river_and_not_a_pond_beside_it():
    river = np.array([[0.0, 0.0], [0.0, -10000.0]])
    flood = Polygon([(-300, 0), (300, 0), (300, -10000), (-300, -10000)]).union(Polygon([(900, -4000), (1500, -4000), (1500, -6000), (900, -6000)]))
    seg = XS.across(5000.0, river, np.array([0.0, 10000.0]), flood)
    assert sorted(seg[:, 0]) == pytest.approx([-300, 300]) and seg[:, 1] == pytest.approx([-5000, -5000])


def test_a_section_goes_on_over_a_road_bank_in_the_flood():
    river = np.array([[0.0, 0.0], [0.0, -10000.0]])
    flood = Polygon([(-300, 0), (900, 0), (900, -10000), (-300, -10000)]).difference(Polygon([(200, -20000), (260, -20000), (260, 20000), (200, 20000)]))
    seg = XS.across(5000.0, river, np.array([0.0, 10000.0]), flood)
    assert sorted(seg[:, 0]) == pytest.approx([-300, 900])


def test_a_section_does_not_run_up_a_side_valley_or_down_the_next_bend():
    """On the maps of a dam in West Virginia the line at mile 11.2 ran on through half a mile of the valley below the bend, as if its water level held there. At 31 of 177 sections of five dams it was so, most often into a side valley."""
    river, sta = np.array([[0.0, 0.0], [0.0, -10000.0]]), np.array([0.0, 10000.0])
    valley, side = Polygon([(-300, 0), (300, 0), (300, -10000), (-300, -10000)]), Polygon([(250, -4900), (4000, -4900), (4000, -5100), (250, -5100)])
    seg = XS.across(5000.0, river, sta, valley.union(side))
    assert np.hypot(*(seg[0] - seg[1])) == pytest.approx(600, rel=0.35) and min(seg[:, 0]) == pytest.approx(-300) and max(seg[:, 0]) == pytest.approx(300)
    assert LineString(seg).distance(Point(0, -5000)) < 1.0  # it still crosses the river at its mile
    # where the model ends, or at the dam, a turned line would leave the flood through that end
    wide = Polygon([(-1000, 0), (1000, 0), (1000, -10000), (-1000, -10000)])
    for mile in (9900.0, 100.0):
        seg = XS.across(mile, river, sta, wide)
        assert sorted(seg[:, 0]) == pytest.approx([-1000, 1000]) and seg[:, 1] == pytest.approx([-mile, -mile])


def test_the_base_flow_counts_in_the_volume_check(needwood):
    R = needwood.cache["ras"]
    rep = needwood.reports["hydraulics"]
    before = next(c for c in rep.checks if c.id == "hydraulics.sunny_day.volume")
    d = Path(needwood.project.root) / "ras_results"
    text = (d / "model.yaml").read_text()
    (d / "model.yaml").write_text(text + "\nsummary: {sunny_day: {inflow_acft: 50}}\n")
    try:
        after = next(c for c in stage_hydraulics(needwood).checks if c.id == "hydraulics.sunny_day.volume")
    finally:
        (d / "model.yaml").write_text(text)
        needwood.cache["ras"] = R
    assert after.value < before.value


def test_the_gate_report_prints_to_a_windows_file():
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    r = subprocess.run([sys.executable, "-c", "from openeap.cli import ICON, click; click.echo(ICON['SIGNOFF'] + ' SIGNOFF')"], env=env, capture_output=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split()[-1] == b"SIGNOFF"


def test_sections_and_outlined_properties_share_a_sheet(needwood, monkeypatch):
    """The full map set of a finished project: results at the river miles and impacted homes on the same pages."""
    from shapely.geometry import mapping, shape

    from openeap.eap.impacts import Impacts

    def homes(run, floods, line, *a):
        rows = []
        for no, (x, y) in enumerate(line[:: max(len(line) // 40, 1)], 1):
            g = shape(floods["sdf"]).representative_point() if no == 1 else None
            x, y = (g.x, g.y) if g is not None else (x, y)
            rows.append({"no": no, "status": "impacted", "address": f"{no} Mill Rd", "city": "", "road": "Mill Rd", "parcels": [], "buildings": 1, "impacted": 1,
                         "cut_off": 0, "surrounded": 0, "cases": ["sdf"], "why": [], "people": 3, "use": ["Residential"], "river_mile": 0.1 * no,
                         "longitude": x, "latitude": y, "geometry": mapping(Polygon([(x, y), (x + 3e-4, y), (x + 3e-4, y + 3e-4), (x, y + 3e-4)]))})
        return Impacts(properties=rows, structures=[{"property": r["no"], "status": "impacted", "cases": ["sdf"], "surrounded": False, "why": "", "id": r["no"], "occ": "Residential",
                                                     "pop": 3, "longitude": r["longitude"], "latitude": r["latitude"], "river_mile": r["river_mile"], "geometry": r["geometry"]}
                                                    for r in rows], cases=["sdf"], has_roads=True)

    monkeypatch.setattr(mapset, "impacts_for", homes)
    ms = mapset.build_maps(needwood)
    assert not [p for p in ms["problems"] if "failed" in p] and ms["set"]["pdf"].exists() and "properties" in ms["layers"]


def test_the_end_of_the_model_is_marked_and_checked(needwood, monkeypatch):
    from types import SimpleNamespace as NS

    from openeap.eap import sheets as SH
    from openeap.gates import GateReport, Status
    from openeap.hec import longer
    from openeap.pipeline import _model_end

    drawn, tag = [], SH._match_line
    monkeypatch.setattr(SH, "_match_line", lambda ax, sheet, tags, *a: drawn.append((sheet.number, tags[0])) or tag(ax, sheet, tags, *a))
    ms = mapset.build_maps(needwood)
    end = next(float(n.split("river mile ")[1].split(" because")[0]) for n in ms["notes"] if "limits end" in n)
    assert 5.0 < end < 7.0
    marks = [(n, t) for n, t in drawn if "MODEL ENDS" in t]
    assert marks and all(f"RIVER MILE {end:.1f}" in t for _, t in marks) and marks[0][0] == max(s.number for s in ms["sheets"] if not s.access)

    def check(sdf, intact, sunny):
        rep = GateReport(stage="hydraulics")
        one = lambda wse, arr=None: [{"river_mile": 0.0, "peak_wse_ft": 50.0}, {"river_mile": 14.5, "peak_wse_ft": wse, "arrival_hr": arr}]  # noqa: E731
        _model_end(rep, NS(meta={"run_by": "OpenEAP"}, scenarios={"sdf": one(sdf, 3.0), "sdf_no_breach": one(intact), "sunny_day": one(5.0, sunny)}), 2.0)
        return rep.checks[0]

    fine, far = check(10.0, 9.0, None), check(14.1, 9.0, 4.0)
    assert fine.status == Status.PASS and "goes far enough" in fine.message and "adds 1.0 ft to the design flood" in fine.message and longer.RULE in fine.message
    assert far.status == Status.WARN and far.headline == "The model ends too early" and "still raises the design flood by 5.1 ft and the sunny-day flood still raises the river by 1 ft or more" in far.message
    assert "Extend the HEC-RAS model further down" in far.message and longer.RULE in far.message and longer.SUNNY_ENDS in far.message

    from openeap.hec.large_river import LargeRiver

    def at_river(brings):
        rep = GateReport(stage="hydraulics")
        one = lambda wse, q, arr=None: [{"river_mile": 0.0, "peak_wse_ft": 50.0, "peak_flow_cfs": q}, {"river_mile": 2.7, "peak_wse_ft": wse, "peak_flow_cfs": q, "arrival_hr": arr}]  # noqa: E731
        runs = {"sdf": one(14.0, 20000.0 + brings, 3.0), "sdf_no_breach": one(9.0, 20000.0), "sunny_day": one(5.0, 4000.0, 4.0)}
        _model_end(rep, NS(meta={"run_by": "OpenEAP"}, scenarios=runs), 2.0, LargeRiver("the Savannah River", 2.51, 2.7, 7127.0, 9265.0, 10400.0))
        return rep.checks[0]

    good, bad = at_river(11000.0), at_river(60000.0)
    assert good.status == Status.PASS and "the Savannah River (7,127 sq mi)" in good.message and "11,000 cfs" in good.message
    assert bad.status == Status.WARN and "The model was to end here because the stream runs into the Savannah River" in bad.message and "60,000 cfs, more than the Savannah River is sure to hold" in bad.message


def test_a_flood_that_ends_inside_the_model_is_not_called_the_models_end(needwood, monkeypatch):
    """The sheet of a dam in South Carolina said "HEC-RAS model ends here: the flood goes on" at a closed road that held all of the water back. The model went on for another 1.6 miles."""
    from openeap.eap import sheets as SH

    R, drawn, tag = needwood.cache["ras"], [], SH._match_line
    monkeypatch.setattr(SH, "_match_line", lambda ax, sheet, tags, *a: drawn.append(tags[0]) or tag(ax, sheet, tags, *a))
    monkeypatch.setattr(R, "scenarios", {sid: [*rows, *({**rows[-1], "river_mile": m, "max_depth_ft": 0.0, "arrival_hr": None, "peak_hr": 0.0, "peak_flow_cfs": 0.0} for m in (6.6, 7.4, 8.2, 9.0))] for sid, rows in R.scenarios.items()})
    wet = R.scenarios["sdf"][-5]["river_mile"]
    monkeypatch.setattr(R, "roads", [dict(road="Mill Rd", river_mile=wet + 0.3, scenario="sdf", what="blocked: water gets past only by running over it", level_above_ft=40.0, level_below_ft=20.0, bed_above_ft=18.0,
                                           bed_fall_ft=1.0, over_road_ft=0.0, road_ft=42.0)])
    ends = lambda ms: [n for n in ms["notes"] if "limits end at river mile" in n]  # noqa: E731
    ms = mapset.build_maps(needwood)
    said, = ends(ms)
    assert "where Mill Rd holds the flood back. The HEC-RAS model has this road blocked, and goes on to river mile 9.0. Where the road's bridge or culvert stays open, the flood goes on" in said
    assert [t for t in drawn if "MATCH" not in t] == ["MILL RD HOLDS THE FLOOD BACK: BLOCKED IN THIS MODEL"]
    # the places that the flood does not reach have no time and no level
    dry = next(x for x in ms["sections"] if x["river_mile"] == 9.0)["cases"]["sdf"]
    assert dry["max_depth_ft"] == 0.0 and dry["peak_hr"] is None and dry["peak_wse_ft"] is None and dry["rise_ft"] is None
    box = XS.rows(next(x for x in ms["sections"] if x["river_mile"] == 9.0), {"sdf": "SDF", "sunny_day": "Sunny-day"})
    assert ["Depth, ft", "dry", "dry"] in box and not any(r[0].startswith(("Peak, h", "Highest")) for r in box)
    head, body = next(b[1:] for b in build._section_blocks(ms) if b[0] == "table")
    row = dict(zip(head, next(r for r in body if r[0] == "9")))
    assert row["Depth (ft)"] == "dry" and row["Peak (h:mm)"] == row["Rise (ft)"] == "-" and row[next(h for h in head if h.startswith("Highest"))] == "-"
    # no road there: the flood ends by itself, and the sheets mark nothing
    monkeypatch.setattr(R, "roads", [])
    drawn.clear()
    (needwood.outdir / "maps" / "sheets_drawn.json").unlink(missing_ok=True)
    said, = ends(mapset.build_maps(needwood))
    assert "The HEC-RAS model goes on to river mile 9.0, but further down its flood is too shallow or too narrow to be drawn" in said and not [t for t in drawn if "MATCH" not in t]


def test_the_draft_names_the_incremental_rise(needwood, monkeypatch):
    from openeap.eap import build
    from openeap.hec import longer

    monkeypatch.setitem(needwood.cache, "maps", {"sections": []})
    said = " ".join(b[1] for b in build.default_sections(needwood)["maps"] if b[0] == "p")
    assert "The incremental rise is how much higher the design flood gets because the dam fails" in said and longer.falls(longer.rises(needwood.cache["ras"].scenarios)) in said and longer.RULE in said
    monkeypatch.setitem(needwood.cache, "maps", {"sections": [], "is_screening": True})
    assert "The incremental rise is" not in " ".join(str(b[1]) for b in build.default_sections(needwood)["maps"])


def test_where_a_limit_is_no_shore_the_map_and_the_checks_say_that_the_flood_goes_on(needwood, monkeypatch):
    """A 1D model follows a flood up a side valley for 5,000 ft. At a dam in Ohio the map ended it there in a clean curve, as if that were the shore."""
    import json

    from openeap.eap import sheets as SH
    from openeap.gates import GateReport, Status
    from openeap.hec import ras
    from openeap.pipeline import _goes_on

    R = needwood.cache["ras"]
    g = SH._geoms(R.inundation["sdf"])[0]
    ring = np.array(max(getattr(g, "geoms", [g]), key=lambda x: x.area).exterior.coords)
    k = len(ring) // 3
    line = [[float(x), float(y)] for x, y in ring[k:k + 40]]
    cut = lambda sid, rise, long: {"type": "Feature", "properties": {"scenario": sid, "depth_ft": 9.0, "rise_ft": rise, "length_ft": long, "river_mile": 1.2},  # noqa: E731
                                   "geometry": {"type": "LineString", "coordinates": line}}
    monkeypatch.setattr(R, "goes_on", {"sdf": [cut("sdf", 0.4, 900)], "sdf_no_breach": [cut("sdf_no_breach", None, 950)]})
    legends, block = [], SH._title_block
    monkeypatch.setattr(SH, "_title_block", lambda *a: legends.append(a[8]) or block(*a))
    ms = mapset.build_maps(needwood)
    assert any("Beside river mile 1.2 the limits end at a dark dashed line" in n for n in ms["notes"])
    assert any("goes_on" in x for x in legends)  # in the legend of the sheet that shows it
    f, = json.loads(ms["layers"]["model_ends"].read_text())["features"]
    assert f["properties"]["failure_adds_ft"] == 0.4 and f["properties"]["depth_ft"] == 9.0

    def check(**goes_on):
        rep = GateReport(stage="hydraulics")
        _goes_on(rep, ras.RasResults({"method": "1d"}, scenarios={s: [] for s in ("sunny_day", "sdf", "sdf_no_breach")}, goes_on=goes_on), 2.0)
        return rep.checks

    assert check() == [] and check(sdf_no_breach=[cut("sdf_no_breach", None, 950)]) == []
    small, = check(sdf=[cut("sdf", 0.4, 900)])
    assert small.status == Status.PASS and "0.4 ft, near river mile 1.2" in small.message
    large, = check(sdf=[cut("sdf", 0.4, 900)], sunny_day=[cut("sunny_day", None, 900)])  # all of a fair-weather flood comes from the failure
    assert large.status == Status.WARN and "At 1 place " in large.message and "9.0 ft" in large.message and "2D model follows it all the way" in large.message


def test_the_limits_stop_on_the_straight_line_between_the_ends_of_the_last_section(tmp_path):
    """The flood between two cross sections is drawn from end to end. The last one in Michigan has bends, and stood up to 350 ft inside the flood that ends on it."""
    import json
    from types import SimpleNamespace

    bent, f = [[-85.0, 42.0], [-85.01, 42.0], [-85.02, 42.01]], tmp_path / "hec" / "ras" / "layout.geojson"
    f.parent.mkdir(parents=True)

    def end(*names):
        parts = [{"type": "Feature", "properties": {"name": n}, "geometry": {"type": "LineString", "coordinates": bent}} for n in names]
        f.write_text(json.dumps({"type": "FeatureCollection", "features": parts}))
        return mapset.own_end(SimpleNamespace(outdir=tmp_path))

    assert end("Dam", "Downstream end", "Cross section at river mile 2.20") == [bent[0], bent[-1]]
    assert end("Dam", "Downstream end") == bent and end("Dam") == []  # the lower edge of a 2D area


def test_the_line_at_the_end_of_the_model_is_its_last_cross_section():
    """In West Virginia the last cross section stands turned, from high ground to high ground. A line square to the stream said "HEC-RAS model ends here" through the middle of the flood."""
    import matplotlib.pyplot as plt
    import shapely
    from shapely.geometry import Point, Polygon, mapping

    from openeap.eap import sheets as SH

    fr = SH.Frame(-79.0, 38.0)
    far = lambda *xy: [[float(a), float(b)] for a, b in fr.lonlat(np.array(xy, float))]  # noqa: E731
    river = np.array([[0.0, 0.0], [0.0, 6000.0]])  # to the north
    last = [(-500.0, 5000.0), (0.0, 5000.0), (2000.0, 5700.0)]  # with one end turned up the page
    flood = Polygon([(-400, 0), (400, 0), (1800, 5600), *[(x, y - 5.0) for x, y in last[::-1]][1:2], (-400, 4995)])
    sheet = SH.Sheet(2, "detail", 1000, "portrait", (-79.0, 38.0 + 5000 / fr.ky))
    here = SH.Frame(*sheet.center)
    lay = SH.Layers(line=far(*river), floods={"sdf": mapping(shapely.transform(flood, fr.lonlat))}, flood_labels={}, locations=[], printed=["sdf"], model_end=5000 / 5280, end_line=far(*last))
    lxy = here.xy(lay.line)
    draw = lambda: SH._model_end(sheet, lay, here, lxy, np.array([0.0, 6000.0]), 0.0)  # noqa: E731
    line, at = draw()
    ends = np.asarray(line.coords)
    assert len(ends) == 3 and at == pytest.approx((0.0, 0.0), abs=2.0) and ends[1] == pytest.approx((0.0, 0.0), abs=2.0)
    assert ends[0] == pytest.approx((-440.0, 0.0), abs=15.0) and ends[2][0] == pytest.approx(1840.0, abs=30.0) and ends[2][1] == pytest.approx(ends[2][0] * 0.35, abs=5.0)
    ax = plt.figure().gca()
    SH._match_line(ax, sheet, ("HEC-RAS MODEL ENDS HERE", "ENDS"), line, at, [], "#212121")
    drawn, tag = ax.lines[0].get_xydata(), ax.texts[0]
    assert drawn == pytest.approx(ends) and Point(tag.get_position()).distance(line) < 300 and tag.get_rotation() == pytest.approx(np.degrees(np.arctan(0.35)), abs=0.5)  # beside its long piece
    plt.close("all")
    for away in (dict(end_line=[]), dict(end_line=far((-500.0, 2000.0), (500.0, 2000.0))), dict(end_road="Mill Rd")):  # not known, another place, or a road inside the model holds the flood back
        lay.end_line, lay.end_road = away.get("end_line", far(*last)), away.get("end_road", "")
        a, b = np.asarray(draw()[0].coords)
        assert a[1] == pytest.approx(b[1], abs=1.0)
