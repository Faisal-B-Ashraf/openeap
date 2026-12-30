"""Which inundation limits an EAP maps, by regulator and hazard class, and how they are drawn and delivered."""

import subprocess
import sys
import types

import pytest
import yaml

from openeap.eap import scenarios as S
from openeap.gates import Status
from openeap.pipeline import Run, stage_breach, stage_hydraulics, stage_hydrology, stage_intake
from openeap.project import Project


def _p(state, hazard, rule="auto", scenarios=None):
    return types.SimpleNamespace(dam=types.SimpleNamespace(state=state, hazard_class=hazard),
                                 mapping=types.SimpleNamespace(rule=rule, scenarios=scenarios))


def test_the_rule_follows_the_state_and_hazard_class():
    ny_c = S.rule_for(_p("New York", "High"))  # Class C: TOGS 3.1.3 asks for all three limits
    assert ny_c.id == "nysdec" and set(ny_c.required) == {"sdf", "sunny_day", "sdf_no_breach"}
    assert "TOGS 3.1.3" in ny_c.source and "C-11" in ny_c.ref and ny_c.gis["epsg"] == 26918
    ny_b = S.rule_for(_p("NY", "Significant"))  # Class B: the rainy-day break only
    assert ny_b.required == ["sdf"] and "150% of the" in ny_b.ref
    md = S.rule_for(_p("Maryland", "High"))
    assert md.id == "mde" and md.required == ["sdf", "sunny_day"] and md.optional == ["sdf_no_breach"]
    oh = S.rule_for(_p("Ohio", "High"))
    assert oh.id == "federal" and "P-946" in oh.source and "no state rule" in oh.picked_by
    assert S.rule_for(_p("Maryland", "High", rule="ferc")).id == "ferc"  # a FERC-licensed dam
    own = S.rule_for(_p("New York", "High", scenarios=["sdf"]))
    assert own.overridden and own.required == ["sdf"]
    # every rule cites its source, and every scenario it names is defined
    cfg = S.config()
    for rid, r in cfg["rules"].items():
        assert r["source"] and r["url"].startswith("https://")
        for cls in r["classes"].values():
            assert cls["ref"] and all(s in cfg["scenarios"] for s in cls["required"] + cls.get("optional", []))


def _example_with_results(example, state=None):
    if state:
        y = yaml.safe_load((example / "project.yaml").read_text())
        y["dam"]["state"] = state
        (example / "project.yaml").write_text(yaml.safe_dump(y))
    r = Run(Project.load(example / "project.yaml"), example / "out", offline=True)
    for f in (stage_intake, stage_hydrology, stage_breach):
        f(r)
    r.save()
    subprocess.check_call([sys.executable, str(example / "make_synthetic_ras_results.py"),
                           str(example / "out" / "calc_record.json"), str(example / "ras_results")])
    return r


def test_a_new_york_class_c_dam_needs_the_dam_intact_limit_too(example):
    r = _example_with_results(example, state="New York")
    (example / "ras_results" / "inundation_sdf_no_breach.geojson").unlink()
    rep = stage_hydraulics(r)
    ids = {c.id: c for c in rep.checks}
    assert ids["hydraulics.map_rule"].status == Status.INFO and "TOGS 3.1.3" in ids["hydraulics.map_rule"].message
    assert ids["hydraulics.sdf_no_breach.inundation_map"].status == Status.FAIL


def test_the_required_plans_show_before_any_results(example):
    y = yaml.safe_load((example / "project.yaml").read_text())
    y["dam"]["state"] = "New York"
    y.pop("ras_results_dir", None)
    (example / "project.yaml").write_text(yaml.safe_dump(y))
    r = Run(Project.load(example / "project.yaml"), example / "out", offline=True)
    for f in (stage_intake, stage_hydrology, stage_breach):
        f(r)
    ids = {c.id: c for c in stage_hydraulics(r).checks}
    assert "TOGS 3.1.3" in ids["hydraulics.map_rule"].message and "Class C" in ids["hydraulics.map_rule"].message
    assert ids["hydraulics.results"].status == Status.FAIL and "SDF, dam intact" in ids["hydraulics.results"].message


def test_maryland_maps_the_two_breach_limits(example):
    r = _example_with_results(example)  # the worked example is in Maryland
    rep = stage_hydraulics(r)
    assert not rep.failures, [c.message for c in rep.failures]
    assert "MDE" in {c.id: c for c in rep.checks}["hydraulics.map_rule"].message or \
        "Maryland" in {c.id: c for c in rep.checks}["hydraulics.map_rule"].message


def test_one_sheet_set_carries_every_required_limit(example):
    from openeap.eap import mapset

    r = _example_with_results(example, state="New York")
    stage_hydraulics(r)
    ms = mapset.build_maps(r)
    assert not ms["is_screening"] and ms["set"]["pdf"].name == "inundation_maps.pdf" and ms["set"]["pdf"].exists()
    assert set(ms["printed"]) == {"sdf", "sunny_day", "sdf_no_breach"} and ms["printed"][0] == "sdf"  # largest first
    names = {p.name for p in ms["set"]["images"]}
    assert "maps_index.jpg" in names and "maps_sheet01.jpg" in names
    # the limits as shapefiles in UTM zone 18, NAD83 (TOGS 3.1.3 for Class C)
    import shapefile
    from pyproj import CRS

    shp = example / "out" / "maps" / "gis" / "sdf_limit.shp"
    assert shp.exists() and CRS.from_wkt(shp.with_suffix(".prj").read_text()).to_epsg() == 26918
    with shapefile.Reader(str(shp)) as rd:
        x0, y0, x1, y1 = rd.bbox
        assert 300_000 < x0 < x1 < 340_000 and 4_320_000 < y0 < y1 < 4_340_000  # metres, near Rockville MD
        assert rd.record(0)["SCENARIO"] == "sdf" and rd.record(0)["AREA_AC"] > 0
    # web map and QGIS carry each limit with its own style
    html = ms["web"].read_text()
    assert "SDF, dam intact limit" in html and "#00e5ff" in html
    assert "flood_sdf_no_breach" in ms["qgis"].read_text()


def test_a_maryland_map_keeps_the_dam_intact_limit_for_the_gis_only(example):
    from openeap.eap import mapset

    r = _example_with_results(example)
    stage_hydraulics(r)
    ms = mapset.build_maps(r)
    assert set(ms["printed"]) == {"sdf", "sunny_day"} and "sdf_no_breach" in ms["limits"]
    assert (example / "out" / "maps" / "gis" / "sdf_no_breach_limit.shp").exists()


def _flood(*wet, dry=(), buildings=(), streets=(), **kw):
    """clean_limit on shapes in feet around the river x = 0, y = 0 to -6000."""
    import shapely
    from shapely.geometry import LineString, box

    from openeap.eap.limits import clean_limit
    from openeap.research.downstream import Frame

    fr = Frame(-77.0, 39.0)
    ll = lambda g: shapely.transform(g, lambda xy: fr.lonlat(xy))  # noqa: E731
    g = shapely.union_all([box(*w) for w in wet])
    for h in dry:
        g = g.difference(box(*h))
    c = clean_limit(ll(g), fr.lonlat([[0, 0], [0, -6000]]).tolist(), [ll(box(*b)) for b in buildings], [ll(LineString(s)) for s in streets], **kw)
    return shapely.transform(c.geom, lambda xy: fr.xy(xy)), c


VALLEY = (-300, -6000, 300, 0)


def test_limits_are_cleaned_conservatively():
    from shapely.geometry import box

    out, c = _flood(VALLEY, (310, -4000, 900, -3000), (3000, -2000, 3300, -1700), dry=[(-20, -3020, 20, -2980)])
    assert out.geom_type == "Polygon" and not out.interiors  # one piece, the 40 ft island filled, the pond far off gone
    # nothing wet is lost and the 10 ft gap is closed
    assert out.covers(box(-295, -5995, 295, -5)) and out.covers(box(302, -3900, 308, -3100))
    assert any("ponds" in n for n in c.notes) and any("island" in n for n in c.notes) and any("gaps" in n for n in c.notes)
    assert {x["what"] for x in c.changes} >= {"pond off the flow path", "dry island filled", "dry gap closed"}
    assert sum(x["acres"] for x in c.changes) == pytest.approx((out.area - (600 * 6000 - 1600 + 590 * 1000 + 300 * 300)) / 43560, abs=0.05)


def test_the_clean_line_keeps_every_building_the_model_reaches_and_takes_in_no_other():
    from shapely.geometry import box

    ditch, patch, pond = (290, -1010, 700, -1000), (500, -5000, 560, -4960), (3000, -2000, 3040, -1960)  # 10 ft wide; 0.06 ac; 0.04 ac
    gap = (310, -4000, 900, -3000)  # wet, behind 10 ft of dry ground
    out, c = _flood(VALLEY, ditch, patch, pond, gap)
    assert not out.intersects(box(330, -1010, 700, -1000)) and not out.intersects(box(*patch)) and not out.intersects(box(*pond))
    assert len(c.notes) == 3
    creek, puddle = (-50, -6000, 50, 0), (80, -3000, 160, -2920)  # 0.15 ac, 30 ft from the flood
    out, c = _flood(creek, puddle)
    assert not out.intersects(box(*puddle)) and "patches" in c.notes[0]
    assert _flood(creek, puddle, buildings=[(150, -2930, 190, -2900)])[0].intersects(box(*puddle))
    homes = [(690, -1020, 720, -990), (555, -4970, 590, -4940), (3035, -1990, 3060, -1970), (302, -3500, 308, -3490)]
    out, c = _flood(VALLEY, ditch, patch, pond, gap, buildings=homes)
    assert [out.intersects(box(*h)) for h in homes] == [True, True, True, False]  # the last one stands dry in the gap
    assert out.intersects(box(302, -3900, 308, -3600)) is False or not out.interiors  # and no ring is drawn around it
    street = [(400, -1100), (400, -900)]
    assert _flood(VALLEY, ditch, streets=[street])[0].intersects(box(395, -1008, 405, -1002))


def test_a_home_is_not_ringed_by_closing_a_gap():
    from shapely.geometry import box

    # two arms of the flood leave a 10 ft way out for the home between them: it is not surrounded, before or after
    arms = [VALLEY, (300, -2000, 900, -1900), (300, -1600, 900, -1500), (800, -1900, 900, -1755), (800, -1745, 900, -1600)]
    home = (500, -1760, 540, -1740)
    out, _ = _flood(*arms, buildings=[home])
    assert not out.interiors and not out.intersects(box(*home))
    out, _ = _flood(*arms)  # nobody there: filled
    assert out.covers(box(400, -1800, 700, -1700)) and not out.interiors


def test_a_large_island_can_stay_dry():
    from shapely.geometry import box

    hill = (-200, -4000, 200, -3000)  # 9 ac
    assert _flood(VALLEY, dry=[hill])[0].covers(box(*hill))
    out, c = _flood(VALLEY, dry=[hill, (-20, -1020, 20, -980)], island_ac=1.0)
    assert not out.intersects(box(-190, -3990, 190, -3010)) and out.covers(box(-20, -1020, 20, -980)) and "1 dry island " in c.notes[0]


def test_arrival_labels_round_to_five_minutes():
    from openeap.eap.sheets import hmm

    assert hmm(0.0) == "0:00" and hmm(1.0) == "1:00" and hmm(1.24) == "1:15" and hmm(0.04) == "0:00"
    assert hmm(2.5) == "2:30" and hmm(None) == "-"
    assert hmm(-6.83) == "-6:50" and hmm(-0.08) == "-0:05" and hmm(-1.0) == "-1:00" and hmm(-0.02) == "0:00"  # before the breach: they read -7:10 and -1:55


def test_location_types_get_the_right_symbol_and_dry_places_read_not_reached():
    from openeap.eap.build import _times
    from openeap.eap.sheets import map_kind

    assert map_kind("road") == map_kind("Road crossing") == map_kind("bridge") == "road crossing"
    assert map_kind("railroad crossing") == map_kind("rail") == "railroad crossing"
    assert map_kind("public facility") == map_kind("residential") == map_kind(None) == "facility"
    assert _times({"max_depth_ft": 0.0, "arrival_hr": 0.75, "peak_hr": 1.25}) == ["not reached", "not reached"]
    assert _times({"max_depth_ft": 1.4, "arrival_hr": 0.17, "peak_hr": 0.42}) == ["0:10", "0:25"]


def test_backwater_the_river_feeds_stays_on_the_map():
    import shapely
    from shapely.geometry import box

    from openeap.research.downstream import Frame

    fr = Frame(-77.0, 39.0)
    ll = lambda g: shapely.transform(g, lambda xy: fr.lonlat(xy))  # noqa: E731
    behind, pond = box(600, -4000, 900, -3000), box(3000, -2000, 3300, -1700)
    out, c = _flood(VALLEY, behind.bounds, pond.bounds, fed=[ll(box(*VALLEY)), ll(behind)])
    assert out.covers(behind.buffer(-5)) and not out.intersects(pond.buffer(-5))
    assert any("the river does not feed (2.1 ac)" in n for n in c.notes)
