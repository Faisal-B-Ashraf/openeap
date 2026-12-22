"""Which inundation limits an EAP maps, by regulator and hazard class, and how they are drawn and delivered."""

import subprocess
import sys
import types

import numpy as np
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


def test_limits_are_cleaned_conservatively():
    from shapely.geometry import Polygon, box, shape

    from openeap.eap.mapset import clean_limit
    from openeap.research.downstream import Frame

    fr = Frame(-77.0, 39.0)

    def ll(geom):  # local feet -> lon/lat
        import shapely

        return shapely.transform(geom, lambda xy: fr.lonlat(xy))

    valley = box(-300, -6000, 300, 0)
    hole = box(-20, -3020, 20, -2980)  # a 40 x 40 ft dry island
    wet = Polygon(valley.exterior, [hole.exterior])
    gap_side = box(310, -4000, 900, -3000)  # 10 ft dry gap beside the valley
    pond = box(3000, -2000, 3300, -1700)  # a separate pond far from the river
    from shapely.ops import unary_union

    g = unary_union([ll(wet), ll(gap_side), ll(pond)])
    line = fr.lonlat([[0, 0], [0, -6000]]).tolist()
    out, notes = clean_limit(g, line)
    loc = shape(out.__geo_interface__)
    import shapely

    loc = shapely.transform(loc, lambda xy: fr.xy(xy))
    assert loc.geom_type == "Polygon" and not loc.interiors  # one piece, island filled
    # nothing wet is lost and the gap is closed (1 ft allows for the lon/lat round trip)
    assert loc.covers(box(-299, -5999, 299, -1)) and loc.covers(box(302, -3900, 308, -3100))
    assert not loc.intersects(box(3050, -1950, 3250, -1750))  # the pond is gone
    assert any("ponds" in n for n in notes) and any("islands" in n for n in notes)


def test_arrival_labels_round_to_five_minutes():
    from openeap.eap.sheets import hmm

    assert hmm(0.0) == "0:00" and hmm(1.0) == "1:00" and hmm(1.24) == "1:15" and hmm(0.04) == "0:00"
    assert hmm(2.5) == "2:30" and hmm(None) == "-"


def test_location_types_get_the_right_symbol_and_dry_places_read_not_reached():
    from openeap.eap.build import _times
    from openeap.eap.sheets import map_kind

    assert map_kind("road") == map_kind("Road crossing") == map_kind("bridge") == "road crossing"
    assert map_kind("railroad crossing") == map_kind("rail") == "railroad crossing"
    assert map_kind("public facility") == map_kind("residential") == map_kind(None) == "facility"
    assert _times({"max_depth_ft": 0.0, "arrival_hr": 0.75, "peak_hr": 1.25}) == ["not reached", "not reached"]
    assert _times({"max_depth_ft": 1.4, "arrival_hr": 0.17, "peak_hr": 0.42}) == ["0:10", "0:25"]
