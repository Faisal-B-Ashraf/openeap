"""HMR-51 PMP lookup and state design flood rules (class, size, PMF fraction or percentage of a frequency flood)."""

import json
import math
from pathlib import Path

import pytest

from openeap import pmp
from openeap.guide import engine as E
from openeap.hydrology import profile_for_state, sdf_requirement
from openeap.project import Dam

EX = Path(__file__).parents[1] / "examples" / "lake_needwood"
NID = json.loads((EX / "inputs" / "nid_MD00046.json").read_text())


# ----------------------------------------------------------------------------- HMR-51


def test_hmr51_depths_fall_with_area_and_rise_toward_the_gulf():
    rockville, _, _ = pmp.at_point(39.12, -77.12)
    assert list(rockville) == list(pmp.AREAS)
    assert all(a > b for a, b in zip(rockville.values(), list(rockville.values())[1:]))
    assert 33 < rockville[10.0] < 37  # Fig 20 shows the 34 and 36 in isohyets either side of Rockville, MD
    gulf, _, _ = pmp.at_point(30.5, -91.0)
    maine, _, _ = pmp.at_point(45.5, -69.0)
    assert gulf[10.0] > rockville[10.0] > maine[10.0]
    assert gulf[10.0] <= 47.1  # the largest value printed on Fig 20


def test_small_basins_use_the_10_sq_mi_map_and_larger_ones_interpolate_on_log_scales():
    small = pmp.hmr51_24hr(39.12, -77.12, 2.0)
    by = small.by_area_in
    assert small.depth_in == round(by[10.0], 1) and small.figures == [20] and small.area_used_sqmi == 10.0
    assert any("smaller than 10 sq mi" in c for c in small.caveats())
    mid = pmp.hmr51_24hr(39.12, -77.12, math.sqrt(10 * 200))  # geometric midpoint of the 10 and 200 sq mi maps
    assert mid.figures == [20, 25]
    assert mid.depth_in == pytest.approx(math.sqrt(by[10.0] * by[200.0]), abs=0.06)
    assert "Fig 20 (10 sq mi, report p. 50) and Fig 25 (200 sq mi, report p. 55)" in mid.source


def test_stippled_appalachians_are_flagged():
    est = pmp.hmr51_24hr(42.2, -73.7, 5.0)  # Hudson valley, inside the stippled band on the HMR-51 maps
    assert est.stippled and any("Sec 1.4.2" in c for c in est.caveats())
    edge = pmp.hmr51_24hr(39.114, -77.1295, 12.8)  # Lake Needwood: just east of the dots, read on the printed maps
    assert not edge.stippled and edge.stipple_edge and any("edge of a stippled region" in c for c in edge.caveats())
    far = pmp.hmr51_24hr(33.0, -90.0, 5.0)  # Mississippi, far from the stippled regions
    assert not far.stippled and not far.stipple_edge


def test_grid_matches_an_engineers_read_of_the_printed_maps():
    """Read by eye on the 300 dpi scans (PDF pages 58 and 63), placing each dam on the printed graticule and
    interpolating between the isohyets either side; good to about 0.2 in."""
    reads = {(39.114, -77.1295): {10.0: 35.5, 200.0: 26.7},  # Lake Needwood, MD (blind)
             (42.1647222, -73.7183333): {10.0: 31.2, 200.0: 22.8}}  # Churchtown, NY (Fig 25 blind)
    for (lat, lon), want in reads.items():
        got, _, _ = pmp.at_point(lat, lon)
        for area, v in want.items():
            assert got[area] == pytest.approx(v, abs=0.25), (lat, lon, area)


def test_outside_hmr51():
    with pytest.raises(pmp.OutsideHMR51, match="105th meridian"):
        pmp.hmr51_24hr(40.0, -110.0, 10.0)
    with pytest.raises(pmp.OutsideHMR51, match="20,000"):
        pmp.hmr51_24hr(39.0, -77.0, 30000.0)


# ----------------------------------------------------------------------------- design flood rules


def _dam(**kw):
    base = dict(name="Test", latitude=42.2, longitude=-73.7, hazard_class="High", height_ft=37, crest_length_ft=400,
                normal_storage_acft=265, max_storage_acft=500, surface_area_acres=30, drainage_area_sqmi=2.0)
    return Dam(**{**base, **kw})


def test_new_york_rules_by_class_and_size():
    assert profile_for_state("New York") == "new_york_existing" and profile_for_state("NY") == "new_york_existing"
    assert profile_for_state("Maryland") is None
    r = sdf_requirement("High", "new_york_existing", _dam())
    assert r.kind == "pmf_fraction" and r.value == 0.5 and r.flow_ratio == 0.5 and r.label == "50% of the PMF"
    r = sdf_requirement("Significant", "new_york_existing", _dam())
    assert r.kind == "ari" and r.value == 100 and r.flow_ratio == 1.5 and "150% of the 100-year flood" in r.label
    small = sdf_requirement("High", "new_york", _dam())
    assert small.size == "small" and small.value == 0.5
    tall = sdf_requirement("High", "new_york", _dam(height_ft=45))
    assert tall.size == "large" and tall.value == 1.0 and "height 45 ft" in tall.size_reason
    big = sdf_requirement("High", "new_york", _dam(normal_storage_acft=1000))  # storage alone makes it large
    assert big.size == "large"
    b_small = sdf_requirement("Significant", "new_york", _dam())
    assert b_small.kind == "ari" and b_small.flow_ratio == 2.25
    assert sdf_requirement("Significant", "new_york", _dam(height_ft=40)).value == 0.4  # 40% PMF


def test_setup_picks_the_state_rule_and_asks_for_the_pmp_only_when_the_rule_needs_it(tmp_path):
    d = E.Draft.from_nid(tmp_path / "dam" / "project.yaml", "MD00046", fetch=lambda i: NID)
    E.autofill(d)
    assert d.get("hydrology.hazard_profile") == "fema_p94"  # Maryland: no state rule in OpenEAP yet
    d.record("dam.state", "New York", "user: test")
    changes = E.autofill(d)
    assert d.get("hydrology.hazard_profile") == "new_york_existing"
    assert any("Spillway design flood rule" in c for c in changes)
    assert "NYSDEC" in d.sources["hydrology.hazard_profile"]
    st = {s.req.path: s for s in E.assess(d)}
    assert st["hydrology.pmp_24hr_in"].status == "will_compute"
    assert "50% of the PMF" in st["hydrology.pmp_24hr_in"].message
    d.record("dam.hazard_class", "Significant", "user: test")  # NY Class B: 150% of the 100-year flood, no PMP
    st = {s.req.path: s for s in E.assess(d)}
    assert st["hydrology.pmp_24hr_in"].status == "not_needed" and st["hydrology.pmp_source"].status == "not_needed"
    d.record("hydrology.hazard_profile", "fema_p94", "user: engineer's choice")
    d.record("dam.state", "NY", "user: test")
    E.autofill(d)
    assert d.get("hydrology.hazard_profile") == "fema_p94"  # never overrides the engineer


def test_entered_pmp_needs_its_source_and_west_needs_a_depth(tmp_path):
    d = E.Draft.from_nid(tmp_path / "dam" / "project.yaml", "MD00046", fetch=lambda i: NID)
    E.autofill(d)
    d.record("hydrology.pmp_24hr_in", 30.0, "user: test")
    st = {s.req.path: s for s in E.assess(d)}
    assert st["hydrology.pmp_source"].status == "missing" and st["hydrology.pmp_source"].ask
    d.record("hydrology.pmp_24hr_in", None, "")
    d.sources.pop("hydrology.pmp_24hr_in", None)
    d.record("dam.longitude", -110.0, "user: test")
    st = {s.req.path: s for s in E.assess(d)}
    assert st["hydrology.pmp_24hr_in"].status == "missing" and "105th meridian" in st["hydrology.pmp_24hr_in"].message
