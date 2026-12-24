"""Volumes on the dam's record that cannot be true together with its levels, and the storm's time step."""

import pytest

from openeap import volumes
from openeap.guide import engine as E
from openeap.hydrology import Reservoir
from openeap.project import Dam, Hydrology


def dam(**more):
    base = dict(name="Test Dam", latitude=39.0, longitude=-77.0, height_ft=33.0, crest_length_ft=400.0, normal_storage_acft=2110.0, max_storage_acft=2803.0, surface_area_acres=111.0,
                drainage_area_sqmi=4.0, hazard_class="High", streambed_elev_ft=0.0, crest_elev_ft=33.0, normal_pool_elev_ft=28.0)
    return Dam(**{**base, **more})


def test_sound_records_raise_no_doubt():
    assert volumes.look(dam()) == []
    assert volumes.look(dam(normal_pool_elev_ft=None)) == []
    assert volumes.look(dam(normal_storage_acft=0)) == []
    assert volumes.look(dam(normal_pool_elev_ft=11.2, stage_storage=[(0, 0), (11, 2110), (33, 2803)])) == []  # a survey says how it is


def test_a_pool_read_on_a_day_of_low_water_is_asked_about():
    """CO00363: the lidar's water stands 11 ft above the streambed, and three quarters of the reservoir's water would have to lie in the lowest third of the dam."""
    q, = volumes.look(dam(normal_pool_elev_ft=11.2, surface_area_acres=250.0))
    assert q.path == "dam.normal_pool_elev_ft" and 29 < q.value < 31
    assert "2,110 of the 2,803 acre-feet" in q.says and "lidar" in q.says
    q, = volumes.look(dam(normal_pool_elev_ft=19.1, normal_storage_acft=14620.0, max_storage_acft=20000.0, surface_area_acres=372.0, height_ft=75.0, crest_elev_ft=75.0))
    assert "39 ft deep on average" in q.says and 60 < q.value < 71


def test_one_number_for_both_volumes():
    """AR00245: 2,780 acre-feet at normal pool and at the top of the dam, with 10 ft of room between them."""
    d = dam(height_ft=53.0, crest_elev_ft=53.0, normal_pool_elev_ft=43.0, normal_storage_acft=2780.0, max_storage_acft=2780.0, surface_area_acres=139.0)
    q, = volumes.look(d)
    assert q.path == "dam.max_storage_acft" and 4200 < q.value < 4500 and "10 ft between the two" in q.says
    r = Reservoir(d)
    assert r.elev_storage(43.0) == pytest.approx(2780, rel=1e-6)  # used to be 1,830: the breach flood was a third too small
    assert r.elev_storage(53.0) == pytest.approx(q.value, rel=0.01) and r.storage_elev(2780.0) == pytest.approx(43.0)
    assert "the same storage for the top of the dam" in r.fit_note
    assert volumes.look(dam(normal_storage_acft=2780.0, max_storage_acft=2780.0, normal_pool_elev_ft=32.8)) == []  # no room to speak of


def test_one_number_for_both_volumes_does_not_put_the_pool_at_the_top_of_the_dam():
    """CT00181: 160 acre-feet at normal pool and at the top of the dam, no level on record, and a spillway 4 ft below the top. 15 of 350 dams have such a record."""
    weir = dict(name="Spillway", crest_elev_ft=15.2, length_ft=110.5, source="back-calculated from NID maxDischarge (2,456 cfs) at top of dam, C = 3.0; NID spillway type uncontrolled")
    d = dam(height_ft=19.0, crest_elev_ft=19.0, normal_pool_elev_ft=None, normal_storage_acft=160.0, max_storage_acft=160.0, surface_area_acres=20.0, outlets=[weir])
    q, = volumes.look(d)
    r = Reservoir(d)
    assert r.dam.normal_pool_elev_ft == 15.2 and "spillway crest" in r.normal_pool_assumed and "one number" in r.normal_pool_unknown and not r.normal_pool_given
    assert r.elev_storage(15.2) == pytest.approx(160.0) and r.elev_storage(19.0) == pytest.approx(q.value, rel=0.01) and q.value > 200
    r = Reservoir(dam(normal_pool_elev_ft=None, normal_storage_acft=2803.0))
    assert r.dam.normal_pool_elev_ft == pytest.approx(0.8 * 33) and "80%" in r.normal_pool_assumed


def test_a_pool_above_an_open_spillway_is_asked_about():
    """WI00824: the lidar's water stands 3.9 ft above the crest that the record's width and discharge give. The model would run off through the spillway from its first minute."""
    weir = dict(name="Spillway", crest_elev_ft=24.0, length_ft=73.0, source="record drawings")
    q, = volumes.look(dam(outlets=[weir]))
    assert (q.id, q.path, q.value) == ("intake.pool_and_spillway", "dam.normal_pool_elev_ft", 24.0) and "4.0 ft of water" in q.says
    assert [q.id for q in volumes.look(dam(outlets=[weir], stage_storage=[(0, 0), (28, 2110), (33, 2803)]))] == ["intake.pool_and_spillway"]
    assert volumes.look(dam(outlets=[{**weir, "crest_elev_ft": 27.2}])) == []
    assert volumes.look(dam(outlets=[{**weir, "source": "NID; NID spillway type controlled"}])) == [] == volumes.look(dam(outlets=[{**weir, "name": "Gated spillway"}]))  # gates hold the water


def test_guided_setup_asks_which_level_is_right(tmp_path):
    d = E.Draft({"dam": dam(normal_pool_elev_ft=11.2).model_dump(mode="json")}, tmp_path / "project.yaml")
    d.sources["dam.normal_pool_elev_ft"] = f"research: USGS 3DEP lidar, {E.AUTO}"
    d.sources["dam.max_storage_acft"] = "nid: National Inventory of Dams"
    states = {s.req.path: s for s in E.assess(d)}
    q = states["dam.normal_pool_elev_ft"]
    assert q.status == "conflict" and q.ask and q.suggestions[0].value > 29 and "Which one is right?" in q.message
    assert states["dam.max_storage_acft"].status == "done"
    E.accept_suggestion(d, q.req, q.suggestions[0])
    assert d.get("dam.normal_pool_elev_ft") == q.suggestions[0].value
    assert "worked out from the volumes on record" in d.sources["dam.normal_pool_elev_ft"]
    assert {s.req.path: s for s in E.assess(d)}["dam.normal_pool_elev_ft"].status == "done"


def test_the_level_can_be_kept_with_a_reason(tmp_path):
    d = E.Draft({"dam": dam(normal_pool_elev_ft=11.2).model_dump(mode="json")}, tmp_path / "project.yaml")
    d.sources["dam.normal_pool_elev_ft"] = f"research: USGS 3DEP lidar, {E.AUTO}"
    q = {s.req.path: s for s in E.assess(d)}["dam.normal_pool_elev_ft"]
    E.keep_value(d, q.req, "the state keeps it low until the outlet is repaired")
    assert {s.req.path: s for s in E.assess(d)}["dam.normal_pool_elev_ft"].status == "done"


@pytest.mark.parametrize("given, step", [({}, 5.0), ({"lag_hr": 2.0}, 5.0), ({"lag_hr": 0.35}, 4.0), ({"lag_hr": 0.2}, 2.0), ({"lag_hr": 0.1}, 1.0), ({"lag_hr": 0.2, "timestep_min": 5.0}, 5.0),
                                         ({"hydraulic_length_ft": 2500.0, "watershed_slope_pct": 25.0, "curve_number": 75}, 2.0)])
def test_the_storm_step_follows_the_watershed(given, step):
    """At 12 of 288 dams the usual 5 minutes were too long for the unit hydrograph."""
    assert Hydrology(**given).timestep_min == step
