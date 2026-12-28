import numpy as np
import pytest

from openeap.data.atlas14 import parse_csv
from openeap.hydrology import (Reservoir, balanced_storm, route, scs_excess, scs_lag_hr, scs_storm,
                               scs_unit_hydrograph, sdf_requirement)
from openeap.plain import Said
from openeap.project import Dam, Outlet

from conftest import EX


@pytest.fixture
def ddf():
    return parse_csv((EX / "inputs" / "atlas14_39.114_-77.1295.csv").read_text())


def test_atlas14_parse(ddf):
    assert ddf.aris == [1, 2, 5, 10, 25, 50, 100, 200, 500, 1000]
    assert ddf.depth(100, 24.0) == 8.34
    assert ddf.depth(1000, 1 / 12) == 0.901


def test_the_lag_equation_takes_curve_numbers_from_50_to_95_only():
    """NEH 630 Ch. 15, p. 15-6. Of 350 dams 23 have a smaller one, and their design floods came out up to 29% too small, because the lag was up to 1.7 times too long."""
    lag = lambda cn: scs_lag_hr(10_000, cn, 4.0)  # noqa: E731
    assert lag(75) == pytest.approx(10_000**0.8 * (1000 / 75 - 9) ** 0.7 / (1900 * 2))
    assert lag(31) == lag(50) > lag(51) and lag(98) == lag(95) < lag(94)


def test_balanced_storm_preserves_depth(ddf):
    s = balanced_storm(ddf, 100, 5 / 60)
    assert s.total_in == pytest.approx(8.34, rel=1e-6)
    # the peak 5-minute block equals the 5-minute depth
    assert s.incr_in.max() == pytest.approx(0.730, rel=1e-6)
    # any centered 1-hour window holds the 60-minute depth
    i = int(s.incr_in.argmax())
    assert s.incr_in[i - 6:i + 6].sum() == pytest.approx(3.10, abs=0.05)


def test_scs_runoff_hand_calc():
    # P = 5 in, CN = 80 -> S = 2.5, Ia = 0.5, Q = 4.5^2 / 7.0 = 2.893 in (TR-55 eq. 2-3)
    s = scs_storm(5.0, 0.1, "II")
    assert scs_excess(s, 80).sum() == pytest.approx(2.893, abs=0.002)


def test_unit_hydrograph_volume_and_peak():
    uh = scs_unit_hydrograph(10.0, 1.5, 5 / 60)
    assert abs(uh.raw_volume_in - 1.0) < 0.02
    assert uh.qp_cfs_per_in == pytest.approx(484 * 10 / (5 / 120 + 1.5))


def dam(**kw):
    base = dict(name="Test", latitude=40, longitude=-75, hazard_class="High", height_ft=40, crest_length_ft=500,
                normal_storage_acft=300, max_storage_acft=3000, surface_area_acres=50, drainage_area_sqmi=5,
                outlets=[Outlet(name="sp", crest_elev_ft=30, length_ft=100)])
    base.update(kw)
    return Dam(**base)


def test_power_law_storage_hits_anchor_points():
    r = Reservoir(dam())
    assert r.elev_storage(40) == pytest.approx(3000, rel=1e-6)
    hn = r.dam.normal_pool_elev_ft
    assert r.elev_storage(hn) == pytest.approx(300, rel=1e-6)
    # the lake's area there: 48.5 acres, and 50 on record
    da = (r.elev_storage(hn + 0.01) - r.elev_storage(hn - 0.01)) / 0.02
    assert da == pytest.approx(r.area_at_normal_acres, rel=1e-3) == pytest.approx(48.5, rel=0.01) and r.area_matched


def test_routing_mass_balance_and_attenuation():
    r = Reservoir(dam())
    t = np.arange(0, 48, 0.1)
    q = 4000 * np.exp(-((t - 10) / 3) ** 2)
    rr = route(r, q, 0.1, 30.0)
    assert abs(rr.mass_balance_error_pct) < 0.1
    assert rr.peak_outflow < rr.peak_inflow
    assert rr.t_hr[rr.outflow.argmax()] > rr.t_hr[rr.inflow.argmax()]


def test_sdf_profile():
    assert sdf_requirement("High").label == "PMF"
    assert sdf_requirement("Low").label.startswith("100-year")
    with pytest.raises(Said, match="'nope' and has to be one of fema_p94"):
        sdf_requirement("High", "nope")


def test_an_area_that_does_not_go_with_the_volumes_is_flagged():
    r = Reservoir(dam(normal_storage_acft=500, surface_area_acres=20))
    assert not r.area_matched and "68 acres vs 20 acres" in r.fit_note
    assert Reservoir(dam(normal_storage_acft=500, surface_area_acres=60)).area_matched


def test_the_pool_without_a_level_on_record_does_not_lie_near_the_streambed():
    """The normal storage, the lake's area and the storage at the top of the dam allow two curves of this kind. At a masonry dam in Tennessee, 50 ft high, one puts the pool at 11 ft and the other at
    27 ft, and at Lake Needwood one gives 11.5 ft where the lidar shows 23.9."""
    r = Reservoir(dam(height_ft=50, normal_storage_acft=233, max_storage_acft=1086, surface_area_acres=21.4))
    assert r.dam.normal_pool_elev_ft == pytest.approx(29.9, abs=0.1) and r.b == 3 and r.normal_pool_by_volumes and not r.normal_pool_given and not r.normal_pool_assumed
    assert "nothing on the record gives the level of the normal pool" in r.fit_note
    needwood = Reservoir(dam(height_ft=65, normal_storage_acft=600, max_storage_acft=7023, surface_area_acres=74))
    assert needwood.dam.normal_pool_elev_ft == pytest.approx(28.6, abs=0.1)
    # an open spillway lower than that lets the water run off
    low = Reservoir(dam(height_ft=50, normal_storage_acft=233, max_storage_acft=1086, surface_area_acres=21.4, outlets=[Outlet(name="sp", crest_elev_ft=22, length_ft=100)]))
    assert low.dam.normal_pool_elev_ft == 22 and low.elev_storage(22) == pytest.approx(233) and "at 29.9 ft, but such a spillway holds no water back" in low.normal_pool_by_volumes
    gated = Reservoir(dam(height_ft=50, normal_storage_acft=233, max_storage_acft=1086, surface_area_acres=21.4, outlets=[Outlet(name="Tainter gates", crest_elev_ft=22, length_ft=100)]))
    assert gated.dam.normal_pool_elev_ft == pytest.approx(29.9, abs=0.1)
    # a level that somebody gives stays, and the curve goes through it
    given = Reservoir(dam(height_ft=65, normal_storage_acft=600, max_storage_acft=7023, surface_area_acres=74, normal_pool_elev_ft=23.9))
    assert given.normal_pool_given and not given.normal_pool_by_volumes and given.b == pytest.approx(2.46, abs=0.01)
    # with a surveyed table the normal storage has its level there
    table = Reservoir(dam(stage_storage=[(0, 0), (10, 40), (20, 300), (30, 1100), (40, 3000)]))
    assert table.dam.normal_pool_elev_ft == pytest.approx(20) and "the storage table holds the 300 acre-feet" in table.normal_pool_by_volumes and not table.normal_pool_assumed
    # a dry dam has no normal storage to go by
    dry = Reservoir(dam(normal_storage_acft=0))
    assert dry.b == 3 and dry.area_matched and dry.dam.normal_pool_elev_ft == 30 and dry.normal_pool_assumed
