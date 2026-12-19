import numpy as np
import pytest

from openeap.data.atlas14 import parse_csv
from openeap.hydrology import (Reservoir, balanced_storm, route, scs_excess, scs_storm,
                               scs_unit_hydrograph, sdf_requirement)
from openeap.project import Dam, Outlet

from conftest import EX


@pytest.fixture
def ddf():
    return parse_csv((EX / "inputs" / "atlas14_39.114_-77.1295.csv").read_text())


def test_atlas14_parse(ddf):
    assert ddf.aris == [1, 2, 5, 10, 25, 50, 100, 200, 500, 1000]
    assert ddf.depth(100, 24.0) == 8.34
    assert ddf.depth(1000, 1 / 12) == 0.901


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
    assert r.area_matched
    assert r.elev_storage(hn) == pytest.approx(300, rel=1e-6)
    # surface area at normal pool ~ 50 acres
    da = (r.elev_storage(hn + 0.01) - r.elev_storage(hn - 0.01)) / 0.02
    assert da == pytest.approx(50, rel=0.01)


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
    with pytest.raises(KeyError):
        sdf_requirement("High", "nope")


def test_unmatchable_area_is_flagged():
    r = Reservoir(dam(normal_storage_acft=500, surface_area_acres=50))
    assert not r.area_matched and "could not be matched" in r.fit_note
