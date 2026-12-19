import math

import pytest

from openeap import breach as br
from openeap.units import acft_to_m3, ft_to_m, m_to_ft


def test_froehlich_2008_matches_hand_calc():
    # Vw = 10,000 ac-ft, hb = 50 ft, overtopping
    x = br.BreachInputs("overtopping", hw_ft=50, hb_ft=50, vw_acft=10_000, crest_length_ft=1000)
    e = br.froehlich_2008(x)
    vw, hb = acft_to_m3(10_000), ft_to_m(50)
    assert e.bavg_ft == pytest.approx(m_to_ft(0.27 * 1.3 * vw ** (1 / 3)), rel=1e-9)
    assert e.tf_hr == pytest.approx(63.2 * math.sqrt(vw / (9.80665 * hb**2)) / 3600, rel=1e-9)
    assert e.z == 1.0
    # hand value: Vw = 1.2335e7 m3 -> Vw^(1/3) = 231.0 m -> B = 81.1 m = 266 ft
    assert e.bavg_ft == pytest.approx(266, abs=2)


def test_piping_coefficients():
    x = br.BreachInputs("piping", 40, 40, 5000, 800)
    assert br.froehlich_2008(x).z == 0.7
    ot = br.froehlich_2008(br.BreachInputs("overtopping", 40, 40, 5000, 800))
    assert ot.bavg_ft / br.froehlich_2008(x).bavg_ft == pytest.approx(1.3)


def test_von_thun_cb_steps_and_tf():
    small = br.von_thun_1990(br.BreachInputs("piping", 20, 20, 500, 500))  # 6.2e5 m3 -> Cb 6.1
    assert "Cb = 6.1" in small.notes
    big = br.von_thun_1990(br.BreachInputs("piping", 20, 20, 20_000, 500))  # 2.5e7 m3 -> Cb 54.9
    assert "Cb = 54.9" in big.notes
    assert small.tf_hr == pytest.approx(0.015 * ft_to_m(20))


def test_peak_regressions_known_values():
    x = br.BreachInputs("overtopping", 50, 50, 10_000, 1000)
    q = br.peak_flow_regressions(x)
    vw, hw = acft_to_m3(10_000), ft_to_m(50)
    assert q["froehlich_1995a"]["qp_cfs"] == pytest.approx(0.607 * vw**0.295 * hw**1.24 * 35.3146667, rel=1e-6)
    assert q["usbr_1982"]["qp_cfs"] == pytest.approx(19.1 * hw**1.85 * 35.3146667, rel=1e-6)


def test_ensemble_spreads_positive():
    ens = br.ensemble(br.BreachInputs("overtopping", 50, 50, 10_000, 1000))
    assert ens["width_spread"] >= 1 and ens["tf_spread"] >= 1
    assert set(ens["estimates"]) == {"froehlich_2008", "froehlich_1995", "macdonald_1984", "von_thun_1990"}
