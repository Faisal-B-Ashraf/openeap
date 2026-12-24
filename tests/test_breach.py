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


def test_every_breach_fits_on_its_dam():
    v = br.ensemble(br.BreachInputs("piping", 23.6, 52.5, 16.5, 400))["objects"]  # a small reservoir behind a high dam: the side slopes alone are wider than the formula's breach
    e = next(x for x in v if x.method == "froehlich_2008")
    assert e.bottom_width_ft == pytest.approx(e.bavg_ft / 3, rel=0.05) and 0.2 < e.z < 0.4 and "no bottom" in e.fitted and "side slopes 0.3" in e.fitted
    assert e.bavg_ft == pytest.approx(br.froehlich_2008(br.BreachInputs("piping", 23.6, 52.5, 16.5, 400)).bavg_ft, rel=0.02)
    long = br.ensemble(br.BreachInputs("overtopping", 20, 18, 3500, 200))["objects"][0]  # a large lake behind a short, low dam
    assert long.bavg_ft + long.z * 18 == pytest.approx(200) and long.z == 1.0 and "200 ft long" in long.fitted
    gorge = br.ensemble(br.BreachInputs("overtopping", 80, 80, 3500, 60))["objects"][0]
    assert gorge.bavg_ft == 30 and gorge.bottom_width_ft == pytest.approx(10, abs=0.5) and gorge.bavg_ft + gorge.z * 80 < 60
    some = br.ensemble(br.BreachInputs("piping", 30, 30, 20, 400))["objects"][0]  # a bottom, but a very narrow one
    assert some.bavg_ft == pytest.approx(br.froehlich_2008(br.BreachInputs("piping", 30, 30, 20, 400)).bavg_ft) and some.bottom_width_ft >= some.bavg_ft / 3 and "only" in some.fitted
    assert not br.ensemble(br.BreachInputs("overtopping", 50, 50, 10_000, 1000))["objects"][0].fitted


def test_dams_beyond_the_formulas_data():
    assert "4.1 acre-ft" in br.beyond_data(br.BreachInputs("piping", 20, 25, 4.1, 400), "froehlich_2008")
    assert "8 ft high" in br.beyond_data(br.BreachInputs("piping", 7, 8, 40, 400), "froehlich_2008")
    assert br.beyond_data(br.BreachInputs("piping", 20, 25, 40, 400), "froehlich_2008") == ""
