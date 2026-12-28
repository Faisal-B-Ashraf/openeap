"""The checks on a finished HEC-HMS run: an unaltered storm model at a made-up dam, then the same one with one mistake in it."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from openeap.data.atlas14 import parse_csv
from openeap.expert import storm, trained
from openeap.hydrology import balanced_storm, scs_excess, scs_storm, scs_unit_hydrograph

from conftest import EX

BED, POOL, CREST = 100.0, 125.0, 140.0
KNOWN = {"sqmi": 6.0, "map_sqmi": 6.1, "cn": 75.0, "lag_hr": 1.7, "slope_pct": 8.0, "soils": {"B": 60.0, "C": 40.0}, "rain_100yr_in": 7.5, "need_in": 30.0, "need_ratio": 1.0, "need": "PMF", "mean_cfs": 7.0,
         "crest_ft": CREST, "bed_ft": BED, "pool_ft": POOL, "spillway_ft": POOL, "spillway_cl": 450.0, "crest_length_ft": 900.0, "normal_acft": 800.0, "max_acft": 2590.0, "acres": 80.0,
         "max_discharge_cfs": 26000.0}
ELEV = np.arange(BED, CREST + 8.1, 0.5)


def stored(z):
    return 800.0 * (np.maximum(z - BED, 0.0) / 25.0) ** 2.5


def let_out(z, spill=POOL, cl=450.0, crest=CREST):
    return cl * np.maximum(z - spill, 0.0) ** 1.5 + 2.6 * 900.0 * np.maximum(z - crest, 0.0) ** 1.5


def plan():
    dt = 5
    s = dict(area=6.0, ratio=1.0, rain=scs_storm(30.0, dt / 60).incr_in, baseflow=7.0, loss="scs", cn=75.0, ia_ratio=0.2, impervious=0.0, transform="scs", lag_hr=1.8, prf=484.0)
    return {"dt_min": dt, "duration_hr": 48.0, "subbasins": [s], "reservoir": {"elev": ELEV.copy(), "storage": stored(ELEV), "outflow": let_out(ELEV), "start_elev": POOL}}


def results(p):
    """Flow in, flow out, pool and storage: OpenEAP's unit hydrograph and a plain storage routing."""
    s, r, dt, n = p["subbasins"][0], p["reservoir"], p["dt_min"] / 60.0, int(p["duration_hr"] * 60 / p["dt_min"])
    rain = np.zeros(n)
    rain[: len(s["rain"])] = s["rain"][:n]
    hyeto = scs_storm(1.0, dt)
    hyeto.incr_in = rain
    runoff = scs_excess(hyeto, s["cn"], s["ia_ratio"], s["impervious"])
    unit = scs_unit_hydrograph(s["area"], s["lag_hr"], dt, s["prf"]).q_cfs_per_in if s["transform"] == "scs" else np.array([s["area"] * 5280.0**2 / 12 / 3600 / dt])
    q = (np.concatenate([[0.0], np.convolve(runoff, unit)[:n]]) + s["baseflow"]) * s["ratio"]
    v = [float(np.interp(r["start_elev"], r["elev"], r["storage"]))]
    for i in range(n):
        x = v[-1]
        for _ in range(20):
            x += dt / 20 * storm.ACFT * (0.5 * (q[i] + q[i + 1]) - np.interp(x, r["storage"], r["outflow"]))
        v.append(x)
    v = np.array(v)
    return np.arange(n + 1) * dt, q, np.interp(v, r["storage"], r["outflow"]), np.interp(v, r["storage"], r["elev"]), v


def look(change=None, known=KNOWN):
    p = copy.deepcopy(plan())
    if change:
        change(p, p["subbasins"][0], p["reservoir"])
    return storm.examine(storm.signs(p, *results(p), POOL, known), True, known)


def test_a_sound_storm_model_raises_no_question():
    assert look() == []
    assert look(known=None) == []


def test_so_does_one_that_another_careful_engineer_would_make():
    def other(p, s, r):
        s.update(area=6.6, cn=80.0, lag_hr=1.4, prf=400.0, baseflow=15.0)
        s["rain"] = s["rain"] * 0.92
        r["storage"] *= 1.1

    assert look(other) == []


def flat(p, s, r):
    s["rain"] = np.full(288, 30.0 / 288)


def cut(p, s, r):
    s["rain"] = s["rain"][:144]


def move(ft):
    def change(p, s, r):
        r["storage"] = stored(ELEV - ft)

    return change


def basin(**more):
    return lambda p, s, r: s.update(more)


def times(what, k):
    def change(p, s, r):
        (s if what in s else r)[what] = (s if what in s else r)[what] * k

    return change


def outflow(**more):
    return lambda p, s, r: r.update(outflow=let_out(ELEV, **more))


@pytest.mark.parametrize("change,id,says", [
    (basin(area=6.0 * 2.59), "hms_area_odd", "square kilometers"),
    (basin(area=2.0), "hms_area_odd", "has 2 square miles"),
    (basin(lag_hr=1.8 * 60), "hms_lag_odd", "minutes"),
    (basin(lag_hr=0.7), "hms_lag_odd", "2.4 times shorter than"),
    (basin(transform="none"), "hms_no_transform", "every drop is there at once"),
    (basin(prf=100.0), "hms_prf_odd", "flat, swampy land"),
    (times("rain", 0.25), "hms_storm_depth", "about as large as the 100-year one"),
    (flat, "hms_storm_flat", "spread evenly"),
    (cut, "hms_storm_cut", "middle of its heaviest part"),
    (basin(ratio=0.5), "hms_ratio_off", "50% of"),
    (basin(cn=35.0), "hms_losses_high", "curve number is 35"),
    (basin(cn=99.0), "hms_losses_low", "curve number is 99"),
    (lambda p, s, r: r.update(start_elev=POOL + 5), "hms_start_high", "5.0 ft above normal pool"),
    (lambda p, s, r: r.update(start_elev=POOL - 9), "hms_start_low", "9.0 ft below normal pool"),
    (times("storage", 43.56), "hms_storage_units", "thousands of cubic feet"),
    (move(-6.0), "hms_storage_datum", "another vertical datum"),
    (times("storage", 2.0), "hms_storage_off", "cfs-days"),
    (times("outflow", 1 / 35.3147), "hms_outflow_off", "cubic meters per second"),
    (outflow(cl=0.0), "hms_spillway_missing", "No water leaves through the spillway"),
    (outflow(spill=POOL + 7), "hms_spillway_level", "at 133.0 ft"),
    (outflow(crest=CREST - 4), "hms_top_level", "about 136"),
    (lambda p, s, r: p.update(duration_hr=12.0), "hms_run_short", "still rising"),
    (lambda p, s, r: p.update(duration_hr=16.0), "hms_run_short", "end of the flood is missing"),
])
def test_a_storm_model_with_one_mistake_in_it(change, id, says):
    found = {f.id: f for f in look(change)}
    assert id in found, sorted(found)
    f = found[id]
    assert says in f.says and f.severity in ("wrong", "check") and f.title and f.id
    assert {g.id for g in found.values() if g.severity != "note"} <= {id, "hms_table_end"}


def loss_rate(p, s, r):
    s.update(loss="initial_constant", initial=1.0, constant=0.3)


@pytest.mark.parametrize("change,known,id", [
    (lambda p, s, r: r.update(start_elev=POOL + 3, outflow=let_out(ELEV, spill=POOL + 3)), {"spillway_ft": POOL + 3}, "hms_start_high"),  # full to the crest of the spillway
    (basin(area=1.0, lag_hr=0.33), {"sqmi": 1.0, "map_sqmi": 1.0, "lag_hr": 0.33}, "hms_step_rough"),  # four and a half steps: HEC-HMS itself warns below four
    (loss_rate, {"soils": {"B": 100.0}, "cn": 95.0}, "hms_losses_high"),  # a rate from HEC's table, on land whose curve number keeps less
])
def test_what_careful_engineers_do_is_at_most_a_note(change, known, id):
    found = {f.id: f.severity for f in look(change, {**KNOWN, **known})}
    assert set(found.values()) <= {"note"}, found
    assert id in found


def test_a_loss_rate_of_another_soil_is_asked_about():
    f, = look(loss_rate, {**KNOWN, "soils": {"D": 100.0}, "cn": 95.0})
    assert (f.id, f.severity) == ("hms_losses_high", "check") and "times what HEC gives for these soils" in f.says


def test_one_volume_on_record_for_two_levels_is_not_held_against_the_top_of_the_dam():
    """NJ00159: 5,420 acre-feet for normal pool and for the top of the dam. The table is right, the record is not."""
    assert look(known={**KNOWN, "max_acft": 800.0}) == []


def test_a_spillway_many_times_larger_hides_where_the_dam_is_overtopped():
    """NH00320: the spillway lets out 25 times as much as the dam's own length, and a coefficient 8% off looks like water over the dam a few feet too low."""
    wide = {**KNOWN, "spillway_cl": 8000.0, "crest_length_ft": 150.0}
    assert "hms_top_level" not in {f.id for f in look(lambda p, s, r: r.update(outflow=1.08 * let_out(ELEV, cl=8000.0) - 0.08 * 2.6 * 900.0 * np.maximum(ELEV - CREST, 0.0) ** 1.5), wide) if f.severity != "note"}


def test_a_small_spillway_with_a_wide_one_above_it():
    """UT00280: whoever took the second spillway that setup offers there was asked about the top of the dam after each run. The model was held against one weir at the lowest crest, and against a record that knows only one of the two."""
    def two(wide=132.0, crest=CREST):
        return let_out(ELEV, cl=20.0, crest=crest) + 800.0 * np.maximum(ELEV - wide, 0.0) ** 1.5

    known = {**KNOWN, "spillway_cl": 820.0, "spillways": [[0.0, 20.0], [7.0, 800.0]], "max_discharge_cfs": float(np.interp(CREST, ELEV, two()))}

    def asks(**more):
        p = plan()
        p["reservoir"]["outflow"] = two(**more)
        o = storm.signs(p, *results(p), POOL, known)
        return {f.id: f.says for f in trained.join("hms", o, storm.examine(o, True, known)) if f.severity != "note"}

    assert asks() == {}
    assert "lets out 11% of what" in asks(wide=CREST)["hms_outflow_off"]
    assert "hms_top_level" in asks(crest=CREST + 3)
    assert storm._begins(storm._weirs(KNOWN), CREST) == POOL and storm._begins(storm._weirs(known), CREST) == pytest.approx(132, abs=0.7)
    assert storm._begins([(POOL, 400.0), (132.0, 400.0)], CREST) == pytest.approx(POOL, abs=0.5)


def test_what_the_discharge_on_record_leaves_out():
    its = "back-calculated from NID maxDischarge (220 cfs) at top of dam, C = 3.0; the NID gives no spillway width"
    dam = lambda *sources, q=220.0: SimpleNamespace(nid_max_discharge_cfs=q, outlets=[SimpleNamespace(source=s) for s in sources])  # noqa: E731
    small, wide = (83.45, 8.79), (75.1, 76.7)
    assert storm._discharge(dam(its), [small], 92.0) == 220
    assert storm._discharge(dam(its, "measured in the USGS 3DEP lidar: the lowest way out"), [small, wide], 92.0) == pytest.approx(220 + 76.7 * 16.9**1.5)
    assert storm._discharge(dam("user", "user"), [small, wide], 92.0) is None  # what somebody entered passes 25 times the record: a model that has it is no worse for that
    assert storm._discharge(dam("user"), [small], 92.0) == 220 and storm._discharge(dam("user", q=None), [small], 92.0) is None


def test_a_reservoir_that_runs_off_before_the_storm_is_asked_about():
    """KS00889: the pool stood 10 ft above the crest that the model gave the spillway, and half of the flood's peak ran off in the first hour."""
    f = {f.id: f for f in look(outflow(spill=POOL - 8), {**KNOWN, "spillway_ft": POOL - 8})}["hms_start_high"]
    assert f.severity == "check" and "10,1" in f.says and "7 cfs flow in" in f.says
    f, = [f for f in look(outflow(spill=POOL - 8), None) if f.id == "hms_start_high"]  # the run alone shows it too
    assert "runs off before the flood comes" in f.says


def test_what_follows_from_another_mistake_is_only_a_note():
    found = {f.id: f for f in look(basin(transform="none"))}
    assert found["hms_step_rough"].severity == "note" and "may only follow" in found["hms_step_rough"].evidence[-1]


def test_a_trace_of_outflow_at_the_end_does_not_make_the_run_too_short():
    """A pond that takes the whole flood lets out a little more every hour."""
    def pond(p, s, r):
        r["storage"] = r["storage"] * 40
        s["area"], p["duration_hr"] = 0.6, 96.0

    p = plan()
    pond(p, p["subbasins"][0], p["reservoir"])
    o = storm.signs(p, *results(p), POOL)
    assert o["still_rising"] < 0.02
    assert "hms_run_short" not in {f.id for f in storm.examine(o, True)}


# ------------------------------------------------------------------ the design storms of other rules, places and lengths

ATLAS = parse_csv((EX / "inputs" / "atlas14_39.114_-77.1295.csv").read_text())


def with_storm(rain, hours=24.0, years=100, ratio=1.0, change=None):
    """What the checks and the trained part say about a dam whose rule is a storm of so many years."""
    p = copy.deepcopy(plan())
    s = p["subbasins"][0]
    s.update(rain=rain.incr_in, ratio=ratio)
    p["duration_hr"] = max(48.0, hours + 12.0)
    if change:
        change(p, s, p["reservoir"])
    known = {**KNOWN, "rain_100yr_in": ATLAS.depth(100, 24.0), "need_in": ATLAS.depth(years, hours), "need_hr": hours, "need_ratio": ratio, "need": f"{years}-year, {hours:g}-hour storm"}
    signs = storm.signs(p, *results(p), POOL, known)
    return [f.id for f in trained.join("hms", signs, storm.examine(signs, known=known)) if f.severity != "note"]


@pytest.mark.parametrize("years", [100, 1000])
@pytest.mark.parametrize("storm_of", ["I", "IA", "II", "III", 6.0, 24.0, 72.0])
def test_a_storm_of_100_years_is_no_mistake(storm_of, years):
    """Up to version 0.12.0 the trained part knew only probable maximum storms and asked about 4 in 10 of these, and about every type IA."""
    hours = storm_of if isinstance(storm_of, float) else 24.0
    rain = balanced_storm(ATLAS, years, 5 / 60, hours) if isinstance(storm_of, float) else scs_storm(ATLAS.depth(years, 24.0), 5 / 60, storm_of)
    assert with_storm(rain, hours, years) == []
    assert with_storm(rain, hours, years, 1.5 if years == 100 else 1.0) == []


def test_mistakes_in_a_storm_of_100_years():
    rain = scs_storm(ATLAS.depth(100, 24.0), 5 / 60, "IA")
    assert "hms_storm_flat" in with_storm(rain, change=lambda p, s, r: s.update(rain=np.full(288, ATLAS.depth(100, 24.0) / 288)))
    assert "hms_storm_depth" in with_storm(rain, change=lambda p, s, r: s.update(rain=s["rain"] * 0.45))
    assert "hms_ratio_off" in with_storm(rain, change=lambda p, s, r: s.update(ratio=1.5))
    assert "hms_lag_odd" in with_storm(rain, change=lambda p, s, r: s.update(lag_hr=s["lag_hr"] / 60))


def test_deep_sand_keeps_most_of_a_100_year_storm():
    known = {**KNOWN, "cn": 40.0, "need_in": 6.0, "need": "100-year, 24-hour storm", "rain_100yr_in": 6.0}
    p = plan()
    p["subbasins"][0].update(rain=scs_storm(6.0, 5 / 60).incr_in, cn=40.0)
    signs = storm.signs(p, *results(p), POOL, known)
    assert signs["runoff_share"] < 0.15 and "hms_little_runoff" not in {f.id for f in storm.examine(signs, known=known)}
    signs = storm.signs(p, *results(p), POOL, {**known, "cn": 75.0})  # not on this land
    assert "hms_losses_high" in {f.id for f in storm.examine(signs, known={**known, "cn": 75.0})}
