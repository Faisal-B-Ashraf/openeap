"""Models that OpenEAP did not make: reading a HEC-HMS project, and what the checks say about it. HEC-HMS itself is stood in for (fake_hms.py)."""

import datetime as dt
import json
import struct
import subprocess
import sys
from pathlib import Path

import fake_hms
import numpy as np
import pytest
from click.testing import CliRunner

from openeap import progress
from openeap.expert import basin, messages, others
from openeap.expert.finding import Finding, in_order, problems
from openeap.expert.terminal import check_run
from openeap.hec import hms_read
from openeap.hec.programs import Program
from openeap.plain import Said


def asked(r, known=None, dam=""):
    return [f.id for f in in_order(basin.look(r, known, dam)) if f.severity != "note"]


def ran(tmp_path, *changes, **how):
    return fake_hms.compute(hms_read.read(fake_hms.project(tmp_path / "m", *changes)), **how)


# ------------------------------------------------------------------ reading
def test_a_project_is_read_with_everything_the_run_uses(tmp_path):
    m = hms_read.read(fake_hms.project(tmp_path))
    assert (m.run, m.runs, m.basin, m.dt_min, m.hours, m.metric) == ("PMF", ["PMF", "Older"], "Existing", 15, 72, False)  # the run that was computed last
    assert [e.name for e in m.of("Subbasin")] == ["Upper Creek", "Lake Side"] and {e.name for e in m.above("Mill Pond")} == {"Creek", "Upper Creek", "Lake Side"}
    assert m.rain_gages == {"Upper Creek": ["PMP 6 sq mi"], "Lake Side": ["PMP 6 sq mi"]}
    assert hms_read._record(m.gages["PMP 6 sq mi"]) == ["rain\\pmp.dss", "//PMP/PRECIP-INC/01JUN2001/15MIN/HMR/"] and hms_read._record(m.tables["Pond"])[0] == "Mill.dss"
    assert hms_read.read(tmp_path / "Mill.hms", "older").run == "Older"


@pytest.mark.parametrize("change, run, says", [
    ((), "PMF 2", "has no simulation run 'PMF 2'. It has: PMF, Older"),
    ((("     Precip: PMP\n", "     Precip: Old storm\n"),), "", "uses the meteorologic model 'Old storm'"),
    ((("Start Date: 31 May 2001", "Start Date: "),), "", "no start, end or time interval"),
    ((("Project: Mill", "Basin: Mill"),), "", "is not a HEC-HMS project"),
])
def test_what_cannot_be_read_is_said_in_words(tmp_path, change, run, says):
    with pytest.raises(Said, match=says.replace(".", r"\.")):
        hms_read.read(fake_hms.project(tmp_path, *change), run)


def test_the_copy_writes_its_results_to_a_file_of_its_own(tmp_path):
    """An older result with another time step in the same file was read as if it were new, and a file named by its whole path would have been the user's own."""
    fake_hms.project(tmp_path, ("Run: PMF\n", "Run: PMF Größe\n"))
    before = (tmp_path / "Mill.run").read_bytes()
    hms_read._own_results(tmp_path, "PMF Größe")
    after = (tmp_path / "Mill.run").read_bytes()
    assert after == before.replace(b"DSS File: PMF.dss", b"DSS File: openeap_results.dss").replace(b"Log File: PMF.log", b"Log File: openeap_results.log")
    hms_read._own_results(tmp_path, "Older")
    assert b"C:\\models" not in (tmp_path / "Mill.run").read_bytes()


def test_only_what_hechms_needs_is_copied(tmp_path):
    m = hms_read.read(fake_hms.project(tmp_path / "m"))
    for f, n in (("rain/pmp.dss", 10), ("gis/a.shp", 10), ("terrain/big.tif", 10), ("notes.docx", 10), ("Mill.dss", 10)):
        (tmp_path / "m" / f).parent.mkdir(exist_ok=True)
        (tmp_path / "m" / f).write_bytes(b"x" * n)
    f = hms_read.copy(m, tmp_path / "to")
    to = f.parent
    assert f.name == "Mill.hms" and (to / "rain/pmp.dss").exists() and (to / "gis/a.shp").exists() and (to / "Mill.dss").exists()
    assert not (to / "terrain").exists() and not (to / "notes.docx").exists()
    m.met[0].keys.append(("Adjustment Method", "LAPSE"))  # HEC's Schafer Dam: rain that grows with the height of the ground, and HEC-HMS stopped without its terrain
    assert (hms_read.copy(m, tmp_path / "again").parent / "terrain/big.tif").exists()


def test_a_file_beside_the_project_is_copied_beside_the_copy_and_nothing_further_away(tmp_path):
    """A gage can be named by its way from the project's folder, `..\\shared\\rain.dss`. The copy finds it there too. A way that leads far up the disk must not make OpenEAP write there."""
    here = tmp_path / "1/2/3/4/5/6/7/m"
    m = hms_read.read(fake_hms.project(here))
    ways = ("..\\shared\\rain.dss", "..\\..\\..\\..\\..\\..\\..\\far.dss")
    for w in ways:
        f = here.joinpath(*w.split("\\")).resolve()
        f.parent.mkdir(exist_ok=True)
        f.write_bytes(b"x")
    m.met[0].keys += [("Filename", w) for w in ways]
    m.tables["more"] = m.met[0]
    work = tmp_path / "work"
    to = hms_read.copy(m, work).parent
    assert (to / "../shared/rain.dss").exists()
    assert sorted(f for f in tmp_path.rglob("far.dss")) == [tmp_path / "1/far.dss"] and sorted(tmp_path.iterdir()) == [tmp_path / "1", work]


@pytest.mark.parametrize("srs, shape, sqmi", [
    ('PROJCS["m",GEOGCS["x",UNIT["Degree",0.0174]],UNIT["metre",1,AUTHORITY["EPSG","9001"]]]', fake_hms.square(4.0), 4.0 / 0.3048**2),
    ('PROJCS["ft",GEOGCS["x",UNIT["Degree",0.0174]],UNIT["Foot_US",0.3048006096012192]]', fake_hms.square(4.0), 4.0),
    ("", fake_hms.square(4.0), 0.0),
])
def test_the_area_of_a_shape_on_the_map(srs, shape, sqmi):
    assert hms_read._size(shape, srs) == pytest.approx(sqmi, rel=1e-4)


def test_an_area_in_degrees_and_one_with_a_hole():
    """One degree by one degree at 40 to 41 north has 3,622 square miles on a sphere."""
    ring = np.array([[-90, 40], [-89, 40], [-89, 41], [-90, 41], [-90, 40]], ">f8")
    one = struct.pack(">BIII", 0, 3, 1, 5) + ring.tobytes()
    two = struct.pack(">BIIII", 0, 3, 2, 5, 5)[:13] + ring.tobytes() + struct.pack(">I", 5) + (ring[0] + (ring - ring[0]) / 2).astype(">f8").tobytes()
    many = struct.pack(">BII", 0, 6, 2) + one + one
    size = hms_read._size(one, 'GEOGCS["WGS 84",UNIT["degree",0.0174]]')
    assert size == pytest.approx(3630, rel=0.01) and hms_read._size(two, "GEOGCS[") == pytest.approx(0.75 * size, rel=0.01) and hms_read._size(many, "GEOGCS[") == pytest.approx(2 * size)
    way = struct.pack(">BII", 0, 2, 2) + np.array([[-90, 40], [-89, 40]], ">f8").tobytes()
    assert hms_read._size(way, "GEOGCS[") == pytest.approx(52.93, rel=0.001)  # a degree of longitude at 40 north, in miles


# ------------------------------------------------------------------ the checks
def test_nothing_is_asked_about_a_sound_model(tmp_path):
    r = ran(tmp_path)
    assert asked(r) == [], [f.says for f in basin.look(r)]
    head = " ".join(basin.head(r))
    assert head.startswith("The run 'PMF', a design flood: 2 watersheds with 8 square miles, 24.0 in of rain") and "Mill Pond: " in head and "the top of the dam is at 652" in head and "1 more run: Older." in head


MM = tuple(x * k for x, k in zip(fake_hms.storm(), (1, 25.4)))
OF_2004 = (("PMP 6 sq mi", "Mill 2 WNW"), ("Precipitation: PMP", "Precipitation: Storm of 2004"), ("Meteorology: PMP", "Meteorology: Storm of 2004"), ("Precip: PMP", "Precip: Storm of 2004"), ("Run: PMF", "Run: September 2004"))  # the same model, as if somebody had made it for a flood that came


@pytest.mark.parametrize("changes, how, first", [
    ((("     Area: 6\n     Downstream: Creek\n", "     Area: 6\n"),), {}, "hms_loose_end"),
    ((("     Downstream: Mill Pond\n\n     Route", "\n     Route"),), {}, "hms_loose_end"),
    ((("     Downstream: Mill Pond\n\n     Route", "     Downstream: Old Pond\n\n     Route"),), {}, "hms_loose_end"),
    ((("Subbasin: Lake Side\n     Gage: PMP 6 sq mi\n", "Subbasin: Lake Side\n"),), {}, "hms_dry"),
    ((), {"depth": 0.0}, "hms_dry"),
    ((), {"depth": 2.4}, "hms_little_rain"),
    ((), {"gage": MM}, "hms_too_much_rain"),
    ((("End Date: 3 June 2001\n     End Time: 24:00", "End Date: 1 June 2001\n     End Time: 19:00"),), {}, "hms_storm_cut"),
    ((("Start Date: 31 May 2001\n     Start Time: 24:00", "Start Date: 1 June 2001\n     Start Time: 18:15"),), {}, "hms_storm_cut"),
    ((("End Date: 3 June 2001", "End Date: 1 June 2001"),), {"gage": fake_hms.storm(hours=16.0, begin=7.0)}, "hms_run_short"),
    ((("Time Interval: 15", "Time Interval: 120"),), {}, "hms_step_rough"),
    ((), {"gage": fake_hms.storm(dt=3.0)}, "hms_rain_coarse"),
    ((("Constant Loss Rate: 0.1", "Constant Loss Rate: 2.54"),), {}, "hms_loss_rate_odd"),
    ((("Initial Loss: 0.5", "Initial Loss: 12.7"),), {}, "hms_loss_rate_odd"),
    ((("Percent Impervious Area: 2\n", "Percent Impervious Area: 100\n"),), {}, "hms_no_losses"),
    ((("Initial Loss: 0.5", "Initial Loss: 0"), ("Constant Loss Rate: 0.1", "Constant Loss Rate: 0")), {}, "hms_no_losses"),
    ((("Time of Concentration: 3\n", "Time of Concentration: 180\n"),), {}, "hms_lag_odd"),
    ((("Storage Coefficient: 3\n", "Storage Coefficient: 0.03\n"),), {}, "hms_peaking_odd"),
    ((("Initial Flow/Area Ratio: 2", "Initial Flow/Area Ratio: 60"),), {}, "hms_base_flow"),
    ((("Overflow Coefficient: 2.7", "Overflow Coefficient: 1.5"),), {}, "hms_weir_coef"),
    ((("Spillway Crest Elevation: 638", "Spillway Crest Elevation: 654"),), {}, "hms_spill_over_top"),
    ((("Initial Elevation: 638", "Initial Elevation: 646"),), {}, "hms_start_high"),
    ((), {"curve": (fake_hms.CURVE[0], fake_hms.CURVE[1] / 1000)}, "hms_storage_odd"),
    ((), {"curve": (fake_hms.CURVE[0], fake_hms.CURVE[1] * 43560)}, "hms_storage_odd"),
    ((), {"curve": (np.array([600.0, 620.0, 638.0, 652.0, 660.0]), np.array([0.0, 900.0, 3700.0, 1e5, 1.5e5]))}, "hms_storage_odd"),
    ((), {"curve": (np.array([600.0, 620.0, 640.0, 646.0]), np.array([0.0, 900.0, 4000.0, 5800.0]))}, "hms_table_end"),
    ((), {"gage": (fake_hms.storm(0.2)[0], np.cumsum(fake_hms.storm(0.2)[1]))}, "hms_rain_running"),
    ((("Muskingum K: 1\n", "Muskingum K: 60\n"),), {}, "hms_reach_swallows"),
    ((("Area: 6\n", "Area: 3840\n"),), {}, "hms_lag_odd"),
])
def test_a_mistake_in_a_model_is_noticed_and_named_first(tmp_path, changes, how, first):
    found = asked(ran(tmp_path, *changes, **how))
    assert found and found[0] == first, found


DRY = tuple((f"Percent Impervious Area: {x}\n", "Percent Impervious Area: 0\n") for x in (2, 5))


def test_a_storm_of_the_past_in_millimeters_and_one_that_makes_no_flood(tmp_path):
    """A mistake put into one of HEC's own models: 2 in of rain in 1996 became 52, and nothing was asked, because the largest storm that is possible brings that much. A tenth of it made no flood, and nothing was asked."""
    wet = basin.look(ran(tmp_path / "1", *OF_2004, gage=fake_hms.storm(22.9)))[0]
    assert (wet.id, wet.severity) == ("hms_too_much_rain", "check") and "0.9 in" in wet.says and "33 of the 50 states" in wet.says
    assert "hms_too_much_rain" not in asked(ran(tmp_path / "2", gage=fake_hms.storm(22.9)))  # a design storm may
    r = ran(tmp_path / "3", *OF_2004, *DRY, gage=fake_hms.storm(0.2))
    dry = in_order(basin.look(r))[0]
    assert (dry.id, dry.severity) == ("hms_no_flood", "check") and "0.2 in of rain" in dry.says and "0 in of it" in dry.says, dry.says
    r.series["MILL POND", "FLOW"] = 5000 * np.exp(-((r.t - 12) ** 2))  # the dam breaks on a sunny day: that is a flood
    assert "hms_no_flood" not in asked(r)


def test_a_run_beside_the_storm_of_a_gage_with_a_record_of_years(tmp_path):
    r = ran(tmp_path, *OF_2004)
    gage = next(iter(r.rain))
    r.rain[gage].update(hours=17000.0, in_run_in=0.86, beside_in=1.2)
    late = next(f for f in basin.look(r) if f.id == "hms_storm_cut")
    assert late.severity == "check" and "1.2 in of rain in the day before" in late.says and "only 0.9 in during the run" in late.says
    r.rain[gage].update(in_run_in=2.06, beside_in=0.6)
    assert "hms_storm_cut" not in asked(r)


PMP_52 = (("Precipitation Method: Specified Average", "Precipitation Method: HMR-52"),)


def test_a_storm_that_hechms_would_compute_for_ever_is_not_started(tmp_path, monkeypatch):
    """With an HMR 52 storm HEC-HMS 4.13 stops without a word at steps of 4 hours, and never ends at 6 and 12."""
    file = fake_hms.project(tmp_path / "m", *PMP_52, ("Time Interval: 15", "Time Interval: 360"))
    monkeypatch.setattr(hms_read, "compute", lambda *a, **k: pytest.fail("HEC-HMS was started"))
    seen = others.look_over(file)
    assert not seen.finished and [f.id for f in seen.found] == ["hms_pmp_step"] and "6.0 hours" in seen.found[0].says and seen.found[0].fixes
    assert not basin.before(hms_read.read(fake_hms.project(tmp_path / "n", *PMP_52, ("Time Interval: 15", "Time Interval: 180"))))
    assert not basin.before(hms_read.read(fake_hms.project(tmp_path / "o", ("Time Interval: 15", "Time Interval: 360"))))


def test_an_area_that_is_not_the_one_on_the_map_comes_before_the_rain_it_changes():
    """HEC-HMS lays an HMR 52 storm over the area that is typed. With acres for square miles 4 in fell instead of 20."""
    few, area = Finding("hms_little_rain", "wrong", "", confidence=0.9), Finding("hms_area_drawn", "wrong", "", confidence=0.85)
    assert [f.id for f in in_order(basin._causes_first([few, area]))] == ["hms_area_drawn", "hms_little_rain"]


@pytest.mark.parametrize("said, id, words", [
    ('WARNING 12465:  Requested interpolation value 125.1226 is above the last value 113.2674 in table "Reach 2 E-D".\nERROR 45671:  Depth is not defined for flow rate 125.1226 m3/s.\nWARNING 15303:  Aborted run "100-yr" at time 25Dec2026, 00:29:19.',
     "hms_reach_top", "Reach 2 E-D"),
    ('ERROR 41603:  Could not interpolate elevation-storage curve "Elev-Store" for primary table values for reservoir "Schafer_Dam".\nERROR 40052:  Found "4" errors in basin model "TuleRiver".\nERROR 41593:  Could not load one or '
     'more storage tables for reservoir "Schafer_Dam" in basin model "TuleRiver".\nERROR 41587:  Elevation-discharge table "" for reservoir "Schafer_Dam" must contain at least two rows.', "hms_tables_apart", "“Elev-Store”, and that table does not go so far"),
    ('ERROR 41345:  Specified condition for reservoir "Schafer_Dam" is above maximum table value.', "hms_start_top", "“Schafer_Dam” would start above"),
    ("ERROR 45671:  Depth is not defined for flow rate 125.1226 m3/s.", "hms_reach_top", "125.1226 m³/s"),
    ('ERROR 23400:  Time window must equal or exceed 24:00 hours.  Current window is 13:15 hours long.\nWARNING 15303:  Aborted run "100-yr" at time 25Dec2026, 00:27:11.', "hms_window", "lasts 24:00 hours, and the run only 13:15"),
])
def test_messages_that_a_new_model_brought(said, id, words):
    f, = messages.read(said, "hms")
    assert (f.id, f.severity) == (id, "stops") and words in f.says, f.says


def test_a_time_that_is_typed_too_small_comes_before_the_step_that_is_too_long_for_it(tmp_path):
    said = 'WARNING 40508:  Storage coefficient increased to 0.5 time interval (0.125 hr) at subbasin "Lake Side".'
    found = [f.id for f in in_order(basin.look(ran(tmp_path, ("Storage Coefficient: 3\n", "Storage Coefficient: 0.03\n"), said=said))) if f.severity != "note"]
    assert found.index("hms_peaking_odd") < found.index("hms_step_long")


def test_a_storage_coefficient_that_hechms_makes_longer_is_asked_about():
    """Steps of 6 hours in a HEC project: 61% of the outflow were gone, and only a warning said that HEC-HMS had put 3 hours in place of 2."""
    said = "\n".join(f'WARNING 40508:  Storage coefficient increased to 0.5 time interval (3 hr) at subbasin "{s}".' for s in ("MF_TuleR_S20", "NF_TuleR_S10"))
    f, = messages.read(said, "hms")
    assert (f.id, f.severity) == ("hms_step_long", "check") and all(s in f.says for s in ("MF_TuleR_S20", "NF_TuleR_S10", "put 3 hours in its place"))


def test_a_town_answers_fast_and_a_measured_storm_has_the_interval_of_its_gage(tmp_path):
    """HEC's own Castro Valley: 2 square miles that answer within 8 minutes, and a gage that writes every ten."""
    fast = [("Time of Concentration: 3\n", "Time of Concentration: 0.4\n"), ("Storage Coefficient: 3\n", "Storage Coefficient: 0.4\n"), ("Time Interval: 15", "Time Interval: 5")]
    hourly = {"gage": fake_hms.storm(4.0, dt=1.0)}
    assert "hms_rain_coarse" in asked(ran(tmp_path, *fast, **hourly))
    past = ran(tmp_path / "2", *fast, *OF_2004, **hourly)
    assert basin.purpose(past) == "past" and not {"hms_rain_coarse", "hms_lag_odd"} & set(asked(past))


def test_a_reach_below_a_lake_that_falls_does_not_dip(tmp_path):
    """A pool that starts too full lets much out at first. The reach below only passes that on."""
    r = ran(tmp_path)
    t, came = r.t, np.concatenate([np.linspace(9000, 500, 40), r.get("Creek", "FLOW-COMBINE")[40:]])
    r.series["CREEK", "FLOW-COMBINE"], r.series["CREEK", "FLOW"] = came, np.interp(t - 1.0, t, came)
    assert "hms_reach_odd" not in asked(r)
    r.series["CREEK", "FLOW"] = r.series["CREEK", "FLOW"] - 0.2 * came.max() * np.exp(-((t - 15) ** 2))
    assert "hms_reach_odd" in asked(r)


def test_a_reach_that_holds_most_of_the_flood_back_does_not_leave_its_table(tmp_path):
    """HEC's example for NRCS methods: 3,900 cfs come into a reach whose table ends at 630, and 606 leave it. The table is long enough."""
    r = ran(tmp_path)
    r.model.elements["Creek"].block.keys.append(("Storage Outflow Table Name", "Creek SQ"))
    r.series["CREEK", "FLOW"] = 0.3 * r.series["CREEK", "FLOW"]
    top = float(r.series["CREEK", "FLOW"].max())
    r.tables["Creek SQ"] = (np.array([0.0, 50.0, 900.0]), np.array([0.0, 0.1 * top, 1.05 * top]))
    assert "hms_reach_table" not in asked(r)
    r.tables["Creek SQ"][1][2] = top
    assert "hms_reach_table" in asked(r)


def test_what_hechms_says_about_rain_that_is_there_after_all_is_not_passed_on(tmp_path):
    """HEC-HMS 4.13 found "zero valid values" for a gage and computed the same flood as before, with all of its rain."""
    said = 'ERROR 10308:  Found zero valid values for gage "PMP 6 sq mi".'
    assert asked(ran(tmp_path, said=said)) == [] and asked(ran(tmp_path / "2", said=said, depth=0.0))[0] == "hms_dry"


def test_a_thing_that_a_check_and_hechms_both_saw_is_told_once(tmp_path):
    said = 'WARNING 42403:  Time of concentration increased to one time interval (2.0000 hr) at subbasin "Lake Side".'
    found = basin.look(ran(tmp_path, ("Time Interval: 15", "Time Interval: 120"), said=said))
    assert [f.id for f in found if f.id in ("hms_step_rough", "hms_step_long")] == ["hms_step_rough"] and any("WARNING 42403" in x for f in found for x in f.evidence)


def test_every_finding_about_such_a_model_has_its_page():
    import re

    own = set(re.findall(r'"(hms_\w+)"', Path(basin.__file__).read_text(encoding="utf-8")))
    assert len(own) > 30 and not own - set(problems()), own - set(problems())


def test_the_typed_area_is_held_against_the_shape_on_the_map(tmp_path):
    f = fake_hms.project(tmp_path, ("     Area: 6\n", "     Area: 3840\n"))
    fake_hms.map_file(tmp_path, {"Upper Creek": 6.0, "Lake Side": 2.02, "Elsewhere": 9.0})
    m = hms_read.read(f)
    r = fake_hms.compute(m)
    assert hms_read.drawn(m) == pytest.approx({"Upper Creek": 6.0, "Lake Side": 2.02}, rel=1e-3)
    r.shapes = hms_read.drawn(m)
    found = in_order(basin.look(r))
    assert found[0].id == "hms_area_drawn" and "3,840 square miles" in found[0].says and "Acres typed as square miles" in found[0].says and "Lake Side" not in found[0].says
    r.shapes = {"Upper Creek": 3840 / 1.7, "Lake Side": 2.0}  # a sketch, or a part of the land that never drains
    assert [f.severity for f in basin.look(r) if f.id == "hms_area_drawn"] == ["note"]


def test_the_time_through_a_reach_is_held_against_its_length_on_the_map(tmp_path):
    """HEC's own reaches run at 2.7 to 11 ft/s. Ten times the K and a K in minutes do not."""
    fake_hms.map_file(tmp_path, {"Upper Creek": 6.0}, {"Creek": 3.0, "Elsewhere": 5.0})
    m = hms_read.read(fake_hms.project(tmp_path))
    assert hms_read.drawn(m) == pytest.approx({"Upper Creek": 6.0, "Creek": 3.0}, rel=1e-3)
    r = fake_hms.compute(m)
    r.shapes = hms_read.drawn(m)
    assert "hms_reach_speed" not in asked(r)  # three miles in one hour: 4.4 ft/s
    keys = m.elements["Creek"].block.keys
    for change, words in ((("Muskingum K", "10"), "0.44 ft/s"), (("Muskingum K", "0.02"), "220 ft/s"), (("Lag", "1"), "264 ft/s"), (("Length", "3"), "typed as 3 ft long, and on HEC-HMS's own map it has 15,840 ft")):
        m.elements["Creek"].block.keys = [(k, v) for k, v in keys if k != "Muskingum K"] + [change]
        assert any(f.id == "hms_reach_speed" and words in f.says for f in basin.look(r)), change


def test_a_storm_of_the_past_is_not_asked_for_what_only_a_design_flood_needs(tmp_path):
    r = ran(tmp_path, *OF_2004, depth=3.0)
    assert basin.purpose(r) == "past" and asked(r) == []


@pytest.mark.parametrize("name, hours, inches, purpose", [
    ("Sep2018", 28 * 24, 9.3, "past"), ("Apr 25", 72, 9.3, "past"), ("WY2005", 8736, 35.0, "past"), ("Gage 7", 28 * 24, 9.3, "past"), ("Gage 7", 72, 9.3, "design"), ("Gage 7", 72, 4.0, ""),
    ("2004 basin, PMP", 72, 25.0, "design"), ("2,000-yr", 72, 9.0, "design"), ("1 in 2000", 72, 9.0, "design"), ("Average of 60 yr, 1951-2010", 72, 9.0, "past")])
def test_what_a_run_is_for_is_told_by_its_name_its_length_and_its_rain(tmp_path, name, hours, inches, purpose):
    """HEC's example of September 2018 is a month long and has 9 inches of rain in all of it. It was taken for a design storm, and asked why its heaviest hour was so light."""
    r = ran(tmp_path, *OF_2004)
    r.model.run, r.model.basin, r.model.met = name, "Basin", []
    r.model.end = r.model.begin + dt.timedelta(hours=hours)
    for e in r.model.of("Subbasin"):
        r.series.pop((e.name.upper(), "PRECIP-INC"), None)
        r.series[e.name.upper(), "PRECIP-LOSS"], r.series[e.name.upper(), "PRECIP-EXCESS"] = np.array([0.0, inches]), np.array([0.0, 0.0])
    assert basin.purpose(r) == purpose


def test_a_unit_hydrograph_holds_one_inch(tmp_path):
    """HEC's Workshop A: a table read off the flood of 1972 holds 0.80 inches, and HEC-HMS loses a fifth of the runoff with it."""
    r = ran(tmp_path)
    assert all(abs(basin.watershed(r, e)["unit_in"] - 1) < 0.02 for e in r.model.of("Subbasin")) and "hms_unit_volume" not in asked(r)
    r.graphs["UPPER CREEK"] = 0.8 * r.graphs["UPPER CREEK"]
    f = next(f for f in basin.look(r) if f.id == "hms_unit_volume")
    assert f.severity == "wrong" and "holds 0.80 in of runoff" in f.says and "20% of the water that should run off Upper Creek is lost" in f.says
    r.graphs["UPPER CREEK"] = r.graphs["UPPER CREEK"] / 0.8 / 25.4
    r.model.elements["Upper Creek"].metric = r.model.metric = True
    r.model.elements["Upper Creek"].block.keys = [(k, str(float(v) * 2.589988) if k == "Area" else v) for k, v in r.model.elements["Upper Creek"].block.keys]
    assert basin.watershed(r, r.model.elements["Upper Creek"])["unit_in"] == pytest.approx(1, abs=0.02)  # there it is the flood from one millimeter


def test_a_warning_that_no_page_knows_is_passed_on_word_for_word(tmp_path):
    known = 'WARNING 40017:  Observed Discharge gage "Ford" at element "Creek" has some missing data.\n'
    assert not [f for f in basin.look(ran(tmp_path, said=known + "NOTE 15302:  Finished computing.")) if f.id == "hms_warned"]
    new = 'WARNING 49999:  The moon is full over subbasin "Upper Creek".'
    f = next(f for f in basin.look(ran(tmp_path / "2", said=known + 300 * (new + "\n"))) if f.id == "hms_warned")
    assert f.severity == "note" and f.evidence == [new.replace("  ", " ")]


def test_a_reach_that_hechms_calls_unstable_is_only_told_where_its_flow_is_smooth(tmp_path):
    """HEC's Upper Pearl River: 50 hours in 50 steps at 15 minutes. HEC-HMS warns, and what flows out of it is as smooth as what flows in."""
    said = 'WARNING 41169:  Muskingum routing is unstable with the given parameters for reach "Creek".'
    f = next(f for f in basin.look(ran(tmp_path, ("Muskingum Steps: 4", "Muskingum Steps: 1"), said=said)) if f.id == "hms_reach_odd")
    assert f.severity == "note" and "is smooth in this run" in f.says and "needs a time step between 24 and 96 minutes. It is 15." in " ".join(f.evidence)
    f = next(f for f in basin.look(ran(tmp_path / "3", ("Muskingum K: 1\n", "Muskingum K: 10\n"), said=said)) if f.id == "hms_reach_odd")  # 60 to 240 minutes: that is no slip in the steps
    assert f.severity == "check" and "needs a time step between 60 and 240 minutes" in " ".join(f.evidence)
    r = ran(tmp_path / "2", said=said)
    r.series["CREEK", "FLOW"] = 1.1 * r.series["CREEK", "FLOW"]
    f = next(f for f in basin.look(r) if f.id == "hms_reach_odd")
    assert f.severity == "check" and "larger" in f.says and any("41169" in x for x in f.evidence)


def test_a_model_is_held_against_the_project_of_the_same_dam(tmp_path):
    r = ran(tmp_path)
    known = {"sqmi": 8.1, "crest_ft": 652.0, "bed_ft": 603.0, "pool_ft": 638.0, "spillway_ft": 638.0, "need": "PMF", "need_in": 24.0, "need_hr": 24.0, "need_ratio": 1.0, "lag_hr": 2.0, "datum_ft": 0.0}
    assert asked(r, known) == []
    off = {f.id: f.says for f in basin.look(r, {**known, "spillway_ft": 634.0, "crest_ft": 656.0}) if f.severity != "note"}
    assert "638" in off["hms_spillway_level"] and "634" in off["hms_spillway_level"] and "hms_top_level" in off
    assert asked(r, {**known, "crest_ft": 1652.0, "bed_ft": 1603.0, "pool_ft": 1638.0, "spillway_ft": 1638.0}) == ["hms_level_apart"]
    assert asked(r, {**known, "sqmi": 20.0})[0].startswith("hms_area")


def test_the_bar_goes_on_while_hechms_computes(tmp_path):
    """Two years in steps of 5 minutes took HEC-HMS ten minutes in the lab."""
    m = hms_read.read(fake_hms.project(tmp_path))
    short = hms_read.seconds(m)
    m.end = m.begin + dt.timedelta(days=730)
    assert 6 < short < 10 and hms_read.seconds(m) > 20
    seen = []
    p = progress.Progress([progress.Step("hms", "HEC-HMS", 5.0, "hms_others")], watch=lambda v: seen.append(v["percent"]))
    p.start("hms")
    before = len(seen)
    out, err = hms_read._wait([sys.executable, "-c", "import sys, time; print('one', flush=True); time.sleep(1.5); print('two', file=sys.stderr)"], p, 30)
    assert (out.strip(), err.strip()) == ("one", "two") and len(seen) > before and seen[-1] > seen[before - 1]
    with pytest.raises(subprocess.TimeoutExpired):
        hms_read._wait([sys.executable, "-c", "import time; time.sleep(60)"], p, 0.5)


# ------------------------------------------------------------------ the command
@pytest.fixture
def stand_in(monkeypatch):
    how = {}

    def compute(m, say=lambda s: None, prog=None, timeout_s=0):
        r = fake_hms.compute(m, **{k: v for k, v in how.items() if k != "stops"})
        if "stops" in how:
            raise hms_read.Stopped("HEC-HMS could not compute the run.", hms_read.Ran(m, np.zeros(0), {}, {}, r.tables, r.rain, how["stops"], "4.13"))
        return r
    monkeypatch.setattr(hms_read, "compute", compute)
    return how


def test_the_command_says_what_the_run_is_and_what_is_wrong(tmp_path, stand_in):
    f = fake_hms.project(tmp_path, ("Overflow Coefficient: 2.7", "Overflow Coefficient: 1.5"))
    out = " ".join(CliRunner().invoke(check_run, [str(f)]).output.split())
    assert "HEC-HMS finished this run. 1 thing to look at." in out and "looks like a metric one" in out and "HEC-HMS Technical Reference Manual, Dam Tops" in out and "--project project.yaml" in out
    assert " ".join(CliRunner().invoke(check_run, [str(tmp_path), "--run", "Older"]).output.split()).startswith("The run 'Older'")  # the folder is enough
    cards = json.loads(CliRunner().invoke(check_run, [str(f), "--json"]).output)
    assert [c["id"] for c in cards] == ["hms_weir_coef"]


def test_where_hechms_stops_its_words_are_explained_and_the_files_looked_at(tmp_path, stand_in):
    stand_in |= {"stops": 'ERROR 40253:  Computed pool elevation, 660.3 ft, is above maximum table value for reservoir "Mill Pond".\nWARNING 15303:  Aborted run "PMF" at time 24Dec2026, 23:31:01.', "gage": MM}
    seen = others.look_over(fake_hms.project(tmp_path))
    assert not seen.finished and [f.id for f in seen.found] == ["hms_too_much_rain", "hms_table_top"]  # the rain is the reason, the table that ends only a consequence
    assert "Millimeters" in seen.found[0].says and "660.3 ft" in seen.found[1].says and {f.severity for f in seen.found} == {"stops"} and "The rain gage PMP 6 sq mi holds 610 in" in " ".join(seen.found[1].evidence)
    stand_in |= {"stops": 'ERROR 41940:  Snyder lag is not set for subbasin "Lake Side".\nERROR 40581:  Invalid constant loss rate (-0.1) for subbasin "Lake Side".', "gage": fake_hms.storm()}
    a, b = others.look_over(fake_hms.project(tmp_path / "2")).found
    assert a.says == "The field “Snyder lag” of subbasin “Lake Side” is empty." and a.evidence[1].startswith("Snyder's lag: the hours")
    assert b.says == "HEC-HMS cannot use the number -0.1 in the field “Constant loss rate” of subbasin “Lake Side”." and "0.30 to 0.45 in" in b.evidence[1]


def test_water_that_runs_in_a_circle_is_seen_in_the_files(tmp_path, stand_in):
    """HEC-HMS 4.13 stops there with nothing but: Simulation run failed."""
    stand_in["stops"] = ""
    seen = others.look_over(fake_hms.project(tmp_path, ("Reservoir: Mill Pond\n", "Reservoir: Mill Pond\n     Downstream: Creek\n")))
    assert [f.id for f in seen.found if f.severity == "stops"] == ["hms_loop"] and "Creek flows to Mill Pond flows to Creek" in seen.found[0].says


@pytest.mark.parametrize("args, says", [(["--dam", "Old Pond"], "has no reservoir 'Old Pond'. It has: Mill Pond."), (["--run", "x"], "has no simulation run 'x'")])
def test_a_wrong_name_gets_the_right_ones(tmp_path, stand_in, args, says):
    out = CliRunner().invoke(check_run, [str(fake_hms.project(tmp_path)), *args])
    assert out.exit_code == 1 and says in " ".join(out.output.split())


def test_something_else_is_turned_away(tmp_path):
    (tmp_path / "a.docx").write_text("x")
    for f, says in ((tmp_path / "a.docx", "is not something that OpenEAP can look over"), (tmp_path, "holds no model")):
        with pytest.raises(Said, match=says):
            others.look_over(f)


def test_without_hechms_the_way_to_it_is_said(tmp_path, monkeypatch):
    monkeypatch.setattr(hms_read, "find_hms", lambda: Program("HEC-HMS", None, "", False, "https://example.org"))
    out = CliRunner().invoke(check_run, [str(fake_hms.project(tmp_path))])
    assert out.exit_code == 1 and "HEC-HMS" in out.output and "Traceback" not in out.output


def test_the_page_in_the_app(tmp_path, stand_in, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    import openeap.project as P

    monkeypatch.setenv("OPENEAP_PROJECT", str(tmp_path / "none" / "project.yaml"))
    monkeypatch.setenv("OPENEAP_OFFLINE", "1")
    at = AppTest.from_file(str(Path(P.__file__).with_name("webui.py")), default_timeout=90).run()
    at.sidebar.radio[0].set_value("Check a model made elsewhere").run()
    box = next(t for t in at.text_input if t.label.startswith("The file"))
    box.set_value(str(tmp_path / "gone.hms")).run()
    assert "There is no file" in at.error[0].value
    f = fake_hms.project(tmp_path / "m", ("Constant Loss Rate: 0.1", "Constant Loss Rate: 2.54"))
    next(t for t in at.text_input if t.label.startswith("The file")).set_value(f'"{f}"').run()  # as Windows copies a path
    assert at.selectbox[0].options == ["PMF", "Older"]
    next(b for b in at.button if b.label == "Look it over").click().run()
    assert not at.exception, at.exception
    words = " ".join(m.value for m in [*at.markdown, *at.warning])
    assert "1 thing to look at" in words and "takes in 2.5 in of rain every hour" in words and "What to do" in words and "Mill Pond" in words
