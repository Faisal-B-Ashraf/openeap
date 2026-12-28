"""Where the design storm comes from: the four NRCS storm types, and dams in Oregon and Washington, which NOAA Atlas 14 does not cover."""

import numpy as np
import pytest
import yaml

from openeap import net
from openeap.data import atlas14
from openeap.gates.core import Status
from openeap.guide import engine
from openeap.hec import settings
from openeap.hydrology import SCS_TYPES, _scs_table, frequency_storm, scs_excess, scs_storm, scs_unit_hydrograph, storm_without_atlas14
from openeap.pipeline import Run, stage_hydrology
from openeap.plain import Said
from openeap.project import Project

from conftest import EX

TABLE = "atlas14_39.114_-77.1295.csv"
HOURS = (6, 8, 9.5, 10, 11.5, 12, 12.5, 14, 18)
HEC_HMS = {  # the share of the day's rain that has fallen by these hours, read from the results of HEC-HMS 4.13
    "I": (0.125, 0.194, 0.303, 0.515, 0.6555, 0.684, 0.7092, 0.77, 0.886),
    "IA": (0.206, 0.425, 0.55, 0.577, 0.645, 0.664, 0.683, 0.736, 0.8598),
    "II": (0.08, 0.12, 0.163, 0.181, 0.283, 0.663, 0.735, 0.82, 0.921),
    "III": (0.072, 0.114, 0.1659, 0.189, 0.298, 0.5, 0.702, 0.811, 0.928),
}


def heaviest(storm, hours):
    n = int(round(hours / storm.dt_hr))
    c = np.concatenate([[0.0], np.cumsum(storm.incr_in)])
    return float((c[n:] - c[:-n]).max() / c[-1])


@pytest.mark.parametrize("kind", HEC_HMS)
def test_the_nrcs_storms_are_those_of_hec_hms(kind):
    fallen = np.interp(HOURS, _scs_table()["hour"], _scs_table()[kind])
    assert np.abs(fallen - HEC_HMS[kind]).max() < 0.0006
    s = scs_storm(7.0, 0.1, kind)
    assert s.total_in == pytest.approx(7.0) and (s.incr_in > 0).all() and len(s.incr_in) == 240
    hour, six = {"I": (0.281, 0.578), "IA": (0.171, 0.468), "II": (0.454, 0.707), "III": (0.404, 0.7085)}[kind]
    assert heaviest(s, 1) == pytest.approx(hour, abs=0.001) and heaviest(s, 6) == pytest.approx(six, abs=0.001)


def test_a_quick_watershed_gets_the_whole_burst_of_type_iii():
    """With a table in steps of a quarter and half an hour the peak of this one square mile came out a quarter too small."""
    s = scs_storm(7.0, 5 / 60, "III")
    peak = np.convolve(scs_excess(s, 75.0), scs_unit_hydrograph(1.0, 0.15, 5 / 60).q_cfs_per_in).max()
    hour, share = [0, 2, 4, 6, 7, 8, 8.5, 9, 9.5, 9.75, 10, 10.5, 11, 11.5, 11.75, 12, 12.5, 13, 13.5, 14, 16, 20, 24], [
        0, .020, .043, .072, .089, .115, .130, .148, .167, .178, .189, .216, .250, .298, .339, .500, .702, .751, .785, .811, .886, .957, 1.0]
    s.incr_in = np.diff(np.interp(np.arange(0, 24 + 1e-9, 5 / 60), hour, share)) * 7.0
    coarse = np.convolve(scs_excess(s, 75.0), scs_unit_hydrograph(1.0, 0.15, 5 / 60).q_cfs_per_in).max()
    assert 1.2 < peak / coarse < 1.4


@pytest.mark.parametrize("place, lat, lon, kind", [
    ("Salem", 44.94, -123.03, "IA"), ("Medford", 42.33, -122.87, "IA"), ("Seattle", 47.61, -122.33, "IA"), ("Vancouver", 45.63, -122.67, "IA"),
    ("Bend", 44.06, -121.31, "II"), ("Klamath Falls", 42.22, -121.78, "II"), ("Yakima", 46.60, -120.51, "II"), ("Spokane", 47.66, -117.43, "II")])
def test_which_storm_on_which_side_of_the_cascades(place, lat, lon, kind):
    assert SCS_TYPES[storm_without_atlas14(lat, lon)] == kind


def made_up(tmp_path, dam=(), **hydrology):
    d = yaml.safe_load((EX / "project.yaml").read_text(encoding="utf-8"))
    d["dam"].update({"state": "Oregon", "latitude": 44.9, "longitude": -123.2, "name": "Made-up Dam", "nid_id": None, **dict(dam)})
    for k in ("storm_method", "atlas14_csv"):
        d["hydrology"].pop(k, None)
    d["hydrology"].update(hydrology)
    p = Project.model_validate(d)
    p.root = str(tmp_path)
    return p


def hydrology(tmp_path, dam=(), **values):
    run = Run(made_up(tmp_path, dam, **values), tmp_path / "out", offline=True)
    return run, {c.id: c for c in stage_hydrology(run).checks}


EAST = {"state": "WA", "latitude": 46.6, "longitude": -120.5, "hazard_class": "Low"}
MARYLAND = {"state": "MD", "latitude": 39.1, "longitude": -77.1}


def test_a_project_there_takes_that_storm_unless_somebody_chose_another(tmp_path):
    assert made_up(tmp_path).hydrology.storm_method == "scs_type_ia"
    assert made_up(tmp_path, EAST).hydrology.storm_method == "scs_type_ii"
    assert made_up(tmp_path, storm_method="scs_type_i").hydrology.storm_method == "scs_type_i"
    assert made_up(tmp_path, atlas14_csv="inputs/own.csv").hydrology.storm_method == "atlas14_balanced"
    assert made_up(tmp_path, MARYLAND).hydrology.storm_method == "atlas14_balanced"


def test_the_storm_of_a_typed_depth(tmp_path):
    h = made_up(tmp_path, EAST).hydrology
    s = frequency_storm(h, None, 100, 0.1, 2.6)
    assert s.total_in == pytest.approx(2.6) and heaviest(s, 1) == pytest.approx(0.454, abs=0.001)
    with pytest.raises(Said, match="storm_depth_in"):
        frequency_storm(h, None, 100, 0.1)
    h.storm_method = "atlas14_balanced"  # this one is made of the table
    with pytest.raises(Said, match="NRCS storm type"):
        frequency_storm(h, None, 100, 0.1, 2.6)


def test_the_design_flood_of_a_dam_in_oregon(tmp_path):
    run, by = hydrology(tmp_path, pmp_24hr_in=12.0, pmp_source="HMR-57")
    assert Status.FAIL not in {c.status for c in by.values()}
    assert by["hydrology.pmp_vs_atlas14"].status is Status.WARN and "does not cover Oregon" in by["hydrology.pmp_vs_atlas14"].message
    assert run.record.get("sdf.peak_inflow_cfs") > 0


def test_no_pmp_and_no_depth_there(tmp_path):
    p = made_up(tmp_path)
    p.hydrology.pmp_24hr_in = None
    by = {c.id: c for c in stage_hydrology(Run(p, tmp_path / "out", offline=True)).checks}
    assert by["hydrology.pmp"].status is Status.FAIL and "HMR-57" in by["hydrology.pmp"].message
    _, by = hydrology(tmp_path, {"hazard_class": "Low"})
    says = by["hydrology.atlas14"]
    assert says.status is Status.FAIL and "does not cover Oregon" in says.message and "hydrology.storm_depth_in" in says.message and "SPR 656" in says.message
    run, by = hydrology(tmp_path, EAST, storm_depth_in=2.6)
    assert Status.FAIL not in {c.status for c in by.values()} and by["hydrology.storm_depth"].status is Status.SIGNOFF
    assert "2.6 in within 24 hours" in by["hydrology.storm_depth"].message and run.record.get("sdf.peak_inflow_cfs") > 0


def test_a_covered_state_without_its_table(tmp_path):
    _, by = hydrology(tmp_path, MARYLAND)
    says = by["hydrology.atlas14"]
    assert says.status is Status.FAIL and "without the internet" in says.message and "NRCS storm type" in says.message
    _, by = hydrology(tmp_path, MARYLAND, storm_method="scs_type_ii")
    assert Status.FAIL not in {c.status for c in by.values()}


def test_an_answer_that_is_no_table_is_not_kept(tmp_path, monkeypatch):
    page = type("Answer", (), {"text": "<html>result = 'none'; Error 3.0: Selected location is not within a project area</html>"})
    monkeypatch.setattr(net, "get", lambda *a, **k: page)
    with pytest.raises(Said, match="covers every state but Oregon and Washington"):
        atlas14.fetch(44.9, -123.2, tmp_path / "atlas14.csv")
    assert not (tmp_path / "atlas14.csv").exists()
    page.text = (EX / "inputs" / TABLE).read_text()
    assert atlas14.fetch(39.114, -77.1295, tmp_path / "atlas14.csv").depth(100, 24.0) == 8.34 and (tmp_path / "atlas14.csv").exists()


def table_for(lat, lon):
    """Lake Needwood's table as if it had been made for another point."""
    return (EX / "inputs" / TABLE).read_text().replace("Latitude: 39.114 ", f"Latitude: {lat} ").replace("Longitude: -77.1295 ", f"Longitude: {lon} ")


def test_the_table_that_openeap_has_fetched_serves_without_the_internet(tmp_path):
    """At a dam in Missouri the finished floods of HEC-RAS counted as out of date with --offline: OpenEAP did not look into the folder where it had saved the table, and knew no design flood."""
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "atlas14.csv").write_text(table_for(39.1, -77.1), encoding="utf-8")
    run, by = hydrology(tmp_path, MARYLAND)
    assert run.ddf().depth(100, 24.0) == 8.34 and Status.FAIL not in {c.status for c in by.values()} and run.record.get("sdf.peak_inflow_cfs") > 0


def test_a_saved_table_of_another_place_is_fetched_anew(tmp_path, monkeypatch):
    """The dam's point was changed, or the folder copied for another dam. The rain of the old place stayed in use without a word."""
    saved, asked_for = tmp_path / "atlas14.csv", []
    saved.write_text(table_for(39.114, -77.1295), encoding="utf-8")

    def answer(url, params, **k):
        asked_for.append((params["lat"], params["lon"]))
        return type("Answer", (), {"text": table_for(params["lat"], params["lon"]).replace("8.34", "6.12")})

    monkeypatch.setattr(net, "get", answer)
    assert atlas14.fetch(39.1141, -77.1290, saved).depth(100, 24.0) == 8.34 and not asked_for  # the same place
    assert atlas14.fetch(38.2, -78.4, saved).depth(100, 24.0) == 6.12 and asked_for == [(38.2, -78.4)]
    assert atlas14.fetch(38.2, -78.4, saved).depth(100, 24.0) == 6.12 and len(asked_for) == 1  # and that one is kept now
    run, by = hydrology(tmp_path, MARYLAND)
    (tmp_path / "out").mkdir(exist_ok=True)
    (tmp_path / "out" / "atlas14.csv").write_text(table_for(38.2, -78.4), encoding="utf-8")
    run = Run(run.project, tmp_path / "out", offline=True)
    assert run.ddf() is None and "no table for this place" in run.cache["no_ddf"]


@pytest.mark.parametrize("lat, sqmi, far", [(39.2, 5.0, False), (39.5, 5.0, True), (39.5, 300.0, False)])
def test_a_table_in_the_project_that_is_for_another_place_is_asked_about(tmp_path, lat, sqmi, far):
    """NOAA's page opens at a point of its own, and a table saved there without moving it is no table of this dam. One for the middle of a large watershed is."""
    (tmp_path / "own.csv").write_text(table_for(lat, -77.1), encoding="utf-8")
    _, by = hydrology(tmp_path, {**MARYLAND, "drainage_area_sqmi": sqmi}, atlas14_csv="own.csv", sdf_peak_cfs=None)
    says = by.get("hydrology.atlas14_place")
    assert (says is not None) == far
    if far:
        assert says.status is Status.WARN and "28 miles from the dam" in says.message and "39.1, -77.1" in says.message
        assert says.value == pytest.approx(27.6, abs=0.1)


def test_such_a_table_is_not_taken_in_the_setup(tmp_path):
    from openeap.guide.files import read_file

    here, there = {"latitude": 39.11, "longitude": -77.13, "drainage_area_sqmi": 12.0}, {"latitude": 35.8363, "longitude": -79.0311}
    data = table_for(39.114, -77.1295).encode()
    assert read_file("atlas14", data, "a.csv", tmp_path, here).ok and read_file("atlas14", data, "a.csv", tmp_path).ok
    no = read_file("atlas14", data, "b.csv", tmp_path, there)
    assert not no.ok and "250 miles from the dam" in no.problems[0] and "35.8363 and -79.0311" in no.problems[0] and not (tmp_path / "inputs" / "b.csv").exists()


def test_no_sheet_for_hec_hms_without_a_design_flood(tmp_path):
    """West of the 105th meridian somebody has to enter the PMP. OpenEAP said so, and then stopped at a mistake of its own where it wrote the sheet for HEC-HMS."""
    from click.testing import CliRunner

    from openeap.cli import main

    d = yaml.safe_load((EX / "project.yaml").read_text(encoding="utf-8"))
    d["dam"].update(state="Colorado", latitude=40.4938, longitude=-106.706, nid_id=None, name="Made-up Dam")
    d["hydrology"].update(pmp_24hr_in=None, pmp_source=None, atlas14_csv="own.csv")
    (tmp_path / "own.csv").write_text(table_for(40.4938, -106.706), encoding="utf-8")
    sheets, asks = tmp_path / "out" / "hec", ["run", str(tmp_path / "project.yaml"), "--offline", "--through", "breach"]

    def run(**hydrology):
        d["hydrology"].update(hydrology)
        (tmp_path / "project.yaml").write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
        res = CliRunner().invoke(main, asks)
        assert res.exit_code == 0 and "mistake of its own" not in res.output, res.output
        return res.output

    assert "None for HEC-HMS yet" not in run(pmp_24hr_in=18.0, pmp_source="a study") and "Peak inflow" in (sheets / "hms_setup.md").read_text(encoding="utf-8")
    assert "The design flood comes from the PMP" in (said := run(pmp_24hr_in=None, pmp_source=None)) and "None for HEC-HMS yet: the design flood cannot be computed" in said
    assert not list(sheets.glob("hms_*")) and "Sunny-day" in (sheets / "ras_breach_data.md").read_text(encoding="utf-8")


def asked(tmp_path, state, lat, lon, hazard):
    f = tmp_path / "project.yaml"
    f.write_text(yaml.safe_dump({"project": {"name": "x"}, "hydrology": {}, "dam": {"name": "Made-up Dam", "latitude": lat, "longitude": lon, "state": state, "hazard_class": hazard,
                                                                                 "drainage_area_sqmi": 3.0, "height_ft": 40, "max_storage_acft": 500}}))
    return {s.req.path: s for s in engine.assess(engine.Draft.load(f))}


def test_setup_asks_for_the_rain_only_there(tmp_path):
    st = asked(tmp_path, "Washington", 46.6, -120.5, "Low")
    assert st["hydrology.storm_depth_in"].ask and "Technical Note 3" in st["hydrology.storm_depth_in"].message
    assert not st["hydrology.atlas14_csv"].ask and "does not cover Washington" in st["hydrology.atlas14_csv"].message
    st = asked(tmp_path, "Oregon", 44.9, -123.2, "High")
    assert st["hydrology.pmp_24hr_in"].ask and "HMR-57" in st["hydrology.pmp_24hr_in"].message and not st["hydrology.storm_depth_in"].ask
    st = asked(tmp_path, "Maryland", 39.1, -77.1, "Low")
    assert st["hydrology.atlas14_csv"].status == "will_fetch" and not st["hydrology.storm_depth_in"].ask


def test_the_storms_on_the_list(tmp_path):
    def storms(dam, **h):
        return next(v for v in settings.hms(Run(made_up(tmp_path, dam, pmp_24hr_in=12.0, pmp_source="x", **h), tmp_path / "out", offline=True)).vars if v.key == "hydrology.storm_method")

    there, east = storms({}), storms(MARYLAND, atlas14_csv=str(EX / "inputs" / TABLE))
    assert list(there.choices) == ["scs_type_i", "scs_type_ia", "scs_type_ii", "scs_type_iii"] and there.shown == "SCS Type IA"
    assert list(east.choices) == ["atlas14_balanced", "scs_type_ii", "scs_type_iii"]
