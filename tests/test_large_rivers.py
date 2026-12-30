"""Dams on larger rivers: one storm over the whole watershed is too simple there, so OpenEAP asks for the design flood's peak from a study and brings its own flood to it."""

import re
import shutil

import numpy as np
import pytest
from test_guide import NID, by_path
from test_rain import MARYLAND, TABLE, made_up

from conftest import EX
from openeap.gates import Status
from openeap.guide import engine as E
from openeap.hec import hms_model, settings
from openeap.pipeline import Run, stage_hydrology
from openeap.research.evidence import EvidenceLog


def river(tmp_path, sqmi=300.0, dam=(), **hydrology):
    """A made-up dam in Maryland with the table of rain depths of Lake Needwood and a larger watershed."""
    (tmp_path / "inputs").mkdir(exist_ok=True)
    shutil.copy(EX / "inputs" / TABLE, tmp_path / "inputs" / "rain.csv")
    p = made_up(tmp_path, {**MARYLAND, "drainage_area_sqmi": sqmi, **dict(dam)}, atlas14_csv="inputs/rain.csv", **{"lag_hr": 12.0, "pmp_24hr_in": None, "pmp_source": None, **hydrology})
    run = Run(p, tmp_path / "out", offline=True)
    return run, {c.id: c for c in stage_hydrology(run).checks}


def test_a_studys_peak_carries_the_whole_flood(tmp_path):
    own, by = river(tmp_path)
    assert by["hydrology.large_watershed"].status is Status.SIGNOFF and "hydrology.sdf_peak" not in by
    peak = own.record.get("sdf.peak_inflow_cfs")
    run, by = river(tmp_path, sdf_peak_cfs=round(0.4 * peak))
    assert by["hydrology.sdf_peak"].status is Status.SIGNOFF and not {"hydrology.large_watershed", "hydrology.sdf_peak_reached"} & set(by)
    assert run.record.get("sdf.peak_inflow_cfs") == pytest.approx(0.4 * peak, rel=0.001)
    a, b = own.cache["sdf_routing"].inflow, run.cache["sdf_routing"].inflow
    assert np.allclose(b, 0.4 * a, rtol=0.001) and run.cache["flow_ratio"] == pytest.approx(0.4, rel=0.001)
    assert f"OpenEAP's own calculation gives {peak:,.0f} cfs" in by["hydrology.sdf_peak"].message and "no source given" in by["hydrology.sdf_peak"].message
    assert by["hydrology.sdf_peak"].value == {"cfs": round(0.4 * peak), "for": "PMF"}


def test_the_question_names_the_flood_that_the_rule_asks_for(tmp_path):
    _, by = river(tmp_path, hazard_profile="new_york_existing", sdf_peak_cfs=40_000)
    assert "the peak of 50% of the PMF, so 0.5 times the peak of the PMF itself" in by["hydrology.sdf_peak"].message
    run, by = river(tmp_path, dam={"hazard_class": "Low"}, sdf_peak_cfs=100)
    says = by["hydrology.sdf_peak"].message
    assert "the peak of the 100-year, 24-hour storm." in says and "times as much. Look again whether" in says and "cubic feet per second" in says
    run.project.input_sources["hydrology.sdf_peak_cfs"] = "user: spillway study of 2009 (2026-12-27)"
    says = next(c for c in stage_hydrology(run).checks if c.id == "hydrology.sdf_peak").message
    assert "from: Given by the user: spillway study of 2009" in says


def test_the_engineer_confirms_the_peak_that_the_plan_goes_by(tmp_path, monkeypatch):
    run, by = river(tmp_path)
    first, own = by["hydrology.large_watershed"], run.cache["sdf_routing"]
    assert f"Confirm {own.peak_inflow:,.0f} cfs" in first.message
    res = hms_model.HmsResults(own.t_hr, 1.004 * own.inflow, own.outflow, own.elev, own.storage_acft, meta={"version": "4.13"})
    monkeypatch.setattr(hms_model, "current", lambda r: (res, ""))
    c = next(c for c in stage_hydrology(run).checks if c.id == first.id)  # a plan in Iowa had 65,335 cfs, HEC-HMS's, and asked for a yes to 65,058
    assert f"Confirm {1.004 * own.peak_inflow:,.0f} cfs" in c.message and c.value["peak (cfs)"] == run.record.get("sdf.peak_inflow_cfs") != first.value["peak (cfs)"]


@pytest.mark.parametrize("sqmi, asks", [(20.0, False), (21.0, True)])
def test_which_watersheds_are_asked_about(tmp_path, sqmi, asks):
    _, by = river(tmp_path, sqmi)
    assert ("hydrology.large_watershed" in by) is asks
    if asks:
        assert "NRCS" in by["hydrology.large_watershed"].message and "several days of rain" not in by["hydrology.large_watershed"].message
        _, by = river(tmp_path, sqmi, lag_hr=30.0)
        assert "takes about 50 hours to answer in full" in by["hydrology.large_watershed"].message and "the 24 hours of the storm" in by["hydrology.large_watershed"].message


def test_the_pmp_of_a_large_watershed_is_held_against_the_rain_at_a_place(tmp_path):
    """The average over 15,000 square miles is less than the rain of the 1,000-year storm at one place. That was a failure that nobody could mend."""
    run, by = river(tmp_path, 15_000.0, lag_hr=60.0)
    pmp, point = run.record.get("pmp.p24_in"), run.record.get("atlas14.p24_1000yr_in")
    assert pmp < point and by["hydrology.pmp_vs_atlas14"].status is Status.PASS and "PMP over 10 sq mi" in by["hydrology.pmp_vs_atlas14"].message
    assert Status.FAIL not in {c.status for c in by.values()}
    _, by = river(tmp_path, 15_000.0, lag_hr=60.0, pmp_24hr_in=0.3 * pmp, pmp_source="a slip")
    assert by["hydrology.pmp_vs_atlas14"].status is Status.FAIL
    _, by = river(tmp_path, 5.0, lag_hr=2.0, pmp_24hr_in=point - 1.0, pmp_source="a slip")
    assert by["hydrology.pmp_vs_atlas14"].status is Status.FAIL and by["hydrology.pmp_vs_atlas14"].message.startswith("PMP (")
    west = {"longitude": -110.0, "latitude": 40.0, "state": "UT"}
    _, by = river(tmp_path, 900.0, west, pmp_24hr_in=point - 1.0, pmp_source="state's study")
    assert by["hydrology.pmp_vs_atlas14"].status is Status.WARN and "the average over a large watershed" in by["hydrology.pmp_vs_atlas14"].message
    _, by = river(tmp_path, 5.0, west, lag_hr=2.0, pmp_24hr_in=point - 1.0, pmp_source="state's study")
    assert by["hydrology.pmp_vs_atlas14"].status is Status.FAIL


def test_a_studys_peak_needs_no_pmp_where_the_maps_end(tmp_path):
    west = {"longitude": -110.0, "latitude": 40.0, "state": "UT"}
    _, by = river(tmp_path, 50.0, west)
    assert by["hydrology.pmp"].status is Status.FAIL and "or the peak of the design flood from a study of this dam (hydrology.sdf_peak_cfs)" in by["hydrology.pmp"].message
    run, by = river(tmp_path, 50.0, west, sdf_peak_cfs=30_000)
    assert by["hydrology.pmp"].status is Status.INFO and Status.FAIL not in {c.status for c in by.values()} and "hydrology.pmp_source" not in by
    assert run.record.get("sdf.peak_inflow_cfs") == 30_000 and "1000-yr" in run.record.get("sdf.storm") and "own calculation" not in by["hydrology.sdf_peak"].message
    assert "hydrology.pmp_24hr_in" not in {v.key for v in settings.hms(run).vars}
    assert hms_model.plan(run)["subbasins"][0]["ratio"] == pytest.approx(run.cache["flow_ratio"])
    p = run.project.model_copy(deep=True)
    p.dam.state, p.hydrology.atlas14_csv, p.hydrology.storm_method = "Oregon", None, "scs_type_ii"
    by = {c.id: c for c in stage_hydrology(Run(p, tmp_path / "out2", offline=True)).checks}
    assert by["hydrology.pmp"].status is Status.FAIL and "The study's peak is not enough" in by["hydrology.pmp"].message


def test_the_long_rise_of_a_large_river_is_not_strange():
    from openeap.expert import storm, trained

    def rises(lag_hr: float) -> float:
        t = np.arange(0, 24 + 8 * lag_hr, 5 / 60)
        q = 1000.0 * np.exp(-(((t - 12 - lag_hr) / lag_hr) ** 2)) + 1.0
        plan = {"subbasins": [{"area": 1000.0, "ratio": 1.0, "rain": [0.05] * 288, "baseflow": 0.0, "transform": "scs", "lag_hr": lag_hr}], "dt_min": 5,
                "reservoir": {"elev": [0.0, 10.0, 20.0], "storage": [0.0, 100.0, 300.0], "outflow": [0.0, 0.0, 5000.0]}}
        return storm.signs(plan, t, q, q, np.full(len(t), 10.0), np.full(len(t), 100.0), 10.0)["points_on_rise"]

    m = trained.model("hms")
    most = m.high[m.names.index("points_on_rise")]
    assert rises(2.0) == pytest.approx(24.5) and rises(40.0) == rises(80.0) <= most  # a river of 5,000 square miles rises for 840 steps, and no unaltered run of the training did for more than 167


def test_hec_hms_gets_the_ratio_and_the_side_streams_keep_the_rules(tmp_path):
    side = [{"comid": 7, "name": "Mill Brook", "peak_cfs": 900, "drainage_area_sqmi": 4.0, "river_mile": 1.5, "curve_number": 70, "suggested_cn": 70, "lag_hr": 1.0, "suggested_lag_hr": 1.0, "storm_factor": 1.0}]

    def plan(**kw):
        run, by = river(tmp_path, hazard_profile="new_york_existing", **kw)
        run.record.put("side_streams", side, "", "made up")
        return run, by, hms_model.plan(run), {v.key: v for v in settings.hms(run).vars}["hydrology.flow_ratio"]

    run, _, p, v = plan()
    assert [b["ratio"] for b in p["subbasins"]] == [0.5, 0.5] and v.value == 0.5 and "From the design flood rule (50% of the PMF)" in v.why
    whole = run.record.get("sdf.peak_inflow_cfs") / 0.5
    _, _, p, _ = plan(flow_ratio=0.7)
    assert [b["ratio"] for b in p["subbasins"]] == [0.7, 0.7]  # somebody's own ratio is for the storm over all of them, as before
    run, _, p, v = plan(sdf_peak_cfs=0.2 * whole)
    assert p["subbasins"][0]["ratio"] == pytest.approx(0.2, rel=0.001) and p["subbasins"][1]["ratio"] == 0.5
    assert v.value == v.suggested == p["subbasins"][0]["ratio"] and "Brings OpenEAP's flood to the study's peak" in v.why and not v.changed
    text = hms_model.write_project(p, tmp_path / "hms").with_name("Design_flood.basin").read_text()
    assert [float(x) for x in re.findall(r"Flow Ratio: ([\d.]+)", text)] == pytest.approx([0.2, 0.5], rel=0.001) and "Enable Flow Ratio: Yes" in text
    # a ratio that somebody sets by hand counts, and the gate says that it takes the flood away from the study
    run, by, p, v = plan(sdf_peak_cfs=0.2 * whole, flow_ratio=0.3)
    assert [b["ratio"] for b in p["subbasins"]] == [0.3, 0.5] and run.record.get("sdf.peak_inflow_cfs") == pytest.approx(0.3 * whole, rel=0.001)
    says = by["hydrology.sdf_peak_reached"]
    assert says.status is Status.WARN and "Somebody has set the ratio" in says.message and "With a ratio of 0.2 (hydrology.flow_ratio)" in says.message


MILL_BROOK = {"comid": 7, "name": "Mill Brook", "drainage_area_sqmi": 4.0, "river_mile": 1.5, "curve_number": 70, "hydraulic_length_ft": 20_000.0, "watershed_slope_pct": 4.0}


def test_side_streams_keep_their_floods_in_the_quick_estimate(tmp_path, monkeypatch):
    ev = EvidenceLog()
    ev.add(key="downstream.side_streams", value=[MILL_BROOK], source="made up", url="https://example.org", method="made up")
    monkeypatch.setattr(Run, "evidence", lambda self: ev)
    own, a = river(tmp_path)
    study, b = river(tmp_path, sdf_peak_cfs=round(0.2 * own.record.get("sdf.peak_inflow_cfs")))
    (before,), (after,) = own.record.get("side_streams"), study.record.get("side_streams")
    assert before["peak_cfs"] == after["peak_cfs"] > 0
    assert "scaled like the dam's flood (x1)" in a["hydrology.side_streams"].message and "scaled by the design flood rule (x1)" in b["hydrology.side_streams"].message


@pytest.mark.parametrize("dam, mouths, says", [
    (-77.1, (-77.1, -77.2), "each gets the HMR-51 PMP for the combined area at its confluence (one storm over the dam's watershed and the stream, so less than the dam's own depth), scaled"),
    (-110.0, (-110.0, -110.1), "each gets the dam's own PMP depth (one storm over the dam's watershed and the stream brings less, but the maps of HMR-51, which tell by how much, do not reach here: conservative), scaled"),
    (-104.9, (-104.9, -105.1), "so less than the dam's own depth), and 1 of them, where those maps do not reach, the dam's own depth, scaled")])
def test_the_rain_on_the_side_streams_is_told_as_it_is(tmp_path, monkeypatch, dam, mouths, says):
    ev = EvidenceLog()
    ev.add(key="downstream.side_streams", value=[{**MILL_BROOK, "comid": i, "river_mile": i + 1.5, "mouth": [lon, 40.0]} for i, lon in enumerate(mouths)], source="made up", url="https://example.org", method="made up")
    monkeypatch.setattr(Run, "evidence", lambda self: ev)
    run, by = river(tmp_path, 15.0, {"longitude": dam, "latitude": 40.0}, pmp_24hr_in=20.0, pmp_source="a study")
    assert says in by["hydrology.side_streams"].message
    assert [r["storm_in"] == 20.0 for r in run.record.get("side_streams")] == [x < -105 for x in mouths]


def test_side_streams_get_the_whole_storm_that_stands_in_for_the_pmp(tmp_path, monkeypatch):
    # The rule's share is one of the PMF. Half of the 1,000-year storm would be neither.
    from openeap.research.downstream import flood_day_side_flows

    ev = EvidenceLog()
    ev.add(key="downstream.side_streams", value=[MILL_BROOK], source="made up", url="https://example.org", method="made up")
    monkeypatch.setattr(Run, "evidence", lambda self: ev)

    def flows(**kw):
        run, by = river(tmp_path, 50.0, {"longitude": -110.0, "latitude": 40.0, "state": "UT"}, **kw)
        return run, by, flood_day_side_flows(run.project, [MILL_BROOK], run.ddf)

    *_, (none, why, _) = flows()
    assert none == [] and "enter the PMP" in why
    whole, by, ((brook,), basis, _) = flows(sdf_peak_cfs=30_000)
    assert brook["peak_cfs"] > 0 and "1000-yr" in basis and "unscaled. This storm stands in for the PMP" in by["hydrology.side_streams"].message
    half, _, ((also,), _, _) = flows(sdf_peak_cfs=30_000, hazard_profile="new_york_existing")
    assert also["peak_cfs"] == brook["peak_cfs"] == half.record.get("side_streams")[0]["peak_cfs"] == whole.record.get("side_streams")[0]["peak_cfs"]
    assert [b["ratio"] for b in hms_model.plan(half)["subbasins"]][1] == 1.0
    assert "The side streams get the whole storm." in {v.key: v for v in settings.hms(half).vars}["hydrology.flow_ratio"].why
    assert half.record.get("side_streams")[0]["storm_basis"] == "the dam's storm, point depth (no areal reduction)"


def test_a_storm_without_runoff_and_the_limits_of_the_ratio(tmp_path):
    run, by = river(tmp_path, dam={"hazard_class": "Low"}, curve_number=30, storm_depth_in=3.0, sdf_peak_cfs=5_000)
    assert by["hydrology.inflow"].status is Status.FAIL and "runs off nowhere at a curve number of 30" in by["hydrology.inflow"].message
    for study, low, high in ((None, 0.05, 3.0), (5_000, 0.005, 100.0)):
        run, _ = river(tmp_path, sdf_peak_cfs=study)
        v = {v.key: v for v in settings.hms(run).vars}["hydrology.flow_ratio"]
        assert (v.low, v.high) == (low, high) and v.low <= v.value <= v.high


def test_another_method_in_hec_hms_is_noticed(tmp_path):
    from types import SimpleNamespace as NS

    from openeap.gates import GateReport
    from openeap.pipeline import _is_the_studys

    run, _ = river(tmp_path, sdf_peak_cfs=50_000)

    def said(peak):
        rep = GateReport("hydrology")
        _is_the_studys(run, rep, NS(peak_inflow=peak), 0.4)
        return [c.message for c in rep.checks]

    assert said(50_900) == [] and "HEC-HMS gives another peak" in said(60_000)[0] and "With a ratio of 0.333" in said(60_000)[0]
    run.project.models.hms["transform_method"] = "clark"
    assert "in another way" in said(60_000)[0]


def test_the_checks_of_the_storm_model_go_by_the_studys_peak(tmp_path):
    from openeap.expert import storm

    run, _ = river(tmp_path, hazard_profile="new_york_existing")
    assert storm.known(run)["need_ratio"] == 0.5 and storm.known(run)["need_by"] == "the rule"
    whole = run.record.get("sdf.peak_inflow_cfs") / 0.5
    run, _ = river(tmp_path, hazard_profile="new_york_existing", sdf_peak_cfs=0.1 * whole)
    k = storm.known(run)
    assert k["need_ratio"] == pytest.approx(0.1, rel=0.001) and k["need_by"] == "the study's peak"
    off = [f for f in storm._against_the_place({"ratio_vs_need": 1.0}, k) if f.id == "hms_ratio_off"]
    assert len(off) == 1 and "what the study's peak asks for" in off[0].says


def test_a_share_of_a_flood_can_be_more_water_than_its_rain(tmp_path):
    """150% of the flood of a paved watershed: the check that no more runs off than falls stopped the project there."""
    run, by = river(tmp_path, 3.0, {"hazard_class": "Significant"}, lag_hr=1.0, hazard_profile="new_york_existing", curve_number=95)
    assert run.cache["flow_ratio"] == 1.5 and run.record.get("sdf.runoff_in") > run.record.get("sdf.rain_in")
    assert by["hydrology.runoff_le_rain"].status is Status.PASS and "before the ratio of 1.5" in by["hydrology.runoff_le_rain"].message


def draft(tmp_path, **more):
    d = E.Draft.from_nid(tmp_path / "dam" / "project.yaml", "MD00046", fetch=lambda i: {**NID, **more})
    E.autofill(d)
    return d


def test_guided_setup_asks_at_larger_rivers(tmp_path):
    d = draft(tmp_path)
    s = by_path(E.assess(d))["hydrology.sdf_peak_cfs"]
    assert s.need == "optional" and not s.ask and not s.blocks
    d = draft(tmp_path, drainageArea=347.0)
    s = by_path(E.assess(d))["hydrology.sdf_peak_cfs"]
    assert s.need == "recommended" and s.ask and not s.blocks and "has 347 square miles" in s.message and "Enter the peak of the PMF." in s.message
    d.record("hydrology.sdf_peak_cfs", 143_900.0, "user: spillway study of 2011 (2026-12-27)")
    s = by_path(E.assess(d))["hydrology.sdf_peak_cfs"]
    assert s.status == "done" and not s.ask
    proj, bad = d.validate()
    assert proj is not None and proj.hydrology.sdf_peak_cfs == 143_900, bad


def test_guided_setup_needs_no_pmp_with_a_studys_peak(tmp_path):
    d = draft(tmp_path)
    d.data["dam"].update(longitude=-110.0, latitude=40.0, state="Utah")
    s = by_path(E.assess(d))
    assert s["hydrology.pmp_24hr_in"].blocks and "enter that peak instead, and no PMP is needed" in s["hydrology.pmp_24hr_in"].message
    d.record("hydrology.sdf_peak_cfs", 30_000.0, "user: spillway study of 2011 (2026-12-27)")
    s = by_path(E.assess(d))
    assert not any(s[k].blocks or s[k].ask for k in ("hydrology.pmp_24hr_in", "hydrology.pmp_source"))
    d.data["dam"].update(longitude=-123.2, latitude=44.9, state="Oregon")  # without a table of rain depths the PMP gives the flood its shape
    s = by_path(E.assess(d))["hydrology.pmp_24hr_in"]
    assert s.blocks and "enter that peak instead" not in s.message
