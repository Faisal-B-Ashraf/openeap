import subprocess
import sys
from datetime import date

import pytest
import yaml

from openeap.eap import build
from openeap.gates import Status
from openeap.pipeline import (Run, run_all, stage_breach, stage_eap, stage_hydraulics, stage_hydrology, stage_intake,
                              stage_research)
from openeap.project import Project


def _run(example, **kw):
    return Run(Project.load(example / "project.yaml"), example / "out", offline=True, **kw)


def test_pipeline_stops_at_first_closed_gate(example):
    r = _run(example)
    reps = run_all(r)
    assert [x.stage for x in reps] == ["research"]  # no research log: needs a sign-off to proceed on manual data
    assert any(c.id == "research.not_run" and c.status == Status.WARN for c in reps[0].checks)


def test_full_example_with_signoffs(example, monkeypatch):
    r = _run(example)
    for f in (stage_intake, stage_hydrology, stage_breach):
        rep = f(r)
        assert not rep.failures, [c.message for c in rep.failures]
    r.save()
    subprocess.check_call([sys.executable, str(example / "make_synthetic_ras_results.py"),
                           str(example / "out" / "calc_record.json"), str(example / "ras_results")])
    rep = stage_hydraulics(r)
    assert not rep.failures, [c.message for c in rep.failures]
    # approve everything as a test engineer
    stage_research(r)
    for st in ("research", "intake", "hydrology", "breach", "hydraulics"):
        for c in r.reports[st].needs_signoff():
            r.signoffs.record(c.id, "approve", "Test Engineer, PE", "test", c.value)
        assert r.reports[st].is_open(r.signoffs)
    rep = stage_eap(r)
    ids = {c.id: c.status for c in rep.checks}
    assert ids["eap.sections"] == Status.PASS
    assert ids["eap.map.sdf"] == Status.PASS and ids["eap.map.sunny_day"] == Status.PASS
    assert not rep.failures, [c.message for c in rep.failures]
    assert (example / "out" / "EAP_draft.docx").stat().st_size > 50_000
    md = (example / "out" / "EAP_draft.md").read_text()
    for title in ("Notification Flowcharts", "Response Process", "Inundation Maps", "Appendix B"):
        assert title in md
    assert "28.6 ft (an estimate: no record gives it)" in md  # the normal pool
    assert "approved by Test Engineer, PE, 20" in md
    said = "These floods are not validated: nothing in this project shows that an official source has confirmed them."
    assert said in md and "a flood can be wrong without one of these" in md  # a sign-off does not change that
    review = next(c for c in r.reports["hydraulics"].checks if c.id == "hydraulics.model_review").message
    assert review.count(said) == 1 and "60% within 2 ft" not in review  # that is about models that OpenEAP made
    # the approval of the draft lasts through another day and the other decisions, and ends when anything in the plan changes
    now = lambda: {"draft": build._mark_of(r, build.default_sections(r))}  # noqa: E731
    pe = next(c for c in rep.checks if c.id == "eap.pe_approval")
    assert pe.status == Status.SIGNOFF and pe.value == now()
    for c in rep.needs_signoff():
        r.signoffs.record(c.id, "approve", "Test Engineer, PE", value=c.value)
    monkeypatch.setattr(build, "date", type("Later", (), {"today": staticmethod(lambda: date(2031, 5, 4))}))
    assert pe.value == now()
    r.project.contacts[0].phone = "301-555-0199"
    assert pe.value != now()
    # key physical sanity on the worked example
    rec = r.record
    assert rec.get("sdf.peak_outflow_cfs") < rec.get("sdf.peak_inflow_cfs")
    assert abs(rec.get("sdf.mass_balance_error_pct")) < 0.01
    assert rec.get("breach.sdf.peak_outflow_cfs") > rec.get("breach.sunny_day.peak_outflow_cfs")


def test_a_peak_that_the_water_below_the_dam_holds_back_is_no_mistake(example):
    """HEC-RAS lets a quarter of OpenEAP's own peak out of a dam: a red line, unless the water below the dam stands nearly as high as the reservoir."""
    import csv

    r = _run(example)
    for f in (stage_intake, stage_hydrology, stage_breach):
        f(r)
    r.save()
    subprocess.check_call([sys.executable, str(example / "make_synthetic_ras_results.py"), str(example / "out" / "calc_record.json"), str(example / "ras_results")])
    pool, head, own = (r.record.get(f"breach.sunny_day.{k}") for k in ("failure_pool_elev_ft", "hw_ft", "peak_outflow_cfs"))
    path = example / "ras_results" / "profiles.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8", newline="")))
    first = min((x for x in rows if x["scenario"] == "sunny_day"), key=lambda x: float(x["river_mile"]))

    def says(share, level):
        first.update(peak_flow_cfs=f"{share * own:.0f}", peak_wse_ft=f"{level:.2f}")
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        return next(c for c in stage_hydraulics(r).checks if c.id == "hydraulics.sunny_day.peak_vs_screening")

    model = lambda: next(c for c in r.reports["hydraulics"].checks if c.id == "hydraulics.model_review").value  # noqa: E731

    assert says(0.25, pool - 0.8 * head).status == Status.FAIL
    was = model()
    held = says(0.25, pool - 0.1 * head)
    assert was["software"] == model()["software"] and was["model"] != model()["model"]  # other results: what was approved is not this model
    assert says(0.25, pool - 0.8 * head) and model() == was
    assert held.status == Status.WARN and "rises to 90% of the depth" in held.message and "holds the flow back" in held.message
    assert says(0.25, pool + 300).status == Status.FAIL  # the results stand on another datum
    assert "holds the flow back" not in says(1.6, pool - 0.1 * head).message and says(0.9, pool - 0.1 * head).status == Status.PASS


def test_changed_input_invalidates_signoff(example):
    r = _run(example)
    stage_intake(r)
    c = next(c for c in r.reports["intake"].checks if c.id == "intake.hazard_class")
    r.signoffs.record(c.id, "approve", "PE", value=c.value)
    data = yaml.safe_load((example / "project.yaml").read_text())
    data["dam"]["hazard_class"] = "Significant"
    (example / "project.yaml").write_text(yaml.safe_dump(data))
    r2 = _run(example)
    stage_intake(r2)
    assert any(x.id == "intake.hazard_class" for x in r2.reports["intake"].blocking(r2.signoffs))


@pytest.mark.parametrize("name, asks", [("SCNONAME 39005", True), ("MO NO NAME (INNSBROOK ESTATES)", True), ("Unnamed Dam", True), ("Unknown", True),
                                        ("No Business Creek Dam", False), ("Lake Needwood Dam", False)])
def test_a_stand_in_for_a_name_is_asked_about(example, name, asks):
    """One dam in twelve has no name in the national inventory, or only such a stand-in. The people on the flowchart have to know which dam is meant."""
    data = yaml.safe_load((example / "project.yaml").read_text())
    data["dam"]["name"] = name
    (example / "project.yaml").write_text(yaml.safe_dump(data))
    r = _run(example)
    stage_intake(r)
    assert [c.value for c in r.reports["intake"].checks if c.id == "intake.dam_name"] == ([name] if asks else [])


def test_narrative_with_invented_number_fails(example):
    r = _run(example)
    for f in (stage_intake, stage_hydrology, stage_breach):
        f(r)
    rep = stage_eap(r, {"purpose": "The dam could release 999,999 cfs."})
    assert any(c.id == "eap.provenance.purpose" and c.status == Status.FAIL for c in rep.checks)
    rep = stage_eap(r, {"purpose": f"Peak breach outflow is about {r.record.get('breach.sdf.peak_outflow_cfs'):,} cfs."})
    assert any(c.id == "eap.provenance.purpose" and c.status == Status.PASS for c in rep.checks)


def test_pmp_is_read_from_hmr51_when_not_given(example):
    r = _run(example)
    stage_intake(r)
    rep = stage_hydrology(r)
    ids = {c.id: c for c in rep.checks}
    src = ids["hydrology.pmp_source"]
    assert src.status == Status.SIGNOFF and "HMR-51" in src.message and "Fig 20" in src.message and "Fig 25" in src.message
    assert 33.0 < r.record.get("pmp.p24_in") < 37.0  # Rockville, MD, 12.8 sq mi
    assert "hydrology.pmp" not in ids


def test_pmp_outside_hmr51_fails_without_a_depth(example):
    data = yaml.safe_load((example / "project.yaml").read_text())
    data["dam"]["longitude"] = -110.0  # west of the 105th meridian: HMR-51 does not apply
    (example / "project.yaml").write_text(yaml.safe_dump(data))
    r = _run(example)
    stage_intake(r)
    rep = stage_hydrology(r)
    c = next(c for c in rep.checks if c.id == "hydrology.pmp")
    assert c.status == Status.FAIL and "105th meridian" in c.message


def test_entered_pmp_far_from_hmr51_is_flagged(example):
    data = yaml.safe_load((example / "project.yaml").read_text())
    data["hydrology"]["pmp_24hr_in"] = 25.0
    data["hydrology"]["pmp_source"] = "state study (test)"
    (example / "project.yaml").write_text(yaml.safe_dump(data))
    r = _run(example)
    stage_intake(r)
    rep = stage_hydrology(r)
    assert any(c.id == "hydrology.pmp_vs_hmr51" and c.status == Status.WARN for c in rep.checks)


def test_nid_intake_mapping():
    import json
    from conftest import EX
    from openeap.intake import project_from_nid

    inv = json.loads((EX / "inputs" / "nid_MD00046.json").read_text())
    proj, notes = project_from_nid(inv)
    d = proj["dam"]
    assert d["hazard_class"] == "High" and d["height_ft"] == 65 and d["max_storage_acft"] == 7023
    assert abs(d["outlets"][0]["crest_elev_ft"] - 51.88) < 0.02


def test_nid_spillway_width_that_cannot_pass_the_discharge():
    """One in three NID records with a width and a discharge: 1 ft for a riser beside the discharge of the whole dam."""
    import json
    from conftest import EX
    from openeap.hydrology import Reservoir
    from openeap.intake import place_spillway, project_from_nid
    from openeap.project import Dam

    inv = json.loads((EX / "inputs" / "nid_MD00046.json").read_text())
    inv.update(damHeight=37, maxDischarge=1707, spillwayWidth=1, normalStorage=510, maxStorage=516, surfaceArea=15)
    for width, why in ((1, "would need 69 ft of water"), (None, "gives no spillway width")):
        inv["spillwayWidth"] = width
        proj, notes = project_from_nid(inv)
        d = Dam(**proj["dam"])
        o, r = d.outlets[0], Reservoir(d)
        assert abs(o.crest_elev_ft - d.normal_pool_elev_ft) < 0.1  # not 32 ft below the streambed
        assert abs(r.outflow(d.crest) - 1707) < 10
        assert why in o.source and any("real crest" in n for n in notes)
    dam = {**proj["dam"], "normal_pool_elev_ft": 18.2}  # the pool the lidar saw
    assert "18.2" in place_spillway(dam) and dam["outlets"][0]["crest_elev_ft"] == 18.2
    assert abs(Reservoir(Dam(**dam)).outflow(37.0) - 1707) < 10 and place_spillway(dam) == ""
    dam["normal_pool_elev_ft"] = 17.0
    assert "17 ft" in place_spillway(dam)  # it follows again
    dam["outlets"][0]["crest_elev_ft"] = 20.0  # the engineer's own crest stays
    assert place_spillway({**dam, "normal_pool_elev_ft": 15.0}) == "" and dam["outlets"][0]["crest_elev_ft"] == 20.0
    for width, flow, says in ((138138, 655, "over the NID's width of 138,138 ft that would be 0.16 in of water"), (64, 32, "over the NID's width of 64 ft that would be 3.6 in of water")):
        d = Dam(**project_from_nid({**inv, "spillwayWidth": width, "maxDischarge": flow, "normalStorage": 140})[0]["dam"])  # typed twice, and the flow of a pipe beside the width of the spillway
        o = d.outlets[0]
        assert says in o.source and "don't belong together" in o.source and o.crest_elev_ft < 0.9 * 37 and abs(Reservoir(d).outflow(d.crest) - flow) < 0.01 * flow + 1
    wall = {**inv, "damHeight": 15, "damLength": 450, "spillwayWidth": 480, "maxDischarge": 160, "primaryDamTypeId": 7}  # the river runs over all of a low wall
    o = project_from_nid(wall)[0]["dam"]["outlets"][0]
    assert o["length_ft"] == 480 and o["crest_elev_ft"] == pytest.approx(14.77, abs=0.01)
    inv.update(spillwayWidth=40)  # a width that can be right stays
    o = project_from_nid(inv)[0]["dam"]["outlets"][0]
    assert o["length_ft"] == 40 and not place_spillway({**proj["dam"], "outlets": [o], "normal_pool_elev_ft": 18.2})
    dam = {**proj["dam"], "outlets": [dict(o)], "normal_pool_elev_ft": 34.0}  # but not with its crest 3 ft below the pool: the reservoir would run off
    assert "to 34 ft" in place_spillway(dam) and dam["outlets"][0]["length_ft"] > 100 and "3.0 ft below the normal pool" not in o["source"]
    assert abs(Reservoir(Dam(**dam)).outflow(37.0) - 1707) < 10 and "ft below the normal pool, so it is taken as" in dam["outlets"][0]["source"]
    dam["normal_pool_elev_ft"] = 33.0
    assert "to 33 ft" in place_spillway(dam)  # and it follows from then on
    for own in ({"length_ft": 60.0}, {"crest_elev_ft": 30.0}, {"source": "record drawings"}):  # the engineer's own numbers stay
        assert place_spillway({**dam, "outlets": [{**o, **own}], "normal_pool_elev_ft": 34.0}) == ""
    assert place_spillway({**dam, "outlets": [dict(o)], "normal_pool_elev_ft": 36.9}) == ""  # it would be longer than the dam


def test_a_dam_with_an_accent_is_written_and_read_alike_on_every_computer(tmp_path, monkeypatch):
    """The page of OpenEAP works in the alphabet Windows is set to, the runs that it starts in UTF-8."""
    from openeap import plain
    from openeap.guide.engine import Draft

    name = "Presa del Río Grande, Kāneʻohe ≥ 25 ft"
    d = Draft.new(tmp_path / "project.yaml", name, 18.4, -66.9)
    d.save()
    assert name.encode("utf-8") in (tmp_path / "project.yaml").read_bytes()
    assert Draft.load(tmp_path / "project.yaml").data["dam"]["name"] == name
    old = tmp_path / "older.yaml"  # what version 0.11 wrote on Windows
    old.write_bytes("name: Río Grande\n".encode("cp1252"))
    monkeypatch.setattr(plain.locale, "getpreferredencoding", lambda ask=True: "cp1252")
    assert plain.read_yaml(old) == {"name": "Río Grande"}
    (tmp_path / "t.csv").write_text("\ufeffname,mile\r\nCañón Rd,2.5\r\n", encoding="utf-8")  # as Excel saves it
    assert plain.read_rows(tmp_path / "t.csv") == [{"name": "Cañón Rd", "mile": "2.5"}]


def test_a_number_of_numpys_own_kind_does_not_stop_a_file():
    import numpy as np

    from openeap.plain import to_yaml

    x = {"a": np.float64(0.0), "b": [np.int64(3), (np.float32(0.5), None)], "c": {"d": np.arange(3), "e": np.bool_(True)}, "f": "text"}
    assert yaml.safe_load(to_yaml(x)) == {"a": 0.0, "b": [3, [0.5, None]], "c": {"d": [0, 1, 2], "e": True}, "f": "text"}


def test_a_flood_that_grows_where_a_stream_comes_in_needs_no_explaining():
    from openeap.pipeline import _grows

    rows = [{"river_mile": m, "peak_flow_cfs": q} for m, q in ((0.0, 7900.0), (0.5, 7850.0), (1.0, 20300.0), (1.5, 20250.0), (2.0, 24000.0))]
    creek = {"name": "Fox Creek", "river_mile": 0.95, "peak_cfs": 12700.0, "mean_flow_cfs": 9.0}
    most, where, names = _grows(rows, [creek], "peak_cfs", 5.0)
    assert round(most, 1) == 18.5 and where == (1.5, 2.0) and names == ["Fox Creek at mile 0.95"]  # nothing comes in at the end, and the growth told is the one there
    most, *rest = _grows(rows[:4], [creek], "peak_cfs", 5.0)
    assert round(most) == 159 and rest == [None, ["Fox Creek at mile 0.95"]]
    assert _grows(rows[:4], [creek], "mean_flow_cfs", 5.0)[1] == (0.5, 1.0)  # on a day without a storm that creek brings 9 cfs
    assert _grows(rows[:2], [], "peak_cfs", 5.0) == (0.0, None, [])
    lower = ("Lower Dam", 0.8, 20000.0)  # another dam that fails in the same run lets more out than comes to it
    assert _grows(rows[:4], [], "peak_cfs", 5.0, [lower])[1:] == (None, ["the failure of Lower Dam at mile 0.8"])
    assert _grows(rows[:4], [], "peak_cfs", 5.0, [("Lower Dam", 0.8, 9000.0)])[1] == _grows(rows[:4], [], "peak_cfs", 5.0, [("Far Dam", 1.4, 20000.0)])[1] == (0.5, 1.0)


def test_a_flood_that_comes_sooner_further_down_is_named_with_both_places():
    """At Dam No. 6 in South Carolina the pond above a railroad rose by its first foot 13 minutes later than the narrow stream below it, and the gate refused OpenEAP's own results."""
    from openeap.pipeline import _arrivals

    rows = lambda *hours: [{"river_mile": m, "arrival_hr": h} for m, h in zip((0.0, 1.0, 3.2, 3.7, 4.2), hours)]  # noqa: E731
    assert _arrivals("Sunny day", rows(0.1, 0.5, 2.867, 2.80, 3.0), False) == (Status.PASS, "Sunny day: arrival times increase downstream.")  # 4 minutes: the maps show 5
    assert _arrivals("Sunny day", rows(0.1, 0.5, None, 2.6, None), False)[0] == _arrivals("Sunny day", [], True)[0] == Status.PASS
    status, says = _arrivals("Sunny day", rows(0.1, 0.5, 2.867, 2.645, 2.767), False)
    assert status == Status.WARN and "at river mile 3.7 13 minutes sooner than at mile 3.2" in says and "closed road" in says
    status, says = _arrivals("Sunny day", rows(3.1, 0.5, 2.867, 2.0, 2.767), False)
    assert status == Status.FAIL and "at river mile 1 156 minutes sooner than at mile 0" in says and "cross sections are in order" in says
    status, says = _arrivals("Sunny day", rows(0.1, 0.5, 2.867, 2.0, 2.767), True)  # neither the clock nor the order can be wrong there
    assert status == Status.WARN and "52 minutes sooner" in says and "another stream's water" in says


def test_the_folder_of_a_project_does_as_well_as_its_file(tmp_path):
    from click.testing import CliRunner

    from openeap.project import ProjectFile

    (tmp_path / "project.yaml").write_text("dam: {}\n")
    ask = ProjectFile(exists=True)
    assert ask.convert(str(tmp_path), None, None) == ask.convert(str(tmp_path / "project.yaml"), None, None) == str(tmp_path / "project.yaml")
    from openeap.cli import main

    (tmp_path / "empty").mkdir()
    r = CliRunner().invoke(main, ["doctor", str(tmp_path / "empty")])
    assert r.exit_code == 2 and "project.yaml' does not exist" in r.output


def test_a_flood_that_has_almost_died_away_needs_no_explaining():
    """Below two dams and a closed road 61 cfs more, in a flood of 10,288 cfs at the dam: nothing on any map changes with that."""
    from openeap.pipeline import _grows

    rows = [{"river_mile": m, "peak_flow_cfs": q} for m, q in ((0.0, 10288), (0.7, 3353), (1.95, 496), (2.2, 557), (2.45, 138))]
    assert _grows(rows, [], "mean_flow_cfs", 5.0) == (0.0, None, [])
    rows[3]["peak_flow_cfs"] = 640
    assert _grows(rows, [], "mean_flow_cfs", 5.0)[1] == (1.95, 2.2)
