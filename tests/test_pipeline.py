import subprocess
import sys

import yaml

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


def test_full_example_with_signoffs(example):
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
    # key physical sanity on the worked example
    rec = r.record
    assert rec.get("sdf.peak_outflow_cfs") < rec.get("sdf.peak_inflow_cfs")
    assert abs(rec.get("sdf.mass_balance_error_pct")) < 0.01
    assert rec.get("breach.sdf.peak_outflow_cfs") > rec.get("breach.sunny_day.peak_outflow_cfs")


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
    from openeap.intake import project_from_nid, spillway_follows_pool
    from openeap.project import Dam

    inv = json.loads((EX / "inputs" / "nid_MD00046.json").read_text())
    inv.update(damHeight=37, maxDischarge=1707, spillwayWidth=1, normalStorage=72, maxStorage=516, surfaceArea=15)
    for width, why in ((1, "would need 69 ft of water"), (None, "gives no spillway width")):
        inv["spillwayWidth"] = width
        proj, notes = project_from_nid(inv)
        d = Dam(**proj["dam"])
        o, r = d.outlets[0], Reservoir(d)
        assert abs(o.crest_elev_ft - d.normal_pool_elev_ft) < 0.1  # not 32 ft below the streambed
        assert abs(r.outflow(d.crest) - 1707) < 10
        assert why in o.source and any("real crest" in n for n in notes)
    dam = {**proj["dam"], "normal_pool_elev_ft": 18.2}  # the pool the lidar saw
    assert "18.2" in spillway_follows_pool(dam) and dam["outlets"][0]["crest_elev_ft"] == 18.2
    assert abs(Reservoir(Dam(**dam)).outflow(37.0) - 1707) < 10 and spillway_follows_pool(dam) == ""
    dam["normal_pool_elev_ft"] = 17.0
    assert "17 ft" in spillway_follows_pool(dam)  # it follows again
    dam["outlets"][0]["crest_elev_ft"] = 20.0  # the engineer's own crest stays
    assert spillway_follows_pool({**dam, "normal_pool_elev_ft": 15.0}) == "" and dam["outlets"][0]["crest_elev_ft"] == 20.0
    inv.update(spillwayWidth=40)  # a width that can be right stays
    o = project_from_nid(inv)[0]["dam"]["outlets"][0]
    assert o["length_ft"] == 40 and not spillway_follows_pool({**proj["dam"], "outlets": [o], "normal_pool_elev_ft": 18.2})
    dam = {**proj["dam"], "outlets": [dict(o)], "normal_pool_elev_ft": 34.0}  # but not with its crest 3 ft below the pool: the reservoir would run off
    assert "to 34 ft" in spillway_follows_pool(dam) and dam["outlets"][0]["length_ft"] > 100 and "3.0 ft below the normal pool" not in o["source"]
    assert abs(Reservoir(Dam(**dam)).outflow(37.0) - 1707) < 10 and "ft below the normal pool, so it is taken as" in dam["outlets"][0]["source"]
    dam["normal_pool_elev_ft"] = 33.0
    assert "to 33 ft" in spillway_follows_pool(dam)  # and it follows from then on
    for own in ({"length_ft": 60.0}, {"crest_elev_ft": 30.0}, {"source": "record drawings"}):  # the engineer's own numbers stay
        assert spillway_follows_pool({**dam, "outlets": [{**o, **own}], "normal_pool_elev_ft": 34.0}) == ""
    assert spillway_follows_pool({**dam, "outlets": [dict(o)], "normal_pool_elev_ft": 36.9}) == ""  # it would be longer than the dam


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
    assert round(most) == 159 and where == (1.5, 2.0) and names == ["Fox Creek at mile 0.95"]  # nothing comes in at the end
    assert _grows(rows[:4], [creek], "peak_cfs", 5.0)[1:] == (None, ["Fox Creek at mile 0.95"])
    assert _grows(rows[:4], [creek], "mean_flow_cfs", 5.0)[1] == (0.5, 1.0)  # on a day without a storm that creek brings 9 cfs
    assert _grows(rows[:2], [], "peak_cfs", 5.0) == (0.0, None, [])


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
