"""Guided setup: catalog, engine, file readers, AI helper checks, terminal and web UI."""

import io
import json
import zipfile
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

import openeap.project as P
from openeap.cli import main
from openeap.guide import assistant as A
from openeap.guide import engine as E
from openeap.guide.catalog import load_catalog
from openeap.guide.files import extract_text, read_file, read_rows, parse_stage_storage
from openeap.research.evidence import EvidenceLog

EX = Path(__file__).parents[1] / "examples" / "lake_needwood"
NID = json.loads((EX / "inputs" / "nid_MD00046.json").read_text())


def nid_draft(tmp_path) -> E.Draft:
    return E.Draft.from_nid(tmp_path / "dam" / "project.yaml", "MD00046", fetch=lambda i: NID)


def by_path(states):
    return {s.req.path: s for s in states}


# ----------------------------------------------------------------------------- catalog


def _has(model, parts):
    f = model.model_fields.get(parts[0])
    if f is None:
        return False
    if len(parts) == 1:
        return True
    sub = {"project": P.ProjectMeta, "dam": P.Dam, "hydrology": P.Hydrology, "breach": P.BreachConfig}[parts[0]]
    return _has(sub, parts[1:])


def test_catalog_paths_exist_in_project_schema():
    cat = load_catalog()
    assert [r.path for r in cat.items if not _has(P.Project, r.path.split("."))] == []
    assert {r.group for r in cat.items} <= set(cat.groups)
    for r in cat.items:
        assert r.why and r.get, r.path
        if r.kind == "choice":
            assert r.options(), r.path
        if r.fallback.kind == "compute" and r.fallback.requires:
            assert all(_has(P.Project, x.split(".")) for x in r.fallback.requires)


# ----------------------------------------------------------------------------- engine


def test_new_from_nid_records_sources_and_asks_for_the_rest(tmp_path):
    d = nid_draft(tmp_path)
    assert d.sources["dam.height_ft"].startswith("nid: National Inventory of Dams MD00046")
    st = by_path(E.assess(d))
    assert st["dam.height_ft"].status == "done"
    assert st["dam.outlets"].status == "confirm"            # back-calculated from NID: the engineer confirms
    assert st["hydrology.curve_number"].status == "pending"  # OpenEAP can assume CN 75, the engineer says so
    assert st["hydrology.pmp_24hr_in"].status == "missing" and st["hydrology.pmp_24hr_in"].blocks  # high hazard
    assert st["hydrology.atlas14_csv"].status == "will_fetch"
    assert st["dam.stage_storage"].status == "will_compute"
    assert st["contacts"].blocks and st["downstream"].blocks
    assert d.get("dam.dam_type") == "earthen" and "dam type Earth" in d.sources["dam.dam_type"]  # NID code 8
    assert st["dam.dam_type"].status == "done"
    q = E.next_question(E.assess(d))
    assert q.req.path == "datum_offset_ft"
    ready = E.readiness(E.assess(d))
    assert ready["research"] == [] and ready["intake"] == []
    assert "hydrology.pmp_24hr_in" in [s.req.path for s in ready["hydrology"]]
    assert "contacts" in [s.req.path for s in ready["eap"]]


def test_old_lidar_height_is_dropped(tmp_path):
    """Logs from before v0.3.1 used the downstream water surface as the streambed; those values are dropped."""
    url = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/getSamples"
    ev = EvidenceLog.load(tmp_path / "facts.json")
    ev.add(key="dam.height_ft", value=17.6, units="ft", source="USGS 3DEP lidar (bare earth)", url=url, origin="derived")
    ev.add(key="dam.height_ft", value=37.0, units="ft", source="USACE National Inventory of Dams", url="https://nid", origin="official_api")
    ev.add(key="project.datum_offset_ft", value=400.6, units="ft", source="USGS 3DEP lidar (bare earth)", url=url, origin="derived",
           method="NAVD88 = project datum + offset, from lidar streambed vs project streambed elevation")
    ev.propose("datum_offset_ft", 400.6, "old", ["project.datum_offset_ft"])
    ev.save()
    ev2 = EvidenceLog.load(tmp_path / "facts.json")
    assert [f.value for f in ev2.get("dam.height_ft")] == [37.0] and not ev2.get("project.datum_offset_ft")
    assert ev2.proposals == []


def test_nid_codes_are_decoded():
    from openeap.data import nid
    words = nid.describe(NID)
    assert words["dam type"] == "Earth" and words["spillway type"] == "Uncontrolled"
    assert nid.to_dam_fields({**NID, "primaryDamTypeId": 9})["dam_type"] == "concrete_gravity"
    assert nid.to_dam_fields({**NID, "primaryDamTypeId": 10})["dam_type"] == "other"


def test_pmp_not_needed_for_low_hazard(tmp_path):
    d = nid_draft(tmp_path)
    d.record("dam.hazard_class", "Low", "user: test")
    assert by_path(E.assess(d))["hydrology.pmp_24hr_in"].status == "not_needed"


def test_fallback_and_validation(tmp_path):
    d = nid_draft(tmp_path)
    cat = load_catalog()
    E.accept_fallback(d, cat.get("hydrology.curve_number"))
    s = by_path(E.assess(d))["hydrology.curve_number"]
    assert d.get("hydrology.curve_number") == 75 and s.status == "assumed" and not s.ask
    with pytest.raises(ValueError, match="outside the plausible range"):
        E.set_value(d, cat.get("dam.latitude"), "391.14")
    with pytest.raises(ValueError, match="no stand-in"):
        E.accept_fallback(d, cat.get("contacts"))
    assert E.set_value(d, cat.get("dam.hazard_class"), "significant") == "Significant"
    s = by_path(E.assess(d))["hydrology.lag_hr"]
    assert s.status == "missing" and "hydrology.hydraulic_length_ft" in s.message


def test_research_facts_become_suggestions_and_conflicts(tmp_path):
    d = nid_draft(tmp_path)
    ev = EvidenceLog.load(d.root / "research" / "facts.json")
    url = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/getSamples"
    ev.add(key="dam.drainage_area_sqmi", value=11.0, units="sq mi", source="USGS NLDI basin", url="https://api.water.usgs.gov/nldi", origin="derived")
    ev.add(key="reservoir.water_surface_project_datum_ft", value=23.9, units="ft", source="USGS 3DEP lidar (bare earth)", url=url, origin="derived")
    ev.add(key="hydrology.hydraulic_length_ft", value=30000.0, units="ft", source="USGS NLDI", url="https://api.water.usgs.gov/nldi", origin="derived")
    ev.add(key="hydrology.watershed_slope_pct", value=6.5, units="%", source="USGS 3DEP lidar (bare earth)", url=url, origin="derived")
    ev.save()
    st = by_path(E.assess(d))
    assert st["dam.drainage_area_sqmi"].status == "conflict"  # NID 12.8 vs NHDPlus basin 11.0 (beyond 5%)
    assert st["dam.height_ft"].status == "done"  # lidar never offers a dam height
    assert st["dam.normal_pool_elev_ft"].status == "suggested" and st["dam.normal_pool_elev_ft"].suggestions[0].value == 23.9
    cat = load_catalog()
    E.accept_suggestion(d, cat.get("hydrology.hydraulic_length_ft"), st["hydrology.hydraulic_length_ft"].suggestions[0])
    E.accept_suggestion(d, cat.get("hydrology.watershed_slope_pct"), st["hydrology.watershed_slope_pct"].suggestions[0])
    E.keep_value(d, cat.get("dam.drainage_area_sqmi"), "NID value kept")
    st = by_path(E.assess(d))
    assert st["dam.drainage_area_sqmi"].status == "done"
    assert st["hydrology.lag_hr"].status == "will_compute"  # SCS lag from the researched length and slope
    assert d.sources["hydrology.hydraulic_length_ft"].startswith("research: USGS NLDI")


def test_completed_draft_validates_and_runs(tmp_path):
    d = nid_draft(tmp_path)
    cat = load_catalog()
    for path in ("hydrology.curve_number", "hydrology.hazard_profile", "dam.dam_type", "project.prepared_by",
                 "project.pe_of_record", "datum_offset_ft"):
        E.accept_fallback(d, cat.get(path))
    E.set_value(d, cat.get("hydrology.lag_hr"), "2.0")
    E.set_value(d, cat.get("hydrology.pmp_24hr_in"), "32")
    E.set_value(d, cat.get("hydrology.pmp_source"), "illustrative")
    E.set_value(d, cat.get("downstream"), [{"name": "Road A", "kind": "road", "latitude": 39.1, "longitude": -77.126}])
    E.set_value(d, cat.get("contacts"), [{"role": "Dam Owner", "organization": "Owner", "phone": "911", "levels": [1, 2, 3]}])
    d.save()
    proj, errs = d.validate()
    assert errs == [] and proj.dam.name == "Lake Needwood"
    assert proj.input_sources["hydrology.pmp_24hr_in"].startswith("user:")
    ready = E.readiness(E.assess(d))
    assert [s.req.path for s in ready["eap"]] == ["ras_results_dir"]


# ----------------------------------------------------------------------------- files


def test_stage_storage_and_stage_area_tables():
    csv = b"Elevation (ft),Storage (ac-ft),Area (ac)\n0,0,0\n10,120,20\n20,600,74\n30,1500,110\n65,7023,190\n"
    r = parse_stage_storage(read_rows(csv, "s.csv"), {"height_ft": 65, "normal_storage_acft": 600})
    assert r.ok and r.value[2] == [20.0, 600.0]
    assert any("falls at elevation 20.0" in n for n in r.notes)
    area = b"stage m,area ha\n100,0\n103,10\n106,30\n"
    r = parse_stage_storage(read_rows(area, "a.csv"))
    assert r.ok and "conic" in " ".join(r.notes)
    a1, a2 = 10 * 2.4710538, 30 * 2.4710538
    h = 3 / 0.3048
    v1 = h / 3 * a1
    v2 = v1 + h / 3 * (a1 + a2 + (a1 * a2) ** 0.5)
    assert r.value[1][0] == pytest.approx(103 / 0.3048, abs=1e-2)
    assert r.value[2][1] == pytest.approx(v2, rel=1e-3)
    bad = parse_stage_storage(read_rows(b"elev,storage\n0,10\n5,5\n10,20\n", "b.csv"))
    assert not bad.ok


def test_contacts_downstream_outlets(tmp_path):
    c = read_file("contacts", b"Role,Agency,Contact,Phone,Levels,Notifies\nDam Owner,MNCPPC,Duty officer,301-555-0100,1;2;3,911 Center; State\n"
                  b"911 Center,County,,911,2 3,\n", "c.csv", tmp_path)
    assert c.ok and c.value[0]["notifies"] == ["911 Center", "State"] and c.value[1]["levels"] == [2, 3]
    ds = read_file("downstream", b"Name,Type,Lat,Long,RM\nRoad A,road,39.1,77.126,1.0\n", "d.csv", tmp_path)
    assert ds.ok and ds.value[0]["longitude"] == -77.126 and any("negative" in n for n in ds.notes)
    o = read_file("outlets", b"Spillway,Crest Elev,Width\nEmergency spillway,51.9,180\n", "o.csv", tmp_path)
    assert o.ok and o.value[0] == {"name": "Emergency spillway", "crest_elev_ft": 51.9, "length_ft": 180.0,
                                   "coefficient": 3.0, "source": "file"}


def test_atlas14_and_ras_results_are_checked_and_saved(tmp_path):
    a = read_file("atlas14", (EX / "inputs" / "atlas14_39.114_-77.1295.csv").read_bytes(), "pf.csv", tmp_path)
    assert a.ok and a.value == "inputs/pf.csv" and (tmp_path / "inputs" / "pf.csv").exists()
    assert not read_file("atlas14", b"not,a,table\n1,2,3\n", "x.csv", tmp_path).ok
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for f in (EX / "ras_results").iterdir():
            z.write(f, f"export/{f.name}")
    r = read_file("ras_results", buf.getvalue(), "export.zip", tmp_path)
    assert r.ok, r.problems
    assert (tmp_path / "ras_results" / "model.yaml").exists()
    evil = io.BytesIO()
    with zipfile.ZipFile(evil, "w") as z:
        z.writestr("../x.txt", "x")
    assert not read_file("ras_results", evil.getvalue(), "e.zip", tmp_path).ok


def test_docx_text(tmp_path):
    import docx

    d = docx.Document()
    d.add_paragraph("The emergency spillway crest is at elevation 352.0 ft.")
    buf = io.BytesIO()
    d.save(buf)
    assert "352.0" in extract_text(buf.getvalue(), "r.docx")


# ----------------------------------------------------------------------------- AI helper


class FakeProvider(A.Provider):
    name = "fake"
    chunk_chars = 10_000

    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def json(self, system, prompt, schema):
        self.calls.append((system, prompt, schema))
        return self.answer


DOC = ("[page 1]\nInspection report.\n[page 2]\nThe dam is 65 feet high with a crest length of 426 feet.\n"
       "Normal pool is maintained at elevation 21.9 ft by the riser.\nHazard classification: High hazard.")


def test_document_values_need_a_real_quote_and_matching_number():
    p = FakeProvider({"values": [
        {"path": "dam.crest_length_ft", "value": "426", "quote": "with a crest length of 426 feet"},
        {"path": "dam.normal_pool_elev_ft", "value": "21.9", "quote": "Normal pool is maintained at elevation 21.9 ft"},
        {"path": "dam.hazard_class", "value": "High", "quote": "Hazard classification: High hazard."},
        {"path": "dam.height_ft", "value": "62", "quote": "The dam is 65 feet high"},          # number not in quote
        {"path": "dam.drainage_area_sqmi", "value": "12.8", "quote": "drains 12.8 square miles"},  # quote not in document
    ]})
    ex = A.extract_from_document(p, DOC, "report.pdf")
    got = {s.path: s for s in ex.accepted}
    assert set(got) == {"dam.crest_length_ft", "dam.normal_pool_elev_ft", "dam.hazard_class"}
    assert got["dam.crest_length_ft"].value == 426.0 and got["dam.crest_length_ft"].source == "document: report.pdf, page 2"
    assert {r["path"] for r in ex.rejected} == {"dam.height_ft", "dam.drainage_area_sqmi"}
    schema = p.calls[0][2]
    assert "dam.crest_length_ft" in schema["properties"]["values"]["items"]["properties"]["path"]["enum"]


def test_chat_values_come_only_from_the_engineers_message(tmp_path):
    d = nid_draft(tmp_path)
    states = E.assess(d)
    p = FakeProvider({"reply": "Got it.", "values": [
        {"path": "hydrology.lag_hr", "value": "1.5", "quote": "lag is 1.5 hours"},
        {"path": "hydrology.curve_number", "value": "80", "quote": "CN of 80"}]})
    rep = A.chat(p, "Our HMS model says the lag is 1.5 hours.", states)
    assert [s.path for s in rep.suggestions] == ["hydrology.lag_hr"] and rep.rejected[0]["path"] == "hydrology.curve_number"
    E.accept_suggestion(d, load_catalog().get("hydrology.lag_hr"), rep.suggestions[0])
    assert d.sources["hydrology.lag_hr"].startswith("chat: stated by the engineer")


def test_ollama_provider_request(monkeypatch):
    sent = {}

    class R:
        def __init__(self, data):
            self.data = data

        def raise_for_status(self):
            pass

        def json(self):
            return self.data

    monkeypatch.setattr(A.requests, "get", lambda url, timeout: R({"models": [{"name": "qwen3:8b"}]}))

    def post(url, json, timeout):
        sent.update(url=url, body=json)
        return R({"message": {"role": "assistant", "content": '{"values": []}'}})

    monkeypatch.setattr(A.requests, "post", post)
    p = A.OllamaProvider(base_url="localhost:11434")
    assert p.model == "qwen3:8b" and p.json("sys", "hi", {"type": "object"}) == {"values": []}
    assert sent["url"] == "http://localhost:11434/api/chat"
    assert sent["body"]["stream"] is False and sent["body"]["format"] == {"type": "object"}
    assert sent["body"]["options"]["temperature"] == 0


def test_claude_provider_uses_structured_output():
    class Block:
        type, text = "text", '{"values": []}'

    class Resp:
        stop_reason, content = "end_turn", [Block()]

    seen = {}

    class Msgs:
        def create(self, **kw):
            seen.update(kw)
            return Resp()

    client = type("C", (), {"beta": type("B", (), {"messages": Msgs()})()})()
    p = A.ClaudeProvider(client=client)
    assert p.json("sys", "doc", {"type": "object"}) == {"values": []}
    assert seen["model"] == "claude-opus-5-5" and seen["output_config"]["format"]["type"] == "json_schema"
    assert seen["fallbacks"] == "default"


# ----------------------------------------------------------------------------- terminal and web UI


def test_setup_command_walks_through_and_saves(tmp_path):
    proj = tmp_path / "newdam" / "project.yaml"
    # hazard class: enter High; dam type: go with the assumption (earthen); dam height: enter 40; then quit
    answers = "e\nHigh\na\ne\n40\nq\n"
    res = CliRunner().invoke(main, ["setup", str(proj), "--name", "Test Dam", "--lat", "39.0", "--lon", "-77.0",
                                    "--no-research"], input=answers)
    assert res.exit_code == 0, res.output
    assert "Why:" in res.output and "Where to find it:" in res.output
    data = yaml.safe_load(proj.read_text())
    assert data["dam"]["hazard_class"] == "High" and data["dam"]["height_ft"] == 40.0
    assert data["dam"]["dam_type"] == "earthen" and data["input_sources"]["dam.dam_type"].startswith("assumed:")


def test_web_ui_guided_setup_renders(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    d = nid_draft(tmp_path)
    d.save()
    monkeypatch.setenv("OPENEAP_PROJECT", str(d.path))
    at = AppTest.from_file(str(Path(P.__file__).with_name("webui.py")), default_timeout=60).run()
    assert not at.exception, at.exception
    assert any("Guided setup" in h.value for h in at.header)
    assert any("Offset from the project datum" in s.value for s in at.subheader)
    at.button(key="fb-datum_offset_ft").click().run()
    assert not at.exception
    assert yaml.safe_load(d.path.read_text())["input_sources"]["datum_offset_ft"].startswith("assumed:")
    assert any("Spillways" in s.value for s in at.subheader)  # moves on to the next question
