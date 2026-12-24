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
    sub = {"project": P.ProjectMeta, "dam": P.Dam, "hydrology": P.Hydrology, "breach": P.BreachConfig,
           "mapping": P.Mapping}[parts[0]]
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


def test_new_from_nid_records_sources_and_asks_only_for_real_gaps(tmp_path):
    d = nid_draft(tmp_path)
    assert d.sources["dam.height_ft"].startswith("nid: National Inventory of Dams MD00046")
    E.autofill(d)
    st = by_path(E.assess(d))
    assert st["dam.height_ft"].status == "done"
    assert st["dam.outlets"].status == "assumed" and not st["dam.outlets"].ask  # NID back-calculation, flagged in the gate
    cn = st["hydrology.curve_number"]
    assert cn.status == "assumed" and cn.value == 75 and not cn.ask and "filled in automatically" in cn.source
    assert st["hydrology.hazard_profile"].status == "assumed" and d.get("hydrology.hazard_profile") == "fema_p94"
    assert st["hydrology.starting_pool"].status == "assumed" and st["datum_offset_ft"].status == "assumed"
    pmp = st["hydrology.pmp_24hr_in"]  # high hazard, PMF-based: read from HMR-51, not asked
    assert pmp.status == "will_compute" and not pmp.ask and "HMR-51" in pmp.message and "Fig 20" in pmp.message
    assert st["hydrology.pmp_source"].status == "will_compute"
    assert st["hydrology.atlas14_csv"].status == "will_fetch"
    assert st["dam.stage_storage"].status == "will_compute"
    assert st["contacts"].blocks
    assert st["downstream"].status == "will_fetch" and not st["downstream"].ask  # research finds them
    assert d.get("dam.dam_type") == "earthen" and "dam type Earth" in d.sources["dam.dam_type"]  # NID code 8
    assert st["dam.dam_type"].status == "done"
    asked = [s.req.path for s in E.assess(d) if s.ask]
    # without research: the lag (needs length and slope), contacts and HEC-RAS results
    assert asked == ["hydrology.lag_hr", "contacts"]
    assert "Look up official sources" in st["hydrology.lag_hr"].message
    ready = E.readiness(E.assess(d))
    assert ready["research"] == [] and ready["intake"] == []
    assert "hydrology.pmp_24hr_in" not in [s.req.path for s in ready["hydrology"]]
    assert "contacts" in [s.req.path for s in ready["eap"]]


def _official_facts(d, **over):
    ev = EvidenceLog.load(d.root / "research" / "facts.json")
    url = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/getSamples"
    nldi = "https://api.water.usgs.gov/nldi"
    vals = {"length": 7880.0, "slope": 13.8, "offset": 300.6, "pool": 23.9, "cn": 68.0, **over}
    ev.add(key="dam.drainage_area_sqmi", value=11.0, units="sq mi", source="USGS NLDI basin", url=nldi, origin="derived")
    ev.add(key="hydrology.hydraulic_length_ft", value=vals["length"], units="ft", source="USGS NLDI", url=nldi, origin="derived")
    ev.add(key="hydrology.watershed_slope_pct", value=vals["slope"], units="%", source="USGS 3DEP lidar (bare earth)", url=url,
           origin="derived")
    ev.add(key="dam.lidar_crest_check", value="resolved at the NID point", source="USGS 3DEP lidar (bare earth)", url=url,
           origin="derived")
    if vals["offset"] is not None:
        ev.add(key="project.datum_offset_ft", value=vals["offset"], units="ft", source="USGS 3DEP lidar (bare earth)", url=url,
               origin="derived", method="lidar crest minus the project top of dam")
        ev.add(key="reservoir.water_surface_project_datum_ft", value=vals["pool"], units="ft",
               source="USGS 3DEP lidar (bare earth)", url=url, origin="derived")
    if vals["cn"] is not None:
        ev.add(key="hydrology.curve_number", value=vals["cn"], source="MRLC NLCD 2021 + NRCS SSURGO", url="https://www.mrlc.gov",
               origin="derived", method="TR-55 Table 2-2 at 150 points")
    ev.add(key="watershed.downstream_dams", value=[{"name": "Lake Frank Dam"}], source="USGS NLDI", url=nldi, origin="derived")
    ev.add(key="downstream.locations", origin="derived", url="https://tigerweb.geo.census.gov",
           source="Census TIGER/Line, FEMA USA Structures, USGS National Structures Dataset, in a 3DEP screening corridor",
           value=[{"name": "Main St crossing", "kind": "road crossing", "latitude": 39.10, "longitude": -77.12, "river_mile": 0.8},
                  {"name": "Buildings RM 1-1.5 left bank", "kind": "buildings", "latitude": 39.09, "longitude": -77.11,
                   "river_mile": 1.2, "count": 14, "population": 35, "note": "14 buildings: 14 residential"}])
    ev.save()
    return ev


def test_autofill_takes_official_values_without_asking(tmp_path):
    d = nid_draft(tmp_path)
    _official_facts(d)
    changes = E.autofill(d)
    assert any(c.startswith("Hydraulic length of the watershed: 7,880 ft") for c in changes), changes
    st = by_path(E.assess(d))
    for path, v in (("hydrology.hydraulic_length_ft", 7880.0), ("hydrology.watershed_slope_pct", 13.8),
                    ("datum_offset_ft", 300.6), ("dam.normal_pool_elev_ft", 23.9), ("hydrology.curve_number", 68.0)):
        assert st[path].status == "done" and st[path].value == v and "filled in automatically" in st[path].source, path
    assert d.get("downstream_dams_reviewed") == ["Lake Frank Dam"]
    lag = st["hydrology.lag_hr"]
    assert lag.status == "will_compute" and " hr (" in lag.message and "CN 68" in lag.message
    assert st["dam.drainage_area_sqmi"].status == "conflict"  # NID 12.8 vs the USGS basin 11.0: a real judgment call
    assert st["dam.height_ft"].status == "done"  # lidar never offers a dam height
    asked = [s.req.path for s in E.assess(d) if s.ask]
    assert asked == ["dam.drainage_area_sqmi", "contacts"]
    ds = st["downstream"]  # found by research, filled in without asking
    assert ds.status == "done" and "filled in automatically" in ds.source and len(ds.value) == 2
    assert d.get("downstream")[1]["count"] == 14 and "Census TIGER" in ds.source
    assert E.autofill(d) == []  # idempotent


def test_autofill_follows_refreshed_research_but_never_overrides_the_engineer(tmp_path):
    d = nid_draft(tmp_path)
    _official_facts(d)
    E.autofill(d)
    cat = load_catalog()
    E.set_value(d, cat.get("hydrology.watershed_slope_pct"), "10")  # the engineer's own value
    _official_facts(d, length=8200.0, slope=14.5, offset=None, cn=None)  # refresh: lidar crest no longer resolved
    ev = EvidenceLog.load(d.root / "research" / "facts.json")
    ev.facts = [f for f in ev.facts if f.key not in ("project.datum_offset_ft", "reservoir.water_surface_project_datum_ft",
                                                     "hydrology.curve_number", "dam.lidar_crest_check")]
    ev.add(key="dam.lidar_crest_check", value="not resolved: the highest point is at the edge of the search window",
           source="USGS 3DEP lidar (bare earth)", url="https://elevation.nationalmap.gov", origin="derived")
    ev.save()
    E.autofill(d)
    st = by_path(E.assess(d))
    assert st["hydrology.hydraulic_length_ft"].value == 8200.0  # automatic values follow the research
    assert st["hydrology.watershed_slope_pct"].value == 10.0 and st["hydrology.watershed_slope_pct"].status == "done"
    off = st["datum_offset_ft"]
    assert off.status == "assumed" and d.get("datum_offset_ft") is None and "did not find a dry dam crest" in off.message
    assert st["hydrology.curve_number"].value == 75 and st["hydrology.curve_number"].status == "assumed"
    assert not off.ask and not st["dam.normal_pool_elev_ft"].ask


def test_web_agent_values_are_offered_not_filled(tmp_path):
    d = nid_draft(tmp_path)
    ev = EvidenceLog.load(d.root / "research" / "facts.json")
    ev.add(key="hydrology.hydraulic_length_ft", value=9000.0, units="ft", source="state report found on the web",
           url="https://example.org/report.pdf", origin="web", quote="hydraulic length of 9,000 feet")
    ev.save()
    E.autofill(d)
    s = by_path(E.assess(d))["hydrology.hydraulic_length_ft"]
    assert s.status == "suggested" and s.ask and d.get("hydrology.hydraulic_length_ft") is None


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
    assert s.status == "missing" and "hydraulic length of the watershed" in s.message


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
    assert ready["eap"] == []  # OpenEAP runs HEC-RAS itself, so its results are not asked for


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
        status_code = 200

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
    assert sent["body"]["options"]["temperature"] == 0 and sent["body"]["think"] is False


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
    # hazard class: enter High; dam height: enter 40; then quit (the dam type default is applied without a question)
    answers = "e\nHigh\ne\n40\nq\n"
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
    assert any("Watershed lag time" in s.value for s in at.subheader)  # defaults were applied, not asked
    src = yaml.safe_load(d.path.read_text())["input_sources"]
    assert src["datum_offset_ft"].startswith("assumed:") and src["hydrology.curve_number"].startswith("assumed:")
    at.text_input(key="in-hydrology.lag_hr").input("1.5")
    at.button(key="save-hydrology.lag_hr").click().run()
    assert not at.exception
    assert yaml.safe_load(d.path.read_text())["hydrology"]["lag_hr"] == 1.5
    assert any("Notification contacts" in s.value for s in at.subheader)  # moves on; PMP and downstream are not asked


def test_setup_command_goes_back(tmp_path):
    proj = tmp_path / "newdam" / "project.yaml"
    # High; 40; back to the height, which is left as it is; back twice, to the hazard class, which becomes Significant; quit
    answers = "e\nHigh\ne\n40\nb\ns\nb\nb\ne\nSignificant\nq\n"
    res = CliRunner().invoke(main, ["setup", str(proj), "--name", "Test Dam", "--lat", "39.0", "--lon", "-77.0", "--no-research"], input=answers)
    assert res.exit_code == 0, res.output
    dam = yaml.safe_load(proj.read_text())["dam"]
    assert dam["hazard_class"] == "Significant" and dam["height_ft"] == 40.0
    assert res.output.count("s) Leave it as it is") == 3 and "Back to: " not in res.output.split("Choose")[0]
    # a later start still knows the answers
    res = CliRunner().invoke(main, ["setup", str(proj), "--no-research"], input="b\nq\n")
    assert "Current value: 40" in res.output, res.output


def test_going_back_passes_over_questions_that_are_no_longer_needed():
    from types import SimpleNamespace as NS

    def states(**status):
        return [NS(req=NS(path=p), status=status.get(p, "done"), source="") for p in "abcd"]

    t = E.Trail(["a", "b", "c"])
    assert t.previous(states(), "d").req.path == "c" and t.previous(states(c="not_needed"), "d").req.path == "b"
    assert [t.back(states(), x) for x in "dcba"] == ["c", "b", "a", None]
    t.passed("a")  # answered again: keeps its place, and the way back starts at the front once more
    assert t.paths == ["a", "b", "c"] and t.back(states(), "d") == "c"
    t.passed("c")
    t.passed("a")  # opened from the list and changed: now the last one answered
    assert t.paths == ["b", "c", "a"] and E.Trail().previous(states(), "a") is None


def test_web_ui_goes_back_with_the_answer_filled_in(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    d = nid_draft(tmp_path)
    d.save()
    monkeypatch.setenv("OPENEAP_PROJECT", str(d.path))

    def start():
        return AppTest.from_file(str(Path(P.__file__).with_name("webui.py")), default_timeout=60).run()

    def on_page(at):  # the input whose card is shown
        assert not at.exception, at.exception
        return next(b.key for b in at.button if (b.key or "").startswith("back-")).removeprefix("back-")

    def press(at, key):
        return on_page(at.button(key=key).click().run())

    lag, contacts = "hydrology.lag_hr", "contacts"
    at = start()
    assert on_page(at) == lag and at.button(key=f"back-{lag}").disabled
    at.text_input(key=f"in-{lag}").input("1.5")
    at.text_input(key=f"src-{lag}").input("HMS report 2019")
    assert press(at, f"save-{lag}") == contacts

    # back: the answer and its source stand in their boxes, and leaving them changes nothing
    saved = yaml.safe_load(d.path.read_text())
    assert press(at, f"back-{contacts}") == lag
    assert at.text_input(key=f"in-{lag}").value == "1.5" and at.text_input(key=f"src-{lag}").value == "HMS report 2019"
    assert press(at, f"leave-{lag}") == contacts and yaml.safe_load(d.path.read_text()) == saved

    # a skipped question can be gone back to as well, and stays skipped when an earlier answer changes
    after = press(at, f"skip-{contacts}")
    assert after not in (lag, contacts)
    assert press(at, f"back-{after}") == contacts and press(at, f"back-{contacts}") == lag
    at.text_input(key=f"in-{lag}").input("1.6")
    assert press(at, f"save-{lag}") == after
    assert yaml.safe_load(d.path.read_text())["hydrology"]["lag_hr"] == 1.6
    assert press(at, f"back-{after}") == contacts and press(at, f"skip-{contacts}") == after

    # what was typed and not saved is still there after a look at another input, and Back leaves that input
    assert press(at, "chg-dam.height_ft") == "dam.height_ft"
    at.text_input(key="in-dam.height_ft").input("61").run()
    assert press(at, "back-dam.height_ft") == after and press(at, "chg-dam.height_ft") == "dam.height_ft"
    assert at.text_input(key="in-dam.height_ft").value == "61"
    assert press(at, "leave-dam.height_ft") == after and yaml.safe_load(d.path.read_text())["dam"]["height_ft"] != 61

    # a new window starts from the answers in the project file
    at = start()
    assert press(at, f"back-{on_page(at)}") == lag and at.text_input(key=f"in-{lag}").value == "1.6"


def test_the_app_answers_only_on_this_computer(monkeypatch):
    import subprocess

    from click.testing import CliRunner

    from openeap.cli import main

    seen = []
    monkeypatch.setattr(subprocess, "call", lambda cmd: seen.append(cmd) or 0)
    assert CliRunner().invoke(main, ["ui", "--port", "8555"]).exit_code == 0
    assert seen[0][seen[0].index("--server.address") + 1] == "localhost" and "8555" in seen[0]
