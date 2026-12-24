"""Cascade failure: which other dams are found, which are asked about, and what a yes changes."""

import json

import pytest
import yaml
from test_research import LAT, LON, NID, FakeHttp, fake_nid, make_project

from openeap import cascade as C
from openeap.gates import Status
from openeap.guide import engine as E
from openeap.pipeline import Run, stage_breach, stage_hydrology, stage_intake, stage_research
from openeap.project import Project
from openeap.research.collect import FLOOD_STEPS, collect


@pytest.fixture
def river(tmp_path, monkeypatch):
    """The test dam researched with six NID dams around it."""
    fake_nid(monkeypatch)
    p = make_project(tmp_path)
    run = Run(p, tmp_path / "out", offline=True)
    ev = run.evidence()
    collect(p, ev, FakeHttp(), printer=lambda s: None)
    ev.save()
    assert not [m for m in ev.log if "failed" in m], ev.log
    return tmp_path


def reload(root) -> Run:
    return Run(Project.load(root / "project.yaml"), root / "out", offline=True)


def answer(root, **yes_no):
    d = yaml.safe_load((root / "project.yaml").read_text())
    d["cascade_dams"] = {k: {"include": v} for k, v in yes_no.items()}
    (root / "project.yaml").write_text(yaml.safe_dump(d))
    run = reload(root)
    ev = run.evidence()
    collect(run.project, ev, FakeHttp(), printer=lambda s: None, only=FLOOD_STEPS)
    ev.save()
    return reload(root)


def test_dams_are_found_and_matched_to_the_nid(river):
    rows = {r["key"]: r for r in C.rows(reload(river).project, reload(river).evidence())}
    assert set(rows) == {"XX00002", "XX00003", "XX00004", "XX00005"}  # not itself, its dike, or the dam on Mill Brook
    low, up = rows["XX00002"], rows["XX00003"]
    assert low["position"] == "downstream" and low["river_mile"] == pytest.approx(2.14, abs=0.05)
    assert (low["dam_type"], low["height_ft"], low["max_discharge_cfs"], low["hazard_class"]) == ("Earth", 30, 2500, "Significant")
    assert up["position"] == "upstream" and up["distance_mi"] == pytest.approx(3.4, abs=0.1)
    assert rows["XX00005"]["position"] == "downstream"  # the weir NLDI misses: on the creek by its place and river name
    assert rows["XX00004"]["position"] == "upstream"  # inside the watershed, on another tributary
    assert {k: r["state"] for k, r in rows.items()} == {"XX00002": "ask", "XX00003": "ask", "XX00004": "small", "XX00005": "small"}


def test_overtopping_screen():
    row = dict(key="a", name="A", dam_type="Earth", height_ft=30.0, crest_length_ft=400.0, normal_storage_acft=400.0,
               max_storage_acft=1000.0, surface_area_acres=60.0, max_discharge_cfs=5000.0)
    # 1000 ac-ft peaking at 10,000 cfs through a 5,000 cfs spillway: half of it has to be stored, and 600 ac-ft fits
    fair = C.screen_downstream(row, 10_000, 0, 1000)
    assert fair["to_store_acft"] == 500 and fair["room_acft"] == 600 and not fair["overtops"] and not fair["ask"]
    # on a flood day with 4,000 cfs in the river, 900 ac-ft has to be stored and a fifth of the room is left
    wet = C.screen_downstream(row, 10_000, 4000, 1000)
    assert wet["overtops"] and not wet["overtops_fair"] and wet["ask"]
    # the storm alone is more than the spillway passes
    assert C.screen_downstream({**row, "normal_storage_acft": 0.0}, 100, 5001, 1)["overtops"]
    # overtopped, but its own breach would add under 10% to the flood
    assert C.screen_downstream(row, 900_000, 0, 50_000)["overtops"] and not C.screen_downstream(row, 900_000, 0, 50_000)["ask"]
    # small dams are not asked about; either limit makes a dam sizeable
    assert not C.screen_downstream({**row, "height_ft": 24.0, "max_storage_acft": 49.0, "normal_storage_acft": 10.0}, 1e4, 0, 1e3)["ask"]
    assert C.sizeable({"height_ft": 25.0}) and C.sizeable({"max_storage_acft": 50.0}) and not C.sizeable({})


def test_breach_of_another_dam_by_type():
    row = dict(key="a", name="A", height_ft=30.0, crest_length_ft=400.0, normal_storage_acft=400.0, max_storage_acft=1000.0,
               surface_area_acres=60.0)
    earth = C.geometry({**row, "dam_type": "Earth"})
    assert earth.method == "froehlich_2008" and earth.bottom_width_ft > 0
    grav, arch = C.geometry({**row, "dam_type": "Gravity"}), C.geometry({**row, "dam_type": "Arch"})
    assert (grav.bavg_ft, grav.z, grav.tf_hr) == (200.0, 0.0, 0.1) and arch.bavg_ft == 400.0  # FERC Ch. 2, Table 1
    weir = 3.1 * 200 * 30**1.5  # with the pool held at the crest; it drops while the breach opens
    assert 0.7 * weir < C.breach_peak({**row, "dam_type": "Gravity"}) < weir
    assert "taken as an embankment" in C.geometry(row).notes
    narrow = C.geometry({**row, "dam_type": "Earth", "crest_length_ft": 20.0})
    assert narrow.bavg_ft == 20.0 and narrow.bottom_width_ft == pytest.approx(20 / 3, abs=0.3)


def test_the_question_is_asked_once_per_dam_and_never_decided_for_the_engineer(river):
    draft = E.Draft.load(river / "project.yaml")
    E.autofill(draft)
    qs = [s for s in E.assess(draft) if s.req.kind == "yesno"]
    assert [q.req.path for q in qs] == ["cascade_dams.XX00002.include", "cascade_dams.XX00003.include"] and all(q.ask for q in qs)
    q = qs[0]
    assert "LOWER MILL DAM" in q.req.label and "2.14 miles below the dam" in q.req.why and "overtopped" in q.message
    assert not q.blocks and draft.get("cascade_dams") is None
    with pytest.raises(ValueError):
        E.set_value(draft, q.req, "maybe")
    E.set_value(draft, q.req, "yes")
    E.answer_cascade(draft, qs[1].req, False, "Concrete, founded on rock.")
    assert draft.data["cascade_dams"] == {"XX00002": {"name": "LOWER MILL DAM", "include": True},
                                          "XX00003": {"name": "UPPER DAM", "include": False, "note": "Concrete, founded on rock"}}
    states = {s.req.path: s for s in E.assess(draft) if s.req.kind == "yesno"}
    assert [s.status for s in states.values()] == ["done", "done"] and E.fmt(states[qs[1].req.path].value) == "no"
    assert E.flood_is_stale(draft)  # the corridor on file has no cascade in it


def test_terminal_asks_and_recomputes_the_corridor(river, monkeypatch, capsys):
    from openeap.guide import lookup, terminal

    calls = []
    monkeypatch.setattr(lookup, "run_research", lambda draft, printer=None, only=None: calls.append(only))
    said = iter(["y", "no diversion", "n", ""])

    def prompt(text, **kw):
        if "Choose" in text and "y" not in kw["type"].choices:
            return "s"
        return next(said)

    terminal.run_terminal(river / "project.yaml", prompt_fn=prompt, confirm_fn=lambda *a, **k: False)
    got = Project.load(river / "project.yaml").cascade_dams
    assert got["XX00002"].include is True and got["XX00002"].note == "no diversion" and got["XX00003"].include is False
    assert calls == [FLOOD_STEPS]  # once, after the last answer
    assert "does LOWER MILL DAM fail too?" in capsys.readouterr().out


def test_web_goes_back_to_a_cascade_answer_and_recomputes_each_change(river, monkeypatch):
    pytest.importorskip("streamlit")
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    import openeap
    from openeap.guide import lookup

    calls = []
    monkeypatch.setattr(lookup, "run_research", lambda draft, printer=None, only=None: calls.append(only))
    monkeypatch.setenv("OPENEAP_PROJECT", str(river / "project.yaml"))
    monkeypatch.setenv("OPENEAP_OFFLINE", "1")
    at = AppTest.from_file(str(Path(openeap.__file__).with_name("webui.py")), default_timeout=60).run()
    first, second = "cascade_dams.XX00002.include", "cascade_dams.XX00003.include"
    for _ in range(30):  # skip what comes before the two dams
        shown = next(b.key for b in at.button if (b.key or "").startswith("back-")).removeprefix("back-")
        if shown == first:
            break
        at.button(key=f"skip-{shown}").click().run()
    at.text_input(key=f"why-{first}").input("no diversion")
    at.button(key=f"{first}-0").click().run()
    at.button(key=f"back-{second}").click().run()
    assert at.text_input(key=f"why-{first}").value == "no diversion" and not calls
    at.button(key=f"leave-{first}").click().run()
    at.button(key=f"{second}-1").click().run()
    assert not at.exception and calls == [FLOOD_STEPS]
    for n, yes in enumerate((True, False), 2):  # changed, and changed back to answers it was computed with before
        at.button(key=f"chg-{second}").click().run()
        at.button(key=f"{second}-{0 if yes else 1}").click().run()
        assert not at.exception and len(calls) == n
    got = Project.load(river / "project.yaml").cascade_dams
    assert got["XX00002"].include is True and got["XX00002"].note == "no diversion" and got["XX00003"].include is False


def test_a_yes_downstream_raises_the_flood_below_that_dam_only(river):
    before = reload(river).evidence().first("downstream.screening_flood")
    run = answer(river, XX00002=True, XX00003=False)
    after = run.evidence().first("downstream.screening_flood")
    peak = C.breach_peak(next(r for r in C.rows(run.project, run.evidence()) if r["key"] == "XX00002"))
    rm = 2.14
    for a, b in zip(before["sections"], after["sections"]):
        if a["river_mile"] < rm:
            assert b["q_cfs"] == a["q_cfs"] and b["cascade_cfs"] == 0
        else:
            assert b["q_cfs"] == pytest.approx(a["q_cfs"] + b["cascade_cfs"], abs=2) and b["wse_ft"] > a["wse_ft"]
    first = next(x for x in after["sections"] if x["river_mile"] >= rm)
    assert first["cascade_cfs"] == pytest.approx(peak, rel=0.04)
    assert [c["key"] for c in after["cascade"]] == ["XX00002"]
    assert "LOWER MILL DAM at RM 2.14" in run.evidence().get("downstream.screening_flood")[-1].method
    assert not C.stale(run.project, run.evidence())
    assert run.evidence().first("dam.crest_elev_navd88_ft") is not None  # the other facts stay


def test_a_yes_upstream_adds_its_reservoir_to_the_breach(river):
    before = reload(river).evidence().first("downstream.screening_flood")
    after = answer(river, XX00003=True).evidence().first("downstream.screening_flood")
    assert after["volume_acft"] == before["volume_acft"] + 2500 and after["q_cfs"] >= before["q_cfs"]
    assert after["cascade"] == [{"key": "XX00003", "name": "UPPER DAM", "position": "upstream", "volume_acft": 2500}]


def test_gates_ask_then_sign_off_and_the_plans_carry_the_second_dam(river):
    by = {c.id: c for c in stage_research(reload(river)).checks}
    assert by["research.cascade.XX00002"].status == Status.WARN and by["research.cascade.XX00002"].value == "undecided"
    assert by["research.cascade_small"].value == 2 and "research.cascade_corridor" not in by

    run = answer(river, XX00002=True, XX00003=False)
    by = {c.id: c for c in stage_research(run).checks}
    assert (by["research.cascade.XX00002"].status, by["research.cascade.XX00002"].value) == (Status.SIGNOFF, "fails")
    assert by["research.cascade.XX00003"].value == "holds"
    stage_intake(run), stage_hydrology(run)
    by = {c.id: c for c in stage_breach(run).checks}
    assert by["breach.cascade.XX00002"].status == Status.SIGNOFF and "breach.cascade.XX00003" not in by
    from openeap.hec import ras

    ras.write_setup(run, run.outdir / "hec")
    plans, data = ((run.outdir / "hec" / f).read_text() for f in ("ras_plans.md", "ras_breach_data.md"))
    assert "LOWER MILL DAM (XX00002) | river mile 2.14" in plans and "cascade_dams: [XX00002]" in plans
    assert "## Cascade failure: LOWER MILL DAM" in data and "its streambed + 30 ft (top of dam)" in data
    # undoing the answer without a new corridor is flagged
    run.project.cascade_dams["XX00002"].include = False
    assert "research.cascade_corridor" in {c.id for c in stage_research(run).checks}


def test_a_dam_entered_by_hand(river):
    d = yaml.safe_load((river / "project.yaml").read_text())
    d["cascade_dams"] = {"old_mill": {"name": "Old Mill Dam", "include": True, "river_mile": 1.0, "height_ft": 20,
                                      "max_storage_acft": 300, "crest_length_ft": 150, "dam_type": "Masonry"},
                         "XX00002": {"include": True, "max_storage_acft": 700}}
    (river / "project.yaml").write_text(yaml.safe_dump(d))
    run = reload(river)
    ev = run.evidence()
    collect(run.project, ev, FakeHttp(), printer=lambda s: None, only=FLOOD_STEPS)
    fl = ev.first("downstream.screening_flood")
    assert {c["key"] for c in fl["cascade"]} == {"old_mill", "XX00002"} and not C.stale(run.project, ev)
    assert next(c for c in fl["cascade"] if c["key"] == "XX00002")["volume_acft"] == 700  # the engineer's value


def test_maps_and_eap_show_the_second_dam(river):
    from openeap.eap import mapset
    from openeap.eap.build import _cascade_blocks, _cascade_gates
    from openeap.gates import GateReport

    run = answer(river, XX00002=True)
    run.project.mapping.imagery = "none"
    ms = mapset.build_maps(run)
    assert any("Includes the cascade failure of LOWER MILL DAM" in n for n in ms["notes"])
    fc = json.loads((run.outdir / "maps" / "layers" / "other_dams.geojson").read_text())
    st = {f["properties"]["name"]: f["properties"]["in_this_flood"] for f in fc["features"]}
    assert st == {"LOWER MILL DAM": "fails too", "UPPER DAM": "cascade not decided"}
    assert "other_dams" in (run.outdir / "maps" / "openeap_maps.qgs").read_text()
    table = next(b for b in _cascade_blocks(run) if b[0] == "table")
    assert [r[3] for r in table[2]] == ["Fails too", "Not decided yet"]
    rep = GateReport("eap")
    _cascade_gates(run, rep)
    assert [c.id for c in rep.checks] == ["eap.cascade_contact.XX00002"] and "Mill Pond Association" in rep.checks[0].message


def test_imported_runs_must_say_which_cascade_they_include(river):
    from openeap.gates import GateReport
    from openeap.pipeline import _cascade_results

    run = answer(river, XX00002=True)
    for meta, status in (({}, Status.WARN), ({"cascade_dams": ["XX00002"]}, Status.PASS), ({"cascade_dams": ["ZZ1"]}, Status.WARN)):
        rep = GateReport("hydraulics")
        _cascade_results(run, rep, meta)
        assert [c.status for c in rep.checks] == [status]


def test_a_yes_reuses_the_lidar_and_the_side_streams(river):
    sent = []

    class Counting(FakeHttp):
        def get_json(self, url, params=None):
            sent.append(url)
            return super().get_json(url, params)

        def post_json(self, url, data):
            sent.append(url)
            return super().post_json(url, data)

    before = reload(river).evidence()
    saved = json.loads((river / "research" / "lidar_samples.json").read_text())
    assert len(saved) > 500
    d = yaml.safe_load((river / "project.yaml").read_text())
    d["cascade_dams"] = {"XX00002": {"include": True}}
    (river / "project.yaml").write_text(yaml.safe_dump(d))
    run = reload(river)
    ev = run.evidence()
    collect(run.project, ev, Counting(), printer=lambda s: None, only=FLOOD_STEPS)
    assert not [u for u in sent if "nhdflowline_network" in u or u.endswith("/getSamples")]  # same ground, same streams
    assert ev.first("downstream.side_streams") == before.first("downstream.side_streams")
    a, b = (x.first("downstream.screening_flood")["sections"] for x in (before, ev))
    assert b[-1]["q_cfs"] > a[-1]["q_cfs"] and [x["river_mile"] for x in a] == [x["river_mile"] for x in b]


def test_lidar_batches_come_back_in_order():
    from openeap.research import sources as S

    class H:
        def post_json(self, url, data):
            import time

            pts = json.loads(data["geometry"])["points"]
            time.sleep(0.02 if pts[0][0] == 0 else 0.0)  # the first batch answers last
            return {"samples": [{"locationId": i, "value": str(p[0] * 0.3048)} for i, p in enumerate(pts) if p[0] != 7]}

    pts = [(float(k), 1.0) for k in range(23)]
    want = [None if k == 7 else pytest.approx(k) for k in range(23)]
    assert S.dep_sampler(H(), batch=5)(pts) == want
    saved = {"3.000000,1.000000": -99.0}
    assert S.dep_sampler(H(), batch=5, saved=saved)(pts) == want[:3] + [-99.0] + want[4:]
    assert "7.000000,1.000000" not in saved and len(saved) == 22  # a gap is asked for again next time


def test_a_dam_just_up_a_tributary_is_not_on_the_river(monkeypatch):
    from openeap.research import dams as DM

    ft = 1 / (364_000 * 0.777)
    rec = dict(damHeight=78, nidStorage=7854, maxStorage=7854, normalStorage=785, primaryDamTypeId=8, latitude=LAT - 0.02)
    recs = {"XX00010": dict(rec, nidStorage=6000, name="LAKE FRANCIS", longitude=LON + 760 * ft, riverName="TEST CREEK"),
            "XX00011": dict(rec, nidStorage=5000, name="BRANCH LAKE", longitude=LON + 200 * ft, riverName="NORTH BRANCH TEST CREEK"),
            "XX00012": dict(rec, name="WIDE DAM", longitude=LON - 760 * ft, riverName="TEST CREEK")}
    fake_nid(monkeypatch, recs)
    dam = type("D", (), dict(longitude=LON, latitude=LAT, nid_id="XX00001", river="Test Creek", max_storage_acft=3000.0,
                         normal_storage_acft=2000.0))
    line = [(LON, LAT + 0.001), (LON, LAT - 0.04)]
    below, _ = DM.find(dam, line, [], [], None, 15.0, [], on_path=lambda x, y: x < LON)
    assert [r["name"] for r in below] == ["WIDE DAM"]  # its catchment is the river's; the others are on side streams


def test_a_dam_past_the_corridor_is_not_judged_on_a_flood_that_was_not_computed():
    row = dict(key="a", name="A", dam_type="Concrete", height_ft=26.0, crest_length_ft=140.0, normal_storage_acft=38.0,
               max_storage_acft=42.0, max_discharge_cfs=13000.0, river_mile=15.86)
    r = C.overlay(C.screen_downstream(row, 99, 116_384, 265, end_mi=14.7), None)
    assert r["state"] == "holds" and "past the end of the screening corridor (mile 14.7)" in C.finding(r)
    # inside it: overtopped on the flood day only, so its share of the flood-day flow is what counts
    r = C.overlay(C.screen_downstream({**row, "river_mile": 14.0}, 99, 116_384, 265, end_mi=14.7), None)
    assert r["overtops"] and not r["overtops_fair"] and r["state"] == "holds"
    assert "% of the flood-day flow there, too little to change the maps" in C.finding(r) and "% of the breach flood" not in C.finding(r)


def test_a_dike_of_the_same_reservoir_is_not_another_dam(monkeypatch):
    from openeap.research import dams as DM

    mi = 1 / 69.0
    recs = {"XX00001": dict(name="WEST DAM", latitude=LAT, longitude=LON, damHeight=60, nidStorage=42300),
            "XX00020": dict(name="TOWN AUXILIARY DIKE", latitude=LAT + 2 * mi, longitude=LON, damHeight=64, nidStorage=42300),
            "XX00021": dict(name="NORTH DAM", latitude=LAT + 0.8 * mi, longitude=LON, damHeight=40, nidStorage=42300),
            "XX00022": dict(name="CORNER DAM", latitude=LAT + 3 * mi, longitude=LON, damHeight=78, nidStorage=12010),
            "XX00023": dict(name="CORNER DAM SADDLE DIKE", latitude=LAT + 3.3 * mi, longitude=LON, damHeight=20, nidStorage=12010),
            "XX00024": dict(name="FAR DAM", latitude=LAT + 4 * mi, longitude=LON, damHeight=30, nidStorage=42300)}
    fake_nid(monkeypatch, recs)
    dam = type("D", (), dict(longitude=LON, latitude=LAT, nid_id="XX00001", river="", max_storage_acft=43000.0,
                             normal_storage_acft=30000.0))
    shed = {"type": "Polygon", "coordinates": [[[LON - 1, LAT], [LON + 1, LAT], [LON + 1, LAT + 1], [LON - 1, LAT + 1], [LON - 1, LAT]]]}
    up = [{"name": "Corner Dam", "longitude": LON, "latitude": LAT + 3 * mi}]
    _, above = DM.find(dam, [], [], up, shed, 15.0, [])
    assert [r["name"] for r in above] == ["CORNER DAM", "FAR DAM"]  # the last has the same storage but is its own dam


def test_the_engineer_can_set_the_breach_of_the_other_dam():
    row = dict(key="a", name="A", dam_type="Masonry", height_ft=113.0, crest_length_ft=1070.0, normal_storage_acft=43500.0,
               max_storage_acft=49760.0, surface_area_acres=1000.0, max_discharge_cfs=16500.0, river_mile=4.9)
    full = C.screen_downstream(row, 216_931, 45_263, 42_300)
    assert C.geometry(row).bavg_ft == 535 and "an upper bound: half its crest gone at once" in C.finding(C.overlay(full, None))
    own = C.overlay(row, {"include": True, "breach_width_ft": 150.0, "breach_time_hr": 0.2})
    e = C.geometry(own)
    assert (e.bavg_ft, e.tf_hr, e.z) == (150.0, 0.2, 0.0) and "width and time entered by the engineer" in e.notes
    r = C.overlay(C.screen_downstream(own, 216_931, 45_263, 42_300), None)
    assert r["breach_peak_cfs"] < 0.35 * full["breach_peak_cfs"] and "upper bound" not in C.finding(r)
    earth = C.geometry(dict(row, dam_type="Earth", breach_width_ft=60.0))  # narrower than the slopes allow: steeper sides, and a bottom
    assert earth.bottom_width_ft == pytest.approx(20.0, abs=1.5) and 0.3 < earth.z < 0.4
