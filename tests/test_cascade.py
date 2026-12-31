"""Cascade failure: which other dams are found, which are asked about, and what a yes changes."""

import json

import pytest
import yaml
from test_research import LAT, LON, NID, FakeHttp, fake_nid, make_project

from openeap import cascade as C
from openeap.gates import Status
from openeap.guide import engine as E
from openeap.guide import other_dam as O
from openeap.pipeline import Run, stage_breach, stage_hydrology, stage_intake, stage_research
from openeap.project import Project
from openeap.research import sources as S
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
    assert low["position"] == "downstream" and low["river_mile"] == pytest.approx(2.08, abs=0.01)
    assert (low["dam_type"], low["height_ft"], low["max_discharge_cfs"], low["hazard_class"]) == ("Earth", 30, 2500, "Significant")
    assert up["position"] == "upstream" and up["distance_mi"] == pytest.approx(3.4, abs=0.1)
    assert rows["XX00005"]["position"] == "downstream"  # the weir NLDI misses: on the creek by its place and river name
    assert rows["XX00004"]["position"] == "upstream"  # inside the watershed, on another tributary
    assert {k: r["state"] for k, r in rows.items()} == {"XX00002": "ask", "XX00003": "ask", "XX00004": "small", "XX00005": "small"}


def test_miles_count_from_the_dam_and_not_from_where_the_maps_reach_begins(tmp_path, monkeypatch):
    """The reach of the national map on which the dam stands begins up to 6 miles above it. A dam on that part of it is above this one."""
    near = {**NID["XX00002"], "nidId": "XX00088", "name": "POND ABOVE DAM", "latitude": LAT + 0.012, "longitude": LON}
    fake_nid(monkeypatch, {**NID, "XX00088": near})

    class Long(FakeHttp):
        def __init__(self):
            super().__init__()
            self.flow[0] = [LON, LAT + 0.02]

        def get_json(self, url, params=None):
            got = super().get_json(url, params)
            if "/navigation/DM/ref_dams" in url:  # the service lists everything on the first reach
                got["features"].append({"properties": {"name": "Pond Above Dam", "identifier": "9"}, "geometry": {"type": "Point", "coordinates": [LON, LAT + 0.012]}})
            return got

    p = make_project(tmp_path)
    ev = Run(p, tmp_path / "out", offline=True).evidence()
    collect(p, ev, Long(), printer=lambda s: None)
    below, above = ({r["key"]: r for r in ev.first(f"watershed.cascade_{k}")} for k in ("downstream", "upstream"))
    assert below["XX00002"]["river_mile"] == pytest.approx(2.08, abs=0.01) and "XX00088" not in below and above["XX00088"]["distance_mi"] == pytest.approx(0.8, abs=0.05)
    assert [x["river_mile"] for x in ev.first("fema.lettered_xs")] == pytest.approx([1.38, 2.77], abs=0.01)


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
    assert (grav.bavg_ft, grav.z, grav.tf_hr) == (200.0, 0.0, 0.1) and arch.bavg_ft + arch.z * 30 == pytest.approx(400, abs=0.2)  # FERC Ch. 2, Table 1: the whole arch, narrower below like its valley
    weir = 3.1 * 200 * 30**1.5  # with the pool held at the crest; it drops while the breach opens
    assert 0.7 * weir < C.breach_peak({**row, "dam_type": "Gravity"}) < weir
    assert "taken as an embankment" in C.geometry(row).notes
    narrow = C.geometry({**row, "dam_type": "Earth", "crest_length_ft": 20.0})
    assert narrow.bavg_ft == 20.0 and narrow.bottom_width_ft == pytest.approx(20 / 3, abs=0.3)


def test_the_rough_flood_of_a_wall_does_not_come_from_failed_embankments():
    dam = dict(name="A", height_ft=30.0, crest_length_ft=400.0, normal_storage_acft=400.0, max_storage_acft=1000.0, surface_area_acres=60.0)
    earth, wall = (C.own_peaks(type("Dam", (), {**dam, "dam_type": k})(), 1000.0) for k in ("earthen", "masonry"))
    assert set(earth) == {"froehlich_1995a", "macdonald_1984", "usbr_1982"}
    (cfs, how), = wall.values()
    assert cfs == pytest.approx(C.breach_peak({**dam, "key": "a", "dam_type": "Masonry"})) and "half the length of the dam" in how
    assert cfs > 1.5 * earth["froehlich_1995a"][0]


def test_the_question_is_asked_once_per_dam_and_never_decided_for_the_engineer(river):
    draft = E.Draft.load(river / "project.yaml")
    E.autofill(draft)
    qs = [s for s in E.assess(draft) if s.req.kind == "yesno"]
    assert [q.req.path for q in qs] == ["cascade_dams.XX00002.include", "cascade_dams.XX00003.include"] and all(q.ask for q in qs)
    q = qs[0]
    assert "LOWER MILL DAM" in q.req.label and "2.08 miles below the dam" in q.req.why and "overtopped" in q.message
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
    monkeypatch.setattr(lookup, "run_research", lambda draft, only=None, **k: calls.append(only))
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
    monkeypatch.setattr(lookup, "run_research", lambda draft, only=None, **k: calls.append(only))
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
    rm = 2.08
    for a, b in zip(before["sections"], after["sections"]):
        if a["river_mile"] < rm:
            assert b["q_cfs"] == a["q_cfs"] and b["cascade_cfs"] == 0
        else:
            assert b["q_cfs"] == pytest.approx(a["q_cfs"] + b["cascade_cfs"], abs=2) and b["wse_ft"] > a["wse_ft"]
    first = next(x for x in after["sections"] if x["river_mile"] >= rm)
    assert first["cascade_cfs"] == pytest.approx(peak, rel=0.04)
    assert [c["key"] for c in after["cascade"]] == ["XX00002"]
    assert "LOWER MILL DAM at RM 2.08" in run.evidence().get("downstream.screening_flood")[-1].method
    assert not C.stale(run.project, run.evidence())
    assert run.evidence().first("dam.crest_elev_navd88_ft") is not None  # the other facts stay


def test_a_yes_upstream_adds_its_reservoir_to_the_breach(river):
    before = reload(river).evidence().first("downstream.screening_flood")
    after = answer(river, XX00003=True).evidence().first("downstream.screening_flood")
    assert after["volume_acft"] == before["volume_acft"] + 2500 and after["q_cfs"] >= before["q_cfs"]
    assert after["cascade"] == [{"key": "XX00003", "name": "UPPER DAM", "position": "upstream", "volume_acft": 2500}]


def test_a_room_that_nobody_knows_is_no_room_of_zero(river):
    """The inventory has no volume at normal pool for a dam in Michigan. "Bryant Mill Dam has 0 ac-ft of room between normal pool and the top of dam" stood in the report, also after guided setup had that volume."""
    run = reload(river)
    dam, ev = run.project.dam, run.evidence()
    upper = lambda: next(r for r in C.rows(run.project, ev) if r["key"] == "XX00003")  # noqa: E731
    room, needs = dam.max_storage_acft - dam.normal_storage_acft, upper()["to_store_acft"]
    assert room > needs and upper()["room_acft"] == round(room) and f"this dam has {round(room):,} ac-ft of room between normal pool and the top of dam, so it would likely hold from normal pool" in C.finding(upper())
    dam.normal_storage_acft = None
    assert upper()["room_acft"] is None and upper()["overtops"]
    assert "How much room this dam has between its normal pool and the top of the dam is not known. Without any, it would likely be overtopped even from normal pool" in C.finding(upper())
    r = C.screen_upstream(dict(upper()), dam)
    assert r["room_acft"] is None and r["overtops"] and r["ask"]
    dam.normal_storage_acft = 0.0  # it holds back floods and stands dry: all of it is room
    assert upper()["room_acft"] == C.screen_upstream(dict(upper()), dam)["room_acft"] == round(dam.max_storage_acft) and not upper()["overtops"]
    # the same for a dam below without that volume on record
    lower = next(r for r in C.rows(run.project, ev) if r["key"] == "XX00002")
    assert "ac-ft of room above normal pool" in C.finding(lower)
    assert "Without its storage on a normal day no room above the pool is counted either. It " in C.finding({**lower, "normal_storage_acft": None})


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
    assert "LOWER MILL DAM (XX00002) | river mile 2.08" in plans and "cascade_dams: [XX00002]" in plans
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


def test_the_question_which_dams_stand_below_names_those_that_were_entered(river):
    def asked():
        return next(c for c in stage_intake(reload(river)).checks if c.id == "intake.downstream_dams")

    before = asked()
    d = yaml.safe_load((river / "project.yaml").read_text())
    d["cascade_dams"] = {"old_mill": {"name": "Old Mill Dam", "include": True, "river_mile": 1.0, "height_ft": 20, "max_storage_acft": 400}}
    (river / "project.yaml").write_text(yaml.safe_dump(d))
    now = asked()
    assert "Old Mill Dam, 1 mile below the dam" in now.message and "Old Mill Dam" not in before.message and "none known" not in now.message
    assert "old_mill" in now.value and now.value != before.value  # an approval of the shorter list counts no more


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


def above(river, *acft):
    """The river with small dams above it, 39 ft high each, as the inventory lists 27 above Three Mile Reservoir in Iowa."""
    run = reload(river)
    ev, d = run.evidence(), run.project.dam
    ev.get("watershed.cascade_upstream")[-1].value = [C.screen_upstream({"key": f"YY{i:05d}", "nid_id": f"YY{i:05d}", "name": f"Site {i}", "position": "upstream", "distance_mi": float(i), "dam_type": "Earth", "height_ft": 39.0,
                                                                        "max_storage_acft": float(v)}, d) for i, v in enumerate(acft, 1)]
    ev.save()
    return reload(river)


def test_the_flow_of_a_small_dam_that_fails_is_one_that_its_water_can_feed(river):
    r = C.rows(above(river, 59).project, reload(river).evidence())
    small = next(x for x in r if x["key"] == "YY00001")
    assert C.breach_peak(small) > 65_000  # the formula that knows the height alone: 59 acre-feet would be gone within 40 seconds
    assert "up to 59 ac-ft arrives, at up to about 12,500 cfs (Froehlich 1995a)." in C.finding(small) and "65," not in C.finding(small)
    assert C.fed_peak({"dam_type": "Masonry", "height_ft": 20, "crest_length_ft": 100, "max_storage_acft": 300}).endswith(" cfs")  # no formula from embankments there


def test_the_quick_calculation_counts_no_more_water_than_the_record_gives_the_other_dam():
    row = {"height_ft": 45.0, "crest_length_ft": 315.0, "max_storage_acft": 320.0, "surface_area_acres": 38.0, "dam_type": "Rockfill"}
    alone = C.simulate(row)
    assert alone.volume_acft == pytest.approx(320, rel=0.02)
    for same in (320.0, 319.0, 200.0):  # one number for both volumes, as the inventory often has it: 781 acre-feet and twice the peak before
        both = C.simulate({**row, "normal_storage_acft": same})
        assert both.volume_acft == pytest.approx(320, rel=0.02) and both.peak_cfs == pytest.approx(alone.peak_cfs, rel=0.01)


def test_the_plan_says_which_dam_could_not_be_screened(river):
    c = next(c for c in stage_research(above(river, 0)).checks if c.id == "research.cascade.YY00001")
    assert c.status == Status.WARN and c.headline.startswith("Site 1 (NID YY00001), about 1 mile upstream")
    assert c.headline.endswith("could not be screened: the NID gives no height or no storage")  # the plan's table had only the dam's name and place


def test_many_small_dams_upstream_are_judged_together_too(river):
    from openeap.eap.build import _cascade_blocks

    vol = float(reload(river).project.dam.max_storage_acft)
    each = round(0.03 * vol)
    run = above(river, *[each] * 4)
    got = C.together(run.project, run.evidence())
    assert (len(got["rows"]), got["acft"], got["pct"], got["matters"]) == (4, 4 * each, 12, True)
    by = {c.id: c for c in stage_research(run).checks}
    assert by["research.cascade.YY00001"].status == Status.INFO  # each alone is none
    c = by["research.cascade_together"]
    assert c.status == Status.WARN and f"Together they hold {4 * each:,} ac-ft, 12% of the water behind" in c.message
    blocks = _cascade_blocks(run)
    listed, short = (b for b in blocks if b[0] == "table")
    assert [r[0] for r in listed[2]] == ["LOWER MILL DAM (NID XX00002)"] and len(listed[1]) == 5  # the one that is asked about keeps its reasons
    assert [r[0] for r in short[2]] == [f"Site {i} (NID YY{i:05d})" for i in range(1, 5)] and len(short[1]) == 3
    assert any(b[0] == "p" and b[1].startswith("4 dams upstream are taken to hold") and "The maps leave that out." in b[1] for b in blocks)

    run = above(river, *[round(0.01 * vol)] * 4)  # together they matter as little as alone
    assert not C.together(run.project, run.evidence())["matters"] and "research.cascade_together" not in {c.id for c in stage_research(run).checks}
    assert not any("leave that out" in str(b[1]) for b in _cascade_blocks(run))
    run = above(river, each)  # one alone has been judged already
    assert C.together(run.project, run.evidence()) is None and len([b for b in _cascade_blocks(run) if b[0] == "table"]) == 1


def test_imported_runs_must_say_which_cascade_they_include(river):
    from openeap.gates import GateReport
    from openeap.hec.ras import RasResults
    from openeap.pipeline import _cascade_results

    run = answer(river, XX00002=True)
    for meta, status in (({}, Status.WARN), ({"cascade_dams": ["XX00002"]}, Status.PASS), ({"cascade_dams": ["ZZ1"]}, Status.WARN)):
        rep = GateReport("hydraulics")
        _cascade_results(run, rep, RasResults(meta))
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
    assert len([u for u in sent if "nhdflowline_network" in u]) <= 1 and not [u for u in sent if u.endswith("/getSamples")]  # same ground, same streams: only whether the river comes to a shore is asked again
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
    # a small dam above a larger one in New Jersey: "3708% of the breach flood there"
    assert "37 times the breach flood there (183% of the flood-day flow there)" in C.finding({**r, "overtops_fair": True, "effect_fair_pct": 3708, "effect_pct": 183})


def test_it_is_said_when_the_storm_alone_overtops_a_dam():
    """Below Smith Lake Dam in Indiana 13 cfs of its failure meet 86,582 cfs of the storm at Lake Lemon Dam, whose spillway passes 33,500. The question read as if the failure overtopped that dam."""
    row = dict(key="a", name="A", dam_type="Earth", height_ft=51.0, crest_length_ft=700.0, normal_storage_acft=13_300.0, max_storage_acft=45_700.0, max_discharge_cfs=33_500.0, river_mile=14.63)
    said = lambda r, qb, storm: C.finding(C.overlay(C.screen_downstream(r, qb, storm, 167.0), None))  # noqa: E731
    assert "would likely be overtopped on the flood day" in (s := said(row, 13, 86_582)) and "The storm alone is more than its spillway passes, and the failure of this dam adds less than 1% to it" in s
    assert "the failure of this dam adds 6% to it" in said(row, 5_000, 86_582)
    for r, qb, storm in ((row, 9_000, 86_582), (row, 13, 20_000), ({**row, "max_discharge_cfs": None}, 13, 86_582)):  # the failure counts beside the storm; the spillway passes the storm; nobody knows what it passes
        assert "storm alone" not in said(r, qb, storm)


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
    assert C.geometry(row).bavg_ft == 535 and "an upper bound: half its length gone at once" in C.finding(C.overlay(full, None))
    own = C.overlay(row, {"include": True, "breach_width_ft": 150.0, "breach_time_hr": 0.2})
    e = C.geometry(own)
    assert (e.bavg_ft, e.tf_hr, e.z) == (150.0, 0.2, 0.0) and "width and time entered by the engineer" in e.notes
    r = C.overlay(C.screen_downstream(own, 216_931, 45_263, 42_300), None)
    assert r["breach_peak_cfs"] < 0.35 * full["breach_peak_cfs"] and "upper bound" not in C.finding(r)
    earth = C.geometry(dict(row, dam_type="Earth", breach_width_ft=60.0))  # narrower than the slopes allow: steeper sides, and a bottom
    assert earth.bottom_width_ft == pytest.approx(20.0, abs=1.5) and 0.3 < earth.z < 0.4


# ------------------------------------------------------------------ a dam that the research did not find

@pytest.fixture
def missed(river):
    """The researched dam, where nobody has said anything about other dams yet."""
    return E.Draft.load(river / "project.yaml")


OLD_MILL = {"height_ft": 20, "max_storage_acft": 300, "dam_type": "Masonry", "crest_length_ft": 150, "max_discharge_cfs": None}


def test_a_dam_the_research_missed_is_entered_once_and_then_asked_about(missed, river):
    key = O.enter(missed, " Old  Mill Dam ", "downstream", OLD_MILL, miles=1.0)
    assert key == "old_mill_dam" and missed.data["cascade_dams"][key] == {
        "name": "Old Mill Dam", "position": "downstream", "height_ft": 20.0, "max_storage_acft": 300.0, "crest_length_ft": 150.0, "dam_type": "Masonry", "river_mile": 1.0}
    missed.save()
    row = next(r for r in O.listed(missed) if r["key"] == key)
    line = missed.evidence().first("watershed.downstream_flowline")
    assert S.miles_below(line, LON, LAT, row["longitude"], row["latitude"]) == pytest.approx((1.0, 0.0), abs=0.01)  # for the maps
    q = next(s for s in E.cascade_questions(missed, missed.evidence()) if key in s.req.path)
    assert q.ask and "1 mile below the dam" in q.req.why and "The breach flood reaches it at about" in q.message and "No spillway capacity was entered" in q.message
    assert not E.flood_is_stale(missed)  # until it fails too
    E.answer_cascade(missed, q.req, True)
    assert E.flood_is_stale(missed)
    missed.save()
    run = reload(river)
    ev = run.evidence()
    collect(run.project, ev, FakeHttp(), printer=lambda s: None, only=FLOOD_STEPS)
    ev.save()
    assert [(c["key"], c["river_mile"]) for c in ev.first("downstream.screening_flood")["cascade"]] == [(key, 1.0)]
    assert not C.stale(run.project, ev) and key not in {r["key"] for r in ev.first("watershed.cascade_downstream")}
    lower = next(r for r in ev.first("watershed.cascade_downstream") if r["key"] == "XX00002")
    assert lower["arriving_cfs"] > 52_000  # 49,600 without the dam above it
    O.change(missed, key, {"height_ft": 24})  # a higher dam sends more water down
    assert E.flood_is_stale(missed)
    with pytest.raises(ValueError, match="on the list already"):
        O.enter(missed, "old mill dam", "downstream", OLD_MILL, miles=1.6)
    O.take_out(missed, key)
    assert key not in missed.data["cascade_dams"] and not [k for k in missed.sources if key in k]


def test_a_point_on_the_map_says_where_the_dam_stands(missed):
    line = missed.evidence().first("watershed.downstream_flowline")
    x, y = S.point_below(line, LON, LAT, 0.8)
    assert O.place(missed, "downstream", point=(y, x)) == {"latitude": round(y, 6), "longitude": round(x, 6), "river_mile": 0.8}
    with pytest.raises(ValueError, match="from the stream that the flood follows"):
        O.place(missed, "downstream", point=(y, x + 0.01))
    with pytest.raises(ValueError, match="on the stream below your dam, at mile 0.8"):
        O.place(missed, "upstream", point=(y, x))
    assert O.place(missed, "upstream", point=(LAT + 0.02, LON)) == {"latitude": LAT + 0.02, "longitude": LON, "distance_mi": 1.4}
    with pytest.raises(ValueError, match="knows the stream for"):
        O.place(missed, "downstream", miles=40.0)
    with pytest.raises(ValueError, match="Say where the dam is"):
        O.place(missed, "downstream")
    assert O.point_of("41.61234, 73.98765") == (41.61234, -73.98765) == O.point_of("(41.61234 -73.98765)")
    with pytest.raises(ValueError, match="latitude, longitude"):
        O.point_of("below the mill")


@pytest.mark.parametrize("name, values, says", [
    ("", OLD_MILL, "Enter the dam's name"), ("Old Mill Dam", {"height_ft": 20}, "Still needed for Old Mill Dam: water behind it"), ("Old Mill Dam", {**OLD_MILL, "height_ft": 2000}, "can't be right"),
    ("Old Mill Dam", {**OLD_MILL, "normal_storage_acft": 400}, "on a normal day can't be more"), ("Lower Mill Dam", OLD_MILL, "on the list already"), ("XX00001", OLD_MILL, "your own dam"), ("Mill at 2.1", OLD_MILL, "nearly the same place")])
def test_what_cannot_be_right_is_said_and_not_recorded(missed, name, values, says):
    with pytest.raises(ValueError, match=says):
        O.enter(missed, name, "downstream", values, miles=2.1)
    assert not missed.data.get("cascade_dams")


def test_the_inventory_fills_in_a_dam_by_its_id_and_a_pond_gives_a_rough_storage(missed):
    line = missed.evidence().first("watershed.downstream_flowline")
    x, y = S.point_below(line, LON, LAT, 0.8)
    rec = {**NID["XX00002"], "nidId": "XX00077", "name": "FORGE POND DAM", "longitude": x, "latitude": y}
    key = O.enter(missed, "xx00077", "downstream", {"max_storage_acft": 900}, fetch=lambda i: {"XX00077": rec}[i])
    got = missed.data["cascade_dams"][key]
    assert key == "XX00077" and got["river_mile"] == 0.8 and got["name"] == "FORGE POND DAM" and got["max_storage_acft"] == 900 and got["height_ft"] == 30
    key = O.enter(missed, "Beaver Pond Dam", "upstream", {"height_ft": 12, "surface_area_acres": 9}, miles=0.7)
    row = next(r for r in O.listed(missed) if r["key"] == key)
    assert row["max_storage_acft"] == 43.2 and "43 ac-ft at the top of dam (a rough number: 0.4 x height x 9 acres of pond, USDA" in C.describe(row) and "about 0.7 miles upstream" in C.sentence(row)
    with pytest.raises(ValueError, match="gave no record of XX00078"):
        O.enter(missed, "XX00078", "downstream", {}, miles=0.5, fetch=lambda i: {}[i])


def test_the_command_lists_and_adds_other_dams(river, monkeypatch):
    from click.testing import CliRunner

    from openeap.cli import main

    def go(*args):
        r = CliRunner().invoke(main, ["dams", str(river / "project.yaml"), *args])
        return r.exit_code, r.output

    code, out = go()
    assert code == 0 and "XX00002: LOWER MILL DAM (NID XX00002), earth dam, 30 ft high" in out and "Not decided yet." in out
    code, out = go("--add", "Old Mill Dam", "--mile", "1", "--height", "20", "--storage", "300", "--fails", "--note", "Dry stone, leaning")
    assert code == 0 and "Added as old_mill_dam." in out and "Fails too. Entered by hand." in out and "The flood corridor doesn't follow" in out
    got = Project.load(river / "project.yaml").cascade_dams["old_mill_dam"]
    assert got.include is True and got.note == "Dry stone, leaning" and got.river_mile == 1.0
    code, out = go("--change", "XX00002", "--storage", "650", "--holds")
    assert code == 0 and "water behind it with the pool at the top of the dam: 650" in out
    assert Project.load(river / "project.yaml").cascade_dams["XX00002"].max_storage_acft == 650
    assert go("--remove", "old_mill_dam")[0] == 0 and "old_mill_dam" not in Project.load(river / "project.yaml").cascade_dams
    code, out = go("--remove", "XX00002")
    assert code == 1 and "Only a dam that was entered by hand" in out
    assert go("--mile", "2")[0] == 2


def test_the_page_adds_a_dam_and_goes_to_its_question(river, monkeypatch):
    pytest.importorskip("streamlit")
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    import openeap

    monkeypatch.setenv("OPENEAP_PROJECT", str(river / "project.yaml"))
    monkeypatch.setenv("OPENEAP_OFFLINE", "1")
    at = AppTest.from_file(str(Path(openeap.__file__).with_name("webui.py")), default_timeout=60).run()

    def press(label):
        next(b for b in at.button if b.label == label).click().run()
        assert not at.exception

    at.text_input(key="other-dam-name-new").input("Old Mill Dam")
    at.number_input(key="other-dam-miles-new").set_value(1.0)
    at.number_input(key="other-dam-height_ft-new").set_value(20.0)
    press("Add this dam")
    assert any("Still needed for Old Mill Dam: water behind it" in e.value for e in at.error) and not Project.load(river / "project.yaml").cascade_dams
    at.number_input(key="other-dam-max_storage_acft-new").set_value(300.0)
    press("Add this dam")
    q = "cascade_dams.old_mill_dam.include"
    assert Project.load(river / "project.yaml").cascade_dams["old_mill_dam"].river_mile == 1.0
    assert at.button(key=f"{q}-0").label == "Yes, it fails too"  # its question is on the page
    assert at.text_input(key="other-dam-name-new1").value == ""  # and the form is empty for the next one
    at.selectbox(key="other-dam").set_value("old_mill_dam").run()
    at.number_input(key="other-dam-height_ft-old_mill_dam").set_value(22.0)
    press("Save")
    assert Project.load(river / "project.yaml").cascade_dams["old_mill_dam"].height_ft == 22
    at.selectbox(key="other-dam").set_value("old_mill_dam").run()
    press("Take it off the list")
    assert not Project.load(river / "project.yaml").cascade_dams


def test_a_dam_that_the_inventory_has_on_another_stream_is_asked_about_with_that_word(monkeypatch):
    """The NLDI puts a dam on the nearest reach. A pond of 91 acre-feet on Double Branch stood for it on the Saluda River in South Carolina."""
    from openeap.research import dams as DM

    pond = dict(damHeight=19, nidStorage=91, maxStorage=91, normalStorage=45, primaryDamTypeId=8, longitude=LON)
    recs = {"XX00031": dict(pond, name="SPROTT DAM", latitude=LAT - 0.02, riverName="Double Branch"), "XX00032": dict(pond, name="MILL DAM", latitude=LAT - 0.03, riverName="BIG RIVER"),
            "XX00033": dict(pond, name="POND DAM", latitude=LAT - 0.035)}
    fake_nid(monkeypatch, recs)
    dam = type("D", (), dict(longitude=LON, latitude=LAT, nid_id="XX00001", river="Test Creek", max_storage_acft=137.0, normal_storage_acft=0.0))
    line = [(LON, LAT + 0.001), (LON, LAT - 0.04)]
    listed = [{"name": r["name"], "longitude": r["longitude"], "latitude": r["latitude"]} for r in recs.values()]
    below, _ = DM.find(dam, line, listed, [], None, 15.0, ["Test Creek", "Big River"])
    assert {r["name"]: r["side_stream"] for r in below} == {"SPROTT DAM": True, "MILL DAM": False, "POND DAM": False}
    said = {r["name"]: C.finding(C.overlay(C.screen_downstream(r, 532, 10_459, 137), None)) for r in below}
    assert "But the inventory has it on Double Branch, another stream than the one below this dam. If it stands there, this flood does not reach it" in said["SPROTT DAM"]
    assert not any("another stream" in said[n] for n in ("MILL DAM", "POND DAM"))
    # 91 acre-feet behind 19 ft: 17,400 cfs by the height alone, and all of it gone in four minutes
    assert "it adds up to about 5,840 cfs (Froehlich 1995a), 11 times the breach flood there (53% of the flood-day flow there)" in said["MILL DAM"]
    monkeypatch.setattr(DM, "MAX_RECORDS", 0)
    assert not any(r["side_stream"] for r in DM.find(dam, line, listed, [], None, 15.0, [])[0])  # nobody knows the names of the streams below: nothing is said
