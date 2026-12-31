"""Volumes on the dam's record that cannot be true together with its levels, and the storm's time step."""

import json
from types import SimpleNamespace

import pytest
from conftest import EX

from openeap import volumes
from openeap.gates import Status
from openeap.guide import engine as E
from openeap.hydrology import Reservoir
from openeap.pipeline import Run, stage_intake, stage_research
from openeap.project import Dam, Hydrology, Project
from openeap.research.evidence import EvidenceLog

NID = json.loads((EX / "inputs" / "nid_MD00046.json").read_text())


def dam(**more):
    base = dict(name="Test Dam", latitude=39.0, longitude=-77.0, height_ft=33.0, crest_length_ft=400.0, normal_storage_acft=2110.0, max_storage_acft=2803.0, surface_area_acres=111.0,
                drainage_area_sqmi=4.0, hazard_class="High", streambed_elev_ft=0.0, crest_elev_ft=33.0, normal_pool_elev_ft=28.0)
    return Dam(**{**base, **more})


def test_sound_records_raise_no_doubt():
    assert volumes.look(dam()) == []
    assert volumes.look(dam(normal_pool_elev_ft=None)) == []
    assert volumes.look(dam(normal_storage_acft=0)) == []
    assert volumes.look(dam(normal_pool_elev_ft=11.2, stage_storage=[(0, 0), (11, 2110), (33, 2803)])) == []  # a survey says how it is


def test_a_pool_read_on_a_day_of_low_water_is_asked_about():
    """CO00363: the lidar's water stands 11 ft above the streambed, and three quarters of the reservoir's water would have to lie in the lowest third of the dam."""
    q, = volumes.look(dam(normal_pool_elev_ft=11.2, surface_area_acres=250.0))
    assert q.path == "dam.normal_pool_elev_ft" and 29 < q.value < 31
    assert "2,110 of the 2,803 acre-feet" in q.says and "gets narrower towards its surface" in q.says
    q, = volumes.look(dam(normal_pool_elev_ft=19.1, normal_storage_acft=14620.0, max_storage_acft=20000.0, surface_area_acres=372.0, height_ft=75.0, crest_elev_ft=75.0))
    assert "39 ft deep on average" in q.says and 60 < q.value < 71


def test_one_number_for_both_volumes():
    """AR00245: 2,780 acre-feet at normal pool and at the top of the dam, with 10 ft of room between them."""
    d = dam(height_ft=53.0, crest_elev_ft=53.0, normal_pool_elev_ft=43.0, normal_storage_acft=2780.0, max_storage_acft=2780.0, surface_area_acres=139.0)
    q, = volumes.look(d)
    assert q.path == "dam.max_storage_acft" and 4200 < q.value < 4500 and "10 ft between the two" in q.says
    r = Reservoir(d)
    assert r.elev_storage(43.0) == pytest.approx(2780, rel=1e-6)  # used to be 1,830: the breach flood was a third too small
    assert r.elev_storage(53.0) == pytest.approx(q.value, rel=0.01) and r.storage_elev(2780.0) == pytest.approx(43.0)
    assert "the same storage for the top of the dam" in r.fit_note
    assert volumes.look(dam(normal_storage_acft=2780.0, max_storage_acft=2780.0, normal_pool_elev_ft=32.8)) == []  # no room to speak of


def test_one_number_for_both_volumes_does_not_put_the_pool_at_the_top_of_the_dam():
    """CT00181: 160 acre-feet at normal pool and at the top of the dam, no level on record, and a spillway 4 ft below the top. 15 of 350 dams have such a record."""
    weir = dict(name="Spillway", crest_elev_ft=15.2, length_ft=110.5, source="back-calculated from NID maxDischarge (2,456 cfs) at top of dam, C = 3.0; NID spillway type uncontrolled")
    d = dam(height_ft=19.0, crest_elev_ft=19.0, normal_pool_elev_ft=None, normal_storage_acft=160.0, max_storage_acft=160.0, surface_area_acres=20.0, outlets=[weir])
    q, = volumes.look(d)
    r = Reservoir(d)
    assert r.dam.normal_pool_elev_ft == 15.2 and "spillway crest" in r.normal_pool_assumed and "one number" in r.normal_pool_unknown and not r.normal_pool_given
    assert r.elev_storage(15.2) == pytest.approx(160.0) and r.elev_storage(19.0) == pytest.approx(q.value, rel=0.01) and q.value > 200
    r = Reservoir(dam(normal_pool_elev_ft=None, normal_storage_acft=2803.0))
    assert r.dam.normal_pool_elev_ft == pytest.approx(0.8 * 33) and "80%" in r.normal_pool_assumed


def test_a_volume_that_openeap_has_guessed_does_not_tell_where_the_pool_stands():
    """In Michigan the plan said that "the 57 acre-feet on record for it" put the pool there. OpenEAP had worked them out from the volume at the top of the dam, with the pool at the crest of the spillway."""
    none = dict(normal_pool_elev_ft=None, crest_elev_ft=33.0)
    got, _ = volumes.from_the_other(dam(**{**none, "normal_storage_acft": 0.0}), "normal_storage_acft")
    d = lambda **more: dam(**{**none, "normal_storage_acft": round(got), **more})  # noqa: E731
    r = Reservoir(d(), guessed=True)
    assert r.dam.normal_pool_elev_ft == pytest.approx(0.8 * 33) and "80%" in r.normal_pool_assumed and "are OpenEAP's own guess" in r.normal_pool_unknown and not r.normal_pool_given
    r = Reservoir(d(outlets=[dict(name="Spillway", crest_elev_ft=25.0, length_ft=40, source="test")]), guessed=True)
    assert r.dam.normal_pool_elev_ft == 25.0 and "at the lowest spillway crest" in r.normal_pool_assumed
    assert "OpenEAP's own guess" not in Reservoir(d()).normal_pool_unknown  # a volume of the record's does tell it
    assert Reservoir(d(normal_pool_elev_ft=28.0), guessed=True).normal_pool_given


def test_a_pool_above_an_open_spillway_is_asked_about():
    """WI00824: the lidar's water stands 3.9 ft above the crest that the record's width and discharge give. The model would run off through the spillway from its first minute."""
    weir = dict(name="Spillway", crest_elev_ft=24.0, length_ft=73.0, source="record drawings")
    q, = volumes.look(dam(outlets=[weir]))
    assert (q.id, q.path, q.value) == ("intake.pool_and_spillway", "dam.normal_pool_elev_ft", 24.0) and "4.0 ft of water" in q.says
    assert [q.id for q in volumes.look(dam(outlets=[weir], stage_storage=[(0, 0), (28, 2110), (33, 2803)]))] == ["intake.pool_and_spillway"]
    assert volumes.look(dam(outlets=[{**weir, "crest_elev_ft": 27.2}])) == []
    for own in ({"source": "NID; NID spillway type controlled"}, {"name": "Gated spillway"}):
        assert [q.id for q in volumes.look(dam(outlets=[{**weir, **own}]))] == ["intake.spillway_gates"]  # gates hold the water, so the pool can be right and the crest can't


GATES = dict(name="Tainter gates", crest_elev_ft=14.0, length_ft=20.0, coefficient=3.0, source="drawings")
WEIR = dict(name="Emergency spillway", crest_elev_ft=30.0, length_ft=100.0, coefficient=3.0, source="drawings")
RISER = dict(name="Principal spillway", crest_elev_ft=28.0, length_ft=18.0, coefficient=3.0, source="drawings")
DRAIN = dict(name="Low-level outlet", crest_elev_ft=3.0, length_ft=3.0, coefficient=3.0, source="drawings, with a sluice gate")


def test_gates_entered_with_their_sill_are_asked_about():
    """The sill is no crest that the lake runs over while the gates are shut. With it the lake is empty before the flood comes."""
    q, = volumes.look(dam(outlets=[GATES, WEIR]))
    assert (q.id, q.path) == ("intake.spillway_gates", "dam.outlets") and "The crest of Tainter gates (14.0 ft) lies below the normal pool (28.0 ft), so it is the sill of gates that hold the lake." in q.says
    was, now = dam(outlets=[GATES, WEIR]), dam(outlets=q.value)
    assert [o.crest_elev_ft for o in now.outlets] == [28.0, 30.0] and now.outlets[1] == was.outlets[1] and "sill at 14 ft" in now.outlets[0].source
    was, now = Reservoir(was), Reservoir(now)
    assert now.outflow(33.0) == pytest.approx(was.outflow(33.0), rel=1e-3) and now.outflow(28.0) == 0 and was.outflow(28.0) > 3000
    assert volumes.look(dam(outlets=q.value)) == [] == volumes.look(dam(outlets=[GATES, WEIR], normal_pool_elev_ft=None))
    q, = volumes.look(dam(outlets=[{**GATES, "length_ft": 200.0}, WEIR]))  # the weir that stands for wide gates would be longer than the dam
    assert q.value[0]["length_ft"] == pytest.approx(400.0, abs=0.5) and q.value[0]["flow_at_top_cfs"] == pytest.approx(3 * 400 * 5**1.5, rel=1e-3)


def test_a_pipe_with_a_gate_is_left_out():
    q, = volumes.look(dam(outlets=[WEIR, DRAIN]))
    assert q.id == "intake.spillway_gates" and [o["name"] for o in q.value] == ["Emergency spillway"] and q.basis.startswith("without Low-level outlet, because nobody should count on the gate")
    q, = volumes.look(dam(outlets=[GATES, WEIR, DRAIN]))
    assert [(o["name"], o["crest_elev_ft"]) for o in q.value] == [("Tainter gates", 28.0), ("Emergency spillway", 30.0)] and ", and without Low-level outlet" in q.basis and "with those crests" in q.says
    q, = volumes.look(dam(outlets=[DRAIN]))
    assert q.value is None  # nothing is left to offer


def test_a_pipe_entered_by_the_length_of_its_inlet_is_asked_about():
    """The riser and pipe of a flood control dam let out a small part of what an open weir as long as the riser's edge does."""
    q, = volumes.look(dam(outlets=[RISER, WEIR]))
    assert (q.id, q.path, q.value) == ("intake.spillway_pipe", "dam.outlets", [WEIR])
    assert "Principal spillway may be a pipe. As an open weir 18 ft long it lets out 604 cfs" in q.says and "one of 3 ft about 180 cfs" in q.says and "clog" in q.basis
    flow = {k: x for k, x in RISER.items() if k != "length_ft"} | {"flow_at_top_cfs": 150.0}
    d = dam(outlets=[flow, WEIR])
    assert volumes.look(d) == [] and d.outlets[0].length_ft == pytest.approx(150 / 3 / 5**1.5, abs=0.001) and Reservoir(d).outflow(33.0) == pytest.approx(150 + 3 * 100 * 3**1.5, rel=1e-3)
    assert volumes.look(dam(outlets=[{**RISER, "length_ft": 1.5}, WEIR])) == []  # too little beside the other one to matter
    assert volumes.look(dam(outlets=[WEIR])) == []
    q, = volumes.look(dam(outlets=[RISER]))
    assert q.value is None


@pytest.mark.parametrize("wide, height, low, high", [(3.0, 40.0, 150, 230), (2.0, 40.0, 60, 100), (3.0, 25.0, 130, 200)])
def test_what_a_pipe_through_a_dam_lets_out(wide, height, low, high):
    assert low < volumes.pipe_cfs(wide, height) < high


def outlets_of(draft):
    return next(s for s in E.assess(draft) if s.req.path == "dam.outlets")


def test_setup_asks_about_a_pipe_and_takes_its_flow(tmp_path):
    d = E.Draft({"dam": dam(outlets=[RISER, WEIR]).model_dump(mode="json", exclude_none=True)}, tmp_path / "project.yaml")
    d.sources["dam.outlets"] = "user: drawings"
    s = outlets_of(d)
    assert s.status == "conflict" and s.ask and "may be a pipe" in s.message and [x["name"] for x in s.suggestions[0].value] == ["Emergency spillway"] and s.suggestions[0].source.startswith("OpenEAP: without the pipe")
    pipe = {"name": "Riser", "crest_elev_ft": 28.0, "flow_at_top_cfs": 150.0}
    E.set_value(d, s.req, [pipe, dict(WEIR)])
    assert d.get("dam.outlets")[0]["length_ft"] == pytest.approx(4.472, abs=0.001) and outlets_of(d).status == "done"
    assert "Riser, which lets out 150 cfs with the water at the top of the dam, with its crest at 28 ft; Emergency spillway, 100 ft long" in E._fmt(d.get("dam.outlets"))
    for row, says in (({"name": "Riser", "crest_elev_ft": 28.0}, "Riser needs its length, or for a pipe or gates the flow"), ({"name": "Riser", "length_ft": 5.0}, "Riser needs the level of its crest"),
                      ({**pipe, "crest_elev_ft": 33.0}, r"The crest of Riser \(33.0 ft\) lies at the top of the dam \(33.0 ft\) or above it")):
        with pytest.raises(ValueError, match=says):
            E.set_value(d, s.req, [row, dict(WEIR)])
    with pytest.raises(ValueError, match="Riser needs its length, or for a pipe or gates the flow"):
        dam(outlets=[{"name": "Riser", "crest_elev_ft": 28.0}])


def test_a_pipe_that_is_an_open_weir_after_all_can_be_kept(tmp_path):
    d = E.Draft({"dam": dam(outlets=[RISER, WEIR]).model_dump(mode="json", exclude_none=True)}, tmp_path / "project.yaml")
    d.sources["dam.outlets"] = "user: drawings"
    E.keep_value(d, outlets_of(d).req, "an open ogee, by the drawings")
    assert outlets_of(d).status == "done"
    d.record("dam.outlets", [{**RISER, "name": "Pipe"}, WEIR], "user: other drawings")  # new spillways, so what was decided about the old ones is over
    assert outlets_of(d).status == "conflict"


def test_gates_on_record_go_to_the_normal_pool_that_openeap_works_out():
    """The width and the discharge on record put the crest of an open spillway 5 ft below the pool that the volumes give, and the pool then follows it. Gates hold the pool."""
    from openeap.intake import project_from_nid

    for kind, crest in ((3, 23.5), (1, 28.6)):  # open, gates
        d, notes = project_from_nid({**NID, "spillwayWidth": 32, "spillwayTypeId": kind})
        o, r = d["dam"]["outlets"][0], Reservoir(Dam(**d["dam"]))
        assert o["crest_elev_ft"] == pytest.approx(crest, abs=0.1) == r.dam.normal_pool_elev_ft and r.outflow(r.dam.crest) == pytest.approx(25652, rel=0.001)
        assert any("NID lists a spillway with gates." in n for n in notes) == (kind == 1)


def test_a_table_of_spillways_may_give_flows(tmp_path):
    from openeap.guide.files import read_file

    f = read_file("outlets", b"Spillway,Crest Elev,Width,Discharge (cfs)\nRiser,28,,150\nEmergency spillway,30,100,1559\n", "o.csv", tmp_path)
    assert f.value[0]["flow_at_top_cfs"] == 150 and "length_ft" not in f.value[0] and f.value[1]["length_ft"] == 100 and "flow_at_top_cfs" not in f.value[1]
    assert any("Riser: no length, so its 150 cfs are taken as the flow with the water at the top of the dam." in n for n in f.notes)


def test_guided_setup_asks_which_level_is_right(tmp_path):
    d = E.Draft({"dam": dam(normal_pool_elev_ft=11.2).model_dump(mode="json")}, tmp_path / "project.yaml")
    d.sources["dam.normal_pool_elev_ft"] = f"research: USGS 3DEP lidar, {E.AUTO}"
    d.sources["dam.max_storage_acft"] = "nid: National Inventory of Dams"
    states = {s.req.path: s for s in E.assess(d)}
    q = states["dam.normal_pool_elev_ft"]
    assert q.status == "conflict" and q.ask and q.suggestions[0].value > 29 and "Which one is right?" in q.message
    assert states["dam.max_storage_acft"].status == "done"
    E.accept_suggestion(d, q.req, q.suggestions[0])
    assert d.get("dam.normal_pool_elev_ft") == q.suggestions[0].value
    assert "worked out from the volumes on record" in d.sources["dam.normal_pool_elev_ft"]
    assert {s.req.path: s for s in E.assess(d)}["dam.normal_pool_elev_ft"].status == "done"


def test_the_level_can_be_kept_with_a_reason(tmp_path):
    d = E.Draft({"dam": dam(normal_pool_elev_ft=11.2).model_dump(mode="json")}, tmp_path / "project.yaml")
    d.sources["dam.normal_pool_elev_ft"] = f"research: USGS 3DEP lidar, {E.AUTO}"
    q = {s.req.path: s for s in E.assess(d)}["dam.normal_pool_elev_ft"]
    E.keep_value(d, q.req, "the state keeps it low until the outlet is repaired")
    assert {s.req.path: s for s in E.assess(d)}["dam.normal_pool_elev_ft"].status == "done"


@pytest.mark.parametrize("given, step", [({}, 5.0), ({"lag_hr": 2.0}, 5.0), ({"lag_hr": 0.35}, 4.0), ({"lag_hr": 0.2}, 2.0), ({"lag_hr": 0.1}, 1.0), ({"lag_hr": 0.2, "timestep_min": 5.0}, 5.0),
                                         ({"hydraulic_length_ft": 2500.0, "watershed_slope_pct": 25.0, "curve_number": 75}, 2.0)])
def test_the_storm_step_follows_the_watershed(given, step):
    """At 12 of 288 dams the usual 5 minutes were too long for the unit hydrograph."""
    assert Hydrology(**given).timestep_min == step


POND = dict(height_ft=39.0, crest_elev_ft=39.0, normal_pool_elev_ft=37.6, normal_storage_acft=350.0, max_storage_acft=650.0, surface_area_acres=60.0)  # NH00130


def test_a_volume_at_the_top_that_no_reservoir_could_hold():
    """The curve through both volumes had the 17th power of the depth. Drawn on over the top of the dam it held back most of the design flood: 28,600 cfs came out of 112,400, and 112,000 do."""
    q, = volumes.look(dam(**POND))
    assert (q.id, q.path) == ("intake.top_volume", "dam.max_storage_acft") and q.value == pytest.approx(405, abs=1) and "300 of the 650 acre-feet stand in the last 1.4 ft" in q.says
    assert "cover 214 acres, and the record gives it 60" in q.says
    r = Reservoir(dam(**POND))
    assert r.elev_storage(37.6) == pytest.approx(350) and r.elev_storage(39.0) == pytest.approx(q.value, rel=0.01) and r.elev_storage(48.0) < 1000 and "don't go with that level" in r.fit_note
    kept = Reservoir(dam(**POND), keep_top=True)  # somebody who knows the dam stands by the volume on record
    assert kept.elev_storage(37.6) == pytest.approx(350) and kept.elev_storage(39.0) == pytest.approx(650) and kept.elev_storage(48.0) == pytest.approx(650 * (48 / 39) ** 4, rel=1e-3)
    for x in (r, kept):
        assert all(x.storage_elev(x.elev_storage(h)) == pytest.approx(h) for h in (0.0, 12.0, 37.6, 38.3, 39.0, 46.0))
    assert not volumes.look(dam(**{**POND, "normal_pool_elev_ft": None}))  # nobody has said where the pool stands: then the two volumes tell it, and nothing is in doubt
    q, = volumes.look(SimpleNamespace(**{**POND, "surface_area_acres": None}))  # in the setup, before the lake's area is there: the third power, which is usual
    assert q.value == pytest.approx(350 * (39 / 37.6) ** 3, rel=0.01) and "third power" in q.basis
    # a steep curve that the lake's area bears out, and one a little too steep, are no reason to ask
    assert volumes.look(dam(**{**POND, "max_storage_acft": 440.0})) == []
    assert Reservoir(dam(**{**POND, "max_storage_acft": 440.0})).b == 4.0


def test_a_model_is_held_against_the_volume_that_openeap_takes_where_the_records_can_not_be_right():
    """Below a small dam in Missouri OpenEAP took 75 instead of the 96 acre-feet on record for the top of the dam and asked about it. Then it asked again, because the storm model held 0.78 times the record."""
    from openeap.research import reservoir

    def against(keep=False, **more):
        d = dam(**{**POND, **more})
        run = SimpleNamespace(project=SimpleNamespace(dam=d, datum_offset_ft=None), evidence=lambda: EvidenceLog(), reservoir=lambda: Reservoir(d, keep_top=keep))
        return reservoir.to_check_with(run)

    assert against() == (350.0, pytest.approx(405, abs=1), "estimate") and against(keep=True) == (350.0, 650.0, "record")  # somebody stands by the record
    assert against(max_storage_acft=440.0) == (350.0, 440.0, "record")
    assert reservoir.said_by("estimate")[0] == "OpenEAP takes" and reservoir.said_by("record")[1] == reservoir.said_by(None)[1] == "the record" and "lidar" in reservoir.said_by("lidar")[0]


GROUND = [[0.0, 0.0], [5.2, 26.8], [10.3, 53.6], [15.5, 80.3], [20.6, 107.1], [22.0, 114.6], [23.5, 125.9], [24.9, 141.7], [26.4, 161.4], [27.8, 184.4], [29.2, 210.9], [30.7, 241.3], [32.1, 275.4], [33.6, 314.1],
          [35.0, 357.6], [36.5, 406.1], [37.9, 460.0], [40.4, 566.0], [42.9, 705.0]]  # the reservoir of IN00199 in the lidar


def test_the_pool_on_a_storage_table_that_the_record_does_not_fit():
    """The record of a dam in Indiana has seven times the water that the ground behind it holds. So the table held the 1,050 acre-feet of the normal pool only 11 ft above the top of the dam, and there the
    pool stood: the failure on a sunny day gave 88,000 cfs, more than the one in the design storm."""
    own = dict(height_ft=38.0, crest_elev_ft=38.0, normal_pool_elev_ft=None, normal_storage_acft=1050.0, max_storage_acft=3200.0, surface_area_acres=10.0, stage_storage=GROUND)
    r = Reservoir(dam(**own))
    assert r.dam.normal_pool_elev_ft == pytest.approx(24.8, abs=0.2) == volumes.normal_pool(dam(**own)) and not r.normal_pool_given and not r.normal_pool_assumed
    assert "holds 464 acre-feet at the top of the dam where the record has 3,200" in r.normal_pool_by_volumes and "At 25.7 ft it holds the same share" in r.normal_pool_by_volumes
    assert "the lake covers the 10 acres on record. That is the middle of the two" in r.normal_pool_by_volumes
    for acres in (50.0, 200.0):  # as large as the lake is only above the top of the dam, or nowhere
        at, why = volumes.on_table(dam(**{**own, "surface_area_acres": acres}))
        assert at == pytest.approx(25.7, abs=0.1) and "middle" not in why
    at, _ = volumes.on_table(dam(**{**own, "normal_storage_acft": 250.0, "max_storage_acft": 1000.0}))  # the table holds this one, but at 31 ft, although it is twice too large
    assert at == pytest.approx((22.2 + 23.7) / 2, abs=0.2)
    at, why = volumes.on_table(dam(**{**own, "normal_storage_acft": 250.0, "max_storage_acft": 500.0}))  # a record that goes with the table
    assert at == pytest.approx(31.1, abs=0.1) and why == "there the storage table holds the 250 acre-feet on record for it"
    for one in (1050.0, 300.0):  # one number for both volumes: the lake's area is left
        at, why = volumes.on_table(dam(**{**own, "normal_storage_acft": one, "max_storage_acft": one}))
        assert at == pytest.approx(23.7, abs=0.2) and why.startswith("the record gives one number for the storage") and why.endswith("and there the lake covers the 10 acres on record")
    r = Reservoir(dam(**{**own, "max_storage_acft": 1050.0, "surface_area_acres": 200.0}))
    assert r.dam.normal_pool_elev_ft == pytest.approx(0.8 * 38) and "one number" in r.normal_pool_unknown and not r.normal_pool_by_volumes
    weir = {"name": "Spillway", "crest_elev_ft": 22.5, "length_ft": 40.0, "source": "user"}
    r = Reservoir(dam(**own, outlets=[weir]))
    assert r.dam.normal_pool_elev_ft == 22.5 == volumes.normal_pool(dam(**own, outlets=[weir])) and "holds no water back above its crest" in r.normal_pool_by_volumes


def lidar(folder, line: dict | None, level: float | None = 86.0, foot: float = 330.0, **record):
    """The dam in the guided setup, after the research has read the level of its lake in the lidar. line: what it found of the dam's own line. level: None where no crest stands above the lake."""
    inv = {**NID, "damHeight": 87, "normalStorage": 13430, "maxStorage": 25114, "surfaceArea": 814, "damLength": 780, **record}
    d = E.Draft.from_nid(folder / "project.yaml", "MD00046", fetch=lambda i: inv)
    ev = EvidenceLog.load(d.root / "research" / "facts.json")
    x, y = d.get("dam.longitude"), d.get("dam.latitude")
    if line is not None:
        ev.add(key="dam.line", value={"middle": [x, y], "left": [x, y + 0.001], "right": [x, y - 0.001], "clear": True, "sure": True, "crest_ft": 387.0, "drop_ft": 387.0 - foot, "off_ft": 0, "point": [x, y], **line}, units="", source="USGS 3DEP lidar (bare earth)", url="https://elevation.nationalmap.gov", origin="derived")
    add = lambda k, v: ev.add(key=k, value=v, units="ft", source="USGS 3DEP lidar (bare earth)", url="https://elevation.nationalmap.gov", origin="derived")  # noqa: E731
    if level is not None:  # it is counted from the crest: the lake stands at 386.6 ft NAVD88
        add("reservoir.water_surface_project_datum_ft", level)
        add("project.datum_offset_ft", round(386.6 - level, 1))
        add("dam.crest_elev_navd88_ft", round(386.6 - level + 87, 1))
        add("dam.toe_surface_navd88_ft", foot)
    add("reservoir.water_surface_navd88_ft", 386.6)
    ev.save()
    E.autofill(d)
    return d, next(s for s in E.assess(d) if s.req.path == "dam.normal_pool_elev_ft"), ev


@pytest.mark.parametrize("line", [None, {"water_ft": 386.6}, {"water_ft": None}])
def test_a_level_in_the_lidar_that_can_not_be_counted_on_gives_way_to_the_volumes(tmp_path, line):
    """The lidar sees the lake level with the crest of a wall, and the dam goes on higher beside it. Or it shows no line of the dam, and a bank passed for its crest."""
    d, s, ev = lidar(tmp_path, line)
    assert d.get("dam.normal_pool_elev_ft") is None and s.status == "suggested" and s.ask and "11,684 of the 25,114 acre-feet would have to stand above it" in s.message and s.message.endswith("OpenEAP takes that level until you decide. Which one is right?")
    assert [x.value for x in s.suggestions] == [70.6, 86.0]
    r = Reservoir(Dam(**d.data["dam"]))
    assert r.dam.normal_pool_elev_ft == pytest.approx(70.6, abs=0.1) and r.elev_storage(87.0) == pytest.approx(25114)
    E.accept_suggestion(d, s.req, s.suggestions[1])  # the user knows better
    s = next(s for s in E.assess(d) if s.req.path == "dam.normal_pool_elev_ft")
    assert d.get("dam.normal_pool_elev_ft") == 86.0 and s.status == "done"
    assert next(s for s in E.assess(d) if s.req.path == "dam.max_storage_acft").status == "conflict"  # and is asked about the other number


def test_the_lake_ties_the_levels_together_where_the_lidar_shows_no_top_of_the_dam(tmp_path):
    """Below a wall that the river runs over the whole dam stood 15 ft too low on the ground, because OpenEAP took the wall for the top of the dam (PA00618). At 10 of 283 dams it had no level at all."""
    from openeap.research import reservoir as RS

    wall = {"water_ft": 386.6}
    d, _, ev = lidar(tmp_path / "wall", wall)
    assert d.get("datum_offset_ft") == pytest.approx(386.6 - 70.6, abs=0.05) and "the river runs over all that the lidar shows of the dam" in d.sources["datum_offset_ft"]  # the crest gives 300.6
    run = SimpleNamespace(project=SimpleNamespace(dam=Dam(**d.data["dam"])), evidence=lambda: ev)
    assert {f.key for f in ev.facts} - {f.key for f in RS.facts(run)} == {"project.datum_offset_ft", "reservoir.water_surface_project_datum_ft"}  # the draft doesn't list levels that nobody uses
    d.record("dam.normal_pool_elev_ft", 86.0, "user: record drawings")  # it follows the level that somebody gives
    E.autofill(d)
    assert d.get("datum_offset_ft") == pytest.approx(300.6)
    d, s, _ = lidar(tmp_path / "none", wall, None)  # the lake stands level with the wall: no crest to count from, and so far no offset
    assert d.get("datum_offset_ft") == pytest.approx(316.0, abs=0.05) and d.get("dam.normal_pool_elev_ft") is None and s.status != "suggested"
    d, _, ev = lidar(tmp_path / "foot", wall, None, 310.0)  # the streambed lies no higher than the ground below the dam
    assert d.get("datum_offset_ft") == 310.0 and "the streambed lies no higher than the ground right below the dam (310.0 ft NAVD88)" in d.sources["datum_offset_ft"]
    d, _, ev = lidar(tmp_path / "full", {**wall, "crest_ft": 388.5}, None)
    d.record("dam.normal_pool_elev_ft", 86.5, "user: record drawings")  # half a foot below the top, and the wall stands 1.9 ft over the lake
    E.autofill(d)
    assert d.get("datum_offset_ft") == 301.5  # the top of the dam lies no lower than what the lidar shows of it
    d, _, ev = lidar(tmp_path / "dry", {"water_ft": 380.0}, 80.4)  # a crest well above the lake is the top of the dam
    now = Dam(**d.data["dam"])
    assert d.get("datum_offset_ft") == pytest.approx(306.2) and RS.tie(ev, now) == (pytest.approx(306.2), "")
    assert RS.facts(SimpleNamespace(project=SimpleNamespace(dam=now), evidence=lambda: ev)) == ev.facts


SHORE = {"crest_ft": 408.6, "water_ft": 386.6}  # of the dam's line: 22 ft between the lake and the crest


def shape(ev, out: float | None = None, more: float = 8.0):
    """The ground above that lake: 242 acres, and 8 (more) with every foot. out: the level of the lowest way out of the reservoir, in feet NAVD88."""
    from openeap.research import reservoir as RS

    rows = [[386.6 + x, 242 + more * x, 242 * x + more / 2 * x * x] for x in (*(22 * k / 12 for k in range(13)), 25.75, 29.5)]
    way = {} if out is None else {"way_out": {"ft": out, "at": [-77.1, 39.1], "along_ft": -700, "up_ft": 20, "weir_ft": 197.0}}
    ev.facts = [f for f in ev.facts if f.key != RS.FACT]
    ev.add(key=RS.FACT, value={"water_ft": 386.6, "lake": True, "crest_ft": 408.6, "rows": rows, **way}, units="ft NAVD88; acres; ac-ft above the lake", source="USGS 3DEP lidar (bare earth)", url=RS.URL, origin="derived")
    ev.save()


def pool_of(d):
    return next(s for s in E.assess(d) if s.req.path == "dam.normal_pool_elev_ft")


def test_a_reservoir_that_stood_low_on_the_day_of_the_flight(tmp_path):
    """PA00348: the lidar was flown over a lake of 242 acres, and the normal pool on record has 391. OpenEAP took the level of that day for the normal pool, with a sunny-day flood of 106,000 cfs. From the
    pool on record it is 159,000. At a dam in Connecticut the two are 14,900 and 121,000."""
    from openeap.research import reservoir as RS

    record = dict(damHeight=75, normalStorage=10740, maxStorage=13600, surfaceArea=391, maxDischarge=0)
    d, s, ev = lidar(tmp_path / "low", SHORE, 53.0, **record)
    assert d.get("dam.normal_pool_elev_ft") is None and s.status == "suggested"
    shape(ev)
    E.autofill(d)
    s = pool_of(d)
    assert d.get("dam.normal_pool_elev_ft") is None and s.status == "suggested" and [x.value for x in s.suggestions] == [69.3, 53.0]
    assert s.message.startswith("The lidar shows the lake at 53.0 ft with 242 acres. The record gives it 391 acres at normal pool, and 2,860 acre-feet between that pool and the top of the dam. Both fit a level well above that "
                                "lake, so the reservoir probably stood low on the day of the flight. By the dam's record the normal pool stands at about 69.3 ft.")
    r = Reservoir(Dam(**d.data["dam"]))
    assert r.dam.normal_pool_elev_ft == pytest.approx(69.3, abs=0.1) and r.elev_storage(53.0) == pytest.approx(5730, rel=0.01) and r.elev_storage(75.0) == pytest.approx(12990, rel=0.01)
    assert d.get("datum_offset_ft") == pytest.approx(333.6) and RS.tie(ev, Dam(**d.data["dam"]))[1] == ""  # the crest still ties the levels to the map's: the lake does not stand at the normal pool
    d.save()
    said = {c.id: c.message for c in stage_intake(Run(Project.load(d.root / "project.yaml"), tmp_path / "out", offline=True)).checks}["intake.normal_pool_assumed"]
    assert said.startswith("Approve the level of the normal pool, 69.3 ft, or enter the real one: nothing on the record gives it. OpenEAP takes this one: ") and "stood low on the day of the flight. The sunny-day failure starts from the normal pool." in said and said.count("69.3") == 1
    f = next(x for x in ev.facts if x.key == "reservoir.water_surface_project_datum_ft")
    f.value = 52.6  # the level right behind the dam, which the setup offers, is a few tenths beside that of the whole lake
    assert RS.low_day(ev, Dam(**d.data["dam"]))[1].startswith("The lidar shows the lake at 52.6 ft with 242 acres.")
    f.value = 53.0
    E.accept_suggestion(d, s.req, s.suggestions[1])  # somebody knows that the lake always stands there
    E.autofill(d)
    assert pool_of(d).status == "done" and Reservoir(Dam(**d.data["dam"])).elev_storage(53.0) == pytest.approx(10740)


LOW = dict(damHeight=75, normalStorage=10740, maxStorage=13600, surfaceArea=391, maxDischarge=0)
OUT = "The lidar also shows a way out of the reservoir over the ground at 59.0 ft. The lake can't stand higher than that, unless gates or boards hold the water back there"


@pytest.mark.parametrize("kind, says", [("", f"{OUT}."), ("Uncontrolled", f"{OUT}, and the inventory lists the spillway as one without gates."), ("Controlled", "")])
def test_a_way_out_below_the_normal_pool_on_record(tmp_path, kind, says):
    """UT00280: the volumes on record put the pool of a dam in Utah 9 ft above its open spillway, and setup asked about the two as if they had nothing to do with each other. Either can be right: at PA00348 the lidar shows
    the sill, and fusegates stand on it."""
    d, _, ev = lidar(tmp_path, SHORE, 53.0, **LOW)
    if kind:
        ev.add(key="nid.spillway_type", value=kind, source="USACE National Inventory of Dams", url="https://nid.sec.usace.army.mil/api/dams/MD00046/inventory")
    shape(ev, 392.6)
    E.autofill(d)
    s = pool_of(d)
    offers = [69.3, 59.0, 53.0] if says else [69.3, 53.0]
    assert s.status == "suggested" and [x.value for x in s.suggestions] == offers and ("The lidar also" in s.message) is bool(says)
    assert f"stands at about 69.3 ft. OpenEAP takes that level until you decide.{f' {says}' if says else ''} If the reservoir is kept low on purpose" in s.message
    assert Reservoir(Dam(**d.data["dam"])).dam.normal_pool_elev_ft == pytest.approx(69.3, abs=0.1)
    d.save()
    said = {c.id: c.message for c in stage_intake(Run(Project.load(d.root / "project.yaml"), tmp_path / "out", offline=True)).checks}["intake.normal_pool_assumed"]
    assert said.endswith(f"on the day of the flight.{f' {says}' if says else ''} The sunny-day failure starts from the normal pool.")
    if says:
        x = s.suggestions[1]
        assert x.source == "USGS 3DEP lidar (bare earth), the lowest way out of the reservoir" and x.note.startswith("About 700 ft to the right of the dam's middle") and "google.com/maps" in x.url and x.origin == "measured"
        E.accept_suggestion(d, s.req, x)
        E.autofill(d)
        assert pool_of(d).status == "done" and Reservoir(Dam(**d.data["dam"])).elev_storage(59.0) == pytest.approx(10740, abs=5)  # the volume on record for normal pool stands there now


def test_a_small_dams_storage_table_gives_the_lakes_area_back():
    """VT00095: the lake stands 3.5 ft below the top of the dam, so the rows of the table are 0.3 ft apart. With levels kept to a tenth of a foot the area read back from them jumped by a third, and the pool where the lake
    covers the area on record came out as much as 2.5 ft too low."""
    from openeap.research import reservoir as RS

    rows = [[100 + x, 60 + 4 * x, 60 * x + 2 * x * x] for x in (3.5 * k / 12 for k in range(13))]
    table, _ = RS.table({"rows": rows, "crest_ft": 103.5, "water_ft": 100.0}, 0.0, 18.0, normal_acft=300.0)
    level, holds = zip(*(r for r in table if r[0] >= 14.5))
    assert len(level) == 13
    for a, b, p, q in zip(level, level[1:], holds, holds[1:]):
        assert (q - p) / (b - a) == pytest.approx(60 + 4 * ((a + b) / 2 - 14.5), rel=0.04)
    at, why = volumes.on_table(dam(height_ft=18, stage_storage=table, normal_storage_acft=520, max_storage_acft=520, surface_area_acres=70))
    assert at == pytest.approx(17.0, abs=0.25) and "covers the 70 acres" in why


def test_an_area_that_somebody_typed_speaks_for_the_pool_in_the_gate_too(tmp_path):
    """A dam without a record in the inventory: OpenEAP worked the level out from the area that somebody had typed, and then the gate took that area for the lidar's own at this level and said nothing of the low lake and of the
    lower way out."""
    d, _, ev = lidar(tmp_path, SHORE, 53.0, **{**LOW, "maxStorage": 10740, "surfaceArea": 282})
    ev.facts = [f for f in ev.facts if f.key != "dam.surface_area_acres"]
    shape(ev, 392.6, more=2.0)  # shores so steep that the area at the level found is the typed one within a hundredth
    E.autofill(d)
    assert OUT in pool_of(d).message
    d.save()
    said = {c.id: c.message for c in stage_intake(Run(Project.load(d.root / "project.yaml"), tmp_path / "out", offline=True)).checks}["intake.normal_pool_assumed"]
    assert "The record gives it 282 acres at normal pool. That fits a level well above that lake" in said and OUT in said


def test_a_spillway_that_somebody_confirms_settles_the_normal_pool(tmp_path):
    """An open spillway holds no water back above its crest, so the record's volume for normal pool stands there."""
    from openeap.intake import AT_POOL, TAKEN
    from openeap.research import reservoir as RS

    d, _, ev = lidar(tmp_path, SHORE, 53.0, **LOW)
    shape(ev, 392.6)
    E.autofill(d)
    ask = next(s for s in E.assess(d) if s.req.path == "dam.outlets")
    assert "is it the spillway?" in ask.message
    E.accept_suggestion(d, ask.req, ask.suggestions[0])
    E.autofill(d)
    s = pool_of(d)
    assert [x.value for x in s.suggestions] == [59.0, 53.0] and s.suggestions[0].source == "OpenEAP, the crest of the project's lowest spillway without gates"
    assert "stands at about 59.0 ft, the crest of its lowest spillway without gates. OpenEAP takes that level until you decide. If the" in s.message
    r = Reservoir(Dam(**d.data["dam"]))
    assert r.dam.normal_pool_elev_ft == pytest.approx(59.0, abs=0.05) and r.elev_storage(59.0) == pytest.approx(10740, abs=5)
    own = {"name": "Spillway", "crest_elev_ft": 60.0, "length_ft": 10.0, "coefficient": 3.0, "source": f"back-calculated from NID maxDischarge (1,743 cfs) at top of dam, C = 3.0; {TAKEN.format(10.0, AT_POOL, 60.0)}"}
    now = lambda **kw: RS.by_crest(ev, Dam(**{**d.data["dam"], "outlets": [{**own, **kw}]}))  # noqa: E731
    assert now(source="drawings") and not now()  # one that OpenEAP has put at an earlier level of the pool says nothing about it


@pytest.mark.parametrize("out, offers, says", [
    (386.8, 2, "The lidar also shows a place where the lake itself runs off, so it can't stand higher than on that day, unless gates or boards hold the water back there."),  # PA00337
    (402.0, 2, ""),  # half a foot, or a foot and a half in a dam of 75 ft: the two are the same level
    (401.0, 3, "The lidar also shows a way out of the reservoir over the ground at 67.4 ft.")])
def test_a_way_out_at_the_lake_and_one_close_to_the_pool(tmp_path, out, offers, says):
    d, _, ev = lidar(tmp_path, SHORE, 53.0, **LOW)
    shape(ev, out)
    E.autofill(d)
    s = pool_of(d)
    assert len(s.suggestions) == offers and (says in s.message if says else "The lidar also" not in s.message)


@pytest.mark.parametrize("record, asks", [
    (dict(surfaceArea=250), False),  # the lake that the lidar shows is the one on record
    (dict(maxStorage=17900), False),  # so is the room above it
    (dict(normalStorage=5000), False),  # the two volumes put the pool where the lake is
    (dict(maxStorage=10740), False),  # one number for both volumes, and the area alone puts it 24.8% of the dam's height higher
    (dict(maxStorage=10740, surfaceArea=400), True),
    (dict(maxStorage=10740, surfaceArea=400, purposes="Recreation; Flood Risk Reduction"), False),  # both numbers are those of the reservoir when a flood has filled it
    (dict(purposes="Flood Risk Reduction"), True),  # two volumes and the area together still say that the lake stood low
    (dict(surfaceArea=None), True),  # so do the volumes alone, because what they leave below that lake goes with its depth
    (dict(surfaceArea=None, normalStorage=7000, maxStorage=9000), False),  # here they leave next to nothing for the ground below it
    (dict(surfaceArea=None, normalStorage=17000, maxStorage=20000), False),  # and here more than fits there
    (dict(surfaceArea=None, maxStorage=10740), False)])  # one number tells nothing by itself
def test_one_number_on_record_does_not_make_the_reservoir_stand_low(tmp_path, record, asks):
    d, _, ev = lidar(tmp_path, SHORE, 53.0, **{**dict(damHeight=75, normalStorage=10740, maxStorage=13600, surfaceArea=391, maxDischarge=0), **record})
    shape(ev)
    if "purposes" in record:
        ev.add(key="nid.purposes", value=record["purposes"], source="USACE National Inventory of Dams", url="https://nid.sec.usace.army.mil/api/dams/MD00046/inventory")
        ev.save()
    E.autofill(d)
    assert (pool_of(d).status == "suggested") is asks and (d.get("dam.normal_pool_elev_ft") == 53.0) is not asks
    if asks and "purposes" in record:
        assert pool_of(d).message.endswith("The inventory names flood control among the purposes of this dam. If the reservoir is kept low for that, the level of the lake in the lidar is the right one. Which one is right?")
    elif asks and record["surfaceArea"]:
        assert "The record gives it 400 acres at normal pool. That fits a level well above" in pool_of(d).message and pool_of(d).suggestions[0].value == pytest.approx(72.8, abs=1.2)
    elif asks:
        s = pool_of(d)
        assert "The record gives it 2,860 acre-feet between the normal pool and the top of the dam. That fits a level well above that lake" in s.message
        assert s.suggestions[0].value == pytest.approx(69.3, abs=1.0) and s.suggestions[0].source == "OpenEAP, worked out from the volumes on record, on the ground that the lidar shows above the lake"
        assert d.get("dam.surface_area_acres") == pytest.approx(242 + 8 * (s.suggestions[0].value - 53), abs=1) and "the ground at the normal pool, 6" in d.sources["dam.surface_area_acres"]
        d.save()  # the area that the project holds now is no witness of its own: the gate names what the record gives
        said = {c.id: c.message for c in stage_intake(Run(Project.load(d.root / "project.yaml"), tmp_path / "out", offline=True)).checks}["intake.normal_pool_assumed"]
        assert "The record gives it 2,860 acre-feet between the normal pool and the top of the dam." in said


def test_a_level_in_the_lidar_that_is_too_low_for_the_volumes_is_not_filled_in(tmp_path):
    """WI00198, without a measured reservoir: 3,500 acre-feet on 819 acres stand 4 ft deep, and the lidar's level gave the lake 3 ft at the dam. The sunny-day flood was a tenth of what the record gives."""
    from openeap.research import reservoir as RS

    d, s, ev = lidar(tmp_path, None, 2.8, damHeight=18, normalStorage=3500, maxStorage=6000, surfaceArea=819, maxDischarge=0)
    assert d.get("dam.normal_pool_elev_ft") is None and s.status == "suggested" and [x.value for x in s.suggestions] == [15.0, 2.8]
    assert "would stand 4 ft deep on average" in s.message and "stood low on the day of the flight" in s.message
    assert Reservoir(Dam(**d.data["dam"])).dam.normal_pool_elev_ft == pytest.approx(15.0, abs=0.1)
    assert RS.tie(ev, Dam(**d.data["dam"])) == (pytest.approx(383.8), "")  # a lake that stood low ties nothing together


def test_what_the_gates_say_where_the_lake_ties_the_levels(tmp_path):
    """The crest in the lidar is not the top of the dam there. So its height over the ground below is not held against the dam's."""
    d, _, ev = lidar(tmp_path, {"water_ft": 386.6})
    ev.add(key="dam.crest_above_toe_ft", value=38.0, units="ft", source="USGS 3DEP lidar (bare earth)", url="https://elevation.nationalmap.gov", origin="derived")
    ev.save()
    d.save()
    gates = lambda: {c.id: c for c in stage_research(Run(Project.load(tmp_path / "project.yaml"), tmp_path / "out", offline=True)).checks}  # noqa: E731
    said = gates()
    c = said["research.auto.datum_offset_ft"]
    assert c.headline == "Offset from the project datum to NAVD88: 316 ft was filled in from official data (USGS 3DEP lidar (bare earth))"  # what the draft's table of decisions shows
    assert "). The lake (386.6 ft NAVD88) stands at the normal pool (70.6 ft), because the river runs over all that the lidar shows of the dam. Confirm it" in c.message
    assert not {"research.height_lower_bound", "research.normal_pool"} & set(said)  # the last: intake.normal_pool_assumed says why the lidar's level is not taken
    d.record("dam.normal_pool_elev_ft", 71.0, "user: record drawings")
    d.save()
    c = gates()["research.normal_pool"]
    assert c.status == Status.INFO and c.message.startswith("The lidar shows the water at 86.0 ft") and c.message.endswith("The project has 71.0 ft.")


def test_volumes_are_not_held_against_a_level_that_openeap_took_itself(tmp_path):
    """CT00364: without a level on record the pool stands at the crest of the open spillway. The volumes would have it 6 ft higher, and the gate said "The lidar was probably flown on a day when the reservoir stood low"."""
    d, _, _ = lidar(tmp_path, None, None, damHeight=40, normalStorage=807, maxStorage=945, surfaceArea=120, maxDischarge=3394, spillwayWidth=50)
    d.save()
    asked = lambda: {c.id: c for c in stage_intake(Run(Project.load(tmp_path / "project.yaml"), tmp_path / "out", offline=True)).checks}  # noqa: E731
    now = asked()
    assert "normal pool, 32.0 ft, or enter the real one: nothing on the record gives it. OpenEAP takes this one: the crest of the lowest open spillway" in now["intake.normal_pool_assumed"].message and "intake.pool_and_volumes" not in now
    d.record("dam.normal_pool_elev_ft", 32.0, "user: record drawings")
    d.save()
    assert "intake.pool_and_volumes" in asked()


@pytest.mark.parametrize("level, asks", [(84.0, False), (85.3, True)])
def test_no_question_for_a_foot_or_two(tmp_path, level, asks):
    """SC01180: 28.6 ft by the lidar and 28.0 by the volumes. A twenty-fifth of the dam's height is less than either way is off by."""
    _, s, _ = lidar(tmp_path, None, level, normalStorage=20500)
    assert (s.status == "suggested") is asks


def test_a_level_in_the_lidar_that_goes_with_the_volumes_or_with_a_clear_line_stays(tmp_path):
    d, s, _ = lidar(tmp_path / "goes", None, 74.0)
    assert d.get("dam.normal_pool_elev_ft") == 74.0 and s.status == "done"
    d, s, _ = lidar(tmp_path / "clear", {"water_ft": 381.0}, 81.0)
    assert d.get("dam.normal_pool_elev_ft") == 81.0 and volumes.look(Dam(**d.data["dam"]))[0].id == "intake.top_volume"


def test_a_small_number_is_written_with_three_digits():
    assert [E._fmt(x) for x in (0.0859, 0.08, 0.5, 0.999, 1.344, 1234.5, 0.0)] == ["0.0859", "0.08", "0.5", "0.999", "1.34", "1,234.5", "0"]
