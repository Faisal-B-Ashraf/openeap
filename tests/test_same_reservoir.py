"""Other dams and dikes that hold the same reservoir: a plan for one dam says so and asks about them."""

from types import SimpleNamespace as NS

import pytest
from test_cascade import reload, river  # noqa: F401
from test_research import LAT, LON, fake_nid

from openeap.eap import build
from openeap.expert.library import clean
from openeap.gates import Status
from openeap.guide import other_dam as O
from openeap.pipeline import stage_research
from openeap.research import dams as DM
from openeap.research import same_reservoir as SR

MI = 1 / 69.0


def lower(**k):
    return NS(**{**dict(nid_id="NJ00159", name="Yards Creek Lower - Main Dam", latitude=LAT, longitude=LON, river="Yards Creek", max_storage_acft=5420.0, normal_storage_acft=5420.0), **k})


def rec(i, name, north=0.0, east=0.0, storage=5420, height=35):
    return dict(nidId=i, name=name, latitude=LAT + north * MI, longitude=LON + east * MI / 0.777, damHeight=height, nidStorage=storage)


MAIN = rec("NJ00159", "YARDS CREEK LOWER - MAIN DAM", height=55)


def test_a_dike_carries_the_dams_own_id_or_an_ending():
    for i in ("NJ00159", "NJ00159S001"):  # both ways stand in editions of the inventory
        v = SR.found(lower(), [rec(i, "YARDS CREEK LOWER - AUXILIARY DIKE", 0.5, 0.5), MAIN], 2)
        assert [(r["name"], r["height_ft"], r["miles"], r["toward"]) for r in v["found"]] == [("YARDS CREEK LOWER - AUXILIARY DIKE", 35.0, pytest.approx(0.71, abs=0.02), "northeast")]
        says, asks = SR.says(v, "Yards Creek Lower - Main Dam")
        assert asks and f"also held by YARDS CREEK LOWER - AUXILIARY DIKE (NID {i}, 35 ft high, 0.71 miles northeast of the dam)." in says and "in all" not in says
    main = SR.found(lower(nid_id="NJ00159S001", name="Yards Creek Lower - Auxiliary Dike"), [MAIN, rec("NJ00159S001", "YARDS CREEK LOWER - AUXILIARY DIKE")])
    assert [r["name"] for r in main["found"]] == ["YARDS CREEK LOWER - MAIN DAM"] and main["found"][0]["toward"] is None  # both at one place on record


def test_a_dam_with_the_same_volume_near_by_holds_the_same_reservoir():
    near = [MAIN, rec("NJ00200", "NORTH DAM", 1.0), rec("NJ00201", "YARDS CREEK LOWER DAM", 0.02), rec("NJ00202", "FAR DAM", 4.0), rec("NJ00203", "OTHER DAM", 1.0, storage=800), rec("NJ00204", "WEST DIKE", 4.0)]
    v = SR.found(lower(), near)
    both = SR.says(SR.found(lower(), [*near[:2], rec("NJ00159S001", "DIKE", 0.5)]), "A")[0]
    assert "held by DIKE (NID NJ00159S001" in both and "NORTH DAM (NID NJ00200, 35 ft high, 1 mile north of the dam) has the same volume on record as this dam, so it may hold the same reservoir too." in both
    assert [r["name"] for r in v["found"]] == ["NORTH DAM", "WEST DIKE"]  # not a second record of the dam itself, nor another reservoir's dam
    assert SR.key(v) == "0;NJ00200;NJ00204" and "WEST DIKE (NID NJ00204, 35 ft high, 4 miles north of the dam) have the same volume on record as this dam, so they may hold the same reservoir." in SR.says(v, "A")[0]


def test_the_count_on_record_alone():
    assert SR.found(lower(), [MAIN], 0) is None and SR.found(lower(), [MAIN]) is None
    says, asks = SR.says(SR.found(lower(), [MAIN], 3), "A")
    assert asks and "counts 3 structures at this reservoir, and OpenEAP found no other one" in says
    says, asks = SR.says(SR.found(lower(), [MAIN], 1), "A")
    assert not asks and "or the count takes in the dam itself" in says
    assert "The dam's record counts 5 structures in all." in SR.says(SR.found(lower(), [MAIN, rec("NJ00159S001", "DIKE", 0.5)], 5), "A")[0]


def test_the_gate_asks_and_the_plan_says_what_it_leaves_out(river):  # noqa: F811
    run = reload(river)
    c = {c.id: c for c in stage_research(run).checks}["research.same_reservoir"]
    assert c.status == Status.SIGNOFF and c.value == "0;XX00001S001" and "TEST DAM DIKE (NID XX00001S001, 30 ft high, 0.28 miles south of the dam)" in c.message and "the failure of Test Dam alone" in c.message
    (_, head), (_, text) = build._same_reservoir_blocks(run)
    assert head == "Other dams and dikes at the same reservoir" and "TEST DAM DIKE" in text and "the failure of Test Dam alone" in text


def test_south_carolinas_ids_have_three_letters(monkeypatch):
    """The national inventory has given every dam there a new ID, such as SCD00549. OpenEAP told whoever typed the old one only that there is no such dam, did not know a new one as an ID where another dam is
    entered by hand, took a dike's ID for that of a dam of its own, and left the ID in a question that goes to an online search."""
    from openeap import cascade
    from openeap.data import nid

    near = {"SCD00549": MAIN | {"nidId": "SCD00549"}, "SCD00550": rec("SCD00550", "LOWER DAM", -1.0, storage=900)}
    fake_nid(monkeypatch, near)
    below, _ = DM.find(lower(nid_id="SCD00549"), [(LON, LAT + 0.001), (LON, LAT - 0.06)], [{"name": "Lower Dam", "longitude": LON, "latitude": LAT - MI}], [], None, 15.0, [])
    assert [r["nid_id"] for r in below] == ["SCD00550"] and DM._base("SCD00549S001") == "SCD00549"
    assert O.NID_ID.fullmatch("scd00549") and O.NID_ID.fullmatch("SCD00549S001") and clean("Is the spillway of SCD00549 too small?") == "Is the spillway of too small?"
    by_hand = NS(cascade_dams={"SCD00550": {"height_ft": 20.0, "storage_acft": 300.0}}, dam=None)
    assert [r["nid_id"] for r in cascade.rows(by_hand, None)] == ["SCD00550"]
    old, wrong, new = (nid._no_record(i, "error 404") for i in ("SC00046", "MD0004", "SCD00549"))
    assert "South Carolina's dams have new IDs with a third letter, such as SCD00549" in old and "three letters in South Carolina" in wrong and "third letter" not in new and "An ID is" not in new


def test_neighbours_in_virginia_are_other_dams(monkeypatch):
    """Its IDs have six digits. By the first five the lower dam was taken for the dam itself, and nobody was asked whether it fails too."""
    near = {"VA059001": MAIN | {"nidId": "VA059001"}, "VA059002": rec("VA059002", "LOWER DAM", -1.0, storage=900), "VA059003": rec("VA059003", "MILL DAM", -2.0, storage=700)}
    fake_nid(monkeypatch, near)
    dam, line = lower(nid_id="VA059001"), [(LON, LAT + 0.001), (LON, LAT - 0.06)]
    below, _ = DM.find(dam, line, [{"name": "Lower Dam", "longitude": LON, "latitude": LAT - MI}], [], None, 15.0, [])
    assert [r["nid_id"] for r in below] == ["VA059002", "VA059003"]
    assert SR.found(dam, list(near.values())) is None
    assert DM._base("VA059001S002") == "VA059001" and DM._base("MD00046S001") == "MD00046" and DM._base(None) == ""
    assert clean("Is the spillway of VA059001S002 too small?") == "Is the spillway of too small?"  # an ID stays in the house when the helper looks something up
    assert O.NID_ID.fullmatch("va059001") and O.NID_ID.fullmatch("MD00046S001") and not O.NID_ID.fullmatch("MD0004")
