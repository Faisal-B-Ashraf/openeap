"""The level of the reservoir from which a sunny-day failure starts."""

import re

import pytest
import yaml
from conftest import EX

from openeap import sunny_day as SD
from openeap.expert import context
from openeap.gates import Status
from openeap.guide import engine as E
from openeap.guide import sunny_day as Q
from openeap.hec import session
from openeap.pipeline import Run, stage_breach, stage_hydrology, stage_intake
from openeap.project import BreachConfig, Dam, Outlet, Project
from openeap.research.evidence import EvidenceLog
from test_hec_models import dam, researched  # noqa: F401 - fixtures

DAM = {**yaml.safe_load((EX / "project.yaml").read_text())["dam"], "normal_pool_elev_ft": 28.6}


def asked(d):
    return next((s for s in E.assess(d) if s.req.path == Q.PATH), None)


def ran(path):
    """The gate about the level, the name of the failure, its level and its flood at the dam."""
    run = Run(Project.load(path), path.parent / "out", offline=True)
    stage_intake(run), stage_hydrology(run)
    gate = {c.id: c for c in stage_breach(run).checks}.get("breach.sunny_day.level")
    return gate, *(run.record.get(f"breach.sunny_day.{k}") for k in ("label", "failure_pool_elev_ft", "peak_outflow_cfs"))


def test_a_dam_that_holds_back_floods_can_fail_on_a_dry_day_with_much_more_water(example):
    """Lake Needwood's normal pool holds 600 acre-feet. At the crest of the spillway, up to which a storm fills it, there are six times as many. FEMA P-946 takes the normal pool as the default, Table 6-1 names both."""
    path = example / "project.yaml"
    gate, label, level, peak = ran(path)
    assert label == "Sunny-day (fair weather) piping failure at normal pool" and level == pytest.approx(28.63, abs=0.01)
    assert gate.status == Status.SIGNOFF and gate.headline == "Approve that the sunny-day failure starts from the normal pool, with about 19,300 cfs at the dam: from the spillway's crest it would be 84,100"
    assert "Both are quick estimates, made the same way to compare the two levels. The flood of this plan is the one that HEC-RAS computes." in gate.message
    assert "The normal pool (28.6 ft) is FEMA's default, and the reservoir holds 600 acre-feet there. At the crest of its spillway (51.9 ft) it holds 3,571." in gate.message
    d = E.Draft.load(path)
    s = asked(d)
    assert s.ask and s.status == "suggested" and s.req.choices == ["The normal pool", "The crest of the spillway"] and s.message.startswith("OpenEAP takes the normal pool until you decide.")
    assert "**The normal pool**, 28.6 ft: the reservoir holds 600 acre-feet, and a failure sends about 19,300 cfs down the valley." in s.req.why and "**The crest of the spillway, 51.9 ft**: 3,571 acre-feet and about 84,100 cfs." in s.req.why

    E.answer_pick(d, s.req, 1, "the outlet needs nine days to empty it.")
    d.save()
    s = asked(E.Draft.load(path))
    assert s.status == "done" and s.value == "The crest of the spillway" and s.message == "The sunny-day failure starts from the crest of the spillway, 51.9 ft." and E.note_of(d, s.req) == "the outlet needs nine days to empty it."
    gate, label, level, more = ran(path)
    assert label == "Sunny-day (fair weather) piping failure with the pool at the spillway crest" and level == pytest.approx(51.88) and more > 4 * peak
    assert gate.status == Status.PASS and gate.message.startswith("The sunny-day failure starts with the pool at the spillway crest (51.9 ft), as you decided, with ") and gate.message.endswith("From the normal pool (28.6 ft) it would be about 19,300.")

    E.answer_pick(d, s.req, 0, "")
    d.save()
    gate, label, _, again = ran(path)
    assert gate.status == Status.PASS and gate.message.startswith("The sunny-day failure starts at normal pool (28.6 ft), as you decided, where the reservoir holds 600 acre-feet. At the crest of its spillway (51.9 ft) it holds 3,571.")
    assert label.endswith("at normal pool") and again == peak

    assert "\n\nThis reservoir has much room above its normal pool" in asked(d).req.why
    ev = EvidenceLog.load(path.parent / "research" / "facts.json")
    ev.add(key="nid.purposes", value="Recreation; Flood Risk Reduction", source="USACE National Inventory of Dams", url="https://nid.sec.usace.army.mil/api/dams/MD00046/inventory")
    ev.save()
    d = E.Draft.load(path)
    assert "The inventory names flood control among the purposes of this dam. The reservoir has much room above its normal pool" in asked(d).req.why

    d.record("breach.piping_pool_elev_ft", 65.0, "user: the state asks for a full reservoir")
    d.save()
    gate, label, level, _ = ran(path)
    assert asked(d) is None and gate.status == Status.PASS and label.endswith("with the pool at 65.0 ft") and level == 65.0 and "starts with the pool at 65.0 ft, as you decided, with" in gate.message


def test_the_approval_of_the_breach_ends_when_it_starts_from_another_level(example):
    """The formulas take the width of the breach and its time from the volume. The same 600 acre-feet at another level give the same breach, and a flood that is four times as large."""
    path = example / "project.yaml"

    def breaches(pool):
        y = yaml.safe_load(path.read_text())
        y["dam"]["normal_pool_elev_ft"] = pool
        path.write_text(yaml.safe_dump(y))
        run = Run(Project.load(path), example / "out", offline=True)
        stage_intake(run), stage_hydrology(run)
        return run.signoffs, next(c for c in stage_breach(run).checks if c.id == "breach.sunny_day.selection")

    log, c = breaches(11.54)
    log.record(c.id, "approve", "Test Engineer, PE", value=c.value)
    log, c = breaches(11.54)
    assert log.approved(c.id, c.value)
    log, c = breaches(28.63)
    assert re.search(r"Since then the peak \(cfs\) went from 4,\d{3} to 19,\d{3} and the failure elevation \(ft\) went from 11\.54 to 28\.63, so it needs a new look", log.lapsed(c))


def test_hec_ras_starts_from_that_level_and_no_check_wonders_about_it(dam):  # noqa: F811
    y = yaml.safe_load(dam.path.read_text())
    y["dam"]["outlets"][0]["crest_elev_ft"] = 44.0
    for choice, level, why in ((None, 30.0, "Just under normal pool,"), ("spillway crest", 44.0, "Just under the spillway crest,")):
        y["breach"] = {"sunny_day_from": choice} if choice else {}
        dam.path.write_text(yaml.safe_dump(y))
        run = dam.hms_run(dam())
        v = session.sheet(run, "ras").var("sunny_day_trigger_ft")
        assert v.suggested == pytest.approx(level - 0.1) and v.why.startswith(why)
        k = context.from_run(run, "sunny_day")["dam"]
        assert k["fails_from_ft"] - k["pool_ft"] == pytest.approx(level - 30.0)


def test_nobody_is_asked_where_the_level_makes_little_difference(tmp_path):
    """A dam that stores water stands full to its spillway all year."""
    for change in ({"normal_storage_acft": 5200, "normal_pool_elev_ft": 51.88}, {"normal_storage_acft": 2900, "normal_pool_elev_ft": 48.0}, {"dam_type": "other"}):
        d = {**DAM, **change}
        assert not (v := SD.look(Dam(**d), BreachConfig())) or not v.matter, change
        p = tmp_path / "project.yaml"
        p.write_text(yaml.safe_dump({"project": {"name": "Full"}, "dam": d, "sources": {}}))
        assert asked(E.Draft.load(p)) is None
    v = SD.look(Dam(**{**DAM, "dam_type": "concrete_gravity"}), BreachConfig())  # a wall that holds back floods
    assert v.matter and v.cfs[1] == pytest.approx(3.1 * v.cfs[0], rel=0.02)
    assert SD.look(Dam(**{**DAM, "normal_pool_elev_ft": 0.0, "normal_storage_acft": 0.0}), BreachConfig()).cfs[0] == 0.0  # a reservoir that is empty between the storms has no flood to give


def test_the_emergency_spillway_is_the_one_with_that_name():
    """A pipe's inlet can have a second opening above the normal pool. The lowest of them is not the spillway of last resort when another one is named so."""
    out = lambda **levels: [Outlet(name=k.replace("_", " "), crest_elev_ft=v, length_ft=10) for k, v in levels.items()]  # noqa: E731
    dam = Dam(**{**DAM, "outlets": out(Riser=28.6, Riser_upper_opening=33.0, Auxiliary_spillway=52.0)})
    assert SD.emergency(dam).crest_elev_ft == 52.0
    assert SD.emergency(Dam(**{**DAM, "outlets": out(Riser=28.6, Upper_weir=33.0, Grass_channel=52.0)})).crest_elev_ft == 33.0
    assert SD.emergency(Dam(**{**DAM, "outlets": out(Riser=28.6)})) is None
    assert SD.emergency(Dam(**{**DAM, "outlets": out(Emergency_spillway=64.5)}), below_ft=1.0) is None
    assert SD.start(dam, BreachConfig(sunny_day_from="spillway crest")) == 52.0 and SD.start(dam, BreachConfig(sunny_day_from="normal pool")) == SD.start(dam, BreachConfig()) == 28.6
