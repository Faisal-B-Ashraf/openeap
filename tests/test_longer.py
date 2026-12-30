"""A model that ends too early: how little the dam's failure may still add where a study ends, how much longer the model has to be, and the run that goes there after the user's yes."""

import json
import re
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest
import yaml
from click.testing import CliRunner

sys.path.insert(0, str(Path(__file__).parent))
import fake_ras  # noqa: E402
import test_research as TR  # noqa: E402
from test_doctor import page, ran  # noqa: E402, F401
from test_hec_models import PROG, dam, fake, researched  # noqa: E402, F401 - the fixtures

from openeap.cli import main  # noqa: E402
from openeap.expert import cards, doctor, fixes  # noqa: E402
from openeap.expert.finding import Finding  # noqa: E402
from openeap.gates import Status  # noqa: E402
from openeap.guide import engine, lookup  # noqa: E402
from openeap.hec import ground, hms_model, lengthen, longer, programs, ras_model, ras_scene, session, timing  # noqa: E402
from openeap.hec.hms_model import HecError  # noqa: E402
from openeap.hec.large_river import LargeRiver  # noqa: E402
from openeap.hec.river_end import RiverEnd  # noqa: E402
from openeap.pipeline import stage_hydraulics  # noqa: E402
from openeap.research import sources  # noqa: E402

FETCH = ground.fetch


def river(miles, share=0.5, wide=1000.0, every=0.5):
    """The quick flood of a river: what the failure brings falls off down the river, and the storm's flood under it stays."""
    at = np.arange(every, miles + 0.01, every)
    storm = 10_000.0
    brings = storm * share / (1 - share) * np.exp(-0.2 * at)
    return [dict(river_mile=float(m), q_cfs=float(storm + b), breach_cfs=float(b), depth_ft=float(0.2 * (storm + b) ** 0.45), left_ft=wide / 2, right_ft=wide / 2) for m, b in zip(at, brings)]


def facts(buildings=(), failed="", looked=True, **more):
    """What research knows about the river. buildings: (river mile of the half mile, count, people)."""
    have = {"downstream.buildings": [dict(river_mile=m + 0.2, count=n, population=who) for m, n, who in buildings] or None, **more}
    return NS(first=lambda k: have.get(k), get=lambda k: [NS(value=have[k])] if have.get(k) or k == "downstream.buildings" and looked and not failed else [],
              failed=lambda: {"downstream.buildings": failed} if failed else {}, log=[failed] if failed else [])


# ------------------------------------------------------------------ how little is enough


@pytest.mark.parametrize("adds, buildings, hours, wide, ft, says", [
    (4.0, [(5.5, 2, 6)], 3.0, 1000, 2.0, "open country: 2 buildings stand in the flood's way there, and the flood needs 3:00 hours"),
    (4.0, [(5.5, 40, 90)], 3.0, 1000, 1.0, "40 buildings stand in the flood's way in the half mile from river mile 5.5 on. That is as close as in a town (200 and more to the square mile)"),
    (4.0, [(5.5, 40, 90)], 3.0, 5280, 2.0, "open country"),  # the same homes on a flood a mile wide
    (4.0, [(5.5, 24, 60)], 3.0, 200, 2.0, "open country"),  # and in a gorge, where a quarter of a mile counts
    (4.0, [(3.5, 40, 90)], 3.0, 1000, 2.0, "no building stands in the flood's way there. Take 1 ft"),  # a town that the maps show already
    (4.0, [(5.5, 1, 3)], 0.7, 1000, 1.0, "1 building stands in the flood's way, and the flood comes to the end of the model 42 minutes after the dam begins to fail"),
    (4.0, [(3.5, 1, 3)], 0.7, 1000, 2.0, "no building stands"),  # nobody there to be warned
    (0.9, [(5.5, 90, 200)], 0.7, 1000, 2.0, ""),  # either way the study may end here
])
def test_one_foot_near_towns_and_where_there_is_no_time_to_warn_and_two_in_open_country(adds, buildings, hours, wide, ft, says):
    got, why = longer.suggested(facts(buildings), river(15, wide=wide), longer.End(5.0, adds, hours))
    assert got == ft and says in why and bool(why) == bool(says)


def test_openeap_takes_the_smaller_number_where_it_does_not_know_who_lives_further_down():
    end = longer.End(5.0, 4.0, 3.0)
    for ev, seen, says in ((None, 15, "nobody has looked the river below the dam up"), (facts([(3.0, 1, 1)]), 5.2, "it has looked down to river mile 5.0 so far"), (facts(looked=False), 15, "")):
        ft, why = longer.suggested(ev, river(seen), end)
        assert ft == 1.0 and "OpenEAP does not know who lives further down" in why and says in why and "the smaller of the two numbers" in why


def test_the_users_own_number_goes_first_and_openeaps_reason_stays_beside_it():
    run = lambda own=None, file=2.0: NS(evidence=lambda: facts([(5.5, 40, 90)]), project=NS(end_rise_ft=own), limits={"hydraulics": {"incremental_rise_ft_significant": file}})  # noqa: E731
    end, secs = longer.End(5.0, 1.6, 3.0), river(15)
    of = lambda *a, ft=None: longer.limit(run(*a), end, secs, ft)  # noqa: E731
    assert (of().ft, of().users) == (1.0, False) and (of(1.0).ft, of(1.0).users) == (1.0, False)
    assert (of(2.0).ft, of(2.0).own, of(2.0).users) == (2.0, 1.0, True) and "as close as in a town" in of(2.0).why
    assert of(None, 0.5).ft == 0.5 and of(1.5, 0.5).ft == 1.5 and of(1.5, 0.5, ft=2.0).ft == 2.0  # a limits file of their own, the project's number before that, and what is picked on the page before both
    x = longer.Longer(end, of(2.0))
    assert not x.still and "This project goes by 2 ft. OpenEAP would take 1 ft. Further down" in x.rule and longer.Longer(end, of()).still == ["the dam's failure still raises the design flood by 1.6 ft"]


# ------------------------------------------------------------------ the incremental rise


def runs(rise, sunny=None, at=None, depth=8.0):
    at = at or [0.0, 1.0, 2.0, 3.0]
    rows = lambda add: [dict(river_mile=m, peak_wse_ft=100.0 - m + a, max_depth_ft=depth, arrival_hr=0.5 + m, peak_flow_cfs=5e4) for m, a in zip(at, add)]  # noqa: E731
    out = {"sdf": rows(rise), "sdf_no_breach": rows([0.0] * len(at))}
    if sunny is not None:
        out["sunny_day"] = [dict(x, arrival_hr=0.4 + x["river_mile"] if s >= 1 else None, rise_ft=s) for x, s in zip(rows(sunny), sunny)]
    return out


def test_the_incremental_rise_is_named_with_where_it_gets_small():
    rise = longer.rises(runs([6.0, 2.5, 1.5, 0.4]))
    assert [m for m, _ in rise] == [0.0, 1.0, 2.0, 3.0] and [x for _, x in rise] == pytest.approx([6.0, 2.5, 1.5, 0.4])
    assert (longer.under(rise, 2.0), longer.under(rise, 1.0), longer.under(rise, 0.3), longer.under(rise, 9.0), longer.under([], 1.0)) == (2.0, 3.0, None, 0.0, None)
    assert longer.falls(rise) == ("The dam's failure raises the design flood by up to 6.0 ft, right below the dam. This incremental rise is 2 ft or less from river mile 2.0 on and 1 ft or less from river mile 3.0 on. "
                                  "At river mile 3.0, where the model ends, it is 0.4 ft.")
    assert " This incremental rise is 1 ft or less from river mile 2.0 on. At" in longer.falls(longer.rises(runs([6.0, 2.5, 0.9, 0.4])))  # both limits at one mile: said once
    up = longer.rises(runs([1.5, 6.0, 0.5, 3.0]))  # a rise that comes back counts up to its last place
    assert longer.under(up, 2.0) is None and "at river mile 1.0" in longer.falls(up) and "or less" not in longer.falls(up) and longer.falls(up).endswith("it is still 3.0 ft.")
    assert longer.rises({"sdf": runs([1, 1, 1, 1])["sdf"]}) == [] and longer.falls([]) == ""
    assert longer.falls(longer.rises(runs([0.0, 0.01, 0.0, -0.02]))) == "The dam's failure raises the design flood nowhere by as much as 0.1 ft."


def test_what_the_floods_still_do_at_the_end_of_a_model():
    e = longer.end_of(runs([6.0, 2.5, 1.5, 1.2], sunny=[9.0, 5.0, 3.0, 2.4]))
    assert (e.mile, e.after_hr, e.sunny, e.sunny_ft, e.depth_ft) == (3.0, 3.5, True, 2.4, 8.0) and e.adds_ft == pytest.approx(1.2)
    assert longer.end_of(runs([6, 2, 1, 1], sunny=[9, 5, 3, 0.6])).sunny is False
    one = runs([6, 2, 1, 1], sunny=[9, 5, 3, 2])
    assert longer.end_of({k: v for k, v in one.items() if k != "sdf_no_breach"}).adds_ft is None and longer.end_of({"sdf_no_breach": one["sdf_no_breach"]}) is None
    x = longer.Longer(e, longer.Limit(1.0, ""))
    assert x.still == ["the dam's failure still raises the design flood by 1.2 ft", "the sunny-day flood still raises the river by 2.4 ft"]
    old = dict(one["sunny_day"][-1])
    old.pop("rise_ft")  # results of an older version do not say by how much
    assert "by 1 ft or more" in longer.Longer(longer.end_of({"sunny_day": [old]}), longer.Limit(2.0, "")).still[0]


# ------------------------------------------------------------------ how long


def test_the_new_length_is_where_the_rise_gets_small_with_some_room():
    secs = river(15)
    m, adds = longer._shape(secs, False)
    now, end = float(np.interp(3.0, m, adds)), 3.0
    true = float(m[np.flatnonzero(adds > 2.0)[-1] + 1])  # HEC-RAS agrees with the quick flood here
    got = longer.offer(secs, longer.End(end, now), 2.0)
    assert got.look_mi is None and not got.until and true < got.to_mi <= 3 + 1.25 * (true - 3) + 1.0
    all_, half = (longer.offer(secs, longer.End(end, now / x), 1.0).to_mi for x in (1, 2))  # HEC-RAS finds half of it, so it gets small sooner
    assert 3.5 <= half < all_ and got.to_mi < all_
    assert longer.offer(secs, longer.End(end, 1.9), 2.0) is None and longer.offer(secs, longer.End(end, None), 2.0) is None
    assert got.to_mi * 2 == int(got.to_mi * 2) and got.guess_mi is None


def test_where_the_flood_goes_on_for_long_the_offer_is_only_a_step_and_says_so():
    secs, end = river(40), longer.End(3.0, 50.0)
    got = longer.offer(secs, end, 1.0)
    assert got.to_mi == 10.0 and got.guess_mi > 20 and got.look_mi is None  # never more than three times the last length and a mile
    x = longer.Longer(end, longer.Limit(1.0, ""), got, seen_mi=40.0)
    assert f"down to about river mile {got.guess_mi:g} in the end. From a model of 3 miles such a guess is rough. The next one goes down to mile 10" in x.way and "long enough" not in x.way
    big = LargeRiver("the Savannah River", 15.1, 15.5, 7127.0, 9265.0, 1000.0)
    assert longer.offer(secs, end, 1.0, big).guess_mi == 15.5  # it ends there in any case
    assert longer.offer(river(12), end, 1.0, last=True) == longer.Offer(10.0, guess_mi=12.0) and longer.offer(river(10), end, 1.0, last=True) == longer.Offer(10.0)


def test_a_sunny_day_flood_that_goes_on_makes_the_model_longer_too():
    secs = river(60)
    calm, goes_on = longer.End(8.0, 0.5), longer.End(8.0, 0.5, None, True, 3.0, 9.0)
    assert longer.offer(secs, calm, 2.0) is None
    far = longer.offer(secs, goes_on, 2.0)
    assert 9 < longer.offer(secs, longer.End(8.0, 0.5, None, True, 1.5, 9.0), 2.0).to_mi < far.to_mi < 25
    assert longer.offer(secs, longer.End(8.0, 0.5, None, True, None, 3.0), 2.0) == far  # results that do not say the rise: the depth stands for it


def test_the_river_is_looked_at_further_down_where_the_model_needs_it():
    got = longer.offer(river(5), longer.End(5.0, 6.0), 1.0)
    assert got.to_mi > 5 and got.look_mi == longer.further(got.to_mi) >= got.to_mi + 1
    assert [longer.further(x) for x in (9.5, 15.0, 30.0, 95.0)] == [11.0, 17.0, 33.0, 100.0]
    near = longer.offer(river(15), longer.End(14.7, 1.3), 1.0)  # the river looked at is through before the rise is small
    assert near.look_mi and near.to_mi > 15
    assert longer.offer(river(100, every=1.0), longer.End(99.8, 9.0), 1.0) is None  # as far as OpenEAP looks


def test_a_longer_model_ends_at_a_large_river_or_where_the_river_itself_ends():
    secs, end = river(15), longer.End(3.0, 8.0)
    big = LargeRiver("the Savannah River", 6.1, 6.5, 7127.0, 9265.0, 1000.0)
    got = longer.offer(secs, end, 1.0, big)
    assert (got.to_mi, got.look_mi, got.until) == (6.5, None, "where the stream runs into the Savannah River")
    assert longer.offer(secs, longer.End(6.4, 8.0), 1.0, big).until == ""  # it ends there already, and the flood is too large for that river
    sea = RiverEnd(8.0, tidal_from=7.5, level_ft=3.0)
    assert longer.offer(secs, end, 1.0, None, sea).to_mi == 8.0 and "the sea" in longer.offer(secs, end, 1.0, None, sea).until
    hill = longer.offer(river(5), longer.End(3.0, 8.0), 1.0, last=True)
    assert (hill.to_mi, hill.look_mi) == (5.0, None) and longer.offer(river(5), longer.End(5.0, 8.0), 1.0, last=True) is None


# ------------------------------------------------------------------ the gate, the troubleshooter and the command


@pytest.fixture(autouse=True)
def small_on_a_sunny_day(monkeypatch):
    """A sunny-day flood that is small enough where the model of the made-up dam ends, so that the design flood alone decides."""
    monkeypatch.setitem(fake_ras.DEEP, "sunny_day", 8.0)


def test_the_gate_says_what_the_failure_still_adds_and_how_to_go_on(dam, fake):  # noqa: F811
    run = ran(dam)
    rep = stage_hydraulics(run)
    c, far = next(c for c in rep.checks if c.id == "hydraulics.model_end"), longer.now(run)
    assert c.status == Status.WARN and c.headline == "The model ends too early" and c.reference == longer.REFERENCE and c.expected == "<= 1 ft"
    assert "the dam's failure still raises the design flood by 3.8 ft" in c.message and f"--to-mile {far.offer.to_mi:g}" in c.message and longer.RULE in c.message and far.offer.look_mi == 11.0
    val = lambda k: run.record.get(f"ras.incremental_rise.{k}")  # noqa: E731
    assert val("most_ft") == pytest.approx(7.92) and val("at_the_end_ft") == pytest.approx(3.8, abs=0.05) and val("2_ft_or_less_from_mi") is None
    f, = doctor.with_fixes([Finding("river_too_short", "check", "It ends too early.", numbers={"mile": far.end.mile})], doctor.desk(run))
    first = f.question.options[0]
    assert "Look further down the river" in first.label and cards.to_mile(first) == far.offer.to_mi
    before = dam.path.read_text(encoding="utf-8")
    assert cards.answer(dam.path, run, f, first) == ([f"{first.label}."], "ras") and dam.path.read_text(encoding="utf-8") == before  # the run itself makes the model longer


def test_with_a_larger_number_of_the_users_own_the_study_may_end_there(dam, fake):  # noqa: F811
    ran(dam)
    y = yaml.safe_load(dam.path.read_text())
    dam.path.write_text(yaml.safe_dump({**y, "end_rise_ft": 4.5}))
    run = dam.hms_run(dam())
    c = next(c for c in stage_hydraulics(run).checks if c.id == "hydraulics.model_end")
    assert c.status == Status.PASS and "This project goes by 4.5 ft. OpenEAP would take 1 ft." in c.message and "3.8 ft" in c.message and c.expected == "<= 4.5 ft"
    assert not [f for f in doctor.look(run) if f.id == "river_too_short"]
    dam.path.write_text(yaml.safe_dump({**y, "end_rise_ft": 40}))
    with pytest.raises(Exception, match="end_rise_ft"):
        dam()


def test_a_longer_model_of_a_river_that_is_known_so_far_down_is_only_a_change_on_the_list(dam, fake, monkeypatch):  # noqa: F811
    session.edit(dam.path, dam.hms_run(dam()), "ras", {"length_mi": 1.5})
    run = ran(dam)
    far = longer.now(run)
    assert far.end.mile == pytest.approx(1.5, abs=0.1) and far.offer.to_mi > 1.5  # the last place with results stands a little above the end
    monkeypatch.setattr(lookup, "run_research", lambda *a, **k: pytest.fail("the river is known"))
    way = lengthen.plan(run, 2.5)
    r = lengthen.ready(dam.path, way, str, offline=True)
    assert way.look_mi is None and session.sheet(r, "ras").get("length_mi") == 2.5 and ras_model.current(dam.hms_run(dam()))[1]
    said = doctor.log(r)[-1]
    assert said["problem"] == "river_too_short" and "The model ends too early. At river mile 1.4" in said["says"]
    lengthen.ready(dam.path, lengthen.plan(r, 2.7), str, offline=True)
    assert "length_mi" not in yaml.safe_load(dam.path.read_text())["models"]["ras"]  # OpenEAP's own length again


# ------------------------------------------------------------------ the look further down the river


def test_a_look_up_from_the_terminal_brings_the_project_along(dam, monkeypatch):  # noqa: F811
    """The setup page would do it the next time it opens, and HEC-RAS results made in between would count as out of date."""
    from openeap.research import collect

    monkeypatch.setattr(collect, "collect", lambda *a, **k: None)  # the river is looked at 2.7 miles down
    far = {"name": "Far Rd crossing", "kind": "road crossing", "river_mile": 9.0, "latitude": 39.0, "longitude": -79.0}
    for how, stays in ((f"research: an older look ({engine.AUTO} 2026-01-01)", False), ("user", True)):
        draft = engine.Draft.load(dam.path)
        draft.sources.clear()
        draft.record("downstream", [far], how)
        draft.save()
        said = CliRunner().invoke(main, ["research", str(dam.path)]).output
        names = [x["name"] for x in yaml.safe_load(dam.path.read_text())["downstream"]]
        assert ("Far Rd crossing" in names) is stays and ("Brought up to date in the project" in said) is not stays and names, said[-600:]


@pytest.fixture
def short(dam, monkeypatch):  # noqa: F811
    """The test dam with its river looked at for a mile and a half. The public services answer when OpenEAP looks further."""
    monkeypatch.delenv("OPENEAP_OFFLINE", raising=False)  # a computer that runs the tests can have it set
    http, real = TR.FakeHttp(), lookup.run_research

    def look(draft, none=None, printer=print, only=None):
        with monkeypatch.context() as m:
            m.setattr(ground, "fetch", FETCH)  # the stand-in of the model's tests would make a grid of 10 ft of the whole watershed
            return real(draft, http, printer, only)

    monkeypatch.setattr(lookup, "run_research", look)
    monkeypatch.setattr(sources, "Http", lambda: http)  # the land cover along the river
    d = engine.Draft.load(dam.path)
    d.record("reach_mi", 1.5, "test")
    d.save()
    lookup.run_research(d, printer=str)
    assert ras_scene.Reach.of(dam()).length_mi < 1.6
    return dam


def test_openeap_looks_further_down_the_river_and_asks_about_what_it_finds_there(short):
    """Lower Mill Dam stands at river mile 2.1. Whether it fails with the flood is the user's to say, before anything runs."""
    run = short.hms_run(short())
    way = lengthen.plan(run, 2.5)
    assert way.look_mi == 4.0 and way.exactly
    with pytest.raises(lengthen.Asks) as e:
        lengthen.ready(short.path, way, str)
    assert "Would the flood take" in str(e.value) and "LOWER MILL DAM (NID XX00002)" in str(e.value) and "goes down to river mile 2.5 now" in str(e.value) and "Then start the run on the page HEC models" in str(e.value)
    r, d = short(), engine.Draft.load(short.path)
    session.prepare(r)
    assert ras_scene.Reach.of(r).length_mi > 2.6 and session.sheet(r, "ras").get("length_mi") == 2.5 and d.get("reach_mi") == 4.0 and d.sources["reach_mi"] == lengthen.WHO
    assert lengthen.said(r) == "OpenEAP knows the river down to mile 2.7 now, and the HEC-RAS model goes down to mile 2.5."
    again = lengthen.ready(short.path, lengthen.plan(r, 2.6), str)  # the river is known now, and its dam is not new any more
    assert session.sheet(again, "ras").get("length_mi") == 2.6


def test_a_dam_that_the_user_has_seen_before_is_not_asked_about_again(short):
    way = lengthen.plan(short.hms_run(short()), 2.5)
    way.decided.add("XX00002")
    assert session.sheet(lengthen.ready(short.path, way, str), "ras").get("length_mi") == 2.5


@pytest.mark.parametrize("fails", ["no answer", "no further"])
def test_a_look_that_comes_to_nothing_leaves_the_project_as_it_was(short, monkeypatch, fails):
    run = short.hms_run(short())
    facts_, was = short.path.parent / "research" / "facts.json", short.path.read_bytes()
    kept = facts_.read_bytes()

    def look(draft, none=None, printer=print, only=None):
        facts_.write_text("{}" if fails == "no answer" else facts_.read_text())
        if fails == "no answer":
            raise TimeoutError("timed out")

    monkeypatch.setattr(lookup, "run_research", look)
    with pytest.raises(HecError, match="could not look further down the river") as e:
        lengthen.ready(short.path, lengthen.plan(run, 2.5), str)
    assert not isinstance(e.value, lengthen.Asks) and "The project is as it was before" in str(e.value) and ("no further" in str(e.value)) == (fails == "no further")
    same = short.path.read_bytes() == was, facts_.read_bytes() == kept  # pytest would take gigabytes to show how two long files differ
    assert same == (True, True)
    with pytest.raises(HecError, match="needs the internet"):
        lengthen.ready(short.path, lengthen.plan(run, 2.5), str, offline=True)
    same = short.path.read_bytes() == was
    assert same


def test_openeaps_own_guess_may_get_shorter_with_what_it_finds_and_the_users_length_stays(dam, fake, monkeypatch):  # noqa: F811
    run = ran(dam)
    now = longer.now(run)
    for exactly, to in ((True, 2.6), (False, 2.2)):
        monkeypatch.setattr(longer, "now", lambda r, ft=None: NS(offer=longer.Offer(2.2), end=now.end))
        assert lengthen._length(run, lengthen.Way(2.6, 4.0, exactly)) == to
    monkeypatch.setattr(longer, "now", lambda r, ft=None: NS(offer=longer.Offer(9.0), end=now.end))
    assert lengthen._length(run, lengthen.Way(8.0, 11.0, False)) == 2.7  # never longer than the river that the look found


def test_no_model_goes_further_than_the_river_itself(dam, monkeypatch):  # noqa: F811
    run = dam.hms_run(dam())
    assert longer.before(run, 2.7).offer.to_mi == 9.5 and (longer.before(run, 1.5).offer.to_mi, longer.before(run, 1.5).offer.look_mi) == (5.5, 7.0)
    monkeypatch.setattr(ras_scene.Reach, "last", property(lambda self: True))
    assert longer.before(run, 2.7) is None
    monkeypatch.setattr(ras_scene.Reach, "no_further", property(lambda self: "The river ends in the sea there"))
    with pytest.raises(HecError, match="There is no river to model down to mile 9. The river ends in the sea there, at river mile 2.7"):
        lengthen.plan(run, 9.0)


def test_one_command_looks_further_and_runs_what_has_to_run_again(short, fake, monkeypatch):
    """New side streams further down make HEC-HMS's results out of date, so it runs again before HEC-RAS."""
    y = yaml.safe_load(short.path.read_text())
    y["cascade_dams"] = {"XX00002": {"include": False}}  # the user knows of the mill dam already
    short.path.write_text(yaml.safe_dump(y))
    ran(short)
    began = []

    def hms(run, say, prog):
        began.append("hms")
        short.hms_run(run)
        return hms_model.current(run)[0]

    real = ras_model.run_model
    monkeypatch.setattr(programs, "find_hms", lambda: PROG)
    monkeypatch.setattr(programs, "find_ras", lambda: PROG)
    monkeypatch.setattr(hms_model, "run_model", hms)
    monkeypatch.setattr(ras_model, "run_model", lambda run, say, prog, http=None: (began.append("ras"), real(run, say, prog, http=object()))[1])
    done = short.path.parent / "done.json"
    r = CliRunner().invoke(main, ["models", str(short.path), "--to-mile", "2.5", "--done-file", str(done)])
    assert r.exit_code == 0 and began == ["hms", "ras"] and json.loads(done.read_text())["ok"], r.output
    assert "a look further down the river, then HEC-HMS and HEC-RAS" in r.output and "Looking further down the river" in r.output and "OpenEAP knows the river down to mile 2.7 now" in r.output
    p = json.loads((short.path.parent / "out" / "hec" / session.PROGRESS).read_text())
    assert p["steps"][0]["key"] == timing.FURTHER and p["ok"]
    assert longer.now(short()).end.mile == pytest.approx(2.5, abs=0.05)


def test_the_command_says_what_the_run_waits_for(short, fake, monkeypatch):
    short.hms_run(short())
    monkeypatch.setattr(programs, "find_hms", lambda: PROG)
    monkeypatch.setattr(programs, "find_ras", lambda: PROG)
    done = short.path.parent / "done.json"
    r = CliRunner().invoke(main, ["models", str(short.path), "--to-mile", "2.5", "--done-file", str(done)])
    d = json.loads(done.read_text())
    assert r.exit_code != 0 and not d["ok"] and d["asks"] and "LOWER MILL DAM (NID XX00002)" in d["error"] and not fake
    job = short.path.parent / "out" / "hec" / "job"
    job.mkdir(parents=True, exist_ok=True)
    (job / "job.json").write_text(json.dumps({"pid": 1, "what": "ras", "started": time.time() - 60}))
    (job / "done.json").write_text(json.dumps(d))
    assert session.state(short.path.parent / "out")["asks"] == d["ended"]


# ------------------------------------------------------------------ on the pages


def test_the_first_way_out_of_a_model_that_ends_too_early_is_the_computed_length(dam):  # noqa: F811
    session.edit(dam.path, dam.hms_run(dam()), "ras", {"length_mi": 1.2})
    desk, f = doctor.desk(dam.hms_run(dam())), Finding("river_too_short", "check", "It ends too early.", numbers={"mile": 1.2})
    ways = lambda *o: fixes.ways(f, replace(desk, end=longer.Longer(longer.End(1.2, 4.0), longer.Limit(2.0, ""), *o, seen_mi=2.7)))  # noqa: E731
    a, b = ways(longer.Offer(2.0))[:2]
    assert a.changes == {"ras": {"length_mi": 2.0}} and b.changes == {"ras": {"length_mi": None}}  # that many miles, or the whole river that OpenEAP has looked at
    assert "ends where the stream runs into the Savannah River" in ways(longer.Offer(2.3, until="where the stream runs into the Savannah River"))[0].effect
    look = ways(longer.Offer(6.0, 7.0))[0]
    assert look.changes == {"run": {"to_mile": 6.0}} and "It looks 7 miles down first" in look.effect


SCRIPT = """
from pathlib import Path
import streamlit as st
from openeap import web_longer
from openeap.hec import session as HS
from openeap.pipeline import Run, stage_hydraulics
from openeap.project import Project
path = Path(st.session_state["file"])
run = Run(Project.load(path), path.parent / "out", offline=True)
HS.prepare(run)
stage_hydraulics(run)
web_longer.box(path, run, st.session_state.get("busy", False))
"""
words = lambda at: "\n".join(x.value for kind in (at.markdown, at.caption, at.info, at.warning, at.error) for x in kind)  # noqa: E731
button = lambda at, key: next((b for b in at.button if b.key == key), None)  # noqa: E731


@pytest.fixture
def shown(dam, fake, monkeypatch):  # noqa: F811
    """The box on the review page over a finished run, and what its button starts."""
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    ran(dam)
    began = []
    monkeypatch.setattr(session, "start", lambda path, what, outdir=None, again=False, to_mile=None: began.append((what, to_mile, engine.Draft.load(path).get("end_rise_ft"))))

    def show(**state):
        at = AppTest.from_string(SCRIPT, default_timeout=90)
        at.session_state["file"] = str(dam.path)
        for k, v in state.items():
            at.session_state[k] = v
        return at.run()

    show.began, show.path = began, dam.path
    return show


def test_the_review_page_offers_the_longer_run_with_its_length_filled_in(shown):
    at = shown()
    assert not at.exception, at.exception
    said = words(at)
    assert "**The incremental rise down the river**" in said and "up to 7.9 ft, right below the dam" in said and "OpenEAP does not know who lives further down" in said
    pick, = at.radio
    assert [o for o in pick.options] == ["2 ft, for open country", "1 ft, near towns and where people cannot be warned in time  (OpenEAP suggests this one)"] and pick.value == 1.0
    miles, = at.number_input
    assert miles.value == 9.5 and "It looks 11 miles down first" in said and "All of it takes about" in said and "it stops and asks" in said
    assert "This is a first step" in said and "rough guess for the whole way is mile 14.5" in said and "such guesses" not in said  # three times 2.7 miles are not enough
    button(at, "longer-go").click().run()
    assert not at.exception and shown.began == [("ras", 9.5, None)]


def test_what_the_user_picks_there_counts_from_then_on(shown):
    at = shown()
    at.radio[0].set_value(2.0).run()
    assert not at.exception and at.number_input[0].value < 9.5 and button(at, "longer-ft").label == "Only go by 2 ft from now on" and "about 9 of 10 such guesses" in words(at)
    at.number_input[0].set_value(6.0).run()
    assert "It looks 7 miles down first" in words(at) and "such guesses" not in words(at)  # the user's own length
    button(at, "longer-go").click().run()
    assert shown.began == [("ras", 6.0, 2.0)]
    d = engine.Draft.load(shown.path)
    assert d.get("end_rise_ft") == 2.0 and d.sources["end_rise_ft"].startswith("user: chosen on the page Run and review")


def test_only_the_number_changes_when_the_user_says_so(shown):
    y = yaml.safe_load(shown.path.read_text())
    shown.path.write_text(yaml.safe_dump({**y, "end_rise_ft": 4.5}))
    at = shown()
    assert at.radio[0].options[0] == "4.5 ft, your own number" and at.radio[0].value == 4.5 and not at.number_input and button(at, "longer-go") is None
    assert "so with this number the study may end there" in words(at)
    at.radio[0].set_value(1.0).run()
    assert at.number_input[0].value == 9.5
    button(at, "longer-ft").click().run()
    assert not at.exception and not shown.began and engine.Draft.load(shown.path).get("end_rise_ft") == 1.0


def test_nothing_starts_there_while_a_program_computes(shown):
    at = shown(busy=True)
    assert button(at, "longer-go").disabled and "Its bar stands at the top of this page" in words(at)


def test_the_numbers_stand_behind_the_chart(shown):
    from openeap import web_longer

    at = shown()
    assert not at.dataframe
    at.toggle[0].set_value(True).run()
    t = at.dataframe[0].value
    assert not at.exception and list(t["Incremental rise (ft)"])[-1] == 3.8 and "Sunny-day failure: rise of the river (ft)" in t.columns and len(t) == 12
    holds, fails = (t[f"Dam {x}: highest water (ft, project's datum)"] for x in ("holds", "fails"))
    assert (fails - holds).tolist() == pytest.approx(t["Incremental rise (ft)"].tolist(), abs=0.11)
    top = lambda x: [{"river_mile": 1.0, "peak_wse_ft": x}]  # noqa: E731
    t = web_longer._numbers({"sdf": top(12.34), "sdf_no_breach": top(10.0)}, 500.0)  # the maps give the levels in NAVD88 too
    assert t.to_dict("records") == [{"River mile": 1.0, "Dam holds: highest water (ft, NAVD88)": 510.0, "Dam fails: highest water (ft, NAVD88)": 512.3, "Incremental rise (ft)": 2.3}]
    t = web_longer._numbers({"sunny_day": [{"river_mile": 1.0, "peak_wse_ft": 3.0, "rise_ft": 2.5}]}, None)  # a small dam that is only looked at on a sunny day
    assert t.to_dict("records") == [{"River mile": 1.0, "Sunny-day failure: rise of the river (ft)": 2.5}]


def test_the_sunny_day_flood_is_drawn_where_it_keeps_the_study_from_ending(shown):
    from openeap import web_longer

    said = words(shown())
    assert "The sunny-day flood down the river" not in said  # it raises the river by less than 1 ft where this model ends
    file = shown.path.parent / "out" / "hec" / "ras" / "results" / "profiles.csv"
    t = pd.read_csv(file)
    t.loc[t.scenario == "sunny_day", ["rise_ft", "arrival_hr"]] = [2.4, 1.5]
    t.to_csv(file, index=False)
    at = shown()
    said = words(at)
    assert not at.exception and said.index("The incremental rise down the river") < said.index("The sunny-day flood down the river") and "where the model ends, it is still 2.4 ft" in said
    assert len(at.get("arrow_vega_lite_chart") or at.get("vega_lite_chart")) == 2
    rows = lambda a, b: [{"river_mile": m / 2, "peak_wse_ft": a - m, "rise_ft": b - m} for m in range(4)]  # noqa: E731
    drawn = lambda ft: [x[0].split(" down")[0] for x in web_longer._lines({"sdf": rows(20.0, 9.0), "sdf_no_breach": rows(18.5, 9.0), "sunny_day": rows(9.0, 9.0)}, longer.End(1.5, 1.5, None, True, 6.0), ft)]  # noqa: E731
    assert drawn(1.0) == ["The incremental rise", "The sunny-day flood"] and drawn(2.0) == ["The sunny-day flood", "The incremental rise"]  # the one that alone matters stands first


def test_the_page_says_what_a_run_waits_for_until_something_is_answered(dam, page):  # noqa: F811
    page()
    job, asks = dam.path.parent / "out" / "hec" / "job", "Would the flood take LOWER MILL DAM along?"
    job.mkdir(parents=True)
    now = time.time()
    (job / "job.json").write_text(json.dumps({"pid": 1, "what": "ras", "started": now - 60}))
    (job / "done.json").write_text(json.dumps({"ok": False, "error": asks, "asks": True, "ended": now + 5}))
    at = page()
    assert not at.exception and [w.value for w in at.warning if asks in w.value] == [f"The run waits for your answer. {asks}"] and not [e for e in at.error if "did not finish" in e.value]
    (job / "done.json").write_text(json.dumps({"ok": False, "error": asks, "asks": True, "ended": dam.path.stat().st_mtime - 5}))
    assert not [w for w in page().warning if asks in w.value]


def test_before_the_first_run_the_page_says_that_the_model_may_end_too_early(dam, page, monkeypatch):  # noqa: F811
    page()  # the guided setup fills in what the project does not say yet
    dam.hms_run(dam())
    monkeypatch.setattr(programs, "find_hms", lambda: PROG)
    monkeypatch.setattr(programs, "find_ras", lambda: PROG)
    began = []
    monkeypatch.setattr(session, "start", lambda path, what, outdir=None, again=False, to_mile=None: began.append((what, to_mile)))
    at = page()
    assert not at.exception, at.exception
    assert any("**The model may end too early.**" in x.value and "about 4 ft to the design flood at river mile 2.7" in x.value for x in at.info), [x.value for x in at.info]
    tick = next(c for c in at.checkbox if "down to mile" in c.label)
    assert not tick.value and re.fullmatch(r"Look 11 miles down the river first, and model it down to mile 9\.5", tick.label)
    at = tick.set_value(True).run()
    assert "Looking further down the river" in words(at)
    button(at, "go-ras").click().run()
    assert not at.exception and began == [("ras", 9.5)]
