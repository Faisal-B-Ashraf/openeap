"""A public service that does not answer at a look-up. What it would have told is then "not known", which is another thing than "there is none", in the gates, in the draft and on the lists of the models."""

import shutil
from pathlib import Path

import pytest
import requests
import yaml
from conftest import EX
from test_research import FakeHttp, fake_nid, make_project

from openeap import net
from openeap.eap import build
from openeap.gates import Status
from openeap.guide import engine as E
from openeap.pipeline import STAGES, Run, run_stages
from openeap.project import Project
from openeap.research import collect as C
from openeap.research import gaps

GONE = "HTTPSConnectionPool(host='example.gov', port=443): Max retries exceeded with url: {}"


class Silent(FakeHttp):
    """The test dam's world with some of its services out of order. out: parts of their addresses."""

    def __init__(self, *out):
        super().__init__()
        self.out = out


def _asks(method):
    def ask(self, url, *a, **k):
        if any(x in url for x in self.out):
            raise requests.ConnectionError(GONE.format(url))
        return getattr(FakeHttp, method)(self, url, *a, **k)

    return ask


for _m in ("get_json", "post_json", "get_bytes", "get_text", "post_body"):
    setattr(Silent, _m, _asks(_m))


@pytest.fixture
def plan(tmp_path, monkeypatch):
    """The test dam looked up while some services are out of order, then drafted. Gives what the gates say, the draft and the facts."""

    def go(*out, nid=True):
        fake_nid(monkeypatch)
        if not nid:
            from openeap.data import nid as inventory

            def no_answer(*a, **k):
                raise requests.ConnectionError(GONE.format("nid"))

            monkeypatch.setattr(inventory, "query_nearby", no_answer)
        make_project(tmp_path)
        f = tmp_path / "project.yaml"
        y = yaml.safe_load(f.read_text())
        shutil.copy(EX / "inputs" / "atlas14_39.114_-77.1295.csv", tmp_path / "atlas14.csv")
        y["hydrology"] = dict(pmp_24hr_in=20.0, pmp_source="test", lag_hr=1.5, curve_number=75, timestep_min=5, atlas14_csv="atlas14.csv", hazard_profile="fema_p94")
        y["dam"]["outlets"] = [dict(name="Spillway", crest_elev_ft=30, length_ft=120, coefficient=3.0, source="test")]
        f.write_text(yaml.safe_dump(y))
        run = Run(Project.load(f), tmp_path / "out", offline=True)
        C.collect(run.project, run.evidence(), Silent(*out), printer=lambda s: None)
        run.evidence().save()
        run = Run(Project.load(f), tmp_path / "out", offline=True)
        gates = {c.id: c for r in run_stages(run, STAGES, False) for c in r.checks}
        return gates, (tmp_path / "out" / "EAP_draft.md").read_text(encoding="utf-8"), run

    return go


def test_every_step_of_the_look_up_says_what_the_plan_lacks_without_it():
    assert set(gaps.LACKS) == set(C.STEPS) >= set(gaps.FOUND_BY.values())


@pytest.mark.parametrize("error", [requests.ConnectionError(GONE), requests.Timeout("read timed out"), requests.exceptions.SSLError("certificate verify failed"), requests.exceptions.ChunkedEncodingError("cut off"),
                                   requests.JSONDecodeError("Expecting value", "<html>", 0),
                                   requests.exceptions.ProxyError("Cannot connect to proxy: Tunnel connection failed: 403 Forbidden"), requests.exceptions.ProxyError("Tunnel connection failed: 407 Proxy Authentication Required")])
def test_words_about_a_service_that_does_not_answer_are_known_again(error):
    assert net.unanswered(net.in_words(error)), net.in_words(error)
    assert not net.unanswered(net.in_words(ValueError("no stream within 2 miles of the dam")))


def test_a_network_that_keeps_openeap_from_one_service_is_told_from_a_computer_that_is_offline():
    """Tried behind such a gate: the lidar, the inventory and FEMA answered, and OpenEAP said of the homes and the bridges that this computer should be put on the internet."""
    said = lambda e: net.in_words(type(e)(str(e), request=requests.Request("GET", "https://services.example.com/x").prepare()))  # noqa: E731
    shut = said(requests.exceptions.ProxyError("HTTPSConnectionPool: Max retries exceeded (Caused by ProxyError('Unable to connect to proxy', OSError('Tunnel connection failed: 403 Forbidden')))"))
    assert "does not let OpenEAP through to services.example.com" in shut and "Ask whoever runs it to allow that address" in shut and "on the internet" not in shut
    assert "wants a name and a password" in said(requests.exceptions.ProxyError("Tunnel connection failed: 407 Proxy Authentication Required"))
    gone = said(requests.ConnectionError("Failed to resolve 'services.example.com'"))
    assert "there is no connection to services.example.com. Check that this computer is on the internet" in gone and said(requests.exceptions.ProxyError("Cannot connect to proxy: timed out")) == gone


@pytest.mark.parametrize("code", [429, 500, 503])
def test_so_are_words_about_one_that_refuses(code):
    r = requests.Response()
    r.status_code, r.url = code, "https://example.gov/x"
    assert net.unanswered(net.in_words(requests.HTTPError(f"{code} Error", response=r)))


def test_the_way_of_the_flood_is_not_known(plan):
    gates, draft, run = plan("/navigation/DM/flowlines")
    said = gates["research.gaps"].message
    assert "The way of a flood below the dam is not known" in said and "These had nothing to go on then: " in said and said.endswith(gaps.AGAIN)
    assert said.count("no connection to") == 1  # not once more for each step that needs the river
    assert "LOWER MILL DAM (NID XX00002), downstream." in gates["intake.downstream_dams"].message  # the map of streams still names it, and nobody knows how far down it stands
    assert "Lower Dam (river mile not known)" in gates["research.downstream_dams"].message
    assert "This list is not complete: the look-up of the places below the dam failed. Look the dam up again before anybody relies on this plan." in draft
    assert build.HOMES_UNKNOWN in draft
    assert gates["eap.impacted_properties"].status == Status.WARN and gates["eap.impacted_properties"].message.startswith(build.HOMES_UNKNOWN)


def test_the_dams_below_are_not_known(plan):
    gates, draft, run = plan("ref_dams", nid=False)
    below = gates["intake.downstream_dams"]
    assert "not known. Their look-up failed, so there can be more than OpenEAP knows" in below.message and "none" not in below.message and below.value == "look-up failed"


def test_the_roads_are_not_known(plan):
    gates, draft, run = plan("tigerweb")
    assert gaps.places_missing(run.evidence()) == "the road crossings are missing, because their look-up failed"
    assert "This list is not complete: the road crossings are missing, because their look-up failed." in draft
    assert "The plan lacks places that the flood reaches." in gates["research.gaps"].message


def test_the_homes_are_not_known(plan):
    gates, draft, run = plan("FiaPA4ga0iQKduv3")
    assert gaps.places_missing(run.evidence()) == "the homes and other buildings are missing, because their look-up failed"
    assert build.HOMES_UNKNOWN in draft and gates["eap.impacted_properties"].value == "look-up failed"


def test_what_the_inventory_holds_of_other_dams_is_not_known(plan):
    """The stream map still names the dams on the river."""
    gates, draft, run = plan(nid=False)
    below = gates["intake.downstream_dams"].message
    assert "Lower Dam" in below and "Their look-up failed, so there can be more than OpenEAP knows" in below
    assert "Whether another dam on the river could fail together with this one is not known: the look-up of the other dams failed." in draft


def test_a_dam_below_is_asked_about_though_nobody_knows_the_flood_that_reaches_it(plan):
    """The lidar's points answer late: without the ground below the dam there is no breach flood to hold against the other dam. It is sizeable all the same."""
    gates, draft, run = plan("getSamples")
    q = next(s for s in E.assess(E.Draft.load(Path(run.project.root) / "project.yaml")) if s.req.path.startswith("cascade_dams.XX00002"))
    assert q.ask and "he breach flood that reaches it is not known, because the look-up of the ground below this dam failed" in q.message


def test_the_side_streams_are_not_known(plan):
    gates, draft, run = plan("fabric/pygeoapi")
    g = gates["hydrology.side_streams"]
    assert g.status == Status.WARN and "are not known, because their look-up failed" in g.message and "Whether the river ends in the sea or in a lake is not known either." in gates["research.gaps"].message


def test_all_is_known_where_every_service_answers(plan):
    gates, draft, run = plan()
    ev = run.evidence()
    assert "research.gaps" not in gates and gaps.text(ev) == gaps.unanswered(ev) == gaps.places_missing(ev) == "" and not gaps.homes_missing(ev)
    assert not any(x in draft for x in ("look-up failed", "look-up of", build.HOMES_UNKNOWN)) and "hydrology.side_streams" in gates and gates["hydrology.side_streams"].status != Status.WARN


def test_the_setup_page_says_what_is_not_known_yet(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    fake_nid(monkeypatch)
    p = make_project(tmp_path)
    ev = Run(p, tmp_path / "out", offline=True).evidence()
    C.collect(p, ev, FakeHttp(), printer=lambda s: None)
    monkeypatch.setenv("OPENEAP_PROJECT", str(tmp_path / "project.yaml"))
    shown = []
    for note in ("FEMA effective study and 1% profile failed: hazards.fema.gov did not answer in time", "FEMA effective study and 1% profile failed: no study covers this place", "FEMA effective study and 1% profile ok"):
        ev.note(note)
        ev.save()
        at = AppTest.from_file(str(Path(gaps.__file__).parents[1] / "webui.py"), default_timeout=60).run()
        assert not at.exception, at.exception
        shown.append([w.value for w in at.warning if "did not answer at the last look-up" in w.value])
    (said,), none, nothing = shown
    assert "- FEMA effective study and 1% profile: Whether FEMA has a flood study here" in said and "Hazards.fema.gov did not answer in time. \"Refresh research\" looks it up again." in said
    assert not none and not nothing  # a look-up that found out that there is none has its answer
