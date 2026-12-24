"""Where the dam stands: the inventory's point against the crest that the lidar shows, and the question that comes out of it."""

import io
import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from test_research import LAT, LON, FakeHttp, dem_ft, fake_nid, local_ft, make_project

from openeap.gates import Status
from openeap.guide import engine as E
from openeap.guide import lookup
from openeap.guide import place as Q
from openeap.pipeline import Run, stage_intake
from openeap.project import Project
from openeap.research import find_dam, place
from openeap.research.collect import collect

AWAY = LAT + 0.0018  # 657 ft up the lake from the made-up dam
DLAT = 0.3048 / 111_320  # a foot of latitude


def two_dams(lon, lat):
    """The valley with a second dam like the first one, 2,000 ft up the stream, that holds its own lake."""
    x, y = local_ft(lon, lat)
    return dem_ft(lon, lat) if y < 1500 else dem_ft(lon, lat - 2000 * DLAT) + 30.0


def no_dam(lon, lat):
    x, y = local_ft(lon, lat)
    return 300.0 - 0.002 * y + 0.25 * max(abs(x) - 150, 0)


def photo(url, params=None) -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(np.random.default_rng(1).integers(40, 200, (300, 300, 3), dtype="uint8")).save(out, "PNG")
    return out.getvalue()


class WithPhoto(FakeHttp):
    """The services of the made-up valley, and an aerial photo of it."""
    def get_bytes(self, url, params=None):
        return super().get_bytes(url, params) if "3DEPElevation" in url else photo(url)


def test_the_lidar_shows_the_dam_away_from_its_point():
    v = place.look(FakeHttp(), LON, AWAY, 400.0, 50.0)
    assert v["sure"] and v["off_ft"] == pytest.approx(657, abs=35)
    assert abs(local_ft(*v["middle"])[1]) < 32 and abs(local_ft(*v["middle"])[0]) < 160  # on the crest, which is 700 ft long at this level
    assert v["crest_ft"] == pytest.approx(350, abs=0.5) and v["water_ft"] == pytest.approx(330, abs=0.2) and v["drop_ft"] == pytest.approx(50, abs=2)
    assert place.down(v) == pytest.approx((0.0, -1.0), abs=0.05) and place.off_line_ft(v, LON, LAT) < 35
    assert place.far_ft(v["left"], v["right"]) == pytest.approx(400, abs=2) and v["left"][0] > v["right"][0]  # the stream runs south, so its left bank is in the east
    assert not v["others"]


def test_another_dam_on_the_stream_is_told_apart():
    v = place.look(FakeHttp(two_dams), LON, LAT + 700 * DLAT, 400.0, 50.0)
    assert abs(local_ft(*v["middle"])[1]) < 40 and [round(local_ft(*q["middle"])[1], -2) for q in v["others"]] == [2000]  # the nearer one first
    v = place.look(FakeHttp(two_dams), LON, LAT + 1600 * DLAT, 400.0, 50.0)
    assert abs(local_ft(*v["middle"])[1] - 2000) < 40


def test_a_valley_without_a_dam_gives_none_that_is_sure():
    v = place.look(FakeHttp(no_dam), LON, LAT, 400.0, 50.0)
    assert v is None or not v["clear"]


def test_the_line_is_only_used_where_the_point_lies_on_it():
    class Facts:
        value = dict(place.look(FakeHttp(), LON, AWAY, 400.0, 50.0))

        def first(self, key):
            return self.value if key == place.FACT else None

    ev = Facts()
    assert place.line_at(ev, LON, LAT) and place.line_at(ev, LON, AWAY) is None and place.known(None) is None
    ev.value["clear"] = False
    assert place.line_at(ev, LON, LAT) is None and place.known(ev)


@pytest.fixture
def away(tmp_path, monkeypatch):
    fake_nid(monkeypatch)
    make_project(tmp_path, latitude=round(AWAY, 6))
    return tmp_path / "project.yaml"


def test_research_goes_by_the_point_unless_it_may_move(away):
    p = Project.load(away)
    run = Run(p, away.parent / "out", offline=True)
    ev = run.evidence()
    collect(p, ev, FakeHttp(), printer=lambda s: None)
    v = place.known(ev)
    assert v["used"] == "given" and v["point"] == [LON, round(AWAY, 6)] and p.dam.latitude == round(AWAY, 6)
    gate = lambda: next(c for c in stage_intake(run).checks if c.id == "intake.dam_place")  # noqa: E731
    assert gate().status == Status.WARN and abs(gate().value - 657) < 35 and f"{LAT:.3f}" in gate().message
    p.dam.place = "given"
    assert gate().status == Status.INFO
    # with leave to move, everything is looked up at the crest
    p.dam.place = None
    collect(p, ev, FakeHttp(), printer=lambda s: None, move=True)
    v = place.known(ev)
    assert v["used"] == "lidar" and ev.first("dam.crest_elev_navd88_ft") == pytest.approx(350, abs=0.5)
    assert ev.first("dam.lidar_crest_check") == "resolved on the crest that the lidar shows"
    assert gate().status == Status.WARN and "looked everything up" in gate().message  # the project still has the old point
    p.dam.longitude, p.dam.latitude = v["middle"]
    assert gate().status == Status.PASS and "The point given before lay" in gate().message
    # looked up again, it stands on the crest, and where it came from is still known
    collect(p, ev, FakeHttp(), printer=lambda s: None, move=True)
    again = place.known(ev)
    assert again["used"] == "lidar" and again["point"] == [LON, round(AWAY, 6)] and again["off_ft"] == v["off_ft"]
    # the engineer's word is not overruled
    p.dam.place, p.dam.latitude = "given", round(AWAY, 6)
    collect(p, ev, FakeHttp(), printer=lambda s: None, move=True)
    assert place.known(ev)["used"] == "given"


def asked(draft):
    return next((s for s in E.assess(draft) if s.req.path == Q.PATH), None)


def test_guided_setup_moves_the_dam_says_so_and_asks(away):
    draft, said = E.Draft.load(away), []
    lookup.run_research(draft, WithPhoto(), printer=said.append)
    assert any("the crest that the lidar shows" in s for s in said), said
    draft = E.Draft.load(away)  # it is saved with the new place
    E.autofill(draft)
    assert abs(draft.get("dam.latitude") - LAT) < 1e-4 and "lidar" in draft.sources["dam.latitude"]
    q = asked(draft)
    assert q.ask and q.status == "conflict" and not q.blocks and q.req.choices == ["The lidar's place", "The point given"]
    assert "The National Inventory of Dams" in q.req.why and "north" not in q.req.why.split("The lidar's place")[1][:40] and "south of it" in q.req.why
    assert (away.parent / "research" / Q.PICTURE).stat().st_size > 50_000
    with pytest.raises(ValueError):
        E.set_value(draft, q.req, "somewhere else")
    E.answer_pick(draft, q.req, 0, "Seen on the aerial photo.")
    assert draft.get(Q.PATH) == "lidar" and not Q.stale(draft) and E.note_of(draft, q.req) == "Seen on the aerial photo."
    assert asked(draft).status == "done" and asked(draft).value == "The lidar's place"


def test_the_point_given_can_be_kept_and_taken_back(away):
    draft = E.Draft.load(away)
    draft.sources["dam.latitude"] = draft.sources["dam.longitude"] = "user: entered in guided setup (2026-12-23)"
    lookup.run_research(draft, WithPhoto(), printer=lambda s: None)
    q = asked(draft)
    assert "The point that you entered" in q.req.why
    E.set_value(draft, q.req, "The point given")
    assert draft.get(Q.PATH) == "given" and draft.get("dam.latitude") == round(AWAY, 6) and draft.sources["dam.latitude"].startswith("user: entered in guided setup")
    assert Q.stale(draft)  # everything was looked up at the lidar's place
    lookup.run_research(draft, WithPhoto(), printer=lambda s: None)
    assert not Q.stale(draft) and draft.get("dam.latitude") == round(AWAY, 6) and place.known(draft.evidence())["used"] == "given"
    assert asked(draft).status == "done" and asked(draft).value == "The point given"
    E.answer_pick(draft, asked(draft).req, 0)
    assert Q.stale(draft) and abs(draft.get("dam.latitude") - LAT) < 1e-4
    lookup.run_research(draft, WithPhoto(), printer=lambda s: None)
    assert not Q.stale(draft) and draft.get(Q.PATH) == "lidar" and asked(draft) is None  # the point given is on the crest now


def test_the_second_place_can_be_the_dam(away):
    draft = E.Draft.load(away)
    draft.record("dam.latitude", round(LAT + 700 * DLAT, 6), "NID")
    lookup.run_research(draft, WithPhoto(two_dams), printer=lambda s: None)
    q = asked(draft)
    assert q.req.choices == ["Place 1 (likeliest)", "Place 2", "The point given"] and "2 on the same stream" in q.req.why
    E.answer_pick(draft, q.req, 1)
    assert draft.get("dam.latitude") == pytest.approx(LAT + 2000 * DLAT, abs=40 * DLAT) and Q.stale(draft)
    lookup.run_research(draft, WithPhoto(two_dams), printer=lambda s: None)
    assert not Q.stale(draft) and draft.get("dam.latitude") == pytest.approx(LAT + 2000 * DLAT, abs=40 * DLAT) and asked(draft) is None  # it stands on its crest now


def test_no_question_where_the_point_is_on_the_dam(tmp_path, monkeypatch):
    fake_nid(monkeypatch)
    make_project(tmp_path)
    draft = E.Draft.load(tmp_path / "project.yaml")
    lookup.run_research(draft, FakeHttp(), printer=lambda s: None)
    assert asked(draft) is None and draft.get("dam.latitude") == LAT


def test_the_terminal_asks_and_looks_everything_up_again(away, monkeypatch, capsys):
    from openeap.guide import terminal

    draft = E.Draft.load(away)
    lookup.run_research(draft, WithPhoto(), printer=lambda s: None)
    draft.save()
    runs = []
    monkeypatch.setattr(lookup, "run_research", lambda draft, printer=None, only=None: runs.append((only, draft.get("dam.latitude"))))
    said = iter(["2", "Surveyed by us"])

    def prompt(text, **kw):
        if "Choose" in text and "2" not in kw["type"].choices:
            return "s"
        return next(said, "s")

    terminal.run_terminal(away, prompt_fn=prompt, confirm_fn=lambda *a, **k: False)
    got = Project.load(away)
    assert got.dam.place == "given" and got.dam.latitude == round(AWAY, 6) and runs[0] == (None, round(AWAY, 6))
    assert "Which place is the dam?" in capsys.readouterr().out


def test_the_page_asks_with_buttons_and_a_picture(away, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    import openeap

    draft = E.Draft.load(away)
    lookup.run_research(draft, WithPhoto(), printer=lambda s: None)
    draft.save()
    runs = []
    monkeypatch.setattr(lookup, "run_research", lambda draft, printer=None, only=None: runs.append(draft.get("dam.latitude")))
    monkeypatch.setenv("OPENEAP_PROJECT", str(away))
    monkeypatch.setenv("OPENEAP_OFFLINE", "1")
    at = AppTest.from_file(str(Path(openeap.__file__).with_name("webui.py")), default_timeout=60).run()
    for _ in range(30):
        shown = next(b.key for b in at.button if (b.key or "").startswith("back-")).removeprefix("back-")
        if shown == Q.PATH:
            break
        at.button(key=f"skip-{shown}").click().run()
    assert [at.button(key=f"{Q.PATH}-{i}").label for i in (0, 1)] == ["The lidar's place", "The point given"]
    at.button(key=f"{Q.PATH}-1").click().run()
    assert not at.exception and runs == [round(AWAY, 6)] and Project.load(away).dam.place == "given"


def test_a_road_bank_without_a_lake_is_clear_but_not_sure():
    way = np.array([[0.0, 3000.0], [0.0, -3000.0]])
    side = lambda x: 0.25 * np.maximum(np.abs(x) - 150.0, 0.0)  # noqa: E731

    def z(p, wet=True):
        x, y = p[:, 0], p[:, 1]
        bank = np.where(np.abs(y) < 20, 350.0, np.where(np.abs(y) < 120, 350.0 - 0.5 * (np.abs(y) - 20), 300.0))
        return np.maximum(np.where((y > 0) & wet, np.maximum(bank, 340.0), bank), 300.0 + side(x))

    dam, road = find_dam.find(z, way, 400.0, 50.0), find_dam.find(lambda p: z(p, False), way, 400.0, 50.0)
    assert dam.sure and abs(dam.y) < 25 and dam.pool_share > 0.9 and math.isclose(dam.crest_ft, 350.0, abs_tol=0.5)
    assert road.clear and not road.sure and not find_dam.find(z, way, 400.0, 25.0).sure  # nor is a bank twice as high as the dam on record


def test_a_bank_without_a_lake_is_asked_about_but_not_gone_by(away):
    def dry(lon, lat):
        y = local_ft(lon, lat)[1]
        return no_dam(lon, lat) if y > 130 else max(350.0 - 0.6 * max(abs(y) - 20, 0), no_dam(lon, lat))

    draft = E.Draft.load(away)
    lookup.run_research(draft, WithPhoto(dry), printer=lambda s: None)
    v = place.known(draft.evidence())
    assert v["clear"] and not v["sure"] and v["used"] == "given" and draft.get("dam.latitude") == round(AWAY, 6)
    q = asked(draft)
    assert q.ask and "looked up at the point given" in q.message and "goes by the point given" in q.req.fallback.text
    E.answer_pick(draft, q.req, 0)
    assert Q.stale(draft) and abs(draft.get("dam.latitude") - LAT) < 1e-4
