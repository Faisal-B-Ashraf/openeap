"""Where the dam stands: the inventory's point against the crest that the lidar shows, and the question that comes out of it."""

import io
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_research import LAT, LON, FakeHttp, dem_ft, fake_nid, local_ft, make_project
from test_volumes import dam

from openeap.gates import GateReport, Status
from openeap.guide import engine as E
from openeap.guide import lookup
from openeap.guide import place as Q
from openeap.pipeline import Run, _place_check, stage_intake
from openeap.project import Project
from openeap.research import find_dam, place
from openeap.research.collect import PLACE_STEP, collect

AWAY = LAT + 0.0018  # 657 ft up the lake from the made-up dam
DLAT = 0.3048 / 111_320  # a foot of latitude


def at(x: float, y: float) -> list[float]:
    """The place so many feet east and north of the made-up dam, [lon, lat]."""
    return [LON + x * DLAT / math.cos(math.radians(LAT)), LAT + y * DLAT]


def two_dams(lon, lat):
    """The valley with a second dam like the first one, 2,000 ft up the stream, that holds its own lake."""
    return np.where(local_ft(lon, np.asarray(lat))[1] < 1500, dem_ft(lon, lat), dem_ft(lon, np.asarray(lat) - 2000 * DLAT) + 30.0)


def no_dam(lon, lat):
    x, y = local_ft(np.asarray(lon), np.asarray(lat))
    return 300.0 - 0.002 * y + 0.25 * np.maximum(np.abs(x) - 150, 0)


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


def test_a_line_that_is_not_clear_can_still_be_the_dams_own():
    """Through the dam's point, or with the crest that a profile across the valley finds there: 29 of 283 dams. 26 of them get their reservoir measured, and at 20 it holds within 25% of the volume on record."""
    line = {"middle": [LON, LAT], "left": [LON + 0.0007, LAT], "right": [LON - 0.0007, LAT], "point": [LON, LAT], "off_ft": 0, "crest_ft": 350.0, "water_ft": 330.0, "drop_ft": 47.0,
            "crest_share": 0.55, "drop_share": 0.45, "pool_share": 0.7, "clear": False, "sure": False}
    ev = lambda **kw: SimpleNamespace(first=lambda key: {**line, **kw} if key == place.FACT else kw.get("found"))  # noqa: E731
    ours = lambda off, found=None, **kw: place.dam_at(ev(**kw), LON, LAT + off * DLAT, 50.0, found) is not None  # noqa: E731
    assert ours(100) and not ours(200)
    assert ours(400, 351.5) and not ours(400, 353.0) and not ours(600, 350.0)  # a line far away has the same level by chance
    assert not ours(0, crest_share=0.45) and ours(0, 350.0, crest_share=0.45) and not ours(0, 350.0, pool_share=0.5)
    assert not ours(0, drop_ft=15.0) and not ours(0, 350.0, drop_ft=90.0)  # a road, or a hill
    assert place.line_at(ev(), LON, LAT) is None  # its place and its direction still come from the point
    for found, words in ((None, "does not show clearly where the dam stands near its point"), (350.0, "shows the dam's crest 400 ft from its point, but not clearly along its whole length")):
        rep, run = GateReport("intake"), SimpleNamespace(project=SimpleNamespace(dam=dam(latitude=LAT + 400 * DLAT, longitude=LON)), evidence=lambda: ev(point=[LON, LAT + 400 * DLAT], found=found))
        _place_check(run, rep)
        assert words in rep.checks[0].message


@pytest.mark.parametrize("crest_ft, taken", [(350.5, True), (335.0, False)])
def test_a_bank_unlike_the_dam_on_record_is_the_dam_only_where_its_line_says_the_same(tmp_path, monkeypatch, crest_ft, taken):
    """The dam on record is 180 ft high, and the profile at its point shows a bank of 50 ft. At SC02778 such a bank was a road, and at NH00130 one far too high was the dam."""
    fake_nid(monkeypatch)
    line = {"middle": [LON, LAT - 0.003], "left": [LON + 0.0007, LAT - 0.003], "right": [LON - 0.0007, LAT - 0.003], "point": [LON, LAT], "off_ft": 1096, "crest_ft": crest_ft, "water_ft": None, "drop_ft": 25.0,
            "crest_share": 0.5, "drop_share": 0.5, "pool_share": 0.5, "clear": False, "sure": False, "others": []}
    monkeypatch.setattr(place, "look", lambda *a: dict(line))
    p = make_project(tmp_path, height_ft=180.0)
    ev = Run(p, tmp_path / "out", offline=True).evidence()
    collect(p, ev, FakeHttp(), printer=lambda s: None, only={PLACE_STEP, "USGS NLDI flow path", "3DEP lidar crest, toe and pool"})
    assert ev.first("dam.crest_elev_navd88_ft") == (pytest.approx(350, abs=0.5) if taken else None)
    assert ("the dam is 180 ft high" in ev.first("dam.lidar_crest_check")) is not taken


def test_places_beside_a_crest_that_bends():
    line = np.array([[500.0, 400.0], [0.0, 0.0], [-600.0, 0.0]])  # from the left end to the right one, looking downstream to the south
    s, up, long = place.beside(line, np.array([-300.0, -300.0, -800.0, 0.0, 250.0, 750.0, 40.0]), np.array([50.0, -50.0, 70.0, -100.0, 200.0, 600.0, -50.0]))
    half = (600 + math.hypot(500, 400)) / 2
    assert long == pytest.approx(2 * half) and up[:4] == pytest.approx([50, -50, 70, -100]) and up[4:6] == pytest.approx([0, 0], abs=1e-6) and up[6] == pytest.approx(-math.hypot(40, 50))  # below the corner
    assert s == pytest.approx([300 - half, 300 - half, -200 - half, 600 - half, 600 + math.hypot(250, 200) - half, 600 + math.hypot(750, 600) - half, 600 - half])
    sharp = place.beside(np.array([[400.0, 50.0], [0.0, 0.0], [400.0, -300.0]]), np.array([-50.0, 200.0]), np.array([-10.0, -60.0]))[1]
    assert sharp[0] == pytest.approx(math.hypot(50, 10)) and sharp[1] < 0  # outside a sharp corner is above the dam all around, though the first of its two pieces sees the place from below


def test_the_crest_ends_where_the_dam_on_record_does(monkeypatch):
    """The walk along the crest goes on over a spillway and along the hillside where that is level enough."""
    v = {"clear": True, "middle": at(0, 0), "left": at(500, 0), "right": at(-500, 0), "path": [at(900, 300), at(400, 0), at(-450, 0)]}
    ends = lambda q: [round(local_ft(*p)[0]) for p in (q["path"][0], q["path"][-1])]  # noqa: E731
    assert ends(place.as_it_runs(None, v, None, 20.0)) == [900, -450]  # no record knows better
    short = place.as_it_runs(None, v, 1000.0, 20.0)
    assert ends(short) == [pytest.approx(400 + 150 * 5 / math.hypot(5, 3), abs=2), -450] and len(short["path"]) == 3  # what the right side is short of is on the left one
    assert ends(place.as_it_runs(None, {**v, "path": [at(900, 0), at(-900, 0)]}, 1000.0, 20.0)) == [500, -500]
    off = place.as_it_runs(None, {**v, "path": [at(480, 40), at(0, 40), at(-480, 40)]}, 1000.0, 20.0)
    assert place.far_ft(off["middle"], at(0, 40)) < 2 and off["beside_ft"] == 40  # the dam stands on its crest
    walked = lambda ft, x: monkeypatch.setattr(place, "length", lambda *a: {"length_ft": ft, "path": [at(x, 0), at(-x, 0)]})  # noqa: E731
    bare = {k: q for k, q in v.items() if k != "path"}
    walked(900.0, 450.0)
    assert ends(place.as_it_runs(None, bare, 1000.0, 20.0)) == [450, -450] and ends(place.as_it_runs(None, {**v, "middle": at(0, 500)}, 1000.0, 20.0)) == [450, -450]  # a crest known already is of another dam where it is so far off
    walked(400.0, 200.0)
    assert place.as_it_runs(None, bare, 1000.0, 20.0) == bare and "path" in place.as_it_runs(None, bare, None, 20.0) and place.as_it_runs(None, {**bare, "clear": False}, None, 20.0) == {**bare, "clear": False}  # not half as long as on record
    way = [at(300, 900), at(300, -900)]
    assert place.under({**v, "path": [at(600, 300), at(0, 0), at(-500, 0)]}, way) == pytest.approx(at(300, 150), abs=1e-5) and place.under({k: q for k, q in v.items() if k != "path"}, way) == pytest.approx(at(300, 0), abs=1e-5)


def bent(lon, lat):
    """A wide valley and a dam 1,800 ft long across it, which turns 40 degrees upstream 100 ft east of the stream. The lake behind it stands at 330 ft."""
    x, y = local_ft(np.asarray(lon, float), np.asarray(lat, float))
    a, corner = math.radians(40.0), np.hypot(x - 100, y)
    along, across = (x - 100) * math.cos(a) + y * math.sin(a), y * math.cos(a) - (x - 100) * math.sin(a)
    off = np.minimum(np.where(x <= 100, np.abs(y), corner), np.where(along >= 0, np.abs(across), corner))
    z = np.maximum(np.maximum(300.0 - 0.002 * y, 350.0 - np.maximum(off - 12, 0) / 2), 300 + 0.25 * np.maximum(np.abs(x) - 600, 0))
    return np.where((np.where(x <= 100, y, across) > 0) & (y < 3000), np.maximum(z, 330.0), z)


def placed(tmp_path, monkeypatch, point=LAT, ground=bent, **kw):
    fake_nid(monkeypatch)
    p = make_project(tmp_path, latitude=point, crest_length_ft=1800.0, **kw)
    ev = Run(p, tmp_path / "out", offline=True).evidence()
    collect(p, ev, FakeHttp(ground), printer=lambda s: None, only=(PLACE_STEP,), move=True)
    return p, ev, place.known(ev)


def test_a_dam_that_bends_shows_with_a_shorter_line(tmp_path, monkeypatch):
    """At 43 of 92 dams that a line of the length on record does not show. Lower Shaker Lake Dam in Cleveland (OH00352) stood in its own lake, 585 ft from where it is."""
    assert not place.look(FakeHttp(bent), LON, LAT, 1800.0, 50.0)["clear"]
    p, ev, v = placed(tmp_path, monkeypatch, AWAY)
    assert v["sure"] and v["by_ft"] == 500.0 and v["used"] == "lidar" and v["off_ft"] == pytest.approx(657 * math.cos(math.radians(40)) + 64, abs=10) and "length_ft" not in v  # to the part that comes towards the point
    assert "it shows with a line of 500 ft, not with one of the length on record, 1,800 ft" in ev.get(place.FACT)[0].note
    line = np.array([local_ft(*q) for q in v["path"]])  # and the crest is followed round the bend, from its left end in the east to the right one
    a = math.radians(40.0)
    assert np.hypot(*np.diff(line, axis=0).T).sum() == pytest.approx(1800, abs=60) and line[0][0] > 600 and line[-1][0] < -700
    assert all(abs(y - max(x - 100, 0.0) * math.tan(a)) < 25 for x, y in line) and np.hypot(*(line - (100, 0)).T).min() < 40
    assert place.off_line_ft(v, *v["middle"]) < 1 and 300 < v["beside_ft"] < 700 and f"the crest bends, up to {v['beside_ft']:,} ft away from a straight line" in ev.get(place.FACT)[0].note
    on = at(100 + 500 * math.cos(a), 500 * math.sin(a))  # a point on the part beyond the bend lies on the dam, 200 ft and more from the straight line
    straight = {k: q for k, q in v.items() if k != "path"}
    assert place.off_line_ft(v, *on) < 25 and place.off_line_ft(straight, *on) > 150
    d = E.Draft({"project": {"name": "t"}, "dam": {"latitude": AWAY, "longitude": LON, "crest_length_ft": 1800.0}}, tmp_path / "project.yaml")
    assert "level over 100% of 500 ft, from which the ground falls" in Q.question(d, ev)[0].req.why
    p, ev, v = placed(tmp_path, monkeypatch)
    assert v["used"] == "given" and v["off_ft"] < 60
    _, _, v = placed(tmp_path, monkeypatch, AWAY, surface_area_acres=5000.0, max_storage_acft=90_000.0)
    assert not v["clear"] and "by_ft" not in v  # a pond where the record has a large lake: at CT00063 2.5 acres for 308


def test_a_dam_lower_than_on_record_is_known_by_its_lake(tmp_path, monkeypatch):
    """The height on record can count from the foundation: 68 ft at a dam in Kansas (KS01960), where the ground right below it lies 32 ft under its crest. The lake of the test dam has 96 acres."""
    _, ev, v = placed(tmp_path, monkeypatch, AWAY, height_ft=130.0, surface_area_acres=80.0)
    assert v["sure"] and v["used"] == "lidar" and v["off_ft"] == pytest.approx(657 * math.cos(math.radians(40)) + 64, abs=10) and "alone" not in v
    assert "the ground right below it lies 50 ft under its crest, and 130 ft are on record as its height" in ev.get(place.FACT)[0].note
    _, _, v = placed(tmp_path, monkeypatch, AWAY, height_ft=130.0, surface_area_acres=300.0)
    assert not v or not v["sure"]  # it can be another dam then


def test_a_bank_as_long_as_the_dam_does_not_hide_the_dam_with_the_lake(tmp_path, monkeypatch):
    """In Connecticut (CT00329) a line of the length on record finds a clear bank without water 573 ft from the point, and the dam with the lake on record bends."""
    def two(lon, lat):
        x, y = local_ft(np.asarray(lon, float), np.asarray(lat, float))
        return np.maximum(bent(lon, lat), 348.0 - np.maximum(np.abs(y + 1500) - 12, 0) / 2)

    _, _, v = placed(tmp_path, monkeypatch, AWAY, two, surface_area_acres=80.0)
    assert v["sure"] and v["crest_ft"] == pytest.approx(350, abs=0.5) and v["water_ft"] == pytest.approx(330, abs=0.2)
    _, _, v = placed(tmp_path, monkeypatch, AWAY, two, surface_area_acres=300.0)
    assert v["clear"] and not v["sure"] and v["crest_ft"] == pytest.approx(348, abs=0.5)


def test_which_dam_is_the_one_on_record_when_another_line_finds_it():
    line = lambda north_ft, crest: {k: [LON + x, LAT + north_ft * DLAT] for k, x in (("middle", 0.0), ("left", 0.0007), ("right", -0.0007))} | {"crest_ft": crest, "water_ft": None}  # noqa: E731
    is_ = lambda v, was, **own: place.on_record(v, was, 1000.0, 50.0, own or None)  # noqa: E731
    assert is_(line(0, 350.0), line(100, 351.5)) and not is_(line(0, 350.0), line(100, 353.0)) and not is_(line(0, 350.0), line(400, 350.0)) and not is_(line(0, 350.0), None)
    for long, clear, taken in ((520.0, True, True), (480.0, True, False), (1_950.0, True, True), (2_100.0, True, False), (1_000.0, False, False)):
        assert is_(line(0, 350.0), None, length_ft=long, length_clear=clear) == taken


def test_the_line_of_the_length_on_record_stays_where_it_lies_along_the_same_dam():
    """A line of 500 ft can show a dam by its spillway alone. At Lake John D. Long in South Carolina (SC02778) that lies 2.3 ft below the crest, above the same lake."""
    line = lambda half, crest, water, **kw: {"middle": [LON, LAT], "left": [LON + half, LAT], "right": [LON - half, LAT], "crest_ft": crest, "water_ft": water, "crest_share": 0.8, "drop_share": 0.3, "pool_share": 1.0, "clear": False, "sure": False, **kw}  # noqa: E731
    long, short = line(0.003, 305.4, 294.6), line(0.0007, 303.1, 294.6, clear=True, sure=True, drop_share=1.0)
    own = {"length_ft": 1_500.0, "length_clear": True, "whole": {"middle": [LON, LAT], "left": [LON + 0.0022, LAT], "right": [LON - 0.0022, LAT]}, "path": [[LON + 0.0022, LAT + 0.0002], [LON - 0.0022, LAT]]}
    keep = lambda was, own=own, by=500.0: place.kept(short, was, 2_200.0, 46.0, by, own, LON, LAT + 300 * DLAT)  # noqa: E731
    got = keep(long)
    assert got["left"] == long["left"] and got["crest_ft"] == 305.4 and got["clear"] and got["sure"] and "by_ft" not in got and got["shown_by_ft"] == 500.0 and got["off_ft"] == pytest.approx(300, abs=3)
    for other in ({**long, "water_ft": 290.0}, {**long, "water_ft": None}, {**long, "crest_share": 0.5}, None):  # another lake, no lake, or a line that leaves the crest: the one that shows the dam, made as long as it is
        got = keep(other)
        assert got["left"] == own["whole"]["left"] and got["path"] == own["path"] and got["crest_ft"] == 303.1 and got["by_ft"] == 500.0 and got["sure"]
    assert keep(None, {**own, "length_clear": False})["left"] == short["left"] and "by_ft" not in keep(None, by=2_200.0)


@pytest.fixture
def away(tmp_path, monkeypatch):
    fake_nid(monkeypatch)
    make_project(tmp_path, latitude=round(AWAY, 6))
    return tmp_path / "project.yaml"


def test_research_goes_by_the_point_unless_it_may_move(away):
    p = Project.load(away)
    run = Run(p, away.parent / "out", offline=True)
    ev, said = run.evidence(), []
    collect(p, ev, FakeHttp(), printer=said.append)
    v = place.known(ev)
    assert v["used"] == "given" and v["point"] == [LON, round(AWAY, 6)] and p.dam.latitude == round(AWAY, 6)
    assert any(f"the crest that the lidar shows lies {v['off_ft']} ft from the point given for the dam, and nothing is measured before" in s for s in said) and ev.first("reservoir.shape") is None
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
    assert q.req.choices == ["Place 1 (likeliest)", "Place 2", "The point given"] and "2 on the same stream" in q.req.why and "another dam" not in q.req.why
    # in South Carolina the second place was the next dam down the stream, which the inventory has as well
    draft.data["cascade_dams"] = {"SC00693": {"name": "Lower Dam", "latitude": LAT + 2100 * DLAT, "longitude": LON, "height_ft": 30.0, "max_storage_acft": 100.0}}
    one, two = asked(draft).req.why.split("**Place 2**")
    assert "That is where Lower Dam stands, another dam that was entered." in two and "Lower Dam" not in one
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


def test_an_answer_given_while_the_dam_is_looked_up_stays(away):
    """The look-up put the dam at the lidar's place in the project as it had been at the start, and an answer that came later was gone."""
    def answer(line):
        d = E.Draft.load(away)
        d.record("project.prepared_by", "Somebody", "user: typed meanwhile")
        d.save()

    draft = E.Draft.load(away)
    lookup.run_research(draft, WithPhoto(), printer=answer)
    assert draft.get("project.prepared_by") == "Somebody" and place.known(draft.evidence())["used"] == "lidar"
    assert E.Draft.load(away).data == draft.data and draft.get("dam.latitude") != round(AWAY, 6)


def test_the_terminal_asks_and_looks_everything_up_again(away, monkeypatch, capsys):
    from openeap.guide import terminal

    draft = E.Draft.load(away)
    lookup.run_research(draft, WithPhoto(), printer=lambda s: None)
    draft.save()
    runs = []
    monkeypatch.setattr(lookup, "run_research", lambda draft, only=None, **k: runs.append((only, draft.get("dam.latitude"))))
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
    monkeypatch.setattr(lookup, "run_research", lambda draft, only=None, **k: runs.append(draft.get("dam.latitude")))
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
    # a nose of land that leaves the lake 110 ft of open water before the dam, as in Indiana, where the search then took the dam for a road bank and left its point in the lake
    nose = find_dam.find(lambda p: np.where((p[:, 1] > 130) & (np.abs(p[:, 0]) < 100), np.maximum(z(p), 341.0 + 0.03 * (p[:, 1] - 130) + 0.02 * np.abs(p[:, 0])), z(p)), way, 400.0, 50.0)
    assert nose.sure and nose.water_ft == pytest.approx(340.0, abs=0.1)
    rough = np.random.default_rng(3).normal(0.0, 0.3, 100_000)  # a valley floor is never as level as water
    floor = find_dam.find(lambda p: z(p, False) + rough[(np.abs(p[:, 0] * 7 + p[:, 1] * 13).astype(int)) % 100_000], way, 400.0, 50.0)
    assert floor.clear and floor.water_ft is None


def test_a_bank_without_a_lake_is_asked_about_but_not_gone_by(away):
    def dry(lon, lat):
        y = local_ft(np.asarray(lon), np.asarray(lat))[1]
        return np.where(y > 130, no_dam(lon, lat), np.maximum(350.0 - 0.6 * np.maximum(np.abs(y) - 20, 0), no_dam(lon, lat)))

    draft = E.Draft.load(away)
    lookup.run_research(draft, WithPhoto(dry), printer=lambda s: None)
    v = place.known(draft.evidence())
    assert v["clear"] and not v["sure"] and v["used"] == "given" and draft.get("dam.latitude") == round(AWAY, 6)
    q = asked(draft)
    assert q.ask and "looked up at the point given" in q.message and "goes by the point given" in q.req.fallback.text
    E.answer_pick(draft, q.req, 0)
    assert Q.stale(draft) and abs(draft.get("dam.latitude") - LAT) < 1e-4


def test_a_model_whose_dam_stands_beside_its_crest_says_what_that_does():
    """At a dam in Indiana the lab's model stood at the inventory's point, 176 ft beside the real dam, which then held the flood back like a second one."""
    from types import SimpleNamespace as N

    from openeap.hec.ras_scene import _no_crest

    seen = {"middle": [LON, LAT], "left": [LON + 0.0005, LAT], "right": [LON - 0.0005, LAT], "clear": True, "sure": False, "off_ft": 657}
    says = lambda line, answer=None: _no_crest(N(project=N(dam=N(latitude=AWAY, longitude=LON, place=answer)), evidence=lambda: N(first=lambda key: line)))  # noqa: E731
    assert "657 ft away" in says(seen) and "as a bank of its own and holds the flood back" in says(seen) and "Settle first which place is the dam" in says(seen)
    assert "You decided that the dam is at the point given" in says(seen, "given") and "Settle first" not in says(seen, "given")
    assert says({**seen, "clear": False}) == says(None) and "drawn square to the river" in says(None)


def test_a_dam_that_the_stream_map_does_not_reach(tmp_path, monkeypatch):
    """The map covers the 48 contiguous states. For a dam in Hawaii four steps of the research said "KeyError: 'comid'", and the HEC-RAS model asked for the research again and again."""
    import requests

    from openeap import states
    from openeap.hec.hms_model import HecError
    from openeap.hec.ras_scene import Reach

    class NoStream(FakeHttp):
        def get_json(self, url, params=None):
            if url.endswith("/comid/position"):
                r = requests.Response()
                r.status_code = 404
                raise requests.HTTPError("404 Client Error", response=r)
            return super().get_json(url, params)

    fake_nid(monkeypatch)
    make_project(tmp_path, state="Hawaii")
    run = Run(Project.load(tmp_path / "project.yaml"), tmp_path / "out", offline=True)
    said = []
    collect(run.project, run.evidence(), NoStream(), printer=said.append)
    assert any("has no stream at this place" in x for x in said) and not any("Error" in x for x in said), said
    gate = next(c for c in stage_intake(run).checks if c.id == "intake.beyond_the_map")
    assert gate.status == Status.WARN and "Hawaii" in gate.message
    with pytest.raises(HecError, match="Hawaii"):
        Reach.of(run)
    assert not states.beyond("MD") and not states.beyond(None) and "in the U.S. Virgin Islands" in states.beyond("VI")
