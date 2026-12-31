"""Numbers that a dam's record lacks: the lidar measures the reservoir where it can, a rough guess is offered where it can't, and the rest of the search goes on with what was measured."""

import json

import numpy as np
import pytest
from test_guide import NID, SHAPE, _official_facts, by_path
from test_research import LAT, LON, FakeHttp, dem_ft, fake_nid, local_ft
from test_research import NID as OTHERS

from openeap import volumes
from openeap.eap.build import _held, _lake
from openeap.gates import Status
from openeap.guide import engine as E
from openeap.guide import lookup
from openeap.guide.catalog import load_catalog
from openeap.intake import project_from_nid
from openeap.pipeline import Run, stage_intake, stage_research
from openeap.research import find_dam, place, reservoir
from openeap.research.collect import LOCATIONS_STEP, NO_VOLUME, PLACE_STEP
from openeap.research.evidence import EvidenceLog


def draft_without(tmp_path, *keys, **more) -> E.Draft:
    """Lake Needwood's record without some of its numbers."""
    rec = {**{k: v for k, v in NID.items() if k not in keys}, **more}
    if "maxStorage" in keys:
        rec.pop("nidStorage", None)
    return E.Draft.from_nid(tmp_path / "dam" / "project.yaml", "MD00046", fetch=lambda i: rec)


def with_shape(d: E.Draft, **shape) -> EvidenceLog:
    ev = _official_facts(d, offset=300.6, pool=23.9)
    ev.add(key="reservoir.shape", value={**SHAPE, **shape}, units="ft NAVD88; acres; ac-ft above the lake", source="USGS 3DEP lidar (bare earth)", url="https://elevation.nationalmap.gov", origin="derived")
    ev.save()
    return ev


def test_a_volume_that_the_inventory_lacks_is_not_taken_as_zero():
    data, notes = project_from_nid({k: v for k, v in NID.items() if k not in ("normalStorage", "surfaceArea")})
    assert "normal_storage_acft" not in data["dam"]
    assert "The national inventory has no value for the storage at normal pool and the lake's area." in notes
    assert not any("has no value" in n for n in project_from_nid(NID)[1])


def test_the_lidar_fills_in_what_no_record_gives(tmp_path):
    """The lake covers 55 acres at 324.5 ft NAVD88 and is 23.9 ft deep at the dam; 6,600 acre-feet stand between it and the top of the dam."""
    d = draft_without(tmp_path, "normalStorage", "maxStorage", "surfaceArea")
    with_shape(d)
    said = E.autofill(d)
    below = 55.0 * 23.9 / 2.7
    assert d.get("dam.surface_area_acres") == 55.0
    assert d.get("dam.normal_storage_acft") == pytest.approx(below, rel=0.006) and d.get("dam.max_storage_acft") == pytest.approx(below + 6600, rel=0.006)
    st = by_path(E.assess(d))
    for k in ("dam.normal_storage_acft", "dam.max_storage_acft", "dam.surface_area_acres"):
        assert st[k].status == "done" and not st[k].ask and st[k].source.startswith("research: USGS 3DEP lidar (bare earth), ") and "filled in automatically" in st[k].source, st[k]
    assert "no volume on record for normal pool, so the" in d.sources["dam.stage_storage"] and any(s.startswith("Storage at top of dam: ") for s in said), said
    before = dict(d.data["dam"]), dict(d.sources)
    assert E.autofill(d) == [] and (d.data["dam"], d.sources) == before  # its own numbers don't pass for the record's the next time
    proj, bad = d.validate()
    assert proj is not None, bad


def test_the_record_comes_before_the_lidar(tmp_path):
    d = draft_without(tmp_path)
    with_shape(d)
    E.autofill(d)
    assert (d.get("dam.normal_storage_acft"), d.get("dam.max_storage_acft"), d.get("dam.surface_area_acres")) == (600.0, 7023.0, 74.0)
    assert "nid: " in d.sources["dam.max_storage_acft"]
    d.record("dam.max_storage_acft", 5000.0, "user: survey (2026-12-27)")
    assert not E._where_no_record(load_catalog().get("dam.max_storage_acft"), d, d.evidence())


def test_the_volume_at_the_top_follows_the_normal_pool_on_record(tmp_path):
    d = draft_without(tmp_path, "maxStorage")
    with_shape(d)
    E.autofill(d)
    assert d.get("dam.normal_storage_acft") == 600.0 and d.get("dam.max_storage_acft") == 7200.0
    assert "Below that: the 600 acre-feet on record for normal pool" in d.sources["dam.max_storage_acft"]


def test_a_dam_without_water_behind_it_stands_dry(tmp_path):
    d = draft_without(tmp_path, "normalStorage", "surfaceArea")
    with_shape(d, lake=False, water_ft=300.6, rows=[[300.6, 0.4, 0.0], [330.0, 100.0, 1500.0], [365.6, 330.0, 9000.0], [368.0, 360.0, 9800.0]])
    E.autofill(d)
    assert d.get("dam.normal_storage_acft") == 0.0 and "no water behind the dam on the day of the flight" in d.sources["dam.normal_storage_acft"]
    assert d.get("dam.surface_area_acres") is None and d.sources["dam.surface_area_acres"].startswith("assumed: Nobody knows the lake's area")


def test_the_zero_of_an_earlier_version_is_replaced(tmp_path):
    d = draft_without(tmp_path, "normalStorage")
    d.data["dam"]["normal_storage_acft"] = 0.0  # as versions up to 0.12.1 wrote it, without a source
    with_shape(d)
    E.autofill(d)
    assert d.get("dam.normal_storage_acft") == pytest.approx(55.0 * 23.9 / 2.7, rel=0.006)
    d.record("dam.normal_storage_acft", 0.0, "user: the dam stands dry (2026-12-27)")
    E.autofill(d)
    assert d.get("dam.normal_storage_acft") == 0.0


@pytest.mark.parametrize("lacks, path, is_", [("maxStorage", "dam.max_storage_acft", 600.0 * (65 / 23.9) ** (74 * 23.9 / 600)), ("normalStorage", "dam.normal_storage_acft", 7023.0 * (23.9 / 65) ** 3)])
def test_without_the_lidar_a_rough_guess_is_offered_and_not_filled_in(tmp_path, lacks, path, is_):
    d = draft_without(tmp_path, lacks)
    _official_facts(d, offset=300.6, pool=23.9).save()
    E.autofill(d)
    s = by_path(E.assess(d))[path]
    assert s.status == "suggested" and s.ask and d.get(path) is None and s.suggestions[0].value == pytest.approx(is_, rel=0.006)
    assert "a rough guess from the" in s.message and "Use it?" in s.message
    E.accept_suggestion(d, s.req, s.suggestions[0])
    assert by_path(E.assess(d))[path].status == "done" and "a rough guess" in d.sources[path]
    assert not any(", (" in x or ",," in x for x in (d.sources[path], d.sources.get(path + "#reviewed", "")))  # "… as in most reservoirs, (accepted 2026-12-31)" stood in the plan's list of sources
    # and nothing calls it a number on record: in Michigan the plan had "the 57 acre-feet on record for it"
    ev = with_shape(d)
    p, name = d.validate()[0], path.partition(".")[2]
    run = Run(p, tmp_path / "out", offline=True)
    says = {c.id: c.message for c in stage_intake(run).checks}["intake.volume_at_top"]
    assert run.record.values[path]["method"] == "OpenEAP's own guess" and "one of them a guess of OpenEAP's" in says and "on the dam's record" not in says, says
    other = "normal_storage_acft" if name == "max_storage_acft" else "max_storage_acft"
    level = {"max_storage_acft": p.dam.crest, "normal_storage_acft": p.dam.normal_pool_elev_ft}
    assert _held(run, level[name], name).endswith(" ac-ft (an estimate: no record gives it)") and "estimate" not in _held(run, level[other], other)
    assert getattr(reservoir.on_record(p.dam, p.input_sources), name) is None and getattr(reservoir.on_record(p.dam, p.input_sources), other) is not None
    assert ev.first("reservoir.shape")


def test_a_guess_needs_a_level_and_a_volume():
    from types import SimpleNamespace as NS

    dam = lambda **kw: NS(**{**dict(height_ft=50.0, streambed_elev_ft=0.0, crest_elev_ft=None, normal_pool_elev_ft=None, normal_storage_acft=None, max_storage_acft=None, surface_area_acres=None, outlets=[]), **kw})  # noqa: E731
    assert volumes.from_the_other(dam(), "max_storage_acft", 30.0) is None and volumes.from_the_other(dam(normal_storage_acft=400.0), "surface_area_acres", 30.0) is None
    assert volumes.from_the_other(dam(normal_storage_acft=400.0), "max_storage_acft", 60.0) is None  # a pool above the top of the dam
    v, says = volumes.from_the_other(dam(normal_storage_acft=400.0), "max_storage_acft")
    assert v == pytest.approx(400 / 0.8**3) and "at 80% of the dam's height" in says and "third power" in says
    v, says = volumes.from_the_other(dam(normal_storage_acft=400.0, surface_area_acres=30.0, normal_pool_elev_ft=30.0), "max_storage_acft", 45.0)
    assert v == pytest.approx(400 * (50 / 30) ** 2.25) and "the lake's 30 acres" in says  # the project's own level comes first


def test_a_project_works_without_the_lakes_area(tmp_path):
    d = draft_without(tmp_path, "surfaceArea")
    E.autofill(d)
    proj, bad = d.validate()
    assert proj is not None and proj.dam.surface_area_acres is None, bad
    run = Run(proj, tmp_path / "out", offline=True)
    ids = {c.id: c for c in stage_intake(run).checks}
    assert "intake.mean_depth" not in ids and "intake.stage_storage_area" not in ids and "acres vs" not in run.reservoir().fit_note
    assert _lake(run) == "not known"
    assert run.record.values["dam.surface_area_acres"]["value"] is None and run.record.values["dam.height_ft"]["method"] == "NID / user"


@pytest.fixture
def lacking(tmp_path, monkeypatch):
    """A draft of the made-up dam, whose record has only a place, a height and a hazard class."""
    fake_nid(monkeypatch, {**OTHERS, "XX00001": dict(name="TEST DAM", latitude=LAT, longitude=LON, damHeight=50, damLength=400, hazardId=4)})
    d = E.Draft({"project": {"name": "t"}, "dam": dict(nid_id="XX00001", name="Test Dam", latitude=LAT, longitude=LON, state="Maryland", hazard_class="High", height_ft=50.0, crest_length_ft=400.0)}, tmp_path / "project.yaml")
    d.save()
    return d


def test_the_search_goes_on_with_what_it_has_measured(lacking):
    """Without a volume and a drainage area on record the search for roads and houses below the dam ended with an error of OpenEAP's own."""
    said = []
    lookup.run_research(lacking, FakeHttp(), printer=said.append)
    assert f"  ✓ {LOCATIONS_STEP}" in said and not any("mistake of OpenEAP" in s for s in said), said
    ev = lacking.evidence()
    flood, v = ev.first("downstream.screening_flood"), ev.first("reservoir.shape")["rows"]
    assert flood["volume_acft"] == pytest.approx(v[12][2] + v[0][1] * 30 / 2.7, rel=0.02) and ev.first("downstream.road_crossings") and not E.flood_is_stale(lacking)  # the lake is 30 ft deep at the dam
    assert "each side stream's inflow hydrograph from the hydrology stage's method" in json.dumps(ev.get("downstream.screening_flood")[-1].model_dump()), ev.get("downstream.screening_flood")[-1].method
    E.autofill(lacking)
    assert lacking.get("dam.drainage_area_sqmi") and lacking.get("dam.max_storage_acft") == pytest.approx(flood["volume_acft"], rel=0.02)


def test_the_flood_is_looked_up_again_once_the_volume_is_there(lacking, monkeypatch):
    from openeap.research import reservoir as RS

    monkeypatch.setattr(RS, "look", lambda *a, **k: None)  # a lake whose end the lidar doesn't show
    said = []
    lookup.run_research(lacking, FakeHttp(), printer=said.append)
    assert f"  ✗ {LOCATIONS_STEP}: {NO_VOLUME}" in said, said
    ev = lacking.evidence()
    assert ev.failed()[LOCATIONS_STEP] == NO_VOLUME and not ev.get("downstream.screening_flood") and not E.flood_is_stale(lacking)
    lacking.record("dam.max_storage_acft", 3000.0, "user: drawings (2026-12-27)")
    assert E.flood_is_stale(lacking)
    from openeap.research.collect import FLOOD_STEPS

    lookup.run_research(lacking, FakeHttp(), printer=said.append, only=FLOOD_STEPS)
    assert not E.flood_is_stale(lacking) and lacking.evidence().first("downstream.screening_flood")["volume_acft"] == 3000 and LOCATIONS_STEP not in lacking.evidence().failed()


@pytest.mark.parametrize("lacks, kept, shape", [("maxStorage", dict(normalStorage=9000), {}), ("normalStorage", dict(maxStorage=1500, nidStorage=1500), dict(rows=[[324.5, 200.0, 0.0], [365.6, 260.0, 9000.0], [368.0, 270.0, 9600.0]]))])
def test_a_measured_volume_that_contradicts_the_record_is_not_filled_in(tmp_path, lacks, kept, shape):
    """More water at normal pool than at the top of the dam: the check of the two would fail, and nobody could pass it."""
    from openeap.research import reservoir as RS

    d = draft_without(tmp_path, lacks, **kept)
    ev = with_shape(d, **shape)
    path = "dam.max_storage_acft" if lacks == "maxStorage" else "dam.normal_storage_acft"
    if lacks == "maxStorage":  # what stands below the lake is the record's own, so only a lidar that saw the lake much higher or lower gives less at the top
        ev.facts = [f for f in ev.facts if f.key != "reservoir.shape"]
        ev.add(key="reservoir.shape", value={**SHAPE, "rows": [[324.5, 1.0, 0.0], [365.6, 1.5, 40.0], [368.0, 1.6, 44.0]]}, units="", source="USGS 3DEP lidar (bare earth)", url="u", origin="derived")
        ev.save()
    got = RS.gap(ev, E._OnRecord(d), d.get("datum_offset_ft"), path[4:])
    odd = got[0] < 9000 if lacks == "maxStorage" else got[0] > 1500
    E.autofill(d)
    s = by_path(E.assess(d))[path]
    assert odd and d.get(path) is None and s.status == "suggested" and "a rough guess from the" in s.message, (got, s)


# ------------------------------------------------------------------ the dam's length

def bank(*corners, top=350.0, floor=300.0, wide=20.0, wall=2.0):
    """Ground (feet) with a bank along these corners on level land, as find_dam reads it."""
    from shapely import distance, points
    from shapely.geometry import LineString

    line = LineString(corners)
    return lambda p: np.maximum(top - np.maximum(distance(line, points(np.asarray(p, float))) - wide / 2, 0) / wall, floor)


def found(x=0.0, y=0.0, down=(0.0, -1.0), crest=350.0, water=None, height=50.0) -> find_dam.Found:
    return find_dam.Found(x, y, down, crest, 0.0, 1.0, 1.0, 1.0, height, water, height, 1.0)


def test_the_walk_goes_to_both_ends_of_a_bank():
    got = find_dam.walk(bank((-300, 0), (450, 0)), found())
    assert got.why == ("low", "low") and got.left_ft == pytest.approx(450, abs=15) and got.right_ft == pytest.approx(300, abs=15) and got.length_ft == got.left_ft + got.right_ft  # looking south the left end is in the east
    assert got.path[0][0] == pytest.approx(450, abs=15) and got.path[-1][0] == pytest.approx(-300, abs=15) and abs(got.path[:, 1]).max() < 5


def test_the_walk_follows_a_bend_and_a_line_laid_askew():
    bent = bank((-700, 260), (0, 0), (600, 0), (1100, 300))
    got = find_dam.walk(bent, found())
    assert got.length_ft == pytest.approx(np.hypot(700, 260) + 600 + np.hypot(500, 300), rel=0.04), got
    a = np.radians(8.0)
    assert find_dam.walk(bank((-400, 0), (400, 0)), found(y=-14.0, down=(float(np.sin(a)), float(-np.cos(a))))).length_ft == pytest.approx(800, rel=0.04)
    assert find_dam.walk(bank((-400, 0), (400, 0)), found(y=-40.0)).length_ft == pytest.approx(800, rel=0.04)  # the line lies on the bank's side


def test_a_spillway_and_a_hump_belong_to_the_dam_and_a_far_bank_does_not():
    plain = bank((-500, 0), (500, 0))
    notch = lambda at, wide, deep: (lambda p: plain(p) - deep * (np.abs(np.asarray(p)[:, 0] - at) < wide / 2) * (np.abs(np.asarray(p)[:, 1]) < 60))  # noqa: E731
    assert find_dam.walk(notch(300, 200, 12.0), found()).length_ft == pytest.approx(1000, rel=0.03)  # a spillway 200 ft wide
    assert find_dam.walk(notch(300, 150, -6.0), found()).length_ft == pytest.approx(1000, rel=0.03)  # a gatehouse's yard, 6 ft higher
    got = find_dam.walk(notch(250, 380, 12.0), found())
    assert got.left_ft == pytest.approx(60, abs=15) and got.why == ("low", "low")


def test_the_lake_is_no_crest_where_a_wall_has_an_opening():
    """Kensington Dam in Connecticut (CT00250), a wall one foot higher than its lake. At the overflow the walk went out over the water, which is as level as a crest and has the valley below it."""
    wall = bank((-600, 0), (600, 0), wide=6.0, wall=0.2)

    def z(p):
        x, y = np.asarray(p, float).T
        overflow = (np.abs(x - 200) < 100) & (np.abs(y) < 10)
        return np.where(np.abs(x) > 500, 362.0, np.where(overflow, 345.0, np.maximum(wall(p), np.where(y > 0, 349.0, 300.0))))

    got = find_dam.walk(z, found(water=349.0))
    assert got.length_ft == pytest.approx(1000, abs=30) and got.why == ("high", "high") and np.abs(got.path[:, 1]).max() < 10


def test_the_walk_ends_at_the_hillside_and_where_the_ground_beside_the_crest_is_level():
    hill = bank((-2000, 0), (2000, 0))
    slope = lambda p: np.maximum(hill(p), 300.0 + np.maximum(np.asarray(p)[:, 0] - 200, 0) * 0.25)  # noqa: E731  (350 ft at 400)
    got = find_dam.walk(slope, found())
    assert got.why[0] == "high" and 360 <= got.left_ft <= 400
    flat = lambda p: np.where(np.asarray(p)[:, 0] > 350, 349.5, hill(p))  # noqa: E731
    got = find_dam.walk(flat, found())
    assert got.why[0] == "level" and got.left_ft == pytest.approx(350, abs=15)
    gentle = lambda p: np.where(np.asarray(p)[:, 0] > 200, 350.0 + 0.05 * np.asarray(p)[:, 1], hill(p))  # noqa: E731  (a hillside that falls downstream is no crest)
    assert find_dam.walk(gentle, found()).left_ft == pytest.approx(200, abs=15)


def test_the_length_comes_out_of_the_lidar_when_only_a_guess_is_known():
    """The made-up dam reaches from one hillside to the other: 700 ft at the level of its crest."""
    v = place.look(FakeHttp(), LON, LAT, place.GUESSES_FT[0], 50.0)
    got = place.length(FakeHttp(), v, 50.0)
    assert v["sure"] and got["length_clear"] and got["length_ft"] == pytest.approx(680, abs=40) and set(got["ends"]) <= {"high", "level"}
    full = lambda lon, lat: np.where(local_ft(lon, np.asarray(lat))[1] > 12, np.maximum(dem_ft(lon, lat), 349.5), dem_ft(lon, lat))  # noqa: E731
    got = place.length(FakeHttp(full), {**v, "water_ft": 349.5}, 50.0)
    assert got and not got["length_clear"]  # the river runs over it


def test_a_road_that_never_ends_is_no_dam(monkeypatch):
    from openeap.hec import ground as G

    z = bank((-90_000, 0), (90_000, 0))
    asked = []

    class Land:
        def between(self, p):
            return z(np.asarray(p) - self.o)

    def fetch(area, epsg, step, http, *a):
        land = Land()
        land.o = np.array([area.centroid.x, area.centroid.y])
        asked.append(round(area.bounds[2] - area.bounds[0]))
        return land

    monkeypatch.setattr(G, "fetch", fetch)
    v = {"middle": [LON, LAT], "left": [LON + 0.0007, LAT], "right": [LON - 0.0007, LAT], "crest_ft": 350.0, "water_ft": None, "drop_ft": 50.0, "crest_share": 1.0, "drop_share": 1.0, "pool_share": 1.0, "clear": True}
    monkeypatch.setattr(find_dam, "walk", lambda z, f, real=find_dam.walk: real(lambda p: np.where(np.abs(np.asarray(p)[:, 0]) < asked[-1] / 2, z(p), np.nan), f))
    assert place.length(None, v, 50.0) is None and asked == [4000, 10_000, 24_000]


@pytest.fixture
def without_length(lacking, monkeypatch):
    fake_nid(monkeypatch, {**OTHERS, "XX00001": dict(name="TEST DAM", latitude=LAT, longitude=LON, damHeight=50, hazardId=4, nidStorage=3000, normalStorage=1000)})
    lacking.data["dam"].update(max_storage_acft=3000.0, normal_storage_acft=1000.0)
    lacking.data["dam"].pop("crest_length_ft")
    lacking.save()
    return lacking


def test_the_search_measures_the_length_and_guided_setup_fills_it_in(without_length, monkeypatch):
    from openeap.research import collect

    d, said, used = without_length, [], []
    monkeypatch.setattr(collect, "_on_the_line", lambda z, seen, long, real=collect._on_the_line: used.append(long) or real(z, seen, long))
    lookup.run_research(d, FakeHttp(), printer=said.append)
    v = place.known(d.evidence())
    assert used == [v["length_ft"]]  # the steps after it go by the measured length
    assert f"  ✓ {PLACE_STEP}" in said and v["length_clear"] and v["length_ft"] == pytest.approx(680, abs=40) and "no record has the dam's length" in d.evidence().get(place.FACT)[0].note, said
    assert v["sure"] and place.far_ft(v["left"], v["right"]) == pytest.approx(v["length_ft"], abs=5)  # and the dam's line has that length
    E.autofill(d)
    st = by_path(E.assess(d))["dam.crest_length_ft"]
    assert d.get("dam.crest_length_ft") == v["length_ft"] and st.status == "done" and not st.ask
    assert "USGS 3DEP lidar (bare earth), along the crest of the dam from end to end" in d.sources["dam.crest_length_ft"]
    lookup.run_research(d, FakeHttp(), printer=said.append)  # its own number doesn't pass for the record's
    assert place.known(d.evidence())["length_ft"] == v["length_ft"] and not [x for x in E.autofill(d) if "length" in x.lower()] and d.get("dam.crest_length_ft") == v["length_ft"]
    E.autofill(d)
    run = Run(d.validate()[0], d.root / "out", offline=True)
    check = next(c for c in stage_research(run).checks if c.id == "research.auto.dam.crest_length_ft")
    assert check.status == Status.SIGNOFF and f"{v['length_ft']:,.0f} ft" in check.message and "Confirm it" in check.message
    stage_intake(run)
    assert run.record.values["dam.crest_length_ft"]["method"] == "measured in the research"
    d.sources["dam.crest_length_ft"] = "research: National Inventory of Dams (filled in automatically 2026-12-27)"
    check = next(c for c in stage_research(Run(d.validate()[0], d.root / "out", offline=True)).checks if c.id == "research.auto.dam.crest_length_ft")
    assert check.status == Status.INFO and "Confirm it" not in check.message  # a length on record needs no approval


def test_a_length_that_somebody_enters_counts(without_length):
    d = without_length
    lookup.run_research(d, FakeHttp(), printer=lambda s: None)
    E.autofill(d)
    d.record("dam.crest_length_ft", 610.0, "user: drawings (2026-12-27)")
    lookup.run_research(d, FakeHttp(), printer=lambda s: None)
    v = place.known(d.evidence())
    assert "length_ft" not in v and place.far_ft(v["left"], v["right"]) == pytest.approx(610, abs=5)
    E.autofill(d)
    assert d.get("dam.crest_length_ft") == 610.0


def test_the_inventorys_length_comes_before_the_lidars(lacking, monkeypatch):
    lacking.data["dam"].pop("crest_length_ft")  # typed by hand, with its number in the inventory
    walked = {"length_ft": 620.0, "length_clear": True, "ends": ["high", "high"], "whole": {}, "path": [[-76.9989, 38.9998], [-77.0011, 39.0001]]}
    monkeypatch.setattr(place, "length", lambda *a: walked)
    lookup.run_research(lacking, FakeHttp(), printer=lambda s: None)
    v = place.known(lacking.evidence())
    assert "length_ft" not in v and place.far_ft(v["left"], v["right"]) == pytest.approx(400, abs=5) and place.far_ft(*v["path"]) == pytest.approx(400, abs=5)  # and the crest ends where the dam on record does
    E.autofill(lacking)
    assert lacking.get("dam.crest_length_ft") == 400.0 and "National Inventory" in lacking.sources["dam.crest_length_ft"]


def test_a_length_that_hardly_shows_is_offered(without_length, monkeypatch):
    d = without_length
    monkeypatch.setattr(place, "length", lambda *a: {"length_ft": 540.0, "length_clear": False, "ends": ["high", "unknown"], "whole": {}, "path": []})
    lookup.run_research(d, FakeHttp(), printer=lambda s: None)
    E.autofill(d)
    s = by_path(E.assess(d))["dam.crest_length_ft"]
    assert d.get("dam.crest_length_ft") is None and s.status == "suggested" and s.suggestions[0].value == 540.0 and "a rough guess from the lidar" in s.message


def test_no_length_and_no_dam_in_the_lidar_still_lets_the_search_go_on(without_length, monkeypatch):
    said = []
    monkeypatch.setattr(place, "look", lambda *a, **k: None)
    lookup.run_research(without_length, FakeHttp(), printer=said.append)
    assert any(s.startswith(f"  ✗ {PLACE_STEP}: the lidar shows nothing like a dam") for s in said) and not any("mistake of OpenEAP" in s for s in said) and f"  ✓ {LOCATIONS_STEP}" in said, said
    from openeap.research.collect import FLOOD_STEPS

    said.clear()
    lookup.run_research(without_length, FakeHttp(), printer=said.append, only=FLOOD_STEPS)
    assert not any("mistake of OpenEAP" in s for s in said) and f"  ✓ {LOCATIONS_STEP}" in said, said


def test_the_plan_says_whose_volumes_they_are(tmp_path):
    d = draft_without(tmp_path, "maxStorage")
    with_shape(d)
    E.autofill(d)
    run = Run(d.validate()[0], tmp_path / "out", offline=True)
    checks = {c.id: c for c in stage_intake(run).checks}
    assert _held(run, run.project.dam.crest, "max_storage_acft") == "7,200 ac-ft, measured in the lidar; none on record" and _held(run, run.project.dam.normal_pool_elev_ft, "normal_storage_acft") == "600 ac-ft"
    assert checks["intake.volume_at_top"].status == Status.INFO and "No record gives a volume to hold it against" in checks["intake.volume_at_top"].message
    assert run.record.values["dam.max_storage_acft"]["method"] == "measured in the research"


def test_a_volume_that_openeap_has_measured_is_not_called_one_on_record(tmp_path):
    """A small dam in North Carolina has no volume at normal pool on record. OpenEAP filled it in from the lidar, and then the gate said that the volume below the lake came from the one on record."""
    d = draft_without(tmp_path, "normalStorage")
    with_shape(d)
    E.autofill(d)
    p = d.validate()[0]
    assert p.dam.normal_storage_acft and "3DEP lidar" in p.input_sources["dam.normal_storage_acft"]
    says = {c.id: c for c in stage_intake(Run(p, tmp_path / "out", offline=True)).checks}["intake.volume_at_top"].message
    assert "no volume on record for normal pool" in says and "acre-feet on record for normal pool" not in says, says


def test_only_the_latest_attempt_of_a_step_counts():
    ev = EvidenceLog(log=["2026-12-27T01:00:00+00:00 A step failed: no answer: 500", "2026-12-27T01:00:01+00:00 Another ok", "2026-12-27T01:00:02+00:00 official-source collection finished",
                          "2026-12-27T02:00:00+00:00 Another failed: gone", "2026-12-27T02:00:01+00:00 B failed: once", "2026-12-27T02:00:02+00:00 B ok"])
    assert ev.failed() == {"A step": "no answer: 500", "Another": "gone"}
    assert json.loads(ev.model_dump_json())["log"]
