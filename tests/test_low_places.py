"""Low places in a reservoir's rim away from its dam: a large flood leaves there into another valley, and the engineer is asked about it. In the made-up valley of test_reservoir with a second one beside it."""

import math
from types import SimpleNamespace as NS

import numpy as np
import pytest
from test_large_rivers import river
from test_reservoir import CREST, LAKE, LINE, SILL, valley

from openeap.eap import build
from openeap.gates import Status
from openeap.hec import ground as G
from openeap.hec.ground import Ground
from openeap.pipeline import stage_hydrology
from openeap.research import low_places as LP
from openeap.research import reservoir as RS
from openeap.research.evidence import EvidenceLog

SADDLE = 337.0  # 3 ft under the top of the dam


def two(x, y, saddle=((-1400.0, 200.0),), joined: float | None = None, fall: float = 0.005):
    """Behind the hill on the right runs another stream, east like the first one and 50 ft lower. saddle: cuts through the hill between the two, (feet downstream of the dam, width), highest 700 ft from the first stream.
    fall: of their ground to both sides, ft per ft. joined: there the second stream takes up the first one."""
    z = np.minimum(valley(x, y), 250 - 0.01 * x + 0.2 * np.abs(y + 2600))
    for at, wide in saddle:
        z = np.where((np.abs(x - at) < wide / 2) & (y < -200) & (y > -2400), np.minimum(z, SADDLE - fall * np.abs(y + 700)), z)
    return z if joined is None else np.where((np.abs(x - joined) < 100) & (y < 0) & (y > -2600), np.minimum(z, 270 - 0.01 * x), z)


@pytest.fixture
def look(monkeypatch):
    """The reservoir as research sees it on such a ground, and how often it looked at all of it on fine cells."""
    from pyproj import Transformer

    epsg, _ = G.projection(-77.1, 39.1, "MD")
    to, back = Transformer.from_crs(4326, epsg, always_xy=True), Transformer.from_crs(epsg, 4326, always_xy=True)
    x0, y0 = to.transform(-77.1, 39.1)
    at = lambda q: list(back.transform(x0 + q[0], y0 + q[1]))  # noqa: E731
    seen = {"middle": [-77.1, 39.1], "left": at(LINE[0]), "right": at(LINE[1]), "crest_ft": CREST, "water_ft": LAKE, "clear": True}

    def go(of=two, **k):
        steps = []

        def fetch(area, code, step, http):
            a, b, c, d = area.bounds
            x, y = a + (np.arange(int(np.ceil((c - a) / step))) + 0.5) * step, d - (np.arange(int(np.ceil((d - b) / step))) + 0.5) * step
            steps.append(step)
            return Ground(of(*np.meshgrid(x - x0, y - y0), **k, **({"step": step} if of is not two else {})).astype("float32"), a, d, step, epsg)

        monkeypatch.setattr(G, "fetch", fetch)
        v = RS.look(None, seen, 40.0, 9.0, "MD")
        for w in (v["way_out"], *v["others"]):
            for key in ("at", "meets"):
                if w.get(key):
                    w[key] = [round(float(p - q)) for p, q in zip(to.transform(*w[key]), (x0, y0))]
        return v, sum(s == RS.CELL_FT for s in steps)

    return go


def test_a_saddle_far_from_the_dam_is_found(look):
    v, looks = look()
    (w,) = v["others"]
    assert w["ft"] == SADDLE and w["weir_ft"] == pytest.approx(200, rel=0.15) and looks == 1
    assert abs(w["at"][0] + 1400) < 110 and abs(w["at"][1] + 700) < 15 and w["up_ft"] == pytest.approx(1400, abs=110)
    assert w["back"] is False and w["meets"] is None  # the other stream leaves for good
    assert v["way_out"]["ft"] == pytest.approx(SILL, abs=0.2) and "back" not in v["way_out"]  # the spillway stays what it was
    assert look(saddle=())[0]["others"] == []


def test_a_saddle_that_is_level_farther_than_the_closer_look_goes_counts_with_all_its_width(look):
    """The water of that look began and ended in one cell of the wider ground, so the saddle came out 26 instead of 200 ft wide."""
    (w,) = look(saddle=((-1400.0, 400.0),), fall=0.0002)[0]["others"]
    assert w["ft"] == pytest.approx(SADDLE, abs=0.02) and w["weir_ft"] == pytest.approx(400, rel=0.15)


def test_water_that_comes_back_to_the_stream_near_the_place_belongs_to_the_flood_below_the_dam(look):
    near, far = (look(joined=x)[0]["others"][0] for x in (1500.0, 5500.0))
    assert near["back"] and math.dist(near["meets"], (1500, -2600)) < 250
    assert not far["back"] and math.dist(far["meets"], (5500, -2600)) < 250  # two valleys over more than a mile, and one of them on no map


def test_two_cuts_through_one_saddle_are_one_place_and_one_near_the_dam_is_its_spillway(look):
    assert len(look(saddle=((-1400.0, 100.0), (-1100.0, 60.0)))[0]["others"]) == 1
    assert len(look(saddle=((-1400.0, 100.0), (-700.0, 60.0)))[0]["others"]) == 2
    assert look(saddle=((-300.0, 100.0),))[0]["others"] == []
    assert len(look(saddle=((-450.0, 100.0),))[0]["others"]) == 1


def test_a_thin_wall_across_the_saddle_closes_it(look):
    """A dike or a wall that is thinner than the cells of the look at the whole reservoir."""
    walled = lambda x, y, step, top=341.0: np.where((np.abs(x + 1400) < 110) & (np.abs(y + 700) < 6) & (step < 5), top, two(x, y))  # noqa: E731
    assert look(walled)[0]["others"] == []
    (w,) = look(walled, top=338.5)[0]["others"]
    assert w["ft"] == 338.5 and abs(w["at"][1] + 700) < 15  # and a lower one has its own level


def test_a_narrow_place_that_leads_into_an_arm_of_the_reservoir_is_no_way_out(look):
    """At SC01163 and MN00544 the wide cells of the first look closed a gap on the way into an arm of the lake. The fine look then ended behind that gap, and took it for a saddle."""
    def arm(x, y, step, sill=SADDLE):
        z = two(x, y, saddle=())
        z = np.where((np.abs(x + 1400) < 500) & (np.abs(y + 1300) < 250), 322.0, z)
        z = np.where((np.abs(x + 1400) < 100) & (y < -1500) & (y > -2400), np.minimum(z, 346.0), z)  # above the top of the dam it is open to the other valley
        return z if step > 35 else np.where((np.abs(x + 1400) < 30) & (y < -200) & (y > -1060), np.minimum(z, sill), z)

    v, looks = look(arm)
    plain = look(saddle=())[0]
    assert v["others"] == [] and looks > 1  # once more, with the whole arm
    acres = lambda v: v["rows"][RS.STEPS][1]  # noqa: E731
    assert acres(v) - acres(plain) == pytest.approx(1000 * 500 / 43560, rel=0.15)
    assert v["way_out"]["ft"] == pytest.approx(SILL, abs=0.2)
    v, looks = look(arm, sill=333.0)  # and the gap doesn't become the lowest way out, though it is lower than the spillway
    assert v["way_out"]["ft"] == pytest.approx(SILL, abs=0.2) and v["others"] == [] and looks > 1


# ------------------------------------------------------------------ what is said about them

LON, LAT = -77.1, 39.1


def place(ft: float, north_ft: float = 3000.0, **k) -> dict:
    return {"ft": ft, "weir_ft": 204.0, "along_ft": 0.0, "up_ft": north_ft, "back": False, "at": [LON, LAT + north_ft * 0.3048 / 111_320], **k}


def dam(**k) -> NS:
    return NS(**{**dict(latitude=LAT, longitude=LON, crest_elev_ft=100.0, height_ft=40.0, streambed_elev_ft=60.0, crest_length_ft=800.0, outlets=[]), **k})


def known(*others, main=None, offset=None) -> EvidenceLog:
    ev = EvidenceLog()
    way = main or {"ft": 330.0, "weir_ft": 70.0, "along_ft": 460.0, "up_ft": 0.0, "at": [LON, LAT]}
    ev.add(key=RS.FACT, value={"crest_ft": 340.0, "water_ft": 320.0, "way_out": way, "others": list(others)}, source="lidar", url="https://elevation.nationalmap.gov/", method="")
    if offset is not None:
        ev.add(key="project.datum_offset_ft", value=offset, source="lidar", url="https://elevation.nationalmap.gov/", method="")
    return ev


def test_only_places_that_the_reservoir_runs_over_count():
    ev = known(place(337.0), place(336.0, back=True), place(339.0, 5000.0))
    levels = lambda pool, ev=ev, offset=None: [w["level_ft"] for w in LP.reached(ev, dam(), offset, pool)]  # noqa: E731
    assert levels(97.4) == [] and levels(97.5) == [97.0] and levels(99.5) == [97.0, 99.0]  # half a foot over it. The levels count down from the top of the dam
    assert levels(99.5, offset=241.0) == [96.0, 98.0]  # NAVD88 less the project's levels, where that is known
    assert LP.reached(None, dam(), None, 120.0) == [] and LP.reached(EvidenceLog(), dam(), None, 120.0) == [] and LP.reached(ev, dam(crest_elev_ft=None, height_ft=None), None, 120.0) == []
    assert levels(120.0, known()) == []
    old = known()
    del old.facts[0].value["others"]  # research of an older version
    assert levels(120.0, old) == []


def test_the_lowest_way_out_counts_too_where_it_lies_away_from_the_dam():
    far = place(330.0, weir_ft=70.0)
    assert [w["level_ft"] for w in LP.reached(known(place(337.0), main=far), dam(), None, 99.0)] == [90.0, 97.0]
    assert LP.reached(known(main={**far, "back": True}), dam(), None, 99.0) == []
    assert LP.reached(known(main={**far, "up_ft": 100.0}), dam(), None, 99.0) == []  # right beside the dam
    assert LP.reached(known(main={k: v for k, v in far.items() if k != "back"}), dam(), None, 99.0) == []  # nobody followed its water


def test_nothing_where_the_lidar_does_not_show_the_top_of_the_dam(monkeypatch):
    monkeypatch.setattr(RS, "tie", lambda ev, dam: (241.0, "the lake stands at the normal pool"))
    assert LP.reached(known(place(337.0)), dam(), 241.0, 99.0) == []


def test_the_question_names_the_place_and_what_stands_there():
    ways = LP.reached(known(place(337.0), place(338.0, -5000.0)), dam(), None, 99.0)
    text = LP.says(ways[:1], dam(), 99.0)
    assert "The reservoir rises to 99.0 ft, over a low place" in text and "over a low place in its rim at 97.0 ft, 0.57 miles north of the dam (39.10821, -77.10000), about as wide as a weir of 200 ft, " \
        "from where the water does not come back to the stream within two miles of the dam. HEC-HMS" in text
    assert "don't know this place" in text and "Look at it on an aerial photo" in text and "spillway, and lets" not in text and "near" not in text
    joins = [LON, LAT - 8000 * 0.3048 / 111_320]
    assert "about as wide as a weir of 200 ft, from where the water comes back to the stream 2.1 miles away. HEC-HMS" in LP.says([{**ways[0], "meets": joins}], dam(), 99.0)
    both = LP.says(ways, dam(), 99.0, {"found": [{"nid_id": "MD00001S001", "name": "SADDLE DIKE", "longitude": LON, "latitude": LAT + 0.0085, "toward": "north"}, {"nid_id": "MD00009", "name": "MAIN", "longitude": LON, "latitude": LAT, "toward": None},
                                             {"nid_id": "MD00001S002", "name": "FAR DIKE", "longitude": LON, "latitude": ways[1]["at"][1] - 1600 * 0.3048 / 111_320, "toward": "south"}]})
    assert "over 2 low places in its rim: at 97.0 ft, 0.57 miles north of the dam" in both and "of 200 ft, near SADDLE DIKE (NID MD00001S001), from where" in both and "of the dam; at 98.0 ft, 0.95 miles south of the dam" in both and "MAIN" not in both and "FAR DIKE" not in both
    assert "don't know these places" in both and "Look at them on" in both
    assert "OpenEAP has taken the one at 97.0 ft for the spillway, and lets its water into the valley below the dam." in LP.says(ways, dam(outlets=[NS(crest_elev_ft=97.1), NS()]), 99.0)
    assert LP.left_out(ways[:1], dam(), 99.0) == ("In the design flood the reservoir rises to 99.0 ft. By the lidar the water then leaves it away from the dam too, over a low place in its rim at 97.0 ft, 0.57 miles north of the dam "
                                                  "(39.10821, -77.10000), about as wide as a weir of 200 ft, from where the water does not come back to the stream within two miles of the dam. The maps in this plan don't show "
                                                  "where that water goes.")
    assert LP.key(ways) == "97.0@39.1082,-77.1000;98.0@39.0863,-77.1000" and LP.key(ways[:1]) != LP.key(ways)


def test_the_gate_asks_and_the_plan_says_what_its_maps_leave_out(tmp_path):
    run, by = river(tmp_path, 5.0, lag_hr=2.0)
    assert "hydrology.other_ways_out" not in by and build._low_place_blocks(run) == []
    pool, top = run.record.get("sdf.peak_pool_elev_ft"), RS.top_of_dam(run.project.dam)
    run.cache["evidence"] = known(place(340.0 + pool - top - 1.0))
    c = {c.id: c for c in stage_hydrology(run).checks}["hydrology.other_ways_out"]
    assert c.status is Status.SIGNOFF and f"In the design flood water leaves the reservoir away from the dam too, by the lidar. The reservoir rises to {pool:,.1f} ft, over a low place in its rim at {pool - 1:,.1f} ft" in c.message
    assert c.value == f"{pool - 1:.1f}@39.1082,-77.1000"  # an approval doesn't count for another place
    (_, head), (_, text) = build._low_place_blocks(run)
    assert head == "Water that leaves the reservoir away from the dam" and text.startswith(f"In the design flood the reservoir rises to {pool:,.1f} ft.")
    run.cache["evidence"] = known(place(340.0 + pool - top))
    assert "hydrology.other_ways_out" not in {c.id for c in stage_hydrology(run).checks} and build._low_place_blocks(run) == []
