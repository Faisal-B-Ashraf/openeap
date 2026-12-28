"""The reservoir's volume in the lidar, in a made-up valley whose volumes are known."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from openeap.hec import ground as G
from openeap.hec.ground import Ground
from openeap.research import reservoir as RS

BED, CREST, LAKE, SILL = 300.0, 340.0, 320.0, 334.0
FALL, SIDE = 0.01, 0.1  # of the stream, and of the valley's sides: V-shaped
ACRE = 43560.0


def acft(depth: float) -> float:
    """What the valley holds behind the dam, from the ground's own formula."""
    return depth**3 / (3 * SIDE * FALL) / ACRE


def valley(x, y, spillway: bool = True, lake: float | None = LAKE):
    """The dam stands across x = 0, the water runs east. A channel on its left side is cut around the dam's end."""
    z = BED - FALL * x + SIDE * np.abs(y)
    if spillway:
        cut = SILL - 0.002 * np.abs(x)
        way = (np.abs(x) < 600) & (y > 430) & (y < 500) | (x > -600) & (x < -450) & (y > 200) & (y < 500) | (x > 450) & (x < 600) & (y > 0) & (y < 500)
        z = np.where(way, np.minimum(z, cut), z)
    if lake is not None:
        z = np.where(x < 0, np.maximum(z, lake), z)
    return np.where((np.abs(y) <= 400) & (np.abs(x) < 12), np.maximum(z, CREST), z)


def grid(west: float = -6000.0, step: float = 10.0, **kw) -> Ground:
    x, y = np.arange(west, 2500, step) + step / 2, np.arange(3000, -3000, -step) - step / 2
    return Ground(valley(*np.meshgrid(x, y), **kw).astype("float32"), west, 3000.0, step, 2248)


LINE = np.array([[0.0, 400.0], [0.0, -400.0]])  # the dam's crest from its left end to its right one


def test_the_volume_between_the_lake_and_the_top_of_the_dam():
    v = RS.measure(grid(), LINE, CREST, LAKE, 40.0)
    lake, top = v["rows"][0], v["rows"][RS.STEPS]
    assert v["whole"] and v["lake"] and v["apart"] < 0.01
    assert lake == [LAKE, pytest.approx(400 / (SIDE * FALL) / ACRE, rel=0.05), 0.0]
    assert top[0] == CREST and top[2] == pytest.approx(acft(40) - acft(20), rel=0.02)
    middle = v["rows"][RS.STEPS // 2]
    assert middle[0] == 330 and middle[2] == pytest.approx(acft(30) - acft(20), rel=0.02)
    assert v["rows"][-1][0] == CREST + 5 and v["rows"][-1][2] > top[2]


def test_a_lake_that_another_survey_shows_at_another_level_is_measured_from_there():
    """The lidar service answers from several surveys. At a dam in Ohio the lake lies 3.8 ft lower in the one than in the other, and no volume came out."""
    for told in (LAKE - 3.8, LAKE + 2.0):
        assert RS.measure(grid(), LINE, CREST, told, 40.0) == RS.measure(grid(), LINE, CREST, LAKE, 40.0)
    assert RS.measure(grid(lake=None), LINE, CREST, 338.0, 40.0)["water_ft"] == 338.0  # ground of that level is there, and nothing says that it is no lake
    assert RS.measure(grid(lake=None), LINE, CREST, 298.0, 40.0) is None  # no level stands out where there is no lake


def test_the_lowest_way_out_is_the_spillway_beside_the_dam():
    w = RS.measure(grid(), LINE, CREST, LAKE, 40.0)["way_out"]
    assert w["ft"] == pytest.approx(SILL, abs=0.2)
    assert 430 <= w["along_ft"] <= 500 and abs(w["up_ft"]) < 120  # on the left, where the channel is highest
    sides = 2 * 6 / 2.5 * 10 / 6**1.5  # and the slope of the natural ground beside it, cut off by the channel's steep walls, adds little
    assert w["weir_ft"] == pytest.approx(70 + sides, rel=0.25)
    w = RS.measure(grid(spillway=False), LINE, CREST, LAKE, 40.0)["way_out"]
    assert w["ft"] == pytest.approx(CREST, abs=1.0)  # nothing but the dam's own top and its ends


def test_a_low_place_elsewhere_around_the_reservoir_is_no_part_of_the_spillway():
    """At a dam in New Jersey (NJ00159) the ground 3,700 ft away lies 5 ft under the top of the dam, and the spillway, 100 ft on record, came out 165 ft wide."""
    g = grid()
    alone = RS.measure(g, LINE, CREST, LAKE, 40.0)["way_out"]
    x, y = np.meshgrid(g.x0 + (np.arange(g.z.shape[1]) + 0.5) * g.step, g.y1 - (np.arange(g.z.shape[0]) + 0.5) * g.step)
    g.z = np.where((np.abs(x + 1400) < 100) & (y < -200), np.minimum(g.z, 337.0), g.z)
    assert RS.measure(g, LINE, CREST, LAKE, 40.0)["way_out"] == alone


def bent(cut: tuple | None = None, thin: bool = False, west: float = -1500.0, step: float = 5.0) -> Ground:
    """The same valley with a dam that bends downstream towards its ends, 170 ft at 340 ft from its middle. cut: a spillway through its crest, (feet to the left, width, level). thin: the lidar has taken the dam for a wall."""
    x, y = np.meshgrid(np.arange(west, 1500, step) + step / 2, np.arange(1500, -1500, -step) - step / 2)
    ground = BED - FALL * x + SIDE * np.abs(y)
    dam = (np.abs(y) <= 400) & (np.abs(x - 0.0015 * y**2) < 14) & (not thin)
    z = np.where(dam, np.maximum(ground, CREST), ground)
    if cut:
        z = np.where(dam & (np.abs(y - cut[0]) < cut[1] / 2), cut[2], z)
    lake = (x < 0.0015 * y**2 - (14 if not thin else 0)) & (z < LAKE)
    return Ground(np.where(lake, LAKE, z).astype("float32"), west, 1500.0, step, 2248)


def test_a_spillway_between_the_two_ends_of_the_dam_is_the_way_out():
    whole = RS.measure(bent((250.0, 60.0, 333.0), west=-6000.0, step=10.0), LINE, CREST, LAKE, 40.0)
    assert whole["whole"] and whole["way_out"]["ft"] >= 339.0  # the line between the ends is closed there
    w = RS.over(bent((250.0, 60.0, 333.0)), LINE, CREST, LAKE, 40.0)
    assert w["ft"] == 333.0 and 220 <= w["along_ft"] <= 280 and w["crest_ft"] == pytest.approx(CREST, abs=0.2)
    assert w["weir_ft"] == pytest.approx(60 * math.hypot(1, 0.003 * 250), rel=0.15)  # along the dam's own crest, which runs at an angle there
    assert w["up_ft"] == pytest.approx(-0.0015 * w["along_ft"] ** 2, abs=30)  # where the dam is, not on the straight line
    turned = RS.over(bent((-250.0, 60.0, 333.0)), LINE, CREST, LAKE, 40.0)
    assert turned["ft"] == 333.0 and -280 <= turned["along_ft"] <= -220


def test_a_lake_that_runs_off_onto_a_ledge():
    """Below the opening the ground lies as high as the lake for a while, out past the end of the dam. At a dam in Connecticut (CT00012) OpenEAP took such a ledge for a part of the lake, and its far end for the way out."""
    g = bent((150.0, 60.0, LAKE - 0.2))
    x, y = np.meshgrid(g.x0 + (np.arange(g.z.shape[1]) + 0.5) * g.step, g.y1 - (np.arange(g.z.shape[0]) + 0.5) * g.step)
    off = x - 0.0015 * y**2
    g.z[(off > 10) & (off < 60) & (y > 115) & (y < 600)] = LAKE - 0.4
    w = RS.over(g, LINE, CREST, LAKE, 40.0)
    assert 115 <= w["along_ft"] <= 185 and w["ft"] == pytest.approx(LAKE, abs=0.5) and w["weir_ft"] == pytest.approx(60, rel=0.3)  # in the opening, to a cell of 5 ft


def test_another_low_place_of_the_crest_is_no_part_of_the_spillway():
    two = bent((250.0, 60.0, 333.0))
    other = bent((-200.0, 100.0, 336.0))
    two.z = np.minimum(two.z, other.z)
    one = RS.over(bent((250.0, 60.0, 333.0)), LINE, CREST, LAKE, 40.0)
    assert RS.over(two, LINE, CREST, LAKE, 40.0)["weir_ft"] == pytest.approx(one["weir_ft"], rel=0.02)
    at = lambda ft, along, weir: {"ft": ft, "along_ft": along, "up_ft": 0, "weir_ft": weir}  # noqa: E731
    assert RS.together(at(333.0, 420, 50.0), at(333.0, 390, 30.0), CREST) == at(333.0, 420, 50.0)  # one opening at the end of the dam, seen twice
    assert RS.together(at(333.0, 420, 30.0), at(334.0, 390, 50.0), CREST) == at(333.0, 420, pytest.approx(50 * (6 / 7) ** 1.5, abs=0.1))
    assert RS.together(at(336.5, 420, 50.0), at(333.0, -390, 30.0), CREST) == at(333.0, -390, 30.0)


def test_a_spillway_that_begins_inside_the_end_of_the_dam_and_goes_on_beyond_it():
    """Each of the two looks saw its own part of such a spillway, and the wider part counted: 85 ft of 120 at a dam in Kansas (KS04536)."""
    g = bent()
    x, y = np.meshgrid(g.x0 + (np.arange(g.z.shape[1]) + 0.5) * g.step, g.y1 - (np.arange(g.z.shape[0]) + 0.5) * g.step)
    off = np.abs(x - 0.0015 * y**2)
    channel = (off < 260) & (y > 370) & (y < 470) | (off > 160) & (off < 260) & (y > 0) & (y < 470)
    g.z = np.where(channel, np.minimum(g.z, 333.0 - 0.002 * off), g.z)
    w = RS.over(g, LINE, CREST, LAKE, 40.0)
    assert w["ft"] == pytest.approx(333.0, abs=0.1) and 370 <= w["along_ft"] <= 470 and w["weir_ft"] == pytest.approx(100, rel=0.12)


def test_ground_as_high_as_the_lake_beyond_the_end_of_the_dam():
    """Where the lake itself runs off, such ground looks like a part of it, and the opening went on along all of its edge: 942 ft instead of 59 at a dam in Pennsylvania (PA00692)."""
    g = bent((370.0, 60.0, LAKE - 0.2))
    x, y = np.meshgrid(g.x0 + (np.arange(g.z.shape[1]) + 0.5) * g.step, g.y1 - (np.arange(g.z.shape[0]) + 0.5) * g.step)
    off = x - 0.0015 * y**2
    level = (off > -300) & (off < 14) & (y > 400) & (y < 900) | (off > -300) & (off < -14) & (y > 150) & (y < 900)
    g.z = np.where(level, LAKE - 0.2, np.where((off >= 14) & (y > 0) & (y < 900), np.minimum(g.z, LAKE - 0.2 - 0.05 * (off - 14)), g.z))
    w = RS.over(g, LINE, CREST, LAKE, 40.0)
    assert w["ft"] == pytest.approx(LAKE, abs=0.5) and 340 <= w["along_ft"] <= 400 and w["weir_ft"] < 90


def test_an_opening_in_the_crest_though_there_is_a_lower_way_beyond_the_end():
    g = bent((250.0, 60.0, 333.0))
    x, y = np.meshgrid(g.x0 + (np.arange(g.z.shape[1]) + 0.5) * g.step, g.y1 - (np.arange(g.z.shape[0]) + 0.5) * g.step)
    channel = (np.abs(x) < 600) & (y > 500) & (y < 560) | (np.abs(np.abs(x) - 525) < 75) & (y > 100) & (y < 560)
    alone = RS.over(g, LINE, CREST, LAKE, 40.0)
    g.z = np.where(channel, np.minimum(g.z, 330.0 - 0.002 * np.abs(x)), g.z)  # highest beside the dam's end
    both = RS.over(g, LINE, CREST, LAKE, 40.0)
    assert both["ft"] == alone["ft"] == 333.0 and both["along_ft"] == alone["along_ft"] and both["weir_ft"] == pytest.approx(alone["weir_ft"], rel=0.05)


@pytest.mark.parametrize("ground", [{}, {"cut": (250.0, 60.0, 339.2)}, {"thin": True}])
def test_a_crest_without_an_opening(ground):
    """A dam that bends has none, however low the ground lies under the straight line between its ends. Nor is a dip of less than a foot one, or a wall that the lidar doesn't show."""
    assert RS.over(bent(**ground), LINE, CREST, LAKE, 40.0) is None


def test_the_lower_one_of_two_ways_out_counts(monkeypatch):
    from pyproj import Transformer

    x0, y0 = Transformer.from_crs(4326, 2248, always_xy=True).transform(-77.0, 39.0)
    back = Transformer.from_crs(2248, 4326, always_xy=True)
    seen = {"middle": back.transform(x0, y0), "left": back.transform(x0, y0 + 400), "right": back.transform(x0, y0 - 400), "crest_ft": CREST, "water_ft": LAKE}
    cut, steps = [None], []

    def fetch(area, epsg, step, http):
        (w, s, e, n), h = area.bounds, step / 2
        x, y = np.meshgrid(np.arange(w, e, step) + h - x0, np.arange(n, s, -step) - h - y0)
        z = valley(x, y)
        steps.append(step)
        return Ground((z if cut[0] is None else np.where((np.abs(x) < 12) & (np.abs(y - 100) < 40), cut[0], z)).astype("float32"), w, n, step, epsg)

    monkeypatch.setattr(G, "projection", lambda *a: (2248, ""))
    monkeypatch.setattr(G, "fetch", fetch)
    ways = []
    for cut[0] in (None, 330.0, 336.0):
        ways.append(RS.look(None, seen, 40.0)["way_out"])
    assert min(steps) == RS.FINE_FT  # the crest is looked at closely
    assert [w["ft"] for w in ways] == [pytest.approx(SILL, abs=0.2), 330.0, pytest.approx(SILL, abs=0.2)]
    assert ways[1]["weir_ft"] == pytest.approx(80.0, rel=0.12) and ways[2]["weir_ft"] == pytest.approx(ways[0]["weir_ft"], rel=0.01)  # each by itself
    assert 60 <= ways[1]["along_ft"] <= 140 and ways[2]["along_ft"] > 400 and back.transform(x0, y0 + ways[1]["along_ft"])[1] == pytest.approx(ways[1]["at"][1], abs=1e-4)


def cornered(x, y):
    """The lake reaches into a side valley on the left. The dam turns downstream there, 100 ft from the stream, and runs on along that arm of the lake for 520 ft to a hill. In that part it has its spillway, 60 ft wide."""
    z = BED - FALL * x + SIDE * np.abs(y)
    arm = (y > 100) & (np.abs(x + 40) < 560)
    z = np.where(arm, np.minimum(z, np.where(y < 610, 315.0, 320.5 + 0.02 * (y - 610))), np.where((x >= 520) & (y > 60), 360.0, z))
    z = np.where((x < 0) | arm, np.maximum(z, LAKE), z)
    z = np.where((np.abs(x) < 12) & (np.abs(y + 144) < 256) | (np.abs(y - 100) < 12) & (np.abs(x - 254) < 266), np.maximum(z, CREST), z)
    return np.where((np.abs(y - 100) < 12) & (np.abs(x - 330) < 30), 334.0, z)


def test_a_dam_that_turns_a_corner(monkeypatch):
    """A straight line as long as this dam goes on through the lake, and the reservoir then seemed to run out around its end, at the level of the lake. So at Benbrook Lake in Texas and at SC01163, where the spillway lies 4 ft
    under the top of the dam and came out 18 ft under it."""
    from pyproj import Transformer

    x0, y0 = Transformer.from_crs(4326, 2248, always_xy=True).transform(-77.0, 39.0)
    back = Transformer.from_crs(2248, 4326, always_xy=True)
    place = lambda x, y: list(back.transform(x0 + x, y0 + y))  # noqa: E731

    def fetch(area, epsg, step, http):
        (w, s, e, n), h = area.bounds, step / 2
        x, y = np.meshgrid(np.arange(w, e, step) + h - x0, np.arange(n, s, -step) - h - y0)
        return Ground(cornered(x, y).astype("float32"), w, n, step, epsg)

    monkeypatch.setattr(G, "projection", lambda *a: (2248, ""))
    monkeypatch.setattr(G, "fetch", fetch)
    seen = {"middle": place(0, 110), "left": place(0, 620), "right": place(0, -400), "crest_ft": CREST, "water_ft": LAKE}
    assert RS.look(None, seen, 36.0)["way_out"]["ft"] < 321.0
    v = RS.look(None, {**seen, "path": [place(520, 100), place(0, 100), place(0, -400)]}, 36.0)
    w = v["way_out"]
    assert w["ft"] == 334.0 and w["along_ft"] == pytest.approx(320, abs=35) and abs(w["up_ft"]) < 20 and w["weir_ft"] == pytest.approx(60, rel=0.3)
    assert math.dist(Transformer.from_crs(4326, 2248, always_xy=True).transform(*w["at"]), (x0 + 330, y0 + 100)) < 35


def walled(x, y, sill: float = SILL, long: float = 200.0, basin: float = 324.0):
    """The valley with a spillway beside the dam's left end, in a cut that is `long` ft wide. A concrete wall 8 ft thick stands across it, bent towards the lake. In front of it the ground lies at `basin`, behind it a chute."""
    z = valley(x, y, spillway=False)
    end = 410 + long
    cut = (np.abs(x) < 600) & (y > 410) & (y < end) | (np.abs(x + 525) < 75) & (y > 100) & (y < end) | (np.abs(x - 525) < 75) & (y > 0) & (y < end)
    off = x + 40 - 30 * ((y - (410 + end) / 2) / (long / 2)) ** 2
    z = np.where(cut, np.minimum(z, np.where(off < 0, basin, 312.0 - 0.02 * off)), z)
    return np.where(cut & (np.abs(off) < 4 * math.hypot(1, 0.3)), sill, z)


def averaged(area, step: float, of) -> Ground:
    """What a map service gives: each cell the mean of the ground in it."""
    (w, s, e, n), k = area.bounds, min(math.ceil(step / 3), 5)
    x, y = w + (np.arange(k * math.ceil((e - w) / step)) + 0.5) * step / k, n - (np.arange(k * math.ceil((n - s) / step)) + 0.5) * step / k
    z = of(*np.meshgrid(x, y))
    return Ground(z.reshape(len(y) // k, k, len(x) // k, k).mean((1, 3)).astype("float32"), w, n, step, 2248)


def way_out(of, look: bool = True) -> tuple[dict, int]:
    """The lowest way out on cells of 12 ft, with and without a closer look, and how often it was looked at."""
    from shapely.geometry import box

    asked = []

    def closer(b):
        asked.append(b)
        return averaged(box(*b), RS.FINE_FT, of)

    v = RS.measure(averaged(box(-4200, -900, 1800, 2400), 12.0, of), LINE, CREST, LAKE, 40.0, closer if look else None)
    return v["way_out"], len(asked)


def test_water_does_not_leak_through_the_thin_wall_of_a_spillway():
    """At Springton Dam in Pennsylvania (PA00348) the spillway came out 6 ft too low, because the cells of 16 ft hold more of the ground on both sides of its wall than of the wall. Here nothing of the wall is left on the wider
    cells, and the highest place on the way out is the ground in front of it, 440 ft away."""
    leaks = way_out(walled, look=False)[0]
    assert leaks["ft"] == 324.0 and leaks["up_ft"] > 440
    w, looks = way_out(walled)
    assert w["ft"] == pytest.approx(SILL, abs=0.1) and looks == 1
    assert 410 < w["along_ft"] < 610 and 0 < w["up_ft"] < 60 and w["weir_ft"] == pytest.approx(200, rel=0.15)


def test_a_wall_longer_than_one_closer_look(monkeypatch):
    of = lambda x, y: walled(x, y, long=1500.0, basin=LAKE)  # noqa: E731
    w, looks = way_out(of)
    assert w["ft"] == pytest.approx(SILL, abs=0.1) and 2 <= looks <= RS.CLOSE_LOOKS and w["weir_ft"] == pytest.approx(1500, rel=0.25)
    monkeypatch.setattr(RS, "CLOSE_LOOKS", 1)
    assert way_out(of)[0]["ft"] < 330.0  # the rest of the wall leaks


def test_water_does_not_slip_through_where_two_cells_meet_at_a_corner():
    from scipy import ndimage

    g, t = Ground(np.full((40, 40), 324.0, "float32"), 0.0, 480.0, 12.0, 2248), np.arange(1.0, 480.0, 3.5)
    z = RS.closed(g, g.z, np.column_stack([t, 480 - t, np.full(len(t), SILL)]))  # a wall that runs through the corners of the cells
    water = ndimage.label(z < SILL, np.ones((3, 3)))[0]
    assert water[0, -1] and water[-1, 0] and water[0, -1] != water[-1, 0]


def test_a_lake_that_runs_off_over_a_thin_wall():
    w, looks = way_out(lambda x, y: walled(x, y, sill=LAKE + 0.1, basin=LAKE))
    assert w["ft"] == pytest.approx(LAKE + 0.1, abs=0.05) and looks <= 2 and 0 < w["up_ft"] < 60


def test_a_channel_narrower_than_the_cells():
    """The other way round: on cells of 12 ft a channel 8 ft wide between two walls is half filled with them, and the way out came out too high."""
    def of(x, y):
        z = walled(x, y)
        return np.where((np.abs(y - 510) < 4) & (np.abs(x) < 80), 330.0, z)

    w, looks = way_out(of)
    assert w["ft"] == pytest.approx(330.0, abs=0.1) and 500 < w["along_ft"] < 520 and looks <= 2 and way_out(of, look=False)[0]["ft"] != w["ft"]


def test_the_width_of_a_channel_with_steep_banks():
    """A channel 20 ft wide with banks of 1 on 1 lets out as much as a level weir of 28 ft. On cells of 12 ft each bank counts as low as its foot."""
    def of(x, y):
        z, floor = valley(x, y, spillway=False), 330.0 - 0.01 * x.clip(0)
        z = np.where((np.abs(np.abs(x) - 525) < 75) & (y > 0) & (y < 750), np.minimum(z, floor), z)  # from the lake, and back to the stream
        return np.where((np.abs(x) < 600) & (y > 380), np.minimum(z, floor + (np.abs(y - 0.3 * x - 560) - 10).clip(0)), z)

    w, _ = way_out(of)
    assert w["ft"] == pytest.approx(330.0, abs=0.3) and w["weir_ft"] == pytest.approx(28, abs=5)




def test_a_reservoir_that_goes_on_past_the_grid_is_not_measured():
    assert not RS.measure(grid(west=-2500.0), LINE, CREST, LAKE, 40.0)["whole"]


def test_the_neighbours_valley_does_not_count():
    """Behind the ridge on the left stands another hollow, lower than the top of the dam: its rain doesn't run to the lake."""
    g = grid()
    x, y = np.meshgrid(g.x0 + (np.arange(g.z.shape[1]) + 0.5) * g.step, g.y1 - (np.arange(g.z.shape[0]) + 0.5) * g.step)
    g.z[(y > 1500) & (y < 2500) & (x > -3000)] = 310.0
    assert RS.measure(g, LINE, CREST, LAKE, 40.0)["rows"][RS.STEPS][2] == pytest.approx(acft(40) - acft(20), rel=0.02)


def test_a_dry_dam_is_measured_down_to_the_ground():
    v = RS.measure(grid(lake=None), LINE, CREST, None, 40.0)
    assert not v["lake"] and v["rows"][0][0] < 305
    assert v["rows"][RS.STEPS][2] == pytest.approx(acft(40), rel=0.03)
    rows, says = RS.table(v, 0.0, 40.0, 300.0, 0.0)
    assert RS.at(rows, 40.0) == pytest.approx(acft(40), rel=0.03)


@pytest.fixture
def seen(monkeypatch):
    """The same valley on the map, as research sees it: the dam's line in the lidar, and the ground by the map service."""
    from pyproj import Transformer

    epsg, _ = G.projection(-77.1, 39.1, "MD")
    to, back = Transformer.from_crs(4326, epsg, always_xy=True), Transformer.from_crs(epsg, 4326, always_xy=True)
    x0, y0 = to.transform(-77.1, 39.1)
    asked = []

    def fetch(area, code, step, http):
        assert code == epsg
        a, b, c, d = area.bounds
        nx, ny = int(np.ceil((c - a) / step)), int(np.ceil((d - b) / step))
        x, y = a + (np.arange(nx) + 0.5) * step, d - (np.arange(ny) + 0.5) * step
        asked.append((round(step), nx, ny))
        return Ground(valley(*np.meshgrid(x - x0, y - y0)).astype("float32"), a, d, step, epsg)

    monkeypatch.setattr(G, "fetch", fetch)
    at = lambda q: list(back.transform(x0 + q[0], y0 + q[1]))  # noqa: E731
    return SimpleNamespace(line={"middle": [-77.1, 39.1], "left": at(LINE[0]), "right": at(LINE[1]), "crest_ft": CREST, "water_ft": LAKE, "clear": True}, asked=asked, to=lambda q: np.array(to.transform(*q)) - (x0, y0))


def test_a_coarse_look_finds_the_end_and_a_fine_one_measures(seen):
    v = RS.look(None, seen.line, 40.0, 9.0, "MD")
    assert v["rows"][RS.STEPS][2] == pytest.approx(acft(40) - acft(20), rel=0.02)
    assert [n for n, *_ in seen.asked] == [40, 12, 4, 4] and max(max(v[1:]) for v in seen.asked[1:]) < 700  # and the way out and the crest of the dam from close by
    x, y = seen.to(v["way_out"]["at"])
    assert abs(x) < 120 and 420 < y < 510
    assert "acre-feet between the lake at 320.0 ft and the top of the dam at 340.0 ft NAVD88" in RS.said(v)


# ------------------------------------------------------------------ the table on the project's datum

V = {"water_ft": 320.0, "lake": True, "crest_ft": 340.0, "rows": [[320.0, 10.0, 0.0], [330.0, 20.0, 150.0], [340.0, 40.0, 450.0], [345.0, 50.0, 675.0]]}


def test_below_the_lake_the_record_counts():
    rows, says = RS.table(V, 0.0, 40.0, 300.0, 80.0, 20.0)
    assert rows[0] == [0.0, 0.0] and [20.0, 80.0] in rows and [40.0, 530.0] in rows and rows[-1] == [45.0, 755.0]
    assert says == "the 80 acre-feet on record for normal pool"
    e, q = np.array(rows).T
    assert (np.diff(e) > 0).all() and (np.diff(q) > 0).all()
    assert {type(x) for r in rows for x in r} == {float}  # an approval is tied to the table as it is written, and numpy writes its numbers in another way


def test_the_record_belongs_to_the_normal_pool_not_to_the_lake_of_the_day():
    """The lake stood 5 ft below the normal pool when the lidar was flown: 75 of the 120 acre-feet on record stand between the two."""
    rows, _ = RS.table(V, 0.0, 40.0, 300.0, 120.0, 25.0)
    assert RS.at(rows, 25.0) == pytest.approx(120.0) and RS.at(rows, 20.0) == pytest.approx(45.0)
    rows, _ = RS.table(V, 0.0, 40.0, 300.0, 60.0, 18.0)  # and 2 ft above it here
    assert RS.at(rows, 20.0) == pytest.approx(80.0)
    same, _ = RS.table(V, 0.0, 40.0, 300.0, 80.0, 20.0)
    for hair in (1e-13, 1e-9, 0.04):  # levels that differ by no more than their rounding: the curve below the lake took its power from the difference
        assert RS.table(V, 0.0, 40.0, 300.0, 80.0, 20.0 - hair)[0] == [[h, pytest.approx(q, abs=0.5)] for h, q in same]


def test_a_volume_on_record_that_can_not_be():
    rows, says = RS.table(V, 0.0, 40.0, 300.0, 5000.0, 20.0)  # ten acres, 20 ft deep
    assert RS.at(rows, 20.0) == pytest.approx(200.0) and "only 200 fit below the lake" in says
    rows, says = RS.table(V, 0.0, 40.0, 300.0, 60.0, 30.0)  # the lidar shows 150 between the lake and the normal pool
    assert RS.at(rows, 20.0) == pytest.approx(200.0 / RS.BELOW, abs=0.1) and "less than what the lidar shows" in says
    rows, says = RS.table(V, 0.0, 40.0, 300.0, 0.0, None)
    assert RS.at(rows, 20.0) == pytest.approx(200.0 / RS.BELOW, abs=0.1) and says.startswith("no volume on record for normal pool")


def test_without_a_datum_the_two_tops_are_the_same_level():
    assert RS.table(V, 0.0, 41.0, None, 80.0, None)[0][-3][0] == pytest.approx(31.0)
    assert RS.table(V, 0.0, 15.0, 300.0, 80.0, None) is None  # the lake stands above the top of the dam: another datum


def test_what_the_checks_hold_the_models_against():
    ev = SimpleNamespace(first=lambda key: V if key == RS.FACT else None)
    dam = SimpleNamespace(streambed_elev_ft=0.0, crest_elev_ft=40.0, height_ft=40.0, normal_storage_acft=80.0, max_storage_acft=300.0, normal_pool_elev_ft=20.0)
    assert RS.volumes(ev, dam, 300.0) == (pytest.approx(80.0), pytest.approx(530.0))
    assert RS.volumes(None, dam, 300.0) == (80.0, 300.0)
    dam.crest_elev_ft = None
    assert RS.top_of_dam(dam) == 40.0
