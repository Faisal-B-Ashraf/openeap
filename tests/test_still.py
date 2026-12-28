"""Ground beside the stream that carries flow only from a level on (hec/still.py)."""

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString

from openeap.hec import ras1d, still
from openeap.hec.ground import Ground


def side_carries(sta, z, n, banks, blocks, levels):
    """What the right overbank carries at each level the way the finite volume solver has it, with these blocks without flow."""
    o = still.Overbank(np.array(sta, float), np.array(z, float), n, banks[1], 1, 2.0)
    mid = 0.5 * (o.near + o.far)
    for a, b, level in blocks:
        o.start[(mid > a) & (mid < b)] = level
    return np.array([o.carries(h) for h in levels])


def test_an_overbank_has_one_radius_and_the_roughness_of_what_carries_most():
    one = still.carried(np.array([900.0]), np.array([100.0]), np.array([0.05]))
    assert one == pytest.approx(1.486 / 0.05 * 900.0 * 9.0 ** (2 / 3))
    # cut into two pieces of the same roughness it carries the same, although each piece for itself would carry more together
    a, p = np.array([800.0, 100.0]), np.array([50.0, 50.0])
    assert still.carried(a, p, np.array([0.05, 0.05])) == pytest.approx(one)
    assert sum(1.486 / 0.05 * a * (a / p) ** (2 / 3)) > 1.2 * one
    # with two of them the mean goes by what each carries: 32 to 1 here
    k = a ** (5 / 3) / p ** (2 / 3) / np.array([0.1, 0.04])
    assert still.carried(a, p, np.array([0.1, 0.04])) == pytest.approx(one * 0.05 / ((k * [0.1, 0.04]).sum() / k.sum()))
    assert still.carried(np.zeros(2), np.zeros(2), np.array([0.1, 0.04])) == 0.0


def test_low_ground_behind_a_ridge_waits_until_the_water_passes_the_ridge():
    sta, z = [0, 100, 101, 140, 141, 300, 320, 330, 600, 620, 640], [130, 110, 100, 100, 108, 108, 114, 107, 107, 130, 131]
    got = still.still_ground(sta, z, [(0, 0.06), (101, 0.04), (140, 0.06)], (101.0, 140.0))
    assert len(got) == 1 and got[0][0] == pytest.approx(322, abs=6) and got[0][1] == pytest.approx(605, abs=8) and got[0][2] == pytest.approx(114.0, abs=0.01)
    # one of 40 ft is left alone
    sta[8:] = [360, 370, 372]
    assert still.still_ground(sta, z, [(0, 0.06)], (101.0, 140.0)) == []


def test_a_wide_flat_does_not_slow_the_flood_when_it_gets_wet():
    """In Pennsylvania the flood spilled onto ground half a mile wide, the overbank carried a third less at once, and the level jumped by 1.8 ft."""
    sta, z, n, banks = [0, 20, 21, 60, 61, 260, 270, 1770, 1800], [140, 110, 100, 100, 104, 104, 112, 112.5, 140], [(0, 0.06), (21, 0.04), (60, 0.06)], (21.0, 60.0)
    levels = np.arange(105.0, 135.0, 0.25)
    before = side_carries(sta, z, n, banks, [], levels)
    assert (1 - before / np.maximum.accumulate(before)).max() > 0.4
    got = still.still_ground(sta, z, n, banks)
    assert len(got) == 1 and got[0][0] == pytest.approx(268, abs=5) and got[0][1] > 1765
    after = side_carries(sta, z, n, banks, got, levels)
    assert (1 - after / np.maximum.accumulate(after)).max() < 0.02 and (after >= 0.98 * before).all()
    assert after[-1] == before[-1] and 113.5 < got[0][2] < 118.0  # once the water is deep enough there, all of it carries flow again
    assert still.still_ground(sta, z, n, banks, road=True) == []  # beside a road the road rules the level


def test_at_most_nine_blocks_and_the_nearest_in_level_become_one():
    many = [(100.0 * i, 100.0 * i + 100.0, 50.0 + i % 3) for i in range(12)]
    got = still.join(many, 9)
    assert len(got) == 9 and got[0][0] == 0.0 and got[-1][1] == 1200.0 and all(a[1] <= b[0] for a, b in zip(got[:-1], got[1:]))
    apart = [(200.0 * i, 200.0 * i + 10.0 * (i + 1), 50.0) for i in range(12)]
    assert still.join(apart, 9) == apart[3:]


@pytest.fixture
def plain():
    """A road from west to east along y = 1000 with the stream through it at x = 1000. North of it, upstream, a ridge of 108 ft at x = 1400 that ends 300 ft from the road."""
    y, x = np.mgrid[2995:0:-10, 5:3000:10].astype(float)
    z = np.full(x.shape, 100.0)
    z[(np.abs(x - 1400) < 25) & (y > 1300)] = 108.0
    z[np.abs(y - 1000) < 15] = 104.0
    z[np.abs(x - 1000) < 15] = 96.0
    return Ground(z, 0.0, 3000.0, 10.0, 0)


def test_from_which_level_water_gets_to_the_far_part_of_a_road(plain):
    road, stream, far = np.array([[200.0, 1000.0], [2800.0, 1000.0]]), np.array([1000.0, 1200.0]), np.array([[1100.0, 1030.0], [2000.0, 1030.0], [2500.0, 1030.0]])
    assert still.gets_to(plain, road, stream)(far) == pytest.approx([100.0, 100.0, 100.0])  # around the end of the ridge, although it stands in the way 400 ft up the valley
    y, x = np.mgrid[2995:0:-10, 5:3000:10].astype(float)
    plain.z[(np.abs(x - 1400) < 25) & (y > 1000)] = 108.0
    assert still.gets_to(plain, road, stream)(far) == pytest.approx([100.0, 108.0, 108.0])  # now over it, not through the road and back from below
    assert still.gets_to(plain, road, np.array([1000.0, 800.0]))(far + [0.0, -60.0]) == pytest.approx([100.0, 100.0, 100.0])  # seen from the other side
    assert np.isinf(still.gets_to(plain, road, stream)(np.array([[1500.0, 200.0]]))).all()


def test_of_ways_that_are_as_low_the_straight_one_counts():
    level, order, before = still.lowest_ways(np.array([5.0, 5.0, 5.0, 3.0]), np.array([0, 1, 2]), np.array([1, 2, 3]), np.array([0, 1, 2]))
    assert level.tolist() == [5.0] * 4 and dict(zip(order.tolist(), before.tolist())) == {0: 4, 1: 4, 2: 4, 3: 2}
    crest = still.lowest_ways(np.array([5.0, 3.0, 5.0, 5.0]), np.array([0, 1, 0, 2]), np.array([1, 2, 2, 3]), np.array([0]))  # along the crest, not down from it and up again
    assert dict(zip(crest[1].tolist(), crest[2].tolist()))[2] == 0 and crest[0].tolist() == [5.0] * 4


def test_the_flood_gets_behind_a_bank_from_further_up_the_valley():
    """At a dam in Nebraska the banks of the creek stand 3 to 7 ft over a wide plain. The plain carried nothing until the water stood over them, and then 23 times as much at once."""
    y, x = np.mgrid[2995:0:-10, 5:3000:10].astype(float)  # the valley falls to the south, 1 ft in 1,000
    z = 100.0 + 0.001 * (y - 500.0)
    bank = (np.abs(x - 1040) < 20) | (np.abs(x - 960) < 20)
    z = np.where(bank, z + 8.0, np.where(np.abs(x - 1000) < 20, z - 9.0, z))
    gr = Ground(z, 0.0, 3000.0, 10.0, 0)
    ends, stream = np.array([[200.0, 500.0], [2800.0, 500.0]]), np.array([[1000.0, q] for q in np.arange(500.0, 2900.0, 50.0)])
    far = np.array([[1100.0, 510.0], [2000.0, 510.0], [500.0, 510.0]])
    up = np.array([0.0, 1.0])
    assert still.from_above(gr, ends, up, 0.001, stream)(far) == pytest.approx([108.0] * 3, abs=0.05)  # over the bank
    z[(np.abs(y - 1500.0) < 40) & (np.abs(x - 1040) < 25)] = 101.0  # a gap in the one on the right, 1,000 ft up the valley, where the water stands 1 ft higher
    way = still.from_above(gr, ends, up, 0.001, stream)
    assert way(far) == pytest.approx([100.0, 100.0, 108.0], abs=0.05)
    assert still.from_above(gr, ends, up, 0.0, stream)(far)[0] == pytest.approx(101.0, abs=0.05)
    assert still.from_above(gr, ends, -up, 0.001, np.array([[1000.0, 700.0]])) is None  # no stream on that side
    # the section itself: its plain stays still up to the top of the bank, and up to its own ground with the gap
    sta, own = [0, 5, 740, 745, 775, 780, 820, 825, 855, 860, 2595, 2600], [120, 100, 100, 108, 108, 91, 91, 108, 108, 100, 100, 120]
    n, banks = [(0, 0.05)], (780.0, 820.0)
    alone = still.still_ground(sta, own, n, banks)
    assert [round(b[2]) for b in alone] == [108, 108]
    known = still.still_ground(sta, own, n, banks, way=lambda s: way(np.column_stack([200.0 + np.asarray(s), np.full(len(s), 510.0)])))
    assert [b for b in known if b[0] > 820] == [] or max(b[2] for b in known if b[0] > 820) < 102
    assert max(b[2] for b in known if b[1] < 780) == pytest.approx(108, abs=0.1)


def test_a_creek_that_comes_back_through_the_section_carries_the_flood_once():
    """The same water runs through both places, one after the other. The second one counts from the level on at which the ground between them is under water."""
    y, x = np.mgrid[2995:0:-10, 5:3000:10].astype(float)  # a creek 8 ft deep comes down at x = 1000, loops back up at x = 1600 and goes down again at x = 2200
    creek = np.array([[1000.0, 2900.0], [1000.0, 300.0], [1600.0, 300.0], [1600.0, 1200.0], [2200.0, 1200.0], [2200.0, 0.0]])
    off = shapely.distance(shapely.points(x, y), LineString(creek))
    z = np.minimum(100.0 + np.maximum(off - 15.0, 0.0) / 5.0, 108.0)
    gr, ends = Ground(z, 0.0, 3000.0, 10.0, 0), np.array([[200.0, 500.0], [2800.0, 500.0]])
    sta = np.arange(0.0, 2601.0, 5.0)
    own = gr.at(np.column_stack([200.0 + sta, np.full(len(sta), 500.0)]))
    own[[0, -1]] = 125.0
    n, banks = [(0, 0.05)], (785.0, 815.0)
    again = ras1d._crossed_again(creek, ends, sta, own, banks)
    assert sorted(round(0.5 * (a + b), -1) for a, b in again) == [1400, 2000] and all(80 <= b - a <= 130 for a, b in again)  # from bank to bank
    way = ras1d._around_banks(gr, creek, [], ends, np.array([1000.0, 500.0]), -np.pi / 2, 100.0)
    assert way(np.array([1395.0, 1405.0])) == pytest.approx([100.0] * 2, abs=0.6)  # the creek gets there, but it is the same water
    twice, once = (still.still_ground(sta, own, n, banks, way, loops=loops) for loops in ((), again))
    level = lambda blocks, at: max([b[2] for b in blocks if b[0] <= at <= b[1]], default=100.0)  # noqa: E731
    assert level(twice, 1400) < 101 and level(once, 1400) == pytest.approx(108.0, abs=0.3) and level(once, 2000) == pytest.approx(108.0, abs=0.3)


def test_a_quarry_beside_the_creek_is_full_to_its_rim():
    """At one in Ohio, 63 ft lower than the creek, the flood ran through its whole depth, and HEC-RAS's solution missed by up to 4.7 ft."""
    y, x = np.mgrid[2995:-3000:-10, 5:3000:10].astype(float)  # the creek comes down at x = 1000 and falls 1 ft in 1,000. Its plain stands 10 ft over it
    bed, away = 100.0 + y / 1000.0, np.abs(x - 1000.0)
    z = np.where(away < 20, bed, bed + 10.0)
    quarry = (x > 1300) & (x < 2100) & (y > 100) & (y < 900)
    ends, stream, down = np.array([[200.0, 500.0], [2800.0, 500.0]]), np.array([[1000.0, q] for q in np.arange(-2900.0, 2900.0, 50.0)]), np.array([0.0, -1.0])
    sta, banks = np.arange(0.0, 2601.0, 5.0), (780.0, 820.0)
    at = lambda gr: gr.at(np.column_stack([200.0 + sta, np.full(len(sta), 500.0)]))  # noqa: E731
    closed, plain, ditch = (Ground(np.where(where, deep, z), 0.0, 3000.0, 10.0, 0) for where, deep in ((quarry, 40.0), ((x > 1300) & (x < 2100) & (y < 900), 90.0 + y / 1000.0), (quarry & (x < 1340), 60.0)))
    full, deep, room = still.full_pits(sta, at(closed), banks, still.way_out(closed, ends, down, stream))
    assert deep == pytest.approx(70.2, abs=0.3) and full[(sta > 1110) & (sta < 1890)] == pytest.approx(110.2, abs=0.2) and room == pytest.approx(800 * 70.4, rel=0.03)  # the rim is lowest down the valley
    assert np.array_equal(full[sta < 1090], at(closed)[sta < 1090])
    # a plain that lies lower than the creek between its banks: the water runs off over it, down the valley. And a pit 40 ft wide
    for gr in (plain, ditch):
        same, deep, room = still.full_pits(sta, at(gr), banks, still.way_out(gr, ends, down, stream))
        assert deep == room == 0.0 and np.array_equal(same, at(gr))


def test_a_low_part_of_a_road_opens_from_the_level_of_the_ground_above_it():
    """At a highway in Illinois half of the flood ran over a low part behind a higher one. The ridge is not the road, but the ground the water comes over."""
    sta, z, n, banks = [0, 5, 900, 950, 990, 991, 1010, 1011, 1500, 1510], [125, 106, 106, 112, 112, 100, 100, 112, 112, 125], [(0, 0.05)], (990.0, 1011.0)
    by_the_road = still.still_ground(sta, z, n, banks, road=True)
    assert len(by_the_road) == 1 and by_the_road[0][2] == pytest.approx(112.0, abs=0.01)
    assert still.still_ground(sta, z, n, banks, way=lambda x: np.full(len(x), 104.0), road=True) == []
    late = still.still_ground(sta, z, n, banks, way=lambda x: np.where(x < 900, 109.0, 104.0), road=True)
    assert len(late) == 1 and late[0][2] == pytest.approx(109.0) and late[0][1] == pytest.approx(900, abs=8)
