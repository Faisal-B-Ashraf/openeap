"""Ground beside the stream that carries flow only from a level on (hec/still.py)."""

import numpy as np
import pytest

from openeap.hec import still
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


def test_a_low_part_of_a_road_opens_from_the_level_of_the_ground_above_it():
    """At a highway in Illinois half of the flood ran over a low part behind a higher one. The ridge is not the road, but the ground the water comes over."""
    sta, z, n, banks = [0, 5, 900, 950, 990, 991, 1010, 1011, 1500, 1510], [125, 106, 106, 112, 112, 100, 100, 112, 112, 125], [(0, 0.05)], (990.0, 1011.0)
    by_the_road = still.still_ground(sta, z, n, banks, road=True)
    assert len(by_the_road) == 1 and by_the_road[0][2] == pytest.approx(112.0, abs=0.01)
    assert still.still_ground(sta, z, n, banks, way=lambda x: np.full(len(x), 104.0), road=True) == []
    late = still.still_ground(sta, z, n, banks, way=lambda x: np.where(x < 900, 109.0, 104.0), road=True)
    assert len(late) == 1 and late[0][2] == pytest.approx(109.0) and late[0][1] == pytest.approx(900, abs=8)
