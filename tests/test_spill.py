"""Water that leaves the river past the ends of the cross sections in 1D (openeap.hec.spill), on small made-up ground."""

import numpy as np
import pytest

from openeap.hec import spill

STEP, FAR = 20.0, 5000.0
HIGH = 200.0


def ground(rows=100, columns=120):
    """High ground with a river 10 pixels wide that runs down the rows, its bed at 100 ft. Rows, columns and the ground."""
    r, c = np.mgrid[:rows, :columns]
    return r, c, np.where((c >= 20) & (c < 30), 100.0, HIGH)


def wet(z, top=110.0, fall=0.0, to=30, lets=None, flood=None, far=FAR):
    """The river stands at `top` in the first row and falls by so much from row to row; the sections reach from column 20 to `to`."""
    level = np.full(z.shape, np.nan)
    level[:, 20:to] = (top - fall * np.arange(len(z)))[:, None]
    return spill.run_in(z, level, np.arange(len(z)) * z.shape[1] + 25, STEP, far, lets, flood)


def lets(a_foot):
    """So many cubic feet get over each foot of a ridge, however deep it lies."""
    return lambda i, deep: np.full(len(deep), float(a_foot))


def test_beside_the_river_the_water_stands_as_high_as_in_it():
    r, c, z = ground()
    z = np.where((c >= 30) & (c < 70) & (r >= 40) & (r < 60), 96.0 + 0.5 * (c - 30), z)  # a valley that rises to 110 ft in column 58
    got = wet(z)
    assert np.allclose(got.level[40:60, 30:57], 110.0, atol=0.02) and np.isinf(got.level[40:60, 59:]).all() and np.isinf(got.level[:39, 30:]).all()
    assert (got.door[45, 30:57] % 120 == 30).all() and np.abs(got.of[45, 50] - 45) <= 20


def test_behind_a_ridge_the_water_is_no_deeper_than_over_it():
    r, c, z = ground()
    z = np.where((c >= 30) & (r >= 20) & (r < 80), np.where(c < 35, 109.0, 109.0 - 0.6 * (c - 35)), z)  # it falls away behind the ridge, and the ground goes on
    got = wet(z)
    assert np.allclose((got.level - z)[30:70, 31:100], 1.0, atol=0.02) and np.allclose(got.deep[30:70, 31:100], 1.0, atol=0.02)
    assert np.isinf(wet(np.where(z == 109.0, 110.5, z)).level[:, 30:]).all()  # a ridge over the river's water


def test_a_hollow_fills_as_far_as_the_water_goes_that_gets_over_the_ridge():
    r, c, z = ground()
    z = np.where((c >= 30) & (c < 35) & (r >= 40) & (r < 50), 108.0, z)  # a ridge of 200 ft
    z = np.where((c >= 35) & (c < 55) & (r >= 35) & (r < 55), 90.0, z)  # and a hollow of 160,000 sq ft, 18 ft deep
    z = np.where((c >= 55) & (r >= 44) & (r < 46) | (c >= 70) & (r >= 35) & (r < 55), np.where(c < 57, 106.0, 90.0 - 0.1 * (c - 57)), z)  # behind it a way out that falls away and gets wide
    hollow, out = np.s_[36:54, 36:54], np.s_[44:46, 60:110]
    for volume, deep in ((2000, 2.5), (8000, 10.0), (12000, 15.0)):  # 200 ft of ridge times the volume, spread over the hollow. A few feet of the ridge get lost where the ways from it come together
        got = wet(z, lets=lets(volume))
        assert np.ptp(got.level[hollow]) < 0.02 and 0.75 * deep < got.level[45, 45] - 90.0 < 1.02 * deep and np.isinf(got.level[out]).all(), volume
    got = wet(z, lets=lets(1e6))
    assert np.ptp(got.level[hollow]) < 0.02 and 109.5 < got.level[45, 45] < 109.8 and np.isfinite(got.level[out]).all()  # full: as much runs in over 200 ft at 108 ft as out over 40 ft at 106 ft
    assert (got.level - z)[out].max() < got.level[45, 45] - 106.0 + 0.02
    crest = np.where((c >= 55) & (c < 70) & (r >= 36) & (r < 43), np.where(c < 57, 107.0, 90.0), z)  # and with a wide place a foot higher beside that one
    assert 107.1 < wet(crest, lets=lets(1e6)).level[45, 45] < got.level[45, 45] - 0.5
    pocket = wet(np.where((c >= 66) & (c < 70) & (r >= 36) & (r < 43), HIGH, crest), lets=lets(1e6))  # that one leads to a pocket, where the water stands but does not run off
    assert pocket.level[[45, 39], [45, 60]] == pytest.approx(got.level[45, 45], abs=0.1)
    little = wet(z, lets=lets(16500))  # hardly more than it holds up to that place
    assert np.isfinite(little.level[44, 58:80]).all() and np.isinf(little.level[44, 100:]).all() and little.level[45, 45] < got.level[45, 45] - 1.0
    beside = np.where((c >= 35) & (c < 55) & (r >= 20) & (r < 35), 106.2 + 0.4 * (34 - r), z)  # a hillside at the hollow gets wet, but the water runs off through the way out
    assert np.isfinite(wet(beside, lets=lets(16500)).level[44, 58:80]).all()
    assert 91.8 < wet(z, lets=lets(1e6), flood=np.full(100, 400_000.0)).level[45, 45] < 92.6  # no more than the flood brings


def test_water_that_runs_through_a_hollow_stands_between_the_river_above_and_below():
    r, c, z = ground()
    z = np.where((c >= 35) & (c < 45) & (r >= 10) & (r < 90), 95.0, z)
    z = np.where((c >= 30) & (c < 35) & (r >= 10) & (r < 30), 106.0, z)  # the river stands at 109 to 107 ft here

    def level(rows):  # and at 102 ft where the hollow opens to it again
        got = wet(np.where((c >= 30) & (c < 35) & (r >= 80) & (r < 80 + rows), 98.0, z), fall=0.1)
        assert np.ptp(got.level[20:80, 36:44]) < 0.02
        return got.level[50, 40]

    assert 101.0 < level(10) < level(2) < level(1) < 109.0 and level(10) == pytest.approx(103.0, abs=0.7)


def test_behind_a_bank_between_the_sections_the_water_comes_through_the_gap():
    r, c, z = ground()
    z = np.where((c >= 30) & (c < 60), np.where(c < 32, 120.0, 99.0), z)  # a bank along the river and low ground behind it
    z = np.where((c >= 30) & (c < 32) & (r >= 80) & (r < 84), 99.0, z)
    got = wet(z, fall=0.05, to=60)
    assert np.allclose(got.level[10:60, 33:59], 110 - 0.05 * 82, atol=0.1) and got.level[10, 25] == pytest.approx(109.5, abs=0.02)
    beside = got.level[60:80, 33:59]  # where the river falls the last foot down to the gap, the gap counts as the bank: river and hollow are one there
    assert (beside > 110 - 0.05 * 82).all() and (beside <= 110 - 0.05 * np.arange(60, 80)[:, None] + 0.02).all()
    assert np.isinf(wet(np.where((c >= 30) & (c < 32), 120.0, z), fall=0.05, to=60).level[:, 32:]).all()  # no gap


def test_the_channel_of_a_creek_with_a_bump_in_it_is_backwater():
    """At a dam in Iowa such a channel, 10 ft under the river's water, was drawn with an inch or two."""
    r, c, z = ground()
    z = np.where((c >= 30) & (c < 90) & (r >= 48) & (r < 52), np.where(np.abs(c - 45) < 2, 109.0, 98.0 + 0.1 * (c - 30)), z)
    got = wet(z)
    assert np.allclose(got.level[49:51, 50:88], 110.0, atol=0.02)
    assert np.isfinite(wet(z, lets=lets(500)).level[50, 48:52]).all() and np.isinf(wet(z, lets=lets(500)).level[50, 80:]).all()  # a short flood does not get far behind the bump
    long = np.where((c >= 90) & (r >= 48) & (r < 52), 98.0 + 0.1 * (c - 30), z)  # it goes on past the end of the terrain, but there it has risen
    assert np.allclose(wet(long).level[49:51, 50:118], 110.0, atol=0.02)
    falls = np.where((c >= 30) & (r >= 48) & (r < 52), np.where(np.abs(c - 45) < 2, 109.0, 98.0 - 0.1 * (c - 30)), z)
    assert np.allclose((wet(falls).level - falls)[49:51, 50:118], 1.0, atol=0.1)


def test_where_two_ways_meet_the_one_with_more_water_counts():
    r, c, z = ground()
    z = np.where((c >= 30) & ((r == 40) | (r == 50)) & (c <= 50) | (c == 50) & (r > 40) & (r < 50) | (c >= 50) & (r == 45), 102.0 - 0.1 * (c - 30), z)
    z[[40, 50], 30] = 107.0, 109.0
    for q in (z, z[90 - np.arange(100)]):  # from either side
        assert np.allclose((wet(q).level - q)[45, 52:115], 3.0, atol=0.05)


def test_a_valley_that_leads_out_of_sight_does_not_fill_up():
    r, c, z = ground()
    z = np.where((c >= 30) & (r >= 45) & (r < 55), np.where(c < 35, 108.0, 100.0), z)
    assert np.allclose((wet(z).level - z)[46:54, 40:110], 2.0, atol=0.3)  # the ground goes on past the end of the terrain
    held = wet(np.where(c == 119, HIGH, z))
    assert np.allclose(held.level[46:54, 40:110], 110.0, atol=0.02)  # and here a hillside holds the water
    near = wet(z, far=600.0)
    assert np.isfinite(near.level[50, 40]) and np.isinf(near.level[50, 65:]).all()  # nor is the water followed farther than that


@pytest.mark.parametrize("seed", [5, 6, 7])
def test_where_the_river_stands_higher_no_place_is_dry_that_was_wet(seed):
    r, c, z = ground()
    rng = np.random.default_rng(seed)
    hills = sum(a * np.sin(r / p + rng.uniform(0, 6)) * np.sin(c / q + rng.uniform(0, 6)) for a, p, q in ((5, 9, 7), (3, 4, 11), (2, 3, 3), (1, 1.5, 2)))
    z = np.where((c >= 20) & (c < 30), 100.0 - 0.02 * r, 107.0 - 0.02 * r + hills)
    z[:, [0, -1]] = HIGH
    z[[0, -1]] = HIGH
    before = None
    for top in np.arange(104.0, 113.0, 1.0):
        got = wet(z, top=top, fall=0.02).level
        if before is not None:
            assert (got >= before - 0.3).mean() > 0.995 and (np.isfinite(before) & ~np.isfinite(got)).sum() <= 2, top
        before = got
    assert 0.3 < np.isfinite(before[:, 30:]).mean() < 1.0


def test_hollows_fill_one_after_the_other():
    """Also where the first way into one brings little and more comes in later, out of another hollow."""
    r, c, z = ground(columns=160)
    for k in range(4):
        z[20:60, 32 + 22 * k:52 + 22 * k] = 90.0
        z[30:50, 30 + 22 * k:32 + 22 * k] = 106.0 - k
    z[45:47, 118:], z[60:70, 78:94], z[70:80, 30:94] = 101.0 - 0.6 * (c[45:47, 118:] - 118), 108.0, 107.0  # the last one runs off, and another way leads from the river to the third
    stairs = [float(wet(z).level[40, 42 + 22 * k]) for k in range(4)]
    assert 110.0 > stairs[0] > stairs[1] > stairs[2] > stairs[3] > 104.5
    z[60:70, 78:94] = HIGH
    assert wet(z).level[40, 86] < stairs[2] - 0.02


def test_how_much_gets_over_a_ridge_while_a_flood_lasts():
    t = np.arange(0.0, 10.01, 0.1)
    up = np.where((t > 3) & (t < 5.05), 1.0, 0.0)[:, None]  # it stands 4 ft higher for two hours
    s = spill.Stays.of(np.array([0.0, 500.0]), t, np.array([100.0, 95.0]) + 4.0 * up, 50.0 + np.array([1000.0, 500.0]) * up)
    assert s.lets(np.array([0, 1, 1]), np.array([1.0, 1.0, 0.0])) == pytest.approx([2.6 * 7200, 2.6 * 7200, 0.0], rel=0.03)
    assert s.lets(np.array([0]), np.array([6.0])) == pytest.approx(2.6 * (6**1.5 * 7200 + 2**1.5 * 28800), rel=0.03)  # and before and after it the river still stands 2 ft over that one
    assert s.flood == pytest.approx([1000 * 7200, 500 * 7200], rel=0.03)
    assert s.at([400.0, 90.0, 800.0]).flood == pytest.approx(s.flood[[1, 0, 1]])
