"""The dam's line in the lidar and the river's way from its deepest section, on a made-up valley."""

import numpy as np
import pytest

from openeap.hec import dam_line, ground

CREST, FLOOR, LENGTH = 100.0, 60.0, 1300.0


def valley(second=None, turn=0.0):
    """A valley that runs south and falls 1%, its deepest line at x = 0, 200 ft wide at the bottom, with a dam across it at y = 0 (a crest 20 ft wide, faces of 2.5 to 1) and a lake behind it.
    second: (x, floor) of another valley beside it, which the dam also closes. turn: degrees by which the dam stands off square."""
    s = 10.0
    x, y = np.meshgrid(-3000 + (np.arange(600) + 0.5) * s, 2000 - (np.arange(600) + 0.5) * s)
    fall = 0.01 * np.minimum(y, 0.0)
    side = lambda c, low: low + 0.08 * np.maximum(np.abs(x - c) - 100.0, 0.0)  # noqa: E731
    z = side(0.0, FLOOR)
    if second:
        z = np.minimum(z, side(*second))
    z = np.minimum(z, 115.0) + fall
    a = np.radians(turn)
    d = -(y * np.cos(a) + x * np.sin(a))  # feet downstream of the dam's line
    z = np.where(d < 0, np.maximum(z, 92.0), z)  # the lake
    dam = CREST - np.maximum(np.abs(d) - 10.0, 0.0) / 2.5
    return ground.Ground(np.maximum(z, np.where(np.abs(d) < 115, dam, -np.inf)).astype("float32"), -3000.0, 2000.0, s, 2248)


def river(x0, meets):
    """The stream map's line: it crosses the dam at x0 and comes to the valley's deepest line `meets` feet below it."""
    y = -np.arange(0.0, 3900.0, 100.0)
    return np.column_stack([x0 * np.clip(1 + y / meets, 0.0, 1.0), y])


SOUTH = np.array([0.0, -1.0])


def find(g, x0, turn=0.0):
    return dam_line.find_axis(g, np.array([x0, 0.0]), SOUTH, CREST, LENGTH, CREST - FLOOR)


@pytest.mark.parametrize("turn", [0.0, 12.0])
def test_the_line_lies_on_the_crest_where_the_map_crosses_the_dam_near_its_end(turn):
    ax = find(valley(turn=turn), 450.0)
    middle = ax.at + ax.middle * ax.left
    assert ax.fit > 0.9 and ax.drop > 0.6
    # the crest is found square to the dam within a few feet, and most of the dam's length lies on it
    a = np.radians(turn)
    assert abs(-(middle[1] * np.cos(a) + middle[0] * np.sin(a))) < 15.0
    assert abs(np.degrees(np.arctan2(*ax.down[::-1])) + 90.0 + turn) < 2.0


def test_the_river_starts_at_the_deepest_place_and_follows_the_valley_floor():
    g, was = valley(), river(450.0, 1500.0)
    ax = find(g, 450.0)
    go = dam_line.start(g, was, ax, LENGTH, 116.0)
    foot = ax.at + go.offset * ax.left
    assert abs(foot[0]) < 110.0 and go.away > 250.0
    assert np.hypot(*(go.river[0] - foot)) < 1.0  # it begins on the dam's own line
    sta = np.r_[0.0, np.cumsum(np.hypot(*np.diff(go.river, axis=0).T))]
    floor = FLOOR - 0.01 * sta
    below = sta > 116.0
    assert (g.at(go.river)[below] < floor[below] + 4.0).all()  # the mapped line stood up to 27 ft higher, on the hillside
    assert g.at(was)[2] > FLOOR + 20.0
    # the same place further down has the same distance from the dam in both lines, less what the way got shorter
    a, b = go.old[1], go.new[1]
    end = np.hypot(*np.diff(was, axis=0).T).sum()
    assert go.station(end) == pytest.approx(sta[-1], abs=5.0) and go.station(0.0) == 0.0 and go.station(a) == pytest.approx(b)


def test_a_winding_river_keeps_its_miles_below_the_new_piece():
    """At a dam above Lake Erie the line was drawn through other points of the mapped river than before. It cut the bends elsewhere, came out 117 ft shorter than the list of places said, and the last of them,
    at the shore of the lake, fell off the results."""
    was = river(450.0, 1500.0)
    was[:, 0] += np.where(was[:, 1] < -1600.0, 80.0 * np.sin(was[:, 1] / 60.0), 0.0)
    go = dam_line.start(valley(), was, find(valley(), 450.0), LENGTH, 116.0)
    length = lambda q: float(np.hypot(*np.diff(q, axis=0).T).sum())  # noqa: E731
    assert go.away > 250.0 and go.station(length(was)) == pytest.approx(length(go.river), abs=0.1)
    assert np.array_equal(go.river[-10:], was[-10:])


def test_a_stream_map_that_is_right_stays():
    g, was = valley(), river(40.0, 1000.0)
    go = dam_line.start(g, was, find(g, 40.0), LENGTH, 116.0)
    assert go.river is was and go.new[1] == 0.0 and go.station(1234.0) == 1234.0


@pytest.mark.parametrize("begins", [250.0, -375.0, 30.0])
def test_the_rivers_line_begins_at_the_dam_wherever_the_maps_line_does(begins):
    """Below a dam in Nebraska the stream map begins 250 ft down the valley, so a road 285 ft below the dam's foot counted as 36 ft below it. In Pennsylvania the inventory's point lies 375 ft above
    the dam."""
    g, whole = valley(), river(40.0, 1000.0)
    y = -np.r_[begins, np.arange(100.0 * np.floor(begins / 100.0 + 1.0), 3900.0, 100.0)]
    was = np.column_stack([np.interp(-y, -whole[:, 1], whole[:, 0]), y])
    ax = find(g, 40.0)
    go = dam_line.start(g, was, ax, LENGTH, 116.0)
    assert abs((go.river[0] - ax.at) @ ax.down) < 11.0
    length = lambda q: float(np.hypot(*np.diff(q, axis=0).T).sum())  # noqa: E731
    assert length(go.river) == pytest.approx(length(whole), abs=100.0) and go.station(length(was)) == pytest.approx(length(go.river), abs=1.0)
    assert np.allclose(go.river[-1], was[-1]) and (np.diff(go.river[:, 1]) < 0).all()
    # 1,000 ft down the valley is 1,000 ft down the line, and nothing above the dam has a place on it
    s = np.interp(1000.0, -was[:, 1], np.r_[0.0, np.cumsum(np.hypot(*np.diff(was, axis=0).T))])
    assert go.station(float(s)) == pytest.approx(1000.0, abs=100.0) and go.station(0.0) == pytest.approx(max(begins, 0.0), abs=100.0)


def test_the_breach_stays_in_the_rivers_own_valley():
    """The dam also closes a second valley that is 8 ft deeper. Its water goes elsewhere, so a breach there would flood another river's valley."""
    g = valley(second=(600.0, FLOOR - 8.0))
    ax = dam_line.find_axis(g, np.array([-60.0, 0.0]), SOUTH, CREST, 1700.0, CREST - FLOOR)
    assert dam_line.river_offset(g, ax, 1700.0, 116.0) * ax.left[0] + ax.at[0] > 450.0  # the lowest ground at the dam's foot
    go = dam_line.start(g, river(-60.0, 1000.0), ax, 1700.0, 116.0)
    assert abs((ax.at + go.offset * ax.left)[0]) < 130.0


def test_a_road_bank_below_the_dam_does_not_hide_the_deepest_place():
    """Everything above a bank across the valley has to rise over it, the deepest place most of all."""
    g = valley()
    r = int((2000 + 700) / 10)
    g.z[r:r + 3] = np.maximum(g.z[r:r + 3], 75.0)
    ax = find(g, 450.0)
    go = dam_line.start(g, river(450.0, 1500.0), ax, LENGTH, 116.0)
    assert abs((ax.at + go.offset * ax.left)[0]) < 110.0 and go.new[1] > 0


def test_a_crest_that_the_lidar_does_not_show():
    flat = ground.Ground(np.full((600, 600), 50.0, "float32"), -3000.0, 2000.0, 10.0, 2248)
    ax = find(flat, 0.0)
    assert ax.fit < 0.4 and ax.middle == 0.0 and np.allclose(ax.down, SOUTH)
