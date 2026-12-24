"""The terrain at the roads: an opening that debris closes is filled up to the road, one that stays open is cut to its width, and the crest gets its profile."""

from __future__ import annotations

from typing import Optional

import numpy as np
import shapely
from shapely.geometry import LineString, Point

from ..shapes import shrunk
from . import banks, ras_mesh
from .road_files import CURVE_FT, Link, barrels, ends, link_name, road_width
from .roads import Road, Way

STEP = 5.0
SHOULDER_FT = 60.0  # beside an opening the road comes up to its height within this distance


def crest_of(r: Road) -> tuple[np.ndarray, int]:
    """The road's crest, from left to right looking downstream, and the number of its point at the stream."""
    return np.array(r.crest), r.mid


def profile(gr, line: np.ndarray, beside: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """(distance along the line, level of the road there): the highest ground within `beside` feet across it."""
    way = LineString(line)
    x = np.append(np.arange(0.0, way.length - 0.5, STEP), way.length)  # right to its end: HEC-RAS refuses a profile that is 1 ft shorter than its line
    p = shapely.get_coordinates(shapely.line_interpolate_point(way, x))
    d = np.gradient(p, axis=0)
    side = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    z = np.fmax.reduce([gr.at(p + k * side) for k in (-beside, -beside / 2, 0.0, beside / 2, beside)])
    ok = np.isfinite(z)
    return x, np.interp(x, x[ok], z[ok]) if ok.any() else z


def opening(x: np.ndarray, z: np.ndarray, at: float, bed: float, over: float) -> Optional[tuple[int, int]]:
    """The first and the last point of the opening at the stream: lower than 0.6 of the bank's height. None when the bank is solid there."""
    shut = z >= bed + 0.6 * max(over - bed, 1.0)
    near = np.flatnonzero((np.abs(x - at) <= 30.0) & ~shut)
    if not len(near):
        return None
    i = int(near[np.argmin(np.abs(x[near] - at))])
    a = i - int(np.argmax(shut[i::-1])) + 1 if shut[i::-1].any() else 0
    b = i + int(np.argmax(shut[i:])) - 1 if shut[i:].any() else len(x) - 1
    return a, b


def filled(x: np.ndarray, z: np.ndarray, gap: tuple[int, int], road: float) -> np.ndarray:
    """The road's profile with the opening filled as high as the lower one of its two shoulders, and no higher than the road: a shoulder can be the valley side."""
    n = int(SHOULDER_FT / STEP)
    a, b = max(gap[0] - n, 0), min(gap[1] + n, len(z) - 1)
    part = z[a:b + 1]
    level = np.minimum(np.maximum.accumulate(part), np.maximum.accumulate(part[::-1])[::-1])
    out = z.copy()
    out[a:b + 1] = np.maximum(part, np.minimum(level, road))
    return out


def closed(gr, r: Road, off: float) -> tuple[np.ndarray, int, np.ndarray, np.ndarray, Optional[tuple[int, int]]]:
    """(crest line, number of its point at the stream, distances along it, level of the road there with the opening at the stream closed, first and last point that this raised). The last
    is None when there is nothing to close: the bank is solid at the stream, or the valley floor itself lies open there."""
    line, i = crest_of(r)
    x, z = profile(gr, line)
    gap = opening(x, z, float(LineString(line).project(Point(line[i]))), r.bed + off, r.level + off)
    if gap is None or x[gap[1]] - x[gap[0]] > banks.WIDEST_FT + 2 * STEP:
        return line, i, x, z, None
    n = int(SHOULDER_FT / STEP)
    return line, i, x, filled(x, z, gap, r.level + off), (max(gap[0] - n, 0), min(gap[1] + n, len(x) - 1))


def lowest(gr, r: Road, left_ft: float, right_ft: float) -> tuple[float, float]:
    """The level at which water first runs over the closed road within so many feet of the stream, and how far from the stream that place is, + to the left looking downstream. A low
    place behind a ridge counts from the height at which the water gets over the ridge."""
    line, i, x, z, _ = closed(gr, r, 0.0)
    way = LineString(line)
    at = float(way.project(Point(line[i])))
    d = at - x
    p, up = _across(way, x)
    beside = np.array([gr.at(p + k * up) for k in range(40, 301, 20)])  # the ground above the road, along which the water gets from the stream to the low place
    floor = np.fmin.reduce(np.where(np.isfinite(beside), beside, np.inf))
    n = int(np.argmin(np.abs(d)))
    floor[np.abs(d) <= 30.0] = -np.inf
    sill = np.r_[np.maximum.accumulate(floor[n::-1])[::-1], np.maximum.accumulate(floor[n:])[1:]]
    z = np.maximum(z, sill)
    on = np.flatnonzero((d <= max(left_ft, 50.0)) & (d >= -max(right_ft, 50.0)))
    low = float(z[on].min())
    k = on[np.argmin(np.where(z[on] <= low + 0.1, np.abs(d[on]), np.inf))]
    return round(low, 2), round(float(d[k]))


def raise_to(gr, line: np.ndarray, x: np.ndarray, level: np.ndarray, first: int, last: int, wide: float) -> None:
    """Bring the ground along a stretch of the line up to the levels there, `wide` feet across."""
    way = LineString(line)
    p = shapely.get_coordinates(shapely.line_interpolate_point(way, x[first:last + 1]))
    if len(p) < 2:
        return
    half = max(wide / 2, 1.5 * gr.step)
    r0, r1 = (int((gr.y1 - y) / gr.step) for y in (p[:, 1].max() + half, p[:, 1].min() - half))
    c0, c1 = (int((q - gr.x0) / gr.step) for q in (p[:, 0].min() - half, p[:, 0].max() + half))
    r0, c0 = max(r0, 0), max(c0, 0)
    win = gr.z[r0:r1 + 1, c0:c1 + 1]
    Y, X = np.mgrid[r0:r0 + win.shape[0], c0:c0 + win.shape[1]]
    g = shapely.points(gr.x0 + (X + 0.5) * gr.step, gr.y1 - (Y + 0.5) * gr.step)
    part = LineString(p)
    s = shapely.line_locate_point(part, g)
    on = (shapely.distance(part, g) <= half) & np.isfinite(win)
    u = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    win[on] = np.maximum(win[on], np.interp(s[on], u, level[first:last + 1]))


def shape(gr, river: np.ndarray, ways: list[Way], off: float) -> list[tuple[Way, np.ndarray, int]]:
    """Fill and cut the terrain for what stands at each road. Returns the crest line of each and the number of its point at the stream."""
    from .ras_scene import _open_crossings

    out = []
    for w in ways:
        if w.how == "open" and w.keep:
            line, i = crest_of(w.road)
        else:
            line, i, x, z, up = closed(gr, w.road, off)
            if up is not None:
                raise_to(gr, line, x, z, *up, 40.0)
            if w.how == "open":
                _open_crossings([tuple(line[i])], gr, river, w.width)
        out.append((w, line, i))
    return out


def links(gr, tops: list[tuple[Way, np.ndarray, int]], mesh, cells: np.ndarray, cell: float, off: float) -> tuple[list[Link], list[Way]]:
    """The roads that become connections inside the 2D area, and those for which there is no room: too close to another one or to the edge of the mesh. A road there stays as it is
    in the terrain. The line of a connection is made of the mesh's own face points (ras_mesh.way)."""
    inside = shrunk(mesh, 0.8 * cell)
    out, left = [], []
    for w, line, i in sorted((t for t in tops if t[0].how != "open"), key=lambda t: t[0].how != "structure"):
        room = inside.difference(shapely.union_all([LineString(k.line).buffer(2.5 * cell) for k in out])) if out else inside
        path = ras_mesh.way(cells, cell, line, i, room)
        if path is None or LineString(path).length < 2 * cell:
            left.append(w)
            continue
        part = LineString(path)
        x, z = profile(gr, path)
        w.top = round(float(np.min(z)) - off, 2)
        at = float(part.project(Point(line[i])))
        k = Link(w, link_name(len(out) + 1, w), path, x, z, at, _lows(gr, part, at, cell), off, road_width(w))
        if w.how == "structure" and w.parts["kind"] == "bridge":
            k.above, k.below = (np.column_stack([x, _beside(gr, part, x, s * 110.0)]) for s in (1, -1))
        if ends(w, off):
            wide = CURVE_FT if w.parts["kind"] == "curve" else float(w.parts["width_ft"])
            across = np.linspace(-wide / 2, wide / 2, max(int(wide / 15), 2) + 1)
            _pits(gr, part, [s + a for s in ([at] if w.parts["kind"] in ("curve", "weir") else barrels(w, at)) for a in across], cells, ends(w, off))
        out.append(k)
    return sorted(out, key=lambda k: k.way.road.s), left


def _pits(gr, part: LineString, stations: list[float], cells: np.ndarray, bottoms: tuple[float, float]) -> None:
    """HEC-RAS refuses a culvert, a gate, a crest or a rating curve that begins lower than the ground of the cell at one of its ends. The lidar shows the water of the stream there and not its bed, and a
    wide row of openings reaches into the cells beside the stream. So the ground gets a small pit in the middle of each of these cells, down to where the opening begins. It is three pixels wide, because
    HEC-RAS reads the ground between them: a pit of one pixel is 0.2 ft too shallow for it."""
    p, up = _across(part, np.clip(stations, 0.0, part.length))
    for side, bottom in zip((1, -1), bottoms):
        for j in {int(np.argmin(np.hypot(*(cells - x).T))) for x in p + side * 5.0 * up}:
            r, c = (gr.y1 - cells[j][1]) / gr.step - 0.5, (cells[j][0] - gr.x0) / gr.step - 0.5
            rows, cols = np.mgrid[max(int(r) - 3, 0):int(r) + 5, max(int(c) - 3, 0):int(c) + 5]
            on = (np.hypot(rows - r, cols - c) * gr.step <= max(1.5 * gr.step, 5.0)) & (rows < gr.z.shape[0]) & (cols < gr.z.shape[1])
            gr.z[rows[on], cols[on]] = np.fmin(gr.z[rows[on], cols[on]], bottom - 0.1)


def _across(part: LineString, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points on a line, and the direction upstream there: to the right of a line that runs from the left side of the valley to the right side, looking downstream."""
    p = shapely.get_coordinates(shapely.line_interpolate_point(part, x))
    d = shapely.get_coordinates(shapely.line_interpolate_point(part, np.minimum(x + 20.0, part.length))) - shapely.get_coordinates(shapely.line_interpolate_point(part, np.maximum(x - 20.0, 0.0)))
    return p, np.column_stack([d[:, 1], -d[:, 0]]) / np.maximum(np.hypot(*d.T), 1e-9)[:, None]


def _beside(gr, part: LineString, x: np.ndarray, far: float) -> np.ndarray:
    p, up = _across(part, x)
    z = gr.at(p + far * up)
    ok = np.isfinite(z)
    return np.interp(x, x[ok], z[ok]) if ok.any() else np.zeros(len(x))


def _lows(gr, part: LineString, at: float, cell: float) -> tuple[float, float]:
    """The lowest ground in the cell above and in the cell below the road at the stream."""
    k = np.arange(-cell / 2, cell / 2 + 1.0, 5.0)
    out = []
    for sign in (1, -1):
        p, up = _across(part, np.clip(at + k, 0.0, part.length))
        z = np.array([gr.at(p + sign * j * up) for j in np.arange(5.0, cell, 5.0)])
        out.append(float(np.nanmin(z)))
    return out[0], out[1]


__all__ = ["crest_of", "filled", "links", "opening", "profile", "shape"]
