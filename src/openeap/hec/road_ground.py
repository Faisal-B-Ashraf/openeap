"""The terrain at the roads: an opening that debris closes is filled up to the road, one that stays open is cut to its width, and the crest gets its profile."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import shapely
from shapely.geometry import LineString, Point

from ..plain import in_a_row
from ..shapes import shrunk
from . import banks, other_dams, ras_mesh
from .openings import opening_at
from .road_files import CURVE_FT, RATED, Link, barrels, ends, link_name, road_width
from .roads import Road, Way
from .still import gets_to

STEP = 5.0
SHOULDER_FT = 60.0  # beside an opening the road comes up to its height within this distance
BESIDE_FT, ALONG_FT = 100.0, 100.0  # so far beside a crest, and along it, the water's way over it is looked for on the lidar's own grid
DROWNS = "The flood drowns"  # how the note about those roads begins
SQUEEZES = "The flood squeezes through"  # and the one about the openings that hold it back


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


def _solid(z: np.ndarray, bed: float, over: float) -> np.ndarray:
    """Where a road's bank stands at least 0.6 of its height."""
    return z >= bed + 0.6 * max(over - bed, 1.0)


def opening(x: np.ndarray, z: np.ndarray, at: float, bed: float, over: float) -> Optional[tuple[int, int]]:
    """The first and the last point of the opening at the stream: lower than 0.6 of the bank's height. None when the bank is solid there."""
    shut = _solid(z, bed, over)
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
    """The level at which water first runs over the closed road within so many feet of the stream, and how far from the stream that place is, + to the left looking downstream."""
    line, i, x, z, _ = closed(gr, r, 0.0)
    way = LineString(line)
    at = float(way.project(Point(line[i])))
    d = at - x
    (p,), (up,) = _across(way, np.array([at]))
    z = as_met(gr, line, x, z, _foot(gr, p, up), _foot(gr, p, -up))
    on = np.flatnonzero((d <= max(left_ft, 50.0)) & (d >= -max(right_ft, 50.0)))
    low = float(z[on].min())
    k = on[np.argmin(np.where(z[on] <= low + 0.1, np.abs(d[on]), np.inf))]
    return round(low, 2), round(float(d[k]))


def as_met(gr, line: np.ndarray, x: np.ndarray, z: np.ndarray, above: np.ndarray, below: np.ndarray) -> np.ndarray:
    """A road's crest as the flood from above meets it: the level on that side from which the water runs over it at each place.

    x, z: distances along the line of its crest and the levels there. above, below: a point on the stream on each side of the road. A low place behind a rise overflows only from the level on that the
    water needs to get there. In North Carolina a road ran on, behind a rise, to ground 9 ft lower than its bank at the stream. The 1D model took that bank for no barrier at all and left it out, and in
    2D it held 8 ft of water. And the water has to get away below. Where the line has left its bank for the ground beside it, the bank still stands in the way: at a railroad in Maryland the line dipped
    22 ft beside a bank without a gap."""
    way = LineString(line)
    p, up = _across(way, x)
    (q,), (u,) = _across(way, np.array([way.project(Point(above))]))
    up = up if float((np.asarray(above) - q) @ u) > 0 else -up  # a line may run either way
    comes, goes = gets_to(gr, line, above), gets_to(gr, line, below, leaves=True)
    if comes is not None:
        level = _over(gr, p, up, comes)
        z = np.maximum(z, np.where(np.isfinite(level), level, np.nanmax(z)))
    if goes is not None:
        level = _over(gr, p, -up, goes)
        z = np.where(np.isfinite(level), np.maximum(z, level), z)
    return z


def _over(gr, p: np.ndarray, to: np.ndarray, level) -> np.ndarray:
    """The highest ground on the lowest way between the water beside a road and each point p of its crest. to: the direction to that side at each point. level: how high the water has to stand to get to a
    place on that side, by the lowest way on a coarse grid (still.gets_to). The last BESIDE_FT to the crest are looked at on the lidar's own grid, up to ALONG_FT to either side."""
    pace = max(gr.step, STEP)
    n, w, off = len(p), int(ALONG_FT // STEP), np.arange(0.0, BESIDE_FT + 1.0, pace)
    at = (p[:, None] + off[:, None] * to[:, None]).reshape(-1, 2)
    stands = level(at, 0).reshape(n, len(off))
    stands[:, off < 2 * pace] = np.inf  # a cell so close can lie on the other side
    g = np.nan_to_num(gr.at(at).reshape(n, len(off)), nan=-1e4)
    g, stands = (np.lib.stride_tricks.sliding_window_view(np.pad(q, ((w, w), (0, 0)), constant_values=np.inf), 2 * w + 1, axis=0) for q in (g, stands))  # point of the crest, distance, place beside it
    way, out = np.full((n, 2 * w + 3), np.inf), np.full(n, np.inf)  # with a border on both sides
    way[:, w + 1] = g[:, 0, w]
    for j in range(len(off)):
        if j:
            way[:, 1:-1] = np.maximum(g[:, j], np.minimum(np.minimum(way[:, :-2], way[:, 1:-1]), way[:, 2:]))
        for k in range(2, 2 * w + 2):
            way[:, k] = np.minimum(way[:, k], np.maximum(way[:, k - 1], g[:, j, k - 1]))
        for k in range(2 * w, 0, -1):
            way[:, k] = np.minimum(way[:, k], np.maximum(way[:, k + 1], g[:, j, k - 1]))
        out = np.minimum(out, np.maximum(way[:, 1:-1], stands[:, j]).min(axis=1))
    return np.where(np.isfinite(out), out, np.minimum(level(p + BESIDE_FT / 4 * to), level(p + BESIDE_FT / 2 * to)))


def _foot(gr, p: np.ndarray, to: np.ndarray) -> np.ndarray:
    """The lowest place beside a road at the stream, before the ground rises again to another bank. p: the crest's point at the stream, to: the direction to that side."""
    k = np.arange(20.0, 301.0, 10.0)
    z = np.nan_to_num(gr.at(p + k[:, None] * to), nan=1e4)
    low = np.minimum.accumulate(z)
    end = np.flatnonzero(z > low + 3.0)
    return p + k[int(np.argmin(z[: end[0]] if len(end) else z))] * to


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


def _under_bridge(gr, line: np.ndarray, i: int, wide: float) -> None:
    """Take the road's fill out of the opening of a bridge, straight through from the stream's bed on one side to its bed on the other. A bridge in a 2D area does not carry the water by itself: it only
    holds back what flows through the faces of the mesh under it, and through a face on top of the fill nothing flows."""
    part, at = LineString(line), LineString(line).project(Point(line[i]))
    (p,), (up,) = _across(part, np.array([at]))
    side, far = np.array([-up[1], up[0]]), 200.0
    d, t = np.arange(0.0, far + 1.0, gr.step), np.arange(-wide / 2 - 60.0, wide / 2 + 61.0, gr.step)
    ends = []
    for k in (1.0, -1.0):
        low = np.nanmin(np.stack([gr.at(p + k * e * up + t[:, None] * side) for e in d]), axis=1)
        if np.isnan(low).any():
            return
        bed = float(low.min())
        ends.append((k * float(d[int(np.argmax(low <= bed + 1.0))]), bed))
    (a, za), (b, zb) = ends
    r = float(np.hypot(max(a, -b), wide / 2)) + 2 * gr.step
    r0, r1 = (int(np.clip((gr.y1 - y) / gr.step, 0, gr.z.shape[0])) for y in (p[1] + r, p[1] - r))
    c0, c1 = (int(np.clip((x - gr.x0) / gr.step, 0, gr.z.shape[1])) for x in (p[0] - r, p[0] + r))
    win = gr.z[r0:r1 + 1, c0:c1 + 1]
    Y, X = np.mgrid[r0:r0 + win.shape[0], c0:c0 + win.shape[1]]
    q = np.stack([gr.x0 + (X + 0.5) * gr.step - p[0], gr.y1 - (Y + 0.5) * gr.step - p[1]], axis=-1)
    along, over = q @ up, np.abs(q @ side)
    on = (over <= wide / 2) & (along <= a) & (along >= b) & np.isfinite(win)
    win[on] = np.minimum(win[on], np.interp(along[on], [b, a], [zb, za]))


def shape(gr, river: np.ndarray, ways: list[Way], off: float, two_d: bool = False, lost: list[Way] = ()) -> list[tuple[Way, np.ndarray, int]]:
    """Fill and cut the terrain for what stands at each road. Returns the crest line of each and the number of its point at the stream. lost: roads that the mesh has no room for. They are opened as wide
    as the stream, whatever their answer is. The stream's way through each road is looked up in the lidar before anything is changed. Then what is closed is closed, and the openings are cut last: two
    roads can stand so close to each other that the one's bank would fill the other's opening."""
    from . import road_cut

    every = [(w, *crest_of(w.road)) for w in [*ways, *lost]]
    out, gone = every[:len(ways)], every[len(ways):]
    stream = road_cut.Stream(gr, river) if gone or any(w.how != "wall" and w.road.kind != "dam" for w in ways) else None
    ways_through: dict[int, Optional[road_cut.Through]] = {}
    for n, (w, line, i) in enumerate(every):
        if w.road.kind != "dam" and (w.how != "wall" or n >= len(ways)):  # the low place in a dam is its spillway
            ways_through[n] = road_cut.way_through(gr, stream, line, i, w.road.level + off, [
                (o, k, m >= len(ways) or x.how == "open" and x.road.kind != "dam") for m, (x, o, k) in enumerate(every) if m != n])
    for n, (w, line, i) in enumerate(out):
        if w.how == "open" and w.road.kind != "dam":
            if ways_through[n] is None:
                w.said, w.keep = w.said if w.keep else "open, but the stream is not to be found on both sides of it in the lidar: the model has its bank as the lidar shows it", True
            elif w.keep:
                _down_to_the_stream(gr, ways_through[n], w, off)
    for w, line, i in out:
        if w.road.kind != "dam" and not (w.how == "open" and w.keep):
            _, _, x, z, up = closed(gr, w.road, off)
            if up is not None:
                raise_to(gr, line, x, z, *up, 40.0)
    for n, (w, line, i) in enumerate(every):
        way = ways_through.get(n)
        if way is None:
            continue
        if n >= len(ways):
            road_cut.open_at(gr, way, line, w.stream, w.stream, w.road.level + off)
        elif w.how == "open":
            if not w.keep:
                road_cut.open_at(gr, way, line, w.width, w.stream, w.road.level + off)
            elif high := road_cut.keep_open(gr, stream, way, w.width, w.stream):
                w.said = _cut_down(w, high)
            w.said += way.told(", and so {is} the {bank} {where}")
        else:
            road_cut.past_the_road(gr, way, line, w.stream)
            w.said += way.told("; the {bank} {where} {is} open")
            if two_d and w.parts["kind"] == "bridge":
                _under_bridge(gr, line, i, float(w.parts["width_ft"]))
    return out


def _down_to_the_stream(gr, way, w: Way, off: float) -> None:
    """An open road stays as the lidar shows it if its opening reaches down to the stream's bed. The lidar can hold the deck of a bridge that was taken out of it only in part: at a highway in Connecticut
    the opening's bottom lay 18 ft over the stream. Such a road is cut open, at least as wide as the stream."""
    line, i = crest_of(w.road)
    x, z = profile(gr, line)
    gap, bed, level = opening(x, z, float(LineString(line).project(Point(line[i]))), w.road.bed + off, w.road.level + off), max(way.beds), w.road.level + off
    high = float(z[gap[0]:gap[1] + 1].min()) - bed if gap is not None else math.inf  # coarse cells can lose a narrow one
    if high > max(0.25 * (level - bed), 1.5):
        w.keep, w.width = False, max(w.width, w.stream)
        w.said = _cut_down(w, high)


def _cut_down(w: Way, high: float) -> str:
    return f"open, {w.width:,.0f} ft wide" + (f" and cut down to the stream: the opening in the lidar ends {high:,.0f} ft above it" if high < math.inf else "")


def links(gr, tops: list[tuple[Way, np.ndarray, int]], mesh, cells: np.ndarray, cell: float, off: float) -> tuple[list[Link], list[Way]]:
    """The roads that become connections inside the 2D area, and those for which there is no room: too close to another one or to the edge of the mesh. A road there stays as it is
    in the terrain. The line of a connection is made of the mesh's own face points (ras_mesh.way). An open road is a crest with its opening in it."""
    inside = shrunk(mesh, 0.8 * cell)
    out, left = [], []
    for w, line, i in sorted(tops, key=lambda t: ("structure", "wall", "open").index(t[0].how)):
        room = inside.difference(shapely.union_all([LineString(k.line).buffer(2.5 * cell) for k in out])) if out else inside
        path = ras_mesh.way(cells, cell, line, i, room)
        if path is None or LineString(path).length < 2 * cell:
            left += [w] if w.how != "open" else []
            continue
        part = LineString(path)
        x, z = profile(gr, path)
        at = float(part.project(Point(line[i])))
        if w.how == "open" and w.road.kind != "weir":  # the water runs over the whole of a weir
            at = opening_at(x, z, at, w.road.level + off)
        if w.how == "structure" and w.parts["kind"] == "bridge":  # its road goes on over the opening that shape() has cut
            solid = np.abs(x - at) > w.parts["width_ft"] / 2 + 3 * gr.step
            z = np.interp(x, x[solid], z[solid]) if solid.any() else z
        if w.dam is not None:
            z = np.maximum(z, other_dams.standing(w.dam, path, x))
            w.top = round(float(np.min(z)) - off, 2)
        else:
            (p,), (up,) = _across(part, np.array([at]))
            z = as_met(gr, path, x, z, _foot(gr, p, up), _foot(gr, p, -up))
            if w.how != "open":
                w.top = round(float(np.min(z)) - off, 2)
            elif (gap := opening(x, z, at, float(np.min(z)), w.road.level + off)) is not None:
                low = float(np.min(z[gap[0]:gap[1] + 1]))
                _pits(gr, part, x[gap[0]:gap[1] + 1:3].tolist(), cells, (low, low))
        if "road" in w.parts:
            z = _with_their_top(w, x - at, z, off)
            w.top = round(float(np.min(z)) - off, 2)
        k = Link(w, link_name(len(out) + 1, w), path, x, z, at, _lows(gr, part, at, cell), off, road_width(w))
        if w.how == "structure" and w.parts["kind"] == "bridge":
            k.above, k.below = (np.column_stack([x, _beside(gr, part, x, s * 110.0)]) for s in (1, -1))
        if ends(w, off):
            wide = CURVE_FT if w.parts["kind"] in RATED else float(w.parts["width_ft"])
            across = np.linspace(-wide / 2, wide / 2, max(int(wide / 15), 2) + 1)
            _pits(gr, part, [s + a for s in ([at] if w.parts["kind"] in (*RATED, "weir") else barrels(w, at)) for a in across], cells, ends(w, off))
        out.append(k)
    return sorted(out, key=lambda k: k.way.road.s), left


def _with_their_top(w: Way, x: np.ndarray, z: np.ndarray, off: float) -> np.ndarray:
    """A road's crest with the road surface of a study. x: feet from the opening, + to the right. Where the lidar shows the channel under a bridge, the deck is not in it, and it has no guard rails. The study's levels stand
    along its own road, and the lidar's bank can leave that road (their_model._on_their_road). In South Carolina it goes on over the ground beside the stream there: FEMA's guard rails on that ground held the flood 2 ft too high."""
    known, (a, b) = np.array(w.parts["road"]).T, w.parts.get("on") or (-np.inf, np.inf)
    there = (x >= a) & (x <= b) | ~_solid(z, w.road.bed + off, w.road.level + off)
    return np.where(there & (x >= known[0][0]) & (x <= known[0][-1]), np.maximum(z, np.interp(x, *known) + off), z)


def covered(k: Link, high) -> float:
    """How far a flood drowns a road when it stands highest above it: the height of the water below over the road's crest, as a share of the height above, where most of the water passes. 1 where both
    stand at the same level, 0 where the road stays dry or that run had no bank there. The opening of an open road is a part of its crest. high: ras_scene.Highest."""
    if high is None or k.way.road.key not in high.roads:
        return 0.0
    part = LineString(k.line)
    n = max(int(part.length / min(high.cell_ft / 3.0, 2 * STEP if k.way.how == "open" else np.inf)), 3)
    s = (np.arange(n) + 0.5) / n * part.length
    p, up = _across(part, s)
    above, below = high.across(*(p + side * 0.6 * high.cell_ft * up for side in (1, -1)))  # the cells of that run have faces along the crest, and their centers half a cell beside it
    crest = np.interp(s, k.sta, k.z)
    over = np.maximum(above - crest, 0.0)
    passes = over**1.5
    if not passes.sum() > 0.0:
        return 0.0
    return float((passes * np.clip(below - crest, 0.0, over) / np.maximum(over, 1e-6)).sum() / passes.sum())


def drowned(links: list[Link], v: dict, high) -> list[str]:
    """Which roads the 2D equations carry the water over, by the answer on the list, and the note about it. A dam and a bridge keep their own formulas."""
    how, least = str(v.get("over_roads") or "each"), float(v.get("drowned_pct") or 70.0) / 100.0
    here = [k for k in links if k.way.dam is None and k.way.how != "open" and not (k.way.how == "structure" and k.way.parts["kind"] == "bridge")]
    share = {k.name: covered(k, high) for k in here}
    for k in here:
        k.drowned = how == "2d" or how == "each" and share[k.name] >= least
    deep = {k.way.road.key: k.way.road.name for k in here if k.drowned}  # the road beside a bridge is two of them
    if how != "each" or not deep:
        return []
    high_there = [max(share[k.name] for k in here if k.drowned and k.way.road.key == key) for key in deep]
    return [f"{DROWNS} {in_a_row(list(deep.values()))}: below {'the road' if len(deep) == 1 else 'these roads'} the water stands at {in_a_row([f'{100 * q:.0f}%' for q in high_there])} of its height "
            f"above, measured from the top of the road. HEC-RAS computes the water over {'it' if len(deep) == 1 else 'them'} with the 2D equations, as HEC's 2D manual advises for a structure deep under water. The weir "
            "formula would hold the water above too high there (“Water over a road”)."]


def opening_width(k: Link, high) -> float:
    """How wide the water in the opening of a road is where it stands highest above the road, as a mean over its depth. It counts up to the top of the bank. 0 where the opening stays dry."""
    (p,), (up,) = _across(LineString(k.line), np.array([k.at]))
    i = int(np.argmin(np.abs(k.sta - k.at)))
    top = min(float(high.at((p + 0.6 * high.cell_ft * up)[None])[0]), k.way.road.level + k.off)
    shut = k.z >= top
    if shut[i]:
        return 0.0
    a = i - int(np.argmax(shut[i::-1])) if shut[i::-1].any() else 0
    b = i + int(np.argmax(shut[i:])) if shut[i:].any() else len(k.z) - 1
    return float(np.trapezoid(np.maximum(top - k.z[a:b + 1], 0.0), k.sta[a:b + 1]) / (top - k.z[a:b + 1].min()))


# From this width on, in cells of the mesh, and from this share of the height above on, for the water below, the 2D equations come closer at an opening than the weir formula. From a valley with a bank and an
# opening in it whose level is known from a fine grid (docs/hec_models.md, "How much passes through an open road")
WIDE, OPEN_DROWNED = 2.0, 0.85


def squeezed(links: list[Link], v: dict, high, cell: float) -> tuple[list[Link], list[str]]:
    """(the links that stay, the note about the open roads among them). An opening that holds the flood back passes no more than critical flow, and the weir formula keeps to that. The 2D equations take the
    whole drop across one row of cell faces, as if nothing had to be spent on speeding the water up: 1.5 times as much as fits went through under the railroad below Lake Needwood, and the water above it
    stood 5 to 9 ft too low. Where the opening is two cells wide or more they come closer than the weir formula, and so they do where the water stands nearly as high below as above. Such a road stays an
    opening in the terrain. Without a first look (high) all of them stay links: that look is to find it out."""
    how, drowned = str(v.get("over_roads") or "each"), min(OPEN_DROWNED - 0.7 + float(v.get("drowned_pct") or 70.0) / 100.0, 1.0)  # both kinds of roads go by one answer
    unseen = lambda k: high is None or k.way.road.key not in high.roads  # noqa: E731
    stay = [k for k in links if k.way.how == "open" and (how == "weir" or how == "each" and (unseen(k) or opening_width(k, high) < WIDE * cell and covered(k, high) < drowned))]
    links = [k for k in links if k.way.how != "open" or any(k is x for x in stay)]
    if not stay or high is None:
        return links, []
    return links, [squeezes([k.way for k in stay], [covered(k, high) for k in stay]) + "The 2D equations would let much more through a narrow opening than fits (“Water over a road”)."]


def squeezes(ways: list[Way], shares: list[float]) -> str:
    """The note about open roads that hold the flood back. shares: how high the water stands below each, as a share of the height above."""
    one = len(ways) == 1
    return (f"{SQUEEZES} the opening{'' if one else 's'} of {in_a_row([w.road.name for w in ways])}: below {'it' if one else 'them'} the water stands at {in_a_row([f'{100 * q:.0f}%' for q in shares])} of its height above, "
            "measured from the bottom of the opening. HEC-RAS computes what gets through as the flow over a weir with the shape of the bank and its opening. ")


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
