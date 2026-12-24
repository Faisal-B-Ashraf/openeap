"""Road and railroad banks across the valley: where the lidar shows one, how high it stands, and the opening in it.

A road is looked for along its own line on the road map, which can lie 100 ft off. A bank is a ridge there that stands over the ground on both sides. Many roads have none: they cross on a
bridge as long as the valley is wide, or lie on the valley floor. Closing "the road" at such a place would build a dam that does not exist.

For the 2D mesh: HEC-RAS reads the ground along the faces between cells: where a cell reaches from one side of a bank to the other, the faces lie on the slopes of the bank and water runs
through it. HEC-RAS modelers draw breaklines along the banks against that. Here each bank gets pairs of cell centers, one on each side of its crest, so that the faces between them lie on it."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import shapely
from shapely.geometry import LineString, Point

STEP = 10.0  # between the points of a crest
OFF_MAP_FT = 100.0  # how far a road may lie off its line on the map
FOOT_FT = (50, 130)  # the foot of a bank is looked for this far beside its crest
ENOUGH_FT = 10.0  # a crest that stands this high over both sides is as good as a higher one
TOP_FT = 30.0  # the top of the road lies this close to the first way found along its bank
GRADE = 0.10  # no road is steeper: what is, is a hillside
SKEW = 60.0  # degrees off square: a road that crosses more slantwise runs along the valley, not across it
ALONG = 30.0  # degrees between a road and the stream itself, under which it runs along the stream
SQUARE = 55.0  # a cross section is turned no further than this
EVIDENCE_FT = 80.0  # so much of a bank beside the opening makes a road bank
WIDEST_FT = 300.0  # debris does not close a wider opening, and what stands beside it is hardly a bank across the valley


@dataclass
class Bank:
    """Levels are on the terrain's datum."""
    line: np.ndarray  # its crest from left to right, looking downstream
    at: int  # the number of its point at the stream
    angle: float  # of the valley there, square to the crest
    height: float  # over the ground on both sides
    level: float  # of the road beside the opening, on its lower side
    bed: float  # the lowest ground there
    gap: float  # width of the opening that the lidar shows, 0 where the bank is solid


def on_the_map(line: np.ndarray, p: np.ndarray, angle: float, left_ft: float, right_ft: float) -> tuple[np.ndarray, int]:
    """(points every STEP feet along a road, from left to right looking downstream; the number of the one at p). It follows the map's line while that crosses the valley, and goes straight
    on from where the line ends or turns along the valley. angle: the direction of the valley there."""
    way, left = LineString(line), np.array([-math.sin(angle), math.cos(angle)])
    at = way.project(Point(p))
    point = lambda s: shapely.get_coordinates(way.interpolate(min(max(s, 0.0), way.length)))[0]  # noqa: E731
    main = point(at - 150.0) - point(at + 150.0)
    main /= max(np.hypot(*main), 1e-9)
    sign = -1.0 if main @ left >= 0 else 1.0  # along the line toward the left bank
    main = main if main @ left >= 0 else -main
    arms = []
    for out, far in ((1.0, left_ft), (-1.0, right_ft)):
        q, ahead, on, pts = point(at), main * out, True, []
        for k in range(1, int(far // STEP) + 1):
            s = at + sign * out * k * STEP
            if on and 0.0 <= s <= way.length:
                d = point(s + sign * out * 50.0) - point(s - sign * out * 50.0)
                d /= max(np.hypot(*d), 1e-9)
                on = d @ (main * out) >= math.cos(math.radians(SKEW))
            else:
                on = False
            if on:
                q, ahead = point(s), d
            else:
                q = q + STEP * ahead
            pts.append(q)
        arms.append(np.array(pts).reshape(-1, 2))
    return np.vstack([arms[0][::-1], point(at)[None], arms[1]]), len(arms[0])


def _beside(gr, pts: np.ndarray, off: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(the ground at offsets across a line, for each of its points; the direction downstream there). The line runs from left to right looking downstream."""
    smooth = np.column_stack([np.convolve(np.pad(pts[:, c], 5, mode="edge"), np.ones(11) / 11, "valid") for c in (0, 1)])
    d = np.gradient(smooth, axis=0)
    down = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    return gr.at((pts[:, None] + off[None, :, None] * down[:, None]).reshape(-1, 2)).reshape(len(pts), len(off)), down


def _over_both_sides(z: np.ndarray, step: float, reach: float) -> tuple[np.ndarray, np.ndarray]:
    """(offsets within `reach`, how high the ground there stands over the lowest ground at FOOT_FT on both sides). z: the ground across a line, `step` feet apart, FOOT_FT further than reach."""
    n = z.shape[1] // 2
    off = np.arange(-n, n + 1) * step
    use = np.flatnonzero(np.abs(off) <= reach)
    a, b = int(FOOT_FT[0] // step), int(FOOT_FT[1] // step)
    foot = [np.fmin.reduce([z[:, use + side * k] for k in range(a, b + 1)]) for side in (1, -1)]
    return off[use], np.nan_to_num(z[:, use] - np.maximum(*foot), nan=-99.0)


def _easiest(cost: np.ndarray, off: np.ndarray) -> np.ndarray:
    """The offset in each row that makes the cheapest way through all of them. It turns little from one row to the next."""
    far = np.abs(off[:, None] - off[None, :])
    move = np.where(far <= 10.0, 0.1 * far, np.inf)
    total, back = cost[0], []
    for row in cost[1:]:
        ways = total[:, None] + move
        back.append(ways.argmin(axis=0))
        total = ways.min(axis=0) + row
    i = [int(total.argmin())]
    for b in back[::-1]:
        i.append(int(b[i[-1]]))
    return off[i[::-1]]


def ridge(gr, pts: np.ndarray, at: int) -> np.ndarray:
    """The crest of the bank along a line, no more than OFF_MAP_FT beside it: first the way along it that stands well above the ground on both sides, then the top of the road close to
    that way. A mound beside the road does not draw it away."""
    z, down = _beside(gr, pts, np.arange(-(OFF_MAP_FT + FOOT_FT[1]), OFF_MAP_FT + FOOT_FT[1] + 1.0, 5.0))
    off, over = _over_both_sides(z, 5.0, OFF_MAP_FT)
    opening = np.abs(np.arange(len(pts)) - at) * STEP <= 30.0
    stay = 0.03 * np.abs(off)  # on the map's line where nothing speaks for another one
    lack = np.clip(ENOUGH_FT - over, 0.0, 3 * ENOUGH_FT) + stay
    lack[opening] = stay
    k = _easiest(lack, off)
    away = np.abs(off[None] - k[:, None])
    n = (z.shape[1] - len(off)) // 2
    wide = np.mean([z[:, n + j:len(off) + n + j] for j in range(-2, 3)], axis=0)  # over the width of a road, so that its middle is the highest
    level = np.where(away <= TOP_FT, np.nan_to_num(wide, nan=-1e4), -1e4)
    top = level.max(axis=1)
    usual = np.array([np.median(top[max(i - 15, 0):i + 16]) for i in range(len(top))])
    lack = np.clip(np.minimum(top, usual + 2.0)[:, None] - level, 0.0, 3 * ENOUGH_FT) + 0.02 * away
    lack[opening] = 0.02 * away[opening]
    k = np.convolve(np.pad(_easiest(lack, off), 2, mode="edge"), np.ones(5) / 5, "valid")
    return pts + k[:, None] * down


def profile(gr, line: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every 5 ft along a crest: (distance, level of the road there, ground at FOOT_FT above and below it)."""
    way = LineString(line)
    x = np.append(np.arange(0.0, way.length - 0.5, 5.0), way.length)
    on = lambda s: shapely.get_coordinates(shapely.line_interpolate_point(way, s))  # noqa: E731
    d = on(np.minimum(x + 20.0, way.length)) - on(np.maximum(x - 20.0, 0.0))
    down = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    level = np.fmax.reduce([gr.at(on(x) + k * down) for k in (-10.0, -5.0, 0.0, 5.0, 10.0)])
    foot = [np.fmin.reduce([gr.at(on(x) + side * k * down) for k in range(FOOT_FT[0], FOOT_FT[1] + 1, 10)]) for side in (-1, 1)]
    return x, level, np.array(foot)


def _squarest(gr, p: np.ndarray, angle: float) -> float:
    """The direction square to the bank at p that no map names: that of the line which stands highest over the ground on both sides."""
    t, best = np.arange(200.0, -201.0, -STEP), (-math.inf, angle)
    for turn in np.radians(np.arange(-SQUARE, SQUARE + 1.0, 5.0)):
        a = angle + turn
        pts = p + t[:, None] * np.array([-math.sin(a), math.cos(a)])
        z, _ = _beside(gr, pts, np.arange(-170.0, 171.0, 10.0))
        got = float(np.clip(_over_both_sides(z, 10.0, 40.0)[1].max(axis=1), 0.0, ENOUGH_FT).mean()) - 0.01 * abs(math.degrees(turn))
        best = max(best, (got, a))
    return best[1]


def find(gr, valley, s: float, least_ft: float, line: Optional[np.ndarray] = None) -> tuple[Optional[Bank], str]:
    """The bank that crosses the stream near s feet below the dam, or None and why not. line: the road on the map; without one the bank is looked for in every direction.
    valley: ras1d.Valley."""
    p, angle = valley.stream_at(s)[0], valley.heading(s)
    reach = [float(np.clip(1.3 * np.interp(s, valley.k, valley.half[side]) + 200.0, 350.0, 2000.0)) for side in ("left", "right")]  # on into the valley sides
    if line is not None:
        for stream in (valley.channel, valley.river):  # the stream's own way in the lidar first: the one on the map can lie some hundred feet beside the opening
            hit = shapely.get_coordinates(LineString(line).intersection(LineString(stream)))
            if len(hit):
                p = hit[np.argmin(np.hypot(*(hit - p).T))]
                break
    else:
        a = _squarest(gr, p, angle)
        left = np.array([-math.sin(a), math.cos(a)])
        line = np.array([p + reach[0] * left, p - reach[1] * left])
    pts, at = on_the_map(line, p, angle, *reach)
    crest = ridge(gr, pts, at)
    x, z, foot = profile(gr, crest)
    way = LineString(crest)
    t = x - float(way.project(Point(crest[at])))
    with np.errstate(invalid="ignore"):
        over, floor = z - np.fmax(*foot), np.fmin(*foot)
        close = np.abs(t) <= 60.0
        if not np.isfinite(np.r_[z[close], floor[close]]).any():
            return None, "no lidar there"
        bed = float(np.nanmin(np.r_[z[close], floor[close]]))
        slope = np.abs(np.gradient(np.convolve(np.pad(z, 5, mode="edge"), np.ones(11) / 11, "valid"), 5.0))
        bank = (over >= least_ft) & (z >= bed + least_ft) & (slope <= GRADE)
        side = [np.flatnonzero(bank & (t < 0) & (t >= -400.0))[-40:], np.flatnonzero(bank & (t > 0) & (t <= 400.0))[:40]]
        road = [float(np.median(z[k])) for k in side if len(k) >= 6]
        middle = np.abs(t) <= 25.0
        solid = bool((over[middle] >= least_ft).mean() >= 0.8 and (z[middle] >= bed + least_ft).all())
        if not road and not solid:
            return None, "no bank"
        guess = min(road) if road else float(np.median(z[middle]))
        shut = ~(z < bed + 0.6 * max(guess - bed, 1.0))
        solid = solid and bool(shut[middle].all())
        # the opening is the nearest place that is about as low as the stream
        low = np.flatnonzero((z <= bed + max(0.25 * (guess - bed), 1.5)) & (np.abs(t) <= 250.0))
        if len(low) or not solid:
            i = int(low[np.argmin(np.abs(t[low]))]) if len(low) else int(np.nanargmin(np.where(close, z, np.inf)))
            a = i - int(np.argmax(shut[i::-1])) if shut[i::-1].any() else 0
            b = i + int(np.argmax(shut[i:])) if shut[i:].any() else len(x) - 1
            gap, solid = float(max(x[b] - x[a] - 5.0, 0.0)), a == b
            part = np.nan_to_num(z[a:b + 1], nan=np.inf)
            i = a + int(np.argmin(np.where(part <= part.min() + 0.5, np.abs(x[a:b + 1] - (x[a] + x[b]) / 2), np.inf)))  # the middle of a flat bed
        else:  # a culvert: where the ground is low on both sides
            i = int(np.argmin(np.where(np.abs(t) <= 150.0, np.nan_to_num(np.fmax(*foot), nan=np.inf) + 0.01 * np.abs(t), np.inf)))
            a = b = i
            gap = 0.0
    if gap > WIDEST_FT:
        return None, "a long bridge"
    side = [k[bank[k]] for k in (np.arange(max(a - 40, 0), a + 1), np.arange(b, min(b + 41, len(x))))]
    road = [float(np.median(z[k])) for k in side if len(k) >= 6]
    if not road or 5.0 * sum(map(len, side)) < (50.0 if solid else EVIDENCE_FT):
        return None, "no bank"
    near = np.abs(x - x[i]) <= 60.0
    bed = float(np.nanmin(np.r_[z[near], floor[near]]))
    if min(road) - bed < least_ft:
        return None, "no bank"
    here = way.interpolate(x[i])
    stream = next((q for q in (LineString(valley.channel), LineString(valley.river)) if q.distance(way) < 1.0), None)
    over_it = shapely.get_parts(way.intersection(stream)) if stream is not None else []
    if not len(over_it) or shapely.distance(over_it, here).min() > 300.0:  # a bank beside the stream, where the road itself has none
        return None, "runs along the valley"
    there = stream.project(shapely.centroid(over_it[np.argmin(shapely.distance(over_it, here))]))
    chord = lambda q, m, half: np.subtract(*(shapely.get_coordinates(q.interpolate(np.clip(m + k, 0.0, q.length)))[0] for k in (half, -half)))  # noqa: E731
    c, w = chord(way, x[i], gap / 2 + 75.0), chord(stream, there, gap / 2 + 75.0)
    if not solid and abs(c @ w) > math.cos(math.radians(ALONG)) * np.hypot(*c) * np.hypot(*w):
        return None, "runs along the valley"
    u, v = (shapely.get_coordinates(way.interpolate(np.clip(x[i] + k, 0.0, way.length)))[0] for k in (-300.0, 300.0))
    turn = math.degrees((math.atan2(v[0] - u[0], u[1] - v[1]) - angle + math.pi) % (2 * math.pi) - math.pi)
    if abs(turn) > SKEW and not solid:
        return None, "runs along the valley"
    k = int(np.argmin(np.hypot(*(crest - shapely.get_coordinates(here)[0]).T)))
    return Bank(crest, k, angle + math.radians(float(np.clip(turn, -SQUARE, SQUARE))), float(np.median(over[np.concatenate(side)])), min(road), bed, gap), ""


def pairs(line: np.ndarray, at: int, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """(centers on one side, on the other) of the cells along a line: a face of one cell's length lies in the middle of the stream, the others follow it."""
    u = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    m = u[at] + cell * np.arange(-math.floor(max(u[at] - cell / 2, 0.0) / cell), math.floor(max(u[-1] - u[at] - cell / 2, 0.0) / cell) + 1)
    on = lambda x: np.column_stack([np.interp(x, u, line[:, 0]), np.interp(x, u, line[:, 1])])  # noqa: E731
    a, b = on(m - cell / 2), on(m + cell / 2)
    d = (b - a) / np.maximum(np.hypot(*(b - a).T), 1e-9)[:, None]
    mid = (a + b) / 4 + on(m) / 2  # between the chord and the line
    side = np.column_stack([-d[:, 1], d[:, 0]]) * cell / 2
    return mid + side, mid - side
