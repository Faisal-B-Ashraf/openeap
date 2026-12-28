"""The dam's line in the lidar, and the place along it where the valley is deepest.

The stream map often crosses a dam far from its deepest section: at a spillway channel, or simply because its lines are 100 to 500 ft off. A breach put there would stand on the hillside, so
the line is looked for by its shape: a crest at the known elevation with ground on its downstream side that drops by a good part of the dam's height.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np

SEEN_FT = 2.0  # the crest counts as seen where the lidar is within this of its elevation
WIDE_FT = 30.0  # the first search finds a crest this far beside its line
KEEP = 6  # so many of its best lines are looked at closely
MOST_DEG = 100.0  # a stream can bend this much right below its dam


@dataclass
class Axis:
    """The dam's line: `at` is where the river passes under it, `left` points to the left bank, looking downstream."""
    at: np.ndarray
    left: np.ndarray
    down: np.ndarray
    middle: float  # offset of the crest's middle from `at`, + to the left
    fit: float  # share of the crest length that lidar shows at the crest elevation
    drop: float = 0.0  # share of its length where the ground falls away right below it, by a third of the dam's height at its foot
    pool: float = 0.0  # share of its length with lower ground or water above it
    by: str = ""  # "crest": its elevation shows in the terrain; "edge": only the edge where the lake's level ends and the ground falls away; "seen": the line that the research found; "": none


class _Search:
    """Scores lines across the valley as dams. level: "crest" looks for the known crest elevation; "edge" for any level line up to there with the drop right below it, because a
    narrow crest disappears in a coarse terrain, and the lake then stands right up to the drop."""

    def __init__(self, gr, at: np.ndarray, down: np.ndarray, crest_ft: float, length: float, height: Optional[float], level: str = "crest"):
        self.at, self.down, self.crest, self.L, self.H, self.level = np.asarray(at, float), np.asarray(down, float), float(crest_ft), float(length), height, level
        self.toe = 12.0 + 2.6 * height if height else 0.0
        self.gr, self.high = gr, _highest(gr, self.at, 0.95 * self.L + self.toe + 500.0, WIDE_FT) if level == "crest" else gr.at

    def along(self, deg: float) -> tuple[np.ndarray, np.ndarray]:
        a = math.radians(deg)
        dn = np.array([self.down[0] * math.cos(a) - self.down[1] * math.sin(a), self.down[0] * math.sin(a) + self.down[1] * math.cos(a)])
        return dn, np.array([-dn[1], dn[0]])

    def look(self, deg: float, shifts: np.ndarray, mids: np.ndarray, points: int, rough: bool) -> tuple[np.ndarray, ...]:
        """(score, fit, drop, pool) of the lines with this direction, one row per shift and one column per middle."""
        dn, lf = self.along(deg)
        t = np.linspace(-0.5, 0.5, points) * self.L
        o = np.unique(np.round((mids[:, None] * self.L + t[None, :]).ravel(), 1))  # the lines share most of their points
        k = np.searchsorted(o, np.round(mids[:, None] * self.L + t[None, :], 1))
        p = self.at + shifts[:, None, None] * dn + o[None, :, None] * lf
        z = (self.high if rough else self.gr.at)(p.reshape(-1, 2)).reshape(len(shifts), -1)
        inner = slice(points // 5, points - points // 5)  # the valley's sides rise above the crest beside the ends of a dam
        if self.level == "crest":
            level, near = self.crest, SEEN_FT
        else:
            level, near = np.median(z[:, k][:, :, inner], axis=2)[:, :, None], 1.5
        part = lambda a: a[:, k] if a.ndim == 2 else a  # noqa: E731 - a value per point, as one per point of each line
        fit = (np.abs(part(z) - level) < near).mean(axis=2)
        drop, pool = np.zeros_like(fit), np.zeros_like(fit)
        if self.H:
            z_at = lambda d: part(self.gr.at((p + d * dn).reshape(-1, 2)).reshape(len(shifts), -1))  # noqa: E731
            # right below it, too: a lake that stands near the crest is as level as the crest, and the dam is where that level ends
            drop = ((level - z_at(10.0 + 1.3 * self.H) > 0.2 * self.H) & (level - np.fmin(z_at(self.toe), z_at(1.3 * self.toe)) > self.H / 3)).mean(axis=2)
            # a lake's shore is as level as a crest, but there the water lies on the wrong side; and level ground above a drop is a terrace, where a lake is exactly level
            back = level - np.stack([z_at(-self.toe - 60.0), z_at(-self.toe - 160.0)])[:, :, :, inner]
            lower = (back > 1.0).all(axis=0).mean(axis=2)
            rows = np.moveaxis(back, 0, 2).reshape(*fit.shape, -1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # a line beyond the terrain has no water at all
                water = np.nanmedian(rows, axis=2)[:, :, None]
            still = np.abs(rows - water) < 0.15
            pool = np.maximum(lower, np.where((still.mean(axis=2) > 0.6) & (water[:, :, 0] > -0.5), still.mean(axis=2), 0.0))
        # a line near the place and the direction that research found wins over a slightly better one far from it
        score = fit * (1.0 + 0.8 * drop + 0.6 * pool) - 0.001 * abs(deg) - 0.0005 * np.abs(shifts)[:, None] - (0.25 if self.H else 0.6) * np.abs(mids)[None, :]
        if self.level != "crest":  # the water stands no higher than the crest, and not far down on the dam
            score = np.where((level[:, :, 0] < self.crest + 3.0) & (level[:, :, 0] > self.crest - 0.6 * self.H), score, -1.0)
        return score, fit, drop, pool


def _highest(gr, at: np.ndarray, reach: float, wide: float):
    """A function that gives the highest ground within `wide` feet of a point, for points up to `reach` from `at`."""
    from scipy.ndimage import maximum_filter

    s = max(gr.step, wide / 4)
    n = int(reach / s) + 1
    x, y = (at[i] + s * np.arange(-n, n + 1) for i in (0, 1))
    X, Y = np.meshgrid(x, y)
    z = gr.at(np.column_stack((X.ravel(), Y.ravel()))).reshape(X.shape)
    m = int(round(wide / s))
    yy, xx = np.mgrid[-m:m + 1, -m:m + 1]
    top = maximum_filter(np.where(np.isfinite(z), z, -np.inf), footprint=yy ** 2 + xx ** 2 <= (wide / s) ** 2 + 0.01, mode="nearest")

    def f(p: np.ndarray) -> np.ndarray:
        i, j = (np.rint((p[:, 1] - y[0]) / s).astype(int), np.rint((p[:, 0] - x[0]) / s).astype(int))
        ok = (i >= 0) & (j >= 0) & (i < top.shape[0]) & (j < top.shape[1])
        out = np.full(len(p), -np.inf)
        out[ok] = top[i[ok], j[ok]]
        return out

    return f


def find_axis(gr, at: np.ndarray, down: np.ndarray, crest_ft: float, length: float, height: Optional[float] = None, seen: Optional[tuple[np.ndarray, np.ndarray]] = None) -> Axis:
    """The straight line that best follows the crest in the terrain, or the edge where the lake's level ends and the ground falls away. seen: middle and direction downstream of the line that the
    research found in the lidar; the terrain of the model then only settles the last few feet. Square to the river when nothing can be seen."""
    if seen is not None:
        at, down = seen
    for level in ("crest", "edge") if height else ("crest",):
        q = _Search(gr, at, down, crest_ft, length, height, level)
        fit, deg, shift, mid, drop, pool = _best(q, length) if seen is None else _best(q, length, 12.0, 60.0, 0.1)
        if fit >= 0.4 and (not height or drop >= 0.25 and pool >= 0.25):  # else a level line that is no dam: a shore, a road, the edge of a terrace
            dn, lf = q.along(deg)
            return Axis(q.at + shift * dn, lf, dn, mid, fit, drop, pool, level)
    dn, lf = q.along(0.0)
    return Axis(q.at, lf, dn, 0.0, min(fit, 0.39), by="seen" if seen is not None else "")


def _best(q: _Search, length: float, most: float = MOST_DEG, side: float = 240.0, along: float = 0.5) -> tuple[float, ...]:
    """(fit, turn, shift, middle, drop, pool) of the best line: a rough look at all of them, and a close one at the best few. most, side, along: how far it may turn (degrees), and lie down- or
    upstream (feet) and along the valley (lengths of the dam) from where the search starts."""
    turn = float(np.clip(math.degrees(2 * WIDE_FT / (length / 2)), 1.0, 5.0))
    turns, shifts = np.linspace(-most, most, 2 * int(math.ceil(most / turn)) + 1), np.arange(-side, side + 1.0, 30.0)
    mids = np.linspace(-along, along, 2 * int(round(along / 0.05)) + 1)
    left = np.stack([q.look(a, shifts, mids, 41, True)[0] for a in turns])
    best = (-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    dt = turns[1] - turns[0]
    n = max(int(math.ceil(dt / max(math.degrees(8.0 / (length / 2)), 0.1))), 2)
    for _ in range(KEEP):
        i, j, k = np.unravel_index(int(left.argmax()), left.shape)
        left[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2, max(k - 1, 0):k + 2] = -np.inf
        for a in np.linspace(turns[i] - dt, turns[i] + dt, 2 * n + 1):
            sh, md = np.arange(shifts[j] - 30.0, shifts[j] + 31.0, 7.5), np.clip(mids[k] + np.linspace(-0.05, 0.05, 5), -along, along)
            s, f, d, w = q.look(a, sh, md, 121, False)
            u, m = np.unravel_index(int(s.argmax()), s.shape)
            if s[u, m] > best[0]:
                best = (float(s[u, m]), float(f[u, m]), float(a), float(sh[u]), float(md[m]) * length, float(d[u, m]), float(w[u, m]))
    return best[1:]


# ------------------------------------------------------------------ the river's way from the dam

NEAR_FT = 100.0  # a stream map this close to the deepest place at the dam's foot is right
BEGINS_FT = 20.0  # a line that begins farther than this above or below the dam's own line is cut there or drawn on to it
CELL_FT = 20.0
JOIN_FT = 200.0  # the river's bed can lie this far beside the mapped line
MOST_CELLS = 400_000


@dataclass
class Start:
    """Where the river leaves the dam."""
    offset: float  # along the dam's line from `Axis.at`, + to the left: the deepest place at its foot, in the river's own valley
    river: np.ndarray  # the river's line, from the dam's line down
    away: float = 0.0  # how far from that place the stream map crosses the dam
    old: tuple[float, float] = (0.0, 0.0)  # the first so many feet of the mapped line were replaced (none where it begins below the dam) ...
    new: tuple[float, float] = (0.0, 0.0)  # ... by so many (none where it began above the dam); its first number is where the mapped line begins

    def station(self, s: float) -> float:
        """A distance down the mapped river as one down this line."""
        (_, a), (begins, b) = self.old, self.new
        return begins + s * (b - begins) / a if s < a else s - a + b


def lowest(gr, ax: Axis, length: float, toe: float) -> tuple[np.ndarray, np.ndarray]:
    """(offsets along the dam, lowest ground just past its toe there)."""
    t = np.arange(-length / 2, length / 2 + 1, 5.0) + ax.middle
    return t, np.nanmin(np.vstack([gr.at(ax.at + d * ax.down + t[:, None] * ax.left) for d in (toe, toe + 40, toe + 80)] + [np.full(len(t), 1e9)]), axis=0)


def river_offset(gr, ax: Axis, length: float, toe: float) -> float:
    """Where along the dam the river leaves it: the lowest ground just past the toe."""
    t, z = lowest(gr, ax, length, toe)
    low = np.flatnonzero(z <= z.min() + 0.5)
    return float(t[low[np.argmin(np.abs(t[low]))]])


def start(gr, river: np.ndarray, ax: Axis, length: float, toe: float) -> Start:
    """The deepest place at the foot of the dam that drains to the river, and the river's line from there. Where the stream map crosses the dam somewhere else, the line follows the lowest
    ground down to where the two meet. It begins at the dam in any case, because all distances down the valley count from there: the map's own line can begin some hundred feet below the dam,
    or above it, where the inventory has its point."""
    ro = river_offset(gr, ax, length, toe)
    sta = np.r_[0.0, np.cumsum(np.hypot(*np.diff(river, axis=0).T))]
    on = lambda s: np.column_stack([np.interp(s, sta, river[:, 0]), np.interp(s, sta, river[:, 1])])  # noqa: E731
    fine = np.arange(0.0, sta[-1], 10.0)
    p = on(fine)
    past = (p - ax.at) @ ax.down
    out = np.flatnonzero(past >= toe)
    if not len(out):
        return Start(ro, river)
    s_out = float(fine[out[0]])  # the map's river has left the dam's foot here
    away = lambda t: float(np.hypot(*(p[out[0]:] - (ax.at + toe * ax.down + t * ax.left)).T).min())  # noqa: E731
    gap = away(ro)
    got = _way_down(gr, ax, length, toe, on, s_out, min(s_out + 2.0 * gap + 500.0, 0.6 * sta[-1])) if gap > NEAR_FT else None
    if got is not None:
        ro, way, s_in = got
        gap = away(ro)
        if gap > NEAR_FT:
            first = np.vstack([ax.at + ro * ax.left, way, on(np.array([s_in + 100.0]))])
            had = float(np.hypot(*np.diff(first, axis=0).T).sum())
            # from there on through the map's own points: through others the line would cut its bends elsewhere, and all distances down the valley would drift
            return Start(ro, np.vstack([first, river[sta > s_in + 100.0]]), gap, (0.0, s_in + 100.0), (max(float(past[0]), 0.0), had))
    if past[0] > BEGINS_FT:
        beside = float((river[0] - ax.at) @ ax.left)
        foot = ax.at + (ro if gap > NEAR_FT or abs(ro - beside) <= past[0] else beside) * ax.left  # straight up where the breach is near anyway: no sharp bend along the dam's foot
        return Start(ro, np.vstack([foot, river]), gap, new=(0.0, float(np.hypot(*(river[0] - foot)))))
    above = np.flatnonzero(past[:out[0]] <= 0.0)
    if len(above) and fine[above[-1]] > BEGINS_FT:
        cut = float(fine[above[-1]])
        return Start(ro, np.vstack([on(np.array([cut])), river[sta > cut + 1.0]]), gap, old=(0.0, cut))
    return Start(ro, river, gap)


def _way_down(gr, ax: Axis, length: float, toe: float, on, s_out: float, s_in: float) -> Optional[tuple[float, np.ndarray, float]]:
    """(offset along the dam, line of the lowest ground from there, station of the mapped river where it ends), for the deepest place at the dam's foot whose water comes past that station.
    Water rises from the edges of a window over the ground, always over the lowest place first, so that every place gets the way that its own water takes. A valley beside the river's that the
    dam closes too drains out of the window by itself."""
    import heapq

    s, end = CELL_FT, on(np.array([s_in]))[0]
    # a grid square to the dam: rows go down from its foot, columns along it from right to left
    q = on(np.arange(s_out, s_in + 1.0, 20.0)) - ax.at
    lo, hi = min(ax.middle - length / 2, float((q @ ax.left).min())) - 300.0, max(ax.middle + length / 2, float((q @ ax.left).max())) + 300.0
    d, t = np.arange(toe, float((q @ ax.down).max()) + 300.0 + s, s), np.arange(lo, hi + s, s)
    if len(d) * len(t) > MOST_CELLS or len(d) < 4:
        return None
    D, T = np.meshgrid(d, t, indexing="ij")
    P = ax.at + D[..., None] * ax.down + T[..., None] * ax.left
    g = gr.at(P.reshape(-1, 2)).reshape(D.shape)
    here = np.isfinite(g)
    near = np.hypot(P[..., 0] - end[0], P[..., 1] - end[1])  # from the mapped river where the search ends
    edge = np.zeros(g.shape, bool)
    edge[-1], edge[1:, 0], edge[1:, -1] = True, True, True
    edge[1:-1, 1:-1] = here[1:-1, 1:-1] & ~(here[:-2, 1:-1] & here[2:, 1:-1] & here[1:-1, :-2] & here[1:-1, 2:])  # and where the lidar ends
    level = np.where(edge & here, g, np.inf)
    before = np.full(g.shape + (2,), -1)
    ours, done = np.zeros(g.shape, bool), np.zeros(g.shape, bool)
    heap = [(float(g[i, j]), 0.0, int(i), int(j)) for i, j in np.argwhere(edge & here)]
    heapq.heapify(heap)
    while heap:
        h, way, i, j = heapq.heappop(heap)
        if done[i, j]:
            continue
        done[i, j] = True
        ours[i, j] = near[i, j] <= JOIN_FT or (before[i, j, 0] >= 0 and ours[tuple(before[i, j])])
        for k, m, w in ((i, j + 1, 1.0), (i + 1, j, 1.0), (i, j - 1, 1.0), (i - 1, j, 1.0), (i + 1, j + 1, 1.414), (i + 1, j - 1, 1.414), (i - 1, j + 1, 1.414), (i - 1, j - 1, 1.414)):
            if 0 <= k < g.shape[0] and 0 <= m < g.shape[1] and here[k, m] and not done[k, m]:
                up = max(h, float(g[k, m]))
                if up < level[k, m]:
                    level[k, m], before[k, m] = up, (i, j)
                    heapq.heappush(heap, (up, way + w, k, m))
    rows = min(int(80.0 / s) + 1, len(d))
    under = (t >= ax.middle - length / 2) & (t <= ax.middle + length / 2)
    z = np.where(ours[:rows] & under[None, :], g[:rows], np.inf)
    if not np.isfinite(z).any():
        return None
    low = np.argwhere(z <= z.min() + 0.5)
    i, j = (int(x) for x in low[np.argmin(np.abs(t[low[:, 1]]))])
    path = [(i, j)]
    while near[path[-1]] > JOIN_FT:
        path.append(tuple(int(x) for x in before[path[-1]]))
    while before[path[-1]][0] >= 0 and near[tuple(before[path[-1]])] < near[path[-1]]:  # on to where it is nearest to the mapped line
        path.append(tuple(int(x) for x in before[path[-1]]))
    p = P[tuple(np.array(path).T)]
    return float(t[j]), p[np.r_[np.arange(0, len(p) - 1, 5), len(p) - 1]], s_in
