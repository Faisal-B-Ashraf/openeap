"""Ground beside the stream in a 1D cross section that only stores water until the flood stands high enough.

Two kinds: low ground behind a ridge, which the flood reaches only over the ridge, and wide flats under shallow water. The second kind is there
because of how HEC-RAS 6.6's 1D finite volume solver works out friction: with one hydraulic radius for each overbank, not with the conveyance in
its own property table. A wide flat under a few inches of water makes that radius small at once, so the overbank carries less although the water
rose. Then two levels fit the same flow and the run jumps between them (Pennsylvania: 1.8 ft within 4 minutes). So such ground counts from the
level on at which it lets the overbank carry no less than without it.

Not beside a road: there the road rules the level and not the friction, and HEC-RAS lets no water run over a part of the road that stands in front of such ground.
Nor does the water come to a low part of a road along the road, but over the plain above it (gets_to). At a highway in Illinois half of the flood ran over a part that lies
behind a higher one: in 2D from 354.5 ft on, in 1D not below 357 ft while the higher part of the crest counted as the ridge."""

from __future__ import annotations

import heapq
import math
from typing import Callable, Optional

import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.ops import split

from .ground import Ground

MAX_BLOCKS = 9  # HEC-RAS takes ten in one cross section, and one is for the storage of the side valleys
LEAST_FT, DEEP_FT = 60.0, 2.0  # smaller low ground behind a ridge is left as it is
FALL = 0.05  # so much of the section's conveyance a flat may take away before it matters
NEVER_FT = 1e5
LOOK_FT = 1500.0  # so far around a road the water's way to a low part of it is looked for
MOST_CELLS = 40_000


def carried(area: np.ndarray, wetted: np.ndarray, n: np.ndarray) -> float:
    """What one overbank carries at a slope of 1, the way HEC-RAS's 1D finite volume solver has it, from its pieces of one roughness each.

    One hydraulic radius for all of them, and as roughness their mean, each piece counted by what it carries alone (found by comparing 6,594 rows
    of HEC-RAS 6.6's property tables: within 0.2%)."""
    g = (area > 0) & (wetted > 0)
    if not g.any():
        return 0.0
    k = area[g] ** (5 / 3) / wetted[g] ** (2 / 3)
    return 1.486 * float((k / n[g]).sum() / k.sum() * area[g].sum() ** (5 / 3) / wetted[g].sum() ** (2 / 3))


class Overbank:
    """One side of a cross section in strips from the bank outward, each with the level from which it carries flow."""

    def __init__(self, sta, z, n, bank: float, side: int, step_ft: float, way: Optional[Callable[[np.ndarray], np.ndarray]] = None):
        lo, hi = (bank, sta[-1]) if side > 0 else (sta[0], bank)
        x = np.unique(np.r_[np.arange(lo, hi, step_ft), sta[(sta > lo) & (sta < hi)], [a for a, _ in n if lo < a < hi], lo, hi])
        y, k = np.interp(x, sta, z), np.arange(len(x) - 1)[::side]
        self.near, self.far = (x[:-1][k], x[1:][k]) if side > 0 else (x[1:][k], x[:-1][k])
        self.width, self.z, self.wetted = np.diff(x)[k], (0.5 * (y[1:] + y[:-1]))[k], np.hypot(np.diff(x), np.diff(y))[k]
        self.piece = np.maximum(np.searchsorted([a for a, _ in n], 0.5 * (self.near + self.far), side="right") - 1, 0)
        self.n = np.array([v for _, v in n], float)
        self.ridge = np.r_[-NEVER_FT, np.maximum.accumulate(np.maximum(y[1:], y[:-1])[k])[:-1]] if way is None else way(0.5 * (self.near + self.far))  # the highest ground on the way there
        self.start, self.unit = np.full(len(k), -NEVER_FT), np.zeros(len(k), int)

    def carries(self, h: float, start: np.ndarray | None = None) -> float:
        deep = np.where(h > (self.start if start is None else start), np.maximum(h - self.z, 0.0), 0.0)
        i, many = deep > 0, len(self.n)
        return carried(np.bincount(self.piece[i], (deep * self.width)[i], many), np.bincount(self.piece[i], self.wetted[i], many), self.n) if i.any() else 0.0

    def behind_ridges(self) -> None:
        low, a = self.z < self.ridge - 0.01, 0
        while a < len(low):
            b = a
            while b < len(low) and low[b] and self.ridge[b] <= self.ridge[a] + 0.5:
                b += 1
            if b > a and self.width[a:b].sum() >= LEAST_FT and self.ridge[a:b].max() - self.z[a:b].min() >= DEEP_FT - 0.05:
                self._add(np.arange(a, b), float(self.ridge[a:b].max()))
            a = max(b, a + 1)

    def _add(self, strips: np.ndarray, start: float) -> int:
        self.unit[strips], self.start[strips] = self.unit.max() + 1, start
        return int(self.unit.max())

    def helps_from(self, unit: int, levels: np.ndarray) -> float:
        """The level from which these strips never make the overbank carry less than without them."""
        k = self.unit == unit
        t = self.start[k][0]
        up, wet, dry = levels[levels >= t], np.where(k, -NEVER_FT, self.start), np.where(k, NEVER_FT, self.start)
        more = np.array([self.carries(h, wet) / max(self.carries(h, dry), 1e-9) - 1.0 for h in up])
        less = np.flatnonzero(more < -0.001)
        if not len(less):
            return float(t)
        i = less[-1]
        return float(up[i] + (up[i + 1] - up[i]) * more[i] / (more[i] - max(more[i + 1], 0.0))) if i + 1 < len(up) else NEVER_FT

    def settle(self, levels: np.ndarray) -> None:
        for _ in range(4):
            before = self.start.copy()
            for u in sorted(range(1, self.unit.max() + 1), key=lambda u: self.start[self.unit == u][:1].tolist()):
                if (self.unit == u).any():
                    self.start[self.unit == u] = self.helps_from(u, levels)
            if np.array_equal(before, self.start):
                break

    def flats(self, levels: np.ndarray, rest: np.ndarray) -> None:
        """Find the levels where the overbank carries less although the water rose, and leave out the ground that got wet there."""
        for _ in range(8):
            k = np.array([self.carries(h) for h in levels])
            top = np.maximum.accumulate(k)
            fall = (top - k) / np.maximum(top + rest, 1e-9)
            low = np.r_[False, fall > 0, False]
            spans = [(a, b) for a, b in zip(np.flatnonzero(~low[:-1] & low[1:]), np.flatnonzero(low[:-1] & ~low[1:])) if fall[a:b].max() > FALL]
            if not spans:
                return
            a, b = spans[0]
            least, start = levels[a - 1], float(levels[b]) if b < len(levels) else NEVER_FT
            old_unit, old_start = self.unit.copy(), self.start.copy()
            for _ in range(4):  # the ground that gets wet until it carries enough belongs to it too
                self.unit, self.start = old_unit.copy(), old_start.copy()
                strips = np.flatnonzero((self.z >= least - 0.01) & (self.z < start) & (self.start < start))
                if not len(strips):
                    return
                u = self._add(strips, start)
                later = self.helps_from(u, levels)
                if later <= start:
                    break
                start = later
            self.start[self.unit == u] = start
            self.settle(levels)

    def blocks(self) -> list[tuple[float, float, float]]:
        """(from, to, level) for HEC-RAS: strips of one start side by side, with ground between them that is dry up to that level anyway."""
        out = []
        for t in np.unique(self.start[self.unit > 0]):
            k = np.flatnonzero((self.unit > 0) & (self.start == t))
            dry = (self.unit == 0) & (self.z >= t)
            runs = [[k[0], k[0]]]
            for i in k[1:]:
                if dry[runs[-1][1] + 1:i].all():
                    runs[-1][1] = i
                else:
                    runs.append([i, i])
            out += [(*sorted((float(self.near[a]), float(self.far[b]))), float(t)) for a, b in runs]
        return out


def join(blocks: list[tuple[float, float, float]], most: int) -> list[tuple[float, float, float]]:
    """At most so many blocks: neighbors that touch become one with the higher level, those nearest in level first; then the narrowest go."""
    q = sorted(blocks)
    while len(q) > most:
        near = [(abs(a[2] - b[2]), i) for i, (a, b) in enumerate(zip(q[:-1], q[1:])) if b[0] - a[1] < 1.0]
        if near:
            i = min(near)[1]
            q[i:i + 2] = [(q[i][0], q[i + 1][1], max(q[i][2], q[i + 1][2]))]
        else:
            q.remove(min(q, key=lambda b: b[1] - b[0]))
    return q


def gets_to(gr: Ground, road: np.ndarray, stream: np.ndarray) -> Optional[Callable[[np.ndarray], np.ndarray]]:
    """From which level on the water above a road stands at a place beside it, by the lowest way over the ground on that side of the road.

    road: the line of its crest. stream: a point on the stream above it. Returns a function of points; infinity where no water comes. None when the stream's side can't be told."""
    a, b = (_onward(road[::k]) for k in (-1, 1))
    x0, y0, x1, y1 = shapely.union(LineString(road), Point(stream)).buffer(LOOK_FT).bounds
    side = [p for p in split(shapely.box(x0, y0, x1, y1), LineString([a, *road, b])).geoms if p.covers(Point(stream))]
    if not side:
        return None
    step = max(gr.step, math.sqrt((x1 - x0) * (y1 - y0) / MOST_CELLS))
    x, y = np.arange(x0 + step / 2, x1, step), np.arange(y0 + step / 2, y1, step)
    X, Y = np.meshgrid(x, y)
    z = gr.at(np.column_stack((X.ravel(), Y.ravel()))).reshape(X.shape)
    z = np.pad(np.where(shapely.contains_xy(side[0], X, Y) & np.isfinite(z), z, np.inf), 1, constant_values=np.inf)  # no way leads over the road or out of the grid
    level = np.full(z.shape, np.inf)
    near = np.hypot(X - stream[0], Y - stream[1])
    first = np.where(near < 4 * step, z[1:-1, 1:-1], np.inf)
    if not np.isfinite(first).any():
        return None
    i, j = (int(k) + 1 for k in np.unravel_index(int(first.argmin()), first.shape))
    level[i, j] = z[i, j]
    heap = [(float(z[i, j]), i, j)]
    while heap:  # over the lowest ground first
        h, i, j = heapq.heappop(heap)
        if h > level[i, j]:
            continue
        for k, m in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1), (i - 1, j - 1), (i - 1, j + 1), (i + 1, j - 1), (i + 1, j + 1)):
            up = max(h, z[k, m])
            if up < level[k, m]:
                level[k, m] = up
                heapq.heappush(heap, (float(up), k, m))

    def at(p: np.ndarray) -> np.ndarray:
        q = np.asarray(p, float).reshape(-1, 2)
        r, c = np.floor((q[:, 1] - y0) / step).astype(int) + 1, np.floor((q[:, 0] - x0) / step).astype(int) + 1
        out = np.full(len(q), np.inf)
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                k, m = r + dr, c + dc
                ok = (k >= 0) & (m >= 0) & (k < level.shape[0]) & (m < level.shape[1])
                out[ok] = np.minimum(out[ok], level[k[ok], m[ok]])
        return out

    return at


def _onward(line: np.ndarray) -> np.ndarray:
    """A point far out on the straight way on from the end of a line."""
    far = np.flatnonzero(np.hypot(*(line - line[-1]).T) >= 200.0)  # its last few feet can point anywhere
    d = line[-1] - line[far[-1] if len(far) else 0]
    return line[-1] + d / max(float(np.hypot(*d)), 1e-9) * 1e5


def still_ground(sta: np.ndarray, z: np.ndarray, n: list[tuple[float, float]], banks: tuple[float, float], way: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                 road: bool = False, step_ft: float = 4.0, rise_ft: float = 0.25) -> list[tuple[float, float, float]]:
    """(from, to, level): the ground between the two stations holds water, but carries flow only when the water stands above the level.

    road: the section stands on a road or beside one, where only ridges count. way: the level from which the water gets to each station there, when that is known better than from the section
    itself (see gets_to)."""
    sta, z = np.asarray(sta, float), np.asarray(z, float)
    two = [Overbank(sta, z, n, b, side, step_ft, way) for b, side in ((banks[0], -1), (banks[1], 1)) if (b - sta[0] if side < 0 else sta[-1] - b) > 2 * step_ft]
    inside = (sta >= banks[0]) & (sta <= banks[1])
    top, low = float(max(z[0], z[-1])), float(min([z[inside].min(), *(o.z.min() for o in two)]))
    levels = np.r_[np.arange(low + rise_ft, min(low + 40.0, top + rise_ft), rise_ft), np.arange(low + 40.0, top + 1.0, 1.0)]  # high up on a hillside 1 ft is close enough
    if not two or len(levels) < 2:
        return []
    own = _channel(sta[inside], z[inside], ([v for a, v in n if a <= 0.5 * sum(banks)] or [n[0][1]])[-1], levels)
    for o in two:
        o.behind_ridges()
        if not road:
            o.settle(levels)
    each = [np.array([o.carries(h) for h in levels]) for o in two] if not road else []
    for i, o in enumerate(two if not road else []):
        o.flats(levels, own + sum(e for j, e in enumerate(each) if j != i))
    out = [b for o in two for b in o.blocks() if b[1] - b[0] >= 2 * step_ft]
    return [(round(a, 1), round(b, 1), round(min(t, top + 100.0), 2)) for a, b, t in join(out, MAX_BLOCKS)]


def _channel(sta: np.ndarray, z: np.ndarray, n: float, levels: np.ndarray) -> np.ndarray:
    """What the channel between the banks carries at each level."""
    w, mid, wetted = np.diff(sta), 0.5 * (z[1:] + z[:-1]), np.hypot(np.diff(sta), np.diff(z))
    deep = np.maximum(levels[:, None] - mid[None], 0.0)
    return np.array([carried(np.array([(d * w).sum()]), np.array([wetted[d > 0].sum()]), np.array([n])) for d in deep])
