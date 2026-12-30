"""Ground beside the stream in a 1D cross section that only stores water until the flood stands high enough.

Two kinds: low ground behind a ridge, which the flood reaches only over the ridge, and wide flats under shallow water. The second kind is there
because of how HEC-RAS 6.6's 1D finite volume solver works out friction: with one hydraulic radius for each overbank, not with the conveyance in
its own property table. A wide flat under a few inches of water makes that radius small at once, so the overbank carries less although the water
rose. Then two levels fit the same flow and the run jumps between them (Pennsylvania: 1.8 ft within 4 minutes). So such ground counts from the
level on at which it lets the overbank carry no less than without it.

Not beside a road: there the road rules the level and not the friction, and HEC-RAS lets no water run over a part of the road that stands in front of such ground.
Nor does the water come to a low part of a road along the road, but over the plain above it (gets_to). At a highway in Illinois half of the flood ran over a part that lies
behind a higher one: in 2D from 354.5 ft on, in 1D not below 357 ft while the higher part of the crest counted as the ridge.

A stream that winds back through the same section (a loop) stands in it twice, but the flood runs through one place after the other. The second one carries nothing until the ground between them is under
water. At a dam in Kansas that is so at 26 of 148 sections."""

from __future__ import annotations

import math
from typing import Callable, Optional, Sequence

import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.ops import split

from .ground import Ground

MAX_BLOCKS = 9  # HEC-RAS takes ten in one cross section, and one is for the storage of the side valleys
LEAST_FT, DEEP_FT = 60.0, 2.0  # smaller low ground behind a ridge is left as it is
LOOP_FT = 0.5  # but a loop of the stream counts from this depth on, however narrow it is
FALL = 0.05  # so much of the section's conveyance a flat may take away before it matters
NEVER_FT = 1e5
LOOK_FT = 1500.0  # so far around a road the water's way to a low part of it is looked for
UP_FT = 2000.0  # and so far up the valley its way around a bank of the stream
PIT_FT = 3.0  # ground that lies so much lower than the bed of the stream beside it is a pit, where no water runs off from it
DOWN_FT = 3000.0  # so far down the valley a way out of it is looked for
MOST_CELLS = 40_000


def carried(area: np.ndarray, wetted: np.ndarray, n: np.ndarray) -> np.ndarray:
    """What one overbank carries at a slope of 1, the way HEC-RAS's 1D finite volume solver has it, from its pieces of one roughness each (area, wetted: also in rows, one for each water level).

    One hydraulic radius for all of them, and as roughness their mean, each piece counted by what it carries alone (found by comparing 6,594 rows
    of HEC-RAS 6.6's property tables: within 0.2%)."""
    g = (area > 0) & (wetted > 0)
    area, wetted, some = np.where(g, area, 0.0), np.where(g, wetted, 0.0), g.any(axis=-1)
    k = area ** (5 / 3) / np.where(g, wetted, 1.0) ** (2 / 3)
    return 1.486 * (k / n).sum(axis=-1) / np.where(some, k.sum(axis=-1), 1.0) * area.sum(axis=-1) ** (5 / 3) / np.where(some, wetted.sum(axis=-1), 1.0) ** (2 / 3)


def mean_n(g: np.ndarray, n: np.ndarray, h: float) -> float:
    """Manning's n of the wet part of a section, weighted by area. g: station and level of its ground; n: from which station on which value; h: the water's level."""
    mid = (g[:-1, 0] + g[1:, 0]) / 2
    d = np.clip(h - (g[:-1, 1] + g[1:, 1]) / 2, 0.0, None) * np.diff(g[:, 0])
    k = np.clip(np.searchsorted(n[:, 0], mid, side="right") - 1, 0, len(n) - 1)
    return float((n[k, 1] * d).sum() / d.sum()) if d.sum() > 0 else float("nan")


class Overbank:
    """One side of a cross section in strips from the bank outward, each with the level from which it carries flow."""

    def __init__(self, sta, z, n, bank: float, side: int, step_ft: float, way: Optional[Callable[[np.ndarray], np.ndarray]] = None, road: bool = False,
                 loops: Sequence[tuple[float, float]] = ()):
        lo, hi = (bank, sta[-1]) if side > 0 else (sta[0], bank)
        x = np.unique(np.r_[np.arange(lo, hi, step_ft), sta[(sta > lo) & (sta < hi)], [a for a, _ in n if lo < a < hi], lo, hi])
        y, k = np.interp(x, sta, z), np.arange(len(x) - 1)[::side]
        self.near, self.far = (x[:-1][k], x[1:][k]) if side > 0 else (x[1:][k], x[:-1][k])
        self.width, self.z, self.wetted = np.diff(x)[k], (0.5 * (y[1:] + y[:-1]))[k], np.hypot(np.diff(x), np.diff(y))[k]
        self.piece = np.maximum(np.searchsorted([a for a, _ in n], 0.5 * (self.near + self.far), side="right") - 1, 0)
        self.n = np.array([v for _, v in n], float)
        of = np.eye(len(self.n))[self.piece]
        self.parts = np.stack([of * self.width[:, None], of * (self.width * (self.z - self.z.min()))[:, None], of * self.wetted[:, None]])
        self.ridge = np.r_[-NEVER_FT, np.maximum.accumulate(np.maximum(y[1:], y[:-1])[k])[:-1]]  # the highest ground on the way there
        mid = 0.5 * (self.near + self.far)
        self.loops = [(mid >= a) & (mid <= b) for a, b in loops]
        if way is not None:
            other = np.where(np.any(self.loops, axis=0), np.inf, way(mid)) if self.loops else way(mid)
            self.ridge = other if road else np.minimum(self.ridge, other)
        self.start, self.unit = np.full(len(k), -NEVER_FT), np.zeros(len(k), int)

    def carries(self, levels, start: np.ndarray | None = None) -> np.ndarray:
        """What it carries at a water level, or at each of several."""
        wet = np.maximum(self.z, self.start if start is None else start)  # from this level on a strip counts
        order = np.argsort(wet, kind="stable")
        sums = np.cumsum(np.pad(self.parts[:, order], ((0, 0), (1, 0), (0, 0))), axis=1)[:, np.searchsorted(wet[order], levels)]
        return carried(sums[0] * (np.asarray(levels, float)[..., None] - self.z.min()) - sums[1], sums[2], self.n)

    def behind_ridges(self) -> None:
        low, a = self.z < self.ridge - 0.01, 0
        for loop in self.loops:
            k = np.flatnonzero(loop & low)
            if len(k) and self.ridge[k].max() - self.z[k].min() >= LOOP_FT:
                self._add(k, float(self.ridge[k].max()))
                low[k] = False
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
        more = self.carries(up, wet) / np.maximum(self.carries(up, dry), 1e-9) - 1.0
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
            k = self.carries(levels)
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


def gets_to(gr: Ground, road: np.ndarray, stream: np.ndarray, leaves: bool = False) -> Optional[Callable[[np.ndarray], np.ndarray]]:
    """From which level on the water above a road stands at a place beside it, by the lowest way over the ground on that side of the road.

    road: the line of its crest. stream: a point on the stream above it. leaves: the other way round, from which level on the water at a place gets to the stream, or away over the end of the ground looked
    at (LOOK_FT). Returns a function of points; infinity where no water comes. None when the stream's side can't be told."""
    a, b = (_onward(road[::k]) for k in (-1, 1))
    x0, y0, x1, y1 = shapely.union(LineString(road), Point(stream)).buffer(LOOK_FT).bounds
    side = [p for p in split(shapely.box(x0, y0, x1, y1), LineString([a, *road, b])).geoms if p.covers(Point(stream))]
    return _lowest_way(gr.at, gr.step, side[0], np.reshape(stream, (1, 2)), 4.0, (x0, y0, x1, y1) if leaves else None) if side else None


def from_above(gr: Ground, ends: np.ndarray, up: np.ndarray, slope: float, stream: np.ndarray) -> Optional[Callable[[np.ndarray], np.ndarray]]:
    """From which level on the flood stands at a place of a cross section, when it can also get there over the ground further up the valley: past the end of a high bank, or through a gap in it.

    ends: of the section. up: the direction up the valley. slope: how much higher the water stands there, feet for each foot. stream: points along it. In Nebraska the banks of a creek stand 3 to 7 ft
    over a plain 5,000 ft wide. At 11 of 64 sections the plain carried nothing until the water stood over them, and then up to 23 times as much at once as the creek alone."""
    region = shapely.Polygon([ends[0], ends[-1], ends[-1] + UP_FT * up, ends[0] + UP_FT * up])
    inside = stream[shapely.contains_xy(region, *stream.T)] if len(stream) else stream
    if not len(inside):
        return None
    return _lowest_way(lambda p: gr.at(p) - slope * np.maximum((p - ends[0]) @ up, 0.0), gr.step, region, inside, 2.0)


def way_out(gr: Ground, ends: np.ndarray, down: np.ndarray, stream: np.ndarray) -> Callable[[float], float]:
    """From which level on the water that stands at a station of a cross section runs off, back to the stream or on down the valley, over the ground below the section. Infinity: it doesn't.

    ends: of the section. down: the direction down the valley. stream: points along it."""
    def level(x: float) -> float:
        across = ends[-1] - ends[0]
        rows = [ends[0] + np.linspace(0.0, 1.0, 60)[:, None] * across + (d - 3 * gr.step) * down for d in (DOWN_FT, DOWN_FT / 2)]
        lower = next((q for q in rows if np.isfinite(gr.at(q)).mean() > 0.5), rows[0][:0])  # further on the ground may not be there: the model ends
        region = shapely.Polygon([ends[0], ends[-1], ends[-1] + DOWN_FT * down, ends[0] + DOWN_FT * down])
        way = _lowest_way(gr.at, gr.step, region, np.vstack([stream[shapely.contains_xy(region, *stream.T)], lower]), 2.0)
        return float(way(ends[0] + x / float(np.hypot(*across)) * across)[0]) if way is not None else math.inf

    return level


def full_pits(sta: np.ndarray, z: np.ndarray, banks: tuple[float, float], leaves: Callable[[float], float]) -> tuple[np.ndarray, float, float]:
    """(the ground with the pits beside the stream full to their rims, how deep the deepest is under its rim, the square feet that fills).

    A quarry or a pond can lie lower than the stream's bed, with higher ground between the two. No water leaves it, and the flood gets there only over that ground. But a cross section has one water
    level: the pit stands full from the start up to the river's level, takes a part of every flood though none gets there, and once the river runs over the ground between, HEC-RAS lets it through the
    whole depth of the pit. At a quarry in Ohio, 63 ft lower than the creek, the solution did not settle at 362 steps, by up to 4.7 ft. Full to its rim a pit carries only what
    stands above that.

    leaves: from which level on water at a station runs off (way_out). A plain can lie lower than a river between its own levees, but the water runs off there: that is no pit."""
    sta, before = np.asarray(sta, float), np.asarray(z, float)
    z, bed, deepest = before.copy(), float(before[(sta >= banks[0]) & (sta <= banks[1])].min()), 0.0
    for k in (np.flatnonzero(sta < banks[0])[::-1], np.flatnonzero(sta > banks[1])):  # from the bank outward
        a = 0
        while a < len(k):
            if before[k[a]] > bed - PIT_FT:
                a += 1
                continue
            r = int(before[k[:a]].argmax()) if a else 0
            rim = max(float(before[k[r]]), bed) if a else bed
            b = next((i for i in range(a, len(k)) if before[k[i]] >= rim), len(k))
            low = k[a:b][before[k[a:b]] <= bed - PIT_FT]
            if abs(sta[low[-1]] - sta[low[0]]) >= LEAST_FT:
                foot = int(low[before[low].argmin()])
                rim = min(rim, leaves(float(sta[foot])))
                if rim > before[foot] + DEEP_FT:
                    z[k[r:b]] = np.maximum(before[k[r:b]], rim)
                    deepest = max(deepest, rim - float(before[foot]))
            a = b
    return z, deepest, float(np.trapezoid(z - before, sta)) if deepest else 0.0


def _lowest_way(ground: Callable[[np.ndarray], np.ndarray], least_ft: float, region, stream: np.ndarray, near: float,
                ends: Optional[tuple[float, float, float, float]] = None) -> Optional[Callable[[np.ndarray], np.ndarray]]:
    """The level that water from the stream has to reach before it gets to a place, by the lowest way over the ground of a region. stream: points; the lowest ground within so many cells of each is
    where the water comes from. ends: or from anywhere along the edge of this box, or where the ground ends. Returns a function of points; infinity where no way leads."""
    x0, y0, x1, y1 = region.bounds
    step = max(least_ft, math.sqrt((x1 - x0) * (y1 - y0) / MOST_CELLS))
    x, y = np.arange(x0 + step / 2, x1, step), np.arange(y0 + step / 2, y1, step)
    if not len(x) or not len(y):
        return None
    X, Y = np.meshgrid(x, y)
    z = ground(np.column_stack((X.ravel(), Y.ravel()))).reshape(X.shape)
    none = np.pad(~np.isfinite(z), 1)
    z = np.where(shapely.contains_xy(region, X, Y) & np.isfinite(z), z, np.inf)  # no way leads over the road or out of the grid
    start = set()
    if ends:
        edge = (X < ends[0] + step) | (Y < ends[1] + step) | (X > ends[2] - step) | (Y > ends[3] - step)
        start |= set(np.flatnonzero((edge | none[:-2, 1:-1] | none[2:, 1:-1] | none[1:-1, :-2] | none[1:-1, 2:]) & np.isfinite(z)).tolist())
    for p in stream:
        r, c = (slice(max(int((q - o) / step - near - 1), 0), max(int((q - o) / step + near + 2), 0)) for q, o in ((p[1], y0), (p[0], x0)))
        first = np.where(np.hypot(X[r, c] - p[0], Y[r, c] - p[1]) < near * step, z[r, c], np.inf)
        if first.size and np.isfinite(first.min()):
            i, j = np.unravel_index(int(first.argmin()), first.shape)
            start.add((r.start + int(i)) * z.shape[1] + c.start + int(j))
    if not start:
        return None
    level = np.pad(over_lowest(z, np.array(sorted(start))), 1, constant_values=np.inf)

    def at(p: np.ndarray, around: int = 2) -> np.ndarray:  # the lowest of so many cells around a place
        q = np.asarray(p, float).reshape(-1, 2)
        r, c = np.floor((q[:, 1] - y0) / step).astype(int) + 1, np.floor((q[:, 0] - x0) / step).astype(int) + 1
        out = np.full(len(q), np.inf)
        for dr in range(-around, around + 1):
            for dc in range(-around, around + 1):
                k, m = r + dr, c + dc
                ok = (k >= 0) & (m >= 0) & (k < level.shape[0]) & (m < level.shape[1])
                out[ok] = np.minimum(out[ok], level[k[ok], m[ok]])
        return out

    return at


def over_lowest(z: np.ndarray, start: np.ndarray, water: Optional[np.ndarray] = None) -> np.ndarray:
    """The level that water has to reach to get to each cell of a grid from the cells `start` (numbers in the flat grid). The lowest ways of all cells together are the tree that joins neighbors over the lowest ground
    first (the minimum spanning tree), so no other way has to be looked at. water: how high it stands at each of these cells; then no level is lower than the water it comes from."""
    on, number = np.isfinite(z), np.full(z.shape, -1)  # the others are no way: most of the grid along a river
    number[on] = np.arange(on.sum())
    ends = []
    for p, q in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:]), (np.s_[:-1, :-1], np.s_[1:, 1:]), (np.s_[:-1, 1:], np.s_[1:, :-1])):
        both = on[p] & on[q]
        ends.append((number[p][both], number[q][both]))
    out = np.full(z.shape, np.inf)
    out[on] = lowest_ways(z[on], *(np.concatenate([e[k] for e in ends]) for k in (0, 1)), number.ravel()[start], water)[0]
    return out


def lowest_ways(flat: np.ndarray, a: np.ndarray, b: np.ndarray, start: np.ndarray, water: Optional[np.ndarray] = None, down: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """over_lowest for places at these levels, of which a[i] and b[i] are neighbors. And the ways: the places in such an order that each one comes after the one before it on its way, and these (as many as there are
    places where the way begins). down: the ways are for water that runs off to `start`, and it takes the steepest one."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order, minimum_spanning_tree

    n, from_ = len(flat), flat.copy()  # how high the ground stands, and the water where a way begins
    if water is not None:
        from_[start] = np.maximum(flat[start], water)
    # one more place, joined to every cell where the water comes from. Of ways that are as low the straight one from there counts, then the one along the crest and not down from it and up again
    over = np.r_[np.maximum(flat[a], flat[b]) + (-1e-7 if down else 1e-7) * np.abs(flat[a] - flat[b]), from_[start] - 1e-6]
    a, b = np.r_[a, np.full(len(start), n)], np.r_[b, start]
    tree = minimum_spanning_tree(coo_matrix((over - over.min() + 1.0, (a, b)), shape=(n + 1, n + 1)).tocsr())  # it takes 0 for no way
    order, before = breadth_first_order(tree, n, directed=False)
    level, ground, first = [math.inf] * n + [-math.inf], flat.tolist(), from_.tolist()
    for k, last in zip(order[1:].tolist(), before[order[1:]].tolist()):
        level[k] = first[k] if last == n else max(level[last], ground[k])
    return np.array(level[:n]), order[1:], before[order[1:]]


def _onward(line: np.ndarray) -> np.ndarray:
    """A point far out on the straight way on from the end of a line."""
    far = np.flatnonzero(np.hypot(*(line - line[-1]).T) >= 200.0)  # its last few feet can point anywhere
    d = line[-1] - line[far[-1] if len(far) else 0]
    return line[-1] + d / max(float(np.hypot(*d)), 1e-9) * 1e5


def still_ground(sta: np.ndarray, z: np.ndarray, n: list[tuple[float, float]], banks: tuple[float, float], way: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                 road: bool = False, step_ft: float = 4.0, rise_ft: float = 0.25, loops: Sequence[tuple[float, float]] = ()) -> list[tuple[float, float, float]]:
    """(from, to, level): the ground between the two stations holds water, but carries flow only when the water stands above the level.

    road: the section stands on a road or beside one, where only ridges count. way: the level from which the water gets to each station: beside a road by gets_to, else by from_above, where the
    lower one of this level and the section's own ridge counts. loops: (from, to) where the stream itself crosses the section once more; there only the ridge counts."""
    sta, z = np.asarray(sta, float), np.asarray(z, float)
    two = [Overbank(sta, z, n, b, side, step_ft, way, road, loops) for b, side in ((banks[0], -1), (banks[1], 1)) if (b - sta[0] if side < 0 else sta[-1] - b) > 2 * step_ft]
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
    each = [o.carries(levels) for o in two] if not road else []
    for i, o in enumerate(two if not road else []):
        o.flats(levels, own + sum(e for j, e in enumerate(each) if j != i))
    out = [b for o in two for b in o.blocks() if b[1] - b[0] >= 2 * step_ft]
    return [(round(a, 1), round(b, 1), round(min(t, top + 100.0), 2)) for a, b, t in join(out, MAX_BLOCKS)]


def _channel(sta: np.ndarray, z: np.ndarray, n: float, levels: np.ndarray) -> np.ndarray:
    """What the channel between the banks carries at each level."""
    w, mid, wetted = np.diff(sta), 0.5 * (z[1:] + z[:-1]), np.hypot(np.diff(sta), np.diff(z))
    deep = np.maximum(levels[:, None] - mid[None], 0.0)
    return carried((deep * w).sum(axis=1, keepdims=True), np.where(deep > 0, wetted, 0.0).sum(axis=1, keepdims=True), np.array([n]))
