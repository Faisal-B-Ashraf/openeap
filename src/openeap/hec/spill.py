"""Water that leaves the river past the ends of the cross sections: how far it gets up side valleys, over ridges and into the hollows behind them.

A cross section has one water level and ends on high ground. Where the ground past its end is lower than the river, the flood goes on there, which HEC-RAS does not compute in 1D. OpenEAP follows that water over the
ground from the stream on, on the way that it takes and not as the crow flies across a ridge. It does the same between the sections, where low ground behind a bank gets its water through a gap further down.

What holds the water back: It stands no higher than the river at the place where it comes from. Behind a ridge it is no deeper than over the ridge, unless something holds it there. And only so much gets over a ridge
while the river stands above it, all of it together no more than the flood brings. The water spreads as far as that goes, and a hollow behind the ridge fills as far as that goes. Once the hollow is full, it stands
where as much runs out of it as comes in, over its lowest place or back into the river further down.

Held against the floods of HEC-RAS in 2D at 55 dams, beside the cross sections (sunny day, 823 acres in 2D): the rule before this one filled all lower ground within reach and drew 612 acres too much, this one 181.
It misses 145 acres, the one before 155. Between the sections the levels behind banks are off by 0.8 ft on average, both on a sunny day and in the design flood. The river's own level would be off by 0.9 to 1.0 ft there.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .still import lowest_ways

WEIR = 2.6  # cubic feet a second over each foot of a ridge, times the depth over it to the power of 1.5
DEEP_FT = np.array([0, 0.1, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 100.0])  # over a ridge
DRY_FT = 0.01
FULL = 6  # so many hollows can fill one after the other
SHORE_FT = 0.5  # a bank stands so much over the ground behind it
BESIDE_FT = 1.0  # the bank between the stream and a place: the lowest one on this much fall of the river
DROWNED = 0.25, 16.0  # how many times as deep as the water behind a bank lies under the river the flood runs over it: from the first number on the two levels come closer, at the second they are one


@dataclass
class Stays:
    """How much water a flood can lose over the ground beside the river while it lasts."""
    s: np.ndarray  # how far down the river each cross section stands
    over: np.ndarray  # a row for each section: the cubic feet that get over one foot of a ridge which lies DEEP_FT under the highest water there
    flood: np.ndarray  # the cubic feet that the flood brings past each section

    @classmethod
    def of(cls, s: np.ndarray, t_hr: np.ndarray, wse: np.ndarray, flow: np.ndarray) -> "Stays":
        """wse, flow: a row for each time, a column for each section."""
        under, dt = wse - wse.max(axis=0), 3600.0 * np.gradient(np.asarray(t_hr, float))
        return cls(np.asarray(s, float), WEIR * np.stack([dt @ np.clip(under + d, 0.0, None) ** 1.5 for d in DEEP_FT], axis=1), dt @ np.clip(flow - flow[0], 0.0, None))

    def at(self, s: np.ndarray) -> "Stays":
        """The same for other sections, each like the one nearest to it."""
        s = np.asarray(s, float)
        k = np.abs(s[:, None] - self.s).argmin(axis=1)
        return Stays(s, self.over[k], self.flood[k])

    def lets(self, k: np.ndarray, deep: np.ndarray) -> np.ndarray:
        """What gets over a foot of a ridge beside section k that lies so deep under the highest water."""
        j = np.clip(np.searchsorted(DEEP_FT, deep, side="right") - 1, 0, len(DEEP_FT) - 2)
        f = np.clip((deep - DEEP_FT[j]) / (DEEP_FT[j + 1] - DEEP_FT[j]), 0.0, 1.0)
        return self.over[k, j] * (1 - f) + self.over[k, j + 1] * f


class _Rings:
    """The pixels around a front of water, one step after the other. The corners are tried at two steps of five, and from the last three rings, so that the water gets about as far in every direction."""

    def __init__(self, first: np.ndarray, wide: int, number: Optional[np.ndarray] = None, here: Optional[np.ndarray] = None):
        self.last, self.k, self.number, self.here = [np.unique(first)], 0, number, here
        self.straight, self.slant = np.array([1, -1, wide, -wide]), np.array([wide + 1, wide - 1, 1 - wide, -wide - 1])

    def __bool__(self) -> bool:
        return any(len(q) for q in self.last)

    def pairs(self) -> tuple[np.ndarray, np.ndarray]:
        """(from, to)"""
        self.k += 1
        two = [(self.last[-1], self.straight)] + ([(np.concatenate(self.last), self.slant)] if self.k % 5 in (1, 3) else [])
        a = np.concatenate([np.repeat(q, 4) for q, _ in two])
        if self.number is None:
            return a, np.concatenate([(q[:, None] + d).ravel() for q, d in two])
        b = self.number[np.concatenate([(self.here[q][:, None] + d).ravel() for q, d in two])]
        return a[b >= 0], b[b >= 0]

    def add(self, new: np.ndarray) -> None:
        self.last = (self.last + [np.unique(new)])[-3:]


def _filled(g: np.ndarray, room: float) -> float:
    """The level of so much water on pixels of ground at these levels, in cubic feet for each square foot of a pixel."""
    g = np.sort(g)
    sums = np.cumsum(g)
    i = int(np.searchsorted(np.arange(1, len(g) + 1) * g - sums, room, side="right"))
    return float((room + sums[i - 1]) / i)


def _over(crest: np.ndarray, high: np.ndarray, low: np.ndarray) -> np.ndarray:
    """What runs over the pixels of a crest between water that stands so high on its two sides, the low one down to dry (-inf): a weir that drowns (Villemonte)."""
    up, down = np.clip(high - crest, 0.0, None), np.clip(low - crest, 0.0, None)
    return up**1.5 * (1 - np.minimum(down / np.maximum(up, 1e-9), 1.0) ** 1.5) ** 0.385


def _balance(head: np.ndarray, sill: np.ndarray, out: np.ndarray, beyond: np.ndarray, full: float) -> float:
    """How high above `full` a hollow stands while as much runs out of it as comes in. head, sill: the river's level and the highest ground at each place where the two meet, through which water runs in where the river is
    higher and back where it is lower; out: the ground where it runs off elsewhere, beyond: how high the next hollow stands there. All of these places are as wide as a pixel."""
    lo, hi = full, max(float(head.max()), full)
    for _ in range(25):
        h = (lo + hi) / 2
        q = _over(sill, np.maximum(head, h), np.minimum(head, h))
        lo, hi = (h, hi) if np.where(head > h, q, -q).sum() > _over(out, h, beyond).sum() else (lo, h)
    return lo


def _from_river(zz: np.ndarray, wide: int, first: np.ndarray, level: np.ndarray, far: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(the river's level at the pixel of `first` that is the nearest to each, by the way over ground lower than the river there; which one that is; how many steps it is away; the pixels from which the water would go
    on past `far` pixels)."""
    top, of, when = np.full(len(zz), -np.inf, "float32"), np.full(len(zz), -1, "int32"), np.full(len(zz), 32767, "int16")
    top[first], of[first], when[first] = level, np.arange(len(first)), 0
    rings, ends = _Rings(first, wide), [np.zeros(0, int)]
    r, c = np.divmod(first, wide)
    while rings and rings.k < 1.5 * far:
        a, b = rings.pairs()
        w = top[a]
        ok = (when[b] > rings.k) & (w > zz[b] + DRY_FT)
        a, b, w = a[ok], b[ok], w[ok]
        ok = (b // wide - r[of[a]]) ** 2 + (b % wide - c[of[a]]) ** 2 <= far**2
        ends.append(a[~ok])
        a, b, w = a[ok], b[ok], w[ok]
        o = np.argsort(w, kind="stable")  # the highest comes last and counts
        top[b[o]], of[b[o]], when[b] = w[o], of[a[o]], rings.k
        rings.add(b)
    return top, of, when, np.unique(np.concatenate([*ends, rings.last[-1]]))


def _best(b: np.ndarray, *by: np.ndarray) -> np.ndarray:
    """Which of several ways into each of the pixels b counts: the one with the most of the last of `by`, then of the one before."""
    o = np.lexsort((*by, b))
    return o[np.r_[b[o][1:] != b[o][:-1], True]] if len(o) else o


@dataclass
class Wet:
    """Where the water gets to, pixel by pixel."""
    level: np.ndarray  # how high it stands, -inf where it is dry
    deep: np.ndarray  # how far the shallowest place on its way lies under the river's highest water
    of: np.ndarray  # which of the pixels in the stream it comes from
    door: np.ndarray  # the pixel where it left the cross sections (its number in the flat grid), -1 between them


class _Walk:
    """The water on its way over the ground that it can get to. g: that ground's level, cap: how high the river stands there, here: the pixels in the grid, number: the way back."""

    def __init__(self, g: np.ndarray, cap: np.ndarray, here: np.ndarray, number: np.ndarray, around: np.ndarray, step: float):
        n = len(g)
        self.g, self.cap, self.here, self.number, self.around, self.step = g, cap, here, number, around, step
        # the water: its level, how deep it is over the shallowest place on its way, which place that is, how high it stands before it, how much gets over it and how much of that is used up, where it comes from, and where
        # it left the sections
        self.w, self.deep, self.sill, self.head = np.full(n, -np.inf), np.zeros(n), np.zeros(n, int), np.zeros(n)
        self.has, self.used, self.river, self.door = np.zeros(n), np.zeros(n), np.zeros(n, int), np.full(n, -1)
        self.lake = np.zeros(n, bool)  # a full hollow and its shore, which stand at a level of their own
        self.pool, self.begins = np.zeros(n, int), np.zeros(2, int)  # no hollows yet

    def hollows(self, bed: np.ndarray, a: np.ndarray, b: np.ndarray, off: np.ndarray, water: np.ndarray) -> None:
        """Find the hollows. bed: the ground, and the river's level where the river stands. a, b: pixels beside each other. off: where water runs off, at these levels."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        full, order, before = lowest_ways(bed, a, b, off, water)
        low = np.isfinite(full) & (full > bed + DRY_FT)
        m = low[a] & low[b]
        pool = connected_components(coo_matrix((np.ones(m.sum(), bool), (a[m], b[m])), shape=(len(low), len(low))), directed=False)[1]
        self.full, self.bed, self.pool = full, bed, np.where(low, np.cumsum(np.bincount(pool[low], minlength=pool.max() + 1) > 0)[pool], 0)  # which hollow each pixel lies in, from 1 on, 0: none
        self.order = np.argsort(self.pool, kind="stable")
        self.begins = np.searchsorted(self.pool[self.order], np.arange(self.pool.max() + 2))
        # the next hollow on the lowest way out from each pixel, and from each hollow
        via, own = [0] * (len(bed) + 1), [*self.pool.tolist(), 0]
        for k, last in zip(order.tolist(), before.tolist()):
            via[k] = own[last] or via[last]
        self.via, self.next = np.array(via[:-1]), np.zeros(len(self.begins), int)
        p, first = np.unique(self.pool[order], return_index=True)
        self.next[p] = self.via[order[first]]
        self.next[0] = 0
        # the crests over which the water of each hollow leaves the ground that drains through it: every pixel on them, and to which hollow it leads. The river is none of them
        mine = np.where(self.pool > 0, self.pool, self.via)
        x, y = np.r_[a, b], np.r_[b, a]
        m = (mine[x] > 0) & (mine[x] != mine[y]) & (bed[x] <= self.g[x]) & (bed[y] <= self.g[y])
        x, y = x[m], y[m]
        m = ~self.through(y, mine[x])
        x, y = x[m], y[m]
        (p, top), first = np.unique(np.stack((mine[x], np.where(self.g[x] > self.g[y], x, y))), axis=1, return_index=True)
        self.crest, self.leads, self.crests = self.g[top], mine[y[first]], np.searchsorted(p, np.arange(len(self.begins)))

    def through(self, q: np.ndarray, p) -> np.ndarray:
        """Whether the lowest way out from each of these pixels leads through the hollow p, as from the hillsides around it."""
        out, way = np.zeros(len(q), bool), self.via[q]
        while way.any():
            out |= (way == p) & (way > 0)
            way = np.where(out, 0, self.next[way])
        return out

    def starts(self, q: np.ndarray, level, deep, head, river, door, volume) -> np.ndarray:
        self.w[q], self.deep[q], self.sill[q], self.head[q], self.river[q], self.door[q], self.has[q], self.used[q] = level, deep, q, head, river, door, volume, 0.0
        return q

    def step_to(self, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(how high the water of the pixels a stands on their neighbors b; how deep it is over the shallowest place on its way then)."""
        shore = self.lake[a] & (self.g[b] >= self.g[a])
        t = np.minimum(np.minimum(self.w[a], self.g[b] + self.deep[a]), np.where(shore, np.inf, self.cap[b]))
        return t, np.minimum(self.deep[a], t - self.g[b])

    def go(self, front: np.ndarray, may: np.ndarray, passes: Callable, doors: bool = False, fill: bool = True) -> None:
        """From these pixels on over the ground where it may go. passes(i, deep): how much gets over a pixel of a ridge; doors: the water comes in at each of these pixels, so one in a hollow is a way into it; fill: the
        hollows too."""
        g, w, deep, sill, has, used, pool = self.g, self.w, self.deep, self.sill, self.has, self.used, self.pool
        into = np.column_stack((pool[front], sill[front])) if doors else np.zeros((0, 2), int)
        self.got, self.stands = np.zeros(len(self.begins)), np.full(len(self.begins), -np.inf)  # the water that each hollow has got, and its level
        for turn in range(FULL):
            rings, more, touched = _Rings(front, self.around[2], self.number, self.here), [into], [pool[front] if turn else into[:, 0]]
            while rings:
                a, b = rings.pairs()
                t, d = self.step_to(a, b)
                ok = may[b] & (d > DRY_FT) & (used[sill[a]] < has[sill[a]])
                a, b, t, d = a[ok], b[ok], t[ok], d[ok]
                ok = (t > w[b] + 0.1) | (t > w[b] - DRY_FT) & (d > 1.1 * deep[b] + 0.1)
                m = ~ok & (pool[b] > 0) & (pool[b] != pool[a]) & (self.head[sill[a]] > self.stands[pool[b]] + 0.1)  # it runs into a hollow that has water already
                more.append(np.column_stack((pool[b[m]], sill[a[m]])))
                touched.append(pool[b[m]])
                a, b, t, d = a[ok], b[ok], t[ok], d[ok]
                o = _best(b, deep[a], d, t)
                a, b, t, d = a[o], b[o], t[o], d[o]
                new = d < deep[a] - 1e-6  # a shallower place than all before it
                volume, comes = np.minimum(passes(self.river[a[new]], d[new]), has[sill[a[new]]]), t - np.maximum(w[b], g[b])
                self.head[b[new]] = w[a[new]]
                self.lake[b] = self.lake[a] & (g[b] >= g[a])
                w[b], deep[b], sill[b], self.river[b], self.door[b] = t, d, np.where(new, b, sill[a]), self.river[a], self.door[a]
                has[b[new]], used[b[new]] = volume, 0.0
                np.add.at(used, sill[b], comes * self.step**2 * (pool[b] == 0))
                m = (pool[b] > 0) & (pool[b] != pool[a])
                more.append(np.column_stack((pool[b[m]], sill[b[m]])))
                touched.append(pool[b])
                rings.add(b)
            if not fill:
                break
            into, front = np.unique(np.vstack(more), axis=0), [np.zeros(0, int)]
            for p in np.setdiff1d(np.concatenate(touched), [0]):
                front.append(self._fill(p, into[np.searchsorted(into[:, 0], p):np.searchsorted(into[:, 0], p, side="right"), 1], may, turn < FULL - 1))
            front = np.concatenate(front)
            if not len(front):
                break

    def _fill(self, p: int, ways: np.ndarray, may: np.ndarray, over: bool) -> np.ndarray:
        """Fill the hollow p with what comes in over these places. Returns the pixels around it where the water goes on."""
        g, step, q = self.g, self.step, self.order[self.begins[p]:self.begins[p + 1]]
        q = q[may[q]]
        volume, need, top = self.has[ways].sum(), float((self.full[q[0]] - g[q]).sum()) * step**2, float(self.full[q[0]])
        rim = np.zeros(0, int)
        if not len(ways) or np.isfinite(volume) and volume <= 1.02 * self.got[p]:
            return rim
        self.got[p] = volume
        i, j = self.river[ways[0]], self.door[ways[0]]
        if volume < need:
            top = _filled(g[q], volume / step**2)
        elif over:
            rim = np.setdiff1d(self.number[(self.here[q][:, None] + self.around).ravel()], np.r_[q, -1])
            c = np.s_[self.crests[p]:self.crests[p + 1]]
            top = min(_balance(self.head[ways], self.head[ways] - self.deep[ways], self.crest[c], self.stands[self.leads[c]], top), max(_filled(g[q], volume / step**2), top) if np.isfinite(volume) else np.inf)
            ok = may[rim] & (self.bed[rim] <= g[rim]) & (top > np.maximum(g[rim] + DRY_FT, self.w[rim] + 0.1)) & (top > self.stands[p] + DRY_FT)  # not into the river. More can come in later, out of another hollow
            rim = rim[ok]
            falls = ~self.through(rim, p)  # the others are hillsides, which only get wet a little higher
            share = np.where(falls, (top - g[rim]) ** 1.5, 0.0)
            left = volume - need if np.isfinite(volume) else np.inf
            self.starts(rim, top, top - g[rim], top, i, j, np.where(falls, left * share / max(share.sum(), 1e-9), left) if np.isfinite(volume) else np.inf)
        self.stands[p] = max(self.stands[p], top)
        up = q[top > np.maximum(g[q], self.w[q])]
        dry = up[~np.isfinite(self.w[up])]
        self.river[dry], self.door[dry] = i, j
        self.w[up], self.deep[up] = top, np.maximum(self.deep[up], self.deep[ways].max())
        self.lake[q] = self.lake[rim] = True
        return rim


def _with_the_river(w: np.ndarray, cap: np.ndarray, g: np.ndarray, stream: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The level behind a bank between the cross sections. w: as if the ground there held the water, which stands at one level then; cap: the river's; g: the ground; stream: the pixels in the stream; a, b: pixels beside
    each other. The deeper the flood runs over the bank right there, the more of it goes down the valley on both sides of the bank as one river. DROWNED fits the 2D floods of 55 dams best."""
    bank = np.full(len(g), np.inf)  # the top of the bank, on the lowest way from the stream beside the place
    for part in (np.floor(cap / BESIDE_FT), np.floor(cap / BESIDE_FT + 0.5)):
        ok = part[a] == part[b]
        high, order, before = lowest_ways(g, a[ok], b[ok], stream)
        to = np.arange(len(g))  # ground that rises behind a bank is no bank, but the shore
        ok = (before < len(g)) & (g[order] > high[order] - SHORE_FT)
        to[order[ok]] = before[ok]
        while (to[to] != to).any():
            to = to[to]
        bank = np.minimum(bank, high[to])
    out, q = w.copy(), np.flatnonzero(np.isfinite(w) & (w < cap))
    lower, over = cap[q] - w[q], np.maximum(cap[q] - bank[q], 0.0)
    out[q] = cap[q] - lower * np.log(DROWNED[1] / np.clip(over / lower, *DROWNED)) / np.log(DROWNED[1] / DROWNED[0])
    return out


def _run_off(off: np.ndarray, of: np.ndarray, when: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Which of the pixels at the end of the ground in sight let the water go on: where the lowest ground there lies no higher than half way. Up the valley of a creek it rises, and holds the water.
    of, when: the pixel of the river that is the nearest to each, and how many steps it is away; g: the ground."""
    far = np.zeros(of.max() + 1, int)
    np.maximum.at(far, of[off], when[off])
    part, low = when / np.maximum(far[of], 1), []
    for a in (0.8, 0.4):
        m = (part > a) & (part <= a + 0.2)
        low.append(np.full(len(far), np.inf))
        np.minimum.at(low[-1], of[m], g[m])
    return off[(low[0] <= low[1])[of[off]]]


def run_in(z: np.ndarray, level: np.ndarray, stream: np.ndarray, step: float, far_ft: float, lets: Optional[Callable] = None, flood: Optional[np.ndarray] = None) -> Wet:
    """Where a river's water gets to, between its cross sections and beside them.

    z: the ground in pixels of `step` feet, nan where the water would go on: past the end of the terrain or of the model. level: how high the river rises at each pixel between the sections, nan beside them. stream: pixels
    in the stream (numbers in the flat grid). far_ft: how far past the ends of the sections a flood is followed. lets(i, deep): the cubic feet that get over a foot of a ridge near stream[i] which lies so deep under
    the river's highest water; None: there is no end to it. flood: the cubic feet that the flood brings past each pixel of the stream, of which no more can leave."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    shape, wide = z.shape, z.shape[1] + 2
    out = Wet(np.full(shape, -np.inf, "float32"), np.zeros(shape, "float32"), np.zeros(shape, "int32"), np.full(shape, -1, "int32"))
    zz, top = (np.pad(np.asarray(q, "float32"), 1, constant_values=np.nan).ravel() for q in (z, level))  # with a rim, so that every pixel has neighbors
    around = np.array([1, -1, wide, -wide, wide + 1, wide - 1, 1 - wide, -wide - 1])
    within = ~np.isnan(top)

    # the ground that the water can get to at all
    q = np.flatnonzero(top > zz + DRY_FT)
    a, b = np.repeat(q, 8), (q[:, None] + around).ravel()
    ok = ~within[b] & (top[a] > zz[b] + DRY_FT)
    a, b = a[ok], b[ok]
    o = _best(b, top[a])
    beside, of, when, ends = _from_river(np.where(within, np.inf, zz), wide, b[o], top[a[o]], far_ft / step) if len(o) else (-np.inf, *np.zeros((2, len(zz)), int), np.zeros(0, int))
    top = np.where(within, top, beside)
    here = np.flatnonzero(top > zz + DRY_FT)  # from now on pixels have their numbers in here
    number = np.full(len(zz), -1, "int32")
    number[here] = np.arange(len(here))
    first = number[(stream // shape[1] + 1) * wide + stream % shape[1] + 1]
    on = np.flatnonzero(first >= 0)
    if not len(on):
        return out
    g, cap, within, first = zz[here].astype(float), top[here].astype(float), within[here], first[on]
    walk = _Walk(g, cap, here, number, around, step)

    # from the stream to the ends of the sections
    endless = lambda i, d: np.full(len(d), np.inf)  # noqa: E731
    walk.go(walk.starts(first, cap[first], cap[first] - g[first], cap[first], on, -1, np.inf), within, endless)
    river = np.flatnonzero(walk.w > cap - 0.1)
    off = np.zeros(len(here), bool)
    off[number[ends]] = True
    for d in around:
        off |= np.isnan(zz[here + d])
    off = np.flatnonzero(off & ~within)
    if len(off):
        off = _run_off(off, np.where(within, 0, of[here]), np.where(within, -1, when[here]), g)
    two = [(np.flatnonzero(m >= 0), m[m >= 0]) for m in (number[here + d] for d in around[[0, 2, 4, 5]])]
    one, other = (np.concatenate([q[k] for q in two]) for k in (0, 1))
    bed = g.copy()
    bed[river] = cap[river]
    walk.hollows(bed, one, other, np.r_[river, off], np.r_[cap[river], g[off]])  # what runs off gets to the river, as high as it stands there, or out of sight
    walk.go(np.flatnonzero(np.isfinite(walk.w)), within, endless)
    ok = within[one] & within[other]
    walk.w = _with_the_river(walk.w, cap, g, first, one[ok], other[ok])
    dry = ~np.isfinite(walk.w)
    walk.go(np.flatnonzero(~dry), within & dry, endless, fill=False)  # up the shores of what stands higher now

    # and out of them
    q = np.flatnonzero(within & np.isfinite(walk.w))
    a, b = np.repeat(q, 8), number[(here[q][:, None] + around).ravel()]
    ok = (b >= 0) & ~within[b]
    a, b = a[ok], b[ok]
    t, d = walk.step_to(a, b)
    a, b, t, d = a[d > DRY_FT], b[d > DRY_FT], t[d > DRY_FT], d[d > DRY_FT]
    o = _best(b, d, t)
    a, b, t, d, river, head = a[o], b[o], t[o], d[o], walk.river[a[o]], walk.w[a[o]]
    if len(b):
        passes = endless
        if lets is not None:
            ok = ~within[one] & ~within[other]
            piece = connected_components(coo_matrix((np.ones(ok.sum(), bool), (one[ok], other[ok])), shape=(len(g), len(g))), directed=False)[1][b]  # ground that hangs together takes its water from one flood
            leaves, there, part = np.bincount(piece, step * lets(river, d)), np.zeros(piece.max() + 1), np.ones(len(stream))
            if flood is not None:
                np.maximum.at(there, piece, flood[river])
                np.minimum.at(part, river, (there / np.maximum(leaves, 1e-9))[piece])
            passes = lambda i, d: step * part[i] * lets(i, d)  # noqa: E731
        door = (here[b] // wide - 1) * shape[1] + here[b] % wide - 1
        walk.go(walk.starts(b, t, d, head, river, door, passes(river, d)), ~within, passes, doors=True)

    wet = np.flatnonzero(walk.w > g + DRY_FT)
    r, c = np.divmod(here[wet], wide)
    for grid, q in ((out.level, walk.w), (out.deep, walk.deep), (out.of, walk.river), (out.door, walk.door)):
        grid[r - 1, c - 1] = q[wet]
    return out
