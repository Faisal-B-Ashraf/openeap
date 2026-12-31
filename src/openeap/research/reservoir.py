"""The reservoir's shape in the lidar: how much water stands behind the dam at every level from the lake up to the top of the dam.

The volumes on a dam's record set the size of its breach flood, and they are often far off. At 182 dams in 26 states the volume at the top of the dam was held against what the lidar shows:
six in ten are within 25% of it, one in six is more than 1.5 times too large or too small. The lidar can't see below the lake, so the volume down there stays the record's own.

A piece of ground belongs to the reservoir when the rain that falls on it runs to the lake. That alone keeps the water on its own side of the dam, of the spillway's channel and of every ridge, and
nobody has to say where these are. Two things follow from it: how large the water is at each level, and the lowest way out of the reservoir over the ground.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, Callable, NamedTuple, Optional

import numpy as np

from .. import volumes as records
from ..plain import figures
from . import low_places, place

FACT = "reservoir.shape"
URL = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer"
SQFT = 43560.0
CELL_FT, MOST_PX = 12.0, 900  # the grid is no finer than this, and no larger to a side
FIRST_PX = 300  # the first looks only find where the reservoir ends
LEAST_FT = 6000.0  # half the width of the first one
LOOKS = 4  # each twice as wide as the one before, until the whole reservoir is in it
FLAT_FT = 0.6  # ground this close to the lake's level is the lake
BEHIND_FT = 1500.0  # the lake is looked for this far above the dam
STILL = 0.1  # so much of the ground there that is lower than the dam lies level, or there is no lake to be seen
LEAST_ROOM_FT = 1.0  # a lake closer to the dam's crest than this runs over it: a low wall across a river
RUNS_OVER_FT = 2.0  # and probably so up to here: the highest of a wall's cells in the lidar stands a little over the water
DRY = 0.01  # a dam that holds back floods and no lake can have 0.1 acre-feet on record for its normal pool. At 225 of 80,063 dams it is less than this part of the volume at the top
ABOVE = (5.0, 0.1)  # the water is followed this far over the top of the dam: feet, or this share of the dam's height
STEPS = 12
BELOW = 2.7  # storage below the lake's surface grows with about this power of the depth: the middle of the same dams, from the lake's area, its depth at the dam and the volume on record
AROUND_FT, BEYOND_FT = (300.0, 1500.0), 400.0  # the second look: so much ground above and below the dam, and beyond its ends, where a spillway often goes on
SAME_FT = 150.0  # two ways out closer to each other than this are one, at the end of the dam. The wider of the two looks has seen more of it: 0.85 times the width on record in the middle of 18 such dams, both together 1.5 times
FINE_FT, OPENING_FT = 3.5, 1.0  # cells narrower than the crest of nearly every dam, and how much lower than the rest of the crest an opening in it is
# The wall of a spillway beside the dam can be narrower than the cells of the reservoir, and water leaks through it there. So the way that the water takes out of the lake is looked at again on fine cells: the ground this
# far to each side of it, up to so far from its highest place, or down to where it lies this much lower (feet, or a share of the dam's height). And so many times at most, because with the wall in its place the water finds
# the next way
CLOSE_FT, CLOSE_WAY_FT, CLOSE_FALL, CLOSE_LOOKS = 250.0, 1200.0, (10.0, 0.3), 6
FREE = 1 / 3  # where the ground has fallen by this part of the water's depth over the highest place of a way out, the water runs off freely, and a narrower place farther on holds nothing back
APART = 1.5  # a volume within the ratio CLOSE of the lidar's goes with it; one beyond this is worth a warning
# The lake stood low on the day of the flight when everything on record puts the normal pool higher than it by more than this part of the dam's height: the volume between that pool and the top of the
# dam, the lake's area, and the two volumes with the third power of the depth. Of 172 dams that is so at 11, and at one all three put it that much lower. Where one number stands for both volumes
# only the area is left. By itself it is that far off at one dam in five, but over the second of these at one in fifteen, and only one of 178 dams has it that far below the lake
LOW_DAY, LOW_BY_AREA = 0.12, 0.25
# Where no record has the lake's area, as at one dam in four, the two volumes are left. By them 24 of 263 dams have a normal pool that much higher than the lake, and at 16 of these the area on record says
# so too. What they leave for the ground below the lake tells the two kinds apart. A tub as wide as the lake and as deep as the lake is at the dam holds 2.7 times as much as such ground does in the middle.
# Where the volumes leave between these two parts of it, the area agrees at 9 of 10
LEFT_BELOW = 0.2, 0.6


class Sides(NamedTuple):
    """The ground around a lake, parted by where its water runs."""

    mine: np.ndarray  # the cells that drain to the lake
    ft: float  # the lowest pass between them and the others
    cell: tuple[int, int]  # where it is on the grid
    beyond: tuple[int, int]  # the cell on its other side
    way: Callable[..., np.ndarray]  # the cells that water takes over it, or over the rim between two other cells beside each other, from the lake to the other side: rows of row and column


def sides(z: np.ndarray, lake: np.ndarray, out: np.ndarray) -> Sides:
    """Which cells drain to the lake and which to `out`; and the lowest pass between the two.

    Water leaves a cell over the lowest pass around it. The passes between all neighbours form a tree of the lowest ones (a minimum spanning tree), and each cell belongs to the lake or to `out`,
    whichever its branch leads to."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order, connected_components, minimum_spanning_tree

    n, cell = z.size, np.arange(z.size).reshape(z.shape)
    a, b, over, fall = [], [], [], []
    for p, q in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:]), (np.s_[:-1, :-1], np.s_[1:, 1:]), (np.s_[:-1, 1:], np.s_[1:, :-1])):
        a.append(cell[p].ravel())
        b.append(cell[q].ravel())
        over.append(np.maximum(z[p], z[q]).ravel())
        fall.append(np.abs(z[p] - z[q]).ravel())
    a, b, over, fall = np.concatenate(a), np.concatenate(b), np.concatenate(over), np.concatenate(fall)
    base = float(z.min()) - 1.0  # the tree takes a weight of zero for no neighbour
    ends = np.concatenate([cell[lake], cell[out]])
    weight = np.concatenate([over - base - 1e-7 * fall, np.full(len(ends), 1e-6)])  # of ways that are as low the steepest one, as water runs
    tree = minimum_spanning_tree(coo_matrix((weight, (np.concatenate([a, ends]), np.concatenate([b, np.full(len(ends), n)]))), (n + 1, n + 1)).tocsr()).tocoo()
    ground = (tree.row != n) & (tree.col != n)
    branch = connected_components(coo_matrix((tree.data[ground], (tree.row[ground], tree.col[ground])), (n, n)), directed=False)[1]
    ours = np.zeros(branch.max() + 1, bool)
    ours[branch[cell[lake]]] = True
    mine = ours[branch]
    rim = np.flatnonzero(mine[a] != mine[b])
    k = rim[np.argmin(over[rim])]
    here, beyond = (tuple(int(v) for v in np.unravel_index(e, z.shape)) for e in (a[k], b[k]))

    def way(*pair: tuple[int, int]) -> np.ndarray:
        before = breadth_first_order(tree, n, directed=False)[1]
        one, two = (int(np.ravel_multi_index(q, z.shape)) for q in pair) if pair else (a[k], b[k])
        parts = []
        for i in (one, two) if mine[one] else (two, one):
            parts.append([])
            while i != n:
                parts[-1].append(i)
                i = before[i]
        return np.column_stack(np.unravel_index(parts[0][::-1] + parts[1], z.shape))

    return Sides(mine.reshape(z.shape), float(over[k]), here, beyond, way)


def rim_of(z: np.ndarray, mine: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The rim of the ground that drains to the lake: its level between each two cells on its two sides, and these cells, as rows of row and column."""
    rim, one, other = [], [], []
    for p, q, by in ((np.s_[:, :-1], np.s_[:, 1:], (0, 1)), (np.s_[:-1], np.s_[1:], (1, 0))):
        on = mine[p] != mine[q]
        rim.append(np.maximum(z[p], z[q])[on])
        one.append(np.column_stack(np.nonzero(on)))
        other.append(one[-1] + by)
    return np.concatenate(rim), np.concatenate(one), np.concatenate(other)


def opening_at(shape: tuple[int, int], both: list[np.ndarray], low: np.ndarray, i: int) -> tuple[np.ndarray, np.ndarray]:
    """One opening in such a rim: the part around its place i that is `low` all along. And its cells on both sides."""
    from scipy import ndimage

    cells = np.zeros(shape, bool)
    cells[tuple(both[0][low].T)] = True
    part = ndimage.label(ndimage.binary_dilation(cells, np.ones((3, 3))), np.ones((3, 3)))[0][tuple(both[0].T)]
    open_ = low & (part == part[i])
    cells[:] = False
    for ends in both:
        cells[tuple(ends[open_].T)] = True
    return open_, cells


def lets_out(z: np.ndarray, s: Sides, lake: np.ndarray, out: np.ndarray, top_ft: float, step: float, gate: Optional[np.ndarray] = None) -> float:
    """What the ground lets out of the lake with the water at the top of the dam, for a weir's coefficient of 1: the depth over the ground to the power of 1.5 times the width, at the narrowest place of every way out.
    gate: cells on both sides of the rim. Only there does water cross it.

    The rim of the lake's ground tells it only where the ground falls on both sides of it. A channel is often level for some way, and there the rim wanders along it and comes out up to twice as long as the channel is wide.
    So the ground becomes a net whose links between neighbouring cells pass so much, and the largest flow through it is what its narrowest places pass together (max-flow min-cut). The links are weighed so that a line at
    any angle cuts as many of them as it is long, within 5% (the formula of Cauchy and Crofton)."""
    from scipy import ndimage
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import maximum_flow

    deep = top_ft - s.ft
    if deep <= 0.1:
        return 0.0
    side = np.zeros(z.shape, np.int8)
    for n, seeds, half in ((1, lake, s.mine), (2, out, ~s.mine)):
        parts, _ = ndimage.label(seeds | half & (z < s.ft - FREE * deep), np.ones((3, 3)))
        with_seeds = np.zeros(parts.max() + 1, bool)
        with_seeds[parts[seeds]] = True
        side[with_seeds[parts] & (parts > 0)] = n
    between = (side == 0) & (z < top_ft)
    n = int(between.sum())
    node = np.where(side == 1, n, np.where(side == 2, n + 1, -1))
    node[between] = np.arange(n)
    a, b, passes = [], [], []
    for p, q, share in ((np.s_[:, :-1], np.s_[:, 1:], 1.0), (np.s_[:-1], np.s_[1:], 1.0), (np.s_[:-1, :-1], np.s_[1:, 1:], 0.5**0.5), (np.s_[:-1, 1:], np.s_[1:, :-1], 0.5**0.5)):
        over = np.maximum(z[p], z[q])
        on = (node[p] >= 0) & (node[q] >= 0) & (node[p] != node[q]) & (over < top_ft)
        if gate is not None:
            on &= (s.mine[p] == s.mine[q]) | gate[p] | gate[q]
        a.append(node[p][on])
        b.append(node[q][on])
        passes.append(share * ((top_ft - over[on]) / deep) ** 1.5)
    a, b, passes = np.concatenate(a), np.concatenate(b), np.concatenate(passes)
    net = coo_matrix((np.concatenate([passes, passes]), (np.concatenate([a, b]), np.concatenate([b, a]))), (n + 2, n + 2)).tocsr()
    net.data = np.minimum(np.round(1000 * net.data), 1e8).astype(np.int32)  # it takes whole numbers
    return maximum_flow(net, n, n + 1).flow_value / 1000 * deep**1.5 * step * math.pi / 8


def weir(out: float, low_ft: float, top_ft: float) -> float:
    """The length of a level weir at the lowest way out that lets out as much with the water at the top of the dam."""
    return out / (top_ft - low_ft) ** 1.5 if top_ft - low_ft > 0.1 else 0.0


class _Around:
    """The ground around a dam. line: its crest on the map, from the left end to the right one, looking downstream."""

    def __init__(self, gr, line: np.ndarray):
        ny, nx = gr.z.shape
        self.gr, self.x, self.y = gr, gr.x0 + (np.arange(nx) + 0.5) * gr.step, gr.y1 - (np.arange(ny) + 0.5) * gr.step
        self.s, self.up, self.length = place.beside(line, self.x[None, :], self.y[:, None])  # feet to the left of the dam's middle, and above its crest
        self.beside = np.abs(self.s) < self.length / 2
        self.z = np.where(np.isnan(gr.z), 1e5, gr.z).astype(float)

    def lake(self, crest_ft: float, water_ft: Optional[float], height_ft: float) -> Optional[tuple[float, np.ndarray, np.ndarray]]:
        """The water's level and its cells above the dam. Where the lidar shows no water, those of the lowest ground behind the dam. And all cells of that level that they touch: where the lake runs off through the dam,
        the ground below it can lie as high. None where nothing stands behind the dam."""
        from scipy import ndimage

        z, behind = self.z, self.beside & (self.up > max(self.gr.step, 0.5 * height_ft)) & (self.up < BEHIND_FT)
        if not (behind & (z < crest_ft)).any():
            return None
        seen = water_ft is not None
        water = float(water_ft) if seen else float(np.percentile(z[behind & (z < crest_ft)], 1))
        if seen and np.count_nonzero(behind & (np.abs(z - water) <= FLAT_FT)) <= np.count_nonzero(behind & (z < water - FLAT_FT)):
            still = self.still(behind & (z < crest_ft))  # these cells come from another survey, and the lake stood higher or lower on the day of that flight
            water = still if math.isfinite(still) else water
        level = np.abs(z - water) <= FLAT_FT if seen else z <= water + FLAT_FT
        if water >= crest_ft or not (level & behind).any():
            return None
        found = []
        for cells in (level & ~(self.beside & (self.up <= 0)), level):
            parts, _ = ndimage.label(cells)
            here = np.bincount(parts[cells & behind])
            here[0] = 0
            found.append(parts == here.argmax())
        return water, *found

    def still(self, among: np.ndarray) -> float:
        """The level of still water among these cells: the one that the most of them have, NaN where only few have the same."""
        z = np.sort(self.z[among])
        n = np.searchsorted(z, z + FLAT_FT / 2, side="right") - np.arange(len(z))
        i = int(n.argmax())
        return float(np.median(z[i:i + n[i]])) if n[i] >= STILL * len(z) else math.nan

    def below(self, crest_ft: float, water: float, height_ft: float) -> np.ndarray:
        """The valley's floor below the dam."""
        return self.beside & (self.up < -max(60.0, 1.5 * height_ft)) & (self.up > -1200.0) & (self.z < max(water, crest_ft - 0.5 * height_ft))

    def outside(self, crest_ft: float, water: float, height_ft: float, as_high: np.ndarray) -> np.ndarray:
        """Where water is out of the reservoir for good: on the valley's floor below the dam and at the edges of the ground. as_high: what `lake` gives last."""
        out = self.below(crest_ft, water, height_ft)
        out[[0, -1]] = True
        out[:, [0, -1]] = True
        return out & ~as_high

    def dammed(self, crest_ft: float, wide_ft: float) -> np.ndarray:
        """The ground with the dam closed up to its top along its line, so far to each side of it: it holds the water also where the cells are wider than its crest."""
        return np.where(self.beside & (np.abs(self.up) < wide_ft), np.maximum(self.z, crest_ft), self.z)

    def at(self, cell: tuple[int, int]) -> tuple[float, float]:
        return float(self.x[cell[1]]), float(self.y[cell[0]])


def _told(line: np.ndarray, ft: float, at: tuple[float, float], weir_ft: float) -> dict:
    """A way out of the reservoir at this place on the map."""
    along, up, _ = place.beside(line, *(np.array([v]) for v in at))
    return {"ft": round(ft, 1), "xy": list(at), "along_ft": round(float(along[0])), "up_ft": round(float(up[0])), "weir_ft": round(float(weir_ft), 1)}


def over(gr, line: np.ndarray, crest_ft: float, water_ft: Optional[float], height_ft: float) -> Optional[dict]:
    """The way out of the reservoir through an opening in the dam's own crest, such as a spillway between its two ends, on a fine grid around the dam. `measure` can't see it, because it closes the line between the
    ends up to the top of the dam. None where the crest has no place that is clearly lower than the rest of it, or where the lidar doesn't show the dam: a thin wall."""
    at = _Around(gr, line)
    got = at.lake(crest_ft, water_ft, height_ft)
    if got is None:
        return None
    water, lake, as_high = got
    out = at.below(crest_ft, water, height_ft) & ~as_high
    if not out.any():
        return None
    s = sides(at.z, lake, out)
    rim, *both = rim_of(at.z, s.mine)  # it is the crest of the dam, however it bends
    on = at.beside[tuple(both[0].T)]
    if not on.any():
        return None
    k = np.floor(at.s[tuple(both[0][on].T)] / (2 * gr.step)).astype(int)
    k -= k.min()
    lowest = np.full(k.max() + 1, np.inf)
    np.minimum.at(lowest, k, rim[on])
    usual, i = float(np.median(lowest[np.isfinite(lowest)])), int(np.where(on, rim, np.inf).argmin())  # beyond the ends the water can find another place as low: `measure` sees that one
    if rim[i] > usual - OPENING_FT:
        return None
    low = rim < usual - OPENING_FT / 2
    open_, gate = opening_at(at.z.shape, both, low, i)  # also where it goes on past the end of the dam
    if rim[open_].min() <= water + FLAT_FT:  # the lake itself runs off there, and beyond the end `lake` can't tell it from ground below the dam that is as high
        open_, gate = opening_at(at.z.shape, both, low & on, i)
    i = int(np.where(open_, rim, np.inf).argmin())
    ft = float(rim[i])
    return {**_told(line, ft, at.at(both[0][i]), weir(lets_out(at.z, s._replace(ft=ft), lake, out, crest_ft, gr.step, gate), ft, crest_ft)), "crest_ft": round(usual, 1)}


class Close(NamedTuple):
    """A way out of the reservoir on finer cells."""

    ft: float  # its highest place
    at: tuple[float, float]
    rim: np.ndarray  # the rim of the ground that drains to the lake there: rows of x, y and its level
    through: float  # what it lets out
    seen: tuple[slice, slice]  # the part of the wider grid that they show


def closely(wide: _Around, s: Sides, lake: np.ndarray, water: float, line: np.ndarray, crest_ft: float, height_ft: float, closer) -> Optional[Close]:
    """The lowest way out of the reservoir, looked at again on finer cells. The wall that holds the water there can stand anywhere along the way, also far below its highest place on the wider cells. closer: gives the ground
    in a box on the map. None where the finer cells don't show the two ends of the way apart."""
    from scipy import ndimage

    r, c = s.way().T
    x, y, z = wide.x[c], wide.y[r], wide.z[r, c]
    k = int(s.mine[r, c].sum())  # the first cell on the other side
    far = np.hypot(x - x[k], y - y[k]) > CLOSE_WAY_FT
    first = int(np.flatnonzero(far[:k]).max(initial=-1)) + 1
    last = k + int(np.flatnonzero(np.append(far[k:] | (z[k:] < s.ft - max(CLOSE_FALL[0], CLOSE_FALL[1] * height_ft)), True))[0]) + 2
    last = min(last, len(r) - 1)
    on = slice(first, last + 1)
    gr = closer((x[on].min() - CLOSE_FT, y[on].min() - CLOSE_FT, x[on].max() + CLOSE_FT, y[on].max() + CLOSE_FT))
    near = _Around(gr, line)
    ground = near.dammed(crest_ft, 0.8 * wide.gr.step)
    rows, cols = np.clip(((wide.gr.y1 - near.y) / wide.gr.step).astype(int), 0, lake.shape[0] - 1), np.clip(((near.x - wide.gr.x0) / wide.gr.step).astype(int), 0, lake.shape[1] - 1)
    cell = lambda i: ((rows == r[i])[:, None] & (cols == c[i])[None, :]) & (ground <= z[i] + 0.3)  # noqa: E731  # the lower part of a cell of the way
    ours = ndimage.binary_erosion(lake, np.ones((3, 3)))[np.ix_(rows, cols)] & (ground <= water + FLAT_FT)  # not at its shore: a wall can stand there
    if first > 0 or not ours.any():
        ours |= cell(first)
    theirs = cell(last)
    if not ours.any() or not theirs.any() or (ours & theirs).any():
        return None
    got = sides(ground, ours, theirs)
    rim, cells, _ = rim_of(ground, got.mine)
    off = np.hypot(near.x[None, :] - near.x[got.cell[1]], near.y[:, None] - near.y[got.cell[0]])
    for ends, half in ((ours, got.mine), (theirs, ~got.mine)):
        if ground[ends].min() >= got.ft - FREE * (crest_ft - got.ft):  # a saddle that is level beyond the end of this look: water comes and goes there over all its width, and not through one cell
            ends |= half & (ground < crest_ft) & (off >= off[ends].min())
    return Close(got.ft, near.at(got.cell), np.column_stack([near.x[cells[:, 1]], near.y[cells[:, 0]], rim]), lets_out(ground, got, ours, theirs, crest_ft, gr.step),
                 (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1)))


def closed(gr, z: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """The ground on the wider grid with such a rim in it: no cell that it runs through is lower than its lowest place there."""
    least = np.full(z.shape, np.inf)
    for dx, dy in ((0, 0), (0.5, 0), (-0.5, 0), (0, 0.5), (0, -0.5)):  # and none that it only touches: else water slips through between two cells that meet at a corner
        r, c = ((gr.y1 - rows[:, 1]) / gr.step + dy).astype(int), ((rows[:, 0] - gr.x0) / gr.step + dx).astype(int)
        on = (r >= 0) & (r < z.shape[0]) & (c >= 0) & (c < z.shape[1])
        np.minimum.at(least, (r[on], c[on]), rows[on, 2])
    return np.where(np.isfinite(least), np.maximum(z, least), z)


def measure(gr, line: np.ndarray, crest_ft: float, water_ft: Optional[float], height_ft: float, closer=None) -> Optional[dict]:
    """The reservoir on a grid of the ground. line: the dam's crest on the map, from the left end to the right one, looking downstream. closer: gives the ground in a box on finer cells. None where no water and no ground
    stands behind the dam."""
    from scipy import ndimage

    at = _Around(gr, line)
    at.z = z = at.dammed(crest_ft, 0.8 * gr.step)
    seen, got = water_ft is not None, at.lake(crest_ft, water_ft, height_ft)
    if got is None:
        return None
    water, lake, as_high = got
    out = at.outside(crest_ft, water, height_ft, as_high)
    s = sides(z, lake, out)
    pass_ft, pass_at, shown = s.ft, at.at(s.cell), None
    for _ in range(CLOSE_LOOKS if closer is not None else 0):
        near = closely(at, s, lake, water, line, crest_ft, height_ft, closer) if s.ft < crest_ft - 0.5 else None
        if near is None:
            break
        was = s.ft, s.cell
        at.z = z = closed(gr, z, near.rim)
        s = sides(z, lake, out)
        if s.ft > near.ft - 0.05 or (s.ft, s.cell) == was:
            pass_ft, pass_at, shown = near.ft, near.at, near
            break
        pass_ft, pass_at = s.ft, at.at(s.cell)  # the wall goes on beyond the closer look, or the water finds another way
    mine, rest = s.mine, z.copy()
    rim, *both = rim_of(z, mine)
    low, off = rim < crest_ft, np.abs(both[0] - s.cell).max(1)
    gate = opening_at(z.shape, both, low, int(np.where(low, off, off.max() + 1).argmin()))[1]  # a low place elsewhere around the reservoir is no part of this one
    gate[s.cell] = gate[s.beyond] = True
    others = low_places.around(at, s, lake, out, water, line, crest_ft, height_ft, closer, pass_at, gate) if closer is not None else []
    if shown is not None:
        rest[shown.seen] = 1e5  # what the finer cells show counts by them, and the wider ones have what goes on beyond
    through = lets_out(rest, s._replace(ft=pass_ft), lake, out, crest_ft, gr.step, gate) + (shown.through if shown is not None else 0.0)
    full = mine & (z <= crest_ft)
    whole = not (full[[1, -2]].any() or full[:, [1, -2]].any())
    ground = np.sort(np.maximum(z[mine & (z <= crest_ft + max(ABOVE[0], ABOVE[1] * height_ft))], water))
    sums, acre = np.concatenate([[0.0], np.cumsum(ground)]), gr.step ** 2 / SQFT
    levels = [*np.linspace(water, crest_ft, STEPS + 1), *(crest_ft + np.array([0.5, 1.0]) * max(ABOVE[0], ABOVE[1] * height_ft))]
    rows = []
    for v in levels:
        n = int(np.searchsorted(ground, max(v, water + FLAT_FT), side="right"))
        under = int(np.searchsorted(ground, v, side="right"))
        rows.append([round(float(v), 2), round(float(n * acre), 2), round(float((under * v - sums[under]) * acre), 1)])
    joined, _ = ndimage.label(full, np.ones((3, 3)))
    n = np.bincount(joined[lake])
    n[0] = 0
    r1, c1 = np.nonzero(mine & (z <= levels[-1]))
    return {"water_ft": round(water, 1), "lake": bool(seen or rows[0][1] > 0.05 * rows[STEPS][1]), "crest_ft": round(float(crest_ft), 1), "rows": rows, "whole": whole, "cell_ft": round(float(gr.step), 1),
            "box": [float(v) for v in (gr.x0 + c1.min() * gr.step, gr.y1 - (r1.max() + 1) * gr.step, gr.x0 + (c1.max() + 1) * gr.step, gr.y1 - r1.min() * gr.step)],
            "apart": round(1 - float((joined == n.argmax()).sum()) / max(int(full.sum()), 1), 3),
            "way_out": {**_told(line, pass_ft, pass_at, weir(through, pass_ft, float(crest_ft))), "end": at.at(tuple(s.way()[-1]))}, "others": others}


def opening(http, epsg: int, line: np.ndarray, crest_ft: float, water_ft: Optional[float], height_ft: float) -> Optional[dict]:
    """`over`, on the ground around the dam."""
    from shapely.geometry import box

    from ..hec import ground as G

    low, high, length = line.min(0), line.max(0), float(np.hypot(*(line[0] - line[-1])))
    along = np.abs(line[0] - line[-1]) / length
    room = along * BEYOND_FT + along[::-1] * min(max(AROUND_FT[0], 1.5 * height_ft + 100.0, length / 2), AROUND_FT[1])  # as wide as the dam may bend
    step = max(FINE_FT, float((high - low + 2 * room).max()) / MOST_PX)
    return over(G.fetch(box(*(low - room), *(high + room)), epsg, step, http), line, crest_ft, water_ft, height_ft)


def together(a: dict, b: dict, top_ft: float) -> dict:
    """The lower one of the way out beyond the dam's ends and the opening between them. At the end of the dam both can be the same opening, of which each look has seen a part or all. Then it is as wide as the one that
    lets out more with the water at the top of the dam."""
    low, high = sorted((a, b), key=lambda w: w["ft"])
    deep = top_ft - low["ft"]
    if deep < 0.1 or math.hypot(a["along_ft"] - b["along_ft"], a["up_ft"] - b["up_ft"]) > SAME_FT:
        return low
    return {**low, "weir_ft": round(max(low["weir_ft"], high["weir_ft"] * (max(top_ft - high["ft"], 0.0) / deep) ** 1.5), 1)}


def look(http, seen: dict, height_ft: float, acres: float = 0.0, state: Optional[str] = None) -> Optional[dict]:
    """The reservoir behind the dam that the lidar shows (the fact `dam.line`). None when it doesn't end within the widest look, or nothing stands behind the dam."""
    from pyproj import Transformer
    from shapely.geometry import box

    from ..hec import ground as G

    epsg, _ = G.projection(*seen["middle"], state)
    to, back = Transformer.from_crs(4326, epsg, always_xy=True), Transformer.from_crs(epsg, 4326, always_xy=True)
    line = np.array([to.transform(*q) for q in place.crest(seen)])
    along = (line[0] - line[-1]) / np.hypot(*(line[0] - line[-1]))
    down = np.array([along[1], -along[0]])
    crest, water = float(seen["crest_ft"]), seen.get("water_ft")
    reach = max(LEAST_FT, 3.5 * math.sqrt(max(acres, 0.0) * SQFT))
    for _ in range(LOOKS):
        x, y = (line[0] + line[-1]) / 2 - 0.7 * reach * down
        got = measure(G.fetch(box(x - reach, y - reach, x + reach, y + reach), epsg, 2 * reach / FIRST_PX, http), line, crest, water, height_ft)
        if got is None or got["whole"]:
            break
        reach *= 2
    if got is None or not got["whole"]:
        return None
    ends = np.vstack([np.reshape(got["box"], (2, 2)), line, (line if len(line) > 2 else line.mean(0)) + max(600.0, 4 * height_ft) * down])
    room = max(300.0, 5 * got["cell_ft"])
    for _ in range(LOOKS):
        (x0, y0), (x1, y1) = ends.min(0), ends.max(0)
        near = measure(G.fetch(box(x0 - room, y0 - room, x1 + room, y1 + room), epsg, max(CELL_FT, (max(x1 - x0, y1 - y0) + 2 * room) / MOST_PX), http), line, crest, water, height_ft,
                       lambda b: G.fetch(box(*b), epsg, max(FINE_FT, max(b[2] - b[0], b[3] - b[1]) / MOST_PX), http))
        if near is None:
            break
        more = np.reshape(near["box"], (2, 2))
        if near["whole"]:
            got, more = near, low_places.beyond(near, line, crest, water, height_ft, lambda b, cell_ft: G.fetch(box(*b), epsg, cell_ft, http))
            if more is None:
                break
        else:
            room *= 2
        ends = np.vstack([ends, more])  # an arm of it that these cells show and the wide ones did not. Once more, with all of it
    here, beside = opening(http, epsg, line, crest, water, height_ft), got["way_out"]
    if here is not None:
        got["way_out"] = together(beside, here, crest)
        if got["way_out"]["xy"] != beside["xy"] and "back" in beside:  # the crest itself is lower. The other one lets water out all the same
            got["others"] = [beside, *got["others"]]
    got["others"].sort(key=lambda w: w["ft"])
    del got["whole"], got["box"]
    for w in (got["way_out"], *got["others"]):
        w.pop("end", None)
        w["at"] = [round(float(v), 6) for v in back.transform(*w.pop("xy"))]
        if w.get("meets"):
            w["meets"] = [round(float(v), 6) for v in back.transform(*w["meets"])]
    return got


def said(v: dict) -> str:
    """The fact in words."""
    lake, top, w = v["rows"][0], v["rows"][STEPS], v["way_out"]
    return (f"{top[2]:,.0f} acre-feet between {'the lake' if v['lake'] else 'the lowest ground behind the dam'} at {lake[0]:,.1f} ft and the top of the dam at {top[0]:,.1f} ft NAVD88; "
            f"{figures(lake[1])} acres at the lower level, {figures(top[1])} at the upper; the lowest way out over the ground at {w['ft']:,.1f} ft"
            + (f", as wide as a weir of {w['weir_ft']:,.0f} ft" if w["ft"] < top[0] - 0.5 and w.get("weir_ft") else ""))


def table(v: dict, bed_ft: float, crest_ft: float, offset_ft: Optional[float] = None, normal_acft: float = 0.0, pool_ft: Optional[float] = None) -> Optional[tuple[list[list[float]], str]]:
    """Storage by level on the project's datum, and in words where the part below the lake comes from. None where the lidar's lake doesn't stand between the streambed and the top of the dam."""
    off = float(offset_ft) if offset_ft is not None else v["crest_ft"] - crest_ft
    level, acres, room = (np.array([r[k] for r in v["rows"]], float) for k in range(3))
    level = level - off
    lake, deep = float(level[0]), float(level[0]) - bed_ft
    if lake >= crest_ft or room[-1] <= 0:
        return None
    pool = None  # a normal pool below the lake of that day: the curve has to meet the volume on record there
    most = acres[0] * max(deep, 0.0)  # a tub with upright walls
    if most <= 0:
        under, says = 0.0, "the lidar shows the ground down to the streambed"
    elif normal_acft > 0:
        at = lake if pool_ft is None else float(pool_ft)
        under = normal_acft - float(np.interp(at, level, room)) if at >= lake else normal_acft + acres[0] * (lake - at)
        says = f"the {normal_acft:,.0f} acre-feet on record for normal pool"
        if under <= 0:
            under = most / BELOW
            says = (f"the {normal_acft:,.0f} acre-feet on record for normal pool are less than what the lidar shows between the lake and that pool, so the {under:,.0f} acre-feet below the lake are taken from its "
                    f"{figures(acres[0])} acres and its {deep:.0f} ft of depth at the dam")
        elif under > most:
            under = most
            says = f"of the {normal_acft:,.0f} acre-feet on record for normal pool only {most:,.0f} fit below the lake: it has {figures(acres[0])} acres and is {deep:.0f} ft deep at the dam"
        elif bed_ft < at < lake - 0.05:  # a project's levels are given to a tenth of a foot: closer than that they are the same one, and nothing can be told from the difference
            pool = at
    else:
        under = most / BELOW
        says = f"no volume on record for normal pool, so the {under:,.0f} acre-feet below the lake are taken from its {figures(acres[0])} acres and its {deep:.0f} ft of depth at the dam"
    rows = [(bed_ft, 0.0)]
    if under > 0:
        power = min(most / under, 8.0) if pool is None else math.log(normal_acft / under) / math.log((pool - bed_ft) / deep)  # so that the curve reaches the lake's own area at the lake
        at_level = {bed_ft + f * deep for f in (0.25, 0.5, 0.75)} | ({pool} if pool is not None else set())
        rows += [(h, under * ((h - bed_ft) / deep) ** power) for h in sorted(at_level)]
    rows += [(float(h), under + float(r)) for h, r in zip(level, room) if h > bed_ft + 0.1]
    out: list[list[float]] = []
    for h, q in rows:
        h, q = round(float(h), 2), round(float(q), 1)  # to a hundredth of a foot: the lake's area is read back from this table, and at a small dam its rows stand a few tenths apart
        if not out or h > out[-1][0] and q > out[-1][1]:
            out.append([h, q])
    return (out, says) if len(out) > 3 else None


def source(fact, below: str) -> str:
    """Where such a table comes from, for the project's list of sources. below: what `table` says about the part below the lake."""
    return f"{fact.source} above the lake; below the lake: {below}"


def words(rows) -> str:
    """A table in a few words."""
    return f"{len(rows)} levels, up to {rows[-1][1]:,.0f} acre-feet at {rows[-1][0]:,.1f} ft"


def of(ev, dam, offset_ft: Optional[float]) -> Optional[tuple[list[list[float]], str]]:
    """The table for a project from its research. dam: anything with the project's dam fields."""
    v, top, pool = ev.first(FACT) if ev is not None else None, top_of_dam(dam), getattr(dam, "normal_pool_elev_ft", None)
    if v is None or top is None:
        return None
    if pool is None and (low := low_day(ev, dam)):
        pool = _crest_below(dam, low[0]) or low[0]  # the volume on record for normal pool stands where the calculation puts that pool
    return table(v, float(getattr(dam, "streambed_elev_ft", None) or 0.0), top, offset_ft, float(getattr(dam, "normal_storage_acft", None) or 0.0), pool)


def _crest_below(dam, level: float) -> Optional[float]:
    """The crest of the project's lowest open spillway where it lies below this level: it holds no water back above it. One that OpenEAP itself has put at the pool or above it has no say in that."""
    from ..intake import AT_POOL, AT_USUAL, where
    from ..volumes import open_crest

    low = open_crest(SimpleNamespace(outlets=[o for o in getattr(dam, "outlets", None) or () if where(o) not in (AT_POOL, AT_USUAL)]))
    return low if float(getattr(dam, "streambed_elev_ft", None) or 0.0) < low < level - 0.05 else None


def for_floods(ev) -> bool:
    """Whether the inventory names flood control among the dam's purposes."""
    return "Flood" in str((ev.first("nid.purposes") if ev is not None else None) or "")


def low_day(ev, dam) -> Optional[tuple[float, str]]:
    """Where the normal pool stands when the lake stood lower on the day of the lidar's flight, by what the dam's record says of that pool and by the ground above the lake, and how it was told. None where
    nothing, or not everything, on record speaks for it."""
    from ..volumes import SAME, by_volumes

    v, top = ev.first(FACT) if ev is not None else None, top_of_dam(dam)
    if v is None or top is None or not v.get("lake"):
        return None
    normal, most = (float(getattr(dam, k, None) or 0.0) for k in ("normal_storage_acft", "max_storage_acft"))
    level, area, room = np.array(v["rows"], float).T
    level = level - (v["crest_ft"] - top)
    lake, full, bed = float(level[0]), float(np.interp(top, level, room)), float(getattr(dam, "streambed_elev_ft", None) or 0.0)
    wide, two = area_on_record(ev, dam), most > SAME * normal > 0
    if not two and (not wide or for_floods(ev)):
        return None  # a flood control dam's one volume, and the area with it, are those of the full reservoir, which is kept low on purpose
    at = [min(float(np.interp(wide, np.maximum.accumulate(area), level)), top)] if wide else []
    if two:
        at += [float(np.interp(full - (most - normal), room, level)), by_volumes(dam)]
    if min(at) - lake <= (LOW_DAY if two else LOW_BY_AREA) * (top - bed):
        return None
    pool = float(np.median(at))
    if not wide and not LEFT_BELOW[0] < (normal - float(np.interp(pool, level, room))) / (area[0] * max(lake - bed, 0.1)) < LEFT_BELOW[1]:
        return None
    what = [f"{figures(wide, 4)} acres at normal pool"] if wide else []
    if two:
        what.append(f"{most - normal:,.0f} acre-feet between {'that' if wide else 'the normal'} pool and the top of the dam")
    seen = ev.first("reservoir.water_surface_project_datum_ft")  # the level that the setup offers, a few tenths beside the one of the whole lake
    return pool, (f"The lidar shows the lake at {lake if seen is None else seen:,.1f} ft with {figures(area[0])} acres. The record gives it {', and '.join(what)}. {'Both fit' if len(what) > 1 else 'That fits'} a level well "
                  "above that lake, so the reservoir probably stood low on the day of the flight.")


def area_on_record(ev, dam) -> float:
    """The lake's area at normal pool as a record or somebody has given it, or 0. Where nobody has, a project holds what the lidar shows, on the day of the flight or at the level of the normal pool, and
    that tells nothing about this level."""
    given, v = float(getattr(dam, "surface_area_acres", None) or 0.0), ev.first(FACT)
    own = [v["rows"][0][1], acres(ev, dam, None)] if v and v.get("lake") and ev.first("dam.surface_area_acres") is None else []
    return 0.0 if any(x and abs(given / x - 1) < 0.01 for x in own) else given


def pool(ev, dam) -> Optional[tuple[float, str]]:
    """The level of the water on the lidar's flight day, on the project's datum, and what speaks against it as the normal pool ("" where nothing does)."""
    from ..volumes import too_low

    level, top = ev.first("reservoir.water_surface_project_datum_ft") if ev is not None else None, top_of_dam(dam)
    if level is None or top is None:
        return None
    why, low, bed = _too_high(ev, dam, level, top), low_day(ev, dam), float(getattr(dam, "streambed_elev_ft", None) or 0.0)
    if not why and low:
        why = low[1]
    elif not why and ev.first(FACT) is None:  # else the lidar's own volumes are the project's
        q = too_low(bed, top - bed, level - bed, *(float(getattr(dam, k, None) or 0.0) for k in ("normal_storage_acft", "max_storage_acft", "surface_area_acres")))
        why = f"{q.says} So the reservoir probably stood low on the day of the flight." if q else ""
    return level, why


def doubt(ev, dam) -> str:
    """What speaks against the lidar's level as the normal pool, and which level the record points to. "" where nothing does."""
    why = (pool(ev, dam) or (0.0, ""))[1]
    return f"{why} By the dam's record the normal pool stands at about {by_record(ev, dam):,.1f} ft{', the crest of its lowest spillway without gates' if by_crest(ev, dam) else ''}." if why else ""


def by_crest(ev, dam) -> bool:
    """Whether a spillway of the project puts the level by the record lower than the volumes would."""
    from ..volumes import by_volumes

    return _crest_below(dam, (low_day(ev, dam) or (by_volumes(dam),))[0]) is not None


def lower_way(ev, dam, offset_ft: Optional[float] = None) -> Optional[tuple[Any, str]]:
    """The lowest way out of the reservoir in the lidar (spillway.Way) where the lake stood low and the way out lies clearly below the normal pool that the record points to, or right at that lake, and in words what
    that means. None where the record names gates, which hold a lake above the sill.

    Either level can be the wrong one. The largest volume on record is often the one at the highest flood and not the one at the top of the dam, and that puts the normal pool too high: at Smith and Morehouse Dam in
    Utah (UT00280) at 83 ft, 9 ft above a spillway without gates. But the lidar doesn't show what stands on a sill: at Springton Dam in Pennsylvania (PA00348) the sill was lowered, and fusegates hold the lake at
    its old level."""
    from ..spillway import way
    from ..volumes import GATED, gated

    kind = str((ev.first("nid.spillway_type") if ev is not None else None) or "")
    if GATED.search(kind) or any(gated(o) for o in getattr(dam, "outlets", None) or ()) or not low_day(ev, dam):
        return None
    w, top, bed = way(ev, dam, offset_ft, that_day=True), top_of_dam(dam), float(getattr(dam, "streambed_elev_ft", None) or 0.0)
    if w is None or by_record(ev, dam) - w.crest_ft <= max(1.0, 0.02 * (top - bed)):
        return None
    says = ("The lidar also shows a place where the lake itself runs off, so it can't stand higher than on that day" if w.lake else
            f"The lidar also shows a way out of the reservoir over the ground at {w.crest_ft:,.1f} ft. The lake can't stand higher than that")
    return w, f"{says}, unless gates or boards hold the water back there{', and the inventory lists the spillway as one without gates' if kind == 'Uncontrolled' else ''}.{w.doubt}"


def by_record(ev, dam) -> float:
    """Where the calculation puts the normal pool as long as nobody has given its level: with the lidar's volumes if the project has no storage table yet."""
    from ..volumes import normal_pool

    d = SimpleNamespace(**{k: getattr(dam, k, None) for k in ("height_ft", "crest_elev_ft", "streambed_elev_ft", "normal_storage_acft", "max_storage_acft", "stage_storage", "outlets")},
                        surface_area_acres=area_on_record(ev, dam) or None, normal_pool_elev_ft=None)
    if not d.stage_storage:
        d.stage_storage = (of(ev, d, None) or (None,))[0]
    return normal_pool(d)


def _too_high(ev, dam, level: float, top: float) -> str:
    """What speaks against the lidar's level where it stands higher than the volumes on record allow, or "".

    It counts down from the crest that the lidar shows. Where no line of a dam is clear, a bank beside the dam can pass for its crest, and where the lake stands as high as the crest that is the wall which
    the river runs over, with the rest of the dam higher than it. At 233 dams with a clear line the lidar's level and the one that the volumes on record point to are 6% of the dam's height apart in the
    middle, and at one in eight more than 15%. At 48 without a line that is 10%, and four in ten. So there the volumes are believed where the two can't both be true."""
    from ..volumes import MOST, by_volumes, power

    bed, (normal, most) = float(getattr(dam, "streambed_elev_ft", None) or 0.0), (float(getattr(dam, k, None) or 0.0) for k in ("normal_storage_acft", "max_storage_acft"))
    seen, over = _line(ev, dam), top - level < RUNS_OVER_FT
    if seen and seen.get("water_ft") is not None and not over or not power(level - bed, top - bed, normal, most) > MOST or level - by_volumes(dam) <= max(1.5, 0.04 * (top - bed)):
        return ""
    why = ("the lake stands as high as the crest that it shows, so that is probably a wall which the river runs over, and the top of the dam is higher" if over
           else "it shows no lake along the dam" if seen else "it shows no clear line of the dam to count from")
    return (f"The lidar shows the water at {level:,.1f} ft, {top - level:,.1f} ft below the top of the dam. That can't go together with the volumes on record: {most - normal:,.0f} of the {most:,.0f} acre-feet would have to stand "
            f"above it. And {why}.")


def _line(ev, dam) -> Optional[dict]:
    """The line of the dam in the lidar, where it can be counted on."""
    from . import place as PL

    lon, lat, high = (getattr(dam, k, None) for k in ("longitude", "latitude", "height_ft"))
    return PL.dam_at(ev, float(lon), float(lat), float(high or 0.0), ev.first("dam.crest_elev_navd88_ft")) if lon is not None and lat is not None else None


def tie(ev, dam) -> Optional[tuple[float, str]]:
    """NAVD88 less the project's levels, and in words what gives it: "" where that is the crest of the dam in the lidar.

    Where the river runs over all that the lidar shows of the dam, the top of the dam is higher than that wall, and where no line of a dam is clear and the volumes contradict it, the crest may be a bank
    beside the dam. There the lake ties the two together: it stands at the normal pool, and the streambed no higher than the lowest ground right below the dam. At 195 dams whose crest is plain to see the
    two ways are 6% of the dam's height apart in the middle, and at one in seven more than 15%."""
    from ..volumes import normal_pool

    if ev is None:
        return None
    off, top, seen, level = ev.first("project.datum_offset_ft"), top_of_dam(dam), _line(ev, dam), ev.first("reservoir.water_surface_project_datum_ft")
    doubt = level is not None and top is not None and bool(_too_high(ev, dam, level, top))
    if off is not None and (not doubt or seen and top - level >= RUNS_OVER_FT):
        return float(off), ""
    over = off is not None and top - level < RUNS_OVER_FT or off is None and bool(seen) and seen.get("water_ft") is not None and seen["crest_ft"] - seen["water_ft"] < RUNS_OVER_FT
    lake = ev.first("reservoir.water_surface_navd88_ft") if off is not None else seen["water_ft"] if over else None
    if top is None or lake is None:
        return (float(off), "") if off is not None else None
    bed, given = float(getattr(dam, "streambed_elev_ft", None) or 0.0), getattr(dam, "normal_pool_elev_ft", None)
    level = float(given) if given is not None else normal_pool(dam)
    foot = min((x for x in (ev.first("dam.toe_surface_navd88_ft"), seen["crest_ft"] - seen["drop_ft"] if seen else None) if x is not None), default=math.inf)
    least = float(off) if off is not None else seen["crest_ft"] - top  # the dam is at least as high as what the lidar shows of it
    by = max(min(lake - level, foot - bed), least)
    why = "the river runs over all that the lidar shows of the dam" if over else "the lidar shows no clear crest to count from"
    return round(by, 1), (f"the lake ({lake:,.1f} ft NAVD88) stands at the normal pool ({level:,.1f} ft), because {why}"
                          + (f"; the streambed lies no higher than the ground right below the dam ({foot:,.1f} ft NAVD88)" if by < lake - level - 0.1 and by > least else ""))


def facts(run) -> list:
    """What the research found, for a list of sources. Where the lake ties the levels together the crest in the lidar is not the top of the dam, and the levels counted from it are nobody's."""
    ev = run.evidence()
    return [f for f in ev.facts if f.key not in ("project.datum_offset_ft", "reservoir.water_surface_project_datum_ft")] if (tie(ev, run.project.dam) or (0.0, ""))[1] else ev.facts


def offset(run) -> Optional[float]:
    """NAVD88 less the levels of the project: its own number, else what the lidar gives."""
    own = run.project.datum_offset_ft
    return own if own is not None else (tie(run.evidence(), run.project.dam) or (None,))[0]


def volumes(ev, dam, offset_ft: Optional[float]) -> tuple[Optional[float], Optional[float]]:
    """The water behind the dam at normal pool and at its top as they are known without the project's own curve: from the lidar where research measured it, else from the dam's record."""
    got, pool = of(ev, dam, offset_ft), getattr(dam, "normal_pool_elev_ft", None)
    if got is None:
        return dam.normal_storage_acft or None, dam.max_storage_acft or None
    return at(got[0], pool) if pool is not None else dam.normal_storage_acft or None, at(got[0], top_of_dam(dam))


def to_check_with(run) -> tuple[Optional[float], Optional[float], str]:
    """The same for the check of a model, and whose they are, "lidar", "record" or "estimate" (what OpenEAP takes at the top of the dam where the volume on record can't be right, volumes.look): the one that goes
    best with the project's own storage. Which of them is right the gates intake.volume_at_top and intake.top_volume have asked, and a model that does what the project says is not asked about it again."""
    d, ev = run.project.dam, run.evidence()
    known = [(*volumes(ev, d, run.project.datum_offset_ft), "lidar")] if of(ev, d, run.project.datum_offset_ft) is not None else []
    known.append((d.normal_storage_acft or None, d.max_storage_acft or None, "record"))
    try:
        own = run.reservoir()
        known += [(known[-1][0], q.value, "estimate") for q in records.look(d if own.normal_pool_given else d.model_copy(update={"normal_pool_elev_ft": None})) if q.path == "dam.max_storage_acft"]
        return min(known, key=lambda x: abs(math.log(float(own.elev_storage(d.crest)) / x[1])))
    except (ValueError, TypeError, ZeroDivisionError):
        return known[0]


def said_by(whose: str) -> tuple[str, str]:
    """The words for a volume of to_check_with: who says it, and what to call it."""
    return {"lidar": ("the lidar shows", "the lidar's volume"), "estimate": ("OpenEAP takes", "OpenEAP's estimate")}.get(whose, ("the dam's record says", "the record"))


def acres(ev, dam, offset_ft: Optional[float], pool_ft: Optional[float] = None) -> Optional[float]:
    """The lake's area at normal pool as the lidar shows it. None where research measured nothing or saw no lake. Of 186 dams the inventory's area is more than a quarter off at 42%: at some it is the area
    with the water at the top of the dam. pool_ft: the level of the normal pool, if not the project's."""
    v, top = ev.first(FACT) if ev is not None else None, top_of_dam(dam)
    if v is None or top is None or not v.get("lake"):
        return None
    pool, off = getattr(dam, "normal_pool_elev_ft", None) if pool_ft is None else pool_ft, float(offset_ft) if offset_ft is not None else v["crest_ft"] - top
    level, area = np.array([r[:2] for r in v["rows"]], float).T
    return float(np.interp(float(pool) + off, level, area)) if pool is not None else float(area[0])


def by_lidar(sources: Optional[dict], name: str) -> bool:
    """Does this number of the dam come from the lidar, because no record gives it?"""
    src = (sources or {}).get(f"dam.{name}") or ""
    return src.startswith("research:") and "3DEP lidar" in src


def on_record(dam, sources: Optional[dict]):
    """The project's dam without what the lidar has filled in, without a volume that OpenEAP has guessed, and without a normal pool that it has worked out: none of them can speak for the level of that pool."""
    return dam.model_copy(update={"normal_pool_elev_ft": None} | {k: None for k in ("normal_storage_acft", "max_storage_acft", "surface_area_acres") if by_lidar(sources, k) or records.guessed(sources, k)})


def gap(ev, dam, offset_ft: Optional[float], name: str) -> Optional[tuple[float, str]]:
    """A number of the reservoir that no record gives, as the lidar has it, and in words how: the storage at normal pool or at the top of the dam, or the lake's area. dam: without the numbers that come from
    here. None where research measured nothing."""
    v, got, top = ev.first(FACT) if ev is not None else None, of(ev, dam, offset_ft), top_of_dam(dam)
    if v is None or got is None:
        return None
    rows, below = got
    if name == "max_storage_acft":
        return at(rows, top), f"the ground between {'the lake' if v['lake'] else 'the lowest ground behind the dam'} and the top of the dam. Below that: {below}"
    if not v["lake"]:
        return (0.0, "no water behind the dam on the day of the flight") if name == "normal_storage_acft" else None
    level, seen = getattr(dam, "normal_pool_elev_ft", None), pool(ev, dam)
    if name == "surface_area_acres":
        if level is not None or not low_day(ev, dam):
            return acres(ev, dam, offset_ft), "the lake's surface"
        level = by_record(ev, dam)
        return acres(ev, dam, offset_ft, level), f"the ground at the normal pool, {level:,.1f} ft"
    if level is None:
        level = by_record(ev, dam) if seen and seen[1] else seen[0] if seen else v["rows"][0][0] - (float(offset_ft) if offset_ft is not None else v["crest_ft"] - top)
    return at(rows, float(level)), f"the reservoir up to the normal pool at {float(level):,.1f} ft: {below}"


def top_of_dam(dam) -> Optional[float]:
    top, height = (getattr(dam, k, None) for k in ("crest_elev_ft", "height_ft"))
    return float(top) if top is not None else float(getattr(dam, "streambed_elev_ft", None) or 0.0) + float(height) if height else None


def at(rows, level_ft: float) -> float:
    """The storage of a table at a level, drawn on above its end."""
    e, q = np.array(sorted(rows), float).T
    return float(np.interp(level_ft, e, q) if level_ft <= e[-1] or len(e) < 2 else q[-1] + (level_ft - e[-1]) * (q[-1] - q[-2]) / (e[-1] - e[-2]))
