"""The open sea, or the lake, that the river below a dam runs into, as the lidar shows it. A 2D model ends at the shore: open water takes in any flood without rising. At a dam in Rhode Island the mesh followed the flood out over the
bay instead, because the lidar shows the bay lower than the flood. It had three and a half times as many cells, the levels in the valley stayed the same, and the maps would have shown the bay as flooded.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

from . import ground as G

WIDE_FT = 800.0  # open water at least this wide is the sea or a lake. Tidal creeks and most harbors are narrower
CELLS = 2.5  # so many cells of it stay in the model along the shore
RIVER_CELLS = 3.0  # and so many on both sides of the river, down to its end
STEP_FT, MOST = 30.0, 1e6  # the grid on which it is looked for
PAST_FT = 1500.0  # past the end of the terrain it goes on
BACK_FT = 250.0  # half of the usual way between two cross sections: a crest further up than that from the last one is not what lies between it and the open water


def open_water(gr: G.Ground, level: float, river: np.ndarray) -> Polygon:
    """Ground under this level, so wide that it must be open water, to which the last WIDE_FT of the river are the nearest by way of water. A wide river mouth above that belongs to the valley: there a flood does raise the water.
    Open water that no water joins with the river here counts where it runs out of the terrain, as on the other side of a neck of land. A pond behind a beach does not."""
    from rasterio import features
    from rasterio.transform import from_origin
    from scipy.ndimage import binary_dilation, distance_transform_edt, label

    k = max(round(max(STEP_FT, math.sqrt(gr.z.size / MOST) * gr.step) / gr.step), 1)
    s, reach = k * gr.step, WIDE_FT / 2
    more = math.ceil(PAST_FT / s)
    z = np.pad(gr.z[k // 2::k, k // 2::k], more, constant_values=np.nan)
    x0, y1 = gr.x0 - more * s, gr.y1 + more * s
    water, land = z < level, z >= level
    if not water.any() or not land.any():
        return Polygon()
    core = water & (distance_transform_edt(~land) * s > reach)  # past the end of the terrain nobody knows of any land
    if not core.any():
        return Polygon()
    wide = water & (distance_transform_edt(~core) * s <= reach)
    ends, joined = _nearest_to_the_end(water, np.column_stack(((river[:, 0] - x0) / s, (y1 - river[:, 1]) / s)), reach / s, WIDE_FT / s)
    piece, _ = label(wide & ~joined)
    past = np.unique(piece[binary_dilation(np.isnan(z), iterations=2) & (piece > 0)])
    sea = wide & (ends | np.isin(piece, past) & ~joined)
    piece, n = label(sea)
    if not n:
        return Polygon()
    past = np.unique(piece[binary_dilation(np.isnan(z), iterations=2) & sea])
    sea = np.isin(piece, past if len(past) else 1 + np.argmax(np.bincount(piece[sea])[1:]))  # a lake can lie in the terrain as a whole; a low marsh beside the river's mouth is no sea
    sea |= binary_dilation(sea, np.ones((3, 3)), iterations=more, mask=np.isnan(z))
    return shapely.unary_union([shapely.geometry.shape(g) for g, _ in features.shapes(sea.astype("uint8"), mask=sea, transform=from_origin(x0, y1, s, s))]).simplify(s).buffer(0.0)


def _nearest_to_the_end(water: np.ndarray, river: np.ndarray, reach: float, last: float) -> tuple[np.ndarray, np.ndarray]:
    """Which pixels of water the river's last stretch is the nearest to, of all the river, on the way through water; and which are joined with the river at all. river: columns and rows. All in pixels."""
    from scipy.sparse.csgraph import dijkstra

    r, c = np.nonzero(water)
    at = np.full(water.shape, -1)
    at[r, c] = np.arange(len(r))
    line = LineString(river)
    s = np.arange(0.0, line.length, 0.5)
    p = shapely.get_coordinates(shapely.line_interpolate_point(line, s)).astype(int)
    ok = np.all((p >= 0) & (p < water.shape[::-1]), axis=1)
    hit = at[p[ok, 1], p[ok, 0]]
    where = np.full(len(r), -1.0)
    np.maximum.at(where, hit[hit >= 0], s[ok][hit >= 0])
    off = np.hypot(c + 0.5 - river[-1, 0], r + 0.5 - river[-1, 1])
    if off.min() <= reach:  # the mapped line ends on the beach
        where[np.argmin(off)] = line.length
    from_ = np.flatnonzero(where >= 0)
    ends, joined = np.zeros(water.shape, bool), np.zeros(water.shape, bool)
    if len(from_):
        d, _, source = dijkstra(_joined(water, np.ones(len(r))), directed=False, indices=from_, return_predecessors=True, min_only=True)
        got = np.isfinite(d)
        joined[r, c] = got
        ends[r[got], c[got]] = where[source[got]] >= line.length - last
    return ends, joined


def _joined(on: np.ndarray, costs: np.ndarray, side: Optional[np.ndarray] = None):
    """The marked pixels, numbered row by row, as a graph: each is joined with the eight around it, at the distance between them times the mean of what the two cost. No pixel on the rim is marked. side: two
    pixels with other signs are not joined, so the way from the one side to the other goes over one that has a 0."""
    from scipy.sparse import coo_matrix

    at = np.full(on.shape, -1)
    at[on] = np.arange(len(costs))
    a, b, far = [], [], []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        to = np.roll(at, (-dr, -dc), (0, 1))
        ok = (at >= 0) & (to >= 0)
        i, k = at[ok], to[ok]
        if side is not None:
            ok = side[i] * side[k] >= 0
            i, k = i[ok], k[ok]
        a.append(i)
        b.append(k)
        far.append(math.hypot(dr, dc) * (costs[i] + costs[k]) / 2)
    return coo_matrix((np.concatenate(far), (np.concatenate(a), np.concatenate(b))), (len(costs),) * 2).tocsr()


def left_out(sea: Polygon, river: np.ndarray, cell: float) -> Polygon:
    """The part of it that a mesh of these cells does not cover."""
    return sea if sea.is_empty else sea.buffer(-CELLS * cell).difference(LineString(river).buffer(RIVER_CELLS * cell))


def on_land(flood, sea: Polygon):
    """A flood's outline without the open water, which is in the model along the shore. The tide stands there without any flood, and so it does in the low places on its very edge."""
    if sea.is_empty:
        return flood
    tide = sea.buffer(2 * STEP_FT)
    return shapely.MultiPolygon([p for p in shapely.get_parts(flood.difference(sea)) if p.geom_type == "Polygon" and not tide.covers(p)])


def deepen(gr: G.Ground, sea: Polygon, floor: float) -> None:
    """The lidar shows the water's surface there and not the bottom, so the ground is taken down to `floor` where it stands higher."""
    from rasterio import features
    from rasterio.transform import from_origin

    if not sea.is_empty:
        inside = features.rasterize([(sea, 1)], out_shape=gr.z.shape, transform=from_origin(gr.x0, gr.y1, gr.step, gr.step), dtype="uint8") == 1
        gr.z[inside & (gr.z > floor)] = floor


def beach(gr: G.Ground, sea: Polygon, river: np.ndarray, a: np.ndarray, b: np.ndarray, high: float, reach: float = 1000.0) -> Optional[np.ndarray]:
    """The way along the shore from high ground on the left of the river to high ground on the right that lets the least water through: on the crest of a beach, and straight across the river's mouth. x, y and the ground
    of its points. a, b: the ends of the last section, left and right. high: how high the flood stands there. None where there is no such way within `reach` of the open water, as where that section stands in the
    water itself. (At a dam in Maine the shore road lies 900 ft up the river from it, and the model has that road already.)"""
    from scipy.sparse.csgraph import dijkstra

    if sea.is_empty:
        return None
    u = (a - b) / max(float(np.hypot(*(a - b))), 1.0)
    x0, y0, x1, y1 = LineString([a + reach * u, b - reach * u]).buffer(reach).bounds
    s = max(gr.step, math.sqrt((x1 - x0) * (y1 - y0) / 2e5))
    X, Y = np.meshgrid(np.arange(x0 + s / 2, x1, s), np.arange(y0 + s / 2, y1, s))
    z = gr.at(np.column_stack((X.ravel(), Y.ravel()))).reshape(X.shape)
    near = np.zeros(X.shape, bool)
    past = (X - a[0]) * u[1] - (Y - a[1]) * u[0] > -BACK_FT
    near[1:-1, 1:-1] = (np.isfinite(z) & past & shapely.contains_xy(sea.buffer(reach), X, Y) & ~shapely.contains_xy(sea, X, Y))[1:-1, 1:-1]
    r, c = np.nonzero(near)
    if not len(r):
        return None
    at, z = np.column_stack((X[r, c], Y[r, c])), z[r, c]
    side = _side(at, np.vstack([river, river[-1] + 2 * reach * _on(river)]), s)  # the mapped line can end before the beach
    ends = []
    for k, out in ((1, (at - a) @ u >= 0.0), (-1, (b - at) @ u >= 0.0)):
        out &= side == k
        ends.append(np.flatnonzero(out & (z >= high) if (out & (z >= high)).any() else out))
    if not all(map(len, ends)):
        return None
    lets = np.maximum(high - z, 0.0) ** 1.5 + 0.05  # through each foot of it, as over a weir
    far, before, _ = dijkstra(_joined(near, lets, side), directed=False, indices=ends[0], return_predecessors=True, min_only=True)
    k = int(ends[1][np.argmin(far[ends[1]])])
    if not np.isfinite(far[k]):
        return None
    way = [k]
    while (k := int(before[k])) >= 0:
        way.append(k)
    return np.column_stack((at[way], z[way]))[::-1]


def _on(river: np.ndarray) -> np.ndarray:
    """Where the river goes on past its end: the direction of its last 200 ft."""
    line = LineString(river)
    d = river[-1] - np.array(line.interpolate(max(line.length - 200.0, 0.0)).coords[0])
    return d / max(float(np.hypot(*d)), 1e-9)


def _side(at: np.ndarray, river: np.ndarray, near: float) -> np.ndarray:
    """1 on the left of the river, -1 on the right, looking downstream, 0 on the river itself, as wide as `near` to each side."""
    line = LineString(river)
    s, off = shapely.line_locate_point(line, shapely.points(at)), shapely.distance(line, shapely.points(at))
    p, q = (shapely.get_coordinates(shapely.line_interpolate_point(line, x)) for x in (np.maximum(s - near, 0.0), np.minimum(np.maximum(s, 2 * near) + near, line.length)))
    v, w = q - p, at - p
    return np.where((off <= near) & (s < line.length), 0, np.where(v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0] > 0, 1, -1))
