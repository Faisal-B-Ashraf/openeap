"""The way of a side stream from the edge of the 2D mesh to the river. Its water enters the model where the stream's mapped line crosses the edge of the mesh.
Lidar shows the road banks on its way as solid, because it does not see their culverts, and the same goes for a dam: the water would fill the ground behind
them and reach the river late or never. So what stands across the stream's bed is opened, and nothing else is."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

SOLID_FT = 2.0  # lower rises than this on the way are the ground's own
BANK_FT = 1000.0  # a dam or a road bank is not thicker than this along the stream; longer rises are ground that the water has to cross (or a buried stream)
POOL_FT = 300.0  # pools in the bed are shorter than this: they do not set its level
LAKE_FT = 300.0  # still water at least this long
DAM_FT = 6.0  # and a bank at least this much higher than it, with the stream going on as far below: a dam with a reservoir
CLEAR_FT = 3.0  # how far the river's flood must stay under the lowest way over that dam


@dataclass
class Lake:
    """A reservoir on a side stream."""
    area: object  # what the mesh leaves out: the reservoir and the upstream half of its dam
    height: float  # of the dam above the stream below it, ft
    foot: Optional[np.ndarray] = None  # where the stream goes on below the dam


def way_down(gr, a: np.ndarray, b: np.ndarray, step: float = 15.0, room: float = 600.0) -> np.ndarray:
    """Points from a to b along the low ground, across what stands in the way where it is lowest and thinnest. Low means under a line that falls from a
    to b: on a flood plain only the stream's own bed is, so the way keeps to it instead of going straight over the fields."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    za, zb = (float(q) for q in gr.at([a, b]))
    if np.isnan(za + zb):
        return np.vstack([a, b])
    lo, hi = np.minimum(a, b) - room, np.maximum(a, b) + room
    step = max(step, float(gr.step), float(np.sqrt(np.prod(hi - lo) / 4e5)))
    nx, ny = (np.ceil((hi - lo) / step).astype(int) + 1)
    X, Y = np.meshgrid(lo[0] + np.arange(nx) * step, lo[1] + np.arange(ny) * step)
    z = gr.at(np.column_stack((X.ravel(), Y.ravel()))).reshape(X.shape)
    from_a, to_b = (np.hypot(X - p[0], Y - p[1]) for p in (a, b))
    fall = zb + max(za - zb, 0.0) * to_b / np.maximum(from_a + to_b, 1.0)
    up = np.where(np.isnan(z), 1e4, np.clip(z - fall, 0.0, None) + 0.05)
    n = np.arange(z.size).reshape(z.shape)
    i, j, w = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        p = n[: ny - dy, max(-dx, 0): nx - max(dx, 0)]
        q = n[dy:, max(dx, 0): nx - max(-dx, 0)]
        i.append(p.ravel())
        j.append(q.ravel())
        w.append((up.ravel()[p.ravel()] + up.ravel()[q.ravel()]) / 2 * np.hypot(dy, dx))
    i, j, w = map(np.concatenate, (i, j, w))
    at = lambda p: int(n[int(round((p[1] - lo[1]) / step)), int(round((p[0] - lo[0]) / step))])  # noqa: E731
    back = dijkstra(coo_matrix((w, (i, j)), shape=(z.size, z.size)).tocsr(), directed=False, indices=at(a), return_predecessors=True)[1]
    k, out = at(b), []
    while k >= 0:
        out.append(k)
        k = back[k]
    k = np.array(out[::-1])
    return np.vstack([a, np.column_stack((X.ravel()[k], Y.ravel()[k])), b])


def bed_of(gr, line: np.ndarray) -> np.ndarray:
    """The stream's own bed in the lidar along its mapped line."""
    from .ras_cover import channel_line

    return channel_line(gr, line)


def _profile(gr, way: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(points along a line, evenly spaced on the terrain's grid; the ground there). Empty where there is no terrain."""
    from shapely import get_coordinates
    from shapely.geometry import LineString

    way = get_coordinates(LineString(way).segmentize(gr.step))
    way = way[~np.isnan(gr.at(way))]
    if len(way) < 3:
        return np.empty((0, 2)), np.empty(0)
    u = np.r_[0.0, np.cumsum(np.hypot(*np.diff(way, axis=0).T))]
    at = np.linspace(0.0, u[-1], max(int(u[-1] / gr.step) + 1, 3))
    way = np.column_stack([np.interp(at, u, way[:, k]) for k in (0, 1)])
    along = np.gradient(way, axis=0)
    side = np.column_stack([-along[:, 1], along[:, 0]]) / np.maximum(np.hypot(*along.T), 1e-9)[:, None]
    z = np.stack([gr.at(way + d * side) for d in (-15.0, 0.0, 15.0)])  # a bend that the line cuts short is not a bank
    z = np.where(np.isnan(z), np.inf, z).min(axis=0)
    return way, np.where(np.isinf(z), z.min(), z)


def open_way(gr, way: np.ndarray, width: float) -> float:
    """Cut through the banks across a stream, down to its bed beside them. way: the line of the bed, going down. Changes the terrain; returns the
    height of the highest bank."""
    from scipy.ndimage import grey_opening, label, median_filter

    way, z = _profile(gr, way)
    if not len(z):
        return 0.0
    size = max(int(BANK_FT / gr.step), 3)
    even = median_filter(z, size=max(int(POOL_FT / gr.step), 3), mode="nearest")
    bed = grey_opening(np.pad(even, size, mode="edge"), size=size)[size:-size]  # the profile without the rises shorter than a bank can be
    over = z - bed
    part = label(over > 0.25)[0]
    high = [k for k in range(1, part.max() + 1) if over[part == k].max() >= SOLID_FT]
    if not high:
        return 0.0
    half = max(width / 2, gr.step)
    r = int(np.ceil(half / gr.step))
    dy, dx = np.mgrid[-r: r + 1, -r: r + 1]
    disk = np.hypot(dx, dy) * gr.step <= half
    dy, dx = dy[disk], dx[disk]
    cut = np.isin(part, high)
    for p, e in zip(way[cut], bed[cut]):
        rows, cols = int((gr.y1 - p[1]) / gr.step) + dy, int((p[0] - gr.x0) / gr.step) + dx
        on = (rows >= 0) & (rows < gr.z.shape[0]) & (cols >= 0) & (cols < gr.z.shape[1])
        gr.z[rows[on], cols[on]] = np.fmin(gr.z[rows[on], cols[on]], e)
    return float(over[cut].max())


def lake_on(gr, way: np.ndarray, flood_at: Callable[[np.ndarray], float], cell_ft: float = 0.0) -> Optional[Lake]:
    """The reservoir lowest on a side stream whose dam stands above the river's flood. Cutting that dam open would let the flood into a reservoir that it does
    not reach, so the mesh leaves the reservoir out and the stream comes in over the dam. way: the stream's bed, going down; flood_at: the river's highest
    water beside a point; cell_ft: of the mesh, whose rounded edge must still lie past the crest."""
    import rasterio.features
    import rasterio.transform
    from scipy.ndimage import distance_transform_edt, label, maximum_filter1d, minimum_filter1d
    from shapely import unary_union
    from shapely.geometry import shape

    from .ras_scene import spill_level

    way, z = _profile(gr, way)
    n, far = int(LAKE_FT / gr.step), int(BANK_FT / gr.step)
    if len(z) < n + 10:
        return None
    still = np.convolve(maximum_filter1d(z, n) - minimum_filter1d(z, n) <= 0.3, np.ones(n), "same") > 0  # lidar shows water as one level
    part, count = label(still)
    for k in range(count, 0, -1):
        i = np.flatnonzero(part == k)
        level, e = float(np.median(z[i])), int(i[-1])
        ahead = z[e: e + far]
        if len(ahead) < 5:
            continue
        c = e + int(np.argmax(ahead))
        below = z[c: c + far]
        if z[c] < level + DAM_FT or below.min() > level - DAM_FT:
            continue
        toe = c + int(np.argmax(below < level - DAM_FT))
        over = spill_level(gr, way[i[len(i) // 2]], way[toe])
        flood = flood_at(way[c])
        if over < flood + CLEAR_FT or over < level + 2.0:
            continue
        # the reservoir: the ground around it up to a few feet over its water, then on over the crest of the dam
        room, s = 3000.0, max(int(round(10.0 / gr.step)), 1)
        (x0, y0), (x1, y1) = way[i].min(axis=0) - room, way[i].max(axis=0) + room
        r0, r1 = max(int((gr.y1 - y1) / gr.step), 0), int((gr.y1 - y0) / gr.step) + 1
        c0, c1 = max(int((x0 - gr.x0) / gr.step), 0), int((x1 - gr.x0) / gr.step) + 1
        w = gr.z[r0:r1:s, c0:c1:s]
        w = np.where(np.isnan(w), np.inf, w)
        cell = lambda p: (int((gr.y1 - p[1]) / gr.step - r0) // s, int((p[0] - gr.x0) / gr.step - c0) // s)  # noqa: E731
        at = cell(way[i[len(i) // 2]])
        for full in (over - 0.75, level + min(5.0, (over - level) / 2)):  # filled to just under its lowest way out, so that the slope up to the crest goes too
            pool = label(w <= full, structure=np.ones((3, 3)))[0]
            if pool[at] and pool[cell(way[toe])] != pool[at]:
                break
        else:
            continue
        pool = pool == pool[at]
        away = distance_transform_edt(~pool)
        top = c + int(np.argmax(z[c: toe + 1] <= z[c] - min(3.0, DAM_FT / 2)))  # past the crest
        top += int(min(0.75 * cell_ft / gr.step, 0.7 * (toe - top)))
        gone = pool | ((away <= away[cell(way[top])] + 0.5) & (w > flood + CLEAR_FT))
        t = rasterio.transform.from_origin(gr.x0 + c0 * gr.step, gr.y1 - r0 * gr.step, gr.step * s, gr.step * s)
        area = unary_union([shape(g).buffer(0) for g, on in rasterio.features.shapes(gone.astype("uint8"), mask=gone, transform=t) if on])
        area = max(getattr(area, "geoms", [area]), key=lambda g: g.area)
        return Lake(area.simplify(gr.step * s), float(z[c] - below.min()), way[toe])
    return None
