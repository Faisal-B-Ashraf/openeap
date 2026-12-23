"""The way of a side stream from the edge of the 2D mesh to the river. Its water enters the model where the stream's mapped line crosses the edge of the mesh.
Lidar shows the road banks on its way as solid, because it does not see their culverts, and the same goes for a dam: the water would fill the ground behind
them and reach the river late or never. So what stands across the stream's bed is opened, and nothing else is."""

from __future__ import annotations

import numpy as np

SOLID_FT = 2.0  # lower rises than this on the way are the ground's own
BANK_FT = 1000.0  # a dam or a road bank is not thicker than this along the stream; longer rises are ground that the water has to cross (or a buried stream)
POOL_FT = 300.0  # pools in the bed are shorter than this: they do not set its level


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


def open_way(gr, way: np.ndarray, width: float) -> float:
    """Cut through the banks across a stream, down to its bed beside them. way: the line of the bed, going down. Changes the terrain; returns the
    height of the highest bank."""
    from scipy.ndimage import grey_opening, label, median_filter
    from shapely import get_coordinates
    from shapely.geometry import LineString

    way = get_coordinates(LineString(way).segmentize(gr.step))
    z = gr.at(way)
    ok = ~np.isnan(z)
    way, z = way[ok], z[ok]
    if len(z) < 3:
        return 0.0
    u = np.r_[0.0, np.cumsum(np.hypot(*np.diff(way, axis=0).T))]
    n = int(u[-1] / gr.step) + 1  # evenly spaced
    at = np.linspace(0.0, u[-1], n)
    way = np.column_stack([np.interp(at, u, way[:, k]) for k in (0, 1)])
    along = np.gradient(way, axis=0)
    side = np.column_stack([-along[:, 1], along[:, 0]]) / np.maximum(np.hypot(*along.T), 1e-9)[:, None]
    z = np.stack([gr.at(way + d * side) for d in (-15.0, 0.0, 15.0)])  # a bend that the line cuts short is not a bank
    z = np.where(np.isnan(z), np.inf, z).min(axis=0)
    z = np.where(np.isinf(z), z.min(), z)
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
