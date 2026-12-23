"""The way of a side stream from the edge of the 2D mesh to the river. Its water enters the model where the side valley leaves the mesh. Lidar shows the road
banks on that way as solid, because it does not see their culverts, and the same goes for a dam: the water would fill the ground behind them and
reach the river late or never. So the way is opened, and the side stream's whole flow gets through."""

from __future__ import annotations

import numpy as np

SOLID_FT = 2.0  # lower rises than this on the way are the ground's own


def way_down(gr, a: np.ndarray, b: np.ndarray, step: float = 15.0, room: float = 600.0) -> np.ndarray:
    """Points from a to b along the low ground, across what stands in the way where it is lowest and thinnest."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    lo, hi = np.minimum(a, b) - room, np.maximum(a, b) + room
    step = max(step, float(gr.step), float(np.sqrt(np.prod(hi - lo) / 4e5)))
    nx, ny = (np.ceil((hi - lo) / step).astype(int) + 1)
    X, Y = np.meshgrid(lo[0] + np.arange(nx) * step, lo[1] + np.arange(ny) * step)
    z = gr.at(np.column_stack((X.ravel(), Y.ravel()))).reshape(X.shape)
    base = float(gr.at([a])[0])
    up = np.where(np.isnan(z), 1e4, np.clip(z - base, 0.0, None) + 0.05)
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


def open_way(gr, a: np.ndarray, b: np.ndarray, width: float) -> float:
    """Cut through what stands across the way from a to b, down to the lowest ground before it. Changes the terrain; returns the height of the highest thing cut."""
    from shapely import get_coordinates
    from shapely.geometry import LineString

    way = get_coordinates(LineString(way_down(gr, a, b)).segmentize(gr.step))
    z = gr.at(way)
    if np.isnan(z[0]) or np.isnan(z[-1]):
        return 0.0
    bed = np.fmax(np.fmin.accumulate(z), z[-1])  # the water does not run uphill, nor lower than the river
    over = np.nan_to_num(z - bed, nan=0.0)
    if over.max() < SOLID_FT:
        return 0.0
    half = max(width / 2, gr.step)
    r = int(np.ceil(half / gr.step))
    dy, dx = np.mgrid[-r: r + 1, -r: r + 1]
    disk = np.hypot(dx, dy) * gr.step <= half
    dy, dx = dy[disk], dx[disk]
    for p, e in zip(way[over > 0.25], bed[over > 0.25]):
        rows, cols = int((gr.y1 - p[1]) / gr.step) + dy, int((p[0] - gr.x0) / gr.step) + dx
        ok = (rows >= 0) & (rows < gr.z.shape[0]) & (cols >= 0) & (cols < gr.z.shape[1])
        gr.z[rows[ok], cols[ok]] = np.fmin(gr.z[rows[ok], cols[ok]], e)
    return float(over.max())
