"""Manning's n by land cover for HEC-RAS: the land cover classes of the valley with the stream channel drawn into them, written as a RAS
Mapper land cover layer (a GeoTIFF of class numbers and an HDF5 table of names and n values) and tied to the geometry.

HEC-RAS works out the n of every cell face from this layer, at every depth: a face across the stream has the channel's n when the water is
low and a mix of channel and flood plain when it is high."""

from __future__ import annotations

import math
import uuid
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

from ..plain import take_away

CHANNEL, UNKNOWN = 1, 0  # class numbers that the National Land Cover Database does not use
STEPS = 4  # in so many steps Manning's n comes back to normal below the dam
MOST = 255  # the highest number of a class that HEC-RAS takes
GRID_FT = 10.0
FOLDER, LAYER = "LandCover", "LandCover"
SEARCH_FT = 200.0  # the mapped river line can lie this far from the channel in the lidar
NEAR_FT, PIT_FT, RIM_FT = 40.0, 3.0, 2.0  # ground beside the mapped line; how far a pit lies below the stream; the least height of the rim between them
MAX_NODES = 4_000_000


def bankfull_width_ft(area_sqmi: float) -> float:
    """Bank to bank width of a stream from its drainage area: the nationwide curve of Bieger and others (2015), JAWRA 51(3), W = 2.70 A^0.352
    (m, km2)."""
    return 2.70 * (max(area_sqmi, 0.01) * 2.589988) ** 0.352 / 0.3048


def channel_line(gr, river: np.ndarray, search: float = SEARCH_FT, step: float = GRID_FT) -> np.ndarray:
    """The stream's own line in the lidar near the mapped one: the way down the valley that stays on the lowest ground, but not on that of a pit beside the stream."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    from ..research import downstream as DS

    sta = DS._stations(river)
    x0, y1 = river[:, 0].min() - search - step, river[:, 1].max() + search + step
    nc = int((river[:, 0].max() + search + step - x0) / step) + 1
    k = int(math.ceil(search / step))
    d = np.arange(-k, k + 1)
    disk = np.array([(r, c) for r in d for c in d if r * r + c * c <= k * k])
    p = np.arange(0.0, sta[-1], step)
    at = np.column_stack([((y1 - np.interp(p, sta, river[:, 1])) / step).astype(int), ((np.interp(p, sta, river[:, 0]) - x0) / step).astype(int)])
    key = np.unique((at[:, None, :] + disk[None]).reshape(-1, 2) @ np.array([nc, 1]))
    if len(key) > MAX_NODES or len(p) < 3:
        return river
    r, c = key // nc, key % nc
    xy = np.column_stack([x0 + (c + 0.5) * step, y1 - (r + 0.5) * step])
    z = gr.at(xy)
    z = np.where(np.isnan(z), np.nanmax(z) if np.isfinite(z).any() else 0.0, z)
    s, off = DS.project(xy, river, sta)
    rows, cols, far = [], [], []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        to = key + dr * nc + dc
        j = np.searchsorted(key, to)
        ok = (j < len(key)) & (key[np.minimum(j, len(key) - 1)] == to) & (c + dc >= 0) & (c + dc < nc)
        rows.append(np.flatnonzero(ok))
        cols.append(j[ok])
        far.append(np.full(len(cols[-1]), math.hypot(dr, dc)))
    rows, cols, far = (np.concatenate(a) for a in (rows, cols, far))
    b = np.minimum((s / 50.0).astype(int), int(sta[-1] / 50.0))
    pit = _pits(z, b, np.abs(off) <= NEAR_FT, rows, cols)
    up = np.where(pit, 20.0, np.maximum(z - _lowest(z, b, ~pit)[b], 0.0))
    cost = 1.0 + np.minimum(up, 20.0) ** 2
    g = coo_matrix((0.5 * (cost[rows] + cost[cols]) * far, (rows, cols)), shape=(len(key), len(key))).tocsr()
    first, last = (int(np.flatnonzero(m)[np.argmin(up[m])]) for m in (s <= s.min() + 50.0, s >= s.max() - 50.0))
    before = dijkstra(g, directed=False, indices=first, return_predecessors=True)[1]
    path = [last]
    while path[-1] != first:
        k = int(before[path[-1]])
        if k < 0:
            return river
        path.append(k)
    line = xy[path[::-1]]
    keep = np.r_[np.arange(0, len(line) - 1, 3), len(line) - 1]  # every third point: the steps of the grid smooth out
    return line[keep]


def _lowest(z: np.ndarray, b: np.ndarray, which: np.ndarray) -> np.ndarray:
    """The lowest of these cells within 100 ft up and down the river, for every 50 ft of it (b: the cells' places)."""
    low = np.full(b.max() + 1, np.inf)
    np.minimum.at(low, b[which], z[which])
    return np.array([low[max(i - 2, 0):i + 3].min() for i in range(len(low))])


def _pits(z: np.ndarray, b: np.ndarray, near: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """The cells in pits beside the stream: a quarry, a gravel pit, an underpass. The ground there lies below a level that the stream still holds 1,000 ft further down, and a rim parts it from the
    stream. Below a dam in Ohio a quarry begins 100 ft beside the creek and is 95 ft deeper: the lowest ground of the valley, and no way for the creek."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    low, bed = (_lowest(z, b, w) for w in (np.ones(len(z), bool), near))
    keeps = np.array([low[i:i + 21].min() if i + 6 < len(low) else -np.inf for i in range(len(low))])
    deep = z < (np.maximum.accumulate(keeps[::-1])[::-1] - PIT_FT)[b]
    if not deep.any():
        return deep
    under = z < bed[b] + RIM_FT
    on = under[rows] & under[cols]
    part = connected_components(coo_matrix((np.ones(on.sum()), (rows[on], cols[on])), shape=(len(z), len(z))), directed=False)[1]
    return under & np.isin(part, np.setdiff1d(part[deep & under], part[near & under]))


def classes(http, epsg: int, x0: float, y1: float, nr: int, nc: int, step: float, got: Optional[dict] = None) -> tuple[np.ndarray, Optional[Exception]]:
    """(the land cover class of every grid cell, 0 where there is none; the error if a part did not arrive).

    `got` keeps the parts that arrived, so that a second call asks only for the rest."""
    from pyproj import Transformer

    from ..research import landcover as LC

    back = Transformer.from_crs(epsg, 4326, always_xy=True)
    u, v = (np.linspace(-1, 1, 7),) * 2
    U, V = np.meshgrid(u, v)
    lon, lat = back.transform(x0 + (U.ravel() + 1) / 2 * nc * step, y1 - (V.ravel() + 1) / 2 * nr * step)
    terms = lambda a, b: [np.ones_like(a), a, b, a * b, a * a, b * b]  # noqa: E731 - within a foot or two over a valley
    A = np.column_stack(terms(U.ravel(), V.ravel()))
    fit = [np.linalg.lstsq(A, q, rcond=None)[0] for q in (lon, lat)]
    a = 2 * (np.arange(nc) + 0.5) / nc - 1
    out = np.zeros((nr, nc), "uint8")
    m = 0.002
    got = {} if got is None else got
    error = None
    T = LC.TILE_DEG
    for i in range(int((lon.min() - m) // T), int((lon.max() + m) // T) + 1):
        for j in range(int((lat.min() - m) // T), int((lat.max() + m) // T) + 1):
            box = (max(lon.min() - m, i * T), max(lat.min() - m, j * T), min(lon.max() + m, (i + 1) * T), min(lat.max() + m, (j + 1) * T))
            if box[2] - box[0] > 0.0005 and box[3] - box[1] > 0.0005 and box not in got:
                try:
                    got[box] = LC.class_grid(http, box)
                except AttributeError:  # no web access in this run
                    raise
                except Exception as e:  # noqa: BLE001 (the other parts may still arrive)
                    error = e
    for r0 in range(0, nr, 1000):
        b = 2 * (np.arange(r0, min(r0 + 1000, nr)) + 0.5) / nr - 1
        B, A_ = np.meshgrid(b, a, indexing="ij")
        x, y = (sum(c * t for c, t in zip(f, terms(A_, B))) for f in fit)
        part = out[r0:r0 + 1000]
        for g in got.values():
            z = np.asarray(g.rows, "uint8")
            c = np.rint((x - g.b) / g.a).astype(int) - g.col0
            r = np.rint((y - g.d) / g.c).astype(int) - g.row0
            ok = (r >= 0) & (r < z.shape[0]) & (c >= 0) & (c < z.shape[1])
            part[ok] = np.where(z[r[ok], c[ok]] > 0, z[r[ok], c[ok]], part[ok])
    return out, error


def nearest(cover: np.ndarray, xy: np.ndarray, codes: list, x0: float, y1: float, step: float, block_ft: float = 100.0) -> np.ndarray:
    """Cells without a class get the one of the nearest sample point: patches, but far better than one value everywhere."""
    from scipy.spatial import cKDTree

    known = np.array([bool(c) for c in codes])
    if not known.any():
        return cover
    k = max(int(block_ft / step), 1)
    nr, nc = cover.shape
    X, Y = np.meshgrid(x0 + (np.arange(0, nc, k) + k / 2) * step, y1 - (np.arange(0, nr, k) + k / 2) * step)
    near = cKDTree(np.asarray(xy)[known]).query(np.column_stack((X.ravel(), Y.ravel())))[1]
    patch = np.array([int(c) for c in codes if c], "uint8")[near].reshape(X.shape)
    patch = np.repeat(np.repeat(patch, k, axis=0), k, axis=1)[:nr, :nc]
    return np.where(cover > 0, cover, patch)


def draw_channel(cover: np.ndarray, line: np.ndarray, width_at, x0: float, y1: float, step: float) -> np.ndarray:
    """The stream drawn into the classes, as wide as `width_at(feet along the line)` says."""
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from shapely.geometry import LineString

    from ..research import downstream as DS

    sta = DS._stations(line)
    shapes, n = [], max(int(sta[-1] / 2640.0), 1)
    for k in range(n):
        a, b = sta[-1] * k / n, sta[-1] * (k + 1) / n
        i = (sta >= a - 1e-6) & (sta <= b + 1e-6)
        part = np.vstack([[np.interp(a, sta, line[:, 0]), np.interp(a, sta, line[:, 1])], line[i], [np.interp(b, sta, line[:, 0]), np.interp(b, sta, line[:, 1])]])
        shapes.append((LineString(part).buffer(max(width_at((a + b) / 2), step) / 2), CHANNEL))
    return rasterize(shapes, out=cover, transform=from_origin(x0, y1, step, step))


def near_dam(times: float) -> list[float]:
    """How many times the normal Manning's n each of the STEPS steps right below the dam has."""
    return [1.0 + (times - 1.0) * (1.0 - (j + 0.5) / STEPS) for j in range(STEPS)]


def below_dam(cover: np.ndarray, x0: float, y1: float, step: float, table: list[tuple[int, str, float]], river: np.ndarray, first: float, times: float,
              reach_ft: float) -> tuple[np.ndarray, list[tuple[int, str, float]]]:
    """The classes with Manning's n raised right below the dam: `times` as much at `first` feet down the river and normal again `reach_ft` further on, as in the cross sections of a 1D model.
    HEC-RAS takes n from the class of the ground, so the ground there gets classes of its own, in STEPS steps."""
    import shapely
    from shapely.geometry import LineString
    from shapely.ops import substring

    if abs(times - 1.0) < 0.01 or reach_ft <= 0:
        return cover, table
    line = LineString(river)
    a, b, c, d = substring(line, 0.0, first + reach_ft).buffer(reach_ft).bounds
    c0, c1 = (int(np.clip((x - x0) / step, 0, cover.shape[1])) for x in (a, c))
    r0, r1 = (int(np.clip((y1 - y) / step, 0, cover.shape[0])) for y in (d, b))
    cover = cover.astype("uint16")
    part = cover[r0:r1, c0:c1]
    if not part.size:
        return cover, table
    X, Y = np.meshgrid(x0 + (np.arange(c0, c1) + 0.5) * step, y1 - (np.arange(r0, r1) + 0.5) * step)
    at = shapely.points(X.ravel(), Y.ravel())
    s = shapely.line_locate_point(line, at).reshape(part.shape) - first
    s[shapely.distance(line, at).reshape(part.shape) > reach_ft] = np.inf
    was, table, free = part.copy(), list(table), max(k for k, *_ in table) + 1
    rows = {k: (name, n) for k, name, n in table}
    for j in range(STEPS):
        lo, hi = j * reach_ft / STEPS, (j + 1) * reach_ft / STEPS
        ring = (s < hi) & (s >= (lo if j else -np.inf))
        for k in np.unique(was[ring]):
            name, n = rows[int(k)]
            part[ring & (was == k)] = free
            table.append((free, f"{name}, {lo:,.0f} to {hi:,.0f} ft below the dam", round(n * near_dam(times)[j], 4)))
            free += 1
    return cover, table


def numbered(cover: np.ndarray, table: list[tuple[int, str, float]], most: int = MOST) -> tuple[np.ndarray, list[tuple[int, str, float]]]:
    """The classes with numbers that HEC-RAS takes. With a higher one than 255 in the raster HEC-RAS 6.6 ends in the middle of its tables without a word, and every cell face keeps one n (SC02468: FEMA's sections have 41 values of n, and
    with the steps right below the dam the numbers went up to 267). The classes of the national land cover keep their numbers. Where there are still too many classes, those go together whose n differs the least."""
    if max(k for k, *_ in table) <= most:
        return cover, table
    own, more = [r for r in table if r[0] < 100], sorted((r for r in table if r[0] >= 100), key=lambda r: (r[2], r[0]))
    room = [k for k in range(1, most + 1) if k not in {r[0] for r in own}]
    apart, groups = 0.0, [[r] for r in more]
    while len(groups) > len(room):
        apart, groups = apart + 0.0005, []
        for r in more:
            if groups and r[2] - groups[-1][0][2] <= apart:
                groups[-1].append(r)
            else:
                groups.append([r])
    look = np.arange(max(k for k, *_ in table) + 1)
    for k, g in zip(room[-len(groups):], groups):
        look[[r[0] for r in g]] = k
        own.append((k, g[0][1], round(sum(r[2] for r in g) / len(g), 4)))
    return look[cover], own


def write_layer(folder: Path, cover: np.ndarray, x0: float, y1: float, step: float, epsg: int, table: list[tuple[int, str, float]]) -> Path:
    """LandCover.tif and LandCover.hdf as RAS Mapper 6 and later writes them. table: (class number, name, Manning's n)."""
    import h5py
    import rasterio
    from pyproj import CRS
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin

    cover, table = numbered(cover, table)
    folder.mkdir(parents=True, exist_ok=True)
    tif, hdf = folder / f"{LAYER}.tif", folder / f"{LAYER}.hdf"
    for f in (tif, hdf):
        take_away(f)
    with rasterio.open(tif, "w", driver="GTiff", height=cover.shape[0], width=cover.shape[1], count=1, dtype="int32", crs=f"EPSG:{epsg}",
                       transform=from_origin(x0, y1, step, step), tiled=True, blockxsize=256, blockysize=256, compress="deflate") as f:
        f.write(cover.astype("int32"), 1)
        f.build_overviews([k for k in (2, 4, 8, 16, 32) if max(cover.shape) // k > 128] or [2], Resampling.nearest)
    w = max(len(n) for _, n, _ in table) + 1
    with h5py.File(hdf, "w") as f:
        for k, v in (("File Type", "HEC Land Cover"), ("GUID", str(uuid.uuid4())), ("LC Type", "LandCover"),
                     ("Projection", CRS.from_epsg(epsg).to_wkt("WKT1_ESRI")), ("Version", "2.0")):
            f.attrs[k] = np.bytes_(v)
        kw = {"maxshape": (None,), "chunks": (100,), "compression": "gzip"}
        f.create_dataset("Raster Map", data=np.array([(i, n.encode()) for i, n, _ in table], dtype=[("ID", "<i4"), ("Name", f"S{w}")]), **kw)
        f.create_dataset("Variables", data=np.array([(n.encode(), v, 0.0) for _, n, v in table],
                                                    dtype=[("Name", f"S{w}"), ("ManningsN", "<f4"), ("Percent Impervious", "<f4")]), **kw)
    return hdf


def content(folder: Path) -> Iterator[bytes]:
    """What the layer in this folder says, without the number of its own that the file gets whenever it is written."""
    import h5py

    tif, hdf = folder / f"{LAYER}.tif", folder / f"{LAYER}.hdf"
    if not hdf.exists():
        return
    yield tif.read_bytes()
    with h5py.File(hdf, "r") as f:
        yield from (f[x][()].tobytes() for x in ("Raster Map", "Variables"))


def associate(geometry: Path, layer: Path) -> None:
    """Tie the layer to a geometry file (.g##.hdf), the way RAS Mapper's Manage Layer Associations does."""
    import h5py

    when = datetime.fromtimestamp(layer.stat().st_mtime).strftime("%d%b%Y %H:%M:%S").upper()
    with h5py.File(geometry, "r+") as f:
        a = f["Geometry"].attrs
        a["Land Cover Filename"] = np.bytes_(".\\" + str(layer.relative_to(geometry.parent)).replace("/", "\\"))
        a["Land Cover Layername"] = np.bytes_(layer.stem)
        a["Land Cover File Date"] = a["Land Cover Date Last Modified"] = np.bytes_(when)


def values(hdf: Path, area: str) -> np.ndarray:
    """The different Manning's n values in the face tables of a geometry or result file."""
    import h5py

    with h5py.File(hdf, "r") as f:
        t = f.get(f"Geometry/2D Flow Areas/{area}/Faces Area Elevation Values")
        return np.unique(np.round(t[:, 3], 4)) if t is not None and len(t) else np.zeros(0)


def used(hdf: Path, area: str) -> Optional[tuple[float, float, float]]:
    """(lowest, middle, highest) Manning's n over the cell faces in a geometry or result file."""
    import h5py

    with h5py.File(hdf, "r") as f:
        t = f.get(f"Geometry/2D Flow Areas/{area}/Faces Area Elevation Values")
        if t is None or not len(t):
            return None
        n = t[:, 3]
        n = n[n > 0]
        return (float(n.min()), float(np.median(n)), float(n.max())) if len(n) else None


__all__ = ["bankfull_width_ft", "channel_line", "classes", "draw_channel", "write_layer", "associate", "nearest", "numbered", "used", "values"]
