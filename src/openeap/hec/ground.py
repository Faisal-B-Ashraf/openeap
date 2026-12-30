"""Ground elevations for the HEC-RAS terrain: USGS 3DEP lidar as a raster, in feet, on the model's map projection."""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from ..plain import whole

URL = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
TILE_PX = 2000
ASK_AGAIN_S = (3.0, 10.0)  # how long to wait before an empty tile is asked for again
NODATA = -9999.0
FT = 0.3048
SOURCE_FT = 34.0  # the national elevation data has a value every third of an arc second
SHORE_FT = 30.0  # around a hole in the data the ground is higher than this. Around the sea it is not
# The service holds several surveys of the same ground. It answers with the coarsest one whose cells are no wider than 0.8 times those that it is asked for, whatever their age. For cells of 11 to 34 ft that
# is the series of a ninth of an arc second, from flights up to about 2012, also where there is a newer one at 1 m. At dams in Ohio, Missouri and West Virginia the lakes of the two lie 1.5 to 3.8 ft apart. So this series
# is left out where it would come first. On finer cells it only stands in where there is nothing better
OLD_M, AS_WIDE = 3.4358, 0.8  # the size of its cells on the service's own map (Web Mercator)
NOT_THE_OLD = json.dumps({"mosaicMethod": "esriMosaicAttribute", "sortField": "Best", "sortValue": "0", "ascending": True, "where": "LowPS < 3.4 OR LowPS > 3.5"})


class Ground:
    """A grid of ground elevations in feet. Row 0 is the north edge."""

    def __init__(self, z: np.ndarray, x0: float, y1: float, step: float, epsg: int):
        self.z, self.x0, self.y1, self.step, self.epsg = z, x0, y1, step, epsg
        self.said = ""  # what the engineer should know about where it comes from

    def at(self, xy) -> np.ndarray:
        """Elevation at points (nearest grid value; NaN outside or where there is no lidar)."""
        p = np.asarray(xy, float).reshape(-1, 2)
        c = np.floor((p[:, 0] - self.x0) / self.step).astype(int)
        r = np.floor((self.y1 - p[:, 1]) / self.step).astype(int)
        ok = (r >= 0) & (r < self.z.shape[0]) & (c >= 0) & (c < self.z.shape[1])
        out = np.full(len(p), np.nan)
        out[ok] = self.z[r[ok], c[ok]]
        return out

    def between(self, xy) -> np.ndarray:
        """Elevation at points, straight between the four grid values around each; NaN outside and beside places without lidar."""
        p = np.asarray(xy, float).reshape(-1, 2)
        c, r = (p[:, 0] - self.x0) / self.step - 0.5, (self.y1 - p[:, 1]) / self.step - 0.5
        ok = (r >= 0) & (c >= 0) & (r <= self.z.shape[0] - 1) & (c <= self.z.shape[1] - 1)
        i, j = (np.clip(np.floor(np.where(ok, x, 0.0)).astype(int), 0, n - 2) for x, n in ((r, self.z.shape[0]), (c, self.z.shape[1])))
        v, u = r - i, c - j
        z = self.z
        return np.where(ok, (z[i, j] * (1 - u) + z[i, j + 1] * u) * (1 - v) + (z[i + 1, j] * (1 - u) + z[i + 1, j + 1] * u) * v, np.nan)

    @property
    def transform(self):
        from rasterio.transform import from_origin

        return from_origin(self.x0, self.y1, self.step, self.step)

    def save(self, path: Path, small: bool = False) -> Path:
        """small: packed to about a third, for the files that only OpenEAP reads. It takes a few seconds more."""
        import rasterio

        path.parent.mkdir(parents=True, exist_ok=True)
        z = np.where(np.isnan(self.z), NODATA, self.z).astype("float32")

        def write(file: Path) -> None:
            with rasterio.open(file, "w", driver="GTiff", height=z.shape[0], width=z.shape[1], count=1, dtype="float32", nodata=NODATA,
                               crs=f"EPSG:{self.epsg}", transform=self.transform, tiled=True, blockxsize=256, blockysize=256, **({"compress": "deflate", "predictor": 3, "zlevel": 1} if small else {})) as f:
                f.write(z, 1)

        whole(path, write)
        return path

    @classmethod
    def load(cls, path: Path) -> "Ground":
        import rasterio

        with rasterio.open(path) as f:
            z = f.read(1).astype("float32")
            if f.nodata is not None:
                z[z == np.float32(f.nodata)] = np.nan
            return cls(z, f.transform.c, f.transform.f, f.transform.a, int(f.crs.to_epsg() or 0))


def mend(z: np.ndarray, step: float, say: Callable[[str], None] = lambda s: None) -> np.ndarray:
    """The national elevation data has holes of its own, filled with zeros, and their rim is blended with the ground around them. One of 350 dams looked at has such a hole, half of its reservoir
    in Pennsylvania at 1,900 ft. They are filled from the ground around them. The sea stays, because its shore is low."""
    from rasterio.fill import fillnodata
    from scipy import ndimage

    zero = np.abs(z) < 0.01
    if not zero.any():
        return z
    cell = max(SOURCE_FT / step, 1.0)  # how many pixels one value of the national data covers
    near, far, reach, beside = (int(np.ceil(k * cell)) for k in (11, 12, 1, 4))
    kinds, _ = ndimage.label(zero, np.ones((3, 3)))
    hole = np.zeros(z.shape, bool)
    for i, spot in enumerate(ndimage.find_objects(kinds), 1):
        win = tuple(slice(max(q.start - far - 1, 0), q.stop + far + 1) for q in spot)
        off = ndimage.distance_transform_edt(kinds[win] != i)
        rim, close = (q[~np.isnan(q)] for q in (z[win][(off > near) & (off <= far)], z[win][(off > beside - 1) & (off <= beside)]))
        if len(rim) and len(close) and rim.min() > SHORE_FT and np.median(close) > 0.6 * rim.min():  # a wall all around, not a slope
            bad = (off <= near) & (z[win] < rim.min() - 10.0)
            hole[win] |= ndimage.distance_transform_edt(~bad) <= reach
    if not hole.any():
        return z
    say(f"The national elevation data has a hole of {hole.sum() * step**2 / 43560:.1f} acres here. It is filled from the ground around it")
    filled = fillnodata(z.copy(), mask=(~np.isnan(z) & ~hole).astype("uint8"), max_search_distance=float(max(z.shape)))
    return np.where(hole, filled, z).astype(z.dtype)


def fetch(area, epsg: int, step: float, http, say: Callable[[str], None] = lambda s: None, workers: int = 4) -> Ground:
    """3DEP over a polygon given on the map projection (feet), one tile at a time, skipping tiles that miss it."""
    from shapely.geometry import box
    from shapely.prepared import prep

    x0, y0, x1, y1 = area.bounds
    x0, y1 = np.floor(x0 / step) * step, np.ceil(y1 / step) * step
    nc, nr = int(np.ceil((x1 - x0) / step)), int(np.ceil((y1 - y0) / step))
    z = np.full((nr, nc), np.nan, "float32")
    near = prep(area)
    tiles = []
    for r in range(0, nr, TILE_PX):
        for c in range(0, nc, TILE_PX):
            h, w = min(TILE_PX, nr - r), min(TILE_PX, nc - c)
            b = (x0 + c * step, y1 - (r + h) * step, x0 + (c + w) * step, y1 - r * step)
            if near.intersects(box(*b)):
                tiles.append((r, c, h, w, b))
    say(f"Downloading USGS 3DEP lidar at {step:g} ft for the terrain ({len(tiles)} tile{'s' if len(tiles) != 1 else ''})")
    old = old_first(area.bounds, epsg, step)

    def one(t):
        r, c, h, w, b = t
        for wait in (*ASK_AGAIN_S, None):  # when it is busy the service answers with ground that has no level anywhere, and with no word about it
            z[r:r + h, c:c + w] = _tile(http, b, w, h, epsg, old)
            if wait is None or not np.isnan(z[r:r + h, c:c + w]).all():
                break
            time.sleep(wait)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, tiles))
    if np.isnan(z).all():
        raise ValueError("the USGS lidar service (3DEP) gave no ground elevations here, although it was asked three times. It covers the United States. When it is busy it answers like this too: try again in a few minutes")
    return Ground(mend(z, step, say), float(x0), float(y1), step, epsg)


def from_file(path: Path, area, epsg: int, step: float, lowest: bool = False) -> Ground:
    """The engineer's own terrain (feet, NAVD88) over the area, moved to the model's projection. lowest: the lowest ground in each cell of the grid, and not the one in its middle."""
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.vrt import WarpedVRT

    x0, y0, x1, y1 = area.bounds
    x0, y1 = float(np.floor(x0 / step) * step), float(np.ceil(y1 / step) * step)
    nc, nr = int(np.ceil((x1 - x0) / step)), int(np.ceil((y1 - y0) / step))
    with rasterio.open(path) as f:
        if f.crs is None:
            raise ValueError(f"{path.name} has no map projection in it")
        with WarpedVRT(f, crs=f"EPSG:{epsg}", transform=from_origin(x0, y1, step, step), width=nc, height=nr, nodata=NODATA,
                       resampling=rasterio.enums.Resampling.min if lowest else rasterio.enums.Resampling.bilinear) as v:
            z = v.read(1).astype("float32")
    z[(z <= -1000) | ~np.isfinite(z)] = np.nan
    if np.isnan(z).all():
        raise ValueError(f"{path.name} does not cover the valley below the dam")
    return Ground(z, x0, y1, step, epsg)


def old_first(b, epsg: int, step: float) -> bool:
    """Whether the service would answer with its old series here, for cells of this size."""
    from pyproj import Transformer

    lat = Transformer.from_crs(epsg, 4326, always_xy=True).transform((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)[1]
    return AS_WIDE * step * FT / math.cos(math.radians(lat)) > 0.97 * OLD_M


def _tile(http, b, w: int, h: int, epsg: int, old: bool) -> np.ndarray:
    from rasterio.io import MemoryFile

    ask = {"bbox": ",".join(f"{v:.3f}" for v in b), "bboxSR": epsg, "imageSR": epsg, "size": f"{w},{h}",
           "format": "tiff", "pixelType": "F32", "noData": NODATA, "interpolation": "RSP_BilinearInterpolation", "f": "image"}
    raw = http.get_bytes(URL, {**ask, "mosaicRule": NOT_THE_OLD}) if old else b""
    if raw[:2] not in (b"II", b"MM"):  # no TIFF: the service no longer knows this rule
        raw = http.get_bytes(URL, ask)
    with MemoryFile(raw) as m, m.open() as f:
        a = f.read(1).astype("float32")
    a[(a <= -1000) | ~np.isfinite(a)] = np.nan
    return a / FT


def projection(lon: float, lat: float, state: Optional[str] = None) -> tuple[int, str]:
    """(EPSG code, name) of the map projection in feet to model on: the state's own State Plane zone, else UTM in feet."""
    from pyproj.aoi import AreaOfInterest
    from pyproj.database import query_crs_info
    from pyproj.enums import PJType

    from ..states import code, name

    want = name(code(state) or "") if state else None
    best: Optional[tuple] = None
    for c in query_crs_info(auth_name="EPSG", pj_types=PJType.PROJECTED_CRS, contains=True,
                            area_of_interest=AreaOfInterest(lon, lat, lon, lat)):
        if not c.name.startswith("NAD83 / ") or not c.name.endswith(("(ftUS)", "(ft)")) or c.deprecated:
            continue
        zone, u = c.name[8:], c.area_of_use
        rank = 0 if want and zone.startswith(want) else 1 if zone.startswith("BLM") else 2
        off = abs((u.east + u.west) / 2 - lon) / max(u.east - u.west, 1e-6) + abs((u.north + u.south) / 2 - lat) / max(u.north - u.south, 1e-6)
        key = (rank, not c.name.endswith("(ftUS)"), off)
        if best is None or key < best[0]:
            best = (key, int(c.code), c.name)
    if best is None:
        raise ValueError("no map projection in feet covers this place; set one yourself (its EPSG code)")
    return best[1], best[2]
