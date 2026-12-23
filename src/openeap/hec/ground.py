"""Ground elevations for the HEC-RAS terrain: USGS 3DEP lidar as a raster, in feet, on the model's map projection."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

import numpy as np

URL = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
TILE_PX = 2000
NODATA = -9999.0
FT = 0.3048


class Ground:
    """A grid of ground elevations in feet. Row 0 is the north edge."""

    def __init__(self, z: np.ndarray, x0: float, y1: float, step: float, epsg: int):
        self.z, self.x0, self.y1, self.step, self.epsg = z, x0, y1, step, epsg

    def at(self, xy) -> np.ndarray:
        """Elevation at points (nearest grid value; NaN outside or where there is no lidar)."""
        p = np.asarray(xy, float).reshape(-1, 2)
        c = np.floor((p[:, 0] - self.x0) / self.step).astype(int)
        r = np.floor((self.y1 - p[:, 1]) / self.step).astype(int)
        ok = (r >= 0) & (r < self.z.shape[0]) & (c >= 0) & (c < self.z.shape[1])
        out = np.full(len(p), np.nan)
        out[ok] = self.z[r[ok], c[ok]]
        return out

    @property
    def transform(self):
        from rasterio.transform import from_origin

        return from_origin(self.x0, self.y1, self.step, self.step)

    def save(self, path: Path) -> Path:
        import rasterio

        path.parent.mkdir(parents=True, exist_ok=True)
        z = np.where(np.isnan(self.z), NODATA, self.z).astype("float32")
        with rasterio.open(path, "w", driver="GTiff", height=z.shape[0], width=z.shape[1], count=1, dtype="float32", nodata=NODATA,
                           crs=f"EPSG:{self.epsg}", transform=self.transform, tiled=True, blockxsize=256, blockysize=256) as f:
            f.write(z, 1)
        return path

    @classmethod
    def load(cls, path: Path) -> "Ground":
        import rasterio

        with rasterio.open(path) as f:
            z = f.read(1).astype("float32")
            if f.nodata is not None:
                z[z == np.float32(f.nodata)] = np.nan
            return cls(z, f.transform.c, f.transform.f, f.transform.a, int(f.crs.to_epsg() or 0))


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

    def one(t):
        r, c, h, w, b = t
        z[r:r + h, c:c + w] = _tile(http, b, w, h, epsg)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, tiles))
    if np.isnan(z).all():
        raise ValueError("USGS 3DEP returned no ground elevations here")
    return Ground(z, float(x0), float(y1), step, epsg)


def from_file(path: Path, area, epsg: int, step: float) -> Ground:
    """The engineer's own terrain (feet, NAVD88) over the area, moved to the model's projection."""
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
                       resampling=rasterio.enums.Resampling.bilinear) as v:
            z = v.read(1).astype("float32")
    z[(z <= -1000) | ~np.isfinite(z)] = np.nan
    if np.isnan(z).all():
        raise ValueError(f"{path.name} does not cover the valley below the dam")
    return Ground(z, x0, y1, step, epsg)


def _tile(http, b, w: int, h: int, epsg: int) -> np.ndarray:
    from rasterio.io import MemoryFile

    raw = http.get_bytes(URL, {"bbox": ",".join(f"{v:.3f}" for v in b), "bboxSR": epsg, "imageSR": epsg, "size": f"{w},{h}",
                               "format": "tiff", "pixelType": "F32", "noData": NODATA, "interpolation": "RSP_BilinearInterpolation",
                               "f": "image"})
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
