"""Aerial imagery behind the map sheets, from public map services.

The default is USDA NAIP (about 1 m, leaf-on, public domain) served nationwide by USGS The National Map.
Where a state publishes sharper orthoimagery as an open service it is used first, and the sheet falls back
to NAIP if that service fails. Each source is one entry in config/imagery.yaml, so adding a state is one
entry. Images are requested in WGS84 for the sheet's extent: the sheets are drawn in a local plane whose x
is proportional to longitude and y to latitude, so the image lines up with it exactly.
"""

from __future__ import annotations

import hashlib
import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import yaml

from .. import net
from ..plain import write_bytes

CONFIG = Path(__file__).resolve().parents[1] / "config" / "imagery.yaml"


@dataclass
class Source:
    id: str
    name: str
    url: str
    kind: str  # "image" (ImageServer exportImage) or "map" (MapServer export)
    credit: str
    states: list[str]
    max_px: int = 4000
    resolution_ft: float = 3.3


def sources() -> list[Source]:
    data = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    return [Source(id=k, **v) for k, v in data["sources"].items()]


def for_state(state: Optional[str]) -> list[Source]:
    """The sources to try for a dam in this state, sharpest first, NAIP last."""
    from ..states import code

    st = code(state) or ""
    srcs = sources()
    mine = [s for s in srcs if st and st in [x.upper() for x in s.states]]
    national = [s for s in srcs if "*" in s.states]
    return sorted(mine, key=lambda s: s.resolution_ft) + national


R_MERC = 6378137.0  # Web Mercator sphere, m


def mercator_box(bbox: tuple) -> tuple[float, float, float, float]:
    """Web Mercator (EPSG:3857) box for a sheet's lon/lat box, the same shape as the sheet on the ground.

    The sheets are drawn in a local plane in feet. Asked for a lon/lat box at a page's pixel size, a server
    keeps its pixels square in degrees and widens the box north-south by 1/cos(latitude), so the photo came
    back squashed (650 ft off at the top and bottom of a sheet at 39 N). Web Mercator is conformal: a box with
    the sheet's ground shape at its centre comes back at the sheet's shape."""
    x0, y0, x1, y1 = bbox
    lon0, lat0 = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    cx = R_MERC * math.radians(lon0)
    cy = R_MERC * math.log(math.tan(math.pi / 4.0 + math.radians(lat0) / 2.0))
    hw = R_MERC * math.radians(x1 - x0) / 2.0  # x is linear in longitude
    hh = R_MERC * math.radians(y1 - y0) / 2.0 / math.cos(math.radians(lat0))  # y stretches by sec(latitude)
    return cx - hw, cy - hh, cx + hw, cy + hh


def _params(src: Source, bbox: tuple, w: int, h: int) -> tuple[str, dict]:
    common = {"bbox": ",".join(f"{v:.2f}" for v in mercator_box(bbox)), "bboxSR": 3857, "imageSR": 3857,
              "size": f"{w},{h}", "f": "image"}
    if src.kind == "image":
        return f"{src.url}/exportImage", {**common, "format": "jpgpng", "interpolation": "RSP_BilinearInterpolation"}
    return f"{src.url}/export", {**common, "format": "jpg", "transparent": "false", "dpi": 96}


def http_fetch(url: str, params: dict) -> bytes:
    from .. import net

    r = net.get(url, params=params, timeout=90)
    if "image" not in r.headers.get("Content-Type", ""):
        raise ValueError(f"not an image: {r.text[:200]}")
    return r.content


def _decode(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    """(RGB uint8 image, mask of pixels with no imagery: transparent, or black or white fill)."""
    import matplotlib.image as mpimg

    img = mpimg.imread(io.BytesIO(data), format="jpg" if data[:2] == b"\xff\xd8" else "png")
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    if img.dtype != np.uint8:
        img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    rgb = np.array(img[..., :3], dtype=np.uint8, copy=True)  # writable: gaps are filled in place (JPEGs decode read-only)
    nodata = (rgb.max(axis=2) <= 8) | (rgb.min(axis=2) >= 248)  # JPEG blurs the fill colour a little
    if img.shape[2] == 4:
        nodata |= img[..., 3] < 128
    return rgb, nodata


def _fit(a: np.ndarray, shape: tuple) -> np.ndarray:
    """Nearest-neighbour resize (sources can differ in their pixel limits)."""
    if a.shape[:2] == shape:
        return a
    iy = (np.arange(shape[0]) * a.shape[0] / shape[0]).astype(int)
    ix = (np.arange(shape[1]) * a.shape[1] / shape[1]).astype(int)
    return a[iy][:, ix]


def fetch(bbox: tuple, w: int, h: int, state: Optional[str] = None, cache_dir: Optional[Path] = None,
          getter: Callable[[str, dict], bytes] = http_fetch) -> tuple[Optional[np.ndarray], str, list[str]]:
    """(RGB image for the sheet's lon/lat box, credit, problems). Where the first source has no imagery (a
    state's imagery stops at the state line), the next one fills in. The image is None when every source
    failed."""
    problems: list[str] = []
    out, need, credits = None, None, []
    for src in for_state(state):
        scale = min(1.0, src.max_px / max(w, h))
        ww, hh = max(1, int(w * scale)), max(1, int(h * scale))
        url, params = _params(src, bbox, ww, hh)
        key = hashlib.sha1((url + repr(sorted(params.items()))).encode()).hexdigest()[:16]
        path = cache_dir / f"{src.id}_{key}.img" if cache_dir else None
        try:
            if path and path.exists():
                data = path.read_bytes()
            else:
                try:
                    data = getter(url, params)
                except Exception:  # noqa: BLE001 - busy servers time out or answer 502/504: once more
                    data = getter(url, params)
                if path:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    write_bytes(path, data)
            rgb, nodata = _decode(data)
            if nodata.all() or float(rgb[~nodata].std()) < 1.0:
                raise ValueError("blank image (outside the service's coverage?)")
        except Exception as e:  # noqa: BLE001 - try the next source
            problems.append(f"{src.name}: {net.in_words(e)}"[:300])
            continue
        if out is None:
            out, need = rgb, nodata
            credits.append(src.credit)
        else:
            rgb, nodata = _fit(rgb, out.shape[:2]), _fit(nodata, out.shape[:2])
            fill = need & ~nodata
            if fill.any():
                out[fill] = rgb[fill]
                credits.append(src.credit.replace("Imagery: ", "") + " where the first has none")
            need = need & nodata
        if need.mean() < 0.003:  # complete (a few bright roofs or deep shadows are not gaps)
            break
    return out, "; ".join(credits), problems


