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
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import yaml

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
    data = yaml.safe_load(CONFIG.read_text())
    return [Source(id=k, **v) for k, v in data["sources"].items()]


def for_state(state: Optional[str]) -> list[Source]:
    """The sources to try for a dam in this state, sharpest first, NAIP last."""
    from ..states import code

    st = code(state) or ""
    srcs = sources()
    mine = [s for s in srcs if st and st in [x.upper() for x in s.states]]
    national = [s for s in srcs if "*" in s.states]
    return sorted(mine, key=lambda s: s.resolution_ft) + national


def _params(src: Source, bbox: tuple, w: int, h: int) -> tuple[str, dict]:
    common = {"bbox": ",".join(f"{v:.7f}" for v in bbox), "bboxSR": 4326, "imageSR": 4326, "size": f"{w},{h}",
              "f": "image"}
    if src.kind == "image":
        return f"{src.url}/exportImage", {**common, "format": "jpgpng", "interpolation": "RSP_BilinearInterpolation"}
    return f"{src.url}/export", {**common, "format": "jpg", "transparent": "false", "dpi": 96}


def http_fetch(url: str, params: dict) -> bytes:
    from .. import net

    r = net.get(url, params=params, timeout=90)
    if "image" not in r.headers.get("Content-Type", ""):
        raise ValueError(f"not an image: {r.text[:200]}")
    return r.content


def fetch(bbox: tuple, w: int, h: int, state: Optional[str] = None, cache_dir: Optional[Path] = None,
          getter: Callable[[str, dict], bytes] = http_fetch) -> tuple[Optional[np.ndarray], str, list[str]]:
    """(RGB image for the lon/lat box, credit, problems). The image is None when every source failed."""
    import matplotlib.image as mpimg

    problems = []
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
                    path.write_bytes(data)
            img = mpimg.imread(io.BytesIO(data), format="jpg" if data[:2] == b"\xff\xd8" else "png")
            if img.ndim == 2:
                img = np.stack([img] * 3, axis=-1)
            img = img[..., :3]
            if img.dtype != np.uint8:
                img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
            if float(img.std()) < 1.0:
                raise ValueError("blank image (outside the service's coverage?)")
            return img, src.credit, problems
        except Exception as e:  # noqa: BLE001 - try the next source
            problems.append(f"{src.name}: {type(e).__name__}: {str(e)[:160]}")
    return None, "", problems
