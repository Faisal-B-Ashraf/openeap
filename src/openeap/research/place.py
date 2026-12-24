"""Where the dam stands: its line in the lidar (find_dam.py), kept as the fact `dam.line` for the rest of the research and for the HEC-RAS model.

The point that the National Inventory of Dams gives is often not on the dam. Of 195 dams in 25 states that the lidar shows clearly, one in three has its point more than 150 ft from the
crest, one in five more than 300 ft, and 12 more than 1,000 ft. Everything measured there is then wrong while nothing looks broken.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from . import find_dam
from . import sources as S

FACT = "dam.line"
URL = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer"
OFF_FT = 150.0  # a point nearer to the crest than this is taken as the dam's
SAME_FT = 100.0  # two places closer than this are the same
CELL_FT = 12.0
MOST_PX = 1600
FT = 0.3048


def look(http, lon: float, lat: float, length_ft: float, height_ft: float, state: Optional[str] = None) -> Optional[dict]:
    """The dam near a point, as the lidar shows it; None when there is nothing like a dam. All places are [lon, lat], left and right looking downstream."""
    from pyproj import Transformer
    from shapely.affinity import translate
    from shapely.geometry import LineString, Point

    from ..hec import ground as G

    way = stream(http, lon, lat)
    if len(way) < 2:
        return None
    epsg, _ = G.projection(lon, lat, state)
    to, back = Transformer.from_crs(4326, epsg, always_xy=True), Transformer.from_crs(epsg, 4326, always_xy=True)
    o = np.array(to.transform(lon, lat))
    xy = np.column_stack(to.transform(*np.array(way, float).T)) - o
    near = LineString(xy).intersection(Point(0, 0).buffer(find_dam.AROUND_FT + find_dam.NEAR_FT))
    if near.is_empty:
        return None
    area = near.buffer(length_ft + 1.3 * (12.0 + 2.6 * height_ft) + 250.0)  # beside the stream, as far as the search looks
    x0, y0, x1, y1 = area.bounds
    gr = G.fetch(translate(area, *o), epsg, max(CELL_FT, max(x1 - x0, y1 - y0) / MOST_PX), http)
    f = find_dam.find(lambda p: gr.between(p + o), xy, length_ft, height_ft)
    if f is None:
        return None
    ll = lambda p: [round(float(v), 6) for v in back.transform(*(p + o))]  # noqa: E731

    def told(f: find_dam.Found) -> dict:
        left = np.array([-f.down[1], f.down[0]])
        middle, half = np.array([f.x, f.y]) + f.middle_ft * left, length_ft / 2 * left
        out = {"middle": ll(middle), "left": ll(middle + half), "right": ll(middle - half), "stream": ll(np.array([f.x, f.y])), "crest_ft": round(f.crest_ft, 1),
               "water_ft": None if f.water_ft is None else round(f.water_ft, 1), "drop_ft": round(f.drop_ft, 1), "crest_share": round(f.crest_share, 2), "drop_share": round(f.drop_share, 2),
               "pool_share": round(f.pool_share, 2), "clear": bool(f.clear), "sure": bool(f.sure)}
        return {**out, "off_ft": round(off_line_ft(out, lon, lat))}

    return {**told(f), "point": [round(lon, 6), round(lat, 6)], "others": [told(q) for q in f.others[:3]]}


def stream(http, lon: float, lat: float, km: float = 8.0) -> list[tuple[float, float]]:
    """The mapped stream through a place, from well above it to well below it, in downstream order. One reach of the map can be longer than 3 km by itself, with the place at its end."""
    c = S.nldi_comid(http, lon, lat)["comid"]
    own = lambda f: str(f["properties"].get("nhdplus_comid")) == str(c)  # noqa: E731
    line = S.flowline_coords(sorted(S.nldi_navigate(http, c, "DM", "flowlines", km), key=lambda f: 0 if own(f) else 1))
    if not line:
        return []
    above = [[tuple(p[:2]) for p in part] for f in S.nldi_navigate(http, c, "UM", "flowlines", km) if not own(f)
             for part in ([f["geometry"]["coordinates"]] if f["geometry"]["type"] == "LineString" else f["geometry"]["coordinates"])]
    while above:  # each piece ends where the one below it begins
        j = min(range(len(above)), key=lambda k: math.dist(above[k][-1], line[0]))
        if math.dist(above[j][-1], line[0]) > 0.002:  # about 200 m: not connected
            break
        line = above.pop(j) + line[1:]
    return line


# ------------------------------------------------------------------ reading the fact

def known(ev) -> Optional[dict]:
    """The line that the research keeps."""
    v = ev.first(FACT) if ev is not None else None
    return v if isinstance(v, dict) and v.get("middle") else None


def line_at(ev, lon: float, lat: float) -> Optional[dict]:
    """The line of the dam at this point: only one that the lidar shows clearly, and only when the point lies on it."""
    v = known(ev)
    return v if v is not None and v.get("clear") and off_line_ft(v, lon, lat) <= OFF_FT else None


def far_ft(a, b) -> float:
    """Feet between two [lon, lat]."""
    return math.hypot((a[0] - b[0]) * 111_320 * math.cos(math.radians(a[1])), (a[1] - b[1]) * 111_320) / FT


def off_line_ft(v: dict, lon: float, lat: float) -> float:
    """Feet from a point to the crest's line."""
    kx, ky = 111_320 * math.cos(math.radians(lat)) / FT, 111_320 / FT
    a, b = (np.array([(q[0] - lon) * kx, (q[1] - lat) * ky]) for q in (v["left"], v["right"]))
    t = float(np.clip(-(a @ (b - a)) / max(float((b - a) @ (b - a)), 1e-9), 0.0, 1.0))
    return float(np.hypot(*(a + t * (b - a))))


def down(v: dict) -> tuple[float, float]:
    """Unit vector (east, north) square to the crest, downstream."""
    x, y = (v["left"][0] - v["right"][0]) * math.cos(math.radians(v["middle"][1])), v["left"][1] - v["right"][1]
    n = math.hypot(x, y) or 1.0
    return y / n, -x / n
