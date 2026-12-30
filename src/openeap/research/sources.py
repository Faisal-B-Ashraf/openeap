"""Official public data services used by the research stage.

  USGS NLDI (Network-Linked Data Index)  https://api.water.usgs.gov/nldi/
      NHDPlus reach at the dam, downstream flow path, dams up/downstream on the
      mainstem (geoconnex reference dams), USGS gages, upstream basin polygon.
  USGS 3DEP elevation ImageServer        https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer
      Bare-earth lidar samples (meters, NAVD88), batch multipoint.
  MRLC NLCD land cover (WCS)             https://www.mrlc.gov/geoserver/ows
  USGS Annual NLCD, when MRLC is down    https://dmsdata.cr.usgs.gov/geoserver/mrlc_Land-Cover-Native_conus_year_data/wcs
      30 m National Land Cover Database classes over the basin (research/landcover.py).
  NRCS Soil Data Access                  https://sdmdataaccess.sc.egov.usda.gov/Tabular/post.rest
      SSURGO map units and hydrologic soil groups at points in the basin.
  FEMA National Flood Hazard Layer       https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer
      Effective study at the dam, FIRM panel and date, lettered cross sections with
      the regulatory 1% water-surface elevation, flood zone at downstream locations.

All HTTP goes through a `Http` object so tests (and offline runs) can inject responses.
"""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Callable, Optional

import requests

from .. import net
from ..plain import Said

NLDI = "https://api.water.usgs.gov/nldi/linked-data"
DEP = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer"
NFHL = "https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer"
UA = net.UA


class Http:
    """JSON over HTTPS with one kept-alive session per run, retries for transient failures
    (timeouts, 5xx), and the SSL fallbacks of openeap.net (OS trust store for an untrusted
    certificate, TLS 1.2 for a dropped handshake)."""

    def __init__(self, timeout: float = 60.0, retries: int = 4, backoff_s: float = 2.0):
        self.timeout, self.retries, self.backoff_s = timeout, retries, backoff_s
        self.seen: list[str] = []
        self.session = net.session()
        self.fallbacks: dict[str, requests.Session] = {}

    def _fallback(self, e: Exception) -> requests.Session:
        kind = net.fallback_for(e)
        if kind not in self.fallbacks:
            self.fallbacks[kind] = net.session(kind)
        return self.fallbacks[kind]

    def _send(self, method: str, url: str, **kw) -> requests.Response:
        import time

        last: Exception | None = None
        sess = self.session
        for attempt in range(self.retries + 1):
            try:
                r = sess.request(method, url, timeout=self.timeout, **kw)
                if r.status_code >= 500 and attempt < self.retries:
                    last = requests.HTTPError(f"{r.status_code} from {url}")
                else:
                    r.raise_for_status()
                    return r
            except requests.exceptions.SSLError as e:
                last = e
                sess = self._fallback(e)  # retry with the OS trust store or TLS 1.2
            except (requests.ConnectionError, requests.Timeout) as e:
                last = e
            if attempt < self.retries:
                time.sleep(self.backoff_s * 2**attempt)
        raise last  # type: ignore[misc]

    def get_json(self, url: str, params: Optional[dict] = None) -> Any:
        r = self._send("GET", url, params=params)
        self.seen.append(r.url)
        return r.json()

    def post_json(self, url: str, data: dict) -> Any:
        r = self._send("POST", url, data=data)
        self.seen.append(url)
        return r.json()

    def get_text(self, url: str, params: Optional[dict] = None) -> str:
        r = self._send("GET", url, params=params)
        self.seen.append(r.url)
        return r.text

    def get_bytes(self, url: str, params: Optional[dict] = None) -> bytes:
        return self._send("GET", url, params=params).content

    def post_body(self, url: str, payload: dict) -> Any:
        """POST a JSON body (NRCS Soil Data Access) and return the JSON answer."""
        r = self._send("POST", url, json=payload)
        self.seen.append(url)
        return r.json()


# --------------------------------------------------------------------------- NLDI


def nldi_comid(http: Http, lon: float, lat: float) -> dict:
    try:
        found = http.get_json(f"{NLDI}/comid/position", {"f": "json", "coords": f"POINT({lon} {lat})"}).get("features")
    except requests.HTTPError as e:
        if e.response is None or e.response.status_code != 404:
            raise
        found = None  # its answer where the map has nothing
    if not found:
        raise Said("the national stream map (NHDPlus) has no stream at this place. It covers the 48 contiguous states")
    return {"comid": int(found[0]["properties"]["identifier"]), "geometry": found[0]["geometry"]}


def nldi_navigate(http: Http, comid: int, mode: str, source: str, distance_km: float) -> list[dict]:
    d = http.get_json(f"{NLDI}/comid/{comid}/navigation/{mode}/{source}", {"distance": distance_km, "f": "json"})
    return d.get("features", [])


def nldi_basin(http: Http, comid: int) -> dict:
    return http.get_json(f"{NLDI}/comid/{comid}/basin", {"f": "json"})


def flowline_coords(features: list[dict]) -> list[tuple[float, float]]:
    """Chain downstream flowline segments into one polyline starting at the dam reach."""
    segs = []
    for f in features:
        g = f["geometry"]
        lines = [g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]
        for ln in lines:
            segs.append([tuple(p[:2]) for p in ln])
    if not segs:
        return []
    out = list(segs.pop(0))
    while segs:
        end = out[-1]
        j = min(range(len(segs)), key=lambda k: _d2(end, segs[k][0]))
        out.extend(segs.pop(j)[1:])
    return out


def _d2(a, b) -> float:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def geodesic_area_sqmi(geom: dict) -> float:
    R = 6_371_008.8

    def ring_area(ring):
        a = 0.0
        for (x1, y1), (x2, y2) in zip(ring, ring[1:]):
            a += math.radians(x2 - x1) * (2 + math.sin(math.radians(y1)) + math.sin(math.radians(y2)))
        return abs(a * R * R / 2.0)

    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    m2 = sum(ring_area(p[0]) - sum(ring_area(h) for h in p[1:]) for p in polys)
    return m2 / 2_589_988.110336


def polyline_length_ft(coords: list) -> float:
    """Length of a lon/lat polyline in ft (equirectangular, fine for segments of a few miles)."""
    L = 0.0
    for (x1, y1, *_), (x2, y2, *_) in zip(coords, coords[1:]):
        m_lon = 111_320.0 * math.cos(math.radians((y1 + y2) / 2))
        L += math.hypot((x2 - x1) * m_lon, (y2 - y1) * 111_320.0)
    return L / 0.3048


def neh_flow_length_ft(area_sqmi: float) -> float:
    """NRCS NEH 630 Ch. 15 eq. 15-5 (Mockus): flow length l = 209 A^0.6, l in ft, A in acres."""
    return 209.0 * (area_sqmi * 640.0) ** 0.6


def flow_length_ft(features: list[dict], basin: Optional[dict]) -> dict[str, Optional[float]]:
    """SCS hydraulic length: the NHDPlus upstream mainstem plus its extension from the channel head to the divide.

    NHDPlus flowlines start at the channel head (where the blue line starts), some way below the divide, but the
    lag equation's flow length runs from the divide to the outlet (NEH 630 Ch. 15). The extension follows the
    direction of the top of the channel from its head until it meets the basin boundary (the nearest boundary
    point if it meets none), and is capped at the width of a square of the basin's area."""
    lines = []
    for f in features:
        g = f.get("geometry") or {}
        for ln in ([g.get("coordinates") or []] if g.get("type") == "LineString" else (g.get("coordinates") or [])):
            if len(ln) >= 2:
                lines.append([tuple(q[:2]) for q in ln])
    channel = sum(polyline_length_ft(ln) for ln in lines)
    out: dict[str, Optional[float]] = {"channel_ft": round(channel, -1) if channel else None, "extension_ft": None}
    if not lines or not basin:
        out["total_ft"] = out["channel_ft"]
        return out
    ends = [ln[-1] for ln in lines]
    heads = [ln for ln in lines if all(_d2(ln[0], e) > 1e-10 for e in ends)] or lines  # top flowline: nothing drains in
    outlet = max(ends, key=lambda e: min(_d2(e, ln[0]) for ln in lines))  # the end nothing continues from
    top = max(heads, key=lambda ln: _d2(ln[0], outlet))
    x0, y0 = top[0]
    kx, ky = 111_320.0 * math.cos(math.radians(y0)) / 0.3048, 111_320.0 / 0.3048  # ft per degree

    def xy(q):
        return ((q[0] - x0) * kx, (q[1] - y0) * ky)

    pts, run_ft, back = [xy(q) for q in top], 0.0, None  # direction: from ~300 ft down the channel up to its head
    for a, b in zip(pts, pts[1:]):
        run_ft += math.hypot(b[0] - a[0], b[1] - a[1])
        back = b
        if run_ft >= 300.0:
            break
    rings = [basin["coordinates"][0]] if basin["type"] == "Polygon" else [pl[0] for pl in basin["coordinates"]]
    segs = [(xy(a), xy(b)) for r in rings for a, b in zip(r, r[1:])]
    if not segs:
        out["total_ft"] = out["channel_ft"]
        return out
    near = min(_seg_dist((0.0, 0.0), a, b) for a, b in segs)
    ext = None
    if back and math.hypot(*back) > 1.0:
        dx, dy = -back[0] / math.hypot(*back), -back[1] / math.hypot(*back)
        hits = [t for a, b in segs if (t := _ray_hit(dx, dy, a, b)) is not None]
        ext = min(hits) if hits else None
    ext = near if ext is None else ext
    ext = min(ext, math.sqrt(geodesic_area_sqmi(basin)) * 5280.0)
    out["extension_ft"] = round(ext, -1)
    out["total_ft"] = round(channel + ext, -1)
    return out


def _seg_dist(p, a, b) -> float:
    ax, ay, bx, by = a[0] - p[0], a[1] - p[1], b[0] - p[0], b[1] - p[1]
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, -(ax * vx + ay * vy) / L2))
    return math.hypot(ax + t * vx, ay + t * vy)


def _ray_hit(dx: float, dy: float, a, b) -> Optional[float]:
    """Distance along the ray from the origin in direction (dx, dy) to segment a-b, or None."""
    ex, ey = b[0] - a[0], b[1] - a[1]
    den = dx * ey - dy * ex
    if abs(den) < 1e-12:
        return None
    t = (a[0] * ey - a[1] * ex) / den
    u = (a[0] * dy - a[1] * dx) / den
    return t if t > 0 and 0.0 <= u <= 1.0 else None


def point_in_polygon(lon: float, lat: float, geom: dict) -> bool:
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    for poly in polys:
        inside = False
        ring = poly[0]
        for (x1, y1, *_), (x2, y2, *_) in zip(ring, ring[1:]):
            if (y1 > lat) != (y2 > lat) and lon < x1 + (lat - y1) * (x2 - x1) / (y2 - y1):
                inside = not inside
        if inside and not any(_in_ring(lon, lat, hole) for hole in poly[1:]):
            return True
    return False


def _in_ring(lon, lat, ring) -> bool:
    inside = False
    for (x1, y1, *_), (x2, y2, *_) in zip(ring, ring[1:]):
        if (y1 > lat) != (y2 > lat) and lon < x1 + (lat - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def grid_in_polygon(geom: dict, n_target: int = 150) -> list[tuple[float, float]]:
    """About n_target points on a regular grid inside the polygon."""
    rings = [geom["coordinates"][0]] if geom["type"] == "Polygon" else [p[0] for p in geom["coordinates"]]
    xs = [p[0] for r in rings for p in r]
    ys = [p[1] for r in rings for p in r]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    pts: list[tuple[float, float]] = []
    k = max(int(math.sqrt(n_target)), 3)
    for _ in range(6):
        dx, dy = (x1 - x0) / k, (y1 - y0) / k
        pts = [(x0 + (i + 0.5) * dx, y0 + (j + 0.5) * dy) for i in range(k) for j in range(k)]
        pts = [p for p in pts if point_in_polygon(p[0], p[1], geom)]
        if len(pts) >= n_target * 0.7:
            break
        k = int(k * 1.4) + 1
    return pts


def miles_along(line: list[tuple[float, float]], lon: float, lat: float) -> tuple[float, float]:
    """(river mile along `line` of the projection of the point, offset distance in ft)."""
    m_lon = 111_320.0 * math.cos(math.radians(lat))
    best = (float("inf"), 0.0)
    cum = 0.0
    for (x1, y1), (x2, y2) in zip(line, line[1:]):
        ax, ay = (x1 - lon) * m_lon, (y1 - lat) * 111_320.0
        bx, by = (x2 - lon) * m_lon, (y2 - lat) * 111_320.0
        L2 = (bx - ax) ** 2 + (by - ay) ** 2
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, -(ax * (bx - ax) + ay * (by - ay)) / L2))
        px, py = ax + t * (bx - ax), ay + t * (by - ay)
        d = math.hypot(px, py)
        if d < best[0]:
            best = (d, cum + t * math.sqrt(L2))
        cum += math.sqrt(L2)
    return best[1] / 1609.344, best[0] / 0.3048


def miles_below(line: list[tuple[float, float]], dam_lon: float, dam_lat: float, lon: float, lat: float) -> tuple[float, float]:
    """(miles of a point below the dam along the flow path, offset distance in ft); less than 0 above the dam. The flow path on file holds the whole reach of the national map
    on which the dam stands. At 350 dams that reach began up to 6 miles above the dam, at half of them more than a quarter of a mile."""
    mile, off = miles_along(line, lon, lat)
    return mile - miles_along(line, dam_lon, dam_lat)[0], off


def _steps(line: list[tuple[float, float]]) -> list[float]:
    """The miles from the start of a line to each of its points."""
    out = [0.0]
    for (x1, y1), (x2, y2) in zip(line, line[1:]):
        out.append(out[-1] + math.hypot((x2 - x1) * math.cos(math.radians(y1)), y2 - y1) * 111_320.0 / 1609.344)
    return out


def length_below(line: list[tuple[float, float]], dam_lon: float, dam_lat: float) -> float:
    """The miles of the flow path below the dam."""
    return _steps(line)[-1] - miles_along(line, dam_lon, dam_lat)[0]


def point_below(line: list[tuple[float, float]], dam_lon: float, dam_lat: float, miles: float) -> tuple[float, float]:
    """(longitude, latitude) of the place so many miles below the dam on the flow path."""
    at, miles = _steps(line), miles + miles_along(line, dam_lon, dam_lat)[0]
    for a, b, (x1, y1), (x2, y2) in zip(at, at[1:], line, line[1:]):
        if a <= miles <= b and b > a:
            f = (miles - a) / (b - a)
            return x1 + f * (x2 - x1), y1 + f * (y2 - y1)
    return tuple(line[0] if miles <= 0 else line[-1])


def line_below(line: list[tuple[float, float]], dam_lon: float, dam_lat: float) -> list[tuple[float, float]]:
    """The flow path from the dam down (miles_below: on file it can begin miles above the dam)."""
    at = miles_along(line, dam_lon, dam_lat)[0]
    return [point_below(line, dam_lon, dam_lat, 0.0), *(tuple(p[:2]) for p, s in zip(line, _steps(line)) if s > at)]


# --------------------------------------------------------------------------- 3DEP


def dep_sampler(http: Http, batch: int = 250, workers: int = 4, saved: Optional[dict[str, float]] = None
                ) -> Callable[[list[tuple[float, float]]], list[Optional[float]]]:
    """Return z(points) -> elevations in ft NAVD88 (None where no data). Long lists go out in batches, `workers` at a
    time. saved: samples already taken ("lon,lat" -> ft), used and added to."""

    def z(points: list[tuple[float, float]]) -> list[Optional[float]]:
        if saved is None:
            return fetch(points)
        keys = [f"{p[0]:.6f},{p[1]:.6f}" for p in points]
        new = {k: p for k, p in zip(keys, points) if k not in saved}
        got = dict(zip(new, fetch(list(new.values()))))
        saved.update({k: round(v, 3) for k, v in got.items() if v is not None})
        return [saved.get(k) for k in keys]

    def fetch(points: list[tuple[float, float]]) -> list[Optional[float]]:
        def one(chunk: list[tuple[float, float]]) -> list[Optional[float]]:
            out: list[Optional[float]] = []
            d = http.post_json(f"{DEP}/getSamples", {
                "geometry": json.dumps({"points": [list(p) for p in chunk], "spatialReference": {"wkid": 4326}}),
                "geometryType": "esriGeometryMultipoint",
                "returnFirstValueOnly": "true",
                "interpolation": "RSP_BilinearInterpolation",
                "f": "json",
            })
            vals = {s["locationId"]: s.get("value") for s in d.get("samples", [])}
            for i in range(len(chunk)):
                v = vals.get(i)
                try:
                    v = float(v)
                    out.append(v / 0.3048 if v > -1000 else None)
                except (TypeError, ValueError):
                    out.append(None)
            return out

        chunks = [points[k:k + batch] for k in range(0, len(points), batch)]
        if len(chunks) < 2:
            return [v for c in chunks for v in one(c)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return [v for part in pool.map(one, chunks) for v in part]

    return z


# --------------------------------------------------------------------------- FEMA NFHL


def nfhl_query(http: Http, layer: int, **params) -> list[dict]:
    base = {"outFields": "*", "returnGeometry": "false", "f": "json", "inSR": 4326, "outSR": 4326,
            "spatialRel": "esriSpatialRelIntersects"}
    base.update(params)
    d = http.get_json(f"{NFHL}/{layer}/query", base)
    if "error" in d:
        raise RuntimeError(f"NFHL layer {layer}: {d['error']}")
    return d.get("features", [])


def nfhl_point(http: Http, layer: int, lon: float, lat: float, **params) -> list[dict]:
    return nfhl_query(http, layer, geometry=f"{lon},{lat}", geometryType="esriGeometryPoint", **params)


def feet(row: dict, key: str) -> float:
    """A level of FEMA's cross sections in feet. Their unit is feet nearly everywhere. Ringgold County in Iowa has meters, and 36 counties (December 2026) have "Miles": that is the unit of their stations, and their levels are in feet."""
    return float(row[key]) * (1.0 / 0.3048 if str(row.get("LEN_UNIT") or "").strip().upper() in ("METERS", "METER", "M") else 1.0)


def nfhl_cross_sections(http: Http, bbox: tuple[float, float, float, float], stream: Optional[str]) -> list[dict]:
    params = dict(geometry=",".join(f"{v:.6f}" for v in bbox), geometryType="esriGeometryEnvelope",
                  returnGeometry="true",
                  outFields="WTR_NM,XS_LTR,XS_LN_TYP,STREAM_STN,WSEL_REG,STRMBED_EL,V_DATUM,LEN_UNIT,SOURCE_CIT,DFIRM_ID")
    if stream:
        params["where"] = f"UPPER(WTR_NM) LIKE '%{stream.upper().replace(chr(39), '')}%'"
    return nfhl_query(http, 14, **params)


def epoch_ms_to_date(ms: Any) -> Optional[str]:
    try:
        return datetime.fromtimestamp(int(ms) / 1000, tz=timezone.utc).date().isoformat()
    except (TypeError, ValueError, OverflowError, OSError):
        return None
