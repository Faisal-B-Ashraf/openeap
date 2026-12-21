"""Official public data services used by the research stage.

  USGS NLDI (Network-Linked Data Index)  https://api.water.usgs.gov/nldi/
      NHDPlus reach at the dam, downstream flow path, dams up/downstream on the
      mainstem (geoconnex reference dams), USGS gages, upstream basin polygon.
  USGS 3DEP elevation ImageServer        https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer
      Bare-earth lidar samples (meters, NAVD88), batch multipoint.
  MRLC NLCD land cover (WCS)             https://www.mrlc.gov/geoserver/ows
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
from datetime import datetime, timezone
from typing import Any, Callable, Optional

import requests
import requests.adapters

NLDI = "https://api.water.usgs.gov/nldi/linked-data"
DEP = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer"
NFHL = "https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer"
UA = {"User-Agent": "OpenEAP (open-source dam EAP tool)"}


class _CompatAdapter(requests.adapters.HTTPAdapter):
    """TLS 1.2 with legacy server connect, certificate checks still on. Some government ArcGIS
    front ends drop OpenSSL 3 / TLS 1.3 handshakes from Python (SSLError UNEXPECTED_EOF) while
    browsers and Windows connect fine."""

    def init_poolmanager(self, *args, **kwargs):
        import ssl

        ctx = ssl.create_default_context()
        ctx.maximum_version = ssl.TLSVersion.TLSv1_2
        ctx.options |= getattr(ssl, "OP_LEGACY_SERVER_CONNECT", 0x4)
        kwargs["ssl_context"] = ctx
        return super().init_poolmanager(*args, **kwargs)


class Http:
    """JSON over HTTPS with one kept-alive session per run, retries for transient failures
    (timeouts, 5xx), and a TLS 1.2 fallback after an SSL handshake failure."""

    def __init__(self, timeout: float = 60.0, retries: int = 3, backoff_s: float = 2.0):
        self.timeout, self.retries, self.backoff_s = timeout, retries, backoff_s
        self.seen: list[str] = []
        self.session = requests.Session()
        self.session.headers.update(UA)
        self.compat: Optional[requests.Session] = None

    def _compat_session(self) -> requests.Session:
        if self.compat is None:
            self.compat = requests.Session()
            self.compat.headers.update(UA)
            self.compat.mount("https://", _CompatAdapter())
        return self.compat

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
                sess = self._compat_session()  # retry this host with the TLS 1.2 fallback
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

    def post_body(self, url: str, payload: dict) -> Any:
        """POST a JSON body (NRCS Soil Data Access) and return the JSON answer."""
        r = self._send("POST", url, json=payload)
        self.seen.append(url)
        return r.json()


# --------------------------------------------------------------------------- NLDI


def nldi_comid(http: Http, lon: float, lat: float) -> dict:
    d = http.get_json(f"{NLDI}/comid/position", {"f": "json", "coords": f"POINT({lon} {lat})"})
    f = d["features"][0]
    return {"comid": int(f["properties"]["identifier"]), "geometry": f["geometry"]}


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


# --------------------------------------------------------------------------- 3DEP


def dep_sampler(http: Http, batch: int = 250) -> Callable[[list[tuple[float, float]]], list[Optional[float]]]:
    """Return z(points) -> elevations in ft NAVD88 (None where no data)."""

    def z(points: list[tuple[float, float]]) -> list[Optional[float]]:
        out: list[Optional[float]] = []
        for k in range(0, len(points), batch):
            chunk = points[k:k + batch]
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
