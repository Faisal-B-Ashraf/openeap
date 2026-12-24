"""Area-weighted SCS curve number from official land cover and soils (no LLM).

  Land cover   MRLC National Land Cover Database (NLCD 2021, 30 m), WCS GetCoverage as a plain-text grid
               https://www.mrlc.gov/geoserver/ows
               When that server is down: USGS Annual NLCD (Collection 1) for the same year, WCS GetCoverage as a GeoTIFF
               https://dmsdata.cr.usgs.gov/geoserver/mrlc_Land-Cover-Native_conus_year_data/wcs
  Soil group   NRCS SSURGO hydrologic soil group through Soil Data Access (map unit at each point, then the
               dominant soil group of its components by percent)
               https://sdmdataaccess.sc.egov.usda.gov/Tabular/post.rest
  Curve number NRCS TR-55 Table 2-2 (config/curve_numbers.yaml, editable)

The basin is sampled on the same grid of points used for the land slope. At every point the NLCD class
and the soil group are read together, so the composite CN is a true area-weighted value (each point
stands for an equal share of the basin), not a product of separate percentages. Screening value: a
calibrated HEC-HMS model or a field land-use survey governs.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Optional

import yaml

MRLC_WCS = "https://www.mrlc.gov/geoserver/ows"
NLCD_COVERAGE = "mrlc_download__NLCD_2021_Land_Cover_L48"
NLCD_NAME = "NLCD 2021"
MRLC = (f"MRLC {NLCD_NAME}", f"{MRLC_WCS}?coverageId={NLCD_COVERAGE}")  # (source, address)
ANNUAL_WCS = "https://dmsdata.cr.usgs.gov/geoserver/mrlc_Land-Cover-Native_conus_year_data/wcs"
ANNUAL_COVERAGE = "mrlc_Land-Cover-Native_conus_year_data:Land-Cover-Native_conus_year_data"
ANNUAL = ("USGS Annual NLCD 2021 (Collection 1)", f"{ANNUAL_WCS}?coverage={ANNUAL_COVERAGE}")
ANNUAL_NONE = 250  # its "no data"
SDA = "https://sdmdataaccess.sc.egov.usda.gov/Tabular/post.rest"
HSG = ("A", "B", "C", "D")
TILE_DEG = 0.25  # one WCS request per tile; a 0.1 degree box is ~0.4 MB of text


@lru_cache(maxsize=1)
def cn_table() -> dict:
    return yaml.safe_load(resources.files("openeap.config").joinpath("curve_numbers.yaml").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------- NLCD


@dataclass
class ClassGrid:
    """A WCS grid: absolute pixel indices (col0, row0) and the pixel-center affine."""

    col0: int
    row0: int
    a: float  # lon = a * col + b
    b: float
    c: float  # lat = c * row + d
    d: float
    rows: list[list[int]]
    source: tuple[str, str] = MRLC

    def at(self, lon: float, lat: float) -> Optional[int]:
        col = int(round((lon - self.b) / self.a)) - self.col0
        row = int(round((lat - self.d) / self.c)) - self.row0
        if 0 <= row < len(self.rows) and 0 <= col < len(self.rows[row]):
            v = self.rows[row][col]
            return v or None  # 0 is no data
        return None


def parse_wcs_text(text: str) -> ClassGrid:
    """Parse GeoServer's WCS 'text/plain' coverage: header (Grid range, Grid to world affine), then the values."""
    m = re.search(r"Grid range: GeneralGridEnvelope\[(\d+)\.\.(\d+), (\d+)\.\.(\d+)\]", text)
    if not m:
        raise ValueError("not a WCS text grid (no Grid range)")
    col0, col1, row0, row1 = map(int, m.groups())

    def param(name: str) -> float:
        p = re.search(rf'PARAMETER\["{name}", ([-0-9.eE]+)\]', text)
        if not p:
            raise ValueError(f"WCS text grid without {name}")
        return float(p.group(1))

    a, b, c, d = param("elt_0_0"), param("elt_0_2"), param("elt_1_1"), param("elt_1_2")
    body = text.split("Band 0:", 1)[1] if "Band 0:" in text else ""
    rows = [[int(float(v)) for v in ln.split()] for ln in body.strip().splitlines() if ln.strip()]
    if len(rows) != row1 - row0 + 1:
        raise ValueError(f"WCS grid has {len(rows)} rows, header says {row1 - row0 + 1}")
    return ClassGrid(col0, row0, a, b, c, d, rows)


def nlcd_grid(http, bbox: tuple[float, float, float, float]) -> ClassGrid:
    x0, y0, x1, y1 = bbox
    params = [("service", "WCS"), ("version", "2.0.1"), ("request", "GetCoverage"), ("coverageId", NLCD_COVERAGE),
              ("format", "text/plain"), ("subset", f"Lat({y0:.6f},{y1:.6f})"), ("subset", f"Long({x0:.6f},{x1:.6f})"),
              ("subsettingCrs", "http://www.opengis.net/def/crs/EPSG/0/4326")]
    return parse_wcs_text(http.get_text(MRLC_WCS, params))


def annual_grid(http, bbox: tuple[float, float, float, float]) -> ClassGrid:
    """The same from USGS's own server. It answers with a GeoTIFF, somewhat larger than the box."""
    from rasterio.io import MemoryFile

    d = 1 / 3600  # about 30 m
    raw = http.get_bytes(ANNUAL_WCS, [("service", "WCS"), ("version", "1.0.0"), ("request", "GetCoverage"), ("coverage", ANNUAL_COVERAGE),
                                      ("crs", "EPSG:4326"), ("response_crs", "EPSG:4326"), ("bbox", ",".join(f"{v:.6f}" for v in bbox)),
                                      ("resx", f"{d:.12f}"), ("resy", f"{d:.12f}"), ("format", "GeoTIFF"), ("time", "2021-01-01T00:00:00.000Z")])
    if raw[:2] not in (b"II", b"MM"):
        raise ValueError(f"not a GeoTIFF: {raw[:150].decode(errors='replace')}")
    with MemoryFile(raw) as m, m.open() as f:
        z, t = f.read(1), f.transform
    z[z == ANNUAL_NONE] = 0
    return ClassGrid(0, 0, t.a, t.c + t.a / 2, t.e, t.f + t.e / 2, z.tolist(), ANNUAL)


def class_grid(http, bbox: tuple[float, float, float, float]) -> ClassGrid:
    """The land cover of a box: MRLC's NLCD, or USGS's Annual NLCD when that server is down. `source` says which."""
    try:
        return nlcd_grid(http, bbox)
    except AttributeError:  # no web access in this run
        raise
    except Exception as e:  # noqa: BLE001
        try:
            return annual_grid(http, bbox)
        except Exception:  # noqa: BLE001 (both down: the first one's error says more)
            raise e from None


def nlcd_at(http, points: list[tuple[float, float]], margin: float = 0.002, used: Optional[dict[str, str]] = None) -> list[Optional[int]]:
    """NLCD class at each point, fetching one grid per tile of at most TILE_DEG that holds points. `used` gets each source and its address."""
    tiles: dict[tuple[int, int], list[int]] = {}
    for i, (x, y) in enumerate(points):
        tiles.setdefault((math.floor(x / TILE_DEG), math.floor(y / TILE_DEG)), []).append(i)
    out: list[Optional[int]] = [None] * len(points)
    for idx in tiles.values():
        xs, ys = [points[i][0] for i in idx], [points[i][1] for i in idx]
        g = class_grid(http, (min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin))
        if used is not None:
            used[g.source[0]] = g.source[1]
        for i in idx:
            out[i] = g.at(*points[i])
    return out


# ---------------------------------------------------------------------------- soils


def _rows(answer: dict) -> list[dict]:
    t = (answer or {}).get("Table") or []
    if not t:
        return []
    head = t[0]
    return [dict(zip(head, r)) for r in t[1:]]


def soil_groups_at(http, points: list[tuple[float, float]], batch: int = 150) -> list[Optional[str]]:
    """Dominant-condition hydrologic soil group (A, B, C, D or a dual group) of the SSURGO map unit at each point."""
    mukey: dict[int, str] = {}
    for s in range(0, len(points), batch):
        q = " UNION ALL ".join(
            f"SELECT {i} AS id, mukey FROM SDA_Get_Mukey_from_intersection_with_WktWgs84('point({x:.6f} {y:.6f})')"
            for i, (x, y) in enumerate(points[s:s + batch], start=s))
        for r in _rows(http.post_body(SDA, {"format": "JSON+COLUMNNAME", "query": q})):
            mukey.setdefault(int(r["id"]), str(r["mukey"]))
    keys = sorted(set(mukey.values()))
    group: dict[str, Optional[str]] = {}
    if keys:
        q = "SELECT mukey, comppct_r, hydgrp FROM component WHERE mukey IN (" + ",".join(f"'{k}'" for k in keys) + ")"
        share: dict[str, Counter] = {}
        for r in _rows(http.post_body(SDA, {"format": "JSON+COLUMNNAME", "query": q})):
            if r.get("hydgrp"):
                share.setdefault(str(r["mukey"]), Counter())[str(r["hydgrp"]).upper()] += float(r.get("comppct_r") or 0)
        group = {k: (share[k].most_common(1)[0][0] if k in share else None) for k in keys}
    return [group.get(mukey.get(i, "")) for i in range(len(points))]


# ---------------------------------------------------------------------------- curve number


@dataclass
class CompositeCN:
    cn: float
    points: int
    land_cover_pct: dict[str, float]
    soil_group_pct: dict[str, float]
    assumed_soil_pct: float  # share of land points with no SSURGO soil group (given `missing_soil_group`)
    skipped: int  # points with no land cover (outside NLCD coverage)
    dual_pct: dict[str, float] = None  # type: ignore[assignment]  # share of land points in each dual group (A/D ...)

    def summary(self) -> str:
        lc = ", ".join(f"{k} {v:.0f}%" for k, v in sorted(self.land_cover_pct.items(), key=lambda kv: -kv[1]) if v >= 1)
        sg = ", ".join(f"{k} {v:.0f}%" for k, v in self.soil_group_pct.items() if v >= 1)
        miss = cn_table().get("missing_soil_group", "D")
        extra = f"; {self.assumed_soil_pct:.0f}% of land points had no SSURGO soil group and use {miss}" if self.assumed_soil_pct >= 1 else ""
        dual = ", ".join(f"{k} {v:.0f}%" for k, v in sorted((self.dual_pct or {}).items()) if v >= 1)
        if dual:
            how = "D (undrained, the NRCS rule for land that is not artificially drained)" if _dual_mode() == "undrained" \
                else "their drained group"
            extra += f"; dual soil groups {dual} are taken as {how}"
        return f"land cover {lc}; soil groups {sg}{extra}"


def _dual_mode() -> str:
    return str(cn_table().get("dual_soil_groups", "undrained"))


def _group(hsg: Optional[str], missing: str) -> tuple[str, bool]:
    if not hsg:
        return missing, True
    h = hsg.upper().replace(" ", "")
    if "/" in h:  # dual group A/D, B/D, C/D: first letter drained, second undrained (NRCS NEH 630 Ch. 7)
        return (h.split("/")[-1] if _dual_mode() == "undrained" else h.split("/")[0]), False
    return (h if h in HSG else missing), h not in HSG


def composite_cn(classes: list[Optional[int]], groups: list[Optional[str]]) -> CompositeCN:
    t = cn_table()
    missing = t.get("missing_soil_group", "D")
    table = {int(k): v for k, v in t["classes"].items()}
    cns, lc, sg, dual = [], Counter(), Counter(), Counter()
    assumed = skipped = land = 0
    for cl, hsg in zip(classes, groups):
        if cl is None or cl not in table:
            skipped += 1
            continue
        g, was_missing = _group(hsg, missing)
        lc[table[cl]["name"]] += 1
        if cl not in (11, 12):
            land += 1
            sg[g] += 1
            if hsg and "/" in hsg:
                dual[hsg.upper().replace(" ", "")] += 1
            assumed += was_missing
        cns.append(table[cl]["cn"][HSG.index(g)])
    if not cns:
        raise ValueError("no NLCD land cover at the sample points")
    n = len(cns)
    return CompositeCN(
        cn=round(sum(cns) / n, 1), points=n,
        land_cover_pct={k: 100.0 * v / n for k, v in lc.items()},
        soil_group_pct={k: 100.0 * sg[k] / max(land, 1) for k in HSG if sg[k]},
        assumed_soil_pct=100.0 * assumed / max(land, 1), skipped=skipped,
        dual_pct={k: 100.0 * v / max(land, 1) for k, v in dual.items()})
