"""Downstream locations from official open data, inside a screening flood corridor.

An EAP lists the places a breach flood reaches: road and rail crossings, buildings and critical
facilities. Before the HEC-RAS model exists, OpenEAP finds them in a screening corridor:

1. Cross sections of USGS 3DEP lidar across the NHDPlus flow path below the dam (every 0.25 mi for the
   first 3 mi, then every 0.5 mi), each 8,000 ft wide.
2. At each section, the Manning normal depth for the screening breach peak (the largest of the
   Froehlich 1995a, MacDonald & Langridge-Monopolis 1984 and USBR 1982 peak-flow regressions with the
   pool at the top of dam and the maximum storage), with n = 0.08 and the slope of the lidar low points.
   The peak is not attenuated downstream and lidar sees water surfaces, not the channel below them,
   so the corridor is wider and deeper than the breach flood: it is for finding places, and the
   HEC-RAS inundation boundary decides which of them flood.
3. Road and rail crossings of the flow path (U.S. Census TIGER/Line roads and railroads, with the National
   Bridge Inventory bridge at each), buildings (FEMA USA Structures, with occupancy and population; ground
   from 3DEP at each) and critical facilities (USGS National Structures Dataset: schools, colleges,
   hospitals, fire/EMS, police, prisons, post offices, town halls, courthouses, campgrounds) inside the
   corridor. Buildings are grouped by half mile and bank.
"""

from __future__ import annotations

import json
import math
from typing import Any, Callable, Optional

import numpy as np

from . import sources as S

TIGER = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Transportation/MapServer"
ROAD_LAYERS = {2: "road", 6: "road", 8: "road", 9: "railroad"}  # primary, secondary (finest), local roads; railroads
ROAD_MTFCC = {"S1100", "S1200", "S1400", "S1500", "S1630"}  # public roads and ramps; not driveways, alleys, paths
USA_STRUCTURES = "https://services2.arcgis.com/FiaPA4ga0iQKduv3/ArcGIS/rest/services/USA_Structures_View/FeatureServer/0"
NSD = "https://carto.nationalmap.gov/arcgis/rest/services/structures/MapServer"
FACILITY_LAYERS = {  # USGS National Structures Dataset theme layers (Features group)
    58: "school", 56: "college", 57: "school", 49: "hospital", 50: "ambulance service", 51: "fire/EMS station",
    53: "police", 54: "prison", 38: "post office", 39: "town hall", 40: "courthouse", 60: "campground",
}
NBI = "https://services.arcgis.com/xOi1kZaI0eWDREZv/arcgis/rest/services/NTAD_National_Bridge_Inventory/FeatureServer/0"
MANNING_N = 0.08
HALF_WIDTH_FT = 4000.0
STEP_FT = 100.0
MIN_SLOPE = 0.0005
BIN_MI = 0.5
FT_PER_MI = 5280.0


# ------------------------------------------------------------------ geometry on a local plane (ft)

class Frame:
    def __init__(self, lon0: float, lat0: float):
        self.lon0, self.lat0 = lon0, lat0
        self.kx = 111_320.0 * math.cos(math.radians(lat0)) / 0.3048
        self.ky = 111_320.0 / 0.3048

    def xy(self, pts) -> np.ndarray:
        a = np.asarray(pts, float).reshape(-1, 2)
        return np.column_stack(((a[:, 0] - self.lon0) * self.kx, (a[:, 1] - self.lat0) * self.ky))

    def lonlat(self, xy) -> np.ndarray:
        a = np.asarray(xy, float).reshape(-1, 2)
        return np.column_stack((a[:, 0] / self.kx + self.lon0, a[:, 1] / self.ky + self.lat0))


def _stations(line_xy: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line_xy, axis=0).T))])


def project(points_xy: np.ndarray, line_xy: np.ndarray, sta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(station along the line, signed offset: + left bank looking downstream) for each point, in ft."""
    a, b = line_xy[:-1], line_xy[1:]
    d = b - a
    L2 = np.maximum((d ** 2).sum(1), 1e-9)
    out_s, out_o = np.empty(len(points_xy)), np.empty(len(points_xy))
    for k in range(0, len(points_xy), 2000):
        p = points_xy[k:k + 2000, None, :]
        t = np.clip(((p - a) * d).sum(2) / L2, 0.0, 1.0)
        q = a + t[..., None] * d
        dist = np.hypot(*(p - q).transpose(2, 0, 1))
        j = dist.argmin(1)
        r = np.arange(len(j))
        cross = d[j, 0] * (p[r, 0, 1] - a[j, 1]) - d[j, 1] * (p[r, 0, 0] - a[j, 0])
        out_s[k:k + 2000] = sta[j] + t[r, j] * np.sqrt(L2[j])
        out_o[k:k + 2000] = np.sign(cross) * dist[r, j]
    return out_s, out_o


def _point_at(line_xy: np.ndarray, sta: np.ndarray, s: float) -> tuple[np.ndarray, np.ndarray]:
    """Point and unit downstream direction at station s (direction over +-300 ft)."""
    x, y = np.interp(s, sta, line_xy[:, 0]), np.interp(s, sta, line_xy[:, 1])
    s0, s1 = max(s - 300.0, 0.0), min(s + 300.0, sta[-1])
    d = np.array([np.interp(s1, sta, line_xy[:, 0]) - np.interp(s0, sta, line_xy[:, 0]),
                  np.interp(s1, sta, line_xy[:, 1]) - np.interp(s0, sta, line_xy[:, 1])])
    n = np.hypot(*d)
    return np.array([x, y]), (d / n if n > 0 else np.array([0.0, -1.0]))


# ------------------------------------------------------------------ screening flood

def screening_peak_cfs(height_ft: float, storage_acft: float) -> tuple[float, str]:
    """The largest of the breach peak-flow regressions, pool at the top of dam: (cfs, which one)."""
    from ..breach import BreachInputs, peak_flow_regressions

    reg = peak_flow_regressions(BreachInputs(mode="overtopping", hw_ft=height_ft, hb_ft=height_ft,
                                             vw_acft=storage_acft, crest_length_ft=max(height_ft * 5, 100.0)))
    k = max(reg, key=lambda k: reg[k]["qp_cfs"])
    return float(reg[k]["qp_cfs"]), reg[k]["reference"]


def normal_wse(off: np.ndarray, z: np.ndarray, ich: int, q_cfs: float, slope: float, n: float = MANNING_N) -> dict:
    """Water surface for q at Manning normal depth on one lidar section (contiguous wetted run around ich)."""
    def wetted(w):
        wet = z < w
        lo = hi = ich
        while lo > 0 and wet[lo - 1]:
            lo -= 1
        while hi < len(z) - 1 and wet[hi + 1]:
            hi += 1
        return lo, hi

    def flow(w):
        lo, hi = wetted(w)
        if hi <= lo:
            return 0.0, lo, hi
        dz = np.clip(w - z[lo:hi + 1], 0.0, None)
        A = float(np.trapezoid(dz, off[lo:hi + 1]))
        P = float(np.hypot(np.diff(off[lo:hi + 1]), np.diff(z[lo:hi + 1])).sum())
        if A <= 0 or P <= 0:
            return 0.0, lo, hi
        return 1.486 / n * A * (A / P) ** (2 / 3) * math.sqrt(slope), lo, hi

    z0 = float(z[ich])
    w_lo, w_hi = z0, z0 + 10.0
    while flow(w_hi)[0] < q_cfs and w_hi < z0 + 400.0:
        w_hi = z0 + 2 * (w_hi - z0)
    for _ in range(40):
        w = 0.5 * (w_lo + w_hi)
        if flow(w)[0] < q_cfs:
            w_lo = w
        else:
            w_hi = w
    _, lo, hi = flow(w_hi)

    def edge(i, j):  # interpolate where the ground rises through the water surface, between points i (wet) and j
        if j < 0 or j >= len(z):
            return float(off[i]), False
        f = (w_hi - z[i]) / (z[j] - z[i]) if z[j] != z[i] else 0.0
        return float(off[i] + f * (off[j] - off[i])), True

    right, rb = edge(lo, lo - 1)  # offsets run from right bank (-) to left bank (+)
    left, lb = edge(hi, hi + 1)
    return {"wse_ft": round(w_hi, 2), "depth_ft": round(w_hi - z0, 2), "left_ft": round(left, 0), "right_ft": round(-right, 0),
            "bounded": rb and lb}


def screening_flood(sampler: Callable, line: list, dam_lon: float, dam_lat: float, q_cfs: float,
                    reach_mi: float = 15.0) -> dict[str, Any]:
    """Lidar sections across the flow path below the dam, each with the normal-depth water surface for q_cfs."""
    fr = Frame(dam_lon, dam_lat)
    lxy = fr.xy(line)
    sta = _stations(lxy)
    s_dam, _ = project(fr.xy([(dam_lon, dam_lat)]), lxy, sta)
    s0 = float(s_dam[0])
    end = min(sta[-1], s0 + reach_mi * FT_PER_MI)
    rms, s = [], s0 + 0.1 * FT_PER_MI
    while s < end:
        rms.append(s)
        s += (0.25 if s - s0 < 3 * FT_PER_MI else 0.5) * FT_PER_MI
    offs = np.arange(-HALF_WIDTH_FT, HALF_WIDTH_FT + 1, STEP_FT)
    pts, frames = [], []
    for s in rms:
        c, d = _point_at(lxy, sta, s)
        left = np.array([-d[1], d[0]])  # left bank looking downstream
        xy = c + offs[:, None] * left
        frames.append((c, left))
        pts += [tuple(p) for p in fr.lonlat(xy)]
    zs = sampler(pts)
    m = len(offs)
    raw = []
    for i, s in enumerate(rms):
        z = np.array([v if v is not None else np.nan for v in zs[i * m:(i + 1) * m]], float)
        if np.isnan(z).mean() > 0.2:
            continue
        z = np.where(np.isnan(z), np.nanmax(z), z)
        mid = m // 2
        w = int(300 / STEP_FT)
        ich = mid - w + int(np.argmin(z[mid - w:mid + w + 1]))
        raw.append((s, z, ich))
    if len(raw) < 2:
        raise ValueError("lidar returned too few cross sections below the dam")
    st = np.array([r[0] for r in raw])
    zmin = np.array([r[1][r[2]] for r in raw])
    sections = []
    for k, (s, z, ich) in enumerate(raw):
        near = np.abs(st - s) <= FT_PER_MI
        slope = MIN_SLOPE
        if near.sum() >= 3:
            slope = max(-np.polyfit(st[near], zmin[near], 1)[0], MIN_SLOPE)
        r = normal_wse(offs, z, ich, q_cfs, slope)
        c, left = frames[rms.index(s)]
        lpt, rpt = fr.lonlat([c + r["left_ft"] * left, c - r["right_ft"] * left])
        sections.append({"river_mile": round((s - s0) / FT_PER_MI, 2), "station_ft": round(s - s0, 1),
                         "ground_ft": round(float(z[ich]), 2), "slope": round(float(slope), 5), **r,
                         "left_edge": [round(float(v), 6) for v in lpt], "right_edge": [round(float(v), 6) for v in rpt]})
    return {"q_cfs": round(q_cfs), "manning_n": MANNING_N, "half_width_ft": HALF_WIDTH_FT, "sections": sections}


def corridor_polygon(flood: dict) -> dict:
    """GeoJSON polygon through the section edges (left bank down, right bank back up)."""
    secs = flood["sections"]
    ring = [s["left_edge"] for s in secs] + [s["right_edge"] for s in reversed(secs)]
    return {"type": "Polygon", "coordinates": [ring + [ring[0]]]}


class Corridor:
    """Point-in-corridor test: station and signed offset on the flow path against the interpolated sections."""

    def __init__(self, flood: dict, line: list, dam_lon: float, dam_lat: float):
        self.fr = Frame(dam_lon, dam_lat)
        self.lxy = self.fr.xy(line)
        self.sta = _stations(self.lxy)
        self.s0 = float(project(self.fr.xy([(dam_lon, dam_lat)]), self.lxy, self.sta)[0][0])
        secs = flood["sections"]
        self.s = np.array([x["station_ft"] for x in secs]) + self.s0
        self.wse = np.array([x["wse_ft"] for x in secs])
        self.left = np.array([x["left_ft"] for x in secs])
        self.right = np.array([x["right_ft"] for x in secs])

    def locate(self, lonlat) -> tuple[np.ndarray, np.ndarray]:
        return project(self.fr.xy(lonlat), self.lxy, self.sta)

    def test(self, lonlat, ground_ft=None, margin_ft: float = 200.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(inside, river mile, offset ft (+ left), depth of the screening water surface over the ground, ft)."""
        s, o = self.locate(lonlat)
        inside_reach = (s >= self.s[0] - 0.1 * FT_PER_MI) & (s <= self.s[-1])
        wse = np.interp(s, self.s, self.wse)
        lim = np.where(o >= 0, np.interp(s, self.s, self.left), np.interp(s, self.s, self.right)) + margin_ft
        ok = inside_reach & (np.abs(o) <= lim)
        depth = np.full(len(s), np.nan)
        if ground_ft is not None:
            g = np.array([np.nan if v is None else v for v in ground_ft], float)
            depth = wse - g
            ok &= ~(depth < 0)  # unknown ground passes on the lateral test alone
        return ok, (s - self.s0) / FT_PER_MI, o, depth

    def bbox_chunks(self, per: int = 2, pad_ft: float = 300.0, flood: Optional[dict] = None) -> list[tuple]:
        secs = flood["sections"] if flood else []
        out = []
        for k in range(0, max(len(secs) - 1, 1), per):
            grp = secs[k:k + per + 1]
            xs = [p for s in grp for p in (s["left_edge"][0], s["right_edge"][0])]
            ys = [p for s in grp for p in (s["left_edge"][1], s["right_edge"][1])]
            px, py = pad_ft / self.fr.kx, pad_ft / self.fr.ky
            out.append((min(xs) - px, min(ys) - py, max(xs) + px, max(ys) + py))
        return out


# ------------------------------------------------------------------ official layers

def _arcgis(http: S.Http, url: str, params: dict, post: bool = False) -> list[dict]:
    """All features of an ArcGIS REST query, page by page."""
    out, offset = [], 0
    while True:
        p = {"f": "json", "inSR": 4326, "outSR": 4326, "spatialRel": "esriSpatialRelIntersects", **params,
             "resultOffset": offset}
        d = http.post_json(f"{url}/query", p) if post else http.get_json(f"{url}/query", p)
        if "error" in d:
            raise RuntimeError(f"{url}: {d['error']}")
        feats = d.get("features", [])
        out += feats
        if not d.get("exceededTransferLimit") or not feats:
            return out
        offset += len(feats)


def _attr(f: dict, *names) -> Any:
    a = {k.lower(): v for k, v in (f.get("attributes") or {}).items()}
    for n in names:
        v = a.get(n.lower())
        if v not in (None, "", " "):
            return v
    return None


def _segment_hits(p: np.ndarray, q: np.ndarray, a: np.ndarray, b: np.ndarray) -> list[tuple[int, float]]:
    """Intersections of segment p-q with polyline segments a[i]-b[i]: (index, fraction along a-b)."""
    r, s = q - p, b - a
    den = r[0] * s[:, 1] - r[1] * s[:, 0]
    ok = np.abs(den) > 1e-9
    ap = a - p
    t = np.where(ok, (ap[:, 0] * s[:, 1] - ap[:, 1] * s[:, 0]) / np.where(ok, den, 1), -1)
    u = np.where(ok, (ap[:, 0] * r[1] - ap[:, 1] * r[0]) / np.where(ok, den, 1), -1)
    hit = ok & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    return [(int(i), float(u[i])) for i in np.nonzero(hit)[0]]


def crossings(http: S.Http, line: list, dam_lon: float, dam_lat: float, reach_mi: float) -> list[dict]:
    """Road and rail crossings of the flow path below the dam (Census TIGER/Line), by river mile."""
    fr = Frame(dam_lon, dam_lat)
    lxy = fr.xy(line)
    sta = _stations(lxy)
    s0 = float(project(fr.xy([(dam_lon, dam_lat)]), lxy, sta)[0][0])
    step = max(1, len(line) // 1500)
    path = [list(map(float, p)) for p in line[::step]] + ([list(map(float, line[-1]))] if (len(line) - 1) % step else [])
    geom = json.dumps({"paths": [path], "spatialReference": {"wkid": 4326}})
    a, b = lxy[:-1], lxy[1:]
    found: list[dict] = []
    for layer, kind in ROAD_LAYERS.items():
        feats = _arcgis(http, f"{TIGER}/{layer}", {"geometry": geom, "geometryType": "esriGeometryPolyline",
                                                   "outFields": "*", "returnGeometry": "true"}, post=True)
        for f in feats:
            mtfcc = str(_attr(f, "MTFCC") or "")
            if kind == "road" and mtfcc and mtfcc not in ROAD_MTFCC:
                continue
            name = _attr(f, "NAME", "FULLNAME", "BASENAME") or ("Railroad" if kind == "railroad" else "Unnamed road")
            for part in (f.get("geometry") or {}).get("paths") or []:
                rxy = fr.xy([p[:2] for p in part])
                for p, q in zip(rxy[:-1], rxy[1:]):
                    for i, u in _segment_hits(p, q, a, b):
                        s = sta[i] + u * math.hypot(*(b[i] - a[i]))
                        rm = (s - s0) / FT_PER_MI
                        if 0.02 < rm <= reach_mi:
                            lon, lat = fr.lonlat(a[i] + u * (b[i] - a[i]))[0]
                            found.append({"name": f"{str(name).strip()} {'rail ' if kind == 'railroad' else ''}crossing",
                                          "kind": f"{kind} crossing", "river_mile": round(rm, 2),
                                          "latitude": round(float(lat), 6), "longitude": round(float(lon), 6),
                                          "mtfcc": mtfcc or None})
    found.sort(key=lambda c: c["river_mile"])
    out: list[dict] = []
    for c in found:  # the same road crossing twice within 300 ft (divided lanes, layers that overlap) is one crossing
        if any(o["name"] == c["name"] and abs(o["river_mile"] - c["river_mile"]) * FT_PER_MI < 300 for o in out):
            continue
        out.append(c)
    return out


def buildings(http: S.Http, cor: Corridor, flood: dict, sampler: Optional[Callable] = None) -> list[dict]:
    """FEMA USA Structures in the corridor, with the screening depth over the ground at each one (the service's
    lowest adjacent grade when it has one, else 3DEP bare earth at the building)."""
    seen, rows = set(), []
    fields = "OBJECTID,BUILD_ID,OCC_CLS,PRIM_OCC,PROP_ADDR,PROP_CITY,LATITUDE,LONGITUDE,L_ADJ_ELEV,POP_MEDIAN"
    for bb in cor.bbox_chunks(flood=flood):
        for f in _arcgis(http, USA_STRUCTURES, {"geometry": ",".join(f"{v:.6f}" for v in bb),
                                                "geometryType": "esriGeometryEnvelope", "outFields": fields,
                                                "returnGeometry": "false", "resultRecordCount": 2000}):
            oid = _attr(f, "OBJECTID", "BUILD_ID")
            lat, lon = _attr(f, "LATITUDE"), _attr(f, "LONGITUDE")
            if oid in seen or lat is None or lon is None:
                continue
            seen.add(oid)
            elev = _attr(f, "L_ADJ_ELEV")
            rows.append({"lon": float(lon), "lat": float(lat), "occ": _attr(f, "OCC_CLS") or "Unclassified",
                         "prim": _attr(f, "PRIM_OCC"), "addr": _attr(f, "PROP_ADDR"), "city": _attr(f, "PROP_CITY"),
                         "ground_ft": float(elev) / 0.3048 if elev not in (None, "") and float(elev) > -100 else None,
                         "pop": _attr(f, "POP_MEDIAN")})
    if not rows:
        return []
    near, _, _, _ = cor.test([(r["lon"], r["lat"]) for r in rows])
    rows = [r for r, k in zip(rows, near) if k]
    if not rows:
        return []
    need = [i for i, r in enumerate(rows) if r["ground_ft"] is None]
    if sampler and need:
        zs = sampler([(rows[i]["lon"], rows[i]["lat"]) for i in need])
        for i, z in zip(need, zs):
            rows[i]["ground_ft"] = z
    ok, rm, off, depth = cor.test([(r["lon"], r["lat"]) for r in rows], [r["ground_ft"] for r in rows])
    out = []
    for r, k, m, o, dp in zip(rows, ok, rm, off, depth):
        if k:
            out.append({**r, "river_mile": float(m), "offset_ft": float(o), "depth_ft": None if np.isnan(dp) else float(dp)})
    return out


def group_buildings(bldgs: list[dict]) -> list[dict]:
    """One location per half mile and bank: counts by occupancy, the lowest building as its point."""
    groups: dict[tuple, list] = {}
    for b in bldgs:
        groups.setdefault((int(b["river_mile"] // BIN_MI), "left" if b["offset_ft"] >= 0 else "right"), []).append(b)
    out = []
    for (k, side), bs in sorted(groups.items()):
        lo = max(bs, key=lambda b: (b["depth_ft"] if b["depth_ft"] is not None else -1e9, -abs(b["offset_ft"])))
        occ: dict[str, int] = {}
        for b in bs:
            occ[b["occ"]] = occ.get(b["occ"], 0) + 1
        mix = ", ".join(f"{n} {c.lower()}" for c, n in sorted(occ.items(), key=lambda kv: -kv[1]))
        pop = sum(int(b["pop"]) for b in bs if b.get("pop") not in (None, ""))
        where = ", ".join(x for x in (lo.get("addr"), lo.get("city")) if x)
        a, b_ = k * BIN_MI, (k + 1) * BIN_MI
        low = (f"lowest{' at ' + where if where else ''}: {lo['depth_ft']:.1f} ft under the screening water surface"
               if lo["depth_ft"] is not None else (f"lowest at {where}" if where else ""))
        out.append({
            "name": f"Buildings RM {a:g}-{b_:g} {side} bank",
            "kind": "buildings", "river_mile": round(lo["river_mile"], 2),
            "latitude": round(lo["lat"], 6), "longitude": round(lo["lon"], 6),
            "count": len(bs), "population": pop or None,
            "note": "; ".join(x for x in (f"{len(bs)} buildings: {mix}", f"about {pop} people" if pop else "", low) if x),
        })
    return out


def facilities(http: S.Http, cor: Corridor, flood: dict, sampler: Optional[Callable] = None) -> list[dict]:
    """Critical facilities (USGS National Structures Dataset) in the corridor."""
    secs = flood["sections"]
    xs = [p for s in secs for p in (s["left_edge"][0], s["right_edge"][0])]
    ys = [p for s in secs for p in (s["left_edge"][1], s["right_edge"][1])]
    bb = ",".join(f"{v:.6f}" for v in (min(xs) - 0.005, min(ys) - 0.005, max(xs) + 0.005, max(ys) + 0.005))
    pts, rows, seen = [], [], set()
    for layer, kind in FACILITY_LAYERS.items():
        for f in _arcgis(http, f"{NSD}/{layer}", {"geometry": bb, "geometryType": "esriGeometryEnvelope",
                                                 "outFields": "objectid,permanent_identifier,name,fcode,address,city",
                                                 "returnGeometry": "true"}):
            g = f.get("geometry") or {}
            key = _attr(f, "permanent_identifier") or (layer, _attr(f, "objectid"))
            if g.get("x") is None or key in seen:
                continue
            seen.add(key)
            pts.append((float(g["x"]), float(g["y"])))
            rows.append((kind, f))
    if not rows:
        return []
    near, _, _, _ = cor.test(pts)
    keep = [i for i, k in enumerate(near) if k]
    if not keep:
        return []
    pts, rows = [pts[i] for i in keep], [rows[i] for i in keep]
    ground = sampler(pts) if sampler else None
    ok, rm, off, depth = cor.test(pts, ground)
    out = []
    for (kind, f), (lon, lat), k, m, dp in zip(rows, pts, ok, rm, depth):
        if not k:
            continue
        name = _attr(f, "name") or kind.title()
        where = ", ".join(x for x in (_attr(f, "address"), _attr(f, "city")) if x)
        out.append({"name": str(name).strip(), "kind": kind, "river_mile": round(float(m), 2),
                    "latitude": round(lat, 6), "longitude": round(lon, 6),
                    "note": "; ".join(x for x in (where, f"{dp:.1f} ft under the screening water surface"
                                                  if not np.isnan(dp) else "") if x)})
    return sorted(out, key=lambda x: x["river_mile"])


def bridges(http: S.Http, cor: Corridor, flood: dict, crossings_: list[dict]) -> list[dict]:
    """National Bridge Inventory bridges over the waterway: added to the matching road crossing, or listed on their
    own when they are on the flow path and TIGER has no crossing there."""
    out = []
    seen = set()
    for bb in cor.bbox_chunks(per=4, flood=flood):
        for f in _arcgis(http, NBI, {"geometry": ",".join(f"{v:.6f}" for v in bb),
                                     "geometryType": "esriGeometryEnvelope", "returnGeometry": "true",
                                     "outFields": "STRUCTURE_NUMBER_008,FACILITY_CARRIED_007,FEATURES_DESC_006A,"
                                                  "YEAR_BUILT_027,ADT_029,SERVICE_UND_042B,MIN_VERT_CLR_010"}):
            g = f.get("geometry") or {}
            num = str(_attr(f, "STRUCTURE_NUMBER_008") or "").strip()
            if g.get("x") is None or num in seen or str(_attr(f, "SERVICE_UND_042B") or "").strip() not in ("5", "6", "7", "8", "9"):
                continue  # 5-9: the bridge spans a waterway
            seen.add(num)
            out.append({"lon": float(g["x"]), "lat": float(g["y"]), "number": num,
                        "carries": str(_attr(f, "FACILITY_CARRIED_007") or "").strip().strip("'"),
                        "over": str(_attr(f, "FEATURES_DESC_006A") or "").strip().strip("'"),
                        "year": _attr(f, "YEAR_BUILT_027"), "adt": _attr(f, "ADT_029")})
    if not out:
        return []
    _, rm, off, _ = cor.test([(b["lon"], b["lat"]) for b in out])
    extra = []
    for b, m, o in zip(out, rm, off):
        if abs(o) > 300 or m <= 0.02 or m > cor.s[-1] / FT_PER_MI:
            continue
        note = (f"NBI bridge {b['number']} carrying {b['carries']} over {b['over']}"
                + (f", built {b['year']}" if b["year"] else "") + (f", {int(b['adt']):,} vehicles/day" if b["adt"] else ""))
        match = min(crossings_, key=lambda c: abs(c["river_mile"] - m), default=None)
        if match and abs(match["river_mile"] - m) * FT_PER_MI <= 500 and match["kind"] == "road crossing":
            match["note"] = "; ".join(x for x in (match.get("note"), note) if x)
        else:
            extra.append({"name": f"{b['carries'] or b['number']} bridge", "kind": "road crossing",
                          "river_mile": round(float(m), 2), "latitude": round(b["lat"], 6),
                          "longitude": round(b["lon"], 6), "note": note})
    return extra


def unique_names(locs: list[dict]) -> list[dict]:
    """Names are the keys HEC-RAS results are matched by: make repeats unique with their river mile."""
    seen: dict[str, int] = {}
    for x in locs:
        seen[x["name"]] = seen.get(x["name"], 0) + 1
    for x in locs:
        if seen[x["name"]] > 1:
            x["name"] = f"{x['name']} (RM {x['river_mile']:g})"
    return locs
