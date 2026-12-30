"""Downstream locations from official open data, inside a screening flood corridor.

An EAP lists the places a breach flood reaches: road and rail crossings, buildings and critical
facilities. Before the HEC-RAS model exists, OpenEAP finds them in a screening corridor:

1. Cross sections of USGS 3DEP lidar across the NHDPlus flow path below the dam (every 0.25 mi for the
   first 3 mi, then every 0.5 mi), each 8,000 ft wide.
2. The breach peak (the largest of the Froehlich 1995a, MacDonald & Langridge-Monopolis 1984 and USBR 1982
   peak-flow regressions, pool at the top of dam) as a triangular hydrograph holding the storage at the
   top of dam, routed down the valley reach by reach with the modified Puls method (storage from the
   sections at normal depth), so a small reservoir's flood dies out as it should. At each section, the
   Manning normal depth for the routed peak, n = 0.08, slope of the lidar low points. Lidar sees water
   surfaces, not the channel below them. The corridor is for finding places, not an inundation map: the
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
import re
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from . import sources as S

TIGER = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Transportation/MapServer"
ROAD_LAYERS = {2: "road", 6: "road", 8: "road", 9: "railroad"}  # primary, secondary (finest), local roads; railroads
ROAD_PIECE_FT = 2000.0  # of a road on each side of the river, for finding its bank in the lidar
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
FIRST_RM = 0.2  # first section, past the dam's toe and spillway outlet
SHORT_WAY = 0.3  # of the whole way to the sea or the lake: no section stands farther from the dam or from the next one
VALLEY_HALF_FT = 1320.0  # sections cross the valley: square to the channel's chord over +-0.25 mi, not its meanders
EDGE_MARGIN_FT = 200.0  # buildings this far past a section edge still count (edges are interpolated)
EDGE_TOL_FT = 1.0  # and ground up to 1 ft above the screening water surface (listed as at the edge)
BIN_MI = 0.5
CLIMB_FT, CLIMB_LONG_FT, CLIMB_STEP_FT, CLIMB_BESIDE_FT = 30.0, 1000.0, 250.0, 400.0  # a stream's line runs into a hill: so much higher ground, for so long, looked at every so far, within so far beside it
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
    import shapely

    p, a, b = np.asarray(points_xy, float), line_xy[:-1], line_xy[1:]
    good = np.isfinite(p).all(axis=1)
    if not good.all():
        out = np.full((2, len(p)), np.nan)
        out[:, good] = project(p[good], line_xy, sta)
        return out[0], out[1]
    d = b - a
    L2 = np.maximum((d ** 2).sum(1), 1e-9)
    if len(p) * len(a) > 20_000:  # the segments nearest to each point, from a search tree: for the ground beside 15 miles of river the direct way took half a minute
        i, j = shapely.STRtree(shapely.linestrings(np.stack([a, b], axis=1))).query_nearest(shapely.points(p))
    else:
        i, j = np.repeat(np.arange(len(p)), len(a)), np.tile(np.arange(len(a)), len(p))
    t = np.clip(((p[i] - a[j]) * d[j]).sum(1) / L2[j], 0.0, 1.0)
    dist = np.hypot(*(p[i] - a[j] - t[:, None] * d[j]).T)
    order = np.lexsort((j, dist, i))
    k = order[np.diff(i[order], prepend=-1) > 0]  # for each point the nearest one, the first of several as near
    j = j[k]
    cross = d[j, 0] * (p[:, 1] - a[j, 1]) - d[j, 1] * (p[:, 0] - a[j, 0])
    return sta[j] + t[k] * np.sqrt(L2[j]), np.sign(cross) * dist[k]


def _point_at(line_xy: np.ndarray, sta: np.ndarray, s: float, half: float = 300.0) -> tuple[np.ndarray, np.ndarray]:
    """Point and unit downstream direction at station s (direction of the chord over +-half ft)."""
    x, y = np.interp(s, sta, line_xy[:, 0]), np.interp(s, sta, line_xy[:, 1])
    s0, s1 = max(s - half, 0.0), min(s + half, sta[-1])
    d = np.array([np.interp(s1, sta, line_xy[:, 0]) - np.interp(s0, sta, line_xy[:, 0]),
                  np.interp(s1, sta, line_xy[:, 1]) - np.interp(s0, sta, line_xy[:, 1])])
    n = np.hypot(*d)
    return np.array([x, y]), (d / n if n > 0 else np.array([0.0, -1.0]))


def into_a_hill(sampler: Callable, fr: Frame, line_xy: np.ndarray, sta: np.ndarray, first: float, end: float) -> Optional[dict]:
    """Where the mapped stream runs into a hill, because it sinks into a cave, goes through a tunnel or was moved after the map was made: for 1,000 ft the lowest ground within 400 ft of its line stands
    30 ft or more above the valley it comes from. No flood follows it there. {at: feet along the line to the foot of the hill, top: to its highest place on the line, floor_ft, top_ft: ft NAVD88}"""
    s = np.arange(first, end, CLIMB_STEP_FT)
    n, mile = int(CLIMB_LONG_FT / CLIMB_STEP_FT), int(FT_PER_MI / CLIMB_STEP_FT)

    def ground(at, offs) -> np.ndarray:
        """The lowest ground on a line across the stream at each place."""
        pts = []
        for x in at:
            c, d = _point_at(line_xy, sta, x)
            pts.append(c + np.asarray(offs, float)[:, None] * np.array([-d[1], d[0]]))
        z = sampler([tuple(p) for p in fr.lonlat(np.vstack(pts))]) if len(pts) else []
        return np.nanmin(np.array([math.inf if v is None else v for v in z], float).reshape(len(at), len(offs)), axis=1)

    def climbs(low: np.ndarray) -> list[int]:
        """Where the next 1,000 ft all stand well above most of the mile before."""
        return [i for i in range(n, len(low) - n) if low[i:i + n + 1].min() > np.quantile(z[max(i - mile, 0):i], 0.8) + CLIMB_FT]

    z = ground(s, [0.0])
    seen = np.isfinite(z)
    if len(s) <= 2 * n or seen.mean() < 0.9:
        return None
    z = np.interp(s, s[seen], z[seen])
    there = climbs(z)
    if not there:
        return None
    low = z.copy()
    near = np.arange(max(there[0] - 2 * n, 0), min(there[-1] + 2 * n + 1, len(s)))
    low[near] = ground(s[near], np.arange(-CLIMB_BESIDE_FT, CLIMB_BESIDE_FT + 1, STEP_FT))
    there = climbs(low)
    if not there:
        return None
    i = there[0]
    floor = float(low[max(i - 2 * n, 0):i].min())
    while i > 1 and low[i - 1] > floor + 5.0:  # back to the foot: the last place about as low as the lowest of the 2,000 ft before
        i -= 1
    over = np.flatnonzero(low[i:] <= floor)
    top = i + int(np.argmax(low[i:i + int(over[0]) if len(over) else None]))
    return {"at": float(s[i - 1]), "top": float(s[top]), "floor_ft": round(floor, 1), "top_ft": round(float(low[top]), 1)}


# ------------------------------------------------------------------ screening flood

def flood_at(flood: dict, river_mile: float) -> tuple[float, float]:
    """(breach flood, storm flow) in cfs reaching a point on the flow path: the breach flood counts this dam's breach
    and the cascade failures above the point; the storm is the spillway's outflow and the side streams'."""
    secs = flood["sections"]
    rm = [x["river_mile"] for x in secs]
    above = [x for x in secs if x["river_mile"] < river_mile] or secs[:1]
    breach = float(np.interp(river_mile, rm, [x["breach_cfs"] for x in secs]))
    return breach + above[-1].get("cascade_cfs", 0.0), float(flood.get("base_cfs") or 0.0) + above[-1]["side_cfs"]


def flood_day_side_flows(project, streams: list[dict], ddf_loader: Optional[Callable] = None) -> tuple[list[dict], str, float]:
    """The side streams' inflow hydrographs in the dam's spillway design flood, for the flood-day corridor: the
    same storm, rule and function as the hydrology stage (side_inflows.coincident_inflows), so a stream has one
    number. Returns (rows with hydrograph_cfs, basis, dt_hr)."""
    from .. import pmp as pmp_maps
    from ..hydrology import design_storm, sdf_requirement
    from ..side_inflows import coincident_inflows

    d, h = project.dam, project.hydrology
    if d.drainage_area_sqmi is None:
        return [], "side streams not added: nobody knows the dam's drainage area yet", 0.0
    req = sdf_requirement(d.hazard_class, h.hazard_profile, d)
    pmf = req.kind == "pmf_fraction"
    if pmf and h.pmp_24hr_in is None:
        try:
            m = pmp_maps.hmr51_24hr(d.latitude, d.longitude, d.drainage_area_sqmi)
            h = h.model_copy(update={"pmp_24hr_in": m.depth_in, "pmp_source": m.source})
        except pmp_maps.OutsideHMR51:
            if not h.sdf_peak_cfs:  # else the storm of the table gives the flood its shape
                return [], "side streams not added: HMR-51 does not cover the dam (enter the PMP)", 0.0
    try:
        ddf = ddf_loader() if ddf_loader else None
    except Exception:
        ddf = None
    dt = h.timestep_min / 60.0
    try:
        storm, ratio = design_storm(h, ddf, req, dt)
    except ValueError as e:
        return [], f"side streams not added: {e}", dt
    rows, hydro, _ = coincident_inflows(streams, d, storm.incr_in, storm.label, storm.total_in, ratio, pmf and h.pmp_24hr_in is not None, dt)
    out = []
    for r in rows:
        q = hydro.get(r.get("label"))
        if q is not None:
            out.append({"name": r["name"], "river_mile": float(r["river_mile"]), "drainage_area_sqmi": r["drainage_area_sqmi"],
                        "storm_in": r["storm_in"], "peak_cfs": r["peak_cfs"], "time_to_peak_hr": r["time_to_peak_hr"],
                        "hydrograph_cfs": [float(v) for v in q]})
    basis = (f"{req.label}, {storm.label}; each side stream's inflow hydrograph from the hydrology stage's method "
             "(HMR-51 PMP for the combined area at its confluence, the dam's own PMP where those maps do not reach, or "
             "the Atlas 14 depth; CN runoff, SCS lag and unit hydrograph), summed in time with the others that join above each section (one storm, so they peak at "
             "different times) and taken at its peak")
    return out, basis, dt


def screening_peaks(height_ft: float, storage_acft: float) -> dict[str, tuple[float, str]]:
    """The breach peak-flow regressions with the pool at the top of dam: {name: (cfs, reference)}."""
    from ..breach import BreachInputs, peak_flow_regressions

    reg = peak_flow_regressions(BreachInputs(mode="overtopping", hw_ft=height_ft, hb_ft=height_ft,
                                             vw_acft=storage_acft, crest_length_ft=max(height_ft * 5, 100.0)))
    return {k: (float(v["qp_cfs"]), v["reference"]) for k, v in reg.items()}


def screening_peak_cfs(height_ft: float, storage_acft: float) -> tuple[float, str]:
    """The largest of the breach peak-flow regressions, pool at the top of dam: (cfs, which one)."""
    reg = screening_peaks(height_ft, storage_acft)
    k = max(reg, key=lambda k: reg[k][0])
    return reg[k]


class Section:
    """One lidar cross section with its rating: discharge, flow area and edges against water-surface level."""

    def __init__(self, off: np.ndarray, z: np.ndarray, ich: int, slope: float, n: float = MANNING_N):
        self.off, self.z, self.ich, self.slope, self.n = off, z, ich, slope, n
        self.z0 = float(z[ich])
        self.h = np.linspace(0.3, math.sqrt(250.0), 70) ** 2  # depths 0.1 to 250 ft, finer near the bottom
        qa = [self._flow(self.z0 + h) for h in self.h]
        self.q = np.maximum.accumulate(np.array([x[0] for x in qa]))
        self.a = np.array([x[1] for x in qa])

    def _wetted(self, w: float) -> tuple[int, int]:
        wet = self.z < w
        lo = hi = self.ich
        while lo > 0 and wet[lo - 1]:
            lo -= 1
        while hi < len(self.z) - 1 and wet[hi + 1]:
            hi += 1
        return lo, hi

    def _flow(self, w: float) -> tuple[float, float, int, int]:
        lo, hi = self._wetted(w)
        if hi <= lo:
            return 0.0, 0.0, lo, hi
        o, z = self.off[lo:hi + 1], self.z[lo:hi + 1]
        dz = np.clip(w - z, 0.0, None)
        A = float(np.trapezoid(dz, o))
        P = float(np.hypot(np.diff(o), np.diff(z)).sum())
        if A <= 0 or P <= 0:
            return 0.0, A, lo, hi
        return 1.486 / self.n * A * (A / P) ** (2 / 3) * math.sqrt(self.slope), A, lo, hi

    def area(self, q):
        return np.interp(q, self.q, self.a)

    def at(self, q: float) -> dict:
        """Water surface, depth and edges for discharge q at normal depth."""
        return self.level(self.z0 + float(np.interp(q, self.q, self.h)))

    def level(self, w: float) -> dict:
        """Water surface, depth and edges for water that stands so high (ft NAVD88)."""
        _, _, lo, hi = self._flow(w)

        def edge(i, j):  # where the ground rises through the water surface, between points i (wet) and j
            if j < 0 or j >= len(self.z):
                return float(self.off[i]), False
            f = (w - self.z[i]) / (self.z[j] - self.z[i]) if self.z[j] != self.z[i] else 0.0
            return float(self.off[i] + f * (self.off[j] - self.off[i])), True

        right, rb = edge(lo, lo - 1)  # offsets run from the right bank (-) to the left bank (+)
        left, lb = edge(hi, hi + 1)
        # the wetted run can lie wholly on one side of the NHDPlus line where the line is off the channel: the
        # corridor then reaches from the line to the far edge
        return {"wse_ft": round(w, 2), "depth_ft": round(w - self.z0, 2), "left_ft": round(max(left, 0.0), 0),
                "right_ft": round(max(-right, 0.0), 0), "bounded": rb and lb}


def normal_wse(off: np.ndarray, z: np.ndarray, ich: int, q_cfs: float, slope: float, n: float = MANNING_N) -> dict:
    return Section(off, z, ich, slope, n).at(q_cfs)


def breach_hydrograph(q_peak: float, volume_acft: float, dt_s: float, t_end_s: float) -> np.ndarray:
    """Triangular breach outflow: peak at a third of the base time, base time from the volume (cfs)."""
    tb = 2.0 * volume_acft * 43_560.0 / q_peak
    t = np.arange(0.0, t_end_s + dt_s, dt_s)
    tp = tb / 3.0
    return np.where(t <= tp, q_peak * t / tp, np.clip(q_peak * (tb - t) / (tb - tp), 0.0, None))


def route_peaks(sections: list[Section], stations_ft: list[float], q_peak: float, volume_acft: float) -> tuple[list[float], dict]:
    """Peak discharge at each section: the breach hydrograph routed reach by reach with the modified Puls
    (storage-indication) method, storage from the lidar sections at normal depth (NEH 630 Ch. 17; HEC-HMS)."""
    tb = 2.0 * volume_acft * 43_560.0 / q_peak
    dt = float(np.clip(tb / 40.0, 5.0, 120.0))
    t_end = max(12 * 3600.0, 30 * tb)
    inflow = breach_hydrograph(q_peak, volume_acft, dt, t_end)
    peaks = [float(inflow.max())]
    qg = np.concatenate([[0.0], np.geomspace(1.0, q_peak * 1.2, 120)])
    for k in range(1, len(sections)):
        L = stations_ft[k] - stations_ft[k - 1]
        S = L * 0.5 * (sections[k - 1].area(qg) + sections[k].area(qg))  # ft3, outflow taken as steady over the reach
        ind = 2.0 * S / dt + qg
        out = np.zeros_like(inflow)
        for i in range(1, len(inflow)):
            rhs = inflow[i - 1] + inflow[i] + (2.0 * float(np.interp(out[i - 1], qg, S)) / dt - out[i - 1])
            out[i] = float(np.interp(rhs, ind, qg))
        inflow = out
        peaks.append(float(out.max()))
    return peaks, {"base_time_min": round(tb / 60.0, 1), "dt_s": round(dt, 1)}


def lake_level(sections: list[Section], stations_ft: list[float], volume_acft: float) -> float:
    """How high so much water stands in a valley that is closed behind the last section (ft NAVD88)."""
    at, low = np.asarray(stations_ft, float), min(x.z0 for x in sections)

    def holds(w: float) -> float:
        return float(np.trapezoid([x._flow(w)[1] if w > x.z0 else 0.0 for x in sections], at)) / 43_560.0

    a, b = low, low + 500.0
    for _ in range(30):
        a, b = ((a + b) / 2, b) if holds((a + b) / 2) < volume_acft else (a, (a + b) / 2)
    return b


def screening_flood(sampler: Callable, line: list, dam_lon: float, dam_lat: float, q_cfs,
                    reach_mi: float = 15.0, volume_acft: Optional[float] = None, base_cfs: float = 0.0,
                    side_flows: Optional[list[dict]] = None, cascade: Optional[list[dict]] = None, to_the_end: bool = False, also: Optional[float] = None) -> dict[str, Any]:
    """Lidar sections across the flow path below the dam, each with the normal-depth water surface for the
    breach peak there. q_cfs is one peak or {name: peak}; with the reservoir volume each peak's hydrograph is
    routed down the valley and the largest routed peak governs at each section. base_cfs is added everywhere
    (the spillway's outflow when the breach starts). Where the mapped stream runs into a hill the sections end, and the
    water stands in the valley like in a lake ("hill" in the result). Each side stream's flood peak ({river_mile, peak_cfs})
    below its confluence: the flood-day envelope, which covers the sunny-day breach. cascade lists the dams on the
    way that fail too ({key, name, river_mile, peaks: {name: cfs}, volume_acft}): from each one down, its own routed
    breach peak is added to the flood (peaks taken to coincide, and no storage counted for its reservoir).
    to_the_end: the river itself ends where its line does, as at the sea, so the last section stands there, and on a short way the others stand closer. also: a river mile at which a section stands too, as where
    the stream runs into open tidal water."""
    fr = Frame(dam_lon, dam_lat)
    lxy = fr.xy(line)
    sta = _stations(lxy)
    s_dam, _ = project(fr.xy([(dam_lon, dam_lat)]), lxy, sta)
    s0 = float(s_dam[0])
    end = min(sta[-1], s0 + reach_mi * FT_PER_MI)
    hill = into_a_hill(sampler, fr, lxy, sta, s0 + FIRST_RM * FT_PER_MI, end)
    end = hill["at"] - 300.0 if hill else end
    whole = to_the_end and not hill and end == sta[-1]
    part = SHORT_WAY * (end - s0) if whole else math.inf
    rms, s = [], s0 + min(FIRST_RM * FT_PER_MI, part)  # past the embankment toe, spillway channel and stilling basin
    while s < end:
        rms.append(s)
        s += min((0.25 if s - s0 < 3 * FT_PER_MI else 0.5) * FT_PER_MI, part)
    if whole:
        rms = [s for s in rms if s < end - min(500.0, part / 2)] + [end - 50.0]
    if also is not None and rms and rms[0] + 500.0 < (x := s0 + also * FT_PER_MI) < rms[-1] - 500.0:
        rms = sorted([s for s in rms if abs(s - x) > 500.0] + [x])
    rms += [hill["at"]] if hill else []
    offs = np.arange(-HALF_WIDTH_FT, HALF_WIDTH_FT + 1, STEP_FT)
    pts, frames = [], []
    for s in rms:
        c, d = _point_at(lxy, sta, s, VALLEY_HALF_FT)
        left = np.array([-d[1], d[0]])  # left bank looking downstream
        frames.append((c, left))
        pts += [tuple(p) for p in fr.lonlat(c + offs[:, None] * left)]
    zs = sampler(pts)
    m, mid = len(offs), len(offs) // 2
    raw = []
    for i, s in enumerate(rms):
        z = np.array([v if v is not None else np.nan for v in zs[i * m:(i + 1) * m]], float)
        if np.isnan(z).mean() > 0.2:
            continue
        z = np.where(np.isnan(z), np.nanmax(z), z)
        w = int(300 / STEP_FT)
        ich = mid - w + int(np.argmin(z[mid - w:mid + w + 1]))
        raw.append([s, z, ich, frames[i], False])
    if len(raw) < 2:
        raise ValueError("lidar returned too few cross sections below the dam")
    # a low point well above the line through its neighbours' (the channel's own fall) means the NHDPlus line
    # missed the channel there: search wider
    zmin = np.array([r[1][r[2]] for r in raw])
    stn = np.array([r[0] for r in raw])
    dropped = []
    for k, r in enumerate(raw):
        nb = [j for j in range(max(0, k - 2), min(len(raw), k + 3)) if j != k]
        if len(nb) < 2:
            continue
        b, a = np.polyfit(stn[nb], zmin[nb], 1)
        expect = a + b * stn[k]
        if zmin[k] > expect + 10.0:
            w = int(1000 / STEP_FT)
            r[2] = mid - w + int(np.argmin(r[1][mid - w:mid + w + 1]))
            r[4] = True
            # still on a terrace: leave the section out and let its neighbours span it (never the first one,
            # which sets the water surface from the dam down)
            if k > 0 and r[1][r[2]] > expect + 10.0:
                dropped.append(round((r[0] - s0) / FT_PER_MI, 2))
                r[0] = None
    raw = [r for r in raw if r[0] is not None]
    if len(raw) < 2:
        raise ValueError("lidar returned too few cross sections on the channel below the dam")
    st = np.array([r[0] for r in raw])
    zmin = np.array([r[1][r[2]] for r in raw])
    secs_obj = []
    for k, (s, z, ich, _, _) in enumerate(raw):
        near = np.abs(st - s) <= FT_PER_MI
        slope = MIN_SLOPE
        if near.sum() >= 3:
            slope = max(-np.polyfit(st[near], zmin[near], 1)[0], MIN_SLOPE)
        secs_obj.append(Section(offs, z, ich, slope))
    qs = q_cfs if isinstance(q_cfs, dict) else {"breach": q_cfs}
    routing: dict[str, Any] = {}
    peaks = np.zeros(len(raw))
    gov = [""] * len(raw)
    for name, q in qs.items():
        if volume_acft:
            pk, info = route_peaks(secs_obj, list(st), float(q), volume_acft)
            routing[name] = {**info, "peak_cfs": round(float(q)), "last_cfs": round(pk[-1])}
        else:
            pk = [float(q)] * len(raw)
        for k, v in enumerate(pk):
            if v > peaks[k]:
                peaks[k], gov[k] = v, name
    domino = np.zeros(len(raw))
    taken = []
    for c in cascade or []:
        taken.append({"key": c["key"], "name": c["name"], "position": "downstream", "river_mile": c["river_mile"],
                      "peak_cfs": round(max(c["peaks"].values())), "volume_acft": round(c["volume_acft"])})
        k0 = next((k for k, s in enumerate(st) if (s - s0) / FT_PER_MI >= c["river_mile"]), None)
        if k0 is None:  # below the last section: nothing to add in this reach
            continue
        add = np.zeros(len(raw) - k0)
        for q in c["peaks"].values():
            pk = route_peaks(secs_obj[k0:], list(st[k0:]), float(q), float(c["volume_acft"]))[0]
            add = np.maximum(add, pk)
        domino[k0:] += add
    sections = []
    side_flows = side_flows or []
    n_t = max((len(t.get("hydrograph_cfs") or []) for t in side_flows), default=0)

    def side_at(rm: float) -> float:
        """The side streams that join above: their hydrographs summed in time, at the peak of the sum (peaks
        summed when no hydrographs are given)."""
        joined = [t for t in side_flows if t["river_mile"] <= rm]
        if not joined:
            return 0.0
        if n_t and all(t.get("hydrograph_cfs") for t in joined):
            tot = np.zeros(n_t)
            for t in joined:
                q = np.asarray(t["hydrograph_cfs"], float)
                tot[:len(q)] += q
            return float(tot.max())
        return sum(float(t["peak_cfs"]) for t in joined)

    lake = lake_level(secs_obj, list(st), (volume_acft or 0.0) + sum(c["volume_acft"] for c in taken if c["river_mile"] * FT_PER_MI <= st[-1] - s0)) if hill else -math.inf
    for (s, z, ich, (c, left), moved), so, qb, g, qd in zip(raw, secs_obj, peaks, gov, domino):
        rm = (s - s0) / FT_PER_MI
        side = side_at(rm)
        qk = float(qb) + base_cfs + side + float(qd)
        r = so.at(qk)
        r = so.level(lake) if lake > r["wse_ft"] else r
        lpt, rpt = fr.lonlat([c + r["left_ft"] * left, c - r["right_ft"] * left])
        sections.append({"river_mile": round(rm, 2), "station_ft": round(s - s0, 1),
                         "ground_ft": round(so.z0, 2), "slope": round(float(so.slope), 5), "q_cfs": round(qk),
                         "breach_cfs": round(float(qb)), "side_cfs": round(side), "cascade_cfs": round(float(qd)),
                         "governed_by": g, **r,
                         "channel_searched_wider": moved,
                         "left_edge": [round(float(v), 6) for v in lpt], "right_edge": [round(float(v), 6) for v in rpt]})
    flood = {"q_cfs": round(max(qs.values())), "peaks_cfs": {k: round(v) for k, v in qs.items()},
             "base_cfs": round(base_cfs),
             "side_flows": [{k: v for k, v in t.items() if k != "hydrograph_cfs"} for t in side_flows],
             "cascade": taken, "volume_acft": volume_acft, "manning_n": MANNING_N,
             "half_width_ft": HALF_WIDTH_FT, "routing": routing, "sections_dropped": dropped, "sections": sections}
    if hill:
        (c, d), last = _point_at(lxy, sta, hill["top"], VALLEY_HALF_FT), sections[-1]
        left = np.array([-d[1], d[0]])
        ends = [[round(float(v), 6) for v in p] for p in fr.lonlat([c + last["left_ft"] * left, c - last["right_ft"] * left])]
        top = {**last, "river_mile": round((hill["top"] - s0) / FT_PER_MI, 2), "station_ft": round(hill["top"] - s0, 1), "ground_ft": hill["top_ft"], "wse_ft": hill["top_ft"], "depth_ft": 0.0,
               "q_cfs": 0, "breach_cfs": 0, "slope": MIN_SLOPE, "left_edge": ends[0], "right_edge": ends[1]}
        flood["hill"] = {"river_mile": last["river_mile"], "floor_ft": hill["floor_ft"], "top_ft": hill["top_ft"], "lake_ft": round(lake, 1), "top": top}  # top: up there a model may end
    flood["polygon"] = _corridor(lxy, sta, s0, sections, fr)
    flood["outline"] = _exterior(flood["polygon"])
    return flood


def _corridor(lxy: np.ndarray, sta: np.ndarray, s0: float, sections: list[dict], fr: Frame,
              margin_ft: float = EDGE_MARGIN_FT) -> dict:
    """The corridor as one valid (Multi)Polygon: the area between each pair of consecutive sections (the convex
    hull of their wetted widths plus the margin), from the dam (the first section's widths carried up), joined
    with the channel itself. Sections cross the valley, so on meanders the corridor follows the valley rather
    than swinging with each bend."""
    import shapely
    from shapely.geometry import LineString, MultiPoint, mapping
    from shapely.ops import unary_union

    xy = lambda p: fr.xy([p])[0]  # noqa: E731
    first = sections[0]
    c, d = _point_at(lxy, sta, s0, VALLEY_HALF_FT)
    left = np.array([-d[1], d[0]])
    segs = [(c + (first["left_ft"] + margin_ft) * left, c - (first["right_ft"] + margin_ft) * left)]
    for x in sections:
        cl, cr = xy(x["left_edge"]), xy(x["right_edge"])
        u = cl - cr
        n = np.hypot(*u)
        u = u / n if n > 0 else left
        segs.append((cl + margin_ft * u, cr - margin_ft * u))
    parts = [MultiPoint([a1, b1, a2, b2]).convex_hull for (a1, b1), (a2, b2) in zip(segs, segs[1:])]
    s_end = s0 + sections[-1]["station_ft"]
    ss = np.concatenate([[s0], sta[(sta > s0) & (sta < s_end)], [s_end]])
    chan = np.column_stack([np.interp(ss, sta, lxy[:, 0]), np.interp(ss, sta, lxy[:, 1])])
    parts.append(LineString(chan).buffer(margin_ft, cap_style="flat"))
    g = unary_union(parts).buffer(0)
    g = shapely.transform(g, lambda a: fr.lonlat(a))
    return json.loads(json.dumps(mapping(shapely.set_precision(g, 1e-6))))


def _exterior(poly: dict) -> list[list[float]]:
    """The outer ring of the corridor (its largest part), for drawing."""
    from shapely.geometry import shape

    g = shape(poly)
    g = max(getattr(g, "geoms", [g]), key=lambda p: p.area)
    return [[round(float(x), 6), round(float(y), 6)] for x, y in g.exterior.coords]


def corridor_polygon(flood: dict) -> dict:
    """GeoJSON polygon of the screening corridor."""
    if flood.get("polygon"):
        return flood["polygon"]
    if flood.get("outline"):
        ring = flood["outline"]
    else:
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
        self.poly = None
        if flood.get("polygon"):
            import shapely
            from shapely.geometry import shape

            self.poly = shape(flood["polygon"])
            shapely.prepare(self.poly)
        self.s = np.array([x["station_ft"] for x in secs]) + self.s0
        self.wse = np.array([x["wse_ft"] for x in secs])
        self.left = np.array([x["left_ft"] for x in secs])
        self.right = np.array([x["right_ft"] for x in secs])

    def locate(self, lonlat) -> tuple[np.ndarray, np.ndarray]:
        return project(self.fr.xy(lonlat), self.lxy, self.sta)

    def test(self, lonlat, ground_ft=None, margin_ft: float = EDGE_MARGIN_FT) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(inside, river mile, offset ft (+ left), depth of the screening water surface over the ground, ft)."""
        s, o = self.locate(lonlat)
        inside_reach = (s >= self.s0) & (s <= self.s[-1])
        wse = np.interp(s, self.s, self.wse)
        if self.poly is not None and margin_ft == EDGE_MARGIN_FT:  # the drawn corridor is what decides
            import shapely

            xy = np.asarray(lonlat, float).reshape(-1, 2)
            ok = shapely.contains_xy(self.poly, xy[:, 0], xy[:, 1]) & (s >= self.s0 - 200.0)
        else:
            lim = np.where(o >= 0, np.interp(s, self.s, self.left), np.interp(s, self.s, self.right)) + margin_ft
            ok = inside_reach & (np.abs(o) <= lim)
        depth = np.full(len(s), np.nan)
        if ground_ft is not None:
            g = np.array([np.nan if v is None else v for v in ground_ft], float)
            depth = wse - g
            ok &= ~(depth < -EDGE_TOL_FT)  # unknown ground passes on the lateral test alone
        return ok, (s - self.s0) / FT_PER_MI, o, depth

    def bbox_chunks(self, per: int = 2, pad_ft: float = 300.0, flood: Optional[dict] = None) -> list[tuple]:
        """Query boxes that together cover the corridor: about `per` quarter miles of it each."""
        px, py = pad_ft / self.fr.kx, pad_ft / self.fr.ky
        if self.poly is not None:  # square tiles about `per` quarter miles on a side that touch the corridor
            from shapely.geometry import box

            tx, ty = per * 0.5 * FT_PER_MI / self.fr.kx, per * 0.5 * FT_PER_MI / self.fr.ky
            x0, y0, x1, y1 = self.poly.bounds
            out = []
            for i in range(int(np.ceil((x1 - x0) / tx)) or 1):
                for j in range(int(np.ceil((y1 - y0) / ty)) or 1):
                    part = self.poly.intersection(box(x0 + i * tx, y0 + j * ty, x0 + (i + 1) * tx, y0 + (j + 1) * ty))
                    if not part.is_empty:
                        a, b, c, d = part.bounds
                        out.append((a - px, b - py, c + px, d + py))
            return out
        secs = (flood or {}).get("sections", [])
        groups = [[p for x in secs[k:k + per + 1] for p in (x["left_edge"], x["right_edge"])]
                  for k in range(0, max(len(secs) - 1, 1), per)]
        return [(min(p[0] for p in g) - px, min(p[1] for p in g) - py, max(p[0] for p in g) + px, max(p[1] for p in g) + py)
                for g in groups if g]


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


def _piece(rxy: np.ndarray, at: float) -> np.ndarray:
    """The road's own points within ROAD_PIECE_FT of a place `at` feet along it."""
    sta = _stations(rxy)
    a, b = max(at - ROAD_PIECE_FT, 0.0), min(at + ROAD_PIECE_FT, float(sta[-1]))
    s = np.concatenate([[a], sta[(sta > a) & (sta < b)], [b]])
    return np.column_stack([np.interp(s, sta, rxy[:, 0]), np.interp(s, sta, rxy[:, 1])])


def crossings(http: S.Http, line: list, dam_lon: float, dam_lat: float, reach_mi: float) -> list[dict]:
    """Road and rail crossings of the flow path below the dam (Census TIGER/Line), by river mile. "line" is the road's own course there, longitude and latitude."""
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
            name = re.sub(r"\bI- (?=\d)", "I-", str(_attr(f, "NAME", "FULLNAME", "BASENAME") or ("Railroad" if kind == "railroad" else "Unnamed road")))  # the Census writes "I- 85"
            for part in (f.get("geometry") or {}).get("paths") or []:
                rxy = fr.xy([p[:2] for p in part])
                along = _stations(rxy)
                for k, (p, q) in enumerate(zip(rxy[:-1], rxy[1:])):
                    for i, u in _segment_hits(p, q, a, b):
                        s = sta[i] + u * math.hypot(*(b[i] - a[i]))
                        rm = (s - s0) / FT_PER_MI
                        if 0.02 < rm <= reach_mi:
                            at = a[i] + u * (b[i] - a[i])
                            lon, lat = fr.lonlat(at)[0]
                            course = _piece(rxy, along[k] + math.hypot(*(at - p)))
                            found.append({"road": str(name).strip(), "kind": f"{kind} crossing", "river_mile": round(rm, 2),
                                          "latitude": round(float(lat), 6), "longitude": round(float(lon), 6),
                                          "mtfcc": mtfcc or None, "line": np.round(np.array(fr.lonlat(course)), 6).tolist(), "_ft": _stations(course)[-1]})
    found.sort(key=lambda c: c["river_mile"])
    out: list[dict] = []
    for c in found:  # one place, one crossing: TIGER names a road by street and by route, and lists divided lanes
        o = next((o for o in out if o["kind"] == c["kind"] and abs(o["river_mile"] - c["river_mile"]) * FT_PER_MI <= 150), None)
        if o is None:
            out.append({**c, "names": [c["road"]]})
            continue
        if c["road"] not in o["names"]:
            o["names"].append(c["road"])
        if c["_ft"] > o["_ft"] + 1.0:  # two roadways of a divided road are looked at over the same length: the first one stays, and not the one whose sum of lengths ends in a higher last digit on this computer
            o.update(line=c["line"], _ft=c["_ft"])
    for o in out:
        names = o.pop("names")
        specific = [n for n in names if n not in ("Railroad", "Unnamed road")] or names
        o["name"] = " / ".join(specific) + (" rail crossing" if o["kind"] == "railroad crossing" and specific != ["Railroad"] else " crossing")
        o.pop("road", None)
        o.pop("_ft")
        if o["river_mile"] < 0.1:
            o["note"] = "at the dam (within 500 ft of the NID point): " + ("trains have to stop in an emergency" if o["kind"] == "railroad crossing" else
                                                                             "probably the crest or toe road; closes in an emergency")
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


def water_note(depth_ft: float) -> str:
    """Ground against the screening water surface, in words (just above it counts, within the edge tolerance)."""
    if depth_ft >= 0:
        return f"{depth_ft:.1f} ft under the screening water surface"
    return f"{-depth_ft:.1f} ft above the screening water surface (within the {EDGE_TOL_FT:g} ft edge tolerance)"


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
        edge = sum(1 for b in bs if b["depth_ft"] is not None and b["depth_ft"] < EDGE_TOL_FT)
        where = ", ".join(x for x in (lo.get("addr"), lo.get("city")) if x)
        a, b_ = k * BIN_MI, (k + 1) * BIN_MI
        low = (f"lowest{' at ' + where if where else ''}: {water_note(lo['depth_ft'])}"
               if lo["depth_ft"] is not None else (f"lowest at {where}" if where else ""))
        out.append({
            "name": f"Buildings RM {a:g}-{b_:g} {side} bank",
            "kind": "buildings", "river_mile": round(lo["river_mile"], 2),
            "latitude": round(lo["lat"], 6), "longitude": round(lo["lon"], 6),
            "count": len(bs), "population": pop or None,
            "note": "; ".join(x for x in (f"{len(bs)} buildings: {mix}", f"about {pop} people" if pop else "", low,
                                          f"{edge} within 1 ft of the screening water surface (at the edge)" if edge else "")
                              if x),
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
                    "note": "; ".join(x for x in (where, water_note(dp)
                                                  if not np.isnan(dp) else "") if x)})
    return sorted(out, key=lambda x: x["river_mile"])


_ROAD_WORDS = {"RD", "ROAD", "ST", "STREET", "AVE", "AVENUE", "DR", "DRIVE", "LN", "LANE", "HWY", "HIGHWAY", "STATE",
               "RTE", "ROUTE", "CO", "COUNTY", "US", "IS", "I", "SR", "MD", "NY", "PKWY", "PARKWAY", "TPKE", "BLVD", "OVER",
               "THE", "OF", "N", "S", "E", "W", "NW", "NE", "SW", "SE", "EB", "WB", "NB", "SB", "BR", "BRIDGE", "CR", "CRK"}


def _words(text: str) -> tuple[set, set]:
    """(route numbers, significant words) of a road or stream name."""
    import re

    toks = re.findall(r"[A-Z]+|\d+", (text or "").upper())
    return {t for t in toks if t.isdigit()}, {t for t in toks if not t.isdigit() and t not in _ROAD_WORDS and len(t) > 1}


_STREAM_WORDS = {"CREEK", "CRK", "CR", "RIVER", "RIV", "R", "BROOK", "BRK", "RUN", "KILL", "BRANCH", "BR", "FORK",
                 "STREAM", "TRIB", "TRIBUTARY", "TR", "OF", "THE", "TO", "N", "S", "E", "W", "NORTH", "SOUTH",
                 "EAST", "WEST", "LITTLE", "BIG", "MIDDLE", "UPPER", "LOWER", "OVER", "AND", "WATERWAY", "WATER",
                 "DITCH", "DRAINAGE", "CHANNEL", "CULVERT", "FLOOD", "PLAIN", "UNNAMED", "UN", "NAMED"}


def _stream_words(text: str) -> set:
    import re

    return {t for t in re.findall(r"[A-Z]+", (text or "").upper()) if t not in _STREAM_WORDS and len(t) > 1}


def _branch(text: str) -> set:
    """What sets a branch apart from its river: {"NORTH"} for "N. Br. Rock Creek" or "North Branch of Rock Creek",
    {"LITTLE"} for "Little Rock Creek"."""
    import re

    t = (text or "").upper()
    short = {"N": "NORTH", "S": "SOUTH", "E": "EAST", "W": "WEST", "M": "MIDDLE"}
    out = {short.get(m, m) for m in re.findall(
        r"\b(NORTH|SOUTH|EAST|WEST|MIDDLE|N|S|E|W|M)\b\.?\s*(?:BRANCH|BR|FORK|FK|PRONG)\b", t)}
    return out | ({"LITTLE"} if re.match(r"\s*LITTLE\b", t) else set())


def over_mainstem(over: str, river) -> Optional[bool]:
    """True when the bridge crosses the mainstem, False when it crosses another stream, None when unsure. river
    is the stream's name or every name the flow path carries (NID river and NHDPlus GNIS names along the reach:
    below a confluence the flow path can take the other stream's name)."""
    names = [river] if isinstance(river, str) or river is None else list(river)
    names = [n for n in names if n]
    o = (over or "").upper()
    if "TRIB" in o and not any("TRIB" in n.upper() for n in names):
        return False  # a tributary of the river, not the river
    if names and _branch(o) - set().union(*(_branch(n) for n in names)):
        return False  # the North Branch of the river, and the flow path never takes that name
    rw, ow = set().union(*(_stream_words(n) for n in names)) if names else set(), _stream_words(o)
    if not rw or not ow:
        return None
    return bool(rw & ow)


def same_road(a: str, b: str) -> bool:
    na, wa = _words(a)
    nb, wb = _words(b)
    return bool(na & nb) or bool(wa & wb)


SAME_SPOT_FT = 150.0  # a bridge on record this close to a road crossing without one is that road's, whatever the inventory calls the road


def bridges(http: S.Http, cor: Corridor, flood: dict, crossings_: list[dict], river=None) -> list[dict]:
    """National Bridge Inventory bridges over the waterway: added to the matching road crossing, or listed on their
    own when they are on the flow path and TIGER has no crossing there.

    The inventory often has a number where the map has a name: "FM" for a county road in Iowa, "S-40-311" in South Carolina. Such a bridge
    stood beside its own road as a second place, and the road was offered no size for its bridge."""
    out = []
    seen = set()
    for bb in cor.bbox_chunks(per=4, flood=flood):
        for f in _arcgis(http, NBI, {"geometry": ",".join(f"{v:.6f}" for v in bb),
                                     "geometryType": "esriGeometryEnvelope", "returnGeometry": "true",
                                     "outFields": "STRUCTURE_NUMBER_008,FACILITY_CARRIED_007,FEATURES_DESC_006A,"
                                                  "YEAR_BUILT_027,ADT_029,SERVICE_UND_042B,MIN_VERT_CLR_010,"
                                                  "STRUCTURE_LEN_MT_049,MAX_SPAN_LEN_MT_048,MAIN_UNIT_SPANS_045,"
                                                  "APPR_SPANS_046,STRUCTURE_TYPE_043B,DECK_WIDTH_MT_052,APPR_WIDTH_MT_032"}):
            g = f.get("geometry") or {}
            num = str(_attr(f, "STRUCTURE_NUMBER_008") or "").strip()
            if g.get("x") is None or num in seen or str(_attr(f, "SERVICE_UND_042B") or "").strip() not in ("5", "6", "7", "8", "9"):
                continue  # 5-9: the bridge spans a waterway
            seen.add(num)
            out.append({"lon": float(g["x"]), "lat": float(g["y"]), "number": num,
                        "carries": str(_attr(f, "FACILITY_CARRIED_007") or "").strip().strip("'"),
                        "over": str(_attr(f, "FEATURES_DESC_006A") or "").strip().strip("'"),
                        "year": _attr(f, "YEAR_BUILT_027"), "adt": _attr(f, "ADT_029"), "opening": opening_on_record(f)})
    if not out:
        return []
    _, rm, off, _ = cor.test([(b["lon"], b["lat"]) for b in out], margin_ft=1e9)
    roads = [c for c in crossings_ if c["kind"] == "road crossing"]
    cxy = cor.fr.xy([(c["longitude"], c["latitude"]) for c in roads]) if roads else np.zeros((0, 2))
    extra, unnamed = [], []
    for b, m, o in zip(out, rm, off):
        note = (f"NBI bridge {b['number']} carrying {b['carries']} over {b['over']}"
                + (f", built {b['year']}" if b["year"] else "") + (f", {int(b['adt']):,} vehicles/day" if b["adt"] else ""))
        main = over_mainstem(b["over"], river)
        if main is False:
            continue  # over another stream: its bridge is not on the flood's path
        if len(cxy):  # an NBI point can sit off the crossing on a long bridge: the same road within 800 ft
            dist = np.hypot(*(cxy - cor.fr.xy([(b["lon"], b["lat"])])[0]).T)
            ok = [j for j in np.argsort(dist) if dist[j] <= 800.0 and same_road(roads[j]["name"], b["carries"])]
            if ok:
                _joined(roads[ok[0]], note, b["opening"])
                continue
        if abs(o) > 150 or m <= 0.02 or m > cor.s[-1] / FT_PER_MI or (river and main is not True):
            continue  # not on the flow path, or not shown to cross the mainstem
        unnamed.append((b, note, float(m)))
    for b, note, m in unnamed:  # after all that go by their names
        dist = np.hypot(*(cxy - cor.fr.xy([(b["lon"], b["lat"])])[0]).T)
        if ok := [j for j in np.argsort(dist) if dist[j] <= SAME_SPOT_FT and not roads[j].get("bridges")]:
            _joined(roads[ok[0]], note, b["opening"])
        else:
            extra.append({"name": f"{b['carries'] or b['number']} bridge", "kind": "road crossing",
                          "river_mile": round(m, 2), "latitude": round(b["lat"], 6),
                          "longitude": round(b["lon"], 6), "note": note, "bridges": [b["opening"]]})
    return extra


def _joined(road: dict, note: str, opening: dict) -> None:
    road["note"] = "; ".join(x for x in (road.get("note"), note) if x)
    road.setdefault("bridges", []).append(opening)


def opening_on_record(f: dict) -> dict:
    """What the National Bridge Inventory says about the opening under a bridge, in feet (FHWA Recording and Coding Guide, items 43B, 45, 46, 48, 49, 52). The
    inventory has no clear height over the stream."""
    def feet(name: str) -> Optional[float]:
        try:
            x = float(_attr(f, name) or 0.0)
        except (TypeError, ValueError):
            return None
        return round(x / 0.3048, 1) if x > 0 else None

    def count(name: str) -> int:
        try:
            return int(float(_attr(f, name) or 0))
        except (TypeError, ValueError):
            return 0

    design = str(_attr(f, "STRUCTURE_TYPE_043B") or "").strip().zfill(2)
    return {"number": str(_attr(f, "STRUCTURE_NUMBER_008") or "").strip(), "culvert": design == "19", "length_ft": feet("STRUCTURE_LEN_MT_049"),
            "span_ft": feet("MAX_SPAN_LEN_MT_048"), "spans": count("MAIN_UNIT_SPANS_045") + count("APPR_SPANS_046"),
            "road_width_ft": feet("DECK_WIDTH_MT_052") or feet("APPR_WIDTH_MT_032")}


def unique_names(locs: list[dict]) -> list[dict]:
    """Names are the keys HEC-RAS results are matched by: make repeats unique with their river mile."""
    seen: dict[str, int] = {}
    for x in locs:
        seen[x["name"]] = seen.get(x["name"], 0) + 1
    for x in locs:
        if seen[x["name"]] > 1:
            x["name"] = f"{x['name']} (RM {x['river_mile']:g})"
    return locs


# ------------------------------------------------------------------ tax parcels

def parcel_registry() -> dict:
    import yaml

    return yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "parcels.yaml").read_text(encoding="utf-8"))["states"]


def _esri_polygon(rings: list):
    """ArcGIS rings to a shapely (Multi)Polygon: clockwise rings are outer boundaries, counter-clockwise ones
    are holes in the outer ring that contains them."""
    import shapely
    from shapely.geometry import MultiPolygon, Polygon

    outer, holes = [], []
    for r in rings:
        if len(r) < 4:
            continue
        a = np.asarray(r, float)
        area2 = float(np.sum(a[:-1, 0] * a[1:, 1] - a[1:, 0] * a[:-1, 1]))
        (outer if area2 < 0 else holes).append(r)
    if not outer:
        outer, holes = holes, []
    polys = [[Polygon(o), []] for o in outer]
    for h in holes:
        hp = Polygon(h)
        for pp in polys:
            if pp[0].contains(hp.representative_point()):
                pp[1].append(h)
                break
    parts = [Polygon(p.exterior.coords, hs) for p, hs in polys]
    g = parts[0] if len(parts) == 1 else MultiPolygon(parts)
    return g if g.is_valid else shapely.make_valid(g)


def parcels(http: S.Http, cor: Corridor, flood: dict, state: Optional[str]) -> dict:
    """Tax parcels touching the corridor from the state's public service: {"covered", "source", "page",
    "features" (GeoJSON), "note"}. covered is False when the state has no service in the registry, or the
    service returned no parcels here (its county is not shared); None when the service did not answer."""
    from ..states import code

    reg = parcel_registry().get(code(state) or "")
    if not reg:
        return {"covered": False, "source": None, "page": None, "features": [],
                "note": f"no public statewide parcel service known for {state or 'this state'}"}
    from shapely.geometry import mapping, shape

    import re

    poly = cor.poly if cor.poly is not None else shape(corridor_polygon(flood))
    seen, feats = set(), []
    want = [x.upper() for x in reg.get("fields") or []]
    out = {"covered": None, "source": reg["name"], "page": reg.get("page"), "features": feats, "note": reg.get("note") or ""}

    def keep(attrs: dict) -> dict:  # parcel id and address; never owner names
        a = {k: v for k, v in attrs.items() if k.upper() in want}
        return a or {k: v for k, v in attrs.items()
                     if re.search(r"PARCEL|ACCT|PRINT_KEY|SBL|ADDR|TAX_?ID|CITY|COUNTY", k.upper()) and "OWN" not in k.upper()}

    pages = None
    for url in [reg["url"], *(reg.get("mirrors") or [])]:
        try:
            pages = [_arcgis(http, url, {"geometry": ",".join(f"{v:.6f}" for v in bb),
                                         "geometryType": "esriGeometryEnvelope", "outFields": "*",
                                         "returnGeometry": "true", "resultRecordCount": reg.get("max_records", 1000)})
                     for bb in cor.bbox_chunks(flood=flood)]
            break
        except Exception as e:  # noqa: BLE001 - a service down for maintenance is not "no service"
            out["note"] = f"the service did not answer ({type(e).__name__}: {str(e)[:120]})"
    if pages is None:
        return out
    out["note"] = reg.get("note") or ""
    for page in pages:
        for f in page:
            g = _esri_polygon((f.get("geometry") or {}).get("rings") or [])
            if g is None or g.is_empty:
                continue
            key = g.wkb
            if key in seen or not g.intersects(poly):
                continue
            seen.add(key)
            feats.append({"type": "Feature", "geometry": json.loads(json.dumps(mapping(g))),
                          "properties": keep(f.get("attributes") or {})})
    out["covered"] = bool(feats)
    return out
