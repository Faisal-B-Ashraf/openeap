"""Screening terrain analysis at the dam from 3DEP lidar samples.

Lidar measures the ground and the WATER SURFACE; it does not see below water (3DEP DEMs are
hydro-flattened) or into the foundation. So, from above-water lidar only:
  * the dam crest where it crosses the valley (the high point of the valley profile near the
    NID dam point), when the crest is dry;
  * the toe surface just downstream: the lowest lidar return, which is usually the tailwater
    WATER SURFACE, not the streambed. Crest minus toe is therefore a lower bound on the dam
    height, never the height itself;
  * the reservoir water surface on the lidar date (flat area upstream);
  * the crest profile across the valley and its lowest point within the dam length.
The analysis checks itself and reports `resolved = False` when the samples do not look like a
dam (e.g. the NID point is off the crest and the profile is a hillside). Screening only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable, Optional

import numpy as np

FT_PER_M = 1.0 / 0.3048
M_PER_DEG_LAT = 111_320.0

Sampler = Callable[[list[tuple[float, float]]], list[Optional[float]]]


@dataclass
class CrestAnalysis:
    crest_lon: float
    crest_lat: float
    crest_elev_ft: float
    toe_elev_ft: float  # lowest lidar return 50-600 ft downstream: tailwater surface or ground
    toe_is_water: bool  # flat (hydro-flattened) returns at the toe: a water surface, the bed is deeper
    crest_above_toe_ft: float  # lower bound on the dam height
    water_surface_ft: Optional[float]
    crest_low_ft: float
    crest_low_offset_ft: float
    valley_profile: list[tuple[float, float]]  # (distance along flow ft, elev ft); + is downstream
    crest_profile: list[tuple[float, float]]  # (offset across valley ft, elev ft)
    resolved: bool = True
    problems: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.problems is None:
            self.problems = []


def _offset(lon: float, lat: float, dx_ft: float, dy_ft: float) -> tuple[float, float]:
    m_lon = M_PER_DEG_LAT * math.cos(math.radians(lat))
    return lon + dx_ft * 0.3048 / m_lon, lat + dy_ft * 0.3048 / M_PER_DEG_LAT


def flow_direction(flowline: list[tuple[float, float]], lon: float, lat: float, ahead_ft: float = 400.0) -> tuple[float, float]:
    """Unit vector (east, north) of the flow at the dam: from the place on the flow line nearest to the dam to the place `ahead_ft`
    further down it. The line may begin well above the dam (NHDPlus gives the whole flowline that the dam is on)."""
    m_lon = M_PER_DEG_LAT * math.cos(math.radians(lat))
    p = np.array([((q[0] - lon) * m_lon / 0.3048, (q[1] - lat) * M_PER_DEG_LAT / 0.3048) for q in flowline], float)
    a, v = p[:-1], np.diff(p, axis=0)
    long = np.hypot(*v.T)
    t = np.clip(-(a * v).sum(axis=1) / np.maximum(long**2, 1e-9), 0.0, 1.0)
    on = a + t[:, None] * v
    i = int(np.hypot(*on.T).argmin())
    sta = np.concatenate([[0.0], np.cumsum(long)])
    s1 = min(sta[i] + t[i] * long[i] + ahead_ft, sta[-1])
    s0 = min(sta[i] + t[i] * long[i], max(s1 - ahead_ft / 4, 0.0))  # at the very end of the line: along its last stretch
    d = [float(np.interp(s1, sta, p[:, k]) - np.interp(s0, sta, p[:, k])) for k in (0, 1)]
    n = math.hypot(*d) or 1.0
    return d[0] / n, d[1] / n


def solid(v: np.ndarray, step_ft: float) -> np.ndarray:
    """Elevations along a line without the holes of the national data: zeros where the line is high, and what was blended with them at the rim (see hec.ground.mend)."""
    zero = np.flatnonzero(np.abs(v) < 0.5)
    if not len(zero) or not np.nanmedian(v) > 100.0:
        return v
    off = np.abs(np.arange(len(v))[:, None] - zero[None, :]).min(axis=1) * step_ft
    good = v[(off > 350.0) & ~np.isnan(v)]
    return np.where((off <= 350.0) & (v < good.min() - 10.0), np.nan, v) if len(good) and good.min() > 30.0 else v


# The crest over its foot in the lidar, as a share of the dam's height on record: 0.45 to 1.6 at 211 of 213 dams that show clearly (tailwater hides the foot of some, and quarries lie below others).
# At 10 of 60 that don't, the profile at the inventory's point is outside of these limits: a hill 59 ft high for a dam of 23 ft, or a road of 6 ft for one of 46
LIKE_THE_DAM = (0.3, 2.0)
AHEAD_FT = 50.0  # what counts as "from there on" where the foot of a dam's face is looked for


def like_the_dam(ca: CrestAnalysis, height_ft: Optional[float]) -> CrestAnalysis:
    """The same, or not resolved where that bank is much higher or much lower than the dam on record."""
    if not (ca.resolved and height_ft) or LIKE_THE_DAM[0] * height_ft <= ca.crest_above_toe_ft <= max(LIKE_THE_DAM[1] * height_ft, height_ft + 15.0):
        return ca
    return replace(ca, resolved=False, problems=[f"the 'crest' stands {ca.crest_above_toe_ft:.0f} ft above the ground or water downstream, and the dam is {height_ft:.0f} ft high"])


def foot(ca: CrestAnalysis, height_ft: Optional[float]) -> Optional[tuple[float, float]]:
    """How far the crest stands over the ground where the dam's downstream face ends, and how far down the valley that is, both in ft. None where the profile shows no such face.
    The face ends where the ground falls less than half as steeply from there on, from half the height on record down. The lowest ground further down says nothing about the dam: a stream can fall steeply below it, or run in a
    pit. At 22 of 238 dams it lay more than 5 ft deeper than the dam on record is high, and this foot does at 7 of them."""
    line = np.array([(s, z) for s, z in ca.valley_profile if z == z])
    high = float(height_ft or 0.0)
    top = np.flatnonzero(np.abs(line[:, 1] - ca.crest_elev_ft) < 1e-6)
    if not len(top) or len(line) - top[0] < 4:
        return None
    d, z = line[top[0]:, 0] - line[top[0], 0], line[top[0]:, 1]
    at = lambda x: np.interp(x, d, z)  # noqa: E731
    g = np.arange(0.0, min(d[-1] - AHEAD_FT, 4.0 * high + 100.0 if high else math.inf) + 0.1, 12.5)
    steepest = np.maximum.accumulate((at(np.maximum(g - 25.0, 0.0)) - at(g)) / 25.0)
    ends = np.flatnonzero((z[0] - at(g) >= max(0.5 * high, 4.0)) & ((at(g) - at(g + AHEAD_FT)) / AHEAD_FT < 0.5 * steepest))
    if not len(ends):
        return None
    k = g[ends[0]]
    return float(z[0] - at(np.arange(k, k + 25.1, 12.5)).min()), float(k)


def analyze_crest(z: Sampler, lon: float, lat: float, flow: tuple[float, float], crest_length_ft: float,
                  search_ft: float = 500.0, step_ft: float = 25.0, near_ft: float = 250.0) -> CrestAnalysis:
    """near_ft: how far up- and downstream of the point the crest can lie."""
    fx, fy = flow
    s = np.arange(-search_ft, search_ft + step_ft, step_ft)
    pts = [_offset(lon, lat, fx * d, fy * d) for d in s]
    zv = solid(np.array([np.nan if v is None else v for v in z(pts)], float), step_ft)
    near = np.abs(s) <= min(near_ft, search_ft)
    i_crest = int(np.nanargmax(np.where(near, zv, np.nan)))
    crest = float(zv[i_crest])
    s0 = s[i_crest]
    down = (s > s0 + 50) & (s <= s0 + 600)
    bed = float(np.nanmin(zv[down])) if down.any() else float(np.nanmin(zv))
    up = (s < s0 - 75) & (s >= s0 - 600)
    ws = None
    if up.sum() >= 4:
        u = zv[up]
        flat = u[np.abs(u - np.nanmedian(u)) < 0.5]
        if len(flat) >= 4:
            ws = float(np.nanmedian(flat))
    clon, clat = pts[i_crest]
    half = crest_length_ft / 2.0
    t = np.arange(-half, half + step_ft / 2, step_ft / 2)
    cp = [_offset(clon, clat, -fy * d, fx * d) for d in t]
    cz = solid(np.array([np.nan if v is None else v for v in z(cp)], float), step_ft / 2)
    core = np.abs(t) <= 0.8 * half  # ignore the abutment ends
    i_low = int(np.nanargmin(np.where(core, cz, np.nan)))
    # a water surface at the toe shows up as several equal (hydro-flattened) returns
    dz = zv[down]
    toe_is_water = bool(np.sum(np.abs(dz - bed) < 0.3) >= 4) if down.any() else False

    problems = []
    edge = float(np.max(np.abs(s[near])))
    if abs(s0) >= edge - step_ft / 2:
        problems.append(f"the highest point is at the edge of the search window ({s0:+.0f} ft), so the profile is a slope, not a crest")
    if crest - bed < 5.0:
        problems.append(f"the 'crest' is only {crest - bed:.1f} ft above the ground or water downstream")
    if np.nanmin(cz[core]) < bed - 1.0:
        problems.append(f"the line across the valley drops to {np.nanmin(cz[core]):.1f} ft, below the toe ({bed:.1f} ft)")
    if ws is not None and crest < ws + 1.0:
        problems.append(f"the 'crest' ({crest:.1f} ft) is not above the reservoir surface ({ws:.1f} ft)")
    return CrestAnalysis(
        clon, clat, crest, bed, toe_is_water, crest - bed, ws, float(cz[i_low]), float(t[i_low]),
        [(float(a), float(b)) for a, b in zip(s, zv)], [(float(a), float(b)) for a, b in zip(t, cz)],
        resolved=not problems, problems=problems,
    )
