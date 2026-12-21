"""Screening terrain analysis at the dam from 3DEP lidar samples.

Given a sampler z(lon, lat) -> elevation (ft, NAVD88) and the local flow direction, find:
  * the embankment crest where it crosses the valley (the high point of the valley profile
    near the NID dam point),
  * the streambed just downstream (the low point within a few hundred feet),
  * the reservoir water surface on the lidar date (flat area upstream),
  * the crest profile across the valley and its lowest point within the dam length.
These are screening values for comparison with NID and design data, never final survey.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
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
    streambed_elev_ft: float
    height_ft: float
    water_surface_ft: Optional[float]
    crest_low_ft: float
    crest_low_offset_ft: float
    valley_profile: list[tuple[float, float]]  # (distance along flow ft, elev ft); + is downstream
    crest_profile: list[tuple[float, float]]  # (offset across valley ft, elev ft)


def _offset(lon: float, lat: float, dx_ft: float, dy_ft: float) -> tuple[float, float]:
    m_lon = M_PER_DEG_LAT * math.cos(math.radians(lat))
    return lon + dx_ft * 0.3048 / m_lon, lat + dy_ft * 0.3048 / M_PER_DEG_LAT


def flow_direction(flowline: list[tuple[float, float]], lon: float, lat: float, ahead_ft: float = 400.0) -> tuple[float, float]:
    """Unit vector (east, north) of the flow at the dam, from a downstream flowline polyline."""
    m_lon = M_PER_DEG_LAT * math.cos(math.radians(lat))
    pts = [((x - lon) * m_lon / 0.3048, (y - lat) * M_PER_DEG_LAT / 0.3048) for x, y in flowline]
    target = next((p for p in pts if math.hypot(*p) >= ahead_ft), pts[-1])
    n = math.hypot(*target) or 1.0
    return target[0] / n, target[1] / n


def analyze_crest(z: Sampler, lon: float, lat: float, flow: tuple[float, float], crest_length_ft: float,
                  search_ft: float = 500.0, step_ft: float = 25.0) -> CrestAnalysis:
    fx, fy = flow
    s = np.arange(-search_ft, search_ft + step_ft, step_ft)
    pts = [_offset(lon, lat, fx * d, fy * d) for d in s]
    zv = np.array([np.nan if v is None else v for v in z(pts)], float)
    near = np.abs(s) <= min(250.0, search_ft)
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
    cz = np.array([np.nan if v is None else v for v in z(cp)], float)
    core = np.abs(t) <= 0.8 * half  # ignore the abutment ends
    i_low = int(np.nanargmin(np.where(core, cz, np.nan)))
    return CrestAnalysis(
        clon, clat, crest, bed, crest - bed, ws, float(cz[i_low]), float(t[i_low]),
        [(float(a), float(b)) for a, b in zip(s, zv)], [(float(a), float(b)) for a, b in zip(t, cz)],
    )
