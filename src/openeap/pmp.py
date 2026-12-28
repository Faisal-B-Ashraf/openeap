"""24-hour all-season PMP from NOAA HMR-51 at a dam, for its drainage area.

HMR-51 (Schreiner and Riedel, 1978) publishes PMP east of the 105th meridian only as maps: one per
duration (6, 12, 24, 48, 72 hr) and storm area (10, 200, 1,000, 5,000, 10,000, 20,000 sq mi). OpenEAP
carries the six 24-hour maps as a 0.25-degree grid (config/hmr51_24hr.csv; how they were digitized and
checked is in tools/hmr51/README.md) and reads it here:

* at the dam: bilinear interpolation between the four surrounding grid points, on each of the six maps;
* for the drainage area: straight-line interpolation of log(depth) against log(area) between the two
  maps that bracket the area. Basins smaller than 10 sq mi take the 10 sq mi depth, the smallest area
  HMR-51 publishes (common practice; PMP keeps rising as the area shrinks, so the engineer signs off on it).

The result carries the figures used and two caveats from the report itself: the stippled regions (HMR-51
Sec 1.4.2: terrain effects not evaluated, estimates may be deficient) and points beyond the last isohyet.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources

import numpy as np

AREAS = (10.0, 200.0, 1000.0, 5000.0, 10000.0, 20000.0)
FIGURES = {10.0: (20, 50), 200.0: (25, 55), 1000.0: (30, 60), 5000.0: (35, 65), 10000.0: (40, 70), 20000.0: (45, 75)}
REPORT = "NOAA HMR-51 (1978)"
URL = "https://www.weather.gov/media/owp/hdsc_documents/PMP/HMR51.pdf"
WEST_LIMIT = -105.0


WEST = ("A PMP study of the state comes first. Without one, HMR-57 covers the Northwest, HMR-59 California, HMR-49 the Colorado River and the Great Basin, and "
        "HMR-55A the land between the Continental Divide and the 103rd meridian (https://www.weather.gov/owp/hdsc_pmp)")


class OutsideHMR51(ValueError):
    """The dam or its drainage area is outside what HMR-51 covers."""


@dataclass
class PMPEstimate:
    depth_in: float
    area_sqmi: float
    area_used_sqmi: float
    figures: list[int]
    by_area_in: dict[float, float]
    stippled: bool = False
    stipple_edge: bool = False
    beyond: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def source(self) -> str:
        figs = " and ".join(f"Fig {f} ({_area(a)} sq mi, report p. {FIGURES[a][1]})"
                            for a in AREAS for f in self.figures if FIGURES[a][0] == f)
        if len(self.figures) == 1:
            small = " (smallest HMR-51 storm area)" if self.area_sqmi < AREAS[0] else ""
            how = f"{figs}{small} read at the dam; drainage area {self.area_sqmi:g} sq mi"
        else:
            how = f"{figs} read at the dam, log-log interpolation to the {self.area_sqmi:g} sq mi drainage area"
        return f"{REPORT}, 24-hr all-season PMP: {how}"

    def caveats(self) -> list[str]:
        out = []
        if self.stippled:
            out.append("The dam is in a stippled region of the HMR-51 maps (Sec 1.4.2): terrain effects were not "
                       "evaluated there and the report says the estimates might be deficient. Check for a state or "
                       "site-specific PMP study.")
        elif self.stipple_edge:
            out.append("The dam is at the edge of a stippled region of the HMR-51 maps (Sec 1.4.2, terrain effects not "
                       "evaluated, estimates might be deficient). Look at the printed figure and decide whether the "
                       "caveat applies.")
        if self.beyond:
            out.append("The dam lies beyond the last isohyet on one of the maps used; the value of the nearest "
                       "isohyet is held. Read the printed map to confirm.")
        return out + self.notes


def _area(a: float) -> str:
    return f"{a:,.0f}"


@lru_cache(maxsize=1)
def _grid():
    text = resources.files("openeap.config").joinpath("hmr51_24hr.csv").read_text(encoding="utf-8")
    rows = [ln for ln in text.splitlines() if ln and not ln.startswith("#")][1:]
    a = np.array([[float(x) for x in ln.split(",")] for ln in rows])
    lons, lats = np.unique(a[:, 0]), np.unique(a[:, 1])
    depth = np.full((len(AREAS), len(lats), len(lons)), np.nan)
    beyond = np.zeros((len(lats), len(lons)), int)
    stip = np.zeros((len(lats), len(lons)), int)
    i, j = np.searchsorted(lats, a[:, 1]), np.searchsorted(lons, a[:, 0])
    for k in range(len(AREAS)):
        depth[k, i, j] = a[:, 2 + k]
    beyond[i, j] = a[:, 8].astype(int)
    stip[i, j] = a[:, 9].astype(int)
    return lons, lats, depth, beyond, stip


def at_point(lat: float, lon: float) -> tuple[dict[float, float], int, float]:
    """Depths on the six 24-hr maps at a point, the 'beyond' bit mask, and the stippled share (0 to 1, bilinear
    weight of the surrounding grid points that are stippled: 0.5 or more is inside, less is at the edge)."""
    if lon < WEST_LIMIT:
        raise OutsideHMR51(f"the dam stands at a longitude of {lon:.3f}, west of the 105th meridian, where the maps of HMR-51 end. {WEST}")
    lons, lats, depth, beyond, stip = _grid()
    if not (lons[0] <= lon <= lons[-1] and lats[0] <= lat <= lats[-1]):
        raise OutsideHMR51(f"({lat:.3f}, {lon:.3f}) is outside the HMR-51 maps")
    j = min(int(np.searchsorted(lons, lon, side="right")) - 1, len(lons) - 2)
    i = min(int(np.searchsorted(lats, lat, side="right")) - 1, len(lats) - 2)
    tx = (lon - lons[j]) / (lons[j + 1] - lons[j])
    ty = (lat - lats[i]) / (lats[i + 1] - lats[i])
    w = np.array([(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty])
    cells = [(i, j), (i, j + 1), (i + 1, j), (i + 1, j + 1)]
    out = {}
    for k, a in enumerate(AREAS):
        v = np.array([depth[k, r, c] for r, c in cells])
        if np.isnan(v).any():
            raise OutsideHMR51(f"({lat:.3f}, {lon:.3f}) is at the edge of the HMR-51 maps; read the printed figures")
        out[a] = round(float(v @ w), 2)
    used = [(r, c) for (r, c), wt in zip(cells, w) if wt > 1e-9]
    mask = 0
    for r, c in used:
        mask |= int(beyond[r, c])
    share = float(sum(wt for (r, c), wt in zip(cells, w) if stip[r, c]))
    return out, mask, round(share, 3)


def hmr51_24hr(lat: float, lon: float, area_sqmi: float) -> PMPEstimate:
    """24-hour PMP depth (in) at the dam for its drainage area, from the HMR-51 maps."""
    if not area_sqmi or area_sqmi <= 0:
        raise OutsideHMR51("drainage area is needed to read the PMP")
    if area_sqmi > AREAS[-1]:
        raise OutsideHMR51(f"drainage area {area_sqmi:g} sq mi exceeds 20,000 sq mi, the largest HMR-51 storm area")
    by_area, mask, share = at_point(lat, lon)
    notes = []
    if area_sqmi <= AREAS[0]:
        used = AREAS[0]
        depth, figs, idx = by_area[used], [FIGURES[used][0]], [0]
        if area_sqmi < AREAS[0]:
            notes.append(f"The basin ({area_sqmi:g} sq mi) is smaller than 10 sq mi, the smallest HMR-51 storm area; the "
                         "10 sq mi depth is used, as is common practice.")
    else:
        used = area_sqmi
        k = next(n for n in range(1, len(AREAS)) if area_sqmi <= AREAS[n])
        a0, a1 = AREAS[k - 1], AREAS[k]
        d0, d1 = by_area[a0], by_area[a1]
        t = (math.log(area_sqmi) - math.log(a0)) / (math.log(a1) - math.log(a0))
        depth = math.exp(math.log(d0) + t * (math.log(d1) - math.log(d0)))
        figs, idx = [FIGURES[a0][0], FIGURES[a1][0]], [k - 1, k]
    beyond = any(mask & (1 << n) for n in idx)
    return PMPEstimate(round(depth, 1), float(area_sqmi), float(used), figs, by_area, share >= 0.5, 0.0 < share < 0.5,
                       bool(beyond), notes)
