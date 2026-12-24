"""Read a finished HEC-RAS plan (.p##.hdf) and turn it into what the EAP needs: limits, depths, arrival times, flows.

Depth is the water surface less the lidar ground, so a cell that is partly dry shows its dry part as dry. Between cells
the water surface is sloped, as RAS Mapper draws it.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPolygon, Polygon, mapping

from ..plain import to_yaml, write_text
from ..research import downstream as DS
from . import openings, road_results
from .hms_model import HecError
from .ras_files import AREA, DAM, OUTLET, POOL

GEO = f"Geometry/2D Flow Areas/{AREA}"
BASE = "Results/Unsteady/Output/Output Blocks/Base Output"
SERIES = f"{BASE}/Unsteady Time Series"
HYDRO = "Results/Unsteady/Output/Output Blocks/DSS Hydrograph Output/Unsteady Time Series"
LEVELS = "Storage Areas/Water Surface"
SECTIONS = "Geometry/Cross Sections"
ACCOUNT = "Results/Unsteady/Summary/Volume Accounting"
WET_FT = 0.1  # the limit on the maps: ground under more water than this
ARRIVAL_FT = 1.0  # FEMA P-946 Section 11.3.2.5: water 1 ft above the run with the dam intact
MAX_PIXELS = 25e6
FLIPS = 5  # outputs over which the flow at the dam is compared with the pool, at least
SETTLED_FT = 0.015  # how well HEC-RAS settles the pool's level in a step: it stops at 0.01 ft, and measured levels go up and down by a little more
EDGE_FT = 1.0  # depths further than this from the limit's are cut to it before the line is drawn, so that a deep cell beside a dry one does not push it out


@dataclass
class Mesh:
    centers: np.ndarray
    low: np.ndarray  # lowest ground in each cell
    face_cells: np.ndarray
    toward: np.ndarray  # +1 where flow on a face is positive from its first cell to its second
    real: np.ndarray  # False for the ghost cells HEC-RAS adds outside the edge
    area: Optional[np.ndarray] = None  # square feet; None for cross sections
    rim: Optional[np.ndarray] = None  # the lowest ground along a cell's part of the mesh's edge

    @property
    def edge(self) -> np.ndarray:
        """Real cells on the edge of the mesh."""
        a, b = self.face_cells.T
        out = np.zeros(len(self.centers), bool)
        out[a[~self.real[b]]] = True
        out[b[~self.real[a]]] = True
        return out & self.real


@dataclass
class Plan:
    """One finished plan. Times are hours from the start of the run."""
    sid: str
    mesh: Mesh
    t_hr: np.ndarray
    wse: np.ndarray  # time by cell, dry cells at their lowest ground
    top: np.ndarray  # highest water surface in each cell
    top_hr: np.ndarray
    face_flow: Optional[np.ndarray]
    dam_flow: np.ndarray
    pool: np.ndarray
    breach_hr: Optional[float]
    breach_width: Optional[np.ndarray]
    outlet_flow: np.ndarray  # all that leaves the model
    volume_error_pct: float
    ws_error_ft: float
    seconds: str = ""
    side: dict[str, np.ndarray] = field(default_factory=dict)
    made_early_pct: float = float("nan")  # made_early()
    dam_hr: Optional[np.ndarray] = None  # the times of dam_flow and pool, which HEC-RAS writes more often than the maps. None: those of the maps
    hec_volume_pct: float = float("nan")  # the volume error in HEC-RAS's own words, where volume_error_pct is OpenEAP's (volume_error)
    more_out: dict[str, np.ndarray] = field(default_factory=dict)  # the part of outlet_flow that leaves beside the river's own way out: ras_files.Outflow
    wrong_tables: list = field(default_factory=list)  # 1D: (road's name, level on the project's datum, road_tables.Step) where HEC-RAS's table for a road still holds the water too high

    def __post_init__(self):
        if self.dam_hr is None:
            self.dam_hr = self.t_hr


def _attr(x, name, default=None):
    v = x.attrs.get(name, default)
    v = v[0] if isinstance(v, np.ndarray) and v.shape == (1,) else v
    return v.decode(errors="replace") if isinstance(v, bytes) else v


def _num(v, default: float = float("nan")) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def in_the_cells(f) -> Optional[tuple[float, float]]:
    """The water in the river's cells when the clock starts and when it stops, in the unit of HEC-RAS's volume account. None for a run without such cells, which are those of the 1D finite volume
    solver, and for more than one reach."""
    at, info, table, level = (f.get(k) for k in (f"{SECTIONS}/Attributes", f"{SECTIONS}/Property Tables/Cell Info", f"{SECTIONS}/Property Tables/Cell Value", f"{SERIES}/Cross Sections/Cells"))
    if any(x is None for x in (at, info, table, level)) or level.shape[1] != len(info) + 2 or len({(x["River"], x["Reach"]) for x in at[()]}) != 1:
        return None
    ends, rows = np.array([level[0], level[len(level) - 1]], float)[:, 1:-1], table[()].astype(float)  # a cell outside each end of the reach comes with them
    water = np.zeros(2)
    for k, (i, n) in enumerate(info[()]):
        h, v, area = rows[i:i + n].T[:3]
        water += np.interp(ends[:, k], h, v) + np.maximum(ends[:, k] - h[-1], 0.0) * area[-1]
    unit = 43560.0 if "acre" in str(_attr(f[ACCOUNT], "Vol Accounting in", "Acre Feet")).lower() else 1000.0
    return float(water[0] / unit), float(water[1] / unit)


def volume_error(f) -> tuple[float, float, float]:
    """(water made (+) or lost (-) in the whole run in the unit of HEC-RAS's volume account, the same in percent, the percentage that HEC-RAS gives); NaN from a file without them.

    HEC-RAS's account adds a river up from its cross sections. The finite volume solver keeps the water in cells between them, each with its own level and table of volumes, and the two sums differ.
    So the account names an error where none is: 6.7% at a run that had not lost a drop by its cells (found by experiment, HEC-RAS 6.6). Here the river's part comes from the cells."""
    v = f.get(ACCOUNT)
    if v is None:
        return (float("nan"),) * 3
    error, pct = _num(_attr(v, "Error")), _num(_attr(v, "Error Percent"))
    river = v.get("Volume Accounting 1D")
    cells = in_the_cells(f) if river is not None else None
    if cells is None:
        return error, pct, pct
    had, has = (_num(_attr(river, k)) for k in ("Reach Start 1D", "Reach Final 1D"))
    own = error - (has - had) + (cells[1] - cells[0])
    came = _num(_attr(v, "Volume Starting")) - had + cells[0] + _num(_attr(v, "Total Boundary Flux of Water In"))
    return (own, 100.0 * abs(own) / came, pct) if np.isfinite(own) and came > 0 else (error, pct, pct)


def hydrograph(f, flow: str, column: int) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """(hours, a column of `flow`, the pool) as HEC-RAS writes its hydrographs, which is more often than the maps. None from a file without them."""
    g = f.get(HYDRO)
    if g is None or any(k not in g for k in ("Time", flow, LEVELS)):
        return None
    t, q, z = g["Time"][()].astype(float) * 24.0, g[flow][()][:, column].astype(float), g[LEVELS][()][:, 0].astype(float)
    n = min(len(t), len(q), len(z))
    return (t[:n], q[:n], z[:n]) if n > 1 else None


def through_structures(conns, flow: np.ndarray, face_cells: np.ndarray, toward: np.ndarray) -> None:
    """Put the flow over and through each road that is a structure of its own into the flow of the cell faces it stands on. HEC-RAS writes 0 for those."""
    for name in conns:
        g = conns[name]
        if not hasattr(g, "keys") or not {"Headwater Cells", "Tailwater Cells", "HW TW Segments"} <= set(g):
            continue
        hw, tw, q = g["Headwater Cells"][()].astype(int), g["Tailwater Cells"][()].astype(int), g["HW TW Segments/Flow"][()]
        a, b = face_cells.T
        for i, (up, down) in enumerate(zip(hw, tw)):
            k = np.flatnonzero(((a == up) & (b == down)) | ((a == down) & (b == up)))
            if len(k) and i < q.shape[1]:
                flow[:, k[0]] += q[:, i] * toward[k[0]] * (1.0 if a[k[0]] == up else -1.0)


def _rim(z, face_cells: np.ndarray, real: np.ndarray) -> Optional[np.ndarray]:
    if z is None:
        return None
    out, z = np.full(len(real), np.nan), z[()].astype(float)
    for a, b in (face_cells.T, face_cells.T[::-1]):
        k = real[a] & ~real[b]
        np.fmin.at(out, a[k], z[k])
    return out


def read(hdf: Path, sid: str) -> Plan:
    import h5py

    try:
        with h5py.File(hdf, "r") as f:
            c = f[f"{GEO}/Cells Center Coordinate"][()]
            low = f[f"{GEO}/Cells Minimum Elevation"][()].astype(float)
            fc = f[f"{GEO}/Faces Cell Indexes"][()].astype(int)
            nv = f[f"{GEO}/Faces NormalUnitVector and Length"][()]
            real = np.isfinite(low)
            fp = f.get(f"{GEO}/Cells FacePoint Indexes")
            if fp is not None:  # a ghost cell has only the two ends of its face
                real &= (fp[()] >= 0).sum(axis=1) > 2
            toward = np.where(((c[fc[:, 1]] - c[fc[:, 0]]) * nv[:, :2]).sum(axis=1) >= 0, 1.0, -1.0)
            size = f.get(f"{GEO}/Cells Surface Area")
            mesh = Mesh(c, low, fc, toward, real, None if size is None else np.maximum(size[()].astype(float), 0.0), _rim(f.get(f"{GEO}/Faces Minimum Elevation"), fc, real))
            t = f[f"{SERIES}/Time"][()].astype(float) * 24.0
            a = f[f"{SERIES}/2D Flow Areas/{AREA}"]
            wse = a["Water Surface"][()].astype("float32")
            top = f[f"{BASE}/Summary Output/2D Flow Areas/{AREA}/Maximum Water Surface"][()]
            q = a["Face Flow"][()].astype("float32") if "Face Flow" in a else None
            if q is not None:
                through_structures(f[f"{SERIES}/SA 2D Area Conn"], q, fc, toward)
            dam = f[f"{SERIES}/SA 2D Area Conn/{DAM}"]
            total = dam["Structure Variables"][()][:, 0].astype(float)
            br, width = None, None
            if "Breaching Variables" in dam:
                b = dam["Breaching Variables"]
                width = np.nan_to_num(b[()][:, 2].astype(float))
                br = _num(_attr(b, "Breach at Time (Days)")) * 24.0
                if not np.isfinite(br):
                    open_ = np.flatnonzero(np.nan_to_num(b[()][:, 6].astype(float)) > 0)
                    br = float(t[max(open_[0] - 1, 0)]) if len(open_) else None
            pool = f[f"{SERIES}/{LEVELS}"][()][:, 0].astype(float)
            often = hydrograph(f, f"SA 2D Area Conn/{DAM}/Structure Variables", 0) or (t, total, pool)
            bcs = a.get("Boundary Conditions") or f.get(f"{SERIES}/Boundary Conditions")
            flows = {k: bcs[k][()][:, 1].astype(float) for k in (bcs or {}) if " - " not in k}
            s = f["Results/Unsteady/Summary"]
            _, err, _ = volume_error(f)
            took = _attr(s, "Computation Time Total", "")
            ws_err = _num(_attr(s, "Maximum WSEL Error"))
    except KeyError as e:
        raise HecError(f"The HEC-RAS result file {hdf.name} does not hold what is expected: {e}") from None
    except OSError as e:
        raise HecError(f"The HEC-RAS result file {hdf.name} cannot be read ({e}).") from None
    wse = np.where(np.isnan(low), np.nan, np.fmax(wse, low))
    more = {k: v for k, v in flows.items() if k.startswith(f"{OUTLET} ")}
    return Plan(sid, mesh, t, wse, np.fmax(top[0].astype(float), low), top[1].astype(float) * 24.0, q, often[1], often[2], br, width,
                sum(more.values(), flows.get(OUTLET, np.zeros(len(t)))), err, ws_err, str(took or ""), {k: v for k, v in flows.items() if k != OUTLET and k not in more}, dam_hr=often[0], more_out=more)


def left_the_pool(t_hr: np.ndarray, pool: np.ndarray, elev_volume: list[tuple[float, float]], inflow: tuple[int, np.ndarray]) -> np.ndarray:
    """What left the reservoir on average between each two of these times, cfs: what flowed in less what the reservoir gained."""
    e, v = np.array(elev_volume, float).T
    dt, q = inflow
    into = np.interp(t_hr - t_hr[0], np.arange(len(q)) * dt / 60.0, q)
    return (into[1:] + into[:-1]) / 2 - np.diff(np.interp(pool, e, v)) * 43560.0 / np.maximum(np.diff(t_hr) * 3600.0, 1e-6)


def made_early(pl: Plan, elev_volume: list[tuple[float, float]], inflow: tuple[int, np.ndarray], tail: float = 0.1) -> float:
    """How much of the water out of the reservoir HEC-RAS had made (+) or lost (-), in percent, when the flow at the dam had fallen to a tenth of its peak. What it makes later, while
    the last water trickles out between two levels that are almost the same, adds nothing to the peaks and the depths. NaN without a breach, when the flow never falls that low, or
    when fewer than 5 outputs lie above half of the peak: their sum is then not good to 1%."""
    k = int(np.argmax(pl.dam_flow))
    low = np.flatnonzero(pl.dam_flow[k:] <= tail * pl.dam_flow[k])
    n = k + int(low[0]) + 1 if len(low) else 0
    if pl.breach_hr is None or (pl.dam_flow[:n] > 0.5 * pl.dam_flow[k]).sum() < 5:
        return float("nan")
    out = float(np.trapezoid(pl.dam_flow[:n], pl.dam_hr[:n]))
    came = float((left_the_pool(pl.dam_hr[:n], pl.pool[:n], elev_volume, inflow) * np.diff(pl.dam_hr[:n])).sum())
    return 100.0 * (out - came) / came if came > 0 else float("nan")


def steps_to_compare(t_hr: np.ndarray, pool: np.ndarray, q: np.ndarray, elev_volume: list[tuple[float, float]]) -> int:
    """Over how many steps between outputs the flow at the dam is compared with the pool: so many that what HEC-RAS leaves open in the pool's level makes up 1% of the peak at most. The level of
    a large lake falls slowly, and a hundredth of a foot of it is a lot of water for the few seconds between two outputs."""
    e, v = np.array(elev_volume, float).T
    at = float(pool[int(np.argmax(q))])
    acres = float(np.interp(at + 0.5, e, v) - np.interp(at - 0.5, e, v))
    dt = max(float(np.median(np.diff(t_hr))) * 3600.0, 1e-6)
    return int(np.clip(np.ceil(SETTLED_FT * acres * 43560.0 / (0.01 * max(float(q.max()), 1.0) * dt)), FLIPS, max(len(q) // 4, FLIPS)))


def off_the_pool(q: np.ndarray, left: np.ndarray, mean: Optional[np.ndarray] = None, n: int = FLIPS) -> np.ndarray:
    """How far the flow written at the dam (at each output) is from what left the pool (between each two), as a share of the peak, over every n steps between outputs: their averages, and
    the single flows. Where the flood itself changes from one output to the next, a single flow is not the average around it, so only what goes beyond that change counts.
    mean: the average flow between each two, where flows in between are known."""
    if len(left) < n + 2:
        return np.zeros(1)
    even = np.convolve(np.ones(n) / n, (0.5, 0.5))  # levels that are too high and too low by turns
    run = lambda x: np.convolve(x, even, "valid")  # noqa: E731
    change = np.abs(np.diff(left))
    near = np.maximum(change, np.maximum(np.append(change[1:], 0.0), np.append(0.0, change[:-1])))
    single = np.append(np.maximum(np.abs(q[1:-1] - (left[1:] + left[:-1]) / 2) - near, 0.0), 0.0)
    return np.maximum(np.abs(run(((q[1:] + q[:-1]) / 2 if mean is None else mean) - left)), run(single)) / max(float(run(left).max()), 1.0)


def follow_the_pool(pl: Plan, elev_volume: list[tuple[float, float]], inflow: tuple[int, np.ndarray], least: float = 0.03) -> float:
    """In 2D HEC-RAS works out the flow through the dam from the levels of the step before. Where the water below the dam stands almost as high as the pool, or higher, that flow can jump from
    one step to the next, and the flows it writes are single steps of that. The valley gets the average of them. So does the pool, which falls evenly. From the first place where
    the two differ by more than `least` of the peak, the hydrograph is taken from the pool. Returns the largest difference as a share of the peak, 0 if there is none."""
    t, q = pl.dam_hr, pl.dam_flow
    left = left_the_pool(t, pl.pool, elev_volume, inflow)
    n = steps_to_compare(t, pl.pool, q, elev_volume)
    off = off_the_pool(q, left, n=n)
    if off.max() <= least:
        return 0.0
    first = int(np.argmax(off > least))
    if len(t) > 50 * FLIPS:  # what left within a short step is noisy. A third of the steps, so that the peak is not cut down with the noise
        k = max(n // 3, FLIPS)
        left = np.convolve(np.pad(left, (k // 2, k - k // 2), "edge"), np.convolve(np.ones(k) / k, (0.5, 0.5)), "valid")
    pl.dam_flow = np.concatenate([q[:first + 1], np.maximum(np.interp(t[first + 1:], (t[1:] + t[:-1]) / 2, left), 0.0)])
    return float(off.max())


# ------------------------------------------------------------------ depth on the ground


def pixel_ft(area: Polygon, ground) -> float:
    """The step of the grid a flood line is drawn from: the terrain's own, unless that makes too many points."""
    x0, y0, x1, y1 = area.bounds
    return ground.step * max(int(np.ceil(np.sqrt((x1 - x0) * (y1 - y0) / ground.step**2 / MAX_PIXELS))), int(np.ceil(5.0 / ground.step)))


class Depth:
    """The highest water of one plan over the terrain grid."""

    def __init__(self, pl: Plan, ground, area: Polygon):
        from scipy.spatial import cKDTree

        self.pl, self.ground = pl, ground
        m = pl.mesh
        self.idx = np.flatnonzero(m.real)
        self.tree = cKDTree(m.centers[self.idx])
        self.wet = pl.top[self.idx] > m.low[self.idx] + 0.01
        self.area = area
        shapely.prepare(self.area)
        a, b = m.face_cells.T
        two = m.real[a] & m.real[b]
        self.near = np.sqrt(np.median(np.sum((m.centers[a[two]] - m.centers[b[two]]) ** 2, axis=1))) if two.any() else 100.0

    def cell(self, xy) -> np.ndarray:
        """Mesh cell at each point (-1 outside the flow area)."""
        p = np.asarray(xy, float).reshape(-1, 2)
        i = self.tree.query(p)[1]
        return np.where(shapely.contains_xy(self.area, p[:, 0], p[:, 1]), self.idx[i], -1)

    def surface(self, p: np.ndarray) -> np.ndarray:
        """Highest water surface at points: sloped between the wet cells around; NaN in a dry cell."""
        d, i = self.tree.query(p, k=min(4, len(self.idx)))
        w = np.where(self.wet[i] & (d < 1.6 * self.near), 1.0 / np.maximum(d, 1.0) ** 2, 0.0)
        w[:, 0] = np.where(self.wet[i[:, 0]], np.maximum(w[:, 0], 1e-9), 0.0)
        tot = w.sum(axis=1)
        z = self.pl.top[self.idx][i]
        out = np.where(tot > 0, (w * np.where(w > 0, z, 0.0)).sum(axis=1) / np.maximum(tot, 1e-30), np.nan)
        return np.where(self.wet[i[:, 0]], out, np.nan)

    def at(self, xy) -> np.ndarray:
        """Greatest depth over the ground at points, 0 where it stays dry, NaN outside the flow area."""
        p = np.asarray(xy, float).reshape(-1, 2)
        inside = shapely.contains_xy(self.area, p[:, 0], p[:, 1])
        d = self.surface(p) - self.ground.at(p)
        return np.where(inside, np.nan_to_num(np.fmax(d, 0.0)), np.nan)

    def limit(self, least: float = WET_FT):
        """The flooded ground as one shape, in the model's feet."""
        return draw_limit(self.area, self.ground, lambda p: self.surface(p) - self.ground.at(p), least, self.near / 2)


def fed(parts: list, dep, ground, river: np.ndarray, near_ft: float = 150.0) -> np.ndarray:
    """Which pieces of a limit the river's flood reaches, also through a gap too narrow to draw: at the river, or with no ground on the lowest way to it higher
    than the piece's own water."""
    from .ras_scene import spill_level

    line, out = LineString(river), np.ones(len(parts), bool)
    for i, p in enumerate(parts):
        if p.distance(line) <= near_ft:
            continue
        x0, y0, x1, y1 = p.bounds
        s = max(ground.step, np.sqrt((x1 - x0) * (y1 - y0) / 2000.0))
        q = np.column_stack([m.ravel() for m in np.meshgrid(np.arange(x0, x1 + s, s), np.arange(y0, y1 + s, s))])
        q = q[shapely.contains_xy(p, q[:, 0], q[:, 1])]
        q = q if len(q) else shapely.get_coordinates(p.representative_point())
        z = ground.at(q)
        if np.isnan(z).all():
            continue
        a = q[int(np.nanargmin(z))]
        level = float(dep.surface(a[None])[0])
        near = np.array(line.interpolate(line.project(Polygon(p.exterior).centroid)).coords[0])
        beside = near + np.column_stack([m.ravel() for m in np.meshgrid(np.arange(-60.0, 61.0, 10.0), np.arange(-60.0, 61.0, 10.0))])
        z = ground.at(beside)
        if np.isfinite(level) and not np.isnan(z).all():
            out[i] = spill_level(ground, a, beside[int(np.nanargmin(z))]) <= level + 0.5
    return out


def draw_limit(area: Polygon, ground, depth, least: float, smallest_ft: float):
    """The ground in `area` under more than `least` of water; depth(points) is NaN where it is dry. The line runs between the grid points where the
    depth passes `least`, not along the pixels, and its corners are rounded over two pixels (eap/limits.py). Patches and dry spots under
    smallest_ft across are left out."""
    from contourpy import FillType, contour_generator

    from ..eap.limits import smoothed

    x0, y0, x1, y1 = area.bounds
    s = pixel_ft(area, ground)
    xs, ys = np.arange(x0 - s / 2, x1 + s, s), np.arange(y0 - s / 2, y1 + s, s)  # one row of points outside, so that every line closes
    rows = max(int(2e6 // max(len(xs), 1)), 2)
    shapely.prepare(area)
    polys, last = [], None
    for r in range(0, len(ys), rows):
        Y, X = np.meshgrid(ys[r:r + rows], xs, indexing="ij")
        p = np.column_stack((X.ravel(), Y.ravel()))
        over = np.full(len(p), -EDGE_FT)
        ok = np.flatnonzero(shapely.contains_xy(area, p[:, 0], p[:, 1]))
        if len(ok):
            over[ok] = np.clip(np.nan_to_num(depth(p[ok]) - least, nan=-EDGE_FT), -EDGE_FT, EDGE_FT)
        over = over.reshape(X.shape)
        y = ys[r:r + rows]
        if last is not None:  # the strips share a row
            over, y = np.vstack([last[0], over]), np.concatenate([last[1], y])
        last = over[-1:], y[-1:]
        if len(y) < 2 or not (over > 0).any():
            continue
        pts, offs = contour_generator(xs, y, over, name="serial", fill_type=FillType.OuterOffset).filled(0.0, 2 * EDGE_FT)
        for c, o in zip(pts, offs):
            rings = [c[i:j] for i, j in zip(o[:-1], o[1:]) if j - i > 3]
            if rings:
                polys.append(Polygon(rings[0], rings[1:]).buffer(0))
    least_area = smallest_ft**2
    polys = [Polygon(q.exterior, [h for h in q.interiors if Polygon(h).area > least_area]) for q in shapely.get_parts(shapely.unary_union(polys))
             if q.geom_type == "Polygon" and q.area > least_area]
    return smoothed(shapely.unary_union(polys), s) if polys else MultiPolygon()


# ------------------------------------------------------------------ times and flows


def arrival(pl: Plan, base: Optional[Plan], cells: np.ndarray, ground: np.ndarray, since: Optional[np.ndarray] = None) -> np.ndarray:
    """Hours after the breach starts until the water stands 1 ft above what the run without the breach has at that time (or above
    the ground, where that is dry). NaN where it never does. Without such a run the water is measured from its level at `since`, the hour the
    flood got to the place above, so that side streams filling a dry bed are not taken for the flood."""
    return _stay(pl, base, cells, ground, since)[0]


def _stay(pl: Plan, base: Optional[Plan], cells, ground, since=None) -> tuple[np.ndarray, np.ndarray]:
    """(arrival, hours the water then stays 1 ft up) for each cell. The hours are NaN where it is still up when the run ends."""
    t0 = pl.breach_hr if pl.breach_hr is not None else (base.breach_hr if base is not None and base.breach_hr is not None else 0.0)
    out, stay = np.full(len(cells), np.nan), np.full(len(cells), np.nan)
    first = np.zeros(len(cells)) if since is None or base is not None else np.nan_to_num(since)
    for j, (c, g) in enumerate(zip(cells, ground)):
        if c < 0:
            continue
        w = pl.wse[:, c].astype(float)
        if base is not None:
            b = np.interp(pl.t_hr, base.t_hr, base.wse[:, c])
        else:
            b = np.full(len(w), float(np.interp(t0 + first[j], pl.t_hr, w)))
        over = w - np.fmax(b, g if np.isfinite(g) else -np.inf) - ARRIVAL_FT
        k = np.flatnonzero((over >= 0) & (pl.t_hr >= t0 + first[j]))
        if not len(k):
            continue
        last, k = int(k[-1]), int(k[0])
        t = pl.t_hr[k]
        if k and over[k - 1] < 0:  # between two outputs
            t = pl.t_hr[k - 1] + (pl.t_hr[k] - pl.t_hr[k - 1]) * (-over[k - 1]) / (over[k] - over[k - 1])
        out[j] = max(float(t) - t0, 0.0)
        if last < len(over) - 1:
            stay[j] = float(pl.t_hr[last]) - t0 - out[j]
    return out, stay


def _in_order(arr: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The flood gets to no place later than to the next one below it: where a low, wide valley floor lets the water rise only a foot or so, the first
    foot can take longer than the way on. Such a place gets the time of the one below, and stays wet that much longer."""
    first = np.where(np.isnan(arr), np.nan, np.fmin.accumulate(arr[::-1])[::-1])
    return first, up + arr - first


class Cuts:
    """Flow down the valley past any distance from the dam: the sum over the faces between the cells above it and below it, in all arms of the flood from the dam. A side stream that still runs in
    a valley of its own there, behind a ridge that stays dry, does not count before it gets to the flood. last: the faces where the water leaves at the lower end; what leaves there has passed too."""

    def __init__(self, mesh: Mesh, river: np.ndarray, last=()):
        self.mesh = mesh
        self.sta = DS.project(mesh.centers, river, DS._stations(river))[0]
        self.dam = river[0]
        self.last = np.zeros(len(mesh.face_cells), bool)
        self.last[np.asarray(last, int)] = True

    def flow(self, pl: Plan, s: float) -> np.ndarray:
        if pl.face_flow is None:
            raise HecError("HEC-RAS did not write the flow through the cell faces, so flows down the valley cannot be read.")
        a, b = self.mesh.face_cells.T
        real = self.mesh.real
        up = real & (self.sta < s)  # past the lower end there is nothing: the ghost cells are down the valley
        use = real[a] & real[b] | self.last
        sign = np.where(use & up[a] & ~up[b], 1.0, np.where(use & ~up[a] & up[b], -1.0, 0.0)) * self.mesh.toward
        use = np.flatnonzero(sign)
        flood = self._from_the_dam(pl, up)[np.where(up[a[use]], a[use], b[use])]
        use = use[flood] if flood.any() else use  # a large cell on a steep way down can stay dry and part the flood
        return pl.face_flow[:, use].astype(float) @ sign[use]

    def _from_the_dam(self, pl: Plan, up: np.ndarray) -> np.ndarray:
        """The cells among `up` that hang together with the water at the foot of the dam, by the highest water in each."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        m = self.mesh
        wet = m.real & up & (pl.top > m.low + WET_FT)
        if not wet.any():
            return wet
        a, b = m.face_cells[wet[m.face_cells].all(axis=1)].T
        part = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(len(wet), len(wet))), directed=False)[1]
        k = np.flatnonzero(wet)
        return wet & (part == part[k[np.hypot(*(m.centers[k] - self.dam).T).argmin()]])


def beside(mesh: Mesh, line: np.ndarray) -> np.ndarray:
    """The faces on the edge of the mesh along a boundary line, which runs beside the edge at the same distance everywhere."""
    a, b = mesh.face_cells.T
    k = np.flatnonzero(mesh.real[a] != mesh.real[b])  # HEC-RAS puts a ghost cell on the middle of each face there
    off = shapely.distance(shapely.points(mesh.centers[np.where(mesh.real[a[k]], b[k], a[k])]), LineString(line))
    return k[off <= 1.5 * off.min(initial=np.inf) + 1.0]


def channel_cell(mesh: Mesh, river: np.ndarray, s: float, reach: float) -> int:
    """The cell with the lowest ground next to the river at a distance from the dam."""
    sta = DS._stations(river)
    p = np.array([np.interp(s, sta, river[:, 0]), np.interp(s, sta, river[:, 1])])
    d = np.hypot(*(mesh.centers - p).T)
    near = np.flatnonzero(mesh.real & (d <= max(reach, d[mesh.real].min() * 1.01)))
    return int(near[np.argmin(mesh.low[near])])


def still_rising(pl: Plan, least: float = 0.2, share: float = 0.01, river: float = 0.0) -> int:
    """Cells where the water rose by more than `least` ft in the last hour: the flood had not got through when the run ended. 0 for ponds that only a stream fills: when the cells are fewer than
    1 in 200 of the wet ones, or took in less than this share of the peak flow at the dam and what the river brings all the time. In Pennsylvania 8 cfs filled the pond behind a blocked highway
    for days, and the run became three days long. river: that flow, cfs."""
    k = int(np.searchsorted(pl.t_hr, pl.t_hr[-1] - 1.0))
    if k >= len(pl.t_hr) - 1:
        return 0
    up = pl.wse[-1, pl.mesh.real] - pl.wse[k, pl.mesh.real]
    up = np.where(np.nan_to_num(up) > least, up, 0.0)
    n, wet = int((up > 0).sum()), int((pl.top[pl.mesh.real] > pl.mesh.low[pl.mesh.real] + 0.1).sum())
    if n <= max(3, wet / 200):
        return 0
    takes = np.inf if pl.mesh.area is None else float((up * pl.mesh.area[pl.mesh.real]).sum()) / (3600.0 * (pl.t_hr[-1] - pl.t_hr[k]))
    return n if takes >= share * np.nanmax(pl.dam_flow) + river else 0


def near_its_peak(pl: Plan, share: float = 0.97, least: float = 0.02) -> bool:
    """Whether the flow at the lower end of a 1D model still stands near its highest when the run ends, so that a higher one may be on its way. least: a rise that matters, of the peak at the dam."""
    q = pl.face_flow[:, -1].astype(float)
    return bool(np.ptp(q) > least * np.nanmax(pl.dam_flow) and q[-1] - q.min() > share * np.ptp(q))


def wet_ground(pl: Plan, scene, river: np.ndarray, least: float = 0.5):
    """The cells the flood reaches along the river, their dry islands filled. It can come in pieces: where the way down is steep and narrow, one of the large cells can stay dry."""
    m = pl.mesh
    i = np.flatnonzero(m.real & (pl.top > m.low + least))
    if not len(i):
        raise HecError("The flood does not leave the dam in the first look at it. Check the breach and the place of the dam on the map.")
    h = 0.5 * scene.cell_ft + 1.0
    c = m.centers[i]
    g = shapely.unary_union(shapely.box(c[:, 0] - h, c[:, 1] - h, c[:, 0] + h, c[:, 1] + h))
    parts, way = list(getattr(g, "geoms", [g])), LineString(river).buffer(scene.cell_ft)
    parts = [p for p in parts if p.intersects(way)] or [max(parts, key=lambda p: p.area)]
    return shapely.unary_union([Polygon(p.exterior) for p in parts])


def flood_ground(pl: Plan, scene, ground, more_ft: float, step: float = 20.0):
    """The ground in and beside the wet cells that is lower than their highest water, or not more than `more_ft` above it. None if no cell got wet. Closer than wet_ground, for a flood
    that is narrower than the cells."""
    m = pl.mesh
    i = np.flatnonzero(m.real & (pl.top > m.low + WET_FT))
    return low_ground(m.centers[i], pl.top[i] + more_ft, Polygon(), ground, scene.cell_ft, scene.cell_ft, step) if len(i) else None


def backwater(pl: Plan, scene, ground, far_ft: float = 5000.0, step: float = 30.0):
    """Ground past the edge of a mesh that the water standing at that edge would run onto, mostly up side valleys: all that is lower than the
    water there and joined to it, at most far_ft away. None if there is none."""
    e = touches_edge(pl, scene, inflows=False)
    return low_ground(pl.mesh.centers[e], pl.top[e], Polygon(scene.perimeter), ground, scene.cell_ft, far_ft, step) if len(e) else None


def low_ground(at: np.ndarray, level: np.ndarray, area, ground, near_ft: float, far_ft: float, step: float, floor: Optional[np.ndarray] = None):
    """Ground outside `area` that is lower than the water at the nearest of the points `at` on its edge, and joined to one of them. floor: the
    lowest ground that counts at each point. None if there is none."""
    from rasterio import features

    got = _lower(at, level, area, ground, near_ft, far_ft, step, floor)
    if got is None:
        return None
    wet = np.zeros(got.shape, bool)
    wet[got.r, got.c] = True
    return shapely.unary_union([shapely.geometry.shape(g) for g, _ in features.shapes(wet.astype("uint8"), mask=wet, transform=got.transform)])


class _Low(NamedTuple):
    """Low ground outside an area, pixel by pixel."""
    r: np.ndarray
    c: np.ndarray
    z: np.ndarray
    piece: np.ndarray  # which of its pieces a pixel belongs to
    by: np.ndarray  # the nearest of the points on the edge
    near: np.ndarray  # and whether that one is close by
    shape: tuple[int, int]
    transform: object
    step: float


def _lower(at: np.ndarray, level: np.ndarray, area, ground, near_ft: float, far_ft: float, step: float, floor: Optional[np.ndarray] = None, unknown: bool = False) -> Optional[_Low]:
    """The pixels of low_ground(). unknown: places without lidar count too."""
    from rasterio import features
    from rasterio.transform import from_origin
    from scipy.ndimage import label
    from scipy.spatial import cKDTree

    s = max(step, ground.step)
    (x0, y0), (x1, y1) = at.min(axis=0) - far_ft, at.max(axis=0) + far_ft
    if not unknown:
        x0, y0 = max(x0, ground.x0), max(y0, ground.y1 - ground.z.shape[0] * ground.step)
        x1, y1 = min(x1, ground.x0 + ground.z.shape[1] * ground.step), min(y1, ground.y1)
    nc, nr = int((x1 - x0) / s), int((y1 - y0) / s)
    if nc < 1 or nr < 1:
        return None
    tf = from_origin(x0, y1, s, s)
    past = np.ones((nr, nc), bool) if area.is_empty else features.rasterize([(area, 1)], out_shape=(nr, nc), transform=tf, dtype="uint8") == 0
    r, c = np.nonzero(past)
    p = np.column_stack((x0 + (c + 0.5) * s, y1 - (r + 0.5) * s))
    d, i = cKDTree(at).query(p, distance_upper_bound=far_ft)
    ok = np.isfinite(d)
    r, c, p, d, i = r[ok], c[ok], p[ok], d[ok], i[ok]
    z = ground.at(p)
    ok = z < level[i]
    if unknown:
        ok |= np.isnan(z)
    if floor is not None:
        ok &= z >= floor[i]
    wet = np.zeros((nr, nc), bool)
    wet[r[ok], c[ok]] = True
    lab, _ = label(wet)
    near = ok & (d <= near_ft + 2 * s)
    ok &= np.isin(lab[r, c], np.unique(lab[r[near], c[near]]))
    return _Low(r[ok], c[ok], z[ok], lab[r[ok], c[ok]], i[ok], near[ok], (nr, nc), tf, s) if ok.any() else None


def touches_edge(pl: Plan, scene, least: float = 0.5, inflows: bool = True) -> np.ndarray:
    """Cells on the edge where the flood stands against the end of the mesh and would spread further. The dam's side and the places where
    water leaves do not count, nor the inflow lines with inflows=True."""
    m = pl.mesh
    ground = m.low if m.rim is None else np.fmax(m.low, m.rim)  # the lowest ground of a large cell can be the river, while its side on the mesh's edge lies high on the hill
    e = np.flatnonzero(m.edge & (pl.top > ground + least))
    if not len(e):
        return e
    skip = [LineString(q).buffer(4 * scene.cell_ft) for q in (scene.outlet_line, *(o.line for o in scene.more_out), *(i.line for i in scene.inflows if inflows))]
    d = scene.dam_line
    mid = d[len(d) // 2]
    skip.append(shapely.Point(mid).buffer(np.hypot(*(d[-1] - d[0])) + 6 * scene.cell_ft))
    out = shapely.contains_xy(shapely.unary_union(skip), m.centers[e, 0], m.centers[e, 1])
    return e[~out]


BEHIND = 0.2  # the room behind the edge matters where it would hold this share of what the cells along that edge hold


def short_of_room(pl: Plan, scene, ground) -> np.ndarray:
    """Those of them whose water would run on over more mesh: the ground behind the edge is lower than it and has room for some of it, or nobody knows that ground. Everywhere else the flood has
    met the hillside, and a wider mesh would show the same flood."""
    e, cell = touches_edge(pl, scene), scene.cell_ft
    top, low = pl.top[e], pl.mesh.low[e]
    got = _lower(pl.mesh.centers[e], top, Polygon(scene.perimeter), ground, cell, 4 * cell, min(30.0, cell / 5), unknown=True) if len(e) else None
    if got is None:
        return e[:0]
    deep = np.where(np.isnan(got.z), top[got.by] - low[got.by], top[got.by] - got.z)
    room = np.bincount(got.piece, deep * got.step**2)
    beside = np.unique(np.column_stack((got.piece, got.by))[got.near], axis=0)  # which cells lie along which piece
    holds = np.bincount(beside[:, 0], (top - low)[beside[:, 1]] * cell**2, len(room))
    return e[np.unique(beside[room[beside[:, 0]] > BEHIND * holds[beside[:, 0]], 1])]


GOES_ON_FT = 1.0  # the ground past the edge of a drawn flood lies this much lower than its water: the flood goes on there


def goes_on(dep, limit, skip, shortest_ft: float = 150.0) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The stretches of a flood's outline that are no shore: the model or the ground it knows ends there, and past them lies ground lower than the water. dep: what drew the limit
    (Depth or ras1d_run.Depth1D). skip: the shape around the ends that the map has words for, the dam and the model's lower end. [(points of the outline, points in the water beside
    them, the water's level there)]"""
    s, area, out = pixel_ft(dep.area, dep.ground), dep.area, []
    shapely.prepare(area)
    for g in shapely.get_parts(limit):
        if g.is_empty or g.length < 2 * shortest_ft:
            continue
        ring = shapely.get_coordinates(shapely.segmentize(shapely.geometry.polygon.orient(g).exterior, max(2 * s, 30.0)))[:-1]
        way = np.roll(ring, -2, axis=0) - np.roll(ring, 2, axis=0)
        n = np.column_stack((way[:, 1], -way[:, 0])) / np.maximum(np.hypot(*way.T), 1e-9)[:, None]  # outward: the shape lies to the left of its outline
        wet = ring - 2.0 * s * n
        level = dep.surface(wet)
        falls = np.fmax(dep.surface(ring - 5.0 * s * n) - level, 0.0) / 3.0  # the water's own slope outward, per pixel
        on = np.isfinite(level) & ~shapely.contains_xy(skip, ring[:, 0], ring[:, 1])
        for far in (2.5, 5.0):
            p = ring + far * s * n
            on &= ~shapely.contains_xy(area, p[:, 0], p[:, 1]) & ~(dep.ground.at(p) > level - falls * (2.0 + far) - GOES_ON_FT)  # no ground at all counts as lower
        if not on.any():
            continue
        k = 0 if on.all() else int(np.flatnonzero(~on)[0])  # start where the outline is a shore
        ring, wet, level, on = (np.roll(x, -k, axis=0) for x in (ring, wet, level, on))
        on[1:-1] |= on[:-2] & on[2:]
        at = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))
        out += [(ring[a:b], wet[a:b], level[a:b]) for a, b in zip(at[::2], at[1::2]) if b - a > 1 and np.hypot(*np.diff(ring[a:b], axis=0).T).sum() >= shortest_ft]
    return out


def _open_ends(sid: str, pl: Plan, ref: Optional[Plan], look, limit, ground, river: np.ndarray, toe: float, back) -> list[dict]:
    """goes_on as GeoJSON lines, with how deep the water stands there and how much of it the dam's failure adds (ref: the same flood with the dam standing)."""
    out = []
    for line, wet, level in goes_on(look.depth, limit, look.ends()):
        lon, lat = back.transform(*line.T)
        z, c = ground.at(wet), look.depth.cell(wet)
        rise = pl.top[c] - np.fmax(ref.top[c], z) if ref is not None else np.full(len(c), np.nan)
        rise = rise[(c >= 0) & np.isfinite(rise)]
        mile = max(LineString(river).project(shapely.Point(line[len(line) // 2])) - toe, 0.0) / 5280.0
        out.append({"type": "Feature", "properties": {"scenario": sid, "depth_ft": round(float(np.nanmax(np.append(level - z, 0.0))), 1), "rise_ft": round(float(np.median(rise)), 2) if len(rise) else None,
                                                      "length_ft": round(float(np.hypot(*np.diff(line, axis=0).T).sum())), "river_mile": round(mile, 2)},
                    "geometry": {"type": "LineString", "coordinates": [[round(float(x), 6), round(float(y), 6)] for x, y in zip(lon, lat)]}})
    return out


# ------------------------------------------------------------------ the results folder


class Places:
    """Where to read the results of a 2D run. ras1d_run.py has the same for cross sections."""

    def __init__(self, pl: Plan, built, river: np.ndarray, toe: float):
        b = built.of(pl.sid)
        self.pl, self.sc, self.river, self.toe = pl, b.scene, river, toe
        self.cuts = Cuts(pl.mesh, river, beside(pl.mesh, b.scene.outlet_line))
        self.depth = Depth(pl, built.ground, Polygon(b.scene.perimeter))

    def first(self) -> int:
        """The cell at the foot of the dam."""
        return channel_cell(self.pl.mesh, self.river, self.toe + 2.0 * self.sc.cell_ft, 3 * self.sc.cell_ft)

    def near(self, s: float) -> int:
        """The cell in the stream at a distance below the dam."""
        return channel_cell(self.pl.mesh, self.river, s, max(300.0, 2 * self.sc.cell_ft))

    def flow(self, s: float) -> np.ndarray:
        return self.cuts.flow(self.pl, s)

    def ends(self):
        """The ground around the dam, the river's own way out and the places where side streams come in: the flood's outline is cut there on purpose."""
        d = self.sc.dam_line
        return shapely.unary_union([LineString(self.sc.outlet_line).buffer(4 * self.sc.cell_ft), *(LineString(i.line).buffer(2 * self.sc.cell_ft) for i in self.sc.inflows),
                                    LineString(d).buffer(4 * self.sc.cell_ft)])

    def beside(self, s: float) -> tuple[int, int]:
        """The cells in the stream above and below a bank."""
        return self.near(max(s - openings.BESIDE_FT, 0.0)), self.near(s + openings.BESIDE_FT)


def write_results(plans: dict[str, Plan], built, run, out: Path, software: str, notes: list[str], inflow_acft: Optional[dict] = None, places_of=Places,
                  method: str = "2d") -> dict:
    """The results in the format of docs/ras_results_format.md, water surfaces back on the project's elevations. Returns a summary."""
    from pyproj import Transformer

    from .ras_scene import Reach

    out.mkdir(parents=True, exist_ok=True)
    for f in out.iterdir():
        if f.is_file():
            f.unlink()
    gr, off, river = built.ground, built.datum, built.river
    fwd = Transformer.from_crs(4326, built.epsg, always_xy=True)
    back = Transformer.from_crs(built.epsg, 4326, always_xy=True)
    base = plans.get("sdf_no_breach")
    rows, places, crossed, summary = [], [], [], {}
    end = DS._stations(river)[-1]
    toe = float(abs((river[0] - built.axis.at) @ built.axis.down)) if len(river) else 0.0  # from the line's start to the dam's
    secs = [(x["river_mile"], x["station_ft"]) for x in built.secs or Reach.of(run).sections if x["station_ft"] <= end + 1.0]
    at = [(s, np.array(fwd.transform(s.longitude, s.latitude))) for s in run.project.downstream]
    t_breach = {k: v.breach_hr for k, v in plans.items()}
    for sid, pl in plans.items():
        ref = base if sid == "sdf" else None
        zero = pl.breach_hr if pl.breach_hr is not None else (t_breach.get("sdf") if sid == "sdf_no_breach" else None)
        zero = 0.0 if zero is None else float(zero)
        look = places_of(pl, built, river, toe)
        dep = look.depth
        k = int(pl.dam_flow.argmax())
        cells = [look.first()] + [look.near(s) for _, s in secs]
        arr, up, got = np.full(len(cells), np.nan), np.full(len(cells), np.nan), np.zeros(len(cells))  # got: when the flood reached this place or the last one above it
        for i, c in enumerate(cells if sid != "sdf_no_breach" else []):
            above = got[i - 1] if i and method != "1d" else 0.0  # a 1D river has settled before the breach: every rise after it is the flood
            arr[i], up[i] = (x[0] for x in _stay(pl, ref, np.array([c]), pl.mesh.low[[c]], np.array([above])))
            got[i] = above if np.isnan(arr[i]) else max(arr[i], above)
        if method == "1d":
            arr, up = _in_order(arr, up)
        for i, c in enumerate(cells):
            rm, q = (0.0, pl.dam_flow) if i == 0 else (secs[i - 1][0], look.flow(secs[i - 1][1]))
            rows.append({"scenario": sid, "xs": "Dam" if i == 0 else f"RM {rm:.2f}", "river_mile": round(rm, 2), "peak_flow_cfs": round(float(q.max())),
                         "peak_wse_ft": round(float(pl.top[c]) - off, 2), "max_depth_ft": round(float(pl.top[c] - pl.mesh.low[c]), 2),
                         "arrival_hr": "" if np.isnan(arr[i]) else round(float(arr[i]), 3), "peak_hr": round(float(pl.top_hr[c]) - zero, 3),
                         "duration_hr": "" if np.isnan(up[i]) else round(float(up[i]), 2)})
        if at:
            xy = np.array([q for _, q in at])
            c, z, d = dep.cell(xy), gr.at(xy), dep.at(xy)
            miles = np.array([0.0] + [m for m, _ in secs])
            above = got[[max(int(np.searchsorted(miles, s.river_mile or 0.0, side="right")) - 1, 0) for s, _ in at]] * (method != "1d")
            a = arrival(pl, ref, c, z, above) if sid != "sdf_no_breach" else np.full(len(c), np.nan)
            for i, (s, _) in enumerate(at):
                if s.river_mile is not None and s.river_mile > secs[-1][0] + 0.25:
                    continue  # below the end of the model: no answer, not a dry one
                road = road_results.at_road(built.ways, xy[i]) if (s.kind or "").startswith(("road", "rail")) or "crossing" in s.name.lower() else None
                if road is not None:  # how deep the water stands on the road, not over the streambed under it
                    d[i] = max(float(pl.top[look.beside(road.road.s)[0]]) - off - road.over, 0.0)
                wet = c[i] >= 0 and d[i] > WET_FT
                places.append({"structure": s.name, "scenario": sid, "river_mile": s.river_mile if s.river_mile is not None else "",
                               "max_depth_ft": round(float(d[i]), 2) if wet else 0.0,
                               "arrival_hr": round(float(a[i]), 3) if wet and np.isfinite(a[i]) else "",
                               "peak_hr": round(float(pl.top_hr[c[i]]) - zero, 3) if wet else ""})
        kept = openings.held(pl, look, built.banks, off)
        crossed += road_results.rows(sid, built.ways, pl, look, off, zero)
        _csv(out / f"hydrograph_{sid}.csv", [{"time_hr": round(float(t) - zero, 4), "flow_cfs": round(float(q), 1)} for t, q in fewer(pl.dam_hr, pl.dam_flow)])
        lim = dep.limit()
        parts = [p for p in shapely.get_parts(lim) if p.area > 0]
        by = np.ones(len(parts), bool) if method == "1d" else fed(parts, dep, gr, river)
        feats = []
        for joined in (True, False):  # apart: water that the river's flood does not feed, such as a side stream's pond
            g = MultiPolygon([p for p, j in zip(parts, by) if j == joined])
            if g.is_empty:
                continue
            ll = shapely.set_precision(shapely.transform(g, lambda x: np.column_stack(back.transform(*x.T))), 1e-6)
            feats.append({"type": "Feature", "properties": {"scenario": sid, "depth_over_ft": WET_FT, "acres": round(g.area / 43560, 1), "from_river": joined},
                          "geometry": mapping(ll)})
        (out / f"inundation_{sid}.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
        cut = _open_ends(sid, pl, ref, look, MultiPolygon([p for p, j in zip(parts, by) if j]), gr, river, toe, back)
        if cut:
            (out / f"goes_on_{sid}.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": cut}))
        summary[sid] = {"peak_dam_flow_cfs": round(float(pl.dam_flow[k])), "peak_pool_ft": round(float(pl.pool.max()) - off, 2),
                        "breach_start_hr": None if pl.breach_hr is None else round(float(pl.breach_hr), 3), "flooded_acres": round(lim.area / 43560, 1),
                        "volume_error_pct": None if np.isnan(pl.volume_error_pct) else round(pl.volume_error_pct, 3),
                        **({"volume_error_hec_pct": round(pl.hec_volume_pct, 3)} if abs(pl.hec_volume_pct - pl.volume_error_pct) > 0.5 else {}),
                        **({} if np.isnan(pl.made_early_pct) else {"volume_error_early_pct": round(pl.made_early_pct, 3)}),
                        "ws_error_ft": None if np.isnan(pl.ws_error_ft) else round(pl.ws_error_ft, 4), "compute_time": pl.seconds,
                        "inflow_acft": round((inflow_acft or {}).get(sid, 0.0), 1), "banks": kept}
    _csv(out / "profiles.csv", rows)
    if places:
        _csv(out / "structures.csv", places)
    if crossed:
        _csv(out / "roads.csv", crossed)
    write_text(out / "model.yaml", to_yaml({"software": software, "synthetic": False, "run_by": "OpenEAP", "method": method, "notes": " ".join(notes), "summary": summary}))
    return summary


def fewer(t: np.ndarray, q: np.ndarray, within: float = 0.0002) -> np.ndarray:
    """The points of a hydrograph that its shape needs: a straight line between them is never further off than `within` of the peak."""
    stretched = np.column_stack((t * 1e9, q))  # so long that the distance from a line is the difference in flow
    kept = shapely.get_coordinates(shapely.simplify(LineString(stretched), max(within * float(np.abs(q).max()), 0.05), preserve_topology=False))
    return kept / [1e9, 1.0]


def _csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


__all__ = ["read", "write_results", "Plan", "Depth", "Cuts", "arrival", "touches_edge", "short_of_room", "POOL"]
