"""Read a finished HEC-RAS plan (.p##.hdf) and turn it into what the EAP needs: limits, depths, arrival times, flows.

Depth is the water surface less the lidar ground, so a cell that is partly dry shows its dry part as dry. Between cells
the water surface is sloped, as RAS Mapper draws it.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import shapely
import yaml
from shapely.geometry import LineString, MultiPolygon, Polygon, mapping

from ..research import downstream as DS
from . import openings
from .hms_model import HecError
from .ras_files import AREA, DAM, OUTLET, POOL

GEO = f"Geometry/2D Flow Areas/{AREA}"
BASE = "Results/Unsteady/Output/Output Blocks/Base Output"
SERIES = f"{BASE}/Unsteady Time Series"
WET_FT = 0.1  # the limit on the maps: ground under more water than this
ARRIVAL_FT = 1.0  # FEMA P-946 Section 11.3.2.5: water 1 ft above the run with the dam intact
MAX_PIXELS = 25e6
EDGE_FT = 1.0  # depths further than this from the limit's are cut to it before the line is drawn, so that a deep cell beside a dry one does not push it out


@dataclass
class Mesh:
    centers: np.ndarray
    low: np.ndarray  # lowest ground in each cell
    face_cells: np.ndarray
    toward: np.ndarray  # +1 where flow on a face is positive from its first cell to its second
    real: np.ndarray  # False for the ghost cells HEC-RAS adds outside the edge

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
    outlet_flow: np.ndarray
    volume_error_pct: float
    ws_error_ft: float
    seconds: str = ""
    side: dict[str, np.ndarray] = field(default_factory=dict)


def _attr(x, name, default=None):
    v = x.attrs.get(name, default)
    v = v[0] if isinstance(v, np.ndarray) and v.shape == (1,) else v
    return v.decode(errors="replace") if isinstance(v, bytes) else v


def _num(v, default: float = float("nan")) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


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
            mesh = Mesh(c, low, fc, toward, real)
            t = f[f"{SERIES}/Time"][()].astype(float) * 24.0
            a = f[f"{SERIES}/2D Flow Areas/{AREA}"]
            wse = a["Water Surface"][()].astype("float32")
            top = f[f"{BASE}/Summary Output/2D Flow Areas/{AREA}/Maximum Water Surface"][()]
            q = a["Face Flow"][()].astype("float32") if "Face Flow" in a else None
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
            pool = f[f"{SERIES}/Storage Areas/Water Surface"][()][:, 0].astype(float)
            bcs = a.get("Boundary Conditions") or f.get(f"{SERIES}/Boundary Conditions")
            flows = {k: bcs[k][()][:, 1].astype(float) for k in (bcs or {}) if " - " not in k}
            s = f["Results/Unsteady/Summary"]
            vol = s.get("Volume Accounting")
            err = _num(_attr(vol, "Error Percent")) if vol is not None else float("nan")
            took = _attr(s, "Computation Time Total", "")
            ws_err = _num(_attr(s, "Maximum WSEL Error"))
    except KeyError as e:
        raise HecError(f"The HEC-RAS result file {hdf.name} does not hold what is expected: {e}") from None
    except OSError as e:
        raise HecError(f"The HEC-RAS result file {hdf.name} cannot be read ({e}).") from None
    wse = np.where(np.isnan(low), np.nan, np.fmax(wse, low))
    return Plan(sid, mesh, t, wse, np.fmax(top[0].astype(float), low), top[1].astype(float) * 24.0, q, total, pool, br, width,
                flows.get(OUTLET, np.zeros(len(t))), err, ws_err, str(took or ""), {k: v for k, v in flows.items() if k != OUTLET})


def smooth_fall(pl: Plan, elev_volume: list[tuple[float, float]], inflow: tuple[int, np.ndarray], least: float = 0.1) -> bool:
    """After the peak the water stands almost level on both sides of a breach, and HEC-RAS's flow through it then jumps from one step to the
    next, even back into the reservoir, while the pool falls steadily. The flow is then taken from the pool: what flowed in less what the
    reservoir gained. True where that was needed (a jump of more than `least` of the peak)."""
    k = int(np.argmax(pl.dam_flow))
    if pl.breach_hr is None or len(pl.t_hr) - k < 4 or np.abs(np.diff(pl.dam_flow[k:])).max() <= 2 * least * pl.dam_flow[k]:
        return False
    e, v = np.array(elev_volume, float).T
    stored = np.interp(pl.pool, e, v) * 43560.0
    dt, q = inflow
    t_in = np.arange(len(q)) * dt / 60.0
    into = np.interp(pl.t_hr - pl.t_hr[0], t_in, q)
    sec = np.diff(pl.t_hr) * 3600.0
    mean = (into[1:] + into[:-1]) / 2 - np.diff(stored) / np.maximum(sec, 1.0)  # over each step between two outputs
    mid = (pl.t_hr[1:] + pl.t_hr[:-1]) / 2
    flow = np.interp(pl.t_hr[k + 1:], mid, mean)
    if np.abs(flow - pl.dam_flow[k + 1:]).max() <= least * pl.dam_flow[k]:
        return False
    pl.dam_flow = np.concatenate([pl.dam_flow[:k + 1], np.clip(flow, 0.0, pl.dam_flow[k])])
    return True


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
    """Flow down the valley past any distance from the dam: the sum over every face between the cells above it and below it."""

    def __init__(self, mesh: Mesh, river: np.ndarray):
        self.mesh = mesh
        self.sta = DS.project(mesh.centers, river, DS._stations(river))[0]

    def flow(self, pl: Plan, s: float) -> np.ndarray:
        if pl.face_flow is None:
            raise HecError("HEC-RAS did not write the flow through the cell faces, so flows down the valley cannot be read.")
        a, b = self.mesh.face_cells.T
        both = self.mesh.real[a] & self.mesh.real[b]
        up = self.sta < s
        sign = np.where(both & up[a] & ~up[b], 1.0, np.where(both & ~up[a] & up[b], -1.0, 0.0)) * self.mesh.toward
        use = sign != 0
        return pl.face_flow[:, use].astype(float) @ sign[use]


def channel_cell(mesh: Mesh, river: np.ndarray, s: float, reach: float) -> int:
    """The cell with the lowest ground next to the river at a distance from the dam."""
    sta = DS._stations(river)
    p = np.array([np.interp(s, sta, river[:, 0]), np.interp(s, sta, river[:, 1])])
    d = np.hypot(*(mesh.centers - p).T)
    near = np.flatnonzero(mesh.real & (d <= max(reach, d[mesh.real].min() * 1.01)))
    return int(near[np.argmin(mesh.low[near])])


def still_rising(pl: Plan, least: float = 0.2) -> int:
    """Cells where the water rose by more than `least` ft in the last hour: the flood had not got through when the run ended. 0 when they
    are fewer than 1 in 200 of the wet ones (a pond that fills slowly)."""
    k = int(np.searchsorted(pl.t_hr, pl.t_hr[-1] - 1.0))
    if k >= len(pl.t_hr) - 1:
        return 0
    up = pl.wse[-1, pl.mesh.real] - pl.wse[k, pl.mesh.real]
    n, wet = int((np.nan_to_num(up) > least).sum()), int((pl.top[pl.mesh.real] > pl.mesh.low[pl.mesh.real] + 0.1).sum())
    return n if n > max(3, wet / 200) else 0


def wet_ground(pl: Plan, scene, least: float = 0.5):
    """The cells the flood reaches, as one shape: the piece along the river, its dry islands filled."""
    m = pl.mesh
    i = np.flatnonzero(m.real & (pl.top > m.low + least))
    if not len(i):
        raise HecError("The flood does not leave the dam in the first look at it. Check the breach and the place of the dam on the map.")
    h = 0.5 * scene.cell_ft + 1.0
    c = m.centers[i]
    g = shapely.unary_union(shapely.box(c[:, 0] - h, c[:, 1] - h, c[:, 0] + h, c[:, 1] + h))
    g = max(getattr(g, "geoms", [g]), key=lambda p: p.area)
    return Polygon(g.exterior)


def backwater(pl: Plan, scene, ground, far_ft: float = 5000.0, step: float = 30.0):
    """Ground past the edge of the first look's mesh that the water standing at that edge would run onto, mostly up side valleys: all that is
    lower than the water there and joined to it, at most far_ft away. None if there is none."""
    e = touches_edge(pl, scene, inflows=False)
    return low_ground(pl.mesh.centers[e], pl.top[e], Polygon(scene.perimeter), ground, scene.cell_ft, far_ft, step) if len(e) else None


def low_ground(at: np.ndarray, level: np.ndarray, area, ground, near_ft: float, far_ft: float, step: float, floor: Optional[np.ndarray] = None):
    """Ground outside `area` that is lower than the water at the nearest of the points `at` on its edge, and joined to one of them. floor: the
    lowest ground that counts at each point. None if there is none."""
    from rasterio import features
    from rasterio.transform import from_origin
    from scipy.ndimage import label
    from scipy.spatial import cKDTree

    s = max(step, ground.step)
    gx1, gy0 = ground.x0 + ground.z.shape[1] * ground.step, ground.y1 - ground.z.shape[0] * ground.step
    (x0, y0), (x1, y1) = np.maximum(at.min(axis=0) - far_ft, (ground.x0, gy0)), np.minimum(at.max(axis=0) + far_ft, (gx1, ground.y1))
    nc, nr = int((x1 - x0) / s), int((y1 - y0) / s)
    if nc < 1 or nr < 1:
        return None
    tf = from_origin(x0, y1, s, s)
    past = features.rasterize([(area, 1)], out_shape=(nr, nc), transform=tf, dtype="uint8") == 0
    r, c = np.nonzero(past)
    p = np.column_stack((x0 + (c + 0.5) * s, y1 - (r + 0.5) * s))
    d, i = cKDTree(at).query(p, distance_upper_bound=far_ft)
    ok = np.isfinite(d)
    r, c, p, d, i = r[ok], c[ok], p[ok], d[ok], i[ok]
    z = ground.at(p)
    ok = z < level[i]
    if floor is not None:
        ok &= z >= floor[i]
    wet = np.zeros((nr, nc), bool)
    wet[r[ok], c[ok]] = True
    lab, _ = label(wet)
    near = ok & (d <= near_ft + 2 * s)
    wet &= np.isin(lab, np.unique(lab[r[near], c[near]]))
    if not wet.any():
        return None
    return shapely.unary_union([shapely.geometry.shape(g) for g, _ in features.shapes(wet.astype("uint8"), mask=wet, transform=tf)])


def touches_edge(pl: Plan, scene, least: float = 0.5, inflows: bool = True) -> np.ndarray:
    """Cells on the edge where the flood stands against the end of the mesh and would spread further. The dam's side and the downstream
    end do not count, nor the inflow lines with inflows=True."""
    m = pl.mesh
    e = np.flatnonzero(m.edge & (pl.top > m.low + least))
    if not len(e):
        return e
    skip = [LineString(scene.outlet_line).buffer(4 * scene.cell_ft)] + [LineString(i.line).buffer(4 * scene.cell_ft) for i in scene.inflows if inflows]
    d = scene.dam_line
    mid = d[len(d) // 2]
    skip.append(shapely.Point(mid).buffer(np.hypot(*(d[-1] - d[0])) + 6 * scene.cell_ft))
    out = shapely.contains_xy(shapely.unary_union(skip), m.centers[e, 0], m.centers[e, 1])
    return e[~out]


# ------------------------------------------------------------------ the results folder


class Places:
    """Where to read the results of a 2D run. ras1d_run.py has the same for cross sections."""

    def __init__(self, pl: Plan, built, river: np.ndarray, toe: float):
        self.pl, self.sc, self.river, self.toe = pl, built.scene, river, toe
        self.cuts = Cuts(pl.mesh, river)
        self.depth = Depth(pl, built.ground, Polygon(built.scene.perimeter))

    def first(self) -> int:
        """The cell at the foot of the dam."""
        return channel_cell(self.pl.mesh, self.river, self.toe + 2.0 * self.sc.cell_ft, 3 * self.sc.cell_ft)

    def near(self, s: float) -> int:
        """The cell in the stream at a distance below the dam."""
        return channel_cell(self.pl.mesh, self.river, s, max(300.0, 2 * self.sc.cell_ft))

    def flow(self, s: float) -> np.ndarray:
        return self.cuts.flow(self.pl, s)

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
    rows, places, summary = [], [], {}
    end = DS._stations(river)[-1]
    toe = float(np.hypot(*(river[0] - built.axis.at))) if len(river) else 0.0
    secs = [(x["river_mile"], x["station_ft"]) for x in Reach.of(run).sections if x["station_ft"] <= end + 1.0]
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
                wet = c[i] >= 0 and d[i] > WET_FT
                places.append({"structure": s.name, "scenario": sid, "river_mile": s.river_mile if s.river_mile is not None else "",
                               "max_depth_ft": round(float(d[i]), 2) if wet else 0.0,
                               "arrival_hr": round(float(a[i]), 3) if wet and np.isfinite(a[i]) else "",
                               "peak_hr": round(float(pl.top_hr[c[i]]) - zero, 3) if wet else ""})
        kept = openings.held(pl, look, built.banks, off)
        _csv(out / f"hydrograph_{sid}.csv", [{"time_hr": round(float(t) - zero, 4), "flow_cfs": round(float(q), 1)} for t, q in zip(pl.t_hr, pl.dam_flow)])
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
        summary[sid] = {"peak_dam_flow_cfs": round(float(pl.dam_flow[k])), "peak_pool_ft": round(float(pl.pool.max()) - off, 2),
                        "breach_start_hr": None if pl.breach_hr is None else round(float(pl.breach_hr), 3), "flooded_acres": round(lim.area / 43560, 1),
                        "volume_error_pct": None if np.isnan(pl.volume_error_pct) else round(pl.volume_error_pct, 3),
                        "ws_error_ft": None if np.isnan(pl.ws_error_ft) else round(pl.ws_error_ft, 4), "compute_time": pl.seconds,
                        "inflow_acft": round((inflow_acft or {}).get(sid, 0.0), 1), "banks": kept}
    _csv(out / "profiles.csv", rows)
    if places:
        _csv(out / "structures.csv", places)
    (out / "model.yaml").write_text(yaml.safe_dump({"software": software, "synthetic": False, "run_by": "OpenEAP", "method": method, "notes": " ".join(notes),
                                                    "summary": summary}, sort_keys=False))
    return summary


def _csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


__all__ = ["read", "write_results", "Plan", "Depth", "Cuts", "arrival", "touches_edge", "POOL"]
