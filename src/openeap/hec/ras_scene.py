"""The HEC-RAS geometry of a real dam: where the 2D area, the dam and the inflows go, from what research found.

The valley comes from the screening flood (research/downstream.py), widened. The dam's line is found in the lidar near
the crest that research located. Everything is in feet on the model's map projection, elevations in NAVD88.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

from ..research import downstream as DS
from ..research.terrain import flow_direction
from . import ground as G
from . import ras_mesh
from .hms_model import HecError
from .ras_files import Inflow, Scene

FT_PER_MI = 5280.0
SQFT_PER_ACRE = 43_560.0


def folder(run) -> Path:
    return Path(run.outdir) / "hec" / "ras"


# ------------------------------------------------------------------ what research knows about the reach


@dataclass
class Reach:
    """The river below the dam as research found it."""
    run: object
    line: list  # [lon, lat] down the river
    flood: dict  # the screening flood
    side_streams: list[dict] = field(default_factory=list)
    crossings: list[dict] = field(default_factory=list)
    crest_at: Optional[tuple[float, float]] = None  # lon, lat of the crest point lidar found

    @classmethod
    def of(cls, run) -> "Reach":
        if "ras_reach" in run.cache:
            return run.cache["ras_reach"]
        ev = run.evidence()
        line = ev.first("watershed.downstream_flowline") if ev is not None else None
        flood = ev.first("downstream.screening_flood") if ev is not None else None
        if not line or len(line) < 2 or not flood or len(flood.get("sections") or []) < 2:
            raise HecError("The HEC-RAS model needs the river below the dam and the lidar sections across it. Run the research "
                           "step first (Look up the dam, or `openeap research`).")
        at = None
        for f in ev.get("dam.crest_elev_navd88_ft"):
            m = re.search(r"at (-?\d+\.\d+), (-?\d+\.\d+)", f.note or "")
            if m:
                at = (float(m.group(2)), float(m.group(1)))
        r = cls(run, line, flood, list(ev.first("downstream.side_streams") or []), list(ev.first("downstream.road_crossings") or []), at)
        run.cache["ras_reach"] = r
        return r

    @property
    def dam_lonlat(self) -> tuple[float, float]:
        d = self.run.project.dam
        return self.crest_at or (d.longitude, d.latitude)

    @cached_property
    def default_epsg(self) -> tuple[int, str]:
        lon, lat = self.dam_lonlat
        return G.projection(lon, lat, self.run.project.dam.state)

    @property
    def sections(self) -> list[dict]:
        return self.flood["sections"]

    @property
    def length_mi(self) -> float:
        return float(self.sections[-1]["river_mile"])

    @cached_property
    def corridor(self):
        """The screening corridor in feet on a flat plane at the dam."""
        from shapely.geometry import shape

        d = self.run.project.dam
        fr = DS.Frame(d.longitude, d.latitude)
        return shapely.transform(shape(DS.corridor_polygon(self.flood)), lambda a: fr.xy(a))

    @property
    def corridor_area_sqft(self) -> float:
        return float(self.corridor.area)

    @property
    def box_sqft(self) -> float:
        x0, y0, x1, y1 = self.corridor.bounds
        return float((x1 - x0 + 2000) * (y1 - y0 + 2000))

    @property
    def end_slope(self) -> float:
        return float(self.sections[-1].get("slope") or DS.MIN_SLOPE)

    @cached_property
    def mean_flow(self) -> float:
        """Average flow of the river at the dam: the side streams' flow per square mile times the dam's watershed."""
        rows = [t for t in self.side_streams if t.get("mean_flow_cfs") and t.get("drainage_area_sqmi")]
        area = sum(t["drainage_area_sqmi"] for t in rows)
        return float(f"{sum(t['mean_flow_cfs'] for t in rows) / area * self.run.project.dam.drainage_area_sqmi:.3g}") if area else 0.0

    def travel_hr(self, miles: float) -> float:
        """A rough time for the breach flood to run down the reach: each section's flow over its wet area."""
        t, last = 0.0, 0.0
        for x in self.sections:
            if x["river_mile"] > miles + 0.01:
                break
            area = 0.6 * max(x["depth_ft"], 0.5) * max(x["left_ft"] + x["right_ft"], 50.0)
            t += (x["river_mile"] - last) * FT_PER_MI / min(max(x["q_cfs"] / area, 1.0), 15.0) / 3600.0
            last = x["river_mile"]
        return t

    def flood_start_hr(self) -> float:
        """Hours into the storm when the flood below the dam begins: before it nothing worth computing happens."""
        rr = self.run.cache.get("sdf_routing")
        if rr is None:
            return 0.0
        busy = rr.outflow > 0.02 * rr.outflow.max()
        t = float(rr.t_hr[int(np.argmax(busy))]) if busy.any() else 0.0
        return float(max(math.floor(t) - 1, 0))

    def hours(self, sid: str, miles: float, start: float = 0.0) -> float:
        rec = self.run.record
        form = float(rec.get(f"breach.{'sunny_day' if sid == 'sunny_day' else 'sdf'}.selected_tf_hr") or 1.0)
        wait = 0.0
        if sid != "sunny_day":
            rr = self.run.cache.get("sdf_routing")
            wait = max(float(rr.t_hr[int(rr.elev.argmax())]) - start, 0.0) if rr is not None else 24.0
        return float(max(math.ceil(wait + form + 2.0 * self.travel_hr(miles) + 2.0), 3))

    @cached_property
    def roughness(self) -> tuple[float, str]:
        """(Manning's n, reason), averaged from the land cover over the corridor. Kept on disk once looked up."""
        from ..research import landcover
        from ..research.sources import Http
        from .ras_settings import manning, manning_table

        key = hashlib.sha256(json.dumps([self.length_mi, self.line[0], self.line[-1]]).encode()).hexdigest()[:12]
        store = folder(self.run) / "land_cover.json"
        classes, failed = None, ""
        try:
            old = json.loads(store.read_text())
            classes = old["classes"] if old["key"] == key else None
        except (OSError, ValueError, KeyError):
            pass
        if classes is None and not getattr(self.run, "offline", False):
            try:
                classes = landcover.nlcd_at(Http(), self._sample_points())
                store.parent.mkdir(parents=True, exist_ok=True)
                store.write_text(json.dumps({"key": key, "source": landcover.NLCD_NAME, "classes": classes}))
            except Exception as e:  # noqa: BLE001 (a service that is down must not stop the list)
                failed = f" ({type(e).__name__})"
        try:
            n, share = manning(classes or [])
        except ValueError:
            return 0.08, (f"The land cover service did not answer{failed}, so this is a middle value for a brushy or wooded flood plain. OpenEAP "
                          "asks again the next time it opens this list.")
        top = ", ".join(f"{k.lower()} {v:.0f}%" for k, v in list(share.items())[:3])
        return n, f"Average over the valley from {landcover.NLCD_NAME} land cover ({top}). {manning_table()['source']}."

    def _sample_points(self, n: int = 400) -> list[tuple[float, float]]:
        d = self.run.project.dam
        fr = DS.Frame(d.longitude, d.latitude)
        g = self.corridor
        x0, y0, x1, y1 = g.bounds
        step = max(math.sqrt(g.area / n), 100.0)
        X, Y = np.meshgrid(np.arange(x0 + step / 2, x1, step), np.arange(y0 + step / 2, y1, step))
        p = np.column_stack((X.ravel(), Y.ravel()))
        p = p[shapely.contains_xy(g, p[:, 0], p[:, 1])]
        return [tuple(map(float, q)) for q in fr.lonlat(p)]


# ------------------------------------------------------------------ the dam in the ground


@dataclass
class Axis:
    """The dam's line: `at` is where the river passes under it, `left` points to the left bank, looking downstream."""
    at: np.ndarray
    left: np.ndarray
    down: np.ndarray
    middle: float  # offset of the crest's middle from `at`, + to the left
    fit: float  # share of the crest length that lidar shows at the crest elevation


def find_axis(gr: G.Ground, at: np.ndarray, down: np.ndarray, crest_ft: float, length: float) -> Axis:
    """The straight line that best follows the crest in the lidar. Square to the river when the crest cannot be seen."""
    t = np.arange(-length / 2, length / 2 + 1, max(length / 60, 5.0))
    best = (-1.0, 0.0, 0.0, 0.0, 0.0)
    for deg in range(-60, 61, 5):
        a = math.radians(deg)
        dn = np.array([down[0] * math.cos(a) - down[1] * math.sin(a), down[0] * math.sin(a) + down[1] * math.cos(a)])
        lf = np.array([-dn[1], dn[0]])
        for shift in range(-150, 151, 15):
            for mid in np.linspace(-0.4, 0.4, 9):
                z = gr.at(at + shift * dn + (t + mid * length)[:, None] * lf)
                fit = float(np.mean(np.abs(z - crest_ft) < 2.0))
                # a line near the place and the direction research found wins over a slightly better fit far from it
                score = fit - 0.001 * abs(deg) - 0.0005 * abs(shift) - 0.6 * abs(mid)
                if score > best[0]:
                    best = (score, fit, deg, shift, mid * length)
    _, fit, deg, shift, mid = best
    if fit < 0.4:
        deg = shift = mid = 0
    a = math.radians(deg)
    dn = np.array([down[0] * math.cos(a) - down[1] * math.sin(a), down[0] * math.sin(a) + down[1] * math.cos(a)])
    return Axis(at + shift * dn, np.array([-dn[1], dn[0]]), dn, float(mid), fit)


def river_offset(gr: G.Ground, ax: Axis, length: float, toe: float) -> float:
    """Where along the dam the river leaves it: the lowest ground just past the toe."""
    t = np.arange(-length / 2, length / 2 + 1, 5.0) + ax.middle
    z = np.nanmin(np.vstack([gr.at(ax.at + d * ax.down + t[:, None] * ax.left) for d in (toe, toe + 40, toe + 80)] + [np.full(len(t), 1e9)]), axis=0)
    low = np.flatnonzero(z <= z.min() + 0.5)
    return float(t[low[np.argmin(np.abs(t[low]))]])


# ------------------------------------------------------------------ the scene


@dataclass
class Built:
    scene: Scene
    ground: G.Ground
    epsg: int
    datum: float  # NAVD88 minus project elevations
    breach_sta: float
    dam_from: float  # stations of the embankment on the dam line; the spillways lie before it
    dam_to: float
    low_ground: float  # lowest ground at the foot of the dam
    river: np.ndarray  # the river below the dam, x and y
    axis: Axis
    notes: list[str]
    cell_bed: Optional[np.ndarray] = None


def build(run, sheet, http=None, say: Callable[[str], None] = lambda s: None, extra_margin: float = 0.0) -> Built:
    """Everything HEC-RAS needs to know about the ground, the dam and the edges of the model."""
    from pyproj import Transformer

    p, d = run.project, run.project.dam
    v = sheet.values()
    rc = Reach.of(run)
    epsg, cell, toe = int(v["epsg"]), float(v["cell_ft"]), float(v["toe_ft"])
    off = v["datum_offset_ft"]
    if off is None:
        raise HecError("Enter NAVD88 minus the project's elevations on the HEC-RAS list: the lidar is in NAVD88 and lidar could not find the "
                       "dam's crest to work it out.")
    notes: list[str] = []
    fr = DS.Frame(d.longitude, d.latitude)
    try:
        to = Transformer.from_crs(4326, epsg, always_xy=True)
    except Exception as e:  # noqa: BLE001
        raise HecError(f"EPSG {epsg} is not a map projection this program knows ({e}).") from None
    here = lambda a: np.column_stack(to.transform(*fr.lonlat(a).T))  # noqa: E731

    lxy = fr.xy(rc.line)
    sta = DS._stations(lxy)
    s0 = float(DS.project(fr.xy([(d.longitude, d.latitude)]), lxy, sta)[0][0])
    secs = [x for x in rc.sections if x["river_mile"] <= float(v["length_mi"]) + 0.05]
    if len(secs) < 2:
        secs = rc.sections[:2]
    margin = float(v["margin_ft"]) + extra_margin
    from shapely.geometry import shape

    valley = shapely.transform(shape(DS._corridor(lxy, sta, s0, secs, fr, margin)), lambda a: np.column_stack(to.transform(*a.T)))
    s_end = s0 + secs[-1]["station_ft"]
    ss = np.unique(np.concatenate([np.arange(s0, s_end, 100.0), [s_end]]))
    river = here(np.column_stack([np.interp(ss, sta, lxy[:, 0]), np.interp(ss, sta, lxy[:, 1])]))

    at = np.array(to.transform(*rc.dam_lonlat))
    ahead = np.array(to.transform(*_ahead(rc.line, *rc.dam_lonlat)))
    down = (ahead - at) / np.hypot(*(ahead - at))
    L = float(d.crest_length_ft)
    crest = d.crest + float(off)
    around = Point(at).buffer(L / 2 + toe + 400.0)
    gr = _ground(run, valley.union(around), epsg, v, http, say)
    ax = find_axis(gr, at, down, crest, L)
    if ax.fit >= 0.4:
        notes.append(f"The dam's line follows the crest in the lidar ({ax.fit * 100:.0f}% of its length is within 2 ft of {crest:.1f} ft NAVD88).")
    else:
        notes.append("The lidar does not show the crest as one straight line, so the dam is drawn square to the river. Check its place on the map.")
    ro = river_offset(gr, ax, L, toe)

    # the 2D area: the valley from the foot of the dam down
    wide = max(np.hypot(*(np.array(valley.bounds[2:]) - np.array(valley.bounds[:2]))), 2 * L)
    back = margin + L + 1000.0
    a, b = ax.at + toe * ax.down + wide * ax.left, ax.at + toe * ax.down - wide * ax.left
    if back < 0.5 * np.hypot(*(river[-1] - river[0])):
        behind = Polygon([a, b, b - back * ax.down, a - back * ax.down])
    else:
        behind = Polygon([a, b, b - 2 * wide * ax.down, a - 2 * wide * ax.down])
    foot = ax.at + (toe + 1.0) * ax.down + ro * ax.left
    # the foot of the dam belongs to the area even where the corridor is narrower than the dam
    pad = Polygon([ax.at + toe * ax.down + (ax.middle + L / 2) * ax.left, ax.at + toe * ax.down + (ax.middle - L / 2) * ax.left,
                   ax.at + (toe + 3 * cell) * ax.down + (ax.middle - L / 2) * ax.left, ax.at + (toe + 3 * cell) * ax.down + (ax.middle + L / 2) * ax.left])
    area = valley.union(pad).difference(behind)
    parts = list(getattr(area, "geoms", [area]))
    area = min(parts, key=lambda g: (g.distance(Point(foot)), -g.area))
    if area.area < 0.5 * sum(g.area for g in parts):
        area = max(parts, key=lambda g: g.area)
    area = Polygon(area.exterior)
    P, cells, problems = ras_mesh.build(area, cell)
    if problems:
        notes.append(f"The mesh still has {problems[0]}; HEC-RAS may ask for a repair there.")
    mesh = Polygon(P)
    say(f"2D mesh: {len(cells):,} cells of {cell:g} ft over {mesh.area / SQFT_PER_ACRE:,.0f} acres")

    # the dam: spillways first (left end), then the embankment
    prof, dam_from = _profile(d, float(off))
    total = prof[-1][0]
    left_end = ax.at + (ax.middle + L / 2 + dam_from) * ax.left
    line = np.array([left_end, left_end - total / 2 * ax.left, left_end - total * ax.left])
    breach_sta = dam_from + (ax.middle + L / 2 - ro)

    low = _low_ground(gr, mesh, ax, ro, toe, cell)
    ev = _storage(run, float(off))
    out_line = _outlet(mesh, river, secs, fr, to, cell)
    inflows = _inflows(rc, gr, mesh, to, cell, float(v["inflow_slope"]), out_line, ax, toe, L)
    if v.get("culverts") == "open":
        n = _open_crossings(rc, gr, river, to)
        notes.append(f"{n} road crossings were opened in the terrain.")
    sc = Scene(d.name, P, cells, cell, float(v["manning_n"]), _pool(ax, mesh, L), ev, line, prof, float(v["dam_width_ft"]),
               float(d.crest_coefficient), out_line, float(v["outlet_slope"]), inflows, float(v["volume_tol"]), float(v["area_fraction"]),
               float(v["profile_tol"]), float(v["face_area_tol"]), float(v["conveyance_ratio"]), float(v["laminar_depth"]))
    return Built(sc, gr, epsg, float(off), float(breach_sta), dam_from, total, low, river, ax, notes)


def _ahead(line, lon: float, lat: float) -> tuple[float, float]:
    fx, fy = flow_direction([tuple(q) for q in line], lon, lat)
    return lon + fx * 100 * 0.3048 / (111_320 * math.cos(math.radians(lat))), lat + fy * 100 * 0.3048 / 111_320


def _ground(run, area, epsg: int, v: dict, http, say) -> G.Ground:
    """The terrain, downloaded once for the same area, step and projection."""
    step = float(v["terrain_ft"])
    own = str(v["terrain_file"]).strip()
    if own.lower() != "none":
        f = Path(own)
        f = f if f.is_absolute() else run.project.path(own)
        if not f.exists():
            raise HecError(f"The terrain file {f} is not there.")
        return G.from_file(f, area, epsg, step)
    x = [round(float(q) / 50) * 50 for q in area.bounds]
    key = hashlib.sha256(json.dumps([x, step, epsg]).encode()).hexdigest()[:12]
    f = folder(run) / "ground" / f"lidar_{key}.tif"
    if f.exists():
        return G.Ground.load(f)
    if getattr(run, "offline", False) and http is None:
        raise HecError("The lidar terrain has not been downloaded yet, and this run is offline.")
    from ..research.sources import Http

    gr = G.fetch(area, epsg, step, http or Http(), say)
    gr.save(f)
    return gr


def _profile(d, off: float) -> tuple[list[tuple[float, float]], float]:
    """Stations and elevations of the dam's top. Each spillway is a notch, longer or shorter than the real one by the ratio of its weir
    coefficient to the dam's, because HEC-RAS takes one coefficient for the whole dam."""
    x, prof, crest = 0.0, [], d.crest + off
    for o in d.outlets:
        w = o.length_ft * o.coefficient / d.crest_coefficient
        if w <= 0 or o.crest_elev_ft >= d.crest:
            continue
        e = o.crest_elev_ft + off
        prof += [(x, crest), (x, e), (x + w, e), (x + w, crest)]
        x += w
    prof += [(x, crest), (x + float(d.crest_length_ft), crest)]
    prof = [(round(a, 1), round(b, 2)) for a, b in prof]
    keep = [q for i, q in enumerate(prof) if i == 0 or q != prof[i - 1]]
    return keep[1:] if len(keep) > 2 and keep[0][0] == keep[1][0] else keep, round(x, 1)


def _low_ground(gr: G.Ground, mesh: Polygon, ax: Axis, ro: float, toe: float, cell: float) -> float:
    """The lowest ground in the cells the breach pours into. HEC-RAS cannot breach below it."""
    b = Point(ax.at + (toe + cell) * ax.down + ro * ax.left).buffer(2.0 * cell).intersection(mesh)
    if b.is_empty:
        b = mesh.intersection(Point(ax.at).buffer(toe + 4 * cell))
    x0, y0, x1, y1 = b.bounds
    s = max(gr.step, 5.0)
    X, Y = np.meshgrid(np.arange(x0, x1, s), np.arange(y0, y1, s))
    q = np.column_stack((X.ravel(), Y.ravel()))
    z = gr.at(q[shapely.contains_xy(b, q[:, 0], q[:, 1])])
    z = z[~np.isnan(z)]
    if not len(z):
        raise HecError("The lidar has no ground at the foot of the dam.")
    return float(z.min())


def _storage(run, off: float) -> list[tuple[float, float]]:
    """The HEC-HMS storage curve raised to NAVD88, in at most 100 rows."""
    from . import hms_model

    r = hms_model.plan(run)["reservoir"]
    e, s = np.array(r["elev"]), np.array(r["storage"])
    if len(e) > 100:
        k = np.unique(np.round(np.linspace(0, len(e) - 1, 100)).astype(int))
        e, s = e[k], s[k]
    return [(round(float(a + off), 2), round(float(b), 2)) for a, b in zip(e, s)]


def _pool(ax: Axis, mesh: Polygon, L: float) -> np.ndarray:
    """An outline for the reservoir on the map. Its water comes from the storage curve, so only its place matters."""
    for deep in (1500.0, 800.0, 400.0, 150.0):
        for half in (0.45, 0.3, 0.15):
            a = ax.at - 30.0 * ax.down
            q = [a + (ax.middle + half * L) * ax.left, a + (ax.middle - half * L) * ax.left]
            g = np.array([q[0], q[1], q[1] - deep * ax.down, q[0] - deep * ax.down])
            if not Polygon(g).intersects(mesh):
                return g
    return g


def _along(edge: LineString, c: float, half: float, out: float, mesh: Polygon) -> np.ndarray:
    """A line `out` feet outside the edge of the mesh, from c - half to c + half along it."""
    n = edge.length
    pts = [edge.interpolate((c + t) % n) for t in np.linspace(-half, half, 5)]
    q = np.array([[a.x, a.y] for a in pts])
    t = q[-1] - q[0]
    t = t / max(np.hypot(*t), 1e-9)
    nrm = np.array([t[1], -t[0]])
    mid = q[2]
    if mesh.contains(Point(mid + 0.5 * out * nrm + 0.01 * nrm)):
        nrm = -nrm
    return q + out * nrm


def _outlet(mesh: Polygon, river: np.ndarray, secs: list[dict], fr, to, cell: float) -> np.ndarray:
    """The downstream edge of the mesh: the stretch of its perimeter next to the last section."""
    a, b = (np.array(to.transform(*secs[-1][k])) for k in ("left_edge", "right_edge"))
    d = river[-1] - river[-2]
    edge = mesh.exterior
    u = (a - b) / max(np.hypot(*(a - b)), 1e-9)
    sq = np.array([u[1], -u[0]])
    sq = sq if sq @ d >= 0 else -sq
    s = np.arange(0.0, edge.length, cell / 5)
    q = np.array([[c.x, c.y] for c in (edge.interpolate(x) for x in s)])
    near = np.abs((q - (a + b) / 2) @ sq) <= 0.3 * cell
    near &= np.abs((q - (a + b) / 2) @ u) <= np.hypot(*(a - b)) / 2 + 3000.0
    if not near.any():
        near = np.hypot(*(q - river[-1]).T) <= 2 * cell
    run_ = _longest(near)
    if len(run_) < 4:
        raise HecError("The downstream end of the 2D area could not be found. Change the length of river or the cell size.")
    q = q[run_]
    k = np.unique(np.round(np.linspace(0, len(q) - 1, 5)).astype(int))
    return q[k] + 0.1 * cell * sq


def _longest(mask: np.ndarray) -> np.ndarray:
    """Indices of the longest run of True around a ring."""
    n = len(mask)
    if mask.all():
        return np.arange(n)
    first = int(np.argmin(mask))
    idx = (np.arange(n) + first) % n
    best: list = []
    cur: list = []
    for i in idx:
        cur = cur + [i] if mask[i] else []
        if len(cur) > len(best):
            best = cur
    return np.array(best, int)


def _inflows(rc: Reach, gr: G.Ground, mesh: Polygon, to, cell: float, slope: float, out_line: np.ndarray, ax: Axis, toe: float, L: float) -> list[Inflow]:
    """One inflow line per side stream, on the edge of the mesh at the low ground nearest to its mouth. Streams that would
    share a line are joined into one."""
    edge = mesh.exterior
    s = np.arange(0.0, edge.length, cell / 4)
    q = np.array([[c.x, c.y] for c in (edge.interpolate(x) for x in s)])
    z = gr.at(q)
    out = LineString(out_line)
    foot = LineString([ax.at + toe * ax.down + (ax.middle + 0.7 * L) * ax.left, ax.at + toe * ax.down + (ax.middle - 0.7 * L) * ax.left])
    pts = shapely.points(q)
    free = (shapely.distance(pts, out) > 3 * cell) & (shapely.distance(pts, foot) > 3 * cell) & ~np.isnan(z)
    got: list[tuple[float, list[dict]]] = []
    for t in rc.side_streams:
        if not t.get("mouth"):
            continue
        m = np.array(to.transform(*t["mouth"]))
        far = np.hypot(*(q - m).T)
        if not free.any() or Point(m).distance(mesh) > 5 * cell:
            continue  # joins below the end of the model
        near = free & (far <= far[free].min() * 1.6 + 2 * cell)
        i = int(np.flatnonzero(near)[np.argmin(z[near])])
        for k, (c, rows) in enumerate(got):
            gap = abs(c - s[i])
            if min(gap, edge.length - gap) < 4 * cell:
                rows.append(t)
                break
        else:
            got.append((float(s[i]), [t]))
    lines = []
    for n, (c, rows) in enumerate(got, 1):
        lines.append(Inflow(f"Side {n}", _along(edge, c, 1.4 * cell, 0.1 * cell, mesh), slope, rows))
    return lines


def _open_crossings(rc: Reach, gr: G.Ground, river: np.ndarray, to, half: float = 150.0, wide: float = 10.0) -> int:
    """Cut each road bank on the river down to a line between the low ground above and below it, as if the culvert were open."""
    sta = DS._stations(river)
    line = LineString(river)
    n = 0
    for c in rc.crossings:
        at = c.get("lonlat") or ([c["lon"], c["lat"]] if c.get("lon") is not None else None)
        if not at:
            continue
        s = line.project(Point(to.transform(*at)))
        ends = []
        for e in (max(s - half, 0.0), min(s + half, sta[-1])):
            o = np.array([np.interp(e, sta, river[:, 0]), np.interp(e, sta, river[:, 1])])
            X, Y = np.meshgrid(np.arange(-60, 61, 5.0), np.arange(-60, 61, 5.0))
            q = o + np.column_stack((X.ravel(), Y.ravel()))
            z = gr.at(q)
            if np.isnan(z).all():
                break
            k = int(np.nanargmin(z))
            ends.append((q[k], float(z[k])))
        if len(ends) < 2:
            continue
        (a, za), (b, zb) = ends
        r0, r1 = (int((gr.y1 - y) / gr.step) for y in (max(a[1], b[1]) + wide, min(a[1], b[1]) - wide))
        c0, c1 = (int((x - gr.x0) / gr.step) for x in (min(a[0], b[0]) - wide, max(a[0], b[0]) + wide))
        r0, c0 = max(r0, 0), max(c0, 0)
        win = gr.z[r0:r1 + 1, c0:c1 + 1]
        Y, X = np.mgrid[r0:r0 + win.shape[0], c0:c0 + win.shape[1]]
        g = np.stack([gr.x0 + (X + 0.5) * gr.step, gr.y1 - (Y + 0.5) * gr.step], axis=-1)
        ab = b - a
        f = np.clip(((g - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
        far = np.hypot(*np.moveaxis(g - (a + f[..., None] * ab), -1, 0))
        cut = far <= max(wide, gr.step)
        win[cut] = np.fmin(win[cut], za + f[cut] * (zb - za))
        n += 1
    return n


def outline(b: Built, lonlat: bool = True) -> dict:
    """The model's parts as map shapes (for the page and for checks)."""
    from pyproj import Transformer

    back = Transformer.from_crs(b.epsg, 4326, always_xy=True)
    f = (lambda a: [[round(float(x), 6), round(float(y), 6)] for x, y in np.column_stack(back.transform(*np.asarray(a).T))]) if lonlat else (
        lambda a: np.asarray(a).tolist())
    sc = b.scene
    feats = [("2D flow area", "Polygon", [f(np.vstack([sc.perimeter, sc.perimeter[:1]]))]),
             ("Reservoir", "Polygon", [f(np.vstack([sc.pool_polygon, sc.pool_polygon[:1]]))]),
             ("Dam", "LineString", f(sc.dam_line)), ("Downstream end", "LineString", f(sc.outlet_line)),
             ("River", "LineString", f(b.river))]
    feats += [(" and ".join(t["name"] for t in i.streams), "LineString", f(i.line)) for i in sc.inflows]
    return {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"name": n}, "geometry": {"type": t, "coordinates": c}}
                                                      for n, t, c in feats]}
