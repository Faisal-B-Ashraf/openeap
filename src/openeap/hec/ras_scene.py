"""The HEC-RAS geometry of a real dam: where the 2D area, the dam and the inflows go, from what research found.

The valley comes from the screening flood (research/downstream.py), widened. The dam's line is found in the lidar near
the crest that research located. Everything is in feet on the model's map projection, elevations in NAVD88.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring

from ..research import downstream as DS
from ..research.terrain import flow_direction
from . import ground as G
from . import banks, ras_cover, ras_mesh, side_ways
from .hms_model import HecError
from .openings import Bank, along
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
    cover_source: str = "NLCD 2021"
    own_streams: list[dict] = field(default_factory=list)  # taken out of side_streams: the map leads them through the dam itself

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

    @staticmethod
    def within(rows: list[dict], miles: float) -> list[dict]:
        """The side streams or road crossings that the river passes before a model of this length ends. Their place on the map does not tell: further down the
        river may bend back towards the model."""
        return [t for t in rows if t.get("river_mile") is None or float(t["river_mile"]) <= miles + 0.1]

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

    def slope_at(self, miles: float) -> float:
        """The river's slope where a model of this length ends."""
        return float(f"{np.interp(miles, [x['river_mile'] for x in self.sections], [x.get('slope') or DS.MIN_SLOPE for x in self.sections]):.3g}")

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
        run_down = 2.0 * self.travel_hr(miles)
        small, large = rec.get("breach.sunny_day.peak_outflow_cfs"), max((x["q_cfs"] for x in self.sections), default=0.0)
        if sid == "sunny_day" and small and large > small:
            run_down *= min((large / small) ** 0.3, 4.0)  # the sections carry the design flood; a smaller flood is shallower and slower
        return float(max(math.ceil(wait + form + run_down + 2.0), 3))

    def area_at(self, mile: float) -> float:
        """Square miles draining to the river at a distance below the dam."""
        return float(self.run.project.dam.drainage_area_sqmi or 0.0) + sum(
            float(t.get("drainage_area_sqmi") or 0) for t in self.side_streams if not t.get("receiving_river") and t["river_mile"] <= mile)

    @cached_property
    def cover_classes(self) -> tuple[Optional[list], str]:
        """(land cover class at points over the corridor, or None; why not). Kept on disk once looked up."""
        from ..research import landcover
        from ..research.sources import Http

        key = hashlib.sha256(json.dumps([self.length_mi, self.line[0], self.line[-1]]).encode()).hexdigest()[:12]
        store = folder(self.run) / "land_cover.json"
        failed = ""
        try:
            old = json.loads(store.read_text())
            if old["key"] == key:
                self.cover_source = old["source"]
                return old["classes"], ""
        except (OSError, ValueError, KeyError):
            pass
        if getattr(self.run, "offline", False):
            return None, " (offline)"
        for wait in (3, 8, None):  # a busy server answers with an error page now and then
            try:
                used: dict[str, str] = {}
                classes = landcover.nlcd_at(Http(), self._sample_points(), used=used)
                self.cover_source = " and ".join(used)
                store.parent.mkdir(parents=True, exist_ok=True)
                store.write_text(json.dumps({"key": key, "source": self.cover_source, "classes": classes}))
                return classes, ""
            except Exception as e:  # noqa: BLE001 (a service that is down must not stop the list)
                failed = f" ({type(e).__name__})"
                if wait:
                    time.sleep(wait)
        return None, failed

    def cover_to(self, miles: float) -> tuple[Optional[list], str]:
        """cover_classes of the valley as far as a model of this length goes."""
        classes, failed = self.cover_classes
        points = self._sample_points() if classes and miles < self.length_mi - 0.1 else []
        if points and len(points) == len(classes):
            fr = DS.Frame(self.run.project.dam.longitude, self.run.project.dam.latitude)
            river = fr.xy(self.line)
            s = DS.project(fr.xy(points), river, DS._stations(river))[0]
            near = [c for c, q in zip(classes, s) if q <= miles * FT_PER_MI]
            classes = near if len(near) >= 20 else classes
        return classes, failed

    def roughness(self, miles: float) -> tuple[float, str]:
        """(Manning's n, reason), averaged from the land cover over the valley down to there."""
        from .ras_settings import manning, manning_table

        classes, failed = self.cover_to(miles)
        try:
            n, share = manning(classes or [])
        except ValueError:
            return 0.08, (f"The land cover service did not answer{failed}, so this is a middle value for a brushy or wooded flood plain. OpenEAP "
                          "asks again the next time it opens this list.")
        top = ", ".join(f"{k.lower()} {v:.0f}%" for k, v in list(share.items())[:3])
        return n, f"Average over the valley from {self.cover_source} land cover ({top}). {manning_table()['source']}."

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
    dam_from: float  # stations of the ends of the real crest on the dam line, which is longer by the spillways
    dam_to: float
    low_ground: float  # lowest ground at the foot of the dam
    river: np.ndarray  # the river below the dam, x and y
    axis: Axis
    notes: list[str]
    cover: Optional["Cover"] = None  # Manning's n by land cover; None: one value
    banks: list[Bank] = field(default_factory=list)  # road and railroad banks across the valley, to check the flow through their openings


@dataclass
class Cover:
    """Class numbers on a grid (row 0 is the north edge), and the name and Manning's n of each class."""
    codes: np.ndarray
    x0: float
    y1: float
    step: float
    table: list[tuple[int, str, float]]
    line: np.ndarray  # the middle of the stream channel in the lidar


ROOM_FT = 2500.0  # the terrain, and the mesh of the first look, reach this much further past the screening flood
LOOK_CELLS = 10_000  # most cells of the first look
FLOOR_CELLS = 3.5  # how many cells down from the dam the ground is cleared for the breach: the second and third row can also lie on the hillside


@dataclass
class Way:
    """The river and the valley below the dam in the model's feet, down to the last section of the modeled length."""
    river: np.ndarray
    secs: list[dict]
    valley: Polygon  # the screening flood and the room beside it
    known: Polygon  # that and ROOM_FT more: the ground to download
    past: Polygon  # beyond the downstream end of the model


def projection(epsg: int):
    """From longitude and latitude to the model's map projection."""
    from pyproj import Transformer

    try:
        return Transformer.from_crs(4326, epsg, always_xy=True)
    except Exception as e:  # noqa: BLE001
        raise HecError(f"EPSG {epsg} is not a map projection this program knows ({e}).") from None


def datum_of(v: dict) -> float:
    if v["datum_offset_ft"] is None:
        raise HecError("Enter NAVD88 minus the project's elevations on the HEC-RAS list: the lidar is in NAVD88 and lidar could not find the "
                       "dam's crest to work it out.")
    return float(v["datum_offset_ft"])


def valley_of(run, rc: Reach, v: dict, to) -> Way:
    from shapely.geometry import shape

    d = run.project.dam
    fr = DS.Frame(d.longitude, d.latitude)
    here = lambda a: np.column_stack(to.transform(*fr.lonlat(a).T))  # noqa: E731
    lxy = fr.xy(rc.line)
    sta = DS._stations(lxy)
    s0 = float(DS.project(fr.xy([(d.longitude, d.latitude)]), lxy, sta)[0][0])
    secs = [x for x in rc.sections if x["river_mile"] <= float(v["length_mi"]) + 0.05]
    if len(secs) < 2:
        secs = rc.sections[:2]
    margin = float(v["margin_ft"])
    room = max(margin, 500.0, 0.25 * rc.corridor_area_sqft / max(rc.length_mi * FT_PER_MI, 1.0)) + ROOM_FT  # the same for 1D and 2D: one download
    s_end = s0 + secs[-1]["station_ft"]
    ss = np.unique(np.concatenate([np.arange(s0, s_end, 100.0), [s_end]]))
    river = here(np.column_stack([np.interp(ss, sta, lxy[:, 0]), np.interp(ss, sta, lxy[:, 1])]))
    valley, known = (shapely.transform(shape(DS._corridor(lxy, sta, s0, secs, fr, m)), lambda a: np.column_stack(to.transform(*a.T)))
                     for m in (margin, room))
    # the model ends on the last section: no ground past that line, however wide the room
    mid, u, dn, half = _end(river, secs, to)
    far_, deep = half + room + 1000.0, room + 1000.0
    past = Polygon([mid + far_ * u, mid - far_ * u, mid - far_ * u + deep * dn, mid + far_ * u + deep * dn])
    valley, known = (_piece_with(g.difference(past), river) for g in (valley, known))
    return Way(river, secs, valley, known, past)


def dam_in_ground(run, rc: Reach, known: Polygon, to, epsg: int, off: float, toe: float, v: dict, http, say, notes: list[str]) -> tuple[G.Ground, Axis, float]:
    """The terrain of the valley and the dam, the dam's line in it, and where along that line the river leaves the dam."""
    d = run.project.dam
    at = np.array(to.transform(*rc.dam_lonlat))
    ahead = np.array(to.transform(*_ahead(rc.line, *rc.dam_lonlat)))
    down = (ahead - at) / np.hypot(*(ahead - at))
    L, crest = float(d.crest_length_ft), d.crest + off
    gr = _ground(run, known.union(Point(at).buffer(L / 2 + toe + 400.0)), epsg, v, http, say)
    ax = find_axis(gr, at, down, crest, L)
    if ax.fit >= 0.4:
        notes.append(f"The dam's line follows the crest in the lidar ({ax.fit * 100:.0f}% of its length is within 2 ft of {crest:.1f} ft NAVD88).")
    else:
        notes.append("The lidar does not show the crest as one straight line, so the dam is drawn square to the river. Check its place on the map.")
    _own_streams(rc, ax, L, _mapped_streams(rc, to, http, say) if rc.side_streams else {}, notes)
    return gr, ax, river_offset(gr, ax, L, toe)


def _own_streams(rc: Reach, ax: Axis, L: float, mapped: dict[str, np.ndarray], notes: list[str]) -> None:
    """Take the streams out of the side streams that the stream map leads through the dam itself. Where two branches meet right below the dam, the river's line can begin on the small
    one, and the dam's own stream then looks like one that joins below it. Its water is already in the flood that comes through the dam."""
    dam = LineString([ax.at + (ax.middle + L / 2) * ax.left, ax.at + (ax.middle - L / 2) * ax.left])

    def through(t: dict) -> bool:
        way = mapped.get(str(t.get("comid")))
        if way is None or ax.fit < 0.4:
            return False
        way = LineString(way)
        meet = way.intersection(dam)
        if meet.is_empty:
            return False
        s = way.project(meet.representative_point())
        return s > 300.0 and float((np.array(way.interpolate(s - 300.0).coords[0]) - ax.at) @ ax.down) < -100.0  # it comes from above the dam, not along its foot

    every = rc.side_streams + rc.own_streams
    rc.own_streams = [t for t in every if through(t)]
    rc.side_streams = sorted((t for t in every if all(t is not q for q in rc.own_streams)), key=lambda t: t.get("river_mile") or 0.0)
    for t in rc.own_streams:
        notes.append(f"The stream map leads {t.get('name') or 'an unnamed stream'} ({t.get('drainage_area_sqmi') or 0:g} sq mi, it meets the river at mile {t.get('river_mile') or 0:g}) through the dam "
                     "itself. Its water is part of the flood that comes through the dam, so it does not come in below the dam once more.")


def build(run, sheet, http=None, say: Callable[[str], None] = lambda s: None, look: bool = False, wet: Optional[Polygon] = None) -> Built:
    """Everything HEC-RAS needs to know about the ground, the dam and the edges of the model. look: a wide mesh of large cells, for finding
    out how far the flood spreads. wet: what that found; the mesh then covers it and the room beside it, no more."""
    d = run.project.dam
    v = sheet.values()
    rc = Reach.of(run)
    epsg, cell, toe, off = int(v["epsg"]), float(v["cell_ft"]), float(v["toe_ft"]), datum_of(v)
    notes: list[str] = []
    to = projection(epsg)
    way = valley_of(run, rc, v, to)
    river, secs, valley, known, margin = way.river, way.secs, way.valley, way.known, float(v["margin_ft"])
    if look:
        most = min(LOOK_CELLS, 0.5 * valley.area / cell**2)  # a look costs less than the run it is for
        valley, margin = known, margin + ROOM_FT
        cell = max(2.0 * cell, math.ceil(math.sqrt(known.area / most) / 10) * 10.0)

    L = float(d.crest_length_ft)
    gr, ax, ro = dam_in_ground(run, rc, known, to, epsg, off, toe, v, http, say, notes)
    if wet is not None:
        room = shapely.unary_union([wet.buffer(max(margin, 3 * cell)), LineString(river).buffer(3 * cell)])
        valley = _piece_with(room.intersection(known.union(_with_ground(room.difference(known), gr))).difference(way.past), river)

    mapped = _mapped_streams(rc, to, http, say)
    lakes = _reservoirs(rc, gr, river, secs, valley, mapped, float(v["length_mi"]), ax.at + toe * ax.down, cell)

    # the 2D area: the valley from the foot of the dam down
    behind = _behind(ax, river, L, toe, cell, max(np.hypot(*(np.array(valley.bounds[2:]) - np.array(valley.bounds[:2]))), 2 * L), margin)
    foot = ax.at + (toe + 1.0) * ax.down + ro * ax.left
    # the foot of the dam belongs to the area even where the corridor is narrower than the dam
    pad = Polygon([ax.at + a * ax.down + (ax.middle + b * L / 2) * ax.left for a, b in ((toe, 1), (toe, -1), (toe + 3 * cell, -1), (toe + 3 * cell, 1))])
    area = shapely.unary_union([valley, pad]).difference(shapely.unary_union([behind, *(k.area for _, k in lakes)]))
    parts = list(getattr(area, "geoms", [area]))
    area = min(parts, key=lambda g: (g.distance(Point(foot)), -g.area))
    if area.area < 0.5 * sum(g.area for g in parts):
        area = max(parts, key=lambda g: g.area)
    area = Polygon(area.exterior)
    tops = []
    if v.get("bank_faces") and not look and rc.crossings:
        line = LineString(river)
        at = [line.project(Point(to.transform(c["longitude"], c["latitude"]))) for c in rc.within(rc.crossings, float(v["length_mi"])) if "at the dam" not in (c.get("note") or "")]
        tops = banks.lines(gr, river, ras_cover.channel_line(gr, river), secs, at, toe + 4 * cell, line.length - 3 * cell)
    for k in range(1, 5):
        P, cells, problems = ras_mesh.build(area, cell, tops)
        edge = np.array(LineString(np.vstack([P, P[:1]])).segmentize(20.0).coords)
        if not np.isnan(gr.at(edge)).any():
            break
        area = _piece_with(_with_ground(area, gr, 0.5 * k * cell), river)  # rounding the corners took the edge past the terrain, which HEC-RAS refuses
    if problems:
        notes.append(f"The mesh still has {problems[0]}; HEC-RAS may ask for a repair there.")
    mesh = Polygon(P)
    lakes = [(t, k) for t, k in lakes if mesh.intersection(k.area).area < 0.3 * k.area.intersection(valley).area]  # the others lie in the middle of the mesh
    if lakes:
        one = len(lakes) == 1
        notes.append(("A side stream comes" if one else f"{len(lakes)} side streams come") + " out of a reservoir whose dam stands above the river's flood: "
                     + ", ".join(f"{t.get('name') or 'an unnamed stream'} at river mile {t['river_mile']:.1f} (dam about {k.height:.0f} ft high)" for t, k in lakes)
                     + f". The model leaves the reservoir{'' if one else 's'} out and the stream{' comes' if one else 's come'} in over the dam, as if "
                     f"{'the reservoir were' if one else 'they were'} full. {'That dam does' if one else 'Those dams do'} not fail in this model.")
    if tops:
        notes.append(f"{len(tops)} road and railroad banks across the valley have cell faces along their tops, so that no water runs through them.")
    say(f"2D mesh: {len(cells):,} cells of {cell:g} ft over {mesh.area / SQFT_PER_ACRE:,.0f} acres")

    # the dam: its crest and spillways, then the breach where the river leaves
    half = max([v[f"{k}_bottom_width_ft"] / 2 + v[f"{k}_side_slope"] * d.height_ft for k in ("sdf", "sunny_day") if v.get(f"{k}_bottom_width_ft")] + [0.0])
    ro = float(np.clip(ro, ax.middle - max(L / 2 - half, 0.0), ax.middle + max(L / 2 - half, 0.0)))
    dam = _crossing(d, float(off), gr, mesh, cells, ax, ro, toe, cell, float(run.record.get("sdf.peak_pool_elev_ft") or d.crest), half)
    dam_from = dam.start - (ax.middle + L / 2)
    breach_sta = dam.start - ro
    if dam.notch[1] > dam.notch[0]:
        side = (dam.start - sum(dam.notch) / 2) - ro
        notes.append(f"The spillway is drawn {abs(side):,.0f} ft {'left' if side > 0 else 'right'} of the breach, looking downstream, where the ground below "
                     "the dam is low enough to take its flow.")
        if min(dam.notch[1], breach_sta + half) - max(dam.notch[0], breach_sta - half) > 5:
            notes.append("The spillway and the breach share part of the dam, because the valley is narrow. As the breach opens it takes over that part.")
    if abs(dam.capacity - 1.0) > 0.03:
        notes.append(f"At the highest pool of the design flood the dam in HEC-RAS passes {abs(dam.capacity - 1) * 100:.0f}% "
                     f"{'less' if dam.capacity < 1 else 'more'} than in HEC-HMS, because of the high ground behind its ends.")

    low = _low_ground(gr, mesh, ax, ro, toe, cell)
    if half and v["breach_floor"]:
        clear = max(1.25 * cell, FLOOR_CELLS * float(v["cell_ft"]))
        deep = _breach_floor(gr, ax, ro, toe, clear, half, max(d.streambed_elev_ft + float(off), low + 0.1))
        if deep > 2.0:
            notes.append(f"In the first {clear:.0f} ft below the dam the terrain is cut down to the bottom of the breach, across its top width of {2 * half:.0f} ft "
                         f"(at most {deep:.0f} ft deep). The cells there would otherwise sit on the hillside, hold water above the pool and upset the flow through the breach.")
    ev = _storage(run, float(off))
    out_line = _outlet(mesh, river, secs, to, cell, margin)
    inflows = _inflows(rc, gr, mesh, to, cell, float(v["inflow_slope"]), out_line, ax, toe, L, mapped, float(v["length_mi"]))
    unknown = sum(1 for f in inflows for t in f.streams if str(t.get("comid")) not in mapped)
    if unknown:
        notes.append(f"The mapped line of {unknown} side stream{'s' if unknown > 1 else ''} did not arrive (USGS NLDI), so the place where "
                     f"{'they enter' if unknown > 1 else 'it enters'} the mesh is the low ground nearest to the mouth. Run the model again later to use the mapped line.")
    cuts_at = openings(rc, str(v.get("culverts")))
    n = _open_crossings([to.transform(c["longitude"], c["latitude"]) for c, _ in cuts_at], gr, river, float(v.get("opening_ft") or 0.0)) if cuts_at else 0
    if n:
        notes.append(f"{n} road and railroad crossings were solid in the lidar and were opened in the terrain" + (f", {v['opening_ft']:g} ft wide." if v.get("opening_ft") else ", as wide as the stream beside them."))
    through = _open_sides(inflows, gr, river, to, mapped, lakes)
    if through:
        notes.append(f"{len(through)} side stream{'s' if len(through) > 1 else ''} would have been held back by a road bank or a dam that the lidar shows as solid: "
                     + ", ".join(f"{name} ({h:.0f} ft)" for name, h in through) + ". The terrain is cut open there, so that all of the stream's water gets to the river. "
                     "A reservoir on it holds nothing back in this model.")
    shut = blocked(gr, river)
    if shut:
        notes.append("Banks still across the river, where water ponds first: " + ", ".join(f"river mile {m:g} ({h:.0f} ft)" for m, h in shut[:8])
                     + (f" and {len(shut) - 8} more" if len(shut) > 8 else "") + ".")
    sc = Scene(d.name, P, cells, cell, float(v["manning_n"]), _pool(ax, mesh, L), ev, dam.line, dam.profile, float(v["dam_width_ft"]),
               float(d.crest_coefficient), out_line, float(v["outlet_slope"]), inflows, float(v["volume_tol"]), float(v["area_fraction"]),
               float(v["profile_tol"]), float(v["face_area_tol"]), float(v["conveyance_ratio"]), float(v["laminar_depth"]))
    cover = _cover(rc, gr, river, mesh, epsg, v, http, say, notes) if str(v["n_by"]) == "cover" and not look else None
    return Built(sc, gr, epsg, float(off), float(breach_sta), dam_from, dam_from + L, low, river, ax, notes, cover, [along(gr, q, i, river) for q, i in tops])


def _cover(rc: Reach, gr: G.Ground, river: np.ndarray, mesh: Polygon, epsg: int, v: dict, http, say, notes: list[str]) -> Cover:
    """The land cover over the mesh with the stream channel drawn into it."""
    from ..research import landcover as LC
    from ..research.sources import Http
    from . import ras_cover as RC
    from .ras_settings import manning_table

    step = max(RC.GRID_FT, gr.step)
    a, b, c, d = mesh.bounds
    x0, y1 = math.floor((a - 200) / step) * step, math.ceil((d + 200) / step) * step
    nc, nr = int((c + 200 - x0) / step) + 1, int((y1 - b + 200) / step) + 1
    store = folder(rc.run) / "ground" / f"cover_{hashlib.sha256(json.dumps([epsg, x0, y1, nr, nc, step]).encode()).hexdigest()[:12]}.npz"
    codes = np.zeros((nr, nc), "uint8")
    if store.exists():
        codes = np.load(store)["codes"]
    elif not (getattr(rc.run, "offline", False) and http is None):
        got: dict = {}
        for wait in (5, 15, 40, 90, None):  # the service has breaks of a few minutes
            try:
                codes, failed = RC.classes(http or Http(), epsg, x0, y1, nr, nc, step, got)
            except AttributeError as e:
                failed, wait = e, None
            if failed is None:
                store.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(store, codes=codes)
                other = sorted({g.source[0] for g in got.values()} - {LC.MRLC[0]})
                if other:
                    notes.append(f"MRLC's land cover server was down, so Manning's n uses {other[0]} there, a close relative of NLCD 2021.")
                break
            if wait:
                say(f"The land cover service did not answer ({_brief(failed)}); asking again in {wait} seconds")
                time.sleep(wait)
        if failed is not None:
            points = rc.cover_classes[0]
            if points:
                import pyproj

                lon, lat = np.array(rc._sample_points()).T
                xy = np.column_stack(pyproj.Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat))
                codes = RC.nearest(codes, xy, points, x0, y1, step)
                notes.append(f"The land cover map did not arrive in full ({_brief(failed)}). Where it is missing, Manning's n follows the land cover at the "
                             f"nearest of {len(points)} points over the valley. Run the model again later to use the full map.")
            else:
                notes.append(f"The land cover service did not answer ({_brief(failed)}), so everything outside the stream channel has a Manning's n of "
                             f"{float(v['manning_n']):g}. Run the model again later to use the land cover.")
    t = manning_table()["classes"]
    codes = np.where(np.isin(codes, list(t)), codes, RC.UNKNOWN).astype("uint8")
    line = RC.channel_line(gr, river)
    own = float(v.get("channel_ft") or 0.0)
    ft = (lambda s: own) if own else (lambda s: RC.bankfull_width_ft(rc.area_at(s / FT_PER_MI)))
    codes = RC.draw_channel(codes, line, ft, x0, y1, step)
    here = [int(k) for k in np.unique(codes) if k in t]
    table = [(RC.UNKNOWN, "NoData", float(v["manning_n"])), (RC.CHANNEL, "Stream channel", float(v["channel_n"]))]
    table += [(k, t[k]["name"], float(v.get(f"n_{k}") or (t[k]["low"] + t[k]["high"]) / 2)) for k in here]
    return Cover(codes, x0, y1, step, table, line)


def _brief(e: Exception) -> str:
    return f"{type(e).__name__}: {e}".split("?")[0][:120]  # without the long web address


def _ahead(line, lon: float, lat: float) -> tuple[float, float]:
    fx, fy = flow_direction([tuple(q) for q in line], lon, lat)
    return lon + fx * 100 * 0.3048 / (111_320 * math.cos(math.radians(lat))), lat + fy * 100 * 0.3048 / 111_320


def _with_ground(area, gr: G.Ground, room: float = 0.0, step: float = 100.0):
    """The part of an area with terrain under it (the lidar comes in tiles), staying at least `room` away from where there is none."""
    if area.is_empty:
        return area
    x0, y0, x1, y1 = area.bounds
    X, Y = np.meshgrid(np.arange(x0, x1 + step, step), np.arange(y0, y1 + step, step))
    p = np.column_stack((X.ravel(), Y.ravel()))
    p = p[shapely.contains_xy(area.buffer(step), p[:, 0], p[:, 1])]
    none = p[np.isnan(gr.at(p))]
    h = step + gr.step + room  # the terrain can end anywhere between two points of the grid
    return area.difference(shapely.unary_union(shapely.box(none[:, 0] - h, none[:, 1] - h, none[:, 0] + h, none[:, 1] + h)))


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


def foot_of_dam(gr: G.Ground, ax: Axis, ro: float, L: float, toe: float) -> float:
    """How far below its centerline the dam's face ends in the lidar: where the ground stops falling steeply. Between `toe`, the place the list
    gives, and 2.5 times that."""
    t = np.clip(ro + np.arange(-0.25, 0.26, 0.05) * L, ax.middle - L / 2, ax.middle + L / 2)
    d = np.arange(toe, 2.5 * toe + 41.0, 10.0)
    z = np.array([gr.at(ax.at + x * ax.down + t[:, None] * ax.left) for x in d])
    flat = (z[:-4] - z[4:]) / 40.0 < 0.12
    ends = [d[np.argmax(f)] for f in flat.T if f.any()]
    return float(np.percentile(ends, 75)) if ends else toe


def _behind(ax: Axis, river: np.ndarray, L: float, toe: float, cell: float, wide: float, margin: float) -> Polygon:
    """The ground on the reservoir's side of the dam, which the 2D area leaves out: everything behind the line of the dam's foot. Where the
    river turns back past that line further down the valley, the ground nearer to the river than to the dam stays in."""
    a, b = ax.at + toe * ax.down + wide * ax.left, ax.at + toe * ax.down - wide * ax.left
    back = margin + L + 1000.0
    if back >= 0.5 * np.hypot(*(river[-1] - river[0])):
        back = 2 * wide
    behind = Polygon([a, b, b - back * ax.down, a - back * ax.down])
    crest = LineString([ax.at + (ax.middle + k * L / 2) * ax.left for k in (1, -1)])
    p = river[(river - ax.at) @ ax.down < toe + cell]
    far = shapely.distance(shapely.points(p), crest) if len(p) else np.zeros(0)
    keep = far > 3 * cell  # the river's first steps below the dam are not a turn
    if keep.any():
        r = np.maximum(0.5 * far[keep], 1.6 * cell)
        behind = behind.difference(shapely.unary_union(shapely.buffer(shapely.points(p[keep]), r)))
    return behind


@dataclass
class Crossing:
    """The dam as one line for HEC-RAS: stations run from the left end to the right."""
    line: np.ndarray
    profile: list[tuple[float, float]]
    start: float  # offset of the left end from the river point, + to the left
    capacity: float  # flow over it at the design pool, as a share of what the spillways and the crest pass in HEC-HMS
    notch: tuple[float, float]  # stations of the spillways


def _foot(gr: G.Ground, mesh: Polygon, cells: np.ndarray, ax: Axis, toe: float, cell: float, u: np.ndarray) -> np.ndarray:
    """At each offset along the dam, the lowest ground of the mesh cell it pours into (the highest such value within half a cell, because
    HEC-RAS's faces need not line up with ours). HEC-RAS refuses a dam whose top is lower than that."""
    from scipy.spatial import cKDTree

    to_dam = lambda q: ((q - ax.at) @ ax.left, (q - ax.at) @ ax.down)  # noqa: E731
    s = np.arange(0.0, mesh.exterior.length, max(cell / 20, 2.0))
    e = np.array([[c.x, c.y] for c in shapely.line_interpolate_point(mesh.exterior, s)])
    eu, ed = to_dam(e)
    near = (ed < toe + 4 * cell) & (eu > u.min() - 2 * cell) & (eu < u.max() + 2 * cell)
    if not near.any():
        raise HecError("The mesh does not reach the foot of the dam. Change the distance from the dam's centerline to the mesh on the HEC-RAS list.")
    e, eu, ed = e[near], eu[near], ed[near]
    tree = cKDTree(cells)
    # the lowest ground of every cell along that edge
    x0, y0 = e.min(axis=0) - 1.5 * cell
    x1, y1 = e.max(axis=0) + 1.5 * cell
    first = lambda a, origin: origin + (np.floor((a - origin) / gr.step) + 0.5) * gr.step  # noqa: E731 (centers of the terrain's own pixels)
    X, Y = np.meshgrid(np.arange(first(x0, gr.x0), x1, gr.step), np.arange(first(y0, gr.y1), y1, gr.step))
    q = np.column_stack((X.ravel(), Y.ravel()))
    du, dd = to_dam(q)
    q = q[(dd < toe + 6 * cell) & (dd > ed.min() - cell) & (du > u.min() - 3 * cell) & (du < u.max() + 3 * cell)]
    shapely.prepare(mesh)
    q = q[shapely.contains_xy(mesh, q[:, 0], q[:, 1])]
    z = gr.at(q)
    q, z = q[~np.isnan(z)], z[~np.isnan(z)]
    if not len(z):
        raise HecError("The lidar has no ground at the foot of the dam.")
    low = np.full(len(cells), np.inf)
    np.minimum.at(low, tree.query(q)[1], z)
    # the edge in front of each offset: the stretch nearest the dam
    side = np.abs(eu[None, :] - u[:, None])
    k = np.argmin(np.where(side <= max(cell / 10, 4.0), ed[None, :], ed[None, :] + 10 * side + 1e4), axis=1)
    here = low[tree.query(e[k] + 0.01 * ax.down)[1]]
    here = np.where(np.isinf(here), -np.inf, here)
    return np.array([here[np.abs(u - a) <= 0.6 * cell].max() for a in u])


def _crossing(d, off: float, gr: G.Ground, mesh: Polygon, cells: np.ndarray, ax: Axis, ro: float, toe: float, cell: float, pool: float,
              breach_half: float) -> Crossing:
    """Where the spillways sit on the dam's line. Each is a notch, longer or shorter than the real one by the ratio of its weir coefficient to
    the dam's, because HEC-RAS takes one coefficient for the whole dam. The notches go where the ground below the dam is lower than they
    are, clear of the breach where there is room, and where the lidar shows a gap in the crest if two places are as good."""
    crest, L, C = d.crest + off, float(d.crest_length_ft), float(d.crest_coefficient)
    cuts = [(o.length_ft * o.coefficient / C, o.crest_elev_ft + off) for o in d.outlets if o.length_ft * o.coefficient > 0 and o.crest_elev_ft < d.crest]
    W = sum(w for w, _ in cuts)
    T = L + W
    step = max(5.0, T / 300)
    u = np.arange(ax.middle - L / 2 - W - step, ax.middle + L / 2 + W + 2 * step, step)
    need = _foot(gr, mesh, cells, ax, toe, cell, u) + 0.5
    seen = gr.at(ax.at + u[:, None] * ax.left)
    h = max(pool + off, min([e for _, e in cuts] + [crest]) + 1.0)
    weir = lambda z: C * np.clip(h - z, 0.0, None) ** 1.5  # noqa: E731
    wanted = sum(w * weir(np.array(e)) for w, e in cuts) + L * weir(np.array(crest))
    x = np.arange(step / 2, T, step)
    edges = np.cumsum([0.0] + [w for w, _ in cuts])

    def top(at: float) -> np.ndarray:
        z = np.full(len(x), crest)
        for (_, e), a, b in zip(cuts, edges[:-1], edges[1:]):
            z[(x >= at + a) & (x < at + b)] = e
        return z

    best = None
    for f in (1.0, 0.75, 0.5, 0.25, 0.0) if W else (0.0,):
        start = ax.middle + L / 2 + f * W
        at_u = start - x
        floor, gap = np.interp(at_u, u, need), np.interp(at_u, u, np.nan_to_num(seen, nan=crest)) < crest - 2.0
        for at in np.arange(0.0, L + 1e-6, step) if W else (0.0,):
            z = np.maximum(top(at), floor)
            got = float(weir(z).sum() * (T / len(x)) / max(wanted, 1e-9))
            inside = (x >= at) & (x < at + W)
            shared = max(0.0, min(at + W, start - ro + breach_half) - max(at, start - ro - breach_half)) / W if W else 0.0
            score = abs(got - 1.0) + 0.25 * shared - 0.05 * (float(gap[inside].mean()) if inside.any() else 0.0)
            if best is None or score < best[0] - 1e-6:
                best = (score, start, at, got)
    _, start, at, got = best

    prof: list[tuple[float, float]] = []
    parts = [(0.0, at, crest)] + [(at + a, at + b, e) for (_, e), a, b in zip(cuts, edges[:-1], edges[1:])] + [(at + W, T, crest)]
    for a, b, e in parts:
        if b - a < 0.05:
            continue
        xs = np.unique(np.concatenate([[a], np.arange(math.ceil(a / step) * step, b, step), [b]]))
        r = np.interp(start - xs, u, need)
        zs = np.round(np.maximum(e, np.maximum(r[:-1], r[1:])), 2)  # level steps, so that no stretch dips under its cell
        first = np.flatnonzero(np.r_[True, zs[1:] != zs[:-1]])
        for i, j in zip(first, np.r_[first[1:], len(zs)]):
            prof += [(round(float(xs[i]), 1), float(zs[i])), (round(float(xs[j]), 1), float(zs[i]))]
    prof = [q for i, q in enumerate(prof) if i == 0 or q != prof[i - 1]]
    left_end = ax.at + start * ax.left
    line = np.array([left_end, left_end - T / 2 * ax.left, left_end - T * ax.left])
    return Crossing(line, prof, float(start), got, (float(at), float(at + W)))


def _low_ground(gr: G.Ground, mesh: Polygon, ax: Axis, ro: float, toe: float, cell: float) -> float:
    """The lowest ground in the cells the breach pours into. HEC-RAS cannot breach below it."""
    b = Point(ax.at + (toe + cell) * ax.down + ro * ax.left).buffer(2.0 * cell).intersection(mesh)
    if b.is_empty:
        b = mesh.intersection(Point(ax.at).buffer(toe + 4 * cell))
    if b.is_empty:
        raise HecError("The mesh does not come near the dam, so the dam is probably not where its coordinates say. Check its place on the map.")
    x0, y0, x1, y1 = b.bounds
    s = max(gr.step, 5.0)
    X, Y = np.meshgrid(np.arange(x0, x1, s), np.arange(y0, y1, s))
    q = np.column_stack((X.ravel(), Y.ravel()))
    z = gr.at(q[shapely.contains_xy(b, q[:, 0], q[:, 1])])
    z = z[~np.isnan(z)]
    if not len(z):
        raise HecError("The lidar has no ground at the foot of the dam.")
    return float(z.min())


def _breach_floor(gr: G.Ground, ax: Axis, ro: float, toe: float, reach: float, half: float, bottom: float) -> float:
    """Cut the ground just below the dam to the breach's bottom, as wide as the breach at its top, so that every cell the breach pours into has room
    at the river's level. A small cell on the hillside fills in one step and turns the flow back into the reservoir. Returns the deepest cut."""
    c = np.array([ax.at + a * ax.down + (ro + b) * ax.left for a in (toe - 2 * gr.step, toe + reach) for b in (-half, half)])
    r0, r1 = (int((gr.y1 - y) / gr.step) for y in (c[:, 1].max(), c[:, 1].min()))
    c0, c1 = (int((x - gr.x0) / gr.step) for x in (c[:, 0].min(), c[:, 0].max()))
    r0, c0 = max(r0, 0), max(c0, 0)
    win = gr.z[r0:r1 + 1, c0:c1 + 1]
    if not win.size:
        return 0.0
    Y, X = np.mgrid[r0:r0 + win.shape[0], c0:c0 + win.shape[1]]
    g = np.stack([gr.x0 + (X + 0.5) * gr.step, gr.y1 - (Y + 0.5) * gr.step], axis=-1) - ax.at
    d = g @ ax.down
    cut = (np.abs(g @ ax.left - ro) <= half) & (d >= toe - 2 * gr.step) & (d <= toe + reach) & (win > bottom)
    deep = float((win[cut] - bottom).max()) if cut.any() else 0.0
    win[cut] = bottom
    return deep


def _storage(run, off: float) -> list[tuple[float, float]]:
    """The HEC-HMS storage curve raised to NAVD88, in at most 100 rows."""
    from . import hms_model

    r = hms_model.plan(run)["reservoir"]
    e, s = np.array(r["elev"]), np.array(r["storage"])
    if len(e) > 100:
        k = np.unique(np.round(np.linspace(0, len(e) - 1, 100)).astype(int))
        e, s = e[k], s[k]
    return rising([(round(float(a + off), 2), round(float(b), 2)) for a, b in zip(e, s)])


def rising(curve: list[tuple[float, float]], least: float = 0.01) -> list[tuple[float, float]]:
    """A storage curve whose volume grows with every row. HEC-RAS refuses one that stands still ("does not have increasing volume"), as a rounded
    curve does near the streambed."""
    out = []
    for e, s in curve:
        out.append((e, round(max(s, out[-1][1] + least), 2) if out else s))
    return out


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


def _end(river: np.ndarray, secs: list[dict], to) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """The last section: its middle, the direction along it, the direction down the valley, and half its length."""
    a, b = (np.array(to.transform(*secs[-1][k])) for k in ("left_edge", "right_edge"))
    u = (a - b) / max(np.hypot(*(a - b)), 1e-9)
    down = np.array([u[1], -u[0]])
    d = river[-1] - river[max(len(river) - 4, 0)]
    return (a + b) / 2, u, (down if down @ d >= 0 else -down), float(np.hypot(*(a - b)) / 2)


def _piece_with(g, river: np.ndarray) -> Polygon:
    """The part of a shape that holds most of the river."""
    parts = list(getattr(g, "geoms", [g]))
    line = LineString(river)
    return max(parts, key=lambda q: q.intersection(line).length)


def _outlet(mesh: Polygon, river: np.ndarray, secs: list[dict], to, cell: float, room: float) -> np.ndarray:
    """The downstream edge of the mesh: from where the river leaves it, both ways across the valley, until the edge turns up the valley or
    has passed the ends of the last section (`room` feet past the screening flood)."""
    mid, u, down, half = _end(river, secs, to)
    edge = mesh.exterior
    inside = np.flatnonzero(shapely.contains_xy(mesh, river[:, 0], river[:, 1]))
    if not len(inside):
        raise HecError("The river below the dam does not run through the 2D area. Change the cell size or the room beside the flood.")
    # the river leaves through the edge ahead of its last point inside
    p = river[inside[-1]]
    way = np.vstack([p, river[inside[-1] + 1:], river[-1] + 20 * cell * down])
    out = LineString(way).intersection(edge)
    s0 = edge.project(min(getattr(out, "geoms", [out]), key=lambda g: g.distance(Point(p))).centroid if not out.is_empty else Point(p))
    n = edge.length
    step = cell / 5
    at = lambda s: np.array([[g.x, g.y] for g in shapely.line_interpolate_point(edge, np.mod(np.atleast_1d(s), n))])  # noqa: E731
    most = half + room + 0.5 * cell

    def reach(sign: int) -> float:
        """How far along the edge it still runs across the valley (within 50 degrees of square, over a cell and a half)."""
        s, good = 0.0, 0.0
        while s < n / 4:
            q = at([s0 + sign * s, s0 + sign * (s + 1.5 * cell)])
            t = q[1] - q[0]
            if abs(t @ down) > 0.77 * np.hypot(*t) or abs((q[0] - mid) @ u) > most:
                break
            s += step
            good = s
        return good

    lo, hi = s0 - reach(-1), s0 + reach(1)
    if hi - lo < 1.5 * cell:  # a pointed end
        lo, hi = s0 - 1.5 * cell, s0 + 1.5 * cell
    q = at(np.linspace(lo, hi, 9))
    return q + 0.1 * cell * down


def _mapped_streams(rc: Reach, to, http, say=lambda s: None) -> dict[str, np.ndarray]:
    """The mapped line of each side stream (NHDPlus) on the model's projection, going down to its mouth, by comid. Kept in the project once downloaded."""
    from concurrent.futures import ThreadPoolExecutor

    store = folder(rc.run) / "ground" / "side_streams.json"
    have: dict = json.loads(store.read_text(encoding="utf-8")) if store.exists() else {}
    want = [str(t["comid"]) for t in rc.side_streams if t.get("comid") and t.get("mouth") and str(t["comid"]) not in have]
    if want and not (getattr(rc.run, "offline", False) and http is None):
        from ..research.sources import Http
        from ..research.tributaries import path_to_mouth

        web = http or Http()

        def get(comid: str) -> list:
            try:
                return path_to_mouth(web, int(comid))
            except Exception:  # noqa: BLE001 (the notes say which streams have none)
                return []

        say(f"Side streams: looking up the mapped lines of {len(want)}")
        with ThreadPoolExecutor(max_workers=4) as pool:
            got = {c: [[round(x, 6), round(y, 6)] for x, y in line] for c, line in zip(want, pool.map(get, want)) if len(line) > 1}
        if got:
            have.update(got)
            store.parent.mkdir(parents=True, exist_ok=True)
            store.write_text(json.dumps(have), encoding="utf-8")
    return {c: np.column_stack(to.transform(*np.array(line).T)) for c, line in have.items()}


def _reservoirs(rc: Reach, gr: G.Ground, river: np.ndarray, secs: list[dict], valley: Polygon, mapped: dict[str, np.ndarray], miles: float, dam: np.ndarray,
                cell: float) -> list[tuple[dict, side_ways.Lake]]:
    """The reservoirs on side streams that the river's flood does not reach over their dams: (side stream, reservoir)."""
    line, out = LineString(river), []
    sta, deep = np.array([x["station_ft"] for x in secs], float), np.array([x["depth_ft"] for x in secs], float)
    near = np.column_stack([m.ravel() for m in np.meshgrid(np.arange(-60.0, 61.0, 10.0), np.arange(-60.0, 61.0, 10.0))])

    def flood_at(p: np.ndarray) -> float:
        s = line.project(Point(p))
        z = gr.at(np.array(line.interpolate(s).coords[0]) + near)
        return np.inf if np.isnan(z).all() else float(np.nanmin(z) + np.interp(s, sta, deep))

    for t in rc.within(rc.side_streams, miles):
        way = mapped.get(str(t.get("comid")))
        if way is None or not t.get("mouth"):
            continue
        way, (into, _) = LineString(way), _way_in(way, valley)
        way = substring(way, max(way.project(Point(into)) - 3000.0, 0.0), way.length)
        lake = side_ways.lake_on(gr, side_ways.bed_of(gr, np.array(way.coords)), flood_at, cell) if way.length > 100.0 else None
        if lake is None or lake.area.distance(line) < 1.5 * cell or lake.area.distance(Point(dam)) < 3 * cell or not lake.area.intersects(valley):
            continue
        out.append((t, lake))
    return out


def _way_in(line: np.ndarray, mesh: Polygon) -> tuple[np.ndarray, np.ndarray]:
    """(where a side stream comes into the mesh, its line from there to the mouth): going up from the mouth, the first place where it leaves the mesh."""
    up = LineString(line[::-1])
    inside = up.intersection(mesh)
    parts = [g for g in getattr(inside, "geoms", [inside]) if g.geom_type == "LineString" and g.length > 0]
    own = min(parts, key=lambda g: g.distance(Point(line[-1])), default=None)
    if own is None or own.distance(Point(line[-1])) > 1.0:
        return line[-1], line[-2:]
    end = max(up.project(Point(c)) for c in (own.coords[0], own.coords[-1]))
    return np.array(up.interpolate(end).coords[0]), np.array(substring(up, 0.0, end).coords)[::-1]


def _inflows(rc: Reach, gr: G.Ground, mesh: Polygon, to, cell: float, slope: float, out_line: np.ndarray, ax: Axis, toe: float, L: float,
             mapped: Optional[dict[str, np.ndarray]] = None, miles: float = np.inf) -> list[Inflow]:
    """One inflow line per side stream, on the edge of the mesh where its mapped line crosses it (without a mapped line: at the low ground nearest to its
    mouth). Streams that would share a line are joined into one."""
    edge = mesh.exterior
    s = np.arange(0.0, edge.length, cell / 4)
    q = np.array([[c.x, c.y] for c in (edge.interpolate(x) for x in s)])
    z = gr.at(q)
    out = LineString(out_line)
    foot = LineString([ax.at + toe * ax.down + (ax.middle + 0.7 * L) * ax.left, ax.at + toe * ax.down + (ax.middle - 0.7 * L) * ax.left])
    pts = shapely.points(q)
    free = (shapely.distance(pts, out) > 3 * cell) & (shapely.distance(pts, foot) > 3 * cell) & ~np.isnan(z)
    got: list[tuple[float, list[dict]]] = []
    for t in rc.within(rc.side_streams, miles):
        if not t.get("mouth"):
            continue
        m = np.array(to.transform(*t["mouth"]))
        if not free.any() or Point(m).distance(mesh) > 5 * cell:
            continue  # joins below the end of the model
        line = (mapped or {}).get(str(t.get("comid")))
        if line is not None and mesh.contains(Point(line[0])) and Point(line[0]).distance(edge) > ras_cover.SEARCH_FT:
            i = _easiest_way_in(gr, q, z, free, line[0], cell)
        elif line is not None:
            far = np.hypot(*(q - _way_in(line, mesh)[0]).T)
            near = free & (far <= max(far[free].min() + cell, ras_cover.SEARCH_FT))  # the stream's bed lies this close to its mapped line
            i = int(np.flatnonzero(near)[np.argmin((z + 0.02 * far)[near])])
        else:
            far = np.hypot(*(q - m).T)
            # where the side valley leaves the mesh: low ground, and a stream climbs about 2 ft in 100 on the way there
            near = free & (far <= max(far[free].min() * 1.6 + 2 * cell, 3000.0))
            i = int(np.flatnonzero(near)[np.argmin((z + 0.02 * far)[near])])
            side = np.flatnonzero(free & (np.abs((s - s[i] + edge.length / 2) % edge.length - edge.length / 2) <= 2 * cell))
            i = int(side[np.argmin(z[side])])  # the middle of the line goes on the stream's own low point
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


def _easiest_way_in(gr: G.Ground, q: np.ndarray, z: np.ndarray, free: np.ndarray, start: np.ndarray, cell: float) -> int:
    """For a stream that the map begins on the floor of the valley, inside the mesh: the point of the mesh's edge from which its water gets to that beginning with the least climb. The
    nearest low ground can lie on the other side of a hill."""
    far = np.hypot(*(q - start).T)
    near = np.flatnonzero(free & (far <= max(1.6 * far[free].min() + 2 * cell, 1500.0)))
    pick = near[np.unique(np.linspace(0, len(near) - 1, 30).round().astype(int))]
    low = _on_ground(gr, start)
    climb = np.array([spill_level(gr, _on_ground(gr, q[k]), low) + 0.02 * far[k] for k in pick])
    beside = np.flatnonzero(free & (np.hypot(*(q - q[pick[int(np.argmin(climb))]]).T) <= 2 * cell))
    return int(beside[np.argmin(z[beside])])  # the middle of the line goes on the low ground there


def _open_sides(inflows: list[Inflow], gr: G.Ground, river: np.ndarray, to, mapped: Optional[dict[str, np.ndarray]] = None, lakes: Sequence = ()) -> list[tuple[str, float]]:
    """Let each side stream through to the river. Returns those that something stood in the way of: (name and river mile, its height). lakes: the reservoirs left out; the stream
    comes in over the dam of one, so that dam is not cut."""
    stream, out = LineString(river), []
    near = np.arange(-60.0, 61.0, 10.0)
    disk = np.column_stack([m.ravel() for m in np.meshgrid(near, near)])
    for f in inflows:
        t = max(f.streams, key=lambda x: x.get("drainage_area_sqmi") or 0.0)
        a = np.array(LineString(f.line).interpolate(0.5, normalized=True).coords[0])
        s = stream.project(Point(to.transform(*t["mouth"])))
        q = np.array(stream.interpolate(s).coords[0]) + disk
        z = gr.at(q)
        if np.isnan(z).all():
            continue
        a, b = _on_ground(gr, a), q[int(np.nanargmin(z))]
        a = next((k.foot for u, k in lakes if u is t and k.foot is not None), a)
        line = (mapped or {}).get(str(t.get("comid")))
        if line is not None:
            way = LineString(line)
            rest = np.array(substring(way, min(way.project(Point(a)) + 50.0, way.length - 1.0), way.length).coords)
            to_it = side_ways.way_down(gr, a, _on_ground(gr, rest[0])) if way.distance(Point(a)) > ras_cover.SEARCH_FT else a[None]  # the map begins the stream inside the mesh
            way = np.vstack([to_it, side_ways.bed_of(gr, rest if len(to_it) > 1 else np.vstack([a, rest])), b])
        else:
            way = side_ways.way_down(gr, a, b)
        wide = float(np.clip(2 * ras_cover.bankfull_width_ft(sum(x.get("drainage_area_sqmi") or 0.0 for x in f.streams)), 20.0, 200.0))
        h = side_ways.open_way(gr, way, wide)
        if h:
            out.append((f"{t.get('name') or 'an unnamed stream'} at river mile {s / FT_PER_MI:.1f}", h))
    return out


def _on_ground(gr: G.Ground, p: np.ndarray, reach: float = 40.0) -> np.ndarray:
    """The lowest ground right beside a point."""
    near = np.arange(-reach, reach + 1.0, 10.0)
    q = p + np.column_stack([m.ravel() for m in np.meshgrid(near, near)])
    z = gr.at(q)
    return p if np.isnan(z).all() else q[int(np.nanargmin(z))]


BIG_STREAM_SQMI = 5.0  # a road over a river that drains more than this has a real opening, on record or not


def openings(rc: Reach, mode: str = "bridges") -> list[tuple[dict, str]]:
    """The crossings whose bank is cut open, and why. "bridges": those with a real bridge. A culvert that debris can block stays a bank."""
    out = []
    for c in rc.crossings:
        if "at the dam" in (c.get("note") or "") or mode == "closed":
            continue
        area = rc.area_at(c["river_mile"])
        why = ("bridge" if "NBI bridge" in (c.get("note") or "") else "railroad" if c.get("kind", "").startswith("railroad") else
               "large stream" if area >= BIG_STREAM_SQMI else "all" if mode == "open" else "")
        if why:
            out.append((c, why))
    return out


def spill_level(gr: G.Ground, a: np.ndarray, b: np.ndarray, room: float = 500.0) -> float:
    """How high water has to stand to get from a to b by the lowest way over the ground around them."""
    from scipy.ndimage import label

    cell = lambda p: (int((gr.y1 - p[1]) / gr.step), int((p[0] - gr.x0) / gr.step))  # noqa: E731
    (ra, ca), (rb, cb) = cell(a), cell(b)
    n = int(room / gr.step)
    r0, c0 = max(min(ra, rb) - n, 0), max(min(ca, cb) - n, 0)
    z = np.where(np.isnan(w := gr.z[r0:max(ra, rb) + n + 1, c0:max(ca, cb) + n + 1]), np.inf, w)
    pa, pb = (ra - r0, ca - c0), (rb - r0, cb - c0)
    k = max(abs(ra - rb), abs(ca - cb)) + 1  # the straight way is one way
    straight = z[np.linspace(pa[0], pb[0], k).round().astype(int), np.linspace(pa[1], pb[1], k).round().astype(int)]
    lo, hi = float(max(z[pa], z[pb])), float(straight.max())
    while hi - lo > 0.5:
        m = (lo + hi) / 2
        g = label(z <= m, structure=np.ones((3, 3)))[0]
        lo, hi = (lo, m) if g[pa] == g[pb] else (m, hi)
    return hi


def _open_crossings(places: list[tuple[float, float]], gr: G.Ground, river: np.ndarray, width: float = 0.0) -> int:
    """Cut the bank at each place on the river, from the low ground above it to the low ground below it: a level-sided opening of the given
    width, or as wide as the stream on both sides of the bank (20 to 200 ft). Lidar shows the bank over a culvert, and often a bridge
    deck, as solid ground. A bank the lidar already has open is left alone."""
    sta, line = DS._stations(river), LineString(river)
    on = lambda e: np.array([np.interp(e, sta, river[:, 0]), np.interp(e, sta, river[:, 1])])  # noqa: E731
    G_ = np.arange(-60, 61, 5.0)
    disk = np.column_stack([m.ravel() for m in np.meshgrid(G_, G_)])
    across = np.arange(-120.0, 121.0, max(gr.step, 3.0))
    n = 0

    def stream_width(o: np.ndarray, z0: float, e: float) -> float:
        d = on(min(e + 60, sta[-1])) - on(max(e - 60, 0.0))
        side = np.array([-d[1], d[0]]) / max(np.hypot(*d), 1e-9)
        wet, mid = gr.at(o + across[:, None] * side) < z0 + 3.0, len(across) // 2
        r = int(np.argmin(np.r_[wet[mid:], False]))
        k = int(np.argmin(np.r_[wet[mid::-1], False]))
        return max(r + k - 1, 1) * float(across[1] - across[0])

    for at in places:
        s = line.project(Point(at))
        ends, widths = [], []
        for sign in (-1, 1):  # the nearest place where the stream is down at its own level again
            es = np.clip(s + sign * np.arange(40.0, 601.0, 20.0), 0.0, sta[-1])
            low = []
            for e in es:
                q = on(e) + disk
                z = gr.at(q)
                low.append((np.inf, None) if np.isnan(z).all() else (float(np.nanmin(z)), q[int(np.nanargmin(z))]))
            z = np.array([x for x, _ in low])
            if np.isinf(z).all():
                break
            level = z.min() + 1.5 if sign < 0 else max(ends[0][1], z.min())  # above the bank: near its lowest; below: under that
            k = int(np.argmax(z <= level))
            ends.append((low[k][1], float(z[k])))
            widths += [stream_width(low[j][1], low[j][0], float(es[j])) for j in range(k, len(es)) if low[j][0] < z[k] + 2.0]
        if len(ends) < 2 or np.hypot(*(ends[1][0] - ends[0][0])) < 2 * gr.step:
            continue
        (a, za), (b, zb) = ends
        if spill_level(gr, a, b) - max(za, zb) < 2.0:
            continue
        ab = b - a
        wide = (width or float(np.clip(np.median(widths), 20.0, 200.0))) / 2
        r0, r1 = (int((gr.y1 - y) / gr.step) for y in (max(a[1], b[1]) + wide, min(a[1], b[1]) - wide))
        c0, c1 = (int((x - gr.x0) / gr.step) for x in (min(a[0], b[0]) - wide, max(a[0], b[0]) + wide))
        r0, c0 = max(r0, 0), max(c0, 0)
        win = gr.z[r0:r1 + 1, c0:c1 + 1]
        Y, X = np.mgrid[r0:r0 + win.shape[0], c0:c0 + win.shape[1]]
        g = np.stack([gr.x0 + (X + 0.5) * gr.step, gr.y1 - (Y + 0.5) * gr.step], axis=-1)
        f = np.clip(((g - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
        far = np.hypot(*np.moveaxis(g - (a + f[..., None] * ab), -1, 0))
        cut = far <= max(wide, gr.step)
        win[cut] = np.fmin(win[cut], za + f[cut] * (zb - za))
        n += 1
    return n


def blocked(gr: G.Ground, river: np.ndarray, least: float = 6.0) -> list[tuple[float, float]]:
    """Banks still across the river: (miles below the dam, how deep water has to stand behind one before it finds a way past, ft)."""
    sta = DS._stations(river)
    es = np.arange(0.0, sta[-1], 20.0)
    on = lambda e: np.column_stack([np.interp(e, sta, river[:, 0]), np.interp(e, sta, river[:, 1])])  # noqa: E731
    d = on(es + 60.0) - on(es - 60.0)
    side = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    q = on(es)[:, None] + np.arange(-100.0, 101.0, 10.0)[None, :, None] * side[:, None]  # the lowest ground across the river, every 20 ft
    z = gr.at(q.reshape(-1, 2)).reshape(len(es), -1)
    z = np.where(np.isnan(z), np.inf, z)
    low = q[np.arange(len(es)), z.argmin(axis=1)]
    z = z.min(axis=1)
    use = np.isfinite(z)
    es, z, low = es[use], z[use], low[use]
    out: list[tuple[float, float]] = []
    i, j = 1, 0  # j: the last place at stream level
    while i < len(z):
        if z[i] - z[j] < least:
            j = i if z[i] <= z[j] + 1.0 else j
            i += 1
            continue
        past = np.flatnonzero((z[i:] <= z[j] + 1.0) & (es[i:] <= es[i] + 3000.0))
        if not len(past):  # the map's river line leaves the stream here; start again from the ground there
            j = i
            i += 1
            continue
        k = i + int(past[0])
        deep = spill_level(gr, low[j], low[k]) - z[j]
        if deep >= least:
            out.append((round(float(es[i] / FT_PER_MI), 2), round(float(deep), 1)))
        i, j = k + 1, k
    return out


def outline(b: Built, lonlat: bool = True) -> dict:
    """The model's parts as map shapes (for the page and for checks)."""
    from pyproj import Transformer

    back = Transformer.from_crs(b.epsg, 4326, always_xy=True)
    f = (lambda a: [[round(float(x), 6), round(float(y), 6)] for x, y in np.column_stack(back.transform(*np.asarray(a).T))]) if lonlat else (
        lambda a: np.asarray(a).tolist())
    sc = b.scene
    one = not isinstance(sc, Scene)
    feats = [("Ground the cross sections cover" if one else "2D flow area", "Polygon", [f(np.vstack([sc.perimeter, sc.perimeter[:1]]))]),
             ("Reservoir", "Polygon", [f(np.vstack([sc.pool_polygon, sc.pool_polygon[:1]]))]),
             ("Dam", "LineString", f(sc.dam_line)), ("Downstream end", "LineString", f(sc.outlet_line)),
             ("River", "LineString", f(b.river))]
    if b.cover is not None:
        feats.append(("Stream channel in the lidar", "LineString", f(b.cover.line)))
    if one:
        feats += [(f"Cross section at river mile {x.s / FT_PER_MI:.2f}", "LineString", f(x.line)) for x in sc.valley]
    feats += [(" and ".join(t["name"] for t in i.streams), "LineString", f(i.line)) for i in sc.inflows]
    return {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"name": n}, "geometry": {"type": t, "coordinates": c}}
                                                      for n, t, c in feats]}
