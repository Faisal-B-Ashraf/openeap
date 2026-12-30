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
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring

from .. import net
from ..plain import read_kept, whole, write_text
from ..research import downstream as DS
from ..research import gaps, overland
from ..research.terrain import flow_direction
from ..states import beyond
from . import dam_line, large_river, own_ground, ras_cover, ras_mesh, river_end, road_files, shore, side_ways, survey
from . import ground as G
from .dam_line import Axis, find_axis
from .hms_model import HecError
from .openings import Bank, along
from .ras_files import OUTLET, Inflow, Outflow, Scene, no_twins

FT_PER_MI = 5280.0
SQFT_PER_ACRE = 43_560.0
MAY_MISS = 0.01  # of the design storm's water can have come before the runs begin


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
    over: list[dict] = field(default_factory=list)  # where the flood runs over land because the stream on the map has ended
    roads_known: bool = True  # False when their look-up failed: then an empty list of crossings says nothing

    @classmethod
    def of(cls, run) -> "Reach":
        if "ras_reach" in run.cache:
            return run.cache["ras_reach"]
        ev = run.evidence()
        line = ev.first("watershed.downstream_flowline") if ev is not None else None
        flood = ev.first("downstream.screening_flood") if ev is not None else None
        if not line or len(line) < 2 or not flood or len(flood.get("sections") or []) < 2:
            lost = (gaps.why(ev, "watershed.downstream_flowline") or gaps.why(ev, "downstream.screening_flood")).rstrip(".")
            raise HecError(beyond(run.project.dam.state) or "The HEC-RAS model needs the river below the dam and the lidar sections across it"
                           + (f", and their look-up failed: {lost}. {gaps.AGAIN}" if lost else ". Run the research step first (Look up the dam, or `openeap research`)."))
        at = None
        for f in ev.get("dam.crest_elev_navd88_ft"):
            m = re.search(r"at (-?\d+\.\d+), (-?\d+\.\d+)", f.note or "")
            if m:
                at = (float(m.group(2)), float(m.group(1)))
        r = cls(run, line, flood, list(ev.first("downstream.side_streams") or []), list(ev.first("downstream.road_crossings") or []), at,
                over=overland.far((ev.first("downstream.overland") or {}).get("stretches")), roads_known=bool(ev.get("downstream.road_crossings")))
        run.cache["ras_reach"] = r
        return r

    @staticmethod
    def within(rows: list[dict], miles: float) -> list[dict]:
        """The side streams or road crossings that the river passes before a model of this length ends. Their place on the map does not tell: further down the
        river may bend back towards the model."""
        return [t for t in rows if t.get("river_mile") is None or float(t["river_mile"]) <= miles + 0.1]

    def joining(self, miles: float, storm: bool = True) -> list[dict]:
        """The side streams that bring water to a model of this length, in the design flood or (storm=False) on a day without one."""
        wet = {str(r.get("comid")) for r in self.run.record.get("side_streams") or [] if r.get("peak_cfs")} if storm else set()
        return [t for t in self.within(self.side_streams, miles) if large_river.own_flow(t) > 0 or str(t.get("comid")) in wet]

    def full_rivers(self, miles: float) -> list[str]:
        """A note on the rivers whose own flow stays out of a model of this length."""
        rows = [t for t in self.within(self.side_streams, miles) if t.get("receiving_river") and (t.get("mean_flow_cfs") or 0.0) >= 100.0]
        return [f"The stream runs into {large_river.the(t.get('name'))} at river mile {t['river_mile']:.1f}. The model does not add that river's own flow (about {t['mean_flow_cfs']:,.0f} cfs on average): the lidar "
                "shows the river's water and not its bed, so its usual water is part of the ground here, and depths on it count from its usual level." for t in rows]

    def road_beyond(self, miles: float) -> list[str]:
        """A note on a road that crosses so little below the end of a model that its bank, if it holds, backs the flood up into the model. At a dam in Kentucky the water at the lower end stood 12 ft
        too low without it."""
        from .roads import plain_name

        if any(x is not None and x.ends(miles) for x in (self.large_river, self.river_end)) or miles > self.length_mi - 0.1:
            return []
        at, road = min(((float(c["river_mile"]), c) for c in self.crossings if c.get("river_mile") is not None and float(c["river_mile"]) > miles + 0.1), key=lambda q: q[0], default=(math.inf, {}))
        if (at - miles) * FT_PER_MI * self.slope_at(miles) > BANK_FT:
            return []
        return [f"{plain_name(road.get('name') or '', 'rail' in str(road.get('kind')).lower())} crosses the river {at - miles:.1f} miles below the end of this model. If its bank holds the flood back, the water at the lower "
                "end of the model stands higher than the model shows. Model the river to below that road to see it."]

    @cached_property
    def large_river(self) -> Optional[large_river.LargeRiver]:
        return large_river.find(self.sections, self.side_streams)

    @cached_property
    def river_end(self) -> Optional[river_end.RiverEnd]:
        return river_end.of(self.run)

    def over_land(self, miles: float) -> list[tuple[float, float]]:
        """From where to where, in river miles, a model of this length runs over land because the stream on the map has ended."""
        return [(x["from_mile"], min(x["to_mile"], miles)) for x in self.over if x["from_mile"] < miles - overland.GAP_MI]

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

    @property
    def last(self) -> bool:
        """Whether there is no river below the last section: it ends there, or the mapped stream runs into a hill."""
        return bool(self.flood.get("hill")) or self.river_end is not None and self.river_end.ends(self.length_mi)

    @property
    def no_further(self) -> str:
        """Why a model can't go down the river beyond the last section, and what helps."""
        end = self.river_end
        if end is not None and end.ends(self.length_mi):
            return f"The river {end.says} there"
        if self.flood.get("hill"):
            return "There the stream on the map runs into a hill"
        return f"OpenEAP has looked no further down the river yet. To model more of it, let it do that first, {gaps.further(self.length_mi)}"

    def closed_by_hill(self, miles: float) -> bool:
        """Whether a model of this length reaches the place where the mapped stream runs into a hill: there the valley is closed, and the flood stands in it like in a lake."""
        return bool(self.flood.get("hill")) and miles >= self.length_mi - 0.05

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

    def upto(self, miles: float) -> list[dict]:
        """The sections of the screening flood that a model of this length has. Where the length ends between two of them, up to a mile and a half apart, one more stands there."""
        own = [x for x in self.sections if x["river_mile"] <= miles + 0.05] if miles >= self.sections[1]["river_mile"] else self.sections[:2]
        after = self.sections[len(own):]
        return [*own, self._between(own[-1], after[0], miles)] if after and miles > own[-1]["river_mile"] + 0.05 else own

    def _between(self, a: dict, b: dict, mile: float) -> dict:
        """A section between two of the screening flood's, with the flood as wide and as deep as in between."""
        d = self.run.project.dam
        fr = DS.Frame(d.longitude, d.latitude)
        lxy = fr.xy(self.line)
        sta = DS._stations(lxy)
        part = (mile - a["river_mile"]) / (b["river_mile"] - a["river_mile"])
        x = {**a, **{k: a[k] + part * (b[k] - a[k]) for k in a if k in b and all(isinstance(q[k], (int, float)) and not isinstance(q[k], bool) for q in (a, b))}}
        at, along = DS._point_at(lxy, sta, float(DS.project(fr.xy([(d.longitude, d.latitude)]), lxy, sta)[0][0]) + x["station_ft"], DS.VALLEY_HALF_FT)
        left = np.array([-along[1], along[0]])
        ends = fr.lonlat([at + x["left_ft"] * left, at - x["right_ft"] * left])
        return {**x, "river_mile": round(mile, 2), "left_edge": ends[0].tolist(), "right_edge": ends[1].tolist()}

    def area_to(self, miles: float) -> float:
        """Square feet of the screening corridor down to the end of a model of this length. Further down the stream may run into a river whose plain is ten times as wide, and that says nothing about the valley above."""
        at, wide = np.array([(x["river_mile"], x["left_ft"] + x["right_ft"]) for x in self.sections], float).T
        end = min(miles, self.length_mi)
        m = np.r_[0.0, at[(at > 0) & (at < end)], end]
        area = lambda x, w: float(((w[1:] + w[:-1]) / 2 * np.diff(x)).sum())  # noqa: E731
        whole = area(np.r_[0.0, at], np.r_[wide[0], wide])
        return self.corridor_area_sqft * (area(m, np.interp(m, at, wide)) / whole if whole > 0 else end / self.length_mi) * miles / max(end, 0.01)

    def width_to(self, miles: float) -> float:
        """The mean width of the screening flood down to there, ft."""
        return self.area_to(miles) / max(miles * FT_PER_MI, 1.0)

    def box_to(self, miles: float) -> float:
        """Square feet of the box around the valley down to there."""
        if miles >= self.length_mi - 0.05:
            x0, y0, x1, y1 = self.corridor.bounds
        else:
            d = self.run.project.dam
            q = DS.Frame(d.longitude, d.latitude).xy([x[k] for x in self.upto(miles) for k in ("left_edge", "right_edge")])
            (x0, y0), (x1, y1) = q.min(axis=0), q.max(axis=0)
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

    def flood_start_hr(self, miles: Optional[float] = None, calm: Optional[float] = None) -> float:
        """Hours into the storm when the design flood's runs begin: before more than a hundredth of the water has come that the storm brings to a model of this length, over the dam and from the side streams.
        The ponds above closed roads fill with that water. At Lake Needwood the side streams had brought 7,900 acre-feet of 60,000 before the dam let any through.
        calm: also before the dam lets more through than this. A river in 1D settles at the first flow as if it had run like that for ever: below a dam in New Hampshire (NH00354) 8,420 acre-feet stood behind the closed
        roads at 109 cfs, when the storm had brought less than 90, and 120 stand there at the everyday 5 cfs."""
        rr = self.run.cache.get("sdf_routing")
        if rr is None:
            return 0.0
        t, q, side = np.asarray(rr.t_hr, float), np.array(rr.outflow, float), self.run.cache.get("side_streams") or {}
        floods = side.get("hydrographs") or {}
        for x in self.within(side.get("rows") or [], self.length_mi if miles is None else miles):
            if (h := floods.get(x.get("label"))) is not None:
                q += np.interp(t, np.arange(len(h)) * side["dt_hr"], h, left=0.0, right=0.0)
        came = np.r_[0.0, np.cumsum((q[1:] + q[:-1]) / 2 * np.diff(t))]
        if not came[-1] > 0:
            return 0.0
        last = int(np.searchsorted(came, MAY_MISS * came[-1], "right")) - 1
        if calm is not None and (more := np.asarray(rr.outflow, float) > max(calm, 1.05 * float(rr.outflow[0]))).any():
            last = min(last, int(more.argmax()) - 1)
        return float(math.floor(t[max(last, 0)]))

    def storm_peak_hr(self, miles: float) -> float:
        """Hours into the storm when the river is highest at the lower end of a model this long: what the dam lets go and the floods of the side streams, each later by the time the water takes from
        there. 0 before the storm is worked out."""
        rr, side = self.run.cache.get("sdf_routing"), self.run.cache.get("side_streams") or {}
        floods = side.get("hydrographs") or {}
        if rr is None or not floods:
            return 0.0
        down, t = self.travel_hr(miles), np.asarray(rr.t_hr, float)
        there = np.interp(t - down, t, rr.outflow, left=0.0)
        for x in self.within(side["rows"], miles):
            q = floods.get(x.get("label"))
            if q is not None:
                there += np.interp(t - down + self.travel_hr(float(x["river_mile"])), np.arange(len(q)) * side["dt_hr"], q, left=0.0, right=0.0)
        return float(t[int(there.argmax())])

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
        rivers = self.storm_peak_hr(miles) - start + 0.5 * self.travel_hr(miles) + 1.0 if sid != "sunny_day" else 0.0  # a large side stream can peak hours after the dam
        return float(max(math.ceil(wait + form + run_down + 2.0), math.ceil(rivers), 3))

    def area_at(self, mile: float) -> float:
        """Square miles draining to the river at a distance below the dam. Where the dam's stream runs into a larger river, that river's too: from there on it is the one in the valley, and the channel has its width."""
        return float(self.run.project.dam.drainage_area_sqmi or 0.0) + sum(float(t.get("drainage_area_sqmi") or 0) for t in self.side_streams if t["river_mile"] <= mile)

    @cached_property
    def cover_classes(self) -> tuple[Optional[list], str]:
        """(land cover class at points over the corridor, or None; why not). Kept on disk once looked up."""
        from ..research import landcover
        from ..research.sources import Http

        key = hashlib.sha256(json.dumps([self.length_mi, self.line[0], self.line[-1]]).encode()).hexdigest()[:12]
        store = folder(self.run) / "land_cover.json"
        failed = ""
        try:
            old = json.loads(store.read_text(encoding="utf-8"))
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
                write_text(store, json.dumps({"key": key, "source": self.cover_source, "classes": classes}))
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
    banks: list[Bank] = field(default_factory=list)  # road and railroad banks with an opening, to check the flow through it
    ways: list = field(default_factory=list)  # what stands at each road: roads.Way
    secs: list = field(default_factory=list)  # the screening's sections, with their distances down `river`
    foot_ft: float = math.nan  # the lowest ground or water the lidar shows at the foot of the dam, before the model cuts anything
    sunny: Optional["Built"] = None  # the finer mesh along the river for the sunny-day flood, where it has one of its own
    site: Optional["Site"] = None
    sea: Polygon = Polygon()  # open water that the 2D mesh reaches into along its shore
    tide: Optional[float] = None  # the level at which it stands without any flood or storm surge; None: the model ends on the river
    crests: list = field(default_factory=list)  # 1D: (roads.Way, its crest, the number of its point at the stream) of every road of the list, also those that this model has no room for
    channel: Optional[np.ndarray] = None  # 1D: the stream's line in the lidar

    def of(self, sid: str) -> "Built":
        """The geometry a run uses."""
        return self.sunny if sid == "sunny_day" and self.sunny is not None else self


@dataclass
class Cover:
    """Class numbers on a grid (row 0 is the north edge), and the name and Manning's n of each class."""
    codes: np.ndarray
    x0: float
    y1: float
    step: float
    table: list[tuple[int, str, float]]
    line: np.ndarray  # the middle of the stream channel in the lidar


LEAD_FT = 500.0  # the valley reaches this far beside the part of the river that the stream map does not have
BANK_FT = 15.0  # three of four road banks below 21 real dams are lower, from the riverbed to the lowest place on top
ROOM_FT = 2500.0  # the terrain, and the mesh of the first look, reach this much further past the screening flood
LOOK_CELLS = 10_000  # most cells of the first look
ROOM_CELLS = {False: (2.0, 3.0), True: (2.0, 1.5)}  # the bank of a road gets cell faces of its own this many cells below the foot of the dam and above the lower end; True: in the first look
SLOT_FT = 30.0  # how wide the slot is that goes down to the bottom of the breach along the foot of the dam. HEC-RAS cannot breach below the lowest ground in the cells there
STRIP_CELLS = 1.5  # and so many for the water that goes over the ends of the dam: the first row, with the sides between its cells
BANK_TOP_FT, BANK_SLOPE = 30.0, 2.5  # the top of a road and the feet across for each foot down its side: where its bank begins
POND_FT = 5.0  # the water behind a blocked road that the flood runs over stands no higher above it than this
HILL_FT = 10.0  # ground up to this much higher than the top of the dam is cut there. Past higher ground nothing goes over
DOWN_SLOPE = 0.02  # how fast that strip falls towards the river
RUNS_OFF = 4.2  # 1.49 / n * sqrt(slope) of it, with n = 0.05: what a foot of its width carries at a depth of 1 ft
FAR_FT = 5000.0  # water that stands at the edge of the first look's mesh is followed this much further
RUNS_ON_FT = 1500.0  # and water that runs off over the edge of the final mesh this much
RISES_FT = 1.0  # so much higher than in the run before the flood may stand at the edge of a wider mesh
PAST_FT = ((600.0, 800.0, 1000.0), (1600.0, 2000.0, 2400.0))  # so far past the lower end the ground is compared with the ground at it
UPHILL_FT = 2.0  # where the lowest ground there is this much higher, the way goes up a hillside or a neighbor valley and no water leaves


@dataclass
class Highest:
    """The highest water of a run in each of its cells, and the roads with cell faces along their tops in it: where a flood drowns a road, or the opening of one (road_ground.covered)."""
    xy: np.ndarray  # the centers of the cells
    level: np.ndarray  # -inf where a cell stays dry
    cell_ft: float
    roads: frozenset[str]  # their keys
    near: Optional[np.ndarray] = None  # the numbers of the cells beside the roads, in rising order
    hours: Optional[np.ndarray] = None  # and their water at every output, time by cell

    @classmethod
    def of(cls, r, b: "Built") -> "Highest":
        k = np.arange(len(r.top))[r.mesh.real]
        xy, dry = r.mesh.centers[k], r.mesh.low[k] + 0.1
        roads = shapely.union_all([LineString(q.line) for q in b.scene.links])
        near = np.flatnonzero(shapely.distance(shapely.points(xy), roads) < 3 * b.scene.cell_ft)
        wet = r.wse[:, k[near]]
        return cls(xy, np.where(r.top[k] > dry, r.top[k], -np.inf).astype(float), b.scene.cell_ft, frozenset(w.road.key for w in b.ways), near, np.where(wet > dry[near], wet, -np.inf).astype(float))

    def at(self, xy: np.ndarray) -> np.ndarray:
        """The highest water in the cell nearest to each place."""
        from scipy.spatial import cKDTree

        return self.level[cKDTree(self.xy).query(xy)[1]]

    def across(self, above: np.ndarray, below: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The highest water in the cells at some places above a road, and what stands in those below it at that hour. Below, the flood is often highest later: when the valley has filled, and less
        water runs over the road."""
        from scipy.spatial import cKDTree

        tree = cKDTree(self.xy)
        a, c = (tree.query(p)[1] for p in (above, below))
        if self.near is None or not np.isin(np.r_[a, c], self.near).all():
            return self.level[a], self.level[c]
        up, down = (self.hours[:, np.searchsorted(self.near, i)] for i in (a, c))
        at = up.argmax(axis=0), np.arange(len(a))
        return self.level[a], np.where(np.isfinite(up[at]), self.level[a] - np.where(np.isfinite(up[at]), up[at], 0.0) + down[at], self.level[c])


@dataclass
class FirstLook:
    """What a quick run on a wide mesh of large cells shows of the largest flood; or the run on the final mesh, where the flood stood against its edge."""
    wet: Polygon  # the ground it covers
    mesh: Polygon = Polygon()  # with the ground on the reservoir's side of the dam
    edge: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # where its water stands against the end of that mesh
    level: np.ndarray = field(default_factory=lambda: np.zeros(0))  # and how high
    cell_ft: float = 0.0
    low: Polygon = Polygon()  # the ground beside it that a slightly higher flood would cover: in small cells the water stands about a foot higher than in these
    bed: Optional[np.ndarray] = None  # only from the final mesh: the lowest ground in the cells at its edge
    high: Optional[Highest] = None
    had: Polygon = Polygon()  # what lies past the first terrain and was downloaded for the mesh that this ran on. Its flood may stand there

    @property
    def beyond(self) -> Polygon:
        """The ground to have beside the first terrain: where the water at the edge may run on to, and what an earlier look asked for."""
        return shapely.union(shapely.unary_union(shapely.points(self.edge)).buffer(FAR_FT) if len(self.edge) else Polygon(), self.had)

    def on(self, gr: G.Ground) -> Polygon:
        """The ground it covers, with what the water at the edge would run onto, mostly up side valleys. After a run on the final mesh the water has shown where it goes: it stands level up a side
        valley, but where the ground falls away it runs off, and there the model ends sooner (_ways_out)."""
        from .ras_read import low_ground

        def lower(far: float, k=slice(None), floor=None) -> Polygon:
            return low_ground(self.edge[k], self.level[k], self.mesh, gr, self.cell_ft, far, 30.0, None if floor is None else floor[k]) or Polygon()

        if not len(self.edge):
            return self.wet
        if self.bed is None:
            return self.wet.union(lower(FAR_FT))
        near = lower(RUNS_ON_FT)
        falls = near.difference(lower(RUNS_ON_FT, floor=self.bed - 1.0))  # deeper than where the water stood
        still = shapely.distance(shapely.points(self.edge), falls) > RUNS_ON_FT if falls.area > 4 * self.cell_ft**2 else np.ones(len(self.edge), bool)
        return shapely.unary_union([self.wet, near, *([lower(FAR_FT, still, self.bed - 1.0)] if still.any() else [])])


@dataclass
class Way:
    """The river and the valley below the dam in the model's feet, down to the last section of the modeled length."""
    river: np.ndarray
    secs: list[dict]
    valley: Polygon  # the screening flood and the room beside it
    known: Polygon  # that and ROOM_FT more: the ground to download
    past: Polygon  # beyond the downstream end of the model; empty where that is the shore of open water
    whole: tuple = ()  # valley and known before that was taken off
    floods: tuple = ()  # the screening flood itself, above the end and in the next mile beyond it
    sea: Polygon = Polygon()  # the open water that the river runs into, where its level is given: a 2D mesh ends at its shore


def projection(epsg: int):
    """From longitude and latitude to the model's map projection."""
    from pyproj import Transformer

    try:
        return Transformer.from_crs(4326, epsg, always_xy=True)
    except Exception as e:  # noqa: BLE001
        raise HecError(f"EPSG {epsg} is not a map projection this program knows ({e}).") from None


def datum_of(v: dict) -> float:
    if v["datum_offset_ft"] is None:
        raise HecError("One value is missing on the HEC-RAS list: NAVD88 minus project elevations. The ground comes from the lidar, which has its elevations in NAVD88, the national height system. The lidar does not show the top of this dam, "
                       "so OpenEAP can't work out how far the project's elevations are from that. Enter how many feet have to be added to them to get NAVD88. It is 0 where they are in NAVD88 already. Where the project has the "
                       "streambed at 0 ft, it is the streambed's elevation on a topographic map.")
    return float(v["datum_offset_ft"])


LEAST_WATER_FT = 0.5  # over the lowest ground at the lower end, where a level that stays is to be above it
BEACH_FT = 1000.0  # so far past the last cross section the land down to the shore belongs to the valley
OPEN_WATER_FT = 3.0  # at least so deep is the water that a flood runs into at the lower end


def outlet_level(v: dict, low: float, notes: list[str]) -> Optional[float]:
    """The water level that stays at the lower end of the model, NAVD88, or None where the river's slope sets it. low: the lowest ground there."""
    if v.get("outlet") != "level":
        return None
    level = float(v["outlet_level_ft"])
    if not math.isfinite(low) or level >= low + LEAST_WATER_FT:
        return level
    if level < low - 10.0:
        raise HecError(f"The water level at the downstream end is {level:g} ft on the HEC-RAS list, but the riverbed there lies at {low:.1f} ft NAVD88. Enter the level in feet NAVD88, or let the "
                       "river's slope set it.")
    notes.append(f"The lidar shows the water at the lower end of the model at {low:.1f} ft NAVD88, and the level on the list is {level:g} ft. The model holds {low + LEAST_WATER_FT:.1f} ft there.")
    return round(low + LEAST_WATER_FT, 2)


def valley_of(run, rc: Reach, v: dict, to) -> Way:
    from shapely.geometry import shape

    d = run.project.dam
    fr = DS.Frame(d.longitude, d.latitude)
    here = lambda a: np.column_stack(to.transform(*fr.lonlat(a).T))  # noqa: E731
    lxy = fr.xy(rc.line)
    sta = DS._stations(lxy)
    s0 = float(DS.project(fr.xy([(d.longitude, d.latitude)]), lxy, sta)[0][0])
    secs = rc.upto(float(v["length_mi"]))
    if rc.closed_by_hill(secs[-1]["river_mile"]):  # the model goes on up the hill, so that water leaves it only over the top
        secs = [*secs, rc.flood["hill"]["top"]]
    margin = float(v["margin_ft"])
    room = max(margin, 500.0, 0.25 * rc.width_to(float(v["length_mi"]))) + ROOM_FT  # the same for 1D and 2D: one download
    s_end = s0 + secs[-1]["station_ft"]
    ss = np.unique(np.concatenate([np.arange(s0, s_end, 100.0), [s_end]]))
    river = here(np.column_stack([np.interp(ss, sta, lxy[:, 0]), np.interp(ss, sta, lxy[:, 1])]))
    on = np.interp([s0 + x["station_ft"] for x in secs], ss, DS._stations(river))  # straight from point to point the river is a little shorter than on the map
    valley, known = (shapely.transform(shape(DS._corridor(lxy, sta, s0, secs, fr, m)), lambda a: np.column_stack(to.transform(*a.T)))
                     for m in (margin, room))
    # the model ends on the last section: no ground past that line, however wide the room
    mid, u, dn, half = _end(river, secs, to)
    far_, deep = half + room + 1000.0, room + 1000.0
    past = Polygon([mid + far_ * u, mid - far_ * u, mid - far_ * u + deep * dn, mid + far_ * u + deep * dn])
    further = secs[-1:] + [x for x in rc.sections if 0 < x["station_ft"] - secs[-1]["station_ft"] <= FT_PER_MI]
    ends = lambda x: [to.transform(*x["left_edge"]), to.transform(*x["right_edge"])]  # noqa: E731
    floods = tuple(shapely.unary_union([shapely.convex_hull(shapely.MultiPoint(ends(p) + ends(q))) for p, q in zip(part, part[1:])]) for part in (secs, further))
    own = [{**x, "station_ft": float(q)} for x, q in zip(secs, on)]
    return Way(river, own, *(_piece_with(g.difference(past), river) for g in (valley, known)), past, (valley, known), floods)


def _own_end(gr: G.Ground, way: Way, to) -> Way:
    """The lower end again, now that the ground is known. Beyond the ridge beside it another valley can lie whose stream joins the river above the end. The flood backs up into that one, so
    it belongs to the model, and the line across the end stops on the ridge."""
    mid, u, dn, half = _end(way.river, way.secs, to)
    c = np.array(way.past.exterior.coords)
    far_, deep = float(np.hypot(*(c[0] - mid))), float(np.hypot(*(c[3] - c[0])))
    if any(g.is_empty for g in way.floods):  # nothing known beyond the end
        return way
    s = DS._stations(way.river)
    x0, y0, x1, y1 = LineString(np.vstack([way.river[s > s[-1] - 2.0 * FT_PER_MI], c])).buffer(500.0).bounds
    drains = _drains(gr, (x0, y0, x1, y1), max(gr.step, math.sqrt((x1 - x0) * (y1 - y0) / 1e5)), *way.floods)
    stands = float(way.secs[-1]["wse_ft"]) + 3.0
    ends = []
    for side in (1, -1):
        out = np.arange(half, far_, 20.0)
        p = mid + side * out[:, None] * u
        z = gr.at(p)
        gone = np.isnan(z)
        z = z[:int(np.argmax(gone))] if gone.any() else z
        ridge = np.maximum.accumulate(z) if len(z) else z
        beyond = np.flatnonzero((ridge > stands) & (ridge - z > 8.0) & (drains(p[:len(z)]) == 1))
        ends.append(side * float(out[int(np.argmax(z[:beyond[0]]))] if len(beyond) else far_))
    if ends == [far_, -far_]:
        return way
    past = Polygon([mid + ends[0] * u, mid + ends[1] * u, mid + ends[1] * u + deep * dn, mid + ends[0] * u + deep * dn])
    return replace(way, valley=_piece_with(way.whole[0].difference(past), way.river), known=_piece_with(way.whole[1].difference(past), way.river), past=past)


def _drains(gr: G.Ground, box, step: float, *floods) -> Callable[[np.ndarray], np.ndarray]:
    """Which of these floods comes first to a place when the water rises: 1, 2, ... in the order given, 0 where there is no ground."""
    import heapq

    x = np.arange(box[0] + step / 2, box[2], step)
    y = np.arange(box[1] + step / 2, box[3], step)
    X, Y = np.meshgrid(x, y)
    z = gr.at(np.column_stack((X.ravel(), Y.ravel()))).reshape(X.shape)
    of = np.where(np.isnan(z), -1, 0)
    cell = lambda p: (np.floor((p[:, 1] - box[1]) / step).astype(int), np.floor((p[:, 0] - box[0]) / step).astype(int))  # noqa: E731
    heap = []
    for k, g in enumerate(floods, 1):
        new = (of == 0) & shapely.contains_xy(g, X, Y)
        of[new] = k
        heap += [(float(z[i, j]), int(i), int(j)) for i, j in zip(*np.nonzero(new))]
    heapq.heapify(heap)
    while heap:
        h, i, j = heapq.heappop(heap)
        for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
            if 0 <= a < len(y) and 0 <= b < len(x) and of[a, b] == 0:
                of[a, b] = of[i, j]
                heapq.heappush(heap, (max(h, float(z[a, b])), a, b))

    def at(p: np.ndarray) -> np.ndarray:
        r, c = cell(np.asarray(p, float).reshape(-1, 2))
        ok = (r >= 0) & (r < len(y)) & (c >= 0) & (c < len(x))
        out = np.zeros(len(r), int)
        out[ok] = np.maximum(of[r[ok], c[ok]], 0)
        return out

    return at


def dam_in_ground(run, rc: Reach, way: Way, to, epsg: int, off: float, toe: float, v: dict, http, say, notes: list[str], beyond: Polygon = Polygon(),
                  computed: bool = False) -> tuple[G.Ground, Axis, float, Way]:
    """The terrain of the valley and the dam, the dam's line in it, where along that line the river leaves the dam, and the river from there. beyond, computed: see _further_ground."""
    d = run.project.dam
    at = np.array(to.transform(*rc.dam_lonlat))
    ahead = np.array(to.transform(*_ahead(rc.line, *rc.dam_lonlat)))
    down = (ahead - at) / np.hypot(*(ahead - at))
    L, crest = float(d.crest_length_ft), d.crest + off
    c = np.array(way.past.exterior.coords)
    beside = Polygon([c[0], c[1], *(p + min(ROOM_FT / np.hypot(*(q - p)), 1.0) * (q - p) for p, q in ((c[1], c[2]), (c[0], c[3])))])  # a neighbor valley can go on past the lower end
    area = shapely.unary_union([way.known, Point(at).buffer(L / 2 + toe + 400.0), beside])
    gr = _further_ground(run, area, beyond, epsg, v, http, say, notes, computed) or _ground(run, area, epsg, v, http, say)
    if gr.said:
        notes.append(gr.said)
    way = _own_end(gr, way, to)
    if told := survey.into(run, gr, way.river, v, to):
        notes.append(told + survey.beside(run, v))
    ax = find_axis(gr, at, down, crest, L, float(d.height_ft), _seen_line(run, to))
    if ax.by == "crest":
        notes.append(f"The dam's line follows the crest in the lidar ({ax.fit * 100:.0f}% of its length is within 2 ft of {crest:.1f} ft NAVD88).")
    elif ax.by == "edge":
        notes.append("The dam's line follows the edge where the level ground or water behind the dam ends and the ground falls away. The crest itself does not show in this terrain.")
    elif ax.by == "seen":
        notes.append("The dam's line is the crest that the research found in the lidar.")
    else:
        notes.append(_no_crest(run))
    _own_streams(rc, ax, L, _mapped_streams(rc, to, http, say) if rc.side_streams else {}, notes)
    go = dam_line.start(gr, way.river, ax, L, toe)
    below = float((way.river[0] - ax.at) @ ax.down)
    begins = f"The line of the stream on the map begins {below:,.0f} ft below the dam. " if below > dam_line.BEGINS_FT else ""
    if go.new[1] and go.old[1]:
        notes.append((begins or f"The stream map crosses the dam {go.away:,.0f} ft from the deepest place at its foot. ") + "The breach stands at the deepest place at its foot, and the river's line follows the lowest "
                     f"ground from there to the mapped stream, {go.new[1]:,.0f} ft down the valley. Check both on the map.")
    elif below > dam_line.NEAR_FT:
        notes.append(begins + "The river's line goes straight up from there to the breach. Check both on the map.")
    if go.river is not way.river:
        room = LineString(go.river[:int(np.searchsorted(DS._stations(go.river), go.new[1])) + 1]).buffer(max(float(v["margin_ft"]), LEAD_FT)).difference(way.past) if go.new[1] else Polygon()
        secs = [{**x, "station_ft": go.station(float(x["station_ft"]))} for x in way.secs]
        way = replace(way, river=go.river, secs=[x for x, y in zip(secs, [*secs[1:], None]) if y is None or y["station_ft"] > 0.0], valley=way.valley.union(room), known=way.known.union(room))
    return gr, ax, go.offset, way


def _no_crest(run) -> str:
    """What to say where the terrain shows no crest at the dam's place."""
    from ..research import place

    d, seen = run.project.dam, place.known(run.evidence())
    if not (seen and seen.get("clear")):
        return "The lidar does not show the crest as one straight line, so the dam is drawn square to the river. Check its place on the map."
    far = place.off_line_ft(seen, d.longitude, d.latitude)
    return (f"The lidar shows no crest at the dam's place, but one of its length {far:,.0f} ft away. In this model that one stands across the valley as a bank of its own and holds the flood back. "
            + ("You decided that the dam is at the point given." if d.place == "given" else "Settle first which place is the dam, in step 1, and then run HEC-RAS again."))


def _seen_line(run, to) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Middle and direction downstream, on the map projection, of the crest that the research found in the lidar at the project's place."""
    from ..research import place

    d = run.project.dam
    seen = place.line_at(run.evidence(), d.longitude, d.latitude)
    if not seen:
        return None
    a, b = (np.array(to.transform(*seen[k])) for k in ("left", "right"))
    left = (a - b) / np.hypot(*(a - b))
    return (a + b) / 2, np.array([left[1], -left[0]])


def _own_streams(rc: Reach, ax: Axis, L: float, mapped: dict[str, np.ndarray], notes: list[str]) -> None:
    """Take the streams out of the side streams that the stream map leads through the dam itself. Where two branches meet right below the dam, the river's line can begin on the small
    one, and the dam's own stream then looks like one that joins below it. Its water is already in the flood that comes through the dam."""
    dam = LineString([ax.at + (ax.middle + L / 2) * ax.left, ax.at + (ax.middle - L / 2) * ax.left])

    def through(t: dict) -> bool:
        way = mapped.get(str(t.get("comid")))
        if way is None or not ax.by:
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


@dataclass
class Site:
    """What stays the same whatever mesh lies on it: the ground, the river, the dam and the roads."""
    rc: Reach
    v: dict
    to: Callable
    off: float
    gr: G.Ground
    ax: Axis
    ro: float  # where the river leaves the dam, feet along its line from the axis's own point
    way: Way
    ways: list  # what stands at each road
    crests: list
    mapped: dict[str, np.ndarray]  # the side streams' lines
    notes: list[str]
    lost: list = field(default_factory=list)  # roads that hold the water in the answers and have no room in the mesh: open in the terrain
    streams: list = field(default_factory=list)  # lines in the ground's own channel that rows of cells follow


def build(run, sheet, http=None, say: Callable[[str], None] = lambda s: None, look: bool = False, seen: Optional[FirstLook] = None, case: str = "", sunny: Optional[tuple] = None) -> Built:
    """Everything HEC-RAS needs to know about the ground, the dam and the edges of the model. look: a wide mesh of large cells, for finding
    out how far the flood spreads. seen: what that found; the mesh then covers it and the room beside it, no more. case: blocked or open, where the
    answer about the roads is to run both. sunny: (the ground of the sunny-day flood, the size of the cells, the room beside it, its highest water), for a finer mesh of its own."""
    site = _site(run, sheet, http, say, case, seen.beyond if seen else Polygon(), seen is not None and seen.bed is not None)
    v, way = site.v, site.way
    cell, margin = float(v["cell_ft"]), float(v["margin_ft"])
    if look:
        return _lay(run, site, way.known, _look_cell(site, cell), margin + ROOM_FT, say, look=True)
    b = _lay(run, site, way.valley if seen is None else _with_room(site, seen.on(site.gr), margin, cell, low=seen.low), cell, margin, say, flood=seen, high=seen and seen.high)
    if sunny is not None:
        b.sunny = own_mesh(run, b, *sunny, say)
    # both meshes have one land cover. It follows the cells of the larger floods, or other cells for the sunny-day flood would have those floods computed again, too
    b.cover = _cover(site.rc, site.gr, way.river, Polygon(b.scene.perimeter), b.epsg, v, http, say, b.notes, b.scene.cell_ft) if str(v["n_by"]) == "cover" else None
    return b


def _gaps(site: Site, w) -> tuple[float, float]:
    """How far a road stands below the foot of the dam and above the lower end of the model, along the river."""
    return w.road.s - float(site.v["toe_ft"]), LineString(site.way.river).length - w.road.s


def _set_roads(site: Site, ways: list) -> None:
    """What stands at each road, and the ground there. A road without room in the mesh gets an opening as wide as the stream whatever its answer is: a closed bank that no cell face follows would hold
    the water in some places and let it through in others. In Nebraska one right below the dam cut the breach's own flow by a half, and the notes said that the water runs through it. The finer
    mesh of the sunny-day flood stands on the same ground."""
    from . import road_ground

    site.lost = [w for w in ways if w.how != "open" and w.dam is None and not _has_room(site, w, float(site.v["cell_ft"]))]
    site.ways = [w for w in ways if all(w is not x for x in site.lost)]
    site.crests = road_ground.shape(site.gr, site.way.river, site.ways, site.off, True, site.lost)  # before the mesh is laid out: a filled opening is part of the crest


def _has_room(site: Site, w, cell: float, look: bool = False) -> bool:
    return all(gap > n * cell for gap, n in zip(_gaps(site, w), ROOM_CELLS[look]))


def _look_cell(site: Site, cell: float) -> float:
    """The size of the first look's cells. A look costs less than the run it is for. But a road that the final mesh has must have room in this one too: without its bank the look does not see the
    water that stands behind it, and the final mesh ends in the middle of that water."""
    most = min(LOOK_CELLS, 0.5 * site.way.valley.area / cell**2)
    sizes = [math.ceil(math.sqrt(site.way.known.difference(site.way.sea).area / most) / 10) * 10.0]
    for w, *_ in site.crests:
        if _has_room(site, w, 2.0 * cell, True):
            sizes += [math.floor((gap / n - 0.1) / 10) * 10.0 for gap, n in zip(_gaps(site, w), ROOM_CELLS[True])]
    return max(2.0 * cell, min(sizes))


def own_mesh(run, b: Built, area: Polygon, cell: float, room: float, high: Optional[Highest], say: Callable[[str], None]) -> Built:
    """The finer mesh for the sunny-day flood, on the ground of the first one."""
    return _lay(run, b.site, _with_room(b.site, area, room, cell, False), cell, room, say, first=b, high=high)


def _site(run, sheet, http, say, case: str, beyond: Polygon = Polygon(), computed: bool = False) -> Site:
    from . import hidden_bed, other_dams, roads, their_model

    v, rc, notes = sheet.values(), Reach.of(run), []
    epsg, off = int(v["epsg"]), datum_of(v)
    to = projection(epsg)
    gr, ax, ro, way = dam_in_ground(run, rc, valley_of(run, rc, v, to), to, epsg, off, float(v["toe_ft"]), v, http, say, notes, beyond, computed)
    if rc.closed_by_hill(float(v["length_mi"])):
        h = rc.flood["hill"]
        notes.append(f"At river mile {h['river_mile']:g} the stream on the map runs into a hill. The model goes on to the top of that hill, at {h['top_ft']:,.0f} ft, and lets water out only there: the flood stands in the "
                     "valley until it finds a way over the lowest ground around it.")
    way = _to_the_shore(way, _sea(gr, rc, v, way.river), to, float(v["margin_ft"]))
    ways = roads.decide(sheet, run, rc, roads.measured(run, rc, v, http, say) or [], case)
    fema = their_model.load(run, epsg)
    if v.get("method") == "2d" and (said := hidden_bed.into_ground(run, gr, way.river, v, min((s for s, *_ in their_model.along(fema.reaches, way.river)), default=None) if fema is not None else None)):
        notes.append(said)
    if fema is not None and v.get("method") == "2d":  # before the roads are filled up: the channel does not run through a bank
        their_model.into_ground(gr, fema.reaches)
        ways, told = their_model.crossings(ways, fema.reaches, way.river, float(off))
        low, also = their_model.low_dams(gr, fema.reaches, way.river, float(off))
        ways, notes = [*ways, *low], notes + told + also
    site = Site(rc, v, to, float(off), gr, ax, ro, way, ways, [], {}, notes, streams=[r.center for r in fema.reaches if r.center is not None] if fema is not None else [])
    _set_roads(site, ways)
    other_dams.prepare(gr, way.river, site.crests, off)
    n = _open_crossings(roads.others(rc, ways, v, case, to), gr, way.river, float(v.get("opening_ft") or 0.0))
    if n:
        notes.append(f"{n} more crossing{'s' if n > 1 else ''} on low ground {'were' if n > 1 else 'was'} solid in the lidar and {'are' if n > 1 else 'is'} open in the terrain.")
    site.mapped = _mapped_streams(rc, to, http, say)
    return site


def _tide(rc: Reach, v: dict) -> Optional[float]:
    """How high the open water at the lower end stands without any flood: the sea at high tide, a Great Lake at its ordinary high water mark. A storm surge on the list stands over the land beside the river too, and that belongs to the model and to its maps."""
    if v.get("outlet") != "level":
        return None
    level, end = float(v["outlet_level_ft"]), rc.river_end
    return min(level, end.level_ft) if end is not None and end.level_ft is not None else level


def _sea(gr: G.Ground, rc: Reach, v: dict, river: np.ndarray) -> Polygon:
    """The open water at the lower end of the model, where its level stays."""
    level = _tide(rc, v)
    if level is None:
        return Polygon()
    x0, y0, x1, y1 = Point(river[-1]).buffer(shore.WIDE_FT / 2).bounds
    X, Y = np.meshgrid(np.arange(x0, x1, gr.step), np.arange(y0, y1, gr.step))
    z = gr.at(np.column_stack((X.ravel(), Y.ravel())))
    return shore.open_water(gr, max(level, float(np.nanmin(z)) + LEAST_WATER_FT) if np.isfinite(z).any() else level, river)


def _to_the_shore(way: Way, sea: Polygon, to, margin: float) -> Way:
    """The valley where its river runs into open water: not its last cross section is the end of the model, but the shore. The land between the two belongs to the model, as a beach holds the flood back."""
    way = replace(way, sea=sea)
    if sea.is_empty or sea.distance(Point(way.river[-1])) > shore.WIDE_FT:
        return way
    mid, u, dn, half = _end(way.river, way.secs, to)
    a, up, down = (half + margin) * u, mid - 50.0 * dn, mid + BEACH_FT * dn  # it overlaps the valley a little
    return replace(way, valley=way.valley.union(Polygon([up + a, up - a, down - a, down + a])), known=way.known.union(way.past), past=Polygon())


def _with_room(site: Site, wet: Polygon, room: float, cell: float, further: bool = True, low: Polygon = Polygon()) -> Polygon:
    """The ground a flood covers and the room beside it, as far as there is terrain, and the river to the end of the model. further: the first look ended before the flood came there,
    so the screening flood's width has to do; False: the flood has ended before. low: ground beside the flood that needs only a few cells of room."""
    way, line = site.way, LineString(site.way.river)
    wet, low = wet.difference(way.sea), low.difference(way.sea)  # water stands there without any flood
    dry = line.difference(wet.buffer(4 * cell))
    g = shapely.unary_union([wet.buffer(max(room, 3 * cell)), low.buffer(3 * cell), line.buffer(3 * cell),
                             *([way.valley.intersection(dry.buffer(5000.0, cap_style="flat"))] if further and dry.length > 3 * cell else [])])
    return _piece_with(g.intersection(way.known.union(_with_ground(g.difference(way.known), site.gr))).difference(way.past), way.river)


def _lay(run, site: Site, valley: Polygon, cell: float, margin: float, say: Callable[[str], None], look: bool = False, first: Optional[Built] = None, flood: Optional[FirstLook] = None,
         high: Optional[Highest] = None) -> Built:
    """A mesh over part of the valley, with the dam at its upper end. first: the mesh of the larger floods, for the second one on the same ground. flood: what is known of the largest one. high: the
    highest water of the flood that this mesh is for."""
    from . import other_dams, road_ground, roads

    d, v, rc, gr, ax, ro, off, notes = run.project.dam, site.v, site.rc, site.gr, site.ax, site.ro, site.off, [] if first else site.notes
    river, secs, water = site.way.river, site.way.secs, site.way.sea
    toe, L = float(v["toe_ft"]), float(d.crest_length_ft)
    if not water.is_empty:
        valley = _piece_with(valley.difference(shore.left_out(water, river, cell)), river)
    lakes = _reservoirs(rc, gr, river, secs, valley, site.mapped, float(v["length_mi"]), ax.at + toe * ax.down, cell)

    # the 2D area: the valley from the foot of the dam down
    over = sum(o.length_ft * o.coefficient for o in d.outlets if o.crest_elev_ft < d.crest) / float(d.crest_coefficient)
    behind = _behind(ax, river, L, over, toe, cell, margin)
    dam_side = _behind(ax, river, L, over, toe, float(v["cell_ft"]), float(v["margin_ft"])) if look else behind  # the final mesh comes closer to the dam's ends than the wide one of the first look
    foot = ax.at + (toe + 1.0) * ax.down + ro * ax.left
    # the foot of the dam belongs to the area even where the corridor is narrower than the dam
    pad = Polygon([ax.at + a * ax.down + (ax.middle + b * L / 2) * ax.left for a, b in ((toe, 1), (toe, -1), (toe + 3 * cell, -1), (toe + 3 * cell, 1))])
    here = [t for t in site.crests if _has_room(site, t[0], cell, look)]  # an open road too: its bank stands on both sides of the opening
    ponds = [_pond(gr, q, w.road.level + off, pad) for w, q, _ in here if w.how != "open" and (w.dam is not None or not _has_room(site, w, 2.0 * cell, True))]  # the larger cells of the first look do not see these
    area = shapely.unary_union([valley, pad, *ponds]).difference(shapely.unary_union([behind, *(k.area for _, k in lakes)]))
    parts = list(getattr(area, "geoms", [area]))
    area = min(parts, key=lambda g: (g.distance(Point(foot)), -g.area))
    if area.area < 0.5 * sum(g.area for g in parts):
        area = max(parts, key=lambda g: g.area)
    area = Polygon(area.exterior)
    tops = [(q, i) for _, q, i in here] if v.get("bank_faces") else []
    half = max([v[f"{k}_bottom_width_ft"] / 2 + v[f"{k}_side_slope"] * d.height_ft for k in ("sdf", "sunny_day") if v.get(f"{k}_bottom_width_ft") is not None] + [0.0])
    breach = float(np.clip(ro, ax.middle - max(L / 2 - half, 0.0), ax.middle + max(L / 2 - half, 0.0)))  # the middle of the breach, along the dam
    # as wide as the water in it is on average while it lets out the most: up to about 0.7 of the dam's height over the breach's bottom, as in ten floods at six dams
    wide = max([v[f"{k}_bottom_width_ft"] + 0.7 * v[f"{k}_side_slope"] * d.height_ft for k in (("sunny_day",) if first else ("sdf", "sunny_day")) if v.get(f"{k}_bottom_width_ft") is not None], default=0.0)
    long = float(v.get("breach_cells") or 0.0) * wide
    mouth = ras_mesh.Mouth(ax.at + toe * ax.down + breach * ax.left, ax.down, wide, long) if long and not look else None
    for k in range(1, 5):
        P, cells, problems = ras_mesh.build(area, cell, tops, mouth, () if look else site.streams)
        if _covered(P, gr):
            break
        area = _piece_with(_with_ground(area, gr, 0.5 * k * cell), river)  # rounding the corners took the edge past the terrain, which HEC-RAS refuses
    if problems:
        notes.append(f"The mesh still has {problems[0]}; HEC-RAS may ask for a repair there.")
    mesh = Polygon(P)
    notes += _river_outside(mesh, river, toe, cell) + rc.full_rivers(float(v["length_mi"])) + (rc.road_beyond(float(v["length_mi"])) if v.get("roads") != "open" else [])
    lakes = [(t, k) for t, k in lakes if mesh.intersection(k.area).area < 0.3 * k.area.intersection(valley).area]  # the others lie in the middle of the mesh
    if lakes:
        one = len(lakes) == 1
        notes.append(("A side stream comes" if one else f"{len(lakes)} side streams come") + " out of a reservoir whose dam stands above the river's flood: "
                     + ", ".join(f"{t.get('name') or 'an unnamed stream'} at river mile {t['river_mile']:.1f} (dam about {k.height:.0f} ft high)" for t, k in lakes)
                     + f". The model leaves the reservoir{'' if one else 's'} out and the stream{' comes' if one else 's come'} in over the dam, as if "
                     f"{'the reservoir were' if one else 'they were'} full. {'That dam does' if one else 'Those dams do'} not fail in this model.")
    if tops:
        notes.append(f"{len(tops)} road and railroad banks across the valley have cell faces along their tops, so that no water runs through them.")
    say(f"2D mesh{' of the sunny-day flood' if first else ''}: {len(cells):,} cells of {cell:g} ft over {mesh.area / SQFT_PER_ACRE:,.0f} acres")

    # the dam: its crest and spillways, then the breach where the river leaves
    ro = breach
    low = foot_ft = _low_ground(gr, mesh, ax, ro, toe, cell)
    if half and v["breach_floor"]:  # before the dam is drawn: it has to stand higher than the ground in the cells below it
        clear = max(SLOT_FT, 3.0 * gr.step)
        bottom = run.project.breach_bottom + float(off)
        above = (first.foot_ft if first else foot_ft) > bottom - 0.1  # HEC-RAS asks for ground below the breach
        banks = [(q, BANK_TOP_FT / 2 + BANK_SLOPE * max(w.road.level + off - bottom, 0.0)) for w, q, _ in site.crests]
        deep = _breach_floor(gr, ax, ro, toe, clear, half, bottom - 0.1 if above else bottom, banks)
        if deep > 2.0:
            notes.append(f"Along the foot of the dam a slot {clear:.0f} ft wide is cut into the terrain down to the bottom of the breach, as long as the breach is wide at its top, {2 * half:.0f} ft (at most {deep:.0f} ft "
                         "deep). HEC-RAS cannot breach below the lowest ground in the cells at the dam. Past the slot the flood runs over the ground that the lidar shows.")
        if foot_ft > bottom + 1.0:
            notes.append(f"The lowest ground or water that the lidar shows at the foot of the dam is {foot_ft - bottom:.0f} ft above the bottom of the breach ({run.project.breach_bottom:g} ft).")
        low = min(low, bottom - 0.1) if above else low
    dam = _crossing(d, float(off), gr, mesh, cells, ax, ro, toe, cell, float(run.record.get("sdf.peak_pool_elev_ft") or d.crest), half, clear=bool(v["breach_floor"]) and first is None)
    if dam.cut > 2.0:
        notes.append(f"Where the design flood goes over the dam or its spillway above the hillside, a strip {STRIP_CELLS * cell:.0f} ft wide along the foot of the dam is cut down to "
                     f"{dam.under:.0f} ft under the top (at most {dam.cut:.0f} ft deep) and falls from there towards the river. On the hillside itself the water would stand higher than the pool, "
                     "and the flow over the dam would jump back and forth.")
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

    ev = _storage(run, float(off))
    if site.way.past.is_empty and (shores := _shores(mesh, water, [dam.line], cell)):
        shores.sort(key=lambda q: LineString(q).distance(Point(river[-1])))
        out_line = shores.pop(0)
    else:
        out_line = _outlet(mesh, river, secs, site.to, cell, margin, gr, dam.line)
        shores = _shores(mesh, water, [out_line, dam.line], cell)
    inflows = _inflows(rc, gr, mesh, site.to, cell, float(v["inflow_slope"]), [out_line, *shores], dam.line, ax, toe, L, site.mapped, float(v["length_mi"]), storm=first is None)
    more_out = _ways_out(gr, mesh, flood, [out_line, *(f.line for f in inflows), *shores], dam.line, cell) if flood is not None and flood.bed is not None else []
    lowest = lambda line: float(np.nanmin(np.r_[gr.at(shapely.get_coordinates(shapely.segmentize(LineString(line), gr.step))), math.inf]))  # noqa: E731
    sea = outlet_level(v, lowest(out_line), notes)
    for o in more_out:
        o.level = sea if sea is not None and lowest(o.line) < sea else None
    more_out = [replace(o, name=f"{OUTLET} {n}") for n, o in enumerate([*(Outflow("", q, float(v["outlet_slope"]), sea) for q in shores), *more_out], 2)]
    if sea is not None:
        strip = max(0.5 * cell, 3 * gr.step)
        floor, deep = _open_water(gr, [out_line, *(o.line for o in more_out if o.level is not None)], sea, float(secs[-1]["wse_ft"]) + 3.0, float(secs[-1]["q_cfs"]), strip, water)
        if shores or site.way.past.is_empty:
            long = sum(LineString(q).length for q in (out_line, *shores)) / FT_PER_MI
            notes.append(f"The model ends at the shore of the open water that the river runs into. Open water takes in the flood without rising, so only a strip {shore.CELLS:g} cells wide along the shore belongs to the model, and the "
                         f"level that stays is given along its edge, on {long:.1f} miles. The lidar shows the surface of that water and not its bottom, so in the model the bottom lies {sea - floor:.0f} ft under that level.")
        if deep > 1.0:
            notes.append(f"The water that the river runs into begins at the edge of the model. Along the lower end the terrain is cut down to {floor:.1f} ft NAVD88 over a strip {strip:.0f} ft wide, {sea - floor:.0f} ft "
                         f"under the level that stays (at most {deep:.0f} ft deep). HEC-RAS lets no water out where the ground at the edge stands higher than that level, so a beach would hold the flood back like a dam.")
    unknown = sum(1 for f in inflows for t in f.streams if str(t.get("comid")) not in site.mapped)
    if unknown:
        notes.append(f"The mapped line of {unknown} side stream{'s' if unknown > 1 else ''} did not arrive (USGS NLDI), so the place where "
                     f"{'they enter' if unknown > 1 else 'it enters'} the mesh is the low ground nearest to the mouth. Run the model again later to use the mapped line.")
    # the first look has the dams that fail and the openings of the open roads, and the closed roads as ground
    links, tight = road_ground.links(gr, [t for t in here if not look or t[0].dam is not None or t[0].how == "open"], mesh, cells, cell, off) if tops else ([], [])
    links = road_files.short(links, cell, cells)
    fills = [i for i in (other_dams.fill(gr, k, mesh, cell) for k in links if k.way.dam is not None) if i is not None]
    for k in links:
        k.most = max(d.crest, float(run.record.get("sdf.peak_pool_elev_ft") or d.crest)) + float(off)
    notes += road_ground.drowned(links, v, high)
    links, said = road_ground.squeezed(links, v, high, cell)
    notes += said
    there = [w for w in site.ways if w.how == "open" or any(w is x for x, *_ in here)]
    lost = site.lost
    notes += roads.summary(there, run)
    notes += [f"No room in the mesh for {w.road.name} (mile {w.road.mile:g}): it stands within {ROOM_CELLS[False][0]:g} cells of the dam above or {ROOM_CELLS[False][1]:g} of the model's end. It can't fail in this model, "
              "and its bank holds the water back only as far as the cells see it. Smaller cells have room for it (“Cell size”)." for w in site.ways if w.dam is not None and all(w is not x for x in there)]
    if lost and not first:
        fits = [math.floor(min(gap / n for gap, n in zip(_gaps(site, w), ROOM_CELLS[False])) / 5) * 5 for w in lost]
        one = len(lost) == 1
        notes.append(f"No room in the mesh for the bank{'' if one else 's'} of " + ", ".join(f"{w.road.name} (mile {w.road.mile:g})" for w in lost) + f": within {ROOM_CELLS[False][0]:g} cells of the dam or "
                     f"{ROOM_CELLS[False][1]:g} of the model's end. So {'it is' if one else 'they are'} open in the terrain, as wide as the stream, which makes the flood below the road "
                     f"larger rather than smaller." + (f" Cells of {min(fits):g} ft have room for {'it' if one else 'them'} (“Cell size”)." if min(fits) >= 20 else "")
                     + (" What was entered for it is not in the model." if any(w.how == "structure" for w in lost) else ""))
    if tight:
        notes.append(f"No room in the mesh for a structure of its own at {', '.join(w.road.name for w in tight)}: another road or the edge of the model is too close. The road stands there as "
                     "high ground, and water runs over it as over any other ground." + (" What was entered for it is not in the model." if any(w.how == "structure" for w in tight) else ""))
    through = [] if first else _open_sides(inflows, gr, river, site.to, site.mapped, lakes)  # the sunny-day flood's own mesh lies inside the first one, where these ways are open. One pixel cut for it would have the storm floods computed again
    if through:
        notes.append(f"{len(through)} side stream{'s' if len(through) > 1 else ''} would have been held back by a road bank or a dam that the lidar shows as solid: "
                     + ", ".join(f"{name} ({h:.0f} ft)" for name, h in through) + ". The terrain is cut open there, so that all of the stream's water gets to the river. "
                     "A reservoir on it holds nothing back in this model.")
    shut = blocked(gr, river)
    if shut:
        notes.append("Banks still across the river, where water ponds first: " + ", ".join(f"river mile {m:g} ({h:.0f} ft)" for m, h in shut[:8])
                     + (f" and {len(shut) - 8} more" if len(shut) > 8 else "") + ".")
    sc = Scene(d.name + (", sunny-day flood" if first else ""), P, cells, cell, float(v["manning_n"]), _pool(ax, mesh, L), ev, dam.line, dam.profile, float(v["dam_width_ft"]),
               float(d.crest_coefficient), out_line, float(v["outlet_slope"]), inflows, float(v["volume_tol"]), float(v["area_fraction"]),
               float(v["profile_tol"]), float(v["face_area_tol"]), float(v["conveyance_ratio"]), float(v["laminar_depth"]), links, more_out, fills, river, sea, dam_side)
    low, foot_ft = (first.low_ground, first.foot_ft) if first else (low, foot_ft)
    if first:  # what the first one has said holds for both
        notes = [f"In the mesh of the sunny-day flood: {x}" for x in notes if x.startswith(("The mesh still has", "The 2D area ends", "The river's line leaves", "No room in the mesh", road_ground.DROWNS))]
    return Built(sc, gr, int(v["epsg"]), off, float(breach_sta), dam_from, dam_from + L, low, river, ax, notes, None, [along(gr, q, i, river) for w, q, i in here if w.how == "open"],
                 there, secs, foot_ft, site=site, sea=water, tide=_tide(rc, v))


def _pack(path: Path, codes: np.ndarray) -> None:
    with open(path, "wb") as f:  # by its name numpy would give the file another ending
        np.savez_compressed(f, codes=codes)


def _cover(rc: Reach, gr: G.Ground, river: np.ndarray, mesh: Polygon, epsg: int, v: dict, http, say, notes: list[str], cell: float = 0.0) -> Cover:
    """The land cover over the mesh with the stream channel drawn into it. cell: the size of the cells in 2D, where a stream narrower than that is drawn wider than it is."""
    from ..research import landcover as LC
    from ..research.sources import Http
    from . import ras_cover as RC
    from . import their_model
    from .ras_settings import manning_table

    step = max(RC.GRID_FT, gr.step)
    a, b, c, d = mesh.bounds
    x0, y1 = math.floor((a - 200) / step) * step, math.ceil((d + 200) / step) * step
    nc, nr = int((c + 200 - x0) / step) + 1, int((y1 - b + 200) / step) + 1
    store = folder(rc.run) / "ground" / f"cover_{hashlib.sha256(json.dumps([epsg, x0, y1, nr, nc, step]).encode()).hexdigest()[:12]}.npz"
    codes, kept = np.zeros((nr, nc), "uint8"), None
    if store.exists():
        try:
            with np.load(store) as z:
                kept = z["codes"]
        except Exception:  # noqa: BLE001 (an older OpenEAP was stopped while it wrote the file)
            store.unlink(missing_ok=True)
    if kept is not None:
        codes = kept
    elif not (getattr(rc.run, "offline", False) and http is None):
        got: dict = {}
        for wait in (5, 15, 40, 90, None):  # the service has breaks of a few minutes
            try:
                codes, failed = RC.classes(http or Http(), epsg, x0, y1, nr, nc, step, got)
            except AttributeError as e:
                failed, wait = e, None
            if failed is None:
                store.parent.mkdir(parents=True, exist_ok=True)
                whole(store, lambda f: _pack(f, codes))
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
    wide = (lambda s: own) if own else (lambda s: RC.bankfull_width_ft(rc.area_at(s / FT_PER_MI)))
    ft = (lambda s: max(wide(s), min(float(v.get("creek_times") or 1.0) * wide(s), cell))) if cell else wide
    codes = RC.draw_channel(codes, line, ft, x0, y1, step)
    if ft(0.0) > wide(0.0) + 0.5:
        notes.append(f"HEC-RAS gives each side of a cell one Manning's n and one hydraulic radius, so what grows beside a stream that is narrower than a cell would slow the stream too. The stream is therefore drawn "
                     f"{ft(0.0):.0f} ft wide in the land cover at the dam, where it is about {wide(0.0):.0f} ft wide (“The stream in the 2D roughness, times its width”). Without that a small flood comes out too low and too late "
                     "further down.")
    here = [int(k) for k in np.unique(codes) if k in t]
    table = [(RC.UNKNOWN, "NoData", float(v["manning_n"])), (RC.CHANNEL, "Stream channel", float(v["channel_n"]))]
    table += [(k, t[k]["name"], float(v.get(f"n_{k}") or (t[k]["low"] + t[k]["high"]) / 2)) for k in here]
    if cell and (fema := their_model.load(rc.run, epsg)) is not None:
        codes, more = their_model.roughness_into(codes, x0, y1, step, fema.reaches)
        table += more
    return Cover(codes, x0, y1, step, table, line)


def _brief(e: Exception) -> str:
    return net.in_words(e).split("?")[0][:120]  # without the long web address


def _ahead(line, lon: float, lat: float) -> tuple[float, float]:
    fx, fy = flow_direction([tuple(q) for q in line], lon, lat)
    return lon + fx * 100 * 0.3048 / (111_320 * math.cos(math.radians(lat))), lat + fy * 100 * 0.3048 / 111_320


def _river_outside(mesh: Polygon, river: np.ndarray, toe: float, cell: float) -> list[str]:
    """What to say when the 2D area does not hold the whole river below the dam: missing ground or a reservoir beside the river can cut it in two."""
    line = LineString(river)
    s = np.arange(toe + 2 * cell, line.length - 2 * cell, cell / 2)
    if not len(s):
        return []
    p = np.array([line.interpolate(x).coords[0] for x in s])
    inside = shapely.contains_xy(mesh, p[:, 0], p[:, 1])
    last = s[inside][-1] if inside.any() else 0.0
    out = []
    if line.length - last > 5 * cell:
        out.append(f"The 2D area ends {last / FT_PER_MI:.2f} miles down the river, not after the {line.length / FT_PER_MI:.2f} miles on the list. Look at the ground there on the map: lidar may be missing.")
    gone = s[(s < last) & ~inside]
    if len(gone) * cell / 2 > 3 * cell:
        out.append(f"The river's line leaves the 2D area between mile {gone[0] / FT_PER_MI:.2f} and mile {gone[-1] / FT_PER_MI:.2f}. Compare it with the lowest ground of the valley on the map.")
    return out


def _with_ground(area, gr: G.Ground, room: float = 0.0, step: float = 100.0):
    """The part of an area with terrain under it (the lidar comes in tiles), staying at least `room` away from where there is none."""
    if area.is_empty:
        return area
    x0, y0, x1, y1 = area.bounds
    X, Y = np.meshgrid(np.arange(x0 - step, x1 + 2 * step, step), np.arange(y0 - step, y1 + 2 * step, step))  # past every side of it: there the terrain can end
    p = np.column_stack((X.ravel(), Y.ravel()))
    p = p[shapely.contains_xy(area.buffer(1.5 * step), p[:, 0], p[:, 1])]
    none = p[np.isnan(gr.at(p))]
    h = step + gr.step + room  # the terrain can end anywhere between two points of the grid
    return area.difference(shapely.unary_union(shapely.box(none[:, 0] - h, none[:, 1] - h, none[:, 0] + h, none[:, 1] + h)))


def _covered(P: np.ndarray, gr: G.Ground) -> bool:
    """Whether there is terrain all along the edge of a mesh. HEC-RAS reads between the pixels, so the last half of a pixel has none."""
    return not np.isnan(gr.between(np.array(LineString(np.vstack([P, P[:1]])).segmentize(gr.step / 2).coords))).any()


NO_FETCH = object()  # in the place of a connection: only what is on disk


def _ground(run, area, epsg: int, v: dict, http, say) -> G.Ground:
    """The terrain: the user's own file with the national lidar around it, or the lidar alone, downloaded once for the same area, step and projection."""
    own = own_ground.ground(run, v, area, epsg, lambda: _lidar(run, area, epsg, float(v["terrain_ft"]), http, say))
    return own if own is not None else _lidar(run, area, epsg, float(v["terrain_ft"]), http, say)


def _lidar(run, area, epsg: int, step: float, http, say) -> G.Ground:
    x = [round(float(q) / 50) * 50 for q in area.bounds]
    key = hashlib.sha256(json.dumps([x, step, epsg, *(["newest"] if G.old_first(area.bounds, epsg, step) else [])]).encode()).hexdigest()[:12]  # up to 0.12.1 OpenEAP got an old survey there
    f = folder(run) / "ground" / f"lidar_{key}.tif"
    if f.exists():
        try:
            return G.Ground.load(f)
        except Exception:  # noqa: BLE001 (an older OpenEAP was stopped while it wrote the file)
            f.unlink(missing_ok=True)
    if http is NO_FETCH or (getattr(run, "offline", False) and http is None):
        raise HecError("The lidar terrain has not been downloaded yet" + ("." if http is NO_FETCH else ", and this run is offline."))
    from ..research.sources import Http

    gr = G.fetch(area, epsg, step, http or Http(), say)
    gr.save(f, small=True)
    return gr


class NoFurtherGround(HecError):
    """A finished flood stands at the end of the terrain, and the ground past it can't be had now."""


def _further_ground(run, area, beyond, epsg: int, v: dict, http, say, notes: list[str], computed: bool = False) -> Optional[G.Ground]:
    """The terrain with the ground past its end that the flood backs up into (beyond). None where there is no such ground, or where it can't be had: the flood's limit then is cut off there. computed: the floods
    have run on what there is. Without more ground they would run into the same end again for hours, so then NoFurtherGround is raised."""
    if beyond.is_empty or shapely.box(*area.bounds).contains(beyond):
        return None
    say("The flood runs on past the end of the terrain, up a side valley or a second river. Getting the terrain there")
    try:
        return _ground(run, area.union(beyond), epsg, v, http, say)
    except (HecError, ValueError, OSError) as e:
        why = f"and the terrain there did not come ({_brief(e)}). The flood's limit is cut off in a straight line there."
        if computed:
            raise NoFurtherGround(why) from None
        notes.append(f"The flood runs on past the end of the terrain, {why} Run the model again later.")
    return _widest(run, _ground(run, area, epsg, v, http, say))


def _widest(run, gr: G.Ground) -> G.Ground:
    """The largest terrain on disk that goes on past the ends of this one: an earlier look can have got more than the model begins with."""
    box = lambda g: shapely.box(g.x0, g.y1 - g.z.shape[0] * g.step, g.x0 + g.z.shape[1] * g.step, g.y1)  # noqa: E731
    first = box(gr).buffer(-2 * gr.step)
    for f in sorted((folder(run) / "ground").glob("lidar_*.tif")):
        try:
            other = G.Ground.load(f)
        except Exception:  # noqa: BLE001 (an older OpenEAP was stopped while it wrote the file)
            continue
        if (other.epsg, other.step) == (gr.epsg, gr.step) and other.z.size > gr.z.size and box(other).contains(first):
            gr = other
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


def _behind(ax: Axis, river: np.ndarray, L: float, over: float, toe: float, cell: float, margin: float) -> Polygon:
    """The ground on the reservoir's side of the dam, which the 2D area leaves out: behind the line of the dam's foot, and past both ends of the dam as far as the room beside a flood reaches round them.
    Further off, ground behind that line belongs to another valley or to a bend of this one, and the flood that has come there goes on. (The line once went on to both sides through everything. In Iowa it cut
    off an arm of a lake a mile beside the dam, in New York a valley with 39 ft of water in it, and at 12 of 64 dams a flood stood against it.) Where the river turns back past the line close to the dam,
    the ground nearer to the river than to the dam stays in. over: how far the dam's line in the model may reach past the ends of its crest, for the spillways."""
    half, back = L / 2 + over + max(margin, 3 * cell) + 2 * cell, margin + L + 1000.0
    a, b = (ax.at + toe * ax.down + (ax.middle + k * half) * ax.left for k in (1, -1))
    behind = Polygon([a, b, b - back * ax.down, a - back * ax.down])
    crest = LineString([ax.at + (ax.middle + k * L / 2) * ax.left for k in (1, -1)])
    near = (river - ax.at) @ ax.down < toe + cell
    first = np.cumsum(~near) == 0  # the river's first steps from the dam to its foot are not a turn: the area starts at the foot there, where the ground is cleared for the breach
    p = river[near & ~(first & (np.abs((river - ax.at) @ ax.left - ax.middle) <= L / 2))]
    far = shapely.distance(shapely.points(p), crest) if len(p) else np.zeros(0)
    if (keep := far > 3 * cell).any():
        behind = behind.difference(shapely.unary_union(shapely.buffer(shapely.points(p[keep]), np.maximum(0.5 * far[keep], 1.6 * cell))))
    return behind


@dataclass
class Crossing:
    """The dam as one line for HEC-RAS: stations run from the left end to the right."""
    line: np.ndarray
    profile: list[tuple[float, float]]
    start: float  # offset of the left end from the river point, + to the left
    capacity: float  # flow over it at the design pool, as a share of what the spillways and the crest pass in HEC-HMS
    notch: tuple[float, float]  # stations of the spillways
    under: float = 0.0  # how far below the top of the dam or its spillway the ground is cut where the water would come down on the hillside
    cut: float = 0.0  # and how deep that cut is at the most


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
    s, e, eu, ed = s[near], e[near], eu[near], ed[near]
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
    # the edge in front of each offset: the stretch nearest the dam. Past the ends of the dam too: its last yard may stand on the next cell
    at = np.arange(u.min() - 0.6 * cell, u.max() + 0.6 * cell + 1.0, max(cell / 40, 2.0))
    side = np.abs(eu[None, :] - at[:, None])
    k = np.argmin(np.where(side <= max(cell / 10, 4.0), ed[None, :] + 0.1 * side, ed[None, :] + 10 * side + 1e4), axis=1)
    here = low[tree.query(e[k] + 0.01 * ax.down)[1]]
    here = np.where(np.isinf(here), -np.inf, here)
    foot = np.array([here[np.abs(at - a) <= 0.6 * cell].max() for a in u])
    # Where the edge turns away before the dam ends, HEC-RAS ties the rest of the dam to the nearest place on the edge. That can be a cell higher up the hillside than the one straight below
    along = low[tree.query(e)[1]]
    along = np.where(np.isinf(along), -np.inf, along)
    to = np.argmin(np.hypot(eu[None, :] - u[:, None], ed[None, :]), axis=1)
    for i in np.flatnonzero(np.abs(eu[to] - u) > 0.1 * cell):
        gap = np.abs(s - s[to[i]])
        foot[i] = max(foot[i], along[np.minimum(gap, mesh.exterior.length - gap) <= cell].max())
    return foot


def _run_off(gr: G.Ground, ax: Axis, ro: float, toe: float, reach: float, u: np.ndarray, floor: np.ndarray, most: float) -> float:
    """Cut a strip along the foot of the dam, `reach` feet wide, down to `floor` at each offset u where water goes over the dam (NaN elsewhere), and from there on falling towards the river,
    but never lower than the riverbed: along a dam 1,700 ft long the strip once ended in a pit 14 ft deep where the breach comes out.
    Ground that is more than `most` higher stays, except in the third of the strip next to the dam, so that the water has a way out everywhere.
    A cell on the hillside holds the water until it stands over the lowest of its sides. That can be higher than the pool, and HEC-RAS then sends the flow over the dam back and forth from
    step to step. Returns the deepest cut."""
    low = np.where(np.isnan(floor), np.inf, floor)
    if not np.isfinite(low).any():
        return 0.0
    c = np.array([ax.at + a * ax.down + b * ax.left for a in (toe - 2 * gr.step, toe + reach) for b in (u[0], u[-1])])
    r0, r1 = (int((gr.y1 - y) / gr.step) for y in (c[:, 1].max(), c[:, 1].min()))
    c0, c1 = (int((x - gr.x0) / gr.step) for x in (c[:, 0].min(), c[:, 0].max()))
    r0, c0 = max(r0, 0), max(c0, 0)
    win = gr.z[r0:r1 + 1, c0:c1 + 1]
    if not win.size:
        return 0.0
    Y, X = np.mgrid[r0:r0 + win.shape[0], c0:c0 + win.shape[1]]
    g = np.stack([gr.x0 + (X + 0.5) * gr.step, gr.y1 - (Y + 0.5) * gr.step], axis=-1) - ax.at
    a, b = g @ ax.down, g @ ax.left
    at_river = win[(a >= toe) & (a <= toe + reach) & (np.abs(b - ro) <= reach)]
    bed = float(np.nanmin(at_river)) if np.isfinite(at_river).any() else -np.inf
    step = u[1] - u[0]
    low = np.maximum(low, bed)
    for side in (np.flatnonzero(u >= ro)[::-1], np.flatnonzero(u < ro)):  # from each end towards the river
        for i, j in zip(side[:-1], side[1:]):
            if np.isfinite(low[i]):
                low[j] = min(low[j], low[i] - min(DOWN_SLOPE, (low[i] - bed) / max(abs(u[i] - ro), step)) * step)
    to = low[np.clip(np.rint((b - u[0]) / (u[1] - u[0])).astype(int), 0, len(u) - 1)]
    cut = (b >= u[0]) & (b <= u[-1]) & (a >= toe - 2 * gr.step) & (a <= toe + reach) & (win > to) & ((win <= to + most) | (a <= toe + max(reach / 3, 3 * gr.step)))
    deep = float((win[cut] - to[cut]).max()) if cut.any() else 0.0
    win[cut] = to[cut]
    return deep


def _alongside(mesh: Polygon, a: np.ndarray, b: np.ndarray) -> bool:
    """Whether the edge of the mesh runs beside the whole dam, whose line goes from a to b. HEC-RAS looks for the places on the edge that are the nearest to the two ends, and takes what lies between
    them for the foot of the dam. At a dam in Illinois, where the river turns back past the dam, one end was nearer to the bank over there. HEC-RAS took the whole way round the mesh, past the outlet and
    the side streams, and refused the run. (At 149 models that it took, that piece was never longer than the line.)"""
    edge = mesh.exterior
    way = abs(edge.project(Point(a)) - edge.project(Point(b)))
    return min(way, edge.length - way) < 1.1 * float(np.hypot(*(b - a)))


def _crossing(d, off: float, gr: G.Ground, mesh: Polygon, cells: np.ndarray, ax: Axis, ro: float, toe: float, cell: float, pool: float,
              breach_half: float, clear: bool = False) -> Crossing:
    """Where the spillways sit on the dam's line. Each is a notch, longer or shorter than the real one by the ratio of its weir coefficient to
    the dam's, because HEC-RAS takes one coefficient for the whole dam. The notches go where the ground below the dam is lower than they
    are, clear of the breach where there is room, and where the lidar shows a gap in the crest if two places are as good. They make the line longer, on the side where the mesh has its edge beside it. HEC-RAS refuses a dam whose top is
    lower than the ground in the cell below it, so on higher ground the dam or a notch is raised. clear: cut the ground instead where water goes over the dam and the hillside is at most
    HILL_FT higher; past ground that is higher still nothing goes over."""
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
    dx = T / max(round(T / step), 1)
    x = np.arange(0.5, round(T / dx)) * dx
    edges = np.cumsum([0.0] + [w for w, _ in cuts])
    bits = []  # the notches in pieces of at most a step, however narrow they are: (from the start of the first one, width, level)
    for (w, e), a in zip(cuts, edges):
        n = math.ceil(w / dx)
        bits += [(a + (k + 0.5) * w / n, w / n, e) for k in range(n)]
    spot, wide, level = np.array(bits).reshape(-1, 3).T
    own = float((wide * weir(level)).sum())  # what the notches pass at their own level
    top = lambda z, ground: np.where(ground > z + HILL_FT, h, z) if clear else np.maximum(z, ground)  # noqa: E731

    starts = [ax.middle + L / 2 + f * W for f in ((1.0, 0.75, 0.5, 0.25, 0.0) if W else (0.0,))]
    best = None
    for start in [s for s in starts if _alongside(mesh, ax.at + s * ax.left, ax.at + (s - T) * ax.left)] or starts:
        over = weir(top(crest, np.interp(start - x, u, need)))
        gap = np.interp(start - x, u, np.nan_to_num(seen, nan=crest)) < crest - 2.0
        for at in np.arange(0.0, L + 1e-6, step) if W else (0.0,):
            beside = np.clip(np.minimum(x + dx / 2, at) - (x - dx / 2), 0.0, dx) + np.clip(x + dx / 2 - np.maximum(x - dx / 2, at + W), 0.0, dx)
            hill = np.interp(start - at - spot, u, need)
            got = (float((over * beside).sum()) + float((wide * weir(top(level, hill))).sum())) / max(float(wanted), 1e-9)
            lost = 1.0 - float((wide * weir(np.maximum(level, hill))).sum()) / own if own else 0.0  # of the notches' own flow, where the ground is higher
            inside = (x + dx / 2 > at) & (x - dx / 2 < at + W)
            shared = max(0.0, min(at + W, start - ro + breach_half) - max(at, start - ro - breach_half)) / W if W else 0.0
            score = abs(got - 1.0) + 0.25 * shared + 0.25 * lost - 0.05 * (float(gap[inside].mean()) if W else 0.0)
            if best is None or score < best[0] - 1e-6:
                best = (score, start, at, got)
    _, start, at, got = best

    under = cut = 0.0
    if clear:
        a = start - u  # stations
        tops = np.where((a < 0) | (a > T), np.nan, crest)
        for (_, e), b, c in zip(cuts, edges[:-1], edges[1:]):
            tops[np.abs(a - at - (b + c) / 2) <= max((c - b) / 2, step)] = e
        shut = need > np.nan_to_num(tops, nan=np.inf) + HILL_FT
        goes = (tops < h) & ~shut
        strip = STRIP_CELLS * cell
        under = min(1.5 + (float(wanted) / strip / RUNS_OFF) ** 0.6, HILL_FT)
        wide_ = np.arange(u[0] - 0.6 * cell, u[-1] + 0.6 * cell + step, step)  # the last cell reaches past the end of the dam
        j = np.clip(np.rint((wide_ - u[0]) / step).astype(int), 0, len(u) - 1)
        ends = np.flatnonzero(goes)
        near = [int(k) for k in (ends[:1].tolist() + ends[-1:].tolist())]
        floor = np.where(goes[j] & (np.abs(wide_ - u[j]) <= step), tops[j] - under, np.nan)
        for k in near:
            floor[(np.abs(wide_ - u[k]) <= 0.6 * cell) & np.isnan(floor) & ~shut[j]] = tops[k] - under
        cut = _run_off(gr, ax, ro, toe, strip, wide_, floor, under + HILL_FT)
        need = np.where(shut, np.maximum(need, h + 1.0), _foot(gr, mesh, cells, ax, toe, cell, u) + 0.5)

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
    prof = no_twins(prof)
    left_end = ax.at + start * ax.left
    line = np.array([left_end, left_end - T / 2 * ax.left, left_end - T * ax.left])
    return Crossing(line, prof, float(start), got, (float(at), float(at + W)), under, cut)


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


def _breach_floor(gr: G.Ground, ax: Axis, ro: float, toe: float, reach: float, half: float, bottom: float, banks: Sequence[tuple[np.ndarray, float]] = ()) -> float:
    """Cut a slot along the foot of the dam to the breach's bottom, `reach` ft wide and as long as the breach is wide at its top. Every cell the breach pours into then has ground at that level, and
    the water gets from one to the next along the dam. Returns the deepest cut.
    No more than that: the ground was once cleared over three and a half cells, and in Oklahoma the hole of 21 acre-feet swallowed a quarter of the sunny-day flood of a small dam.
    banks: the crest of each road below the dam and how far its foot lies from it. The cut ends at the first one, or the flood would run through a road that is blocked."""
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
    way = Polygon(c[[0, 1, 3, 2]])
    for line, foot in banks:
        if way.distance(LineString(line)) < foot:
            parts = shapely.get_parts(way.difference(LineString(line).buffer(foot, cap_style="flat")))
            way = shapely.unary_union(parts[shapely.distance(parts, LineString(c[:2])) < 1.0])
            cut &= shapely.contains_xy(way, g[..., 0] + ax.at[0], g[..., 1] + ax.at[1])
    deep = float((win[cut] - bottom).max()) if cut.any() else 0.0
    win[cut] = bottom
    return deep


def _pond(gr: G.Ground, crest: np.ndarray, level: float, foot: Polygon) -> Polygon:
    """Where the water can stand between the dam and a blocked road right below it. foot: the ground along the foot of the dam."""
    from .road_ground import profile

    x, z = profile(gr, crest)
    low = x[z < level + POND_FT]
    return shapely.unary_union([foot, substring(LineString(crest), low[0], low[-1])]).convex_hull if len(low) > 1 else foot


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
    """A storage curve whose level and volume grow with every row. HEC-RAS refuses one whose volume stands still ("does not have increasing volume"),
    as a rounded curve does near the streambed, and one with a level twice ("does not have increasing elevation"): the normal pool and the
    spillway's crest can be the same to a hundredth of a foot."""
    out = []
    for e, s in curve:
        if out and e <= out[-1][0]:
            continue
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


def _beside(mesh: Polygon, start: float, end: float, out: float) -> np.ndarray:
    """A line `out` feet outside the edge of the mesh, from one place along the edge to another one ahead of it. It follows every turn of the edge: HEC-RAS refuses a line that
    touches the mesh anywhere."""
    edge, ring = mesh.exterior, mesh.buffer(out, join_style="mitre", mitre_limit=2.0).exterior
    n = ring.length
    a, b = (ring.project(edge.interpolate(s % edge.length)) for s in (start, end))
    if abs((b - a) % n - (end - start)) > abs((a - b) % n - (end - start)):
        a, b = b, a  # the ring runs the other way round
    turns = np.array([ring.project(Point(c)) for c in ring.coords[:-1]])
    far = np.sort((turns - a) % n)
    q = np.array([ring.interpolate((a + s) % n).coords[0] for s in (0.0, *far[(far > 0.01) & (far < (b - a) % n - 0.01)], (b - a) % n)])
    first = np.array(edge.interpolate(start % edge.length).coords[0])
    return q if np.hypot(*(q[0] - first)) <= np.hypot(*(q[-1] - first)) else q[::-1]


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


def _goes_on(gr: G.Ground, p: np.ndarray, u: np.ndarray, down: np.ndarray, cell: float = 100.0) -> np.ndarray:
    """Whether the low ground at these places on the lower end stays as low past it, as on a plain. Up a hillside or a neighbor valley it rises."""
    low = lambda far: np.min([np.nan_to_num(gr.at(p + a * down + b * u), nan=np.inf) for a in far for b in (-300.0, -150.0, 0.0, 150.0, 300.0)], axis=0)  # noqa: E731
    if not len(p):
        return np.zeros(0, bool)
    here, *past = low((0.0, cell)), *map(low, PAST_FT)
    return np.isfinite(here) & np.isfinite(past[0]) & np.all([(q < here + UPHILL_FT) | np.isinf(q) for q in past], axis=0)


def _outlet(mesh: Polygon, river: np.ndarray, secs: list[dict], to, cell: float, room: float, gr: Optional[G.Ground] = None, dam_line: Optional[np.ndarray] = None) -> np.ndarray:
    """The downstream edge of the mesh: from where the river leaves it, both ways across the valley, until the edge turns up the valley or
    has passed the ends of the last section (`room` feet past the screening flood) and the low ground beside them that goes on down the valley.
    A river can come back to the edge that the dam stands on. The line ends short of it: HEC-RAS lets no two of them share a face."""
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
    dam = LineString(dam_line).buffer(1.5 * FACE_CELLS * cell) if dam_line is not None else Polygon()

    def reach(sign: int) -> float:
        """How far along the edge it still runs across the valley (within 50 degrees of square, over a cell and a half)."""
        s, good = 0.0, 0.0
        while s < n / 4:
            q = at([s0 + sign * s, s0 + sign * (s + 1.5 * cell)])
            t = q[1] - q[0]
            if abs(t @ down) > 0.77 * np.hypot(*t) or shapely.contains_xy(dam, *q[0]):
                break
            s += step
            if abs((q[0] - mid) @ u) <= most or gr is not None and gr.at(q[:1])[0] < float(secs[-1]["wse_ft"]) + 3.0 and _goes_on(gr, q[:1], u, down, cell)[0]:
                good = s
        return good

    lo, hi = s0 - reach(-1), s0 + reach(1)
    if hi - lo < 1.5 * cell:  # a pointed end
        lo, hi = s0 - 1.5 * cell, s0 + 1.5 * cell
    return _beside(mesh, lo, hi, 0.1 * cell)


def _open_water(gr: G.Ground, lines: Sequence[np.ndarray], level: float, high: float, flow: float, reach: float, water: Polygon = Polygon()) -> tuple[float, float]:
    """Cut the ground along the lower end of the model down under the level that stays there, `reach` ft to both sides of the line, and under the open water. Returns the level of the new floor and the
    deepest cut through land.

    HEC-RAS takes the room for the water at a side of a cell from the given level alone. Where the ground there stands higher, nothing leaves, however deep the flood stands on it, and no message says so. At
    the beach of a bay in Rhode Island, up to 6 ft over high tide, 45 of 50 sides let nothing out, and the flood stood 11 ft too high in the valley behind it.
    lines: the river's own end first. high: no flood gets to ground above it. flow: the largest one here. It falls into the water at its critical depth, so the floor lies at least that deep."""
    edge = shapely.get_coordinates(shapely.segmentize(LineString(lines[0]), gr.step))
    wide = max(float((gr.at(edge) < high).sum()) * gr.step, reach)
    floor, deep = level - max(OPEN_WATER_FT, ((flow / wide) ** 2 / 32.2) ** (1 / 3)), 0.0
    shore.deepen(gr, water, floor)
    for q in lines:
        area = LineString(q).buffer(reach, cap_style="flat")
        x0, y0, x1, y1 = area.bounds
        r0, c0 = max(int((gr.y1 - y1) / gr.step), 0), max(int((x0 - gr.x0) / gr.step), 0)
        win = gr.z[r0:max(int((gr.y1 - y0) / gr.step) + 1, 0), c0:max(int((x1 - gr.x0) / gr.step) + 1, 0)]
        if win.size:
            Y, X = np.mgrid[r0:r0 + win.shape[0], c0:c0 + win.shape[1]]
            cut = shapely.contains_xy(area, gr.x0 + (X + 0.5) * gr.step, gr.y1 - (Y + 0.5) * gr.step) & (win > floor) & (win < high)
            deep = max(deep, float((win[cut] - floor).max())) if cut.any() else deep
            win[cut] = floor
    return floor, deep


def _ways_out(gr: G.Ground, mesh: Polygon, flood: FirstLook, lines: Sequence[np.ndarray], dam_line: np.ndarray, cell: float) -> list[Outflow]:
    """Where the flood runs on over the edge of the mesh, beside the river's own way out, and the ground outside goes on falling: over a low ridge or round the end of a road into another valley.
    A wall there would hold the water back. flood: the run whose water stood against the edge of a smaller mesh. lines: the other boundary lines, which must not share a face of the mesh with these."""
    from .ras_read import low_ground

    could = low_ground(flood.edge, flood.level + RISES_FT, Polygon(), gr, cell, RUNS_ON_FT + 8 * cell, 30.0)
    if could is None:
        return []
    shapely.prepare(could)
    p, out = _edge(mesh, cell)
    z = [gr.at(p + k * cell * out) for k in (-0.5, 0.0, 2.0, 3.0)]
    fall = np.fmin(z[0], z[1]) - np.fmin(z[2], z[3])
    goes = (fall > 0.5) & np.all([shapely.contains_xy(could, *(p + k * cell * out).T) for k in (0.0, 1.0, 2.0)], axis=0) & _clear(p, lines, cell)
    goes &= np.hypot(*(p - dam_line[len(dam_line) // 2]).T) > np.hypot(*(dam_line[-1] - dam_line[0])) + 6 * cell
    slope = lambda k: float(np.median(fall[k])) / (2.75 * cell)  # noqa: E731
    return [Outflow(f"{OUTLET} {n}", line, float(f"{np.clip(slope(k), 0.0005, 0.02):.2g}")) for n, (line, k) in enumerate(_stretches(mesh, goes, cell), 2)]


def _shores(mesh: Polygon, water: Polygon, lines: Sequence[np.ndarray], cell: float) -> list[np.ndarray]:
    """Lines beside the edge of the mesh wherever it lies in the open water. lines: the dam and the other boundary lines, which must not share a face of the mesh with these."""
    if water.is_empty:
        return []
    shapely.prepare(water)
    p, out = _edge(mesh, cell)
    return [line for line, _ in _stretches(mesh, shapely.contains_xy(water, *p.T) & shapely.contains_xy(water, *(p + cell * out).T) & _clear(p, lines, cell), cell)]


def _edge(mesh: Polygon, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """Points along the edge of a mesh, EDGE_POINTS to a cell, and the direction out of the mesh at each."""
    edge, step = mesh.exterior, cell / EDGE_POINTS
    s = np.arange(0.0, edge.length, step)
    p, back, on = (shapely.get_coordinates(shapely.line_interpolate_point(edge, np.mod(s + k, edge.length))) for k in (0.0, -step, step))
    u = (on - back) * (1.0 if edge.is_ccw else -1.0)
    return p, np.column_stack([u[:, 1], -u[:, 0]]) / np.maximum(np.hypot(*u.T), 1e-9)[:, None]


def _clear(p: np.ndarray, lines: Sequence[np.ndarray], cell: float) -> np.ndarray:
    """Which points on the edge of a mesh are so far from all these lines that no face there belongs to one of them."""
    return np.all([shapely.distance(shapely.points(p), LineString(q)) > 1.5 * FACE_CELLS * cell for q in lines], axis=0)


def _stretches(mesh: Polygon, goes: np.ndarray, cell: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """The parts of a mesh's edge whose points (_edge) are marked: a line beside each, and the numbers of its points. Gaps of up to four cells are closed, and no part is shorter than a cell and a half."""
    if not goes.any() or goes.all():
        return []
    step, got = cell / EDGE_POINTS, []
    first = int(np.argmin(goes))  # a place that is not marked, so that no stretch is cut in two where the edge begins
    k = np.flatnonzero(np.roll(goes, -first))
    for q in np.split(k, np.flatnonzero(np.diff(k) > 4 * EDGE_POINTS) + 1):
        a, b = (first + q[0]) * step, (first + q[-1]) * step
        wide = max(1.5 * cell - (b - a), 0.0) / 2
        got.append((_beside(mesh, a - wide, b + wide, 0.1 * cell), (q + first) % len(goes)))
    return got


def _mapped_streams(rc: Reach, to, http, say=lambda s: None) -> dict[str, np.ndarray]:
    """The mapped line of each side stream (NHDPlus) on the model's projection, going down to its mouth, by comid. Kept in the project once downloaded."""
    from concurrent.futures import ThreadPoolExecutor

    store = folder(rc.run) / "ground" / "side_streams.json"
    have: dict = read_kept(store, {})
    given = {str(t["comid"]): t["line"] for t in rc.side_streams if len(t.get("line") or []) > 1}  # only a part of the mapped piece is a side stream
    want = [str(t["comid"]) for t in rc.side_streams if t.get("comid") and t.get("mouth") and str(t["comid"]) not in have and str(t["comid"]) not in given]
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
            write_text(store, json.dumps(have))
    then = {str(t.get("comid")): t.get("then") or [] for t in rc.side_streams}  # on to the flood's way, where that comes over land to the stream that this one runs into
    return {c: np.column_stack(to.transform(*np.array([*line, *then.get(c, [])[1:]]).T)) for c, line in {**have, **given}.items()}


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

    for t in rc.joining(miles):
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


EDGE_POINTS = 5  # for each cell, when the edge of a mesh is looked at
FACE_CELLS = 2.0  # a face on the edge of a mesh is up to 1.8 cells long (at PA00331: 509 ft, of cells of 290 ft)


def _inflows(rc: Reach, gr: G.Ground, mesh: Polygon, to, cell: float, slope: float, outs: Sequence[np.ndarray], dam_line: np.ndarray, ax: Axis, toe: float, L: float,
             mapped: Optional[dict[str, np.ndarray]] = None, miles: float = np.inf, storm: bool = True) -> list[Inflow]:
    """One inflow line per side stream that brings water (storm: in the design flood), on the edge of the mesh where its mapped line crosses it (without a mapped line: at the low ground nearest to its
    mouth). Streams that would share a line are joined into one. A line ends early where it would come so close to the dam, the outlet or the next line that both would lie on one
    face of the mesh, which HEC-RAS refuses."""
    edge = mesh.exterior
    s = np.arange(0.0, edge.length, cell / 4)
    q = np.array([[c.x, c.y] for c in (edge.interpolate(x) for x in s)])
    z = gr.at(q)
    out = shapely.MultiLineString(list(outs))
    foot = LineString([ax.at + toe * ax.down + (ax.middle + 0.7 * L) * ax.left, ax.at + toe * ax.down + (ax.middle - 0.7 * L) * ax.left])
    pts = shapely.points(q)
    free = (shapely.distance(pts, out) > 3 * cell) & (shapely.distance(pts, foot) > 3 * cell) & ~np.isnan(z)
    got: list[tuple[float, list[dict]]] = []
    for t in rc.joining(miles, storm):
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
    ends = [edge.project(Point(p)) for q in (*outs, dam_line) for p in (q[0], q[-1])]

    def room(c: float, way: int) -> float:
        """How far the line at c may run this way along the edge."""
        to_end = min(way * (e - c) % edge.length for e in ends)
        to_next = min((way * (o - c) % edge.length for o, _ in got if o != c), default=np.inf)
        return float(np.clip(min(to_end - FACE_CELLS * cell, (to_next - FACE_CELLS * cell) / 2), 0.3 * cell, 1.4 * cell))

    lines = []
    for n, (c, rows) in enumerate(got, 1):
        lines.append(Inflow(f"Side {n}", _beside(mesh, c - room(c, -1), c + room(c, 1), 0.1 * cell), slope, rows, np.array(edge.interpolate(c).coords[0])))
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
        a = f.at if f.at is not None else np.array(LineString(f.line).interpolate(0.5, normalized=True).coords[0])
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
             *([("Finer mesh of the sunny-day flood", "Polygon", [f(np.vstack([b.sunny.scene.perimeter, b.sunny.scene.perimeter[:1]]))])] if b.sunny is not None else []),
             ("Reservoir", "Polygon", [f(np.vstack([sc.pool_polygon, sc.pool_polygon[:1]]))]),
             ("Dam", "LineString", f(sc.dam_line)), ("Downstream end", "LineString", f(sc.outlet_line)),
             *([] if one else [("Open water" if o.level is not None else "Second way out", "LineString", f(o.line)) for o in sc.more_out]),
             ("River", "LineString", f(b.river))]
    if b.cover is not None:
        feats.append(("Stream channel in the lidar", "LineString", f(b.cover.line)))
    if one:
        feats += [(f"Cross section at river mile {x.s / FT_PER_MI:.2f}", "LineString", f(x.line)) for x in sc.valley]
    feats += [(" and ".join(t["name"] for t in i.streams), "LineString", f(i.line)) for i in sc.inflows]
    return {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"name": n}, "geometry": {"type": t, "coordinates": c}}
                                                      for n, t, c in feats]}
