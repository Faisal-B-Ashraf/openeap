"""The 1D HEC-RAS model: the reservoir as a storage area at the head of one river reach, the dam as an inline structure that can
breach, and lidar cross sections down the valley (the layout HEC's own dam break guidance, TD-39, describes).

A 1D model gives one water level per cross section. It runs in minutes, where the 2D model takes most of an hour, and it is a good answer
where the flood stays between two valley sides. It does not know water that leaves the river's way: over a flat plain, into a side valley
or round both sides of a hill.

This file decides where the cross sections go and what is in them; ras1d_files.py writes them for HEC-RAS and ras1d_run.py reads the results.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Collection, Container, Optional, Sequence

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPolygon, Point, Polygon

from ..research import downstream as DS
from . import banks
from . import ground as G
from . import ras_cover as RC
from . import large_river, road_tables, shore, spill
from . import ras_scene as S2
from .hms_model import HecError
from .openings import Bank, opening_at
from .ras_files import Inflow, no_twins
from .still import UP_FT, from_above, full_pits, gets_to, still_ground, way_out

FT_PER_MI = 5280.0
RIVER, REACH = "River", "Below dam"
MAX_POINTS = 450  # HEC-RAS takes 500 points a section
MAX_HTAB = 100  # and 100 levels in the table of its hydraulic properties
MAX_N = 18  # and 20 changes of Manning's n
SIDE_FT = 5000.0  # how far up a side valley the river's flood is followed
TURN = math.radians(35.0)  # so much a section may stand off square to the valley where the valley bends
NEAR_SHARE = 0.35  # one of two sections that cross goes where that is nearer to the stream than this share of its length to that side
BACK_SHARE = 0.25  # the stream runs in a loop where the way down the valley is less than this share of the way along the stream
BANK_FT = 0.5  # behind a bank inside a cross section the water is drawn lower than across the valley where it stands so much lower
SPREAD = 1.0  # HEC's manual: a flood gathers at 1 foot to the side per foot down the valley, and spreads at 1 to 1 at the most
MOUTH_FT = 1000.0  # the water beside the river comes from at least so much of it
CALM = "still_lasts"  # in the cache of a run: HEC-RAS stayed unstable, so no still ground of the model switches on (ras_model._run_1d)
SWITCHES = "still_switches"  # and there: at how many sections of the model it does
OPEN_WEIRS = "open_roads_as_weirs"  # and there: how many open roads of the model stand as weirs between two sections
ALONG = "open_roads_as_sections"  # and there: HEC-RAS stayed unstable with them, so each is a section along its top
OVER_LOOK_FT = 2.0  # how much higher than in the first look the flood may stand in the end, for the ground it covers
OVER_LOW_FT = 1.0  # the finite volume solution stands this much above the river's own level at the most, where the bed drops
BEHIND_FT = 200.0  # still ground at least this wide is looked at once more: the flood can get there from further up the valley
AGAIN_FT, BANKS_FT = 40.0, 120.0  # a second crossing of the stream lies at least so far from the first one's banks; its own banks are looked for so far to each side
TAKEN = 0.03  # of the reservoir's storage: from there on the user hears about low ground that is full before the flood
SCOUR_FT = 2640.0  # how far below the dam the channel may be cut down to the streambed
FOOT_FT = 250.0  # the ground at the foot of the dam is the lowest this far below the first section
POUR_FT = 150.0  # so far below the first section the ground is cleared for the breach: the foot of the dam can still lie there, with a narrow channel through it
WATER_FT, TIMES_THE_CURVE = 0.5, 2.0  # water in the lidar is level to so much; it counts as the stream so many times the width of the nationwide curve to each side
NEXT_VALLEY_FT = 2.0  # ground this much lower than the stream's own bed belongs to another valley
SAME_WATER = 1.0, 0.5  # unless the flood of the look before stands there too, at most so many feet lower and over so much of that ground: then it gets behind the ridge from further up or down the valley
LEVEL_FT = 0.1  # water in the lidar is as level as this from bank to bank
HANGS_FT, HANGS_FAR_FT = 2.0, 300.0  # unless the ground falls to it from the stream's line without a ridge, no further away than this: see `where_the_bed_is`
FALL_FT = 150.0  # the slope of the bed at a place is that over so far up and down the stream, so that a sudden drop gets sections on both sides
WIDER = 0.25  # from there on the distance between sections grows by this share of the way
COVER_FT, BESIDE_FT = 2.0, 400.0  # ground on the stream's line this much higher than its bed within so far above and below: a farm road over a culvert, the deck of a footbridge, the yard over a covered stretch, or a
# narrow channel that the lidar's cells miss
OWN_FT = 300.0  # so far up and down the stream from where its distance puts it the place of a section is looked for
CLEAR_FT = 300.0  # from the section along a road bank to the next ones: between sections close together and unlike each other HEC-RAS swung to 7 times the flow
STUB_FT = 20.0  # length of the two sections in the reservoir. They hold its water too, so that is taken off the storage area's curve.
ACROSS_FT = 22.0  # from the lower one of them to the first section below the dam, in the file. A quarter of it belongs to the reservoir in the solver's cells. With the real distance to the foot of
# the dam (100 to 400 ft) the sections hold more than a small reservoir has near its bottom, and the flood a mile below a dam in Arkansas came out up to 12% too large. At 12 ft it is unstable.
BEHIND_TIMES = 1.5  # the first section below the dam or a road gets another one close behind it, unless the next one is no more than so many times as far away as the structure is long: see `close_behind`
# So does the last one above an open road that is a weir in the model, close above it: see `close_above`
NEXT_KEEPS = 0.7  # it is as wide as the first one when the section after it, which ends short of it, keeps so much of its way to the first one's line
ENDED = 0.7  # the fill of a road has ended where the valley has so much of the room for the water that it has anywhere further on, as far as the section may stand
LACKS_FT = 5.0  # of a road's crest: what its lower line may lack against the upper one
CREST_POINTS = 25  # for the part that it lacks
OVER_GROUND_FT = 0.2  # a road stands at least this much over the ground of its section. Where the two lines run into one, HEC-RAS can put two points at the same place and refuse the model.
UNDER_CREST_FT, LOW_PART_FT = 1.0, 3.0  # the ground right above an open road lies so far under its opening, where the opening is no higher than this over its lowest place: see `room_above`
HOLDS_FT = 1.0  # a road whose lowest place is less than this above the bed of the stream on either side holds no water back
FALLS_FT = 3.0  # unless the ground above it lies so much higher than below it: then that is a pond, full to the top of the road or of the dam
LEAD_WIDTHS = 5.0  # for the same reason the sections in the reservoir are deep only in front of the breach, this many times as wide as it


@dataclass
class Section:
    s: float  # feet down the river from the dam's centerline
    rs: str  # HEC-RAS river station: feet above the downstream end
    line: np.ndarray  # left end, right end, looking downstream
    mid: float  # station on the line where the stream crosses
    sta: np.ndarray
    z: np.ndarray
    banks: tuple[float, float]
    n: list[tuple[float, float]]  # (from station, Manning's n)
    lengths: tuple[float, float, float] = (0.0, 0.0, 0.0)  # to the next section: left overbank, channel, right overbank
    ineffective: list[tuple[float, float, float]] = field(default_factory=list)  # (from, to, holds still water up to this elevation and carries flow above it), see still.py
    open_end: tuple[bool, bool] = (False, False)  # the ground there is lower than the section should reach
    bank: bool = False  # it runs along the top of a road or railroad bank
    loss: Optional[tuple[float, float]] = None  # (expansion, contraction) for unsteady flow, as shares of the change in velocity head
    lasts: bool = False  # its still ground never carries flow itself, only the water above that elevation does: beside and along roads, and right below the dam
    side: Optional[np.ndarray] = None  # (width, ground) of the side valleys beside it: they hold water but carry none
    crest: Optional[np.ndarray] = None  # (width, level) of the part of a road's crest that has no room in this section below it, see `rest_of_crest`
    behind: bool = False  # it stands close behind the first section below the dam or a road, see `close_behind`
    above: bool = False  # it stands close above the last section before an open road, see `close_above`
    theirs: Optional[object] = None  # taken from FEMA's own model: their_model.TheirSection
    table: Optional[tuple] = None  # the highest water and the largest flow for HEC-RAS's table of the study's bridge below it, and road_tables.Given for each structure there whose table the model gives

    @property
    def low(self) -> float:
        return float(self.z.min())

    @property
    def bed(self) -> float:
        """The stream's bed. Other ground can lie lower: beside it on a plain, or where the section ends in the next valley."""
        a, b = self.banks
        return float(np.r_[np.interp(self.mid, self.sta, self.z), self.z[(self.sta >= a) & (self.sta <= b)]].min())

    @property
    def at(self) -> np.ndarray:
        if len(self.line) > 2:
            p = LineString(self.line).interpolate(self.mid / max(float(self.sta[-1]), 1e-9), normalized=True)
            return np.array([p.x, p.y])
        a, b = self.line[0], self.line[-1]
        return a + (b - a) * self.mid / max(np.hypot(*(b - a)), 1e-9)


@dataclass
class Scene1D:
    title: str
    river_line: np.ndarray  # the reach, crossing each section once
    sections: list[Section]  # the first two stand in the reservoir
    dam_rs: str
    pool_polygon: np.ndarray
    elev_volume: list[tuple[float, float]]
    dam_line: np.ndarray
    dam_profile: list[tuple[float, float]]
    dam_width_ft: float
    dam_coef: float
    dam_dist_ft: float  # from the last section in the reservoir to the upstream edge of the crest
    outlet_line: np.ndarray
    outlet_slope: float
    pilot_cfs: float
    inflows: list[Inflow] = field(default_factory=list)  # name: the river station of the section they enter at
    htab_ft: float = 0.5
    cell_ft: float = 300.0  # the spacing of the sections
    nodes: list = field(default_factory=list)  # roads with a structure between two sections: road_files.Node
    past: Optional[Polygon] = None  # the ground beyond the lower end of the model
    outlet_level: Optional[float] = None  # the water level that stays at the lower end, like the sea's; None: normal depth on outlet_slope
    falls: dict[str, dict] = field(default_factory=dict)  # by flood: the weirs (falls.Weir) that its own geometry has at steep falls of the ground, by the river station above each
    no_own: set = field(default_factory=set)  # the river stations of roads at which it did not help to give HEC-RAS the road's table (road_tables.Given)

    @property
    def valley(self) -> list[Section]:
        return self.sections[2:]

    @property
    def cells(self) -> np.ndarray:
        return np.array([x.at for x in self.valley])

    @property
    def perimeter(self) -> np.ndarray:
        """The ground the sections cover."""
        g = shapely.unary_union([between(a, b) for a, b in zip(self.valley[:-1], self.valley[1:])])
        g = max(getattr(g, "geoms", [g]), key=lambda q: q.area)
        return np.array(g.exterior.coords)[:-1]


def between(a: Section, b: Section) -> Polygon:
    """The ground between two sections."""
    q = Polygon([a.line[0], a.line[-1], b.line[-1], b.line[0]])
    return q if q.is_valid else Polygon(shapely.convex_hull(shapely.union_all([LineString(a.line), LineString(b.line)])).exterior)


# ------------------------------------------------------------------ the sections


def spacing(depth_ft: float, slope: float) -> float:
    """Samuels (1989): sections no further apart than 0.15 of the depth over the bed slope; and close enough for a sudden wave (100 to 500 ft)."""
    x = 0.15 * max(depth_ft, 1.0) / max(slope, 1e-5)
    return float(np.clip(round(x / 50) * 50, 100, 500))


def places(end: float, first: float, step: float, keep_off: list[float], results_at: list[float] = (), gap: float = 75.0, on: list[float] = (),
           closer: Optional[Callable[[float], float]] = None) -> np.ndarray:
    """Distances below the dam for the sections: close together at the dam, then every `step`, none beside or on the banks of `keep_off`. The one
    nearest to each place where results are reported moves there. The banks of `on` get one each, with none close beside it. closer: how far the next section may be at a place, where that is
    less than `step`."""
    own = lambda s: min(step, closer(s)) if closer else step  # noqa: E731
    out, d = [first], min(step, 100.0)
    while out[-1] + d < end - 0.5 * own(end):
        out.append(out[-1] + d)
        d = min(own(out[-1]), d * 1.25)
    out.append(end)
    taken = {0, len(out) - 1}
    for s in results_at:
        i = int(np.argmin(np.abs(np.array(out) - s)))
        if i not in taken and out[i - 1] + 90.0 < s < out[i + 1] - 90.0:
            out[i] = float(s)
            taken.add(i)
    keep = [s for i, s in enumerate(out) if i in (0, len(out) - 1) or not (any(abs(s - k) < gap for k in keep_off) or any(abs(s - k) < CLEAR_FT for k in on))]
    return np.unique(np.r_[keep, list(on)])


def lowest(v: "Valley", first: float, end: float) -> tuple[np.ndarray, np.ndarray]:
    """(places down the river 25 ft apart, the lowest ground within 40 ft of the stream at each)."""
    s = np.arange(first, end + 1.0, 25.0)
    p = np.array([v.stream_at(x)[0] for x in s])
    round_it = [(a, b) for a in range(-40, 41, 10) for b in range(-40, 41, 10)]
    z = np.array([v.ground.at(p + np.array(k, float)) for k in round_it])
    return s, np.where(np.isnan(z), np.inf, z).min(axis=0)


def covers(v: "Valley", first: float, end: float) -> tuple[np.ndarray, np.ndarray]:
    """(places down the river, how far the lowest ground of a section there stands over the stream's bed above it and below it). Near the lower end only the bed above it is known, and no stream runs uphill."""
    s, low = lowest(v, first, end)
    if not np.isfinite(low).all():
        return s, np.zeros(len(s))
    n = int(BESIDE_FT / 25.0)
    above = np.array([low[max(i - n, 0):max(i - 1, 1)].min() for i in range(len(s))])  # `lowest` looks 40 ft ahead, over a drop
    below = np.array([low[i:i + n + 1].min() if i + n < len(s) else -np.inf for i in range(len(s))])
    p, a = np.array([v.stream_at(x)[0] for x in s]), np.array([v.heading(x) for x in s])
    z = np.array([v.ground.at(p + t * np.column_stack([-np.sin(a), np.cos(a)])) for t in range(-60, 61, 10)])
    return s, np.where(np.isnan(z), np.inf, z).min(axis=0) - np.maximum(above, below)


def lower_end(v: "Valley", first: float, end: float) -> float:
    """Where the model ends: at `end`, or up to 400 ft above it where something covers the stream there."""
    s, over = covers(v, first, end)
    return float(s[np.flatnonzero(over <= 0.5 * COVER_FT)[-1]]) if over[-1] > COVER_FT else end


def on_the_bed(v: "Valley", at: np.ndarray, stay: Container[float] = (), keep_off: list[float] = (), gap: float = 75.0) -> np.ndarray:
    """The places of the sections, without those where something covers the stream: a farm road over a culvert, a footbridge, the yard of a mill. No list of roads has them, and a section there would make its high ground the
    bed for half the way to the next ones. Each goes to the nearest place where the lidar shows the stream. stay: the sections at roads, which have places of their own; keep_off: other crossings."""
    (s, over), out = covers(v, float(at[0]), float(at[-1])), [float(x) for x in at]
    clear = (over <= 0.5 * COVER_FT) & np.array([all(abs(x - k) >= gap for k in keep_off) and all(abs(x - k) >= CLEAR_FT for k in at if k in stay) for x in s])
    for i in range(1, len(out) - 1):
        if out[i] in stay or np.interp(out[i], s, over) <= COVER_FT:
            continue
        free = s[clear & (s > out[i - 1] + 0.35 * (out[i] - out[i - 1])) & (s < out[i + 1] - 0.35 * (out[i + 1] - out[i]))]
        if len(free):
            out[i] = float(free[np.argmin(np.abs(free - out[i]))])
    return np.array(out)


def closer(v: "Valley", first: float, end: float, step: float, least: float, swung: Sequence[tuple[float, float]] = ()) -> Callable[[float], float]:
    """How far apart the sections may stand at each place: Samuels' rule with the depth and the slope of the bed there, no less than `least`. Where a stream drops over the bank of a large river,
    the flow of a flood swings between two sections 500 ft apart, one above and one below the drop, and the water above it stands too high. The depth is that of the largest flood.
    swung: from where to where the flow of a smaller one swung in a run, so that they stand as close as they may there."""
    s, low = lowest(v, first, end)
    bed = np.minimum.accumulate(low)  # a road or a leftover bank across the stream is no drop
    k = int(FALL_FT / 25.0)
    fall = (np.r_[np.full(k, bed[0]), bed[:-k]] - np.r_[bed[k:], np.full(k, bed[-1])]) / (2 * FALL_FT) if len(s) > k and np.isfinite(bed).all() else np.zeros(len(s))
    deep = np.maximum(v.water.at(s) - bed, 1.0) if v.water is not None else np.interp(s, v.k, v.depth)
    own = np.clip(0.15 * deep / np.maximum(fall, 1e-5), min(least, step), step)
    for lo, hi in swung:
        own[(s >= lo) & (s <= hi)] = min(least, step)
    for i in range(1, len(own)):  # from there they stand wider and wider again
        own[i] = min(own[i], own[i - 1] + WIDER * 25.0)
    for i in range(len(own) - 2, -1, -1):
        own[i] = min(own[i], own[i + 1] + WIDER * 25.0)
    return lambda x: float(np.interp(x, s, own))


@dataclass
class Water:
    """What a first run shows of the largest flood: how high it stands along the river, the ground past the end of the terrain that it may run on to, with what the look before it asked for, and how much water it can lose
    over the ground beside the river."""
    s: np.ndarray
    top: np.ndarray
    beyond: Polygon = Polygon()
    stays: Optional[spill.Stays] = None
    run: Optional[tuple] = field(default=None, repr=False)  # the model of that run and its plan (S2.Built, ras1d_run.Plan)
    over: object = field(default=None, repr=False)  # its water over the ground (ras1d_run.Depth1D), once somebody asks

    def at(self, s) -> np.ndarray:
        return np.interp(s, self.s, self.top)

    def on(self, p: np.ndarray) -> np.ndarray:
        """How high it stands at places in the valley and beside it, nan where none gets to."""
        if self.over is None and self.run is not None:
            from .ras1d_run import Depth1D

            b, pl = self.run
            self.over = Depth1D(pl, b.ground, b.scene, b.tide)
        if self.over is None:
            return np.full(len(p), np.nan)
        z = self.over.surface(p)
        return np.where(z > self.over.ground.at(p), z, np.nan)

    @classmethod
    def of(cls, b: S2.Built, pl, last: Optional["Water"] = None) -> "Water":
        """pl: the run (ras1d_run.Plan), last: what the look before it showed."""
        v, most = b.scene.valley, stays_of(pl, b.scene.valley)
        beyond = past_the_terrain(v, pl.top + OVER_LOOK_FT, b.ground, b.scene.past, b.scene.dam_line, most)
        return cls(np.array([x.s for x in v]), pl.top, shapely.union(beyond, last.beyond) if last is not None else beyond, most, (b, pl))


def stays_of(pl, v: list[Section]) -> spill.Stays:
    """How much water a flood can lose over the ground beside the sections. pl: the run (ras1d_run.Plan)."""
    return spill.Stays.of([x.s for x in v], pl.t_hr, pl.wse, pl.face_flow)


@dataclass
class Valley:
    """Where a section at any distance below the dam should be: on the stream, square to the valley, up to a height on both sides."""
    river: np.ndarray
    channel: np.ndarray  # the stream's line in the lidar
    secs: list[dict]
    ground: G.Ground
    rise: float  # how far above the screening flood the sections reach, as a share of its depth
    room: float
    more: float = 1.0  # how much further than that they may go for high ground
    water: Optional[Water] = None  # of a first run: used instead of the screening flood

    def __post_init__(self):
        self.sta = DS._stations(self.river)
        self.csta = DS._stations(self.channel)
        self.on_river = np.maximum.accumulate(DS.project(self.channel, self.river, self.sta)[0])
        self.k = np.array([x["station_ft"] for x in self.secs], float)
        self.half = {side: np.array([x[f"{side}_ft"] for x in self.secs], float) for side in ("left", "right")}
        self.depth = np.array([x["depth_ft"] for x in self.secs], float)

    def stream_at(self, s: float) -> tuple[np.ndarray, float]:
        """(point on the stream, distance along the stream) at a distance down the river."""
        u, i = np.unique(self.on_river, return_index=True)
        c = float(np.interp(s, u, self.csta[i]))
        return np.array([np.interp(c, self.csta, self.channel[:, 0]), np.interp(c, self.csta, self.channel[:, 1])]), c

    def along(self, p: np.ndarray, s: float) -> float:
        """Distance along the stream of the place p of a section at a distance down the river. Where the map has a loop that the lidar doesn't, or the other way round, one distance down the river
        stands for hundreds of feet of stream."""
        same = np.flatnonzero(np.abs(self.on_river - s) <= 1.0)
        c = self.stream_at(s)[1]
        lo, hi = (min(c, self.csta[same[0]]), max(c, self.csta[same[-1]])) if len(same) else (c, c)
        k = np.flatnonzero((self.csta >= lo - OWN_FT) & (self.csta <= hi + OWN_FT))
        return float(DS.project(np.asarray(p, float)[None], self.channel[k], self.csta[k])[0][0]) if len(k) > 1 else c

    def heading(self, s: float) -> float:
        """The valley's direction: the chord between the places a valley width away from here, up and down the river, so that loops of the stream do not count."""
        h = float(np.clip(np.interp(s, self.k, self.half["left"] + self.half["right"]), 500.0, 1500.0))
        far = np.hypot(*(self.river - np.array([np.interp(s, self.sta, x) for x in self.river.T])).T) >= h
        up, down = np.flatnonzero(far & (self.sta < s)), np.flatnonzero(far & (self.sta > s))
        a, b = min(self.sta[up[-1]] if len(up) else 0.0, max(s - h, 0.0)), max(self.sta[down[0]] if len(down) else self.sta[-1], min(s + h, self.sta[-1]))
        p, q = (np.array([np.interp(x, self.sta, y) for y in self.river.T]) for x in (a, b))
        return math.atan2(*(q - p)[::-1])

    def reach(self, p: np.ndarray, angle: float, s: float, most: tuple[float, float] = (math.inf, math.inf)) -> tuple[np.ndarray, np.ndarray, bool, bool]:
        """(offsets, ground) of the section through p, + to the left; and whether each end stays under the height it should reach. most: how far it may go to the left and right; one that
        ends there gets a wall of that height."""
        left = np.array([-math.sin(angle), math.cos(angle)])
        deep = float(np.interp(s, self.k, self.depth))
        step = max(self.ground.step, 5.0)
        near = np.arange(-60.0, 61.0, step)
        z = self.ground.at(p + near[:, None] * left)
        bed = float(np.nanmin(z)) if np.isfinite(z).any() else math.nan  # past the end of the terrain, where no section will stand
        if self.water is not None:
            deep = max(float(self.water.at(s)) - bed, 1.0)
        top = bed + deep + max(self.rise * deep, 5.0)
        ends, low, cut = [], [], []
        for sign, side, limit in ((1, "left", most[0]), (-1, "right", most[1])):
            t = np.arange(0.0, self.more * (1.5 * float(np.interp(s, self.k, self.half[side])) + self.room) + step, step)
            z = self.ground.at(p + sign * t[:, None] * left)
            gone = np.flatnonzero(np.isnan(z))
            z = z[:gone[0]] if len(gone) else z
            above = z >= top
            run = np.flatnonzero(above[:-3] & above[1:-2] & above[2:-1] & above[3:]) if len(z) > 4 else np.array([], int)
            k = int(run[0]) + 1 if len(run) else len(z) - 1
            other = np.flatnonzero(z[:k + 1] < bed - NEXT_VALLEY_FT)
            ridge = int(np.argmax(z[:other[0]])) if len(other) else 0
            shut = bool(ridge) and z[ridge] > bed + deep + 0.5  # the flood stays on this side of it, but HEC-RAS would fill the ground behind it too
            if shut and self.water is not None:
                # In Iowa the shoulder of a road's bank stood half a foot over the flood below that road, 120 ft beside the river, and the plain behind it 2 ft lower than the river. The section ended there, 270 ft wide in
                # a valley of 1,800. The flood came over the road further out, and with no room for it in the model it stood 7 ft higher above the road than in 2D
                behind = ridge + np.flatnonzero(z[ridge:k + 1] < bed + deep)
                shut = np.mean(self.water.on(p + sign * t[behind, None] * left) > bed + deep - SAME_WATER[0]) < SAME_WATER[1]
            k = max(ridge if shut else k, 1)
            cut.append(t[k] > limit + step)
            ends.append(sign * t[max(int(limit / step), 1) if cut[-1] else k])
            low.append(not len(run) and not shut and not cut[-1])
        off = np.arange(ends[0], ends[1] - step / 2, -step)
        z = self.ground.at(p + off[:, None] * left)
        for i in (0, -1):
            z[i] = max(z[i], top) if cut[i] else z[i]
        return off, z, low[0], low[1]


def reach_beside(v: Valley, p: np.ndarray, angle: float, s: float, above: np.ndarray, most: tuple[float, float] = (math.inf, math.inf)) -> tuple[np.ndarray, np.ndarray, bool, bool]:
    """Valley.reach for a section along the top of a road. The road can stand higher than the flood beside its opening and run low further out, so the section goes at least as far as the valley does just above the
    road. above: the stream there."""
    left = np.array([-math.sin(angle), math.cos(angle)])
    t, z, *low = v.reach(p, angle, s, most)
    by = float((above - p) @ left)
    t2, z2, *low2 = v.reach(above, angle, s - float(np.hypot(*(above - p))), (most[0] - by, most[1] + by))
    step = max(v.ground.step, 5.0)
    wider = (t2[0] + by > t[0] + step, t2[-1] + by < t[-1] - step)
    if not any(wider):
        return t, z, low[0], low[1]
    off = np.arange(t2[0] + by if wider[0] else t[0], (t2[-1] + by if wider[1] else t[-1]) - step / 2, -step)
    ground = v.ground.at(p + off[:, None] * left)
    for i, far in ((0, wider[0]), (-1, wider[1])):
        if not (low2 if far else low)[i]:  # the edge of the valley
            ground[i] = np.fmax(ground[i], (z2 if far else z)[i])
    return off, ground, (low2 if wider[0] else low)[0], (low2 if wider[1] else low)[1]


def along_the_top(v: Valley, p: np.ndarray, ang: float, t: np.ndarray, z: np.ndarray, crest: np.ndarray) -> np.ndarray:
    """The ground of a bank section with the road's own profile, taken along its crest, because roads are seldom straight. The opening at the stream is part of it."""
    x, level, _ = banks.profile(v.ground, crest)
    at = shapely.get_coordinates(shapely.line_interpolate_point(LineString(crest), x)) - p
    u = np.maximum.accumulate((at @ np.array([math.sin(ang), -math.cos(ang)])))  # to the right, as the crest runs
    ok = np.isfinite(level)
    road = np.interp(-t, u[ok], level[ok], left=np.nan, right=np.nan)
    return np.where(np.isfinite(road), road, z)


def over_the_beach(way: Optional[np.ndarray], p: np.ndarray, ang: float, t: np.ndarray, z: np.ndarray, step: float) -> np.ndarray:
    """The ground of the last section, raised to the crest of the beach between it and the open water, as the flood has to get over it: at a dam in Rhode Island it stands 8 to 10 ft over the sea in front of a
    marsh that lies at the sea's level. way: shore.beach."""
    if way is None:
        return z
    here = (way[:, :2] - p) @ np.array([-math.sin(ang), math.cos(ang)])
    crest = np.array([np.min(way[np.abs(here - x) <= step, 2], initial=np.inf) for x in t])
    return np.fmax(z, np.where(np.isfinite(crest), crest, -np.inf))


def poured_out(sta: np.ndarray, z: np.ndarray, c: float, floor: float, half: float, slope: float) -> tuple[np.ndarray, np.ndarray]:
    """A section at the foot of the dam as the breach leaves it: the breach goes on through whatever is left of the dam there. Otherwise the flood stands behind that sill, and the flow
    through the breach swings once the reservoir is nearly empty. What a section ends at stays, a hill or another section: below a dam in Alabama (AL01079) the breach is nearly as wide as the way to the side of the
    valley, and the flood stood 37 ft above the end of the section."""
    s = np.unique(np.r_[sta, [x for x in (c - half, c + half) if sta[0] < x < sta[-1]]])
    down = np.minimum(np.interp(s, sta, z), floor + np.maximum(np.abs(s - c) - half, 0.0) / max(slope, 0.1))
    down[[0, -1]] = z[[0, -1]]
    return s, down


def water_at(sta: np.ndarray, z: np.ndarray, c: float) -> tuple[float, float]:
    """From where to where the water lies that the lidar saw at the stream: level ground on both sides of its lowest point."""
    i = int(np.argmin(np.abs(sta - c)))
    level = z <= z[i] + WATER_FT
    a, b = i, i
    while a > 0 and level[a - 1]:
        a -= 1
    while b < len(z) - 1 and level[b + 1]:
        b += 1
    return float(sta[a]), float(sta[b])


def middle_of_the_channel(sta: np.ndarray, z: np.ndarray, at: float, width: float) -> float:
    """The lowest ground close to the stream's line (at). Water is level in the lidar, as on a wide river, a pond or a marsh. There the channel lies at that line, or as close to it as it has room in the water. Of all the places as
    low as each other the first one was once taken, up to the channel's whole width beside the stream."""
    near = np.flatnonzero(np.abs(sta - at) <= max(width, 40.0))
    low = z <= z[near].min() + LEVEL_FT
    i = near[low[near]][np.argmin(np.abs(sta[near[low[near]]] - at))]
    dry = np.flatnonzero(~low)
    a, b = (dry[dry < i].max(initial=-1) + 1), (dry[dry > i].min(initial=len(z)) - 1)
    return float(np.clip(at, sta[a] + width / 2, sta[b] - width / 2)) if sta[b] - sta[a] > width else float(sta[a] + sta[b]) / 2


def where_the_bed_is(sta: np.ndarray, z: np.ndarray, c: float) -> float:
    """The station of the stream's bed: c, the lowest ground at its line, or a place beside it that the ground falls on to. Where a creek comes out into a larger river, a section still has the creek's line on the river's bank,
    while its lowest ground is the river's bed. At a dam in West Virginia the channel stood 5 ft over that bed, which counted as low ground behind a ridge. The river's everyday flow found no way on over 250 ft of still ground, and
    HEC-RAS's finite volume solver emptied that place below nothing every two minutes and put 97,500 cubic feet of water that does not exist into the lake each time."""
    i = low = int(np.argmin(np.abs(sta - c)))
    for way in (range(i, -1, -1), range(i, len(sta))):
        for k in way:
            if z[k] > z[i] + 0.25 or abs(sta[k] - c) > HANGS_FAR_FT:
                break
            low = k if z[k] < z[low] else low
    return float(sta[low]) if z[low] < z[i] - HANGS_FT else c


def way_out_of_the_cut(sections: Sequence[tuple[float, np.ndarray, np.ndarray, tuple[float, float]]]) -> float:
    """The lowest level that the stream comes down to in the farther half of the stretch where its channel may be cut (SCOUR_FT), or right behind it. A channel that is cut deeper is a trench without a way out. sections: how far
    each stands below the first one, its stations, levels and banks.

    The height on record often counts the foundation, and a lake or a river can stand right below the dam. So at 15 of 136 dams the valley doesn't come down to the streambed on record within half a mile. There the channel was once cut
    to it all the same, up to 35 ft deeper than the valley after it, and below six of them the model stood 2.8 ft lower in that half mile than FEMA's levels, in the middle of 40 sections. It is 0.4 ft now."""
    lows = [(s, float(z[on].min())) for s, sta, z, b in sections if (on := (sta > b[0]) & (sta < b[1])).any()]
    n = sum(s <= SCOUR_FT for s, _ in lows)
    return min((z for s, z in lows[:n + 1] if s > SCOUR_FT / 2), default=-math.inf)  # a hollow at the foot of the dam is no way out


def valley_floor(val: Valley, lines: Sequence[tuple[float, np.ndarray, float]], past: float, half: float) -> float:
    """The level of the valley floor where the foot of the dam has ended: the middle level of the ground as wide as the breach, the lower one of the next two sections below `past`."""
    out = []
    for s, q, ang in [x for x in lines if x[0] > past][:2]:
        t, z, *_ = val.reach(q, ang, s)
        near = np.isfinite(z) & (np.abs(t) <= max(half, 40.0))
        if near.any():
            out.append(float(np.median(z[near])))
    return min(out, default=-math.inf)


def slot(sta: np.ndarray, z: np.ndarray, c: float, over: float, widest: float) -> Optional[tuple[float, float]]:
    """The edges of the opening in a bank, 0.6 of the way up to where water runs over it. None when it is wider than `widest`: then ground beside the
    stream lies in the opening too."""
    k = int(np.argmin(np.abs(sta - c)))
    dry = z >= z[k] + 0.6 * (over - z[k])
    if dry[k] or not dry[:k].any() or not dry[k:].any():
        return None
    a, b = float(sta[k - int(np.argmax(dry[k::-1]))]), float(sta[k + int(np.argmax(dry[k:]))])
    return (round(a, 1), round(b, 1)) if b - a <= widest else None


def cut_lines(v: Valley, at: np.ndarray, fixed: Optional[dict] = None) -> list[tuple[float, np.ndarray, float]]:
    """(distance, point on the stream, direction of the valley) of each section.

    A section stands square to the valley. In a bend neighbours would cross on its inner side, so the direction changes along the stream no faster than the length of the sections allows, up to TURN
    from the valley's own. What still crosses ends short of the crossing (see short_of_crossing), and a section goes only where that is close to the stream.
    fixed: distance -> (point, direction) of the sections along a road, which stay as they are. At 14 of 68 blocked roads they once went, and with them the road."""
    fixed = fixed or {}
    at = asked = np.asarray(at, float)
    road = np.array([s in fixed for s in at])
    P = np.array([fixed[s][0] if s in fixed else v.stream_at(s)[0] for s in at])
    own = np.unwrap([v.heading(s) for s in at])
    own = np.array([a + (fixed[s][1] - a + math.pi) % (2 * math.pi) - math.pi if s in fixed else a for s, a in zip(at, own)])
    k = _down_the_valley(P, at, own, road)
    at, road, P, own = at[k], road[k], P[k], own[k]

    def lines(ang):
        return list(zip(at.tolist(), P, ang.tolist()))

    def reach(ang):
        off = [v.reach(p, a, s)[0] for s, p, a in lines(ang)]
        return np.array([(t[0], -t[-1]) for t in off])

    while True:
        flood = np.column_stack([np.interp(at, v.k, v.half[side]) for side in ("left", "right")]) + 100.0
        ang = own
        for _ in range(4):  # the length of a section changes with its direction
            wide = np.minimum(side_limits(lines(ang), reach(ang)), flood).max(axis=1)
            way = np.column_stack([np.cos(ang), np.sin(ang)])
            down = np.maximum(((P[1:] - P[:-1]) * (way[1:] + way[:-1])).sum(axis=1) / 2, 10.0)
            free = np.r_[0.0, np.cumsum(0.8 * down / np.maximum(np.maximum(wide[1:], wide[:-1]), 50.0))]
            free = np.abs(free[:, None] - free)  # so much the directions of two sections may differ without a crossing
            new = ((own - free).max(axis=1) + (own + free).min(axis=1)) / 2
            if road.any():
                low, high = (own[road] - free[:, road]).max(axis=1), (own[road] + free[:, road]).min(axis=1)
                new = np.where(low <= high, np.clip(new, low, high), (low + high) / 2)
            ang = np.where(road, own, np.clip(new, own - TURN, own + TURN))
        likes, stays = reach(ang), road.copy()
        stays[[0, -1]] = True
        while True:
            ends = side_limits(lines(ang), likes)
            count = np.zeros(len(at))
            for q in _crossings(lines(ang), ends):
                for i, side, t in q:
                    count[i] += not stays[i] and t < NEAR_SHARE * ends[i, side]
            if not count.any():
                break
            k = np.delete(np.arange(len(at)), int(np.argmax(count)))
            at, road, P, own, ang, likes, stays = at[k], road[k], P[k], own[k], ang[k], likes[k], stays[k]
        k = _down_the_valley(P, at, ang, road, 0.0)  # the turns can have put one behind the other
        if len(k) == len(at):
            break
        at, road, P, own = at[k], road[k], P[k], own[k]
    out = _between(v, lines(ang), asked)
    while len(out) > len(at):
        ends = side_limits(out, np.array([(t[0], -t[-1]) for t in (v.reach(p, a, s)[0] for s, p, a in out)]))
        gone = {i for q in _crossings(out, ends) if any(t < NEAR_SHARE * ends[i, side] for i, side, t in q) for i, *_ in q if out[i][0] not in at}
        if not gone:
            break
        out = [x for i, x in enumerate(out) if i not in gone]
    return out


def close_behind(v: Valley, lines: list[tuple[float, np.ndarray, float]], long: dict[float, float]) -> tuple[list[tuple[float, np.ndarray, float]], set[float]]:
    """The sections with one more close behind the first one below the dam and below each road, and the places of the new ones. long: place of such a first section -> length of the stretch across the structure.

    HEC-RAS's finite volume solver lets the water start from rest behind a structure. It takes the acceleration from the stretch across the structure (L1) and applies it to the next one too (L2): that costs about
    1 + L2 / L1 velocity heads, where one at most is right. The finite difference solver does not do it. With 22 ft across a dam in Nebraska and 322 ft to the next section the water right below it stood 2.3 ft too
    high, and the breach let a tenth less through. With the next section as near as the structure is long two velocity heads are left, a few inches there.

    The new one stands parallel to the first, and so it is as wide: what the water gains between the two also counts for the whole of the long stretch after them. In Minnesota the stream turns by 33 degrees behind a
    blocked road. A section turned a little that way too met the road's line after half its width, the water had to go from 4 to 8 ft/s within 35 ft, and it stood a foot too high. Now the section after it ends short
    of it. Where that one stands too near for it, the new one takes a direction between the two, and crosses neither."""
    out, new = [], set()
    for here, after in zip(lines, [*lines[1:], None]):
        out.append(here)
        far = long.get(here[0], 0.0)
        if after is not None and 0.0 < BEHIND_TIMES * far < after[0] - here[0]:
            out.append(_one_more(v, here, after, far))
            new.add(out[-1][0])
    return out, new


def close_above(v: Valley, lines: list[tuple[float, np.ndarray, float]], long: dict[float, float]) -> tuple[list[tuple[float, np.ndarray, float]], set[float]]:
    """The sections with one more close above the last one before each open road, and the places of the new ones. long: place of such a last section -> how far above it.

    HEC-RAS's finite volume solver holds the water between two sections at one level. An inline structure gets its water by the level of the whole stretch that ends right above it, so by the level halfway up to the
    section before. At Jones Mill Road below Lake Needwood that section stood 800 ft away and the creek 1.5 ft higher: the weir let 128 cfs through where the creek brought 56. The few feet between the last section
    and the weir ran dry within 18 seconds, and HEC-RAS stopped with "1D Solution went unstable". Below a dam in Pennsylvania the creek falls by 42 ft on the 530 ft to a highway. With a stretch right above the road
    that is as short as the road is wide, the weir sees the level at the road."""
    out, new = [], set()
    for before, here in zip([None, *lines[:-1]], lines):
        far = long.get(here[0], 0.0)
        if before is not None and 0.0 < BEHIND_TIMES * far < here[0] - before[0]:
            out.append(_one_more(v, here, before, -far))
            new.add(out[-1][0])
        out.append(here)
    return out, new


def _one_more(v: Valley, here: tuple[float, np.ndarray, float], other: tuple[float, np.ndarray, float], far: float) -> tuple[float, np.ndarray, float]:
    """A section `far` feet from this one towards the other one, up the stream if negative."""
    (s, q, a), (s1, q1, a1) = here, other
    way, gap = math.copysign(1.0, far), abs(far)
    at = _stream_beside(v.channel, q, a, far)
    if gap > (1.0 - NEXT_KEEPS) * way * float((q1 - q) @ [math.cos(a), math.sin(a)]) or way * float((q1 - at) @ [math.cos(a1), math.sin(a1)]) < gap:
        t = far / (s1 - s)
        a += t * ((a1 - a + math.pi) % (2 * math.pi) - math.pi)
        at = _stream_beside(v.channel, q + t * (q1 - q), a, 0.0)
    return s + far, at, a


def _between(v: Valley, lines: list[tuple[float, np.ndarray, float]], asked: np.ndarray) -> list[tuple[float, np.ndarray, float]]:
    """Sections where the stream winds so much that all places between two of them went. Each stands between the two, with a direction between theirs, so it crosses neither.
    asked: the distances down the stream where sections were wanted."""
    c0, at = v.csta, v.channel
    out = [lines[0]]
    for (s0, p0, a0), (s1, p1, a1) in zip(lines, lines[1:]):
        turn = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
        way = np.array([math.cos(a0 + turn / 2), math.sin(a0 + turn / 2)])
        near = asked[(asked >= s0) & (asked <= s1)]
        n = int((p1 - p0) @ way / np.median(np.diff(near)) + 0.5) if len(near) > 2 else 1
        i = np.flatnonzero((c0 > v.stream_at(s0)[1]) & (c0 < v.stream_at(s1)[1]))
        for k in range(1, n) if len(i) > 2 else ():
            a = a0 + turn * k / n
            past = (at[i] - (p0 + (p1 - p0) * k / n)) @ np.array([math.cos(a), math.sin(a)])
            j = np.flatnonzero((past[:-1] < 0) & (past[1:] >= 0))  # the stream crosses this line, for the first time
            if len(j):
                f = past[j[0]] / (past[j[0]] - past[j[0] + 1])
                q = at[i[j[0]]] + f * (at[i[j[0] + 1]] - at[i[j[0]]])
                s = float(np.interp(c0[i[j[0]]] + f * (c0[i[j[0] + 1]] - c0[i[j[0]]]), v.csta, v.on_river))
                if out[-1][0] + 1.0 < s < s1 - 1.0:
                    out.append((s, q, a))
        out.append((s1, p1, a1))
    return out


def _down_the_valley(P: np.ndarray, at: np.ndarray, ang: np.ndarray, road: np.ndarray, share: float = BACK_SHARE) -> list[int]:
    """The places that lie one below the other in the valley: in a loop the stream runs across it or back up, and sections there would stand behind each other. The two ends and the roads stay.
    share: so much of the way along the stream has to lead down the valley."""
    way = np.column_stack([np.cos(ang), np.sin(ang)])
    keep = [0]
    for k in range(1, len(at)):
        def back(j: int) -> bool:
            return (P[k] - P[j]) @ (way[k] + way[j]) / 2 < share * (at[k] - at[j])

        if road[k] or k == len(at) - 1:
            while keep[-1] and not road[keep[-1]] and back(keep[-1]):
                keep.pop()
        elif back(keep[-1]):
            continue
        keep.append(k)
    return keep


def _crossings(lines: list[tuple[float, np.ndarray, float]], ends: np.ndarray) -> list[tuple[tuple[int, int, float], tuple[int, int, float]]]:
    """Where two sections cross: for each of the two (which one, 0 on its left or 1 on its right side, how far from the stream). ends: how far they go to the left and to the right."""
    left = np.array([[-math.sin(a), math.cos(a)] for _, _, a in lines])
    at = np.array([q for _, q, _ in lines])
    whole = shapely.linestrings(np.stack([at + ends[:, :1] * left, at - ends[:, 1:] * left], axis=1))
    out = []
    for i, j in shapely.STRtree(whole).query(whole, predicate="intersects").T.tolist():
        if i < j:
            x = shapely.get_coordinates(shapely.centroid(shapely.intersection(whole[i], whole[j])))[0]
            t = [float((x - at[k]) @ left[k]) for k in (i, j)]
            out.append(((i, int(t[0] < 0), abs(t[0])), (j, int(t[1] < 0), abs(t[1]))))
    return out


def short_of_crossing(lines: list[tuple[float, np.ndarray, float]], ends: np.ndarray, roads: Container[float] = (), behind: Container[float] = (), gap: float = 10.0) -> np.ndarray:
    """How far each section may go to the left and to the right of the stream so that it ends short of those it would cross: on the inner side of a sharp bend the ground would count twice.
    ends: how far they would like to go. A section along a road is cut short only by another road: the whole length of its bank holds the water back. One close to a road (behind) only by a road or by its like."""
    most = np.array(ends, float)
    rank = [2 if s in roads else 1 if s in behind else 0 for s, *_ in lines]
    for a, b in _crossings(lines, ends):
        for (i, side, t), (other, *_) in ((a, b), (b, a)):
            if rank[i] <= rank[other]:
                most[i, side] = min(most[i, side], max(t - gap, gap))
    return most


def side_limits(lines: list[tuple[float, np.ndarray, float]], ends: np.ndarray) -> np.ndarray:
    """How far each section may go to the left and to the right of the stream. ends: how far it would like to. A flood spreads and gathers no faster than SPREAD feet to each side per
    foot down the valley. Where a narrow valley opens on a plain, the ground beyond holds water but carries none, and one long section between short ones makes HEC-RAS start with a wave."""
    most = np.array(ends, float)
    at = np.array([q for _, q, _ in lines])
    left = np.array([[-math.sin(a), math.cos(a)] for _, _, a in lines])
    for side, sign in ((0, 1.0), (1, -1.0)):
        for order, back in ((range(1, len(at)), -1), (range(len(at) - 2, -1, -1), 1)):
            for i in order:
                j, e = i + back, most[i + back, side]
                apart = max(float(np.hypot(*(at[i] - at[j]))), float(np.hypot(*(at[i] + sign * e * left[i] - at[j] - sign * e * left[j]))))
                most[i, side] = min(most[i, side], e + SPREAD * apart)
    return most


def thin(sta: np.ndarray, z: np.ndarray, must: list[float], most: int = MAX_POINTS) -> tuple[np.ndarray, np.ndarray]:
    """The section's points with those left out that hardly change it, the bank stations put in."""
    tol = 0.05
    while True:
        q = np.array(LineString(np.column_stack((sta, z))).simplify(tol).coords)
        if len(q) <= most - len(must):
            break
        tol *= 1.5
    x = np.unique(np.round(np.concatenate([q[:, 0], must]), 1))
    return x, np.round(np.interp(x, sta, z), 2)


def runs_of_n(sta: np.ndarray, n: np.ndarray, most: int = MAX_N, least_ft: float = 40.0) -> list[tuple[float, float]]:
    """(from station, n) along a section: short stretches join the neighbour that is most like them, until HEC-RAS can take them all."""
    k = np.flatnonzero(np.r_[True, np.diff(n) != 0])
    runs = [[float(sta[i]), float(sta[j - 1] if j < len(sta) else sta[-1]), float(n[i])] for i, j in zip(k, np.r_[k[1:], len(sta)])]
    for a, b in zip(runs[:-1], runs[1:]):
        a[1] = b[0]
    while len(runs) > 1:
        wide = np.array([b - a for a, b, _ in runs])
        i = int(np.argmin(wide))
        if wide[i] >= least_ft and len(runs) <= most:
            break
        j = min((x for x in (i - 1, i + 1) if 0 <= x < len(runs)), key=lambda x: abs(runs[x][2] - runs[i][2]))
        a, b = min(i, j), max(i, j)
        w = wide[a] + wide[b]
        runs[a] = [runs[a][0], runs[b][1], (runs[a][2] * wide[a] + runs[b][2] * wide[b]) / max(w, 1e-9)]
        runs.pop(b)
    return [(a, round(q, 3)) for a, _, q in runs]


# ------------------------------------------------------------------ the scene


@dataclass
class _Span:
    """A road that stands between two cross sections."""
    way: object  # roads.Way
    s: float
    line: np.ndarray  # its crest, and the number of the point at the stream
    at: int
    reach: dict[int, float]  # how far from the crest the sections above (-1) and below (1) are


def _stream_beside(channel: np.ndarray, crest: np.ndarray, angle: float, far: float) -> np.ndarray:
    """Where the line beside a road, `far` feet down the valley from the crest's point at the stream (up if negative), crosses the stream."""
    p = crest + far * np.array([math.cos(angle), math.sin(angle)])
    left = np.array([-math.sin(angle), math.cos(angle)])
    on = shapely.get_coordinates(LineString(channel).intersection(LineString([p - 400.0 * left, p + 400.0 * left])))
    return on[np.argmin(np.hypot(*(on - p).T))] if len(on) else p


def _feet(gr: G.Ground, channel: np.ndarray, road, crest: np.ndarray, off: float, near: float, room: float, line: Optional[np.ndarray] = None) -> dict[int, float]:
    """How far from a road's crest the sections above (-1) and below it (1) stand: where its fill has ended. A fill can be much wider on one side, with a ramp or a second road on it.
    HEC-RAS refused a road whose lower section still stood on the fill, because its opening lay under the ground there. near: feet beside the stream that are looked at; room: the most.

    line: the crest over the whole valley. Away from the stream a fill can go on when it has ended there. At a road in Maryland the section below it had half the room that the water had 36 ft further on. It fell
    from the road into that at 10 to 20 ft/s, and the flow swung between 0 and 200,000 cfs."""
    high = road.over - road.bed
    least = min(float(np.clip(30.0 + 2.5 * high, 60.0, 0.5 * CLEAR_FT + 50.0)), room)
    left = np.array([-math.sin(road.angle), math.cos(road.angle)])
    t = np.arange(-near, near + 1.0, max(gr.step, 5.0))
    down, out = np.array([math.cos(road.angle), math.sin(road.angle)]), {}
    whole = None if line is None or len(line) < 2 else shapely.get_coordinates(shapely.line_interpolate_point(LineString(line), np.arange(0.0, LineString(line).length, max(gr.step, 5.0))))
    for sign in (-1, 1):
        far = np.arange(least, max(room, least) + 1.0, 10.0)
        low = np.array([np.nanmin(np.r_[gr.at(_stream_beside(channel, crest, road.angle, sign * x) + t[:, None] * left), 1e9]) for x in far])
        good = low <= max(road.bed + off + 2.0, low.min() + 1.0)  # at the stream's bed, or about as low as any
        if whole is not None:  # the room over the stream's bed there, half as deep as the road is high and as deep
            z = np.array([gr.at(whole + sign * x * down) for x in far]) - np.where(low < 1e9, low, -1e9)[:, None]  # past the end of the terrain there is none
            has = np.array([np.nansum(np.clip(part * high - z, 0.0, None), axis=1) + 1e-9 for part in (0.5, 1.0)])
            ended = (has / np.maximum.accumulate(has[:, ::-1], axis=1)[:, ::-1]).min(axis=0)
            good &= ended >= min(ENDED, ended[good].max())
        out[sign] = float(far[np.argmax(good)])
    return out


def open_covers(out: list[Section]) -> list[tuple[float, float]]:
    """Cuts the channel through where something covers the stream in the lidar and no place without it was near: above a railroad in Maryland the creek runs under a parkway and the yard beside it, 360 ft in all, and the
    section there stood 13 ft over its bed. A stream does not rise on its way down, so ground higher than the bed in one of the two sections above and in one of the two below is no bed. Returns (place, feet cut)."""
    bed, cuts = [x.bed for x in out], []
    for i in range(2, len(out) - 1):  # the first one goes down to the bottom of the breach, so it says nothing about the stream's bed
        x, level = out[i], max(min(bed[max(i - 2, 1):i]), min(bed[i + 1:i + 3]))
        if x.bank or bed[i] <= level + COVER_FT:
            continue
        (a, b), was = x.banks, bed[i]
        sta = np.unique(np.r_[x.sta, np.round([a + 0.5, b - 0.5], 1)])
        z = np.interp(sta, x.sta, x.z)
        x.sta, x.z = sta, np.round(np.where((sta > a) & (sta < b), np.minimum(z, level), z), 2)
        bed[i] = x.bed
        cuts.append((x.s, was - bed[i]))
    return cuts


def _water_to(gr: G.Ground, crest: np.ndarray, stream: np.ndarray, ends: np.ndarray, on_top: bool) -> Optional[Callable[[np.ndarray], np.ndarray]]:
    """From which level on the water above a road gets to each station of the section along its top, or of the one above it. Past the known part of the road the section's own line goes on."""
    long = float(np.hypot(*(ends[1] - ends[0])))
    u = (ends[1] - ends[0]) / max(long, 1e-9)
    crest = crest if (crest[-1] - crest[0]) @ u >= 0 else crest[::-1]
    a, b = (float((p - ends[0]) @ u) for p in (crest[0], crest[-1]))
    line = np.vstack([*([ends[:1]] if a > 50.0 else []), crest, *([ends[1:]] if b < long - 50.0 else [])])
    level = gets_to(gr, line, stream)
    if level is None:
        return None
    on, xy = (np.maximum.accumulate((line - ends[0]) @ u), line) if on_top else (np.array([0.0, long]), ends)
    return lambda x: level(np.column_stack([np.interp(x, on, q) for q in xy.T]))


def _crossed_again(channel: np.ndarray, ends: np.ndarray, sta: np.ndarray, z: np.ndarray, banks: tuple[float, float]) -> list[tuple[float, float]]:
    """(from, to): where the stream crosses a section once more in a loop, from the top of one bank there to the top of the other. The same water runs through both places, one after the other."""
    u = (ends[1] - ends[0]) / np.hypot(*(ends[1] - ends[0]))
    at = (shapely.get_coordinates(LineString(ends).intersection(LineString(channel))) - ends[0]) @ u
    out = []
    for q in at[(at < banks[0] - AGAIN_FT) | (at > banks[1] + AGAIN_FT)]:
        near = np.flatnonzero(np.abs(sta - q) <= AGAIN_FT)
        if len(near):
            low, x, sides = near[np.argmin(z[near])], np.arange(0.0, BANKS_FT + 1.0, 5.0), []
            for way in (-1, 1):
                y = np.interp(sta[low] + way * x, sta, z)
                sides.append(float(sta[low] + way * x[int(np.argmax(y >= y.max() - 1.0))]))  # the first place about as high as any near it
            out.append((min(sides), max(sides)))
    return out


def _around_banks(gr: G.Ground, channel: np.ndarray, before: list[Section], ends: np.ndarray, at: np.ndarray, angle: float, bed: float) -> Optional[Callable[[np.ndarray], np.ndarray]]:
    """From which level on the flood gets to each station of a section over the ground further up the valley. before: the sections above it, whose beds tell how the water falls. at: where the stream
    crosses the section. angle: the valley's direction there."""
    up = -np.array([math.cos(angle), math.sin(angle)])
    rise = np.array([(d, x.bed - bed) for x in before if 0.0 < (d := float((x.at - at) @ up)) <= UP_FT])
    slope = max(float(rise[:, 0] @ rise[:, 1] / (rise[:, 0] @ rise[:, 0])), 0.0) if len(rise) else 0.0
    level = from_above(gr, ends, up, slope, channel)
    long = float(np.hypot(*(ends[1] - ends[0])))
    return None if level is None else lambda x: level(np.column_stack([np.interp(x, [0.0, long], q) for q in ends.T]))


# An open road that leaves the flood at most this share of the room it has just above the road is a weir with the shape of its bank and opening. In a single narrow section between two wide ones the finite volume
# solver holds the water as high as above it, as if nothing had to be spent on speeding it up. In a straight valley with a bank across it, whose water levels are known from a fine 2D grid, the water above an
# opening 60 or 140 ft wide stood 5 ft too low that way, of 20 (docs/hec_models.md, "How much passes through an open road")
NARROW = 0.6


def _through(gr: G.Ground, m: _Span, water: Optional[Water]) -> tuple[float, float]:
    """(the room that an open road leaves to the flood, as a share of the room just above the road; how far the water below drowns it, as a share of the height above), both at the highest water of the first
    look. Without that look, 0 and 0: it takes every open road as a weir."""
    from .road_ground import profile

    if water is None:
        return 0.0, 0.0
    x, z = profile(gr, m.line)
    above, below = (float(water.at(m.s + sign * m.reach[sign])) for sign in (-1, 1))
    up = shapely.get_coordinates(shapely.line_interpolate_point(LineString(m.line), x)) - m.reach[-1] * np.array([math.cos(m.way.road.angle), math.sin(m.way.road.angle)])
    over, room = np.clip(above - z, 0.0, None), np.clip(above - gr.at(up), 0.0, None)
    passes = over**1.5
    if not passes.sum() > 0.0:
        return 0.0, 0.0
    return float(np.trapezoid(over, x) / max(np.trapezoid(np.nan_to_num(room), x), 1.0)), float((passes * np.clip(below - z, 0.0, over) / np.maximum(over, 1e-6)).sum() / passes.sum())


def _across(m: _Span, apart: float) -> float:
    """How far apart the two sections beside a road stand in the file: as close as the road and its culvert allow, because the solver's cells cover only a part of the length across a structure. apart: on the ground."""
    from .road_files import barrel_ft, road_width

    return max(road_width(m.way), min(barrel_ft(m.way), apart - 2.0)) + 2.0


def _nodes(spans: list[_Span], out: list[Section], gr: G.Ground, channel: np.ndarray, off: float, end: float, weirs: Collection[str] = ()) -> list:
    """The roads as nodes, each between its two sections. In the file the two stand closer together than on the ground (see `_across`). The length that takes away goes to the stretches above and below.
    weirs: the keys of blocked roads that are to stand in the model as weirs across the river, see road_tables.held_up."""
    from .other_dams import beside_its_top, standing
    from .road_files import RATED, Node, road_width
    from .road_ground import as_met, profile

    by, nodes = {round(x.s, 1): i for i, x in enumerate(out)}, []
    for m in spans:
        i, j = by.get(round(m.s - m.reach[-1], 1)), by.get(round(m.s + m.reach[1], 1))
        if i is None or j != i + 1:
            continue
        up, down, wide = out[i], out[j], road_width(m.way)
        x, z = profile(gr, m.line)
        if m.way.dam is not None:
            z = np.maximum(z, standing(m.way.dam, m.line, x))
        else:  # a cross section has one level over its whole width
            z = as_met(gr, m.line, x, z, *(_stream_beside(channel, m.line[m.at], m.way.road.angle, sign * m.reach[sign]) for sign in (-1, 1)))
        p, sides = shapely.get_coordinates(shapely.line_interpolate_point(LineString(m.line), x)), []
        for q in (up, down):
            u = (q.line[-1] - q.line[0]) / max(np.hypot(*(q.line[-1] - q.line[0])), 1e-9)
            sta = (p - q.line[0]) @ u
            if m.way.how == "open":  # nothing but the opening's shape counts for the flow through it, and it need not lie where the stream crosses the section
                sta = sta + over_the_channel(sta, z, q, m.way.road.level + off)
            o = np.argsort(sta)
            s = np.unique(np.round(np.r_[0.0, sta[(sta > 0) & (sta < q.sta[-1])], q.sta[-1]], 1))
            top = s, np.interp(s, sta[o], z[o])  # past the ends of what is known the road goes on level
            sides.append((s, np.maximum(top[1], max(up.bed, down.bed) + OVER_GROUND_FT)) if m.way.how == "open" else _over_ground(top, q))
        if m.way.how == "open":
            for q in (out[i - 1], up) if out[i - 1].above else (up,):
                room_above(q, *sides[0])
        brim = m.way.how != "open" and min(float(q[1].min()) for q in sides) < max(up.bed, down.bed) + HOLDS_FT
        if brim and (up.bed < down.bed + FALLS_FT or m.way.parts.get("kind", "wall") not in ("wall", *RATED)):  # HEC-RAS refuses it ("ERROR AT BRIDGE"): its opening would lie in the ground
            continue
        pipe = _across(m, up.lengths[1]) - 2.0
        gone = (up.lengths[1] - pipe - 2.0) / 2
        if gone > 0 and i > 0:
            for x in (out[i - 2] if out[i - 1].above else out[i - 1], out[j + 1] if j + 1 < len(out) and out[j + 1].behind else down):
                x.lengths = tuple(round(q + gone, 1) for q in x.lengths) if x.lengths[1] else x.lengths
        up.lengths = (round(pipe + 2.0, 1),) * 3
        if m.way.how != "open":
            m.way.top = round(float(sides[0][1].min()) - off, 2)
            up.ineffective = [(a, b, min(rim, round(_lowest_between(sides[0], a, b), 2))) for a, b, rim in up.ineffective]
        weir = m.way.road.key in weirs and m.way.how != "open" and not brim and m.way.parts.get("kind", "wall") == "wall"
        nodes.append(Node(m.way, f"{round(end - m.s) + 1}", up, down, sides[0], sides[1], off, 1.0, wide, pipe, brim=brim, weir=weir, curve=beside_its_top(m.way, *sides[0], off)))
    return nodes


def _lowest_between(crest: tuple[np.ndarray, np.ndarray], a: float, b: float) -> float:
    """The lowest level of a road between two stations of the section above it. Still ground there begins to carry water at that level at the latest: HEC-RAS lets water over a road only where the ground in front of
    it is not still. At a dam in Arkansas the road bends up the valley, past the straight cross section above it. The ground between the two lies behind the road, so the flood gets there only over it. It was
    still up to 100 ft over everything, 350 of the road's 670 ft let nothing over, and the pond stood up to 2.8 ft too high."""
    sta, z = crest
    return float(min(np.interp([a, b], sta, z).min(), z[(sta > a) & (sta < b)].min(initial=np.inf)))


def over_the_channel(sta: np.ndarray, z: np.ndarray, x: Section, over: float) -> float:
    """How far (feet to the right) the crest of an open road has to be moved until its opening stands over the lowest ground of a section beside it. HEC-RAS lets water over a weir only where the weir stands over
    the ground of the section above it: at a highway in Pennsylvania a slot 64 ft deep lay 45 ft beside the channel, and it passed as much as if it began 14 ft higher. over: the road's level at the stream."""
    o = np.argsort(sta)
    s, z = sta[o], z[o]
    at = opening_at(s, z, x.mid, over)
    low = float(np.interp(at, s, z))
    u = np.arange(s[0], s[-1], 2.0)
    crest = np.interp(u, s, z)
    shut = u[crest >= over]
    part = (u >= max(shut[shut < at], default=-np.inf)) & (u <= min(shut[shut > at], default=np.inf))  # the opening from one bank to the other
    u, crest = u[part], crest[part]
    levels = low + np.array([0.25, 0.5, 1.0]) * max(over - low, 1.0)
    free = [(np.clip(h - crest, 0, None) ** 1.5).sum() for h in levels]

    def passes(by: float) -> float:
        lifted = np.maximum(crest, np.interp(u + by, x.sta, x.z))
        return float(np.mean([(np.clip(h - lifted, 0, None) ** 1.5).sum() / max(f, 1e-9) for h, f in zip(levels, free)]))

    ways = {by: passes(by) for by in np.r_[0.0, x.mid - at + np.arange(-60.0, 61.0, 4.0)]}
    best = max(ways.values())
    return float(min((by for by, share in ways.items() if share >= best - 0.01), key=abs))


def room_above(x: Section, sta: np.ndarray, crest: np.ndarray) -> None:
    """Cut the ground of a section right above an open road down to UNDER_CREST_FT under the low part of the road's opening. sta, crest: the road by the section's stations.

    HEC-RAS works out the flow over a weir from the water above it, and that water has to come through this section first. At Randolph Road below Lake Needwood humps beside the creek left it half of the opening's room.
    The water shot over them (Froude number 1.2), and with the flow of a calm river HEC-RAS stopped at every interval over 1 second. Half a foot under the crest was enough there."""
    at = np.arange(sta[0], sta[-1], 0.5)
    high = np.interp(at, sta, crest) > crest.min() + LOW_PART_FT
    here = at[~high][np.abs(at[~high] - x.mid).argmin()]
    a, b = max(at[high & (at < here)], default=sta[0]), min(at[high & (at > here)], default=sta[-1])
    u = np.unique(np.clip(np.r_[x.sta, sta[(sta > a) & (sta < b)], a, a + 0.5, b - 0.5, b], x.sta[0], x.sta[-1]))
    z = np.interp(u, x.sta, x.z)
    z = np.where((u > a) & (u < b), np.minimum(z, np.interp(u, sta, crest) - UNDER_CREST_FT), z)
    x.sta, x.z = thin(u, z, list(x.banks))


def _over_ground(top: tuple[np.ndarray, np.ndarray], x: Section) -> tuple[np.ndarray, np.ndarray]:
    """A road's profile by the stations of a section, just over the section's own ground where that is higher: a road can run down along the valley past its crossing, and the water beside it
    has to get over the ground there. HEC-RAS refuses a road that lies under the bed of the stream."""
    s = np.unique(np.r_[top[0], x.sta[(x.sta > top[0][0]) & (x.sta < top[0][-1])]])
    return s, np.maximum(np.interp(s, *top), np.interp(s, x.sta, x.z) + OVER_GROUND_FT)


def rest_of_crest(k) -> Optional[np.ndarray]:
    """(width, level) from low to high: the part of a road's crest that its lower line lacks against its upper one, or None. k: the road (road_files.Node).

    HEC-RAS works out the flow over a road with each of the two lines by itself, as far as its section reaches, and takes the smaller one. A line counts only above the ground of its section, and above the
    level up to which that ground is ineffective. The valley below a high bank is often much narrower than the pond above it. At the railroad below Lake Needwood 39,000 cfs passed over 825 ft of the bank,
    and 55,000 cfs in 2D over all 1,330 ft."""
    return lacking(_counts(k.up, k.top_up), k.down, k.top_down)


def _counts(x: Section, line: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """The level from which on HEC-RAS lets water over each foot of a road's line over a section, from low to high."""
    at = np.arange(line[0][0] + 0.5, line[0][-1], 1.0)
    z = np.interp(at, *line)
    for a, b, level in x.ineffective if x.theirs is None else [(a - x.theirs.sta[0], b - x.theirs.sta[0], level) for a, b, level, _ in x.theirs.still()]:
        z = np.where((at >= a) & (at <= b), np.maximum(z, level), z)
    return np.sort(z[z < np.inf])  # some of FEMA's sections have ground that never carries flow


def lacking(crest: np.ndarray, x: Section, line: tuple[np.ndarray, np.ndarray], near: float = 0.0) -> Optional[np.ndarray]:
    """(width, level) from low to high: the part of a crest that a road's line over this section lacks, or None. crest: the whole of it foot by foot, from low to high; near: a foot of the line that counts from no more than this above a foot
    of the crest stands for it."""
    from .road_files import simple

    lacks = np.maximum.accumulate(np.arange(1, len(crest) + 1) - np.searchsorted(_counts(x, line), crest + near, side="right"))  # feet of it up to each level
    foot = crest[np.diff(np.r_[0, np.maximum(lacks, 0)]) > 0]
    if len(foot) < LACKS_FT:
        return None
    x, z = np.arange(len(foot) + 1.0), np.r_[foot[0], foot]
    tol, q = 0.05, []
    while not q or len(q) > CREST_POINTS:  # by the root of the height: the lowest part, which the water meets first and stands on longest, keeps its level best
        q, tol = [a for a, _ in simple(x, np.sqrt(z - z[0] + 0.5), tol)], 1.5 * tol
    return np.column_stack([q, np.round(np.interp(q, x, z), 2)])


def takes_streams(out: list[Section], nodes: list) -> list[int]:
    """The sections at which HEC-RAS takes a side stream. It refuses an inflow in the stretches that touch a structure ("Lateral inflows cannot be within one cross section of an internal boundary")."""
    at = {id(x): i for i, x in enumerate(out)}
    ups = [at[id(n.up)] for n in nodes]  # each road stands between this section and the next
    return [i for i in range(1, len(out) - 1) if all(i not in (u - 1, u, u + 1) for u in ups)]


def _joins(out: list[Section], nodes: list, s: float) -> int:
    """The section where a side stream with its mouth at s comes in: the nearest one that HEC-RAS takes, on the stream's own side of every road."""
    free = takes_streams(out, nodes) or list(range(1, len(out) - 1))
    at = {id(x): i for i, x in enumerate(out)}
    ups = [at[id(n.up)] for n in nodes]
    roads_above = lambda x: sum((out[u].s + out[u + 1].s) / 2 < x for u in ups)  # noqa: E731
    mine = [i for i in free if roads_above(out[i].s) == roads_above(s)] or free
    return min(mine, key=lambda i: abs(out[i].s - s))


def _clear_of_dam(val: Valley, ax: S2.Axis, foot: float, end: float) -> float:
    """How far down the river the stream has come `foot` feet away from the dam's line. It may run along the dam before it turns away."""
    s = np.arange(0.0, min(10.0 * foot, 0.3 * end), 10.0)
    off = np.array([(val.stream_at(x)[0] - ax.at) @ ax.down for x in s])
    near = np.flatnonzero(off < foot)
    near = near[near < np.argmax(off >= foot)] if (off >= foot).any() else near  # a later bend back past the dam does not count
    return float(s[near[-1]] + 10.0) if len(near) and near[-1] + 1 < len(s) else foot


def build(run, sheet, http=None, say: Callable[[str], None] = lambda s: None, water: Optional[Water] = None, more: float = 1.0, case: str = "",
          swung: Sequence[tuple[float, float]] = (), calm: Sequence[tuple[float, float]] = (), weirs: Collection[str] = ()) -> S2.Built:
    """The 1D model of the project. water: what a first run shows; the sections then go up to that, and the side valleys it backs into hold it.
    more: how much further than the list says the sections may go to get there. case: see ras_scene.build. swung: see closer.
    calm: from where to where still ground beside the stream never carries flow itself, see ras1d_run.rims. weirs: see _nodes."""
    from . import other_dams, road_ground, roads
    from .road_files import WEIR

    d, v = run.project.dam, sheet.values()
    rc = S2.Reach.of(run)
    if rc.closed_by_hill(float(v["length_mi"])):
        raise HecError(f"At river mile {rc.flood['hill']['river_mile']:g} the stream on the map runs into a hill, so the valley is closed there and the flood stands in it like in a lake. A 1D model lets its water run out "
                       "at the lower end. Choose 2D on the HEC-RAS list, or end the 1D model at least half a mile above that place.")
    off, epsg, toe, notes = S2.datum_of(v), int(v["epsg"]), float(v["toe_ft"]), []
    to = S2.projection(epsg)
    way = S2.valley_of(run, rc, v, to)
    L, crest = float(d.crest_length_ft), d.crest + off
    gr, ax, ro, way = S2.dam_in_ground(run, rc, way, to, epsg, off, toe, v, http, say, notes, water.beyond if water else Polygon())
    river, secs = way.river, way.secs
    ways = roads.decide(sheet, run, rc, roads.measured(run, rc, v, http, say) or [], case) if str(v["banks"]) == "open" else []
    crests = road_ground.shape(gr, river, ways, off)
    lakes = other_dams.prepare(gr, river, crests, off)
    n = S2._open_crossings(roads.others(rc, ways, v, case, to), gr, river, float(v.get("opening_ft") or 0.0))
    stays, beach = v.get("outlet_level_ft"), 0.0
    over_sea = max(float(secs[-1]["wse_ft"]), -math.inf if stays is None else float(stays) + 3.0)
    bay = S2._sea(gr, rc, v, river)
    beach_ = shore.beach(gr, bay, river, *(np.array(to.transform(*secs[-1][k])) for k in ("left_edge", "right_edge")), over_sea)
    cover = S2._cover(rc, gr, river, way.known, epsg, v, http, say, notes) if str(v["n_by"]) == "cover" else None
    channel = cover.line if cover is not None else RC.channel_line(gr, river)

    val = Valley(river, channel, secs, gr, float(v["xs_rise"]), float(v["margin_ft"]), more, water)
    end = min(secs[-1]["station_ft"], float(val.sta[-1]))
    foot = toe if sheet.var("toe_ft").changed else S2.foot_of_dam(gr, ax, ro, L, toe)
    first = _clear_of_dam(val, ax, max(foot, 30.0), end)
    end = lower_end(val, first, end)
    if first > toe + 15.0:
        notes.append(f"The first cross section stands {first:.0f} ft down the river from the dam, where the dam's face has ended in the lidar ({foot:.0f} ft from its centerline).")
    line, own = LineString(river), float(v.get("channel_ft") or 0.0)
    banks_at = [line.project(Point(to.transform(c["longitude"], c["latitude"]))) for c in rc.within(rc.crossings, float(v["length_mi"]))]
    through = "section" if run.cache.get(ALONG) else str(v.get("through_roads") or "each")
    tops, spans, held_back = {}, [], []  # an open bank gets a section along its top, or stands between two sections at its feet, as a closed one and a structure do
    for w, q, i in crests:
        s = w.road.s
        if not first + CLEAR_FT < s < end - CLEAR_FT or any(abs(s - k) <= CLEAR_FT for k in [*tops, *(m.s for m in spans)]):
            continue
        if w.how == "open" and through == "section":
            tops[s] = (np.array(w.road.at), w.road.angle, q, w.road.level + off)
            continue
        other = min((abs(s - x.road.s) for x, *_ in crests if x is not w), default=math.inf)
        near = max(own or RC.bankfull_width_ft(rc.area_at(s / FT_PER_MI)), 40.0)
        m = _Span(w, s, q, i, _feet(gr, channel, w.road, q[i], off, near, float(np.clip(other / 2 - 20.0, 60.0, CLEAR_FT - 50.0)), q))
        if w.how == "open":
            leaves, drowned = _through(gr, m, water)
            if through == "each" and (leaves > NARROW or drowned >= road_ground.OPEN_DROWNED):
                tops[s] = (np.array(w.road.at), w.road.angle, q, w.road.level + off)
                continue
            held_back.append((w, drowned))
        spans.append(m)
    run.cache[OPEN_WEIRS] = len(held_back)
    fixed = dict(tops)
    for m in spans:
        for sign in (-1, 1):
            fixed[m.s + sign * m.reach[sign]] = (_stream_beside(channel, m.line[m.at], m.way.road.angle, sign * m.reach[sign]), m.way.road.angle)
    banks_at = [s for s in banks_at if all(abs(s - k) > CLEAR_FT for k in fixed)]
    apart = float(v["xs_spacing_ft"])
    want = places(end, first, apart, banks_at, [x["station_ft"] for x in secs], on=list(fixed), closer=closer(val, first, end, apart, float(v["xs_closest_ft"]), swung))
    want = on_the_bed(val, want, fixed, banks_at)
    lines = cut_lines(val, want, fixed=fixed)
    if len(lines) < 5:
        raise HecError("Too few cross sections fit below the dam. Lower their spacing on the HEC-RAS list.")
    dam_ft = min(float(v["dam_width_ft"]), 20.0)  # HEC-RAS draws it and does not compute with it
    across = max(dam_ft + 2.0, ACROSS_FT)
    at_dam = lines[0][0]
    lines, behind = close_behind(val, lines, {at_dam: across} | {m.s + m.reach[1]: _across(m, m.reach[-1] + m.reach[1]) for m in spans})
    lines, above = close_above(val, lines, {m.s - m.reach[-1]: _across(m, m.reach[-1] + m.reach[1]) for m in spans if m.way.how == "open"})
    pairs = behind | above
    beside = {*fixed, *(pairs - {at_dam + across})}  # the sections at a road, with those close to them
    # What is left of the fill in the first section goes: it has the ground of the line a little further from the road where that is lower, and so has the one that stands there. The water that falls over the road
    # has the whole valley, and between two sections so close together of which one is much narrower HEC-RAS's flow swings. So it does below the dam: in Pennsylvania the ground falls 7 ft within these 22 ft, the
    # second section had twice the room of the first, and HEC-RAS let a quarter more water out of the dam than the breach passes by its own formula
    past = {m.s + sign * m.reach[sign]: sign * _across(m, m.reach[-1] + m.reach[1]) for m in spans for sign in (-1, 1)} | {at_dam: across}
    turned = {s: a for s, _, a in lines}
    past |= {s + far: -far for s, far in list(past.items()) if s + far in pairs and turned[s + far] == turned[s]}
    per = {k: q for k, _, q in cover.table} if cover is not None else {}
    out: list[Section] = []
    below = {s: (crest_, _stream_beside(channel, p, a, -150.0)) for s, (p, a, crest_, _) in tops.items()}  # the road under or below a section, and the stream above it
    below |= {m.s - m.reach[-1]: (m.line, fixed[m.s - m.reach[-1]][0]) for m in spans}
    below |= {s: (below[on[0]][0], q) for (s, q, _), on in zip(lines, lines[1:]) if s in above}
    chain = []
    bed, cut, dry, sill = run.project.breach_bottom + off, (0.0, 0.0), math.inf, 0.0
    breaches = [(float(v[f"{k}_bottom_width_ft"]), float(v[f"{k}_side_slope"])) for k in ("sdf", "sunny_day") if v.get(f"{k}_bottom_width_ft") is not None]
    pour, slope = max(breaches, default=(0.0, 1.0))
    pour /= 2.0
    holes: list[tuple[float, float, float]] = []  # (where, feet under the rim, square feet) of the pits beside the stream
    plain = valley_floor(val, lines, first + POUR_FT, pour)

    def section_at(s, q, ang, *most):
        return reach_beside(val, q, ang, s, below[s][1], *most) if s in tops else val.reach(q, ang, s, *most)

    likes = [section_at(*x)[0] for x in lines]
    likes = np.array([(t[0], -t[-1]) for t in likes])
    most = short_of_crossing(lines, side_limits(lines, likes), fixed, pairs)
    opens = int((likes > most + 2 * max(gr.step, 5.0)).any(axis=1).sum())
    for i, ((_, p, a), (s, q, b)) in enumerate(zip(lines[:-1], lines[1:])):
        if (s in behind or lines[i][0] in above) and a == b:  # two sections this close together end at the same place too, so that the flood finds as much room in the one as in the other
            by = float((np.asarray(q) - p) @ np.array([-math.sin(a), math.cos(a)])) * np.array([1.0, -1.0])
            room = np.minimum(np.minimum(likes[i], most[i]), np.minimum(likes[i + 1], most[i + 1]) + by)
            most[i], most[i + 1] = room, room - by

    def drawn(s, q, ang, limit) -> Optional[tuple]:
        """A section as the lidar shows it, with the stream's channel in it: its stations and levels, its ends, where the channel's middle and banks stand, and whether it ends open to the left and to the right. None where there is
        no ground for one."""
        t, z, *opened = section_at(s, q, ang, tuple(limit))
        if s in tops:
            z = along_the_top(val, q, ang, t, z, tops[s][2])
        left = np.array([-math.sin(ang), math.cos(ang)])
        ends = np.array([q + t[0] * left, q + t[-1] * left])
        sta = t[0] - t
        if s in past:
            there = gr.at(q + t[:, None] * left + past[s] * np.array([math.cos(ang), math.sin(ang)]))
            # where two stand close together, below the dam or a road, the stream's own bed too
            away = (np.abs(t) > max(own or RC.bankfull_width_ft(rc.area_at(s / FT_PER_MI)), 40.0)) | (s <= at_dam) | (s in pairs) | (s + past[s] in pairs)
            away[[0, -1]] = False  # they can be walls, where the section ends short of another one
            z = np.where(away, np.fmin(z, there), z)
        ok = np.isfinite(z)
        sta, z = sta[ok], z[ok]
        width = own or RC.bankfull_width_ft(rc.area_at(s / FT_PER_MI))
        if len(sta) < 6 or (np.abs(sta - t[0]) <= max(width, 40.0)).sum() < 2:
            return None
        c = middle_of_the_channel(sta, z, t[0], width)
        if s in tops:
            c = opening_at(sta, z, c, tops[s][3])
        elif s not in beside:
            c = where_the_bed_is(sta, z, c)
        b = (round(max(c - width / 2, sta[0] + 1.0), 1), round(min(c + width / 2, sta[-1] - 1.0), 1))
        w = (c, c) if own or s in tops or s - first <= POUR_FT else water_at(sta, z, c)  # right at the foot of the dam level ground is the dam's own
        if s in tops:  # a bridge has no woods in it: the stream's own n from one side of the opening to the other
            b = slot(sta, z, c, tops[s][3], max(3 * width, 100.0)) or b
        return sta, z, ends, c, b, opened, t[0], w, width

    found = [(x, got) for x, limit in zip(lines, most) if (got := drawn(*x, limit)) is not None]
    leaves = way_out_of_the_cut([(s - first, sta, z, b) for (s, *_), (sta, z, _, _, b, *_) in found])
    for (s, q, ang), (sta, z, ends, c, b, (open_l, open_r), at, w, width) in found:
        inside, bottom = (sta > b[0]) & (sta < b[1]), bed - 0.1 - 0.0002 * (s - first)
        floor = max(bottom, leaves)
        if s - first <= FOOT_FT and inside.any():
            dry = min(dry, float(z[inside].min()))
        if s - first <= SCOUR_FT and inside.any() and z[inside].min() > floor:
            cut = (max(cut[0], float(z[inside].min()) - floor), s - first)
            z = np.where(inside, floor, z)
        behind_a_beach = s == lines[-1][0] and beach_ is not None  # there the level water is a marsh or the bay, and the river has only its own way through the beach
        if w[1] - w[0] > width and not behind_a_beach:  # a river wider than the curve says, up to so many times. Only its banks: below the dam no more ground is cut away than for the curve's width, level ground can be a dry valley floor
            b = (round(max(min(b[0], w[0]), c - TIMES_THE_CURVE * width, sta[0] + 1.0), 1), round(min(max(b[1], w[1]), c + TIMES_THE_CURVE * width, sta[-1] - 1.0), 1))
        if v["breach_floor"] and breaches and s - first <= POUR_FT:
            # down to the breach's bottom at the first section only, then to the valley floor. All of it down to the bottom is a hole, and in Oklahoma it kept a tenth of a small dam's flood
            x, down = poured_out(sta, z, c, max(floor, plain) if out else bottom, pour, slope)
            deep = float((np.interp(x, sta, z) - down).max())
            if deep > 1.0:
                sta, z, sill = x, down, max(sill, deep - (0.0 if out else floor - bottom))
                b = b if out else (round(max(c - pour, sta[0] + 1.0), 1), round(min(c + pour, sta[-1] - 1.0), 1))
        if s == lines[-1][0]:
            crest_ = over_the_beach(beach_, q, ang, at - sta, z, 2.0 * gr.step)
            beach = float(np.max((crest_ - z)[(sta < b[0]) | (sta > b[1])], initial=0.0))
            z = np.where((sta < b[0]) | (sta > b[1]), crest_, z)
        if cover is not None:
            xy = ends[0] + (np.arange(0.0, sta[-1], 10.0) / max(sta[-1], 1.0))[:, None] * (ends[1] - ends[0])
            r = np.clip(((cover.y1 - xy[:, 1]) / cover.step).astype(int), 0, cover.codes.shape[0] - 1)
            k = np.clip(((xy[:, 0] - cover.x0) / cover.step).astype(int), 0, cover.codes.shape[1] - 1)
            code = cover.codes[r, k]
            rough = np.array([per[RC.UNKNOWN] if g == RC.CHANNEL else per.get(int(g), per[RC.UNKNOWN]) for g in code])
            x = np.arange(0.0, sta[-1], 10.0)
        else:
            x = np.arange(0.0, sta[-1], 10.0)
            rough = np.full(len(x), float(v["manning_n"]))
        ns = _with_channel(runs_of_n(x, rough), b, float(v["channel_n"]) if cover is not None else float(v["manning_n"]))
        f = 1.0 + (float(v["near_dam_n"]) - 1.0) * max(1.0 - (s - first) / max(float(v["near_dam_ft"]), 1.0), 0.0)
        ns = [(a, round(q_ * f, 3)) for a, q_ in ns]
        if s not in tops:
            z, deep, area = full_pits(sta, z, b, way_out(gr, ends, np.array([math.cos(ang), math.sin(ang)]), channel))
            if deep:
                holes.append((s, deep, area))
        full, zfull = sta, z
        over = _water_to(gr, *below[s], ends, s in tops) if s in below else None
        loops = () if s in beside else _crossed_again(channel, ends, full, zfull, b)
        still = still_ground(full, zfull, ns, b, over, road=s in beside, loops=loops)
        if s not in beside and any(q_[1] - q_[0] >= BEHIND_FT for q_ in still):
            over = _around_banks(gr, channel, out, ends, ends[0] + c * (ends[1] - ends[0]) / sta[-1], ang, float(zfull[(full >= b[0]) & (full <= b[1])].min()))
            still = still_ground(full, zfull, ns, b, over, loops=loops) if over is not None else still
        sta, z = thin(sta, z, list(b))
        out.append(Section(s, f"{round(end - s) + 1}", ends, c, sta, z, b, ns, ineffective=still, open_end=(open_l, open_r), bank=s in tops, behind=s in behind, above=s in above,
                           lasts=s in beside or s <= at_dam + across or bool(run.cache.get(CALM)) or any(lo <= s <= hi for lo, hi in calm)))
        chain.append(val.along(q, s))
    covered = open_covers(out)
    for i, (a, b) in enumerate(zip(out[:-1], out[1:])):
        ch = max(chain[i + 1] - chain[i], float(np.hypot(*(b.at - a.at))), 1.0)
        lob, rob = (beside_channel(a, b, k) for k in (0, 1))
        least = 0.4 * min(ch, float(np.hypot(*(b.at - a.at))))  # over the plain the flood takes the short way across a loop of the stream
        a.lengths = tuple(round(float(np.clip(q, least, 1.6 * ch)), 1) for q in (lob, ch, rob))
        if a.bank:
            # HEC-RAS turns the loss at a section into a force on the water around it. At the section above a road that is the water of the whole plain. It rocked against that force, by 20,000 cfs at
            # a road in Illinois. So the opening gets both losses, and both numbers are the same: HEC-RAS 6.6 takes the one for an expansion where the water contracts.
            a.loss = (min(float(v["bank_expansion"]) + float(v["bank_contraction"]), 1.0),) * 2
    run.cache[SWITCHES] = sum(bool(switching(x)) for x in out)
    mean = [(float(line.project(Point(to.transform(*t["mouth"])))), large_river.own_flow(t)) for t in rc.joining(float(v["length_mi"])) if t.get("mouth")]
    nodes = _nodes(spans, out, gr, channel, off, end, weirs)
    carries = lambda s: float(v["pilot_cfs"]) + float(v["sunny_inflow_cfs"]) + sum(q for k, q in mean if k <= s)  # noqa: E731
    sea = S2.outlet_level(v, out[-1].low, notes)
    own_, held = low_water(out, carries, float(v["outlet_slope"]), sea=sea), {}
    for k in nodes:
        i = next(n for n, x in enumerate(out) if x is k.up)
        k.stands = road_tables.outlet(k, 1.0, 1.0)[1][0] - max(k.up.bed, k.down.bed) if k.weir else road_tables.leak(k, carries(k.up.s), float(own_[i + 1]))[2]
        if k.runs:
            held[i] = road_tables.over_road(*k.top_up, carries(k.up.s), WEIR)
        elif k.shut:
            held[i] = max(k.up.bed, k.down.bed) + k.stands
    before = low_water(out, carries, float(v["outlet_slope"]), held=held, sea=sea)
    # HEC-RAS holds the water between two sections at one level, near that of the upper one
    wet = np.maximum(before, np.r_[before[0], before[:-1]]) + OVER_LOW_FT
    full = np.array([_fill(x, level) for x, level in zip(out, wet)])
    apart_ = np.array([x.lengths[1] for x in out[:-1]] + [0.0])
    taken = float(full @ (apart_ + np.r_[0.0, apart_[:-1]])) / 2 / 43560.0
    for k in nodes:
        if k.way.how != "open":
            k.top_up, k.top_down = _over_ground(k.top_up, k.up), _over_ground(k.top_down, k.down)
        k.down.crest = None if k.inline else rest_of_crest(k)

    to_, above_it = "the streambed at the dam" if run.project.breach.bottom_elev_ft is None else "the bottom of the breach", leaves - bed
    if above_it > 1.0:
        notes.append(f"Within half a mile below the dam the lidar shows no ground or water lower than {leaves - off:.1f} ft along the stream, {above_it:.0f} ft above {to_} ({run.project.breach_bottom:g} ft). "
                     + (f"The channel is cut down to that level, at most {cut[0]:.0f} ft deep, and no deeper, because water could not leave a deeper one. " if cut[0] > 1.0 else "")
                     + "So the breach can't drain what the reservoir holds below it. Either a lake or a river stands there, or the dam's height on record counts a part below the ground. Compare it with the drawings.")
    elif cut[0] > 1.0:
        notes.append(f"The lidar shows the water of the stream below the dam, not its bed. The channel is cut down to {to_} ({run.project.breach_bottom:g} ft) down to "
                     f"{first + cut[1]:,.0f} ft below the dam, at most {cut[0]:.0f} ft deep, so that the breach can drain.")
    if sill > 2.0:
        notes.append(f"The foot of the dam still lies in the first {POUR_FT:.0f} ft of the model, at most {sill:.0f} ft above {'that level' if above_it > 1.0 else 'the bottom of the breach'}. The breach goes on through it, as "
                     "wide as in the dam: otherwise the flood would stand behind that sill. Only the first section goes down to the bottom of the breach, the next one to the valley floor.")
    # the dam, and two short sections in the reservoir above it
    low = out[0].low
    bed = round(max(bed, low + 0.1), 2)
    C = float(d.crest_coefficient)
    notches = [(o.length_ft * o.coefficient / C, o.crest_elev_ft + off) for o in d.outlets if o.length_ft * o.coefficient > 0 and o.crest_elev_ft < d.crest]
    W = sum(w for w, _ in notches)
    T = L + W
    from_left = float(np.clip(ax.middle - ro + L / 2, 0.0, L))
    first_notch = from_left > L / 2  # the spillway at the end away from the breach
    prof, x = [], 0.0
    for w, e in ([*notches, (L, crest)] if first_notch else [(L, crest), *notches]):
        prof += [(round(x, 1), round(e, 2)), (round(x + w, 1), round(e, 2))]
        x += w
    prof = no_twins(prof)
    shift = W if first_notch else 0.0
    widest = max((w + z_ * (crest - bed) for w, z_ in breaches), default=0.1 * L)
    lead = _lead(T, bed, crest, shift + from_left, LEAD_WIDTHS * widest, prof)
    up = [_pool_section(s, T, lead, crest + 25.0, ax, end) for s in (-(STUB_FT + 10.0), -10.0)]
    up[0].lengths = (STUB_FT,) * 3
    up[1].lengths = (across,) * 3
    in_them = lambda e: sum((b - a) * max(e - z, 0.0) for a, b, z in lead)  # noqa: E731 (wet area)
    ev = [(e, round(max(q - in_them(e) * (STUB_FT + across / 4) / 43560.0, 0.0), 2)) for e, q in S2._storage(run, off)]
    ev = S2.rising(ev)
    holds = max(q for _, q in S2._storage(run, off))
    if taken > max(TAKEN * holds, 10.0):
        notes.append(f"At {int((full > 100.0).sum())} of {len(out)} cross sections ground behind a bank of the stream lies lower than the stream's own water. A cross section has one water level over its whole "
                     f"width, so in 1D that ground is full before the flood comes: about {taken:,.0f} acre-feet, {100 * taken / holds:.0f}% of what the reservoir holds, are missing as room for the flood, and it arrives "
                     f"larger further down. In 2D such ground fills only when the flood gets over the bank. In 1D a smaller *Least flow in the river* than the present {float(v['pilot_cfs']):,.0f} cfs leaves more of it "
                     "free, as long as the run stays calm.")
    if covered:
        s, deep = max(covered, key=lambda q: q[1])
        notes.append(f"At {len(covered)} of {len(out)} cross sections the lidar shows something that covers the stream: a culvert under a second road, a yard or a parking lot. The channel is cut through there down to the "
                     f"stream's bed above and below, at most {deep:.0f} ft deep ({s / FT_PER_MI:.2f} miles below the dam). Otherwise that ground would hold the flood back like a dam.")
    if beach > 1.0:
        notes.append(f"Between the last cross section and the open water stands a beach, up to {beach:.0f} ft over the ground of that section. The flood has to get over it, so the section has the height of the beach, and "
                     "the river's own way through it stays open. In truth a large flood can wash the beach away; then the water behind it stands lower.")
    if holes:
        at = {x.s: 0.5 * (p + q) for x, p, q in zip(out, apart_, np.r_[0.0, apart_[:-1]])}
        room, (s, deep, _) = sum(area * at.get(k, 0.0) for k, _, area in holes) / 43560.0, max(holes, key=lambda h: h[1])
        notes.append(f"Beside the stream lies a pit that is lower than its bed, a quarry or a pond: {deep:.0f} ft under its rim {s / FT_PER_MI:.2f} miles below the dam. The 1D model takes it as full. In truth a flood that "
                     f"runs over the rim has to fill it first, and that is room for about {room:,.0f} acre-feet. So 1D errs on the high side below it. The 2D model has the pit as the lidar shows it.")
    middle = ax.at + ax.middle * ax.left
    dam_line = np.array([middle + T / 2 * ax.left, middle, middle - T / 2 * ax.left])
    inflows = []
    for t_ in rc.joining(float(v["length_mi"])):
        if not t_.get("mouth"):
            continue
        s = float(line.project(Point(to.transform(*t_["mouth"]))))
        if s > end:
            continue
        sec = out[_joins(out, nodes, s)]
        have = next((i for i in inflows if i.name == sec.rs), None)
        if have is None:
            inflows.append(Inflow(sec.rs, sec.line, streams=[t_]))
        else:
            have.streams.append(t_)
    if n:
        notes.append(f"{n} more crossing{'s' if n > 1 else ''} on low ground {'were' if n > 1 else 'was'} solid in the lidar and {'are' if n > 1 else 'is'} open in the terrain.")
    notes += rc.full_rivers(float(v["length_mi"])) + (rc.road_beyond(float(v["length_mi"])) if v.get("roads") != "open" else []) + roads.summary([m.way for m in nodes] + [w for w, _, _ in crests if w.how == "open" and all(w is not m.way for m in nodes)], run)
    there = [m.way for m in nodes] + [w for w, _, _ in crests if w.how == "open" and w.road.s in tops]
    weirs = [(w, share) for w, share in held_back if any(w is m.way for m in nodes)]
    if weirs and water is not None:
        notes.append(road_ground.squeezes([w for w, _ in weirs], [share for _, share in weirs]) + "A cross section along the top of a road would let much more through a narrow opening than fits.")
    flat = [m.way for m in spans if all(m.way is not q for q in there)]
    lost = [w for w, _, _ in crests if all(w is not q for q in there + flat)]
    if flat:
        notes.append("Not in this 1D model, because " + ("its" if len(flat) == 1 else "their") + " lowest place is no higher than the bed of the stream beside it, so that water gets past at any level: " + ", ".join(f"{w.road.name} (mile {w.road.mile:g})" for w in flat) + ".")
    if lost:
        notes.append(f"Not in this 1D model, because it is within {CLEAR_FT:.0f} ft of the dam, of the model's end or of another road: " + ", ".join(f"{w.road.name} (mile {w.road.mile:g})" for w in lost) + ".")
    out[-1].lengths = (0.0, 0.0, 0.0)
    short = sum(any(x.open_end) for x in out)
    if short:
        notes.append(f"{short} of {len(out)} cross sections end on ground lower than the height they should reach (a side valley or a flat divide). HEC-RAS puts "
                     "a wall there.")
    if opens:
        notes.append(f"At {opens} of {len(out)} cross sections the valley opens faster than a flood spreads (1 foot to each side per foot down the valley). The ground beyond counts as storage: "
                     "it holds water but carries none.")
    other_dams.put_back(gr, lakes)
    if water is not None:
        acres = _side_storage(out, water.at([x.s for x in out]) + OVER_LOOK_FT, gr, wet, way.past, [(m.up.s + m.down.s) / 2 for m in nodes], dam_line, water.stays)
        if acres >= 1.0:
            notes.append(f"About {acres:,.0f} acres of side valleys that the largest flood backs into count as storage beside the river.")
    line_ = np.array([up[0].at, up[1].at] + [q.at for q in out])
    sc = Scene1D(d.name, line_, up + out, f"{round(end) + 1}", S2._pool(ax, way.known, L), ev, dam_line, prof, dam_ft, C, 1.0, out[-1].line,
                 float(v["outlet_slope"]), float(v["pilot_cfs"]), inflows, float(v["htab_ft"]), float(v["xs_spacing_ft"]), nodes, way.past, sea)
    say(f"1D model: {len(out)} cross sections over {end / FT_PER_MI:.1f} miles, on average {np.mean([x.sta[-1] for x in out]):,.0f} ft long")
    walls = [Bank(b.s, b.sta, b.z, a.sta, a.z) for a, b in zip(out[:-2], out[1:-1]) if b.bank] + [Bank(m.way.road.s, *m.top_up, m.up.sta, m.up.z) for m in nodes if m.way.how == "open"]
    return S2.Built(sc, gr, epsg, off, shift + from_left, shift, shift + L, low, river[:np.searchsorted(val.sta, end) + 1], ax, notes, cover, walls, there, secs, dry if math.isfinite(dry) else math.nan,
                    sea=bay, tide=S2._tide(rc, v), crests=crests, channel=channel)


class Stretches:
    """The ground between the cross sections in pixels: which two each of them lies between, and how far from one to the other."""

    def __init__(self, v: Sequence[Section], x0: float, y1: float, step: float, shape: tuple[int, int]):
        from rasterio import features
        from rasterio.transform import from_origin

        self.x0, self.y1, self.step = x0, y1, step
        self.a = np.array([x.line[0] for x in v])
        d = np.array([x.line[-1] - x.line[0] for x in v])
        self.u = d / np.hypot(*d.T)[:, None]
        # the number of the stretch at every pixel, 0 outside; the upstream one where two overlap on the inside of a bend
        self.which = features.rasterize([(between(p, q), i + 1) for i, (p, q) in reversed(list(enumerate(zip(v[:-1], v[1:]))))], out_shape=shape, transform=from_origin(x0, y1, step, step), dtype="int32")

    def of(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(number of the section above each point, -1 outside; how far the point is from it to the next one, 0 to 1)."""
        c = np.floor((p[:, 0] - self.x0) / self.step).astype(int)
        r = np.floor((self.y1 - p[:, 1]) / self.step).astype(int)
        ok = (r >= 0) & (r < self.which.shape[0]) & (c >= 0) & (c < self.which.shape[1])
        i = np.zeros(len(p), int)
        i[ok] = self.which[r[ok], c[ok]]
        i -= 1
        k = np.maximum(i, 0)
        off = lambda j: np.abs((p[:, 0] - self.a[j, 0]) * self.u[j, 1] - (p[:, 1] - self.a[j, 1]) * self.u[j, 0])  # noqa: E731
        up, dn = off(k), off(np.minimum(k + 1, len(self.a) - 1))
        return i, up / np.maximum(up + dn, 1e-9)


@dataclass
class Sides:
    """The side valleys that the flood backs into, beyond the ends of the sections, and the river's water beside them."""
    ground: object  # Polygon or MultiPolygon, empty where there are none
    edge: np.ndarray  # points along the ends of the sections
    level: np.ndarray  # the river's water at each
    closed: object = None  # where the flood is not followed: behind the dam and past the end of the model
    behind: object = None  # the first of the two
    banks: Optional[G.Ground] = None  # between the sections: how much lower the water stands behind a bank than HEC-RAS has it across the valley, because it comes through a gap further down; infinite where none comes
    x0: float = 0.0
    y1: float = 0.0
    step: float = 1.0
    # pixels beside the sections
    wet: Optional[np.ndarray] = None  # where there is such water
    cell: Optional[np.ndarray] = None  # the section where it leaves the stream
    high: Optional[np.ndarray] = None  # how high it stands
    deep: Optional[np.ndarray] = None  # how far under the river's level the highest ground on its way lies
    gone: Optional[np.ndarray] = None  # how far it has got from where it comes out of the sections, in a straight line

    def at(self, what: np.ndarray, p: np.ndarray) -> np.ndarray:
        """One of these at points in the side valleys."""
        return what[np.clip(((self.y1 - p[:, 1]) / self.step).astype(int), 0, what.shape[0] - 1), np.clip(((p[:, 0] - self.x0) / self.step).astype(int), 0, what.shape[1] - 1)]

    def lower(self, p: np.ndarray) -> np.ndarray:
        """`banks` at points between the sections, 0 where there is none."""
        d = self.banks.at(p) if self.banks is not None else np.zeros(len(p))
        return np.where(np.isnan(d), 0.0, d)


def side_valleys(v: list[Section], top: np.ndarray, ground: G.Ground, past: Optional[Polygon] = None, dam: Optional[np.ndarray] = None, foot: bool = False, stays: Optional[spill.Stays] = None) -> Sides:
    """Where the river's water goes on past the ends of the sections, at most SIDE_FT away. past: the ground beyond the lower end of the model. dam: the dam's line; a valley that meets the stream at the foot of the dam
    fills beside it, not behind it. foot: with the ground between the first section and the dam. stays: how much water the flood can lose there; None: there is no end to it."""
    at, level = [], []
    if foot:
        p, q = v[0].line[0], v[0].line[-1]
        at.append(p + np.linspace(0.0, 1.0, max(int(np.hypot(*(q - p)) / 30.0), 1) + 1)[:, None] * (q - p))
        n = len(at[0])
        level.append(np.full(n, float(top[0])))
    for k in range(len(v) - 1):
        for end in (0, -1):
            p, q = v[k].line[end], v[k + 1].line[end]
            f = np.linspace(0.0, 1.0, max(int(np.hypot(*(q - p)) / 30.0), 1) + 1)
            at.append(p + f[:, None] * (q - p))
            level.append(top[k] * (1 - f) + top[k + 1] * f)
    out = Sides(MultiPolygon(), np.vstack(at), np.concatenate(level))
    behind = _far_side(v[0].line[0], v[0].line[-1], v[1].at, 1000.0) if dam is None else _far_side(dam[0], dam[-1], v[0].at, 0.0)
    out.behind = behind
    out.closed = shapely.unary_union([behind, _far_side(v[-1].line[0], v[-1].line[-1], v[-2].at, 0.0), *([past] if past is not None else [])])
    _spread(out, ground, v, np.asarray(top, float), stays)
    return out


def _past_end(v: list[Section], p: np.ndarray) -> np.ndarray:
    """Which points lie past the lower end of the model: on the far side of the last section's line, there and beside it, and no nearer to a section further up."""
    from scipy.spatial import cKDTree

    a, q = v[-1].line[0], v[-1].line[-1]
    n = np.array([a[1] - q[1], q[0] - a[0]])
    n = n if n @ (v[-2].at - v[-1].at) < 0 else -n
    out = (p - a) @ n > 0
    if out.any():
        at = [x.line[0] + np.linspace(0.0, 1.0, max(int(np.hypot(*(x.line[-1] - x.line[0])) / 50.0), 1) + 1)[:, None] * (x.line[-1] - x.line[0]) for x in v]
        out[out] = cKDTree(np.vstack(at)).query(p[out])[1] >= sum(len(x) for x in at[:-1])
    return out


def _box(m: np.ndarray) -> tuple[slice, slice]:
    """The part of a grid that holds all of m, with a pixel to spare."""
    r, c = np.flatnonzero(m.any(axis=1)), np.flatnonzero(m.any(axis=0))
    return np.s_[max(r[0] - 1, 0):r[-1] + 2, max(c[0] - 1, 0):c[-1] + 2]


def _spread(o: Sides, ground: G.Ground, v: list[Section], top: np.ndarray, stays: Optional[spill.Stays]) -> None:
    """Let the river's water run over the ground beside the sections (spill.run_in), but not into o.closed nor past the end of the model. It leaves only from where it gets to from the stream: low ground at the end of
    a section can lie behind a ridge inside it."""
    from rasterio import features
    from rasterio.transform import from_origin
    from scipy.ndimage import distance_transform_edt

    at = o.edge[ground.at(o.edge) < o.level]
    if not len(at):
        return
    s = max(15.0, ground.step)
    gx1, gy0 = ground.x0 + ground.z.shape[1] * ground.step, ground.y1 - ground.z.shape[0] * ground.step
    (x0, y0), (x1, y1) = np.maximum(at.min(axis=0) - SIDE_FT, (ground.x0, gy0)), np.minimum(at.max(axis=0) + SIDE_FT, (gx1, ground.y1))
    nr, nc = int((y1 - y0) / s), int((x1 - x0) / s)
    if nr < 1 or nc < 1:
        return
    x, y = x0 + (np.arange(nc) + 0.5) * s, y1 - (np.arange(nr) + 0.5) * s
    z = ground.z[np.floor((ground.y1 - y) / ground.step).astype(int)][:, np.floor((x - ground.x0) / ground.step).astype(int)].astype("float32")
    tf, low = from_origin(x0, y1, s, s), z < o.level.max()
    river = Stretches(v, x0, y1, s, (nr, nc))
    closed = features.rasterize([o.closed], out_shape=(nr, nc), transform=tf, dtype="uint8") > 0 if not o.closed.is_empty else np.zeros((nr, nc), bool)

    r, c = np.nonzero(low & ~closed & (river.which == 0))
    m = _past_end(v, np.column_stack((x[c], y[r])))
    if m.any():
        past = np.zeros((nr, nc), bool)
        past[r[m], c[m]] = True
        o.closed = shapely.unary_union([o.closed, *(shapely.geometry.shape(g) for g, _ in features.shapes(past.astype("uint8"), mask=past, transform=tf))])
        closed |= past
    inside = (river.which > 0) & ~closed

    level = np.full((nr, nc), np.nan, "float32")
    r, c = np.nonzero(inside)
    i, f = river.of(np.column_stack((x[c], y[r])))
    level[r, c] = top[i] * (1 - f) + top[i + 1] * f
    # the stream, which can be narrower than a pixel
    r, c = np.nonzero(inside & (features.rasterize([LineString([q.at for q in v])], out_shape=(nr, nc), transform=tf, all_touched=True, dtype="uint8") > 0))
    i, f = river.of(np.column_stack((x[c], y[r])))
    bed, k = np.array([q.low for q in v]), i + (f > 0.5)
    z[r, c] = np.minimum(z[r, c], bed[i] * (1 - f) + bed[i + 1] * f)
    z[closed] = np.nan
    lets, flood = (None, None) if stays is None else (lambda j, under: stays.lets(k[j], under), stays.flood[k])
    got = spill.run_in(z, level, r * nc + c, s, SIDE_FT, lets, flood)
    less = np.where(inside & (level > z), level - got.level, 0.0)
    if (less > BANK_FT).any():
        box = _box(less > BANK_FT)
        o.banks = G.Ground(np.where(less > BANK_FT, less, 0.0)[box].astype("float32"), float(x0 + box[1].start * s), float(y1 - box[0].start * s), s, ground.epsg)
    wet = (got.level > z) & ~inside
    if not wet.any():
        return
    box = _box(wet)
    wet, tf = wet[box], from_origin(x0 + box[1].start * s, y1 - box[0].start * s, s, s)
    near = tuple(distance_transform_edt(~wet, return_distances=False, return_indices=True))  # a point can lie a foot outside its pixel
    r, c = np.divmod(got.door[box], nc)
    gone = s * np.hypot(r - np.arange(box[0].start, box[0].start + wet.shape[0])[:, None], c - np.arange(box[1].start, box[1].start + wet.shape[1]))
    o.wet, o.cell, o.high, o.deep, o.gone = wet, k[got.of[box]][near].astype("int32"), got.level[box][near], got.deep[box][near], gone[near].astype("float32")
    o.x0, o.y1, o.step = float(tf.c), float(tf.f), s
    o.ground = shapely.unary_union([shapely.geometry.shape(g) for g, _ in features.shapes(wet.astype("uint8"), mask=wet, transform=tf)]).buffer(1.0).difference(o.closed)


def past_the_terrain(v: list[Section], top: np.ndarray, ground: G.Ground, past: Optional[Polygon] = None, dam: Optional[np.ndarray] = None, stays: Optional[spill.Stays] = None) -> Polygon:
    """Where the flood beside the sections comes to the end of the terrain: the ground to get too, as far as a flood is followed up a side valley. Empty where the terrain holds it."""
    sides = side_valleys(v, top, ground, past, dam, stays=stays)
    rims = [shapely.get_coordinates(shapely.segmentize(g.exterior, 60.0)) for g in getattr(sides.ground, "geoms", [sides.ground]) if not g.is_empty]
    edge = sides.edge[ground.at(sides.edge) < sides.level]
    p = np.vstack([edge, *rims])
    gone = np.concatenate([np.zeros(len(edge)), *(sides.at(sides.gone, x) for x in rims)])
    a, far = np.arange(8) * math.pi / 4, 2.5 * max(15.0, ground.step)
    around = p[:, None] + far * np.column_stack((np.cos(a), np.sin(a)))
    ends = np.isnan(ground.at(around.reshape(-1, 2))).reshape(-1, 8).any(axis=1)
    if past is not None:
        ends &= ~shapely.contains_xy(past.buffer(2 * far), p)
    if not ends.any():
        return Polygon()
    return shapely.unary_union(shapely.buffer(shapely.points(p[ends]), np.maximum(SIDE_FT - gone[ends], far)))


def _far_side(p: np.ndarray, q: np.ndarray, seen: np.ndarray, wider: float) -> Polygon:
    """The ground on the far side of the line from p to q, seen from a point."""
    u = (q - p) / np.hypot(*(q - p))
    n = np.array([-u[1], u[0]])
    n = n if n @ (seen - (p + q) / 2) < 0 else -n
    p, q = p - wider * u - n, q + wider * u - n
    return Polygon([p, q, q + 2 * SIDE_FT * n, p + 2 * SIDE_FT * n])


def switching(x: Section) -> list[float]:
    """The levels at which ground beside the stream begins to carry flow with all of its depth. FEMA's own sections say it in their file."""
    return [rim for *_, rim, how in x.theirs.still() if how != "T"] if x.theirs is not None else [] if x.lasts else [rim for *_, rim in x.ineffective]


def _hydraulics(x: Section, deep: float = 30.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(levels, flow area, conveyance, water width) of a section at 600 levels up to `deep` feet over its bed. Ground where the water stands still at a level does not count there."""
    level = x.low + np.arange(1, 601) * (max(x.bed - x.low, 0.0) + deep) / 600  # the section may end in a valley far below the stream
    at = np.unique(np.r_[x.sta, [k for k, _ in x.n if x.sta[0] < k < x.sta[-1]]])
    z = np.interp(at, x.sta, x.z)
    mid, dx, high = (at[1:] + at[:-1]) / 2, np.diff(at), (z[1:] + z[:-1]) / 2
    tilt, still = np.hypot(dx, np.diff(z)), np.full(len(mid), -np.inf)
    for a, b, over in x.ineffective:
        still[(mid > a) & (mid < b)] = over
    d = np.where(level[:, None] > still, np.clip(level[:, None] - (np.maximum(high, still) if x.lasts else high), 0.0, None), 0.0)
    run = np.searchsorted([k for k, _ in x.n], mid, side="right") - 1
    k = np.zeros(len(level))
    for i in np.unique(run):  # each stretch of one n carries for itself, as in HEC-RAS
        m = run == i
        a, p = (d[:, m] * dx[m]).sum(axis=1), ((d[:, m] > 0) * tilt[m]).sum(axis=1)
        k += 1.486 / x.n[max(i, 0)][1] * a ** (5 / 3) / np.maximum(p, 0.01) ** (2 / 3)
    return level, np.maximum((d * dx).sum(axis=1), 1e-6), np.maximum(k, 1e-6), np.maximum(((d > 0) * dx).sum(axis=1), 0.01)


def low_water(out: list[Section], flow: Callable[[float], float], slope: float, deep: float = 30.0, held: Optional[dict[int, float]] = None, sea: Optional[float] = None) -> np.ndarray:
    """How high the river stands at each section before the flood: steady flow, section by section from the lower end up, nowhere below critical depth. deep: the most to expect.
    held: the level that a blocked road holds the water at, by the number of the section above it. sea: the level at the lower end where the river's slope does not set it."""
    level, below, held = np.zeros(len(out)), None, dict(held or {})
    if sea is not None:
        held[len(out) - 1] = max(sea, held.get(len(out) - 1, -math.inf))
    for i in range(len(out) - 1, -1, -1):
        x, q = out[i], max(flow(out[i].s), 1.0)
        z, a, k, t = _hydraulics(x, deep)
        head = z + (q / a) ** 2 / 64.4
        full = np.flatnonzero(a * np.sqrt(32.2 * a / t) >= q)
        c = int(full[0]) if len(full) else len(z) - 1  # critical depth
        fits = k[c:] * math.sqrt(slope) >= q if below is None else head[c:] - x.lengths[1] * (2 * q / (k[c:] + below[1])) ** 2 >= below[0]
        j = c + (int(np.argmax(fits)) if fits.any() else len(fits) - 1)
        j = max(j, min(int(np.searchsorted(z, held.get(i, -math.inf))), len(z) - 1))
        level[i], below = z[j], (head[j], k[j])
    return level


def _fill(x: Section, level: float) -> float:
    """Take the ground behind ridges up to where the river stands before the flood. Returns the square feet that are gone."""
    was = x.z
    left, right = x.sta <= x.banks[0], x.sta >= x.banks[1]
    ridge = np.where(left, np.maximum.accumulate(np.where(left, x.z, -np.inf)[::-1])[::-1], np.where(right, np.maximum.accumulate(np.where(right, x.z, -np.inf)), x.z))
    for a, b, _ in x.ineffective:
        behind = (x.sta > a) & (x.sta < b) | (x.sta == x.sta[0]) & (a <= x.sta[0]) | (x.sta == x.sta[-1]) & (b >= x.sta[-1])  # with the ends of the section
        x.z = np.where(behind & (ridge > x.z), np.maximum(x.z, np.minimum(level, ridge - 0.1)), x.z)
    return float(np.trapezoid(x.z - was, x.sta))


def _side_storage(out: list[Section], top: np.ndarray, gr: G.Ground, low: np.ndarray, past: Optional[Polygon] = None, roads: Sequence[float] = (), dam: Optional[np.ndarray] = None,
                  stays: Optional[spill.Stays] = None, points: int = 25) -> float:
    """Give the sections the side valleys beside them as a strip past their end, as wide at each level as holds the same water. A flood spreads at most as fast to the side as down the
    valley (SPREAD), so the water at a place comes from a stretch that reaches as far up and down the river as the place is away from it. All of it at the nearest section would make a strip
    of miles there, and the solution would swing. The stretch ends at a road, which holds the water back. An open road has a section along its top, with little more than the opening in it. That one
    gets none, because beside the road the water stands as high as above it or below it. Of two sections close together beside a road or below the dam the one at the road stands for all of the valley from the
    road on, and HEC-RAS counts its room only over a few feet. So both get one strip, for the valley beside both.
    Ground behind a ridge holds water from the level on at which the river gets over the ridge, and only as much as stands over the ridge: what a hollow there holds below that comes in too slowly to take
    the top off the flood, and without it the flood further down comes out a little higher, not lower.
    low: what the river fills before the flood; roads: how far down the river the others stand; stays: as in side_valleys. Returns the acres."""
    s, tops = np.array([x.s for x in out]), [i for i, x in enumerate(out) if x.bank]
    sides = side_valleys(out, top, gr, past, dam, stays=None if stays is None else stays.at(s))
    if sides.ground.is_empty:
        return 0.0
    step, (r, c) = sides.step, np.nonzero(sides.wet)
    p = np.column_stack((sides.x0 + (c + 0.5) * step, sides.y1 - (r + 0.5) * step))
    from_, deep = s[sides.cell[r, c]], sides.deep[r, c].astype(float)
    full = np.clip((sides.high[r, c] - gr.at(p)) / deep, 0.0, 1.0)
    stops = np.unique(np.clip(np.r_[s[0], np.sort(np.r_[roads, s[tops]]), s[-1]], s[0], s[-1]))
    k = np.clip(np.searchsorted(stops, from_, side="right") - 1, 0, len(stops) - 2)
    half = np.maximum(sides.gone[r, c] / SPREAD, MOUTH_FT / 2)
    a, b = np.maximum(from_ - half, stops[k]), np.minimum(from_ + half, stops[k + 1])
    of = np.r_[s[0], (s[1:] + s[:-1]) / 2, s[-1]]  # the stretch of the river that each section stands for
    for i in tops:
        of[i] = of[i + 1] = s[i]
    counts = [((out[i - 1].lengths[2] if i else 0.0) + (x.lengths[2] if i < len(out) - 1 else 0.0)) / 2 for i, x in enumerate(out)]  # and what HEC-RAS takes it for
    for i, x in enumerate(out):
        one = i - 1 if i and (x.behind or out[i - 1].above) else i
        two = i + 1 if i + 1 < len(out) and (x.above or out[i + 1].behind) else i
        share = np.clip(np.minimum(b, of[two + 1]) - np.maximum(a, of[one]), 0.0, None) / np.maximum(b - a, 1.0)
        mine = share > 1e-4
        q = np.maximum(top[i] - deep[mine], max(x.low, low[i]))
        o = np.argsort(q)
        q, width = q[o], np.cumsum((share * full)[mine][o]) * step**2 / max(sum(counts[one:two + 1]), 1.0)
        if len(q) < 2 or width[-1] < 10.0:
            continue
        n = np.unique(np.searchsorted(width, np.linspace(0.0, width[-1], points)[1:]))  # points a good part of a foot apart: HEC-RAS refuses two at one place
        x.side = np.round(np.column_stack((np.r_[0.0, width[n]], np.r_[q[0], q[n]])), 2)
    return len(r) * step**2 / 43560.0


def beside_channel(a: Section, b: Section, side: int) -> float:
    """How far it is from one section to the next beside the channel, on the left (0) or on the right (1): the ground between them divided by their mean width there.

    HEC-RAS multiplies this length with the mean of the two flow areas, so only this one gives the flood as much room as the valley has. From the middle of one overbank to the middle of the next it is further
    wherever a wide section follows a narrow one. With that length the models of seven dams held 6 to 25% too much water, and their floods got too small on the way down."""
    wide, four = [], []
    for x in (a, b):
        p, q = x.line
        u = (q - p) / max(np.hypot(*(q - p)), 1e-9)
        t = (0.0, x.banks[0]) if side == 0 else (x.banks[1], float(x.sta[-1]))
        wide.append(t[1] - t[0])
        four.append((p + t[0] * u, p + t[1] * u))
    ground = Polygon([*four[0], *four[1][::-1]])
    return float((ground if ground.is_valid else shapely.make_valid(ground)).area) / max(sum(wide) / 2, 1e-9)


def _with_channel(runs: list[tuple[float, float]], b: tuple[float, float], n: float) -> list[tuple[float, float]]:
    """The stream's own Manning's n between the banks."""
    after = [q for a, q in runs if a <= b[1]][-1]
    before = [(round(a, 1), q) for a, q in runs if a < b[0] - 1.0] or [(0.0, runs[0][1])]  # HEC-RAS wants one from the first station on, also where the stream runs along the end of the section
    return before + [(b[0], round(n, 3)), (b[1], after)] + [(round(a, 1), q) for a, q in runs if a > b[1] + 1.0]


def _lead(T: float, bed: float, crest: float, at: float, wide: float, prof: list[tuple[float, float]]) -> list[tuple[float, float, float]]:
    """The ground of the sections in the reservoir, (from, to, level) across the dam: the bed in front of the breach, elsewhere a shelf below the crest and below the spillway."""
    wide = float(np.clip(wide, min(60.0, T - 4.0), T - 4.0))
    a = float(np.clip(at - wide / 2, 2.0, T - 2.0 - wide))
    parts = [(x0, x1, max(min(z0, z1) - (3.0 if min(z0, z1) >= crest - 0.01 else 2.0), bed)) for (x0, z0), (x1, z1) in zip(prof[:-1], prof[1:]) if x1 - x0 > 0.5]
    cuts = sorted({1.0, round(T - 1.0, 1), round(a, 1), round(a + wide, 1), *(x for q in parts for x in q[:2] if 2.5 < x < T - 2.5)})
    out = []
    for x0, x1 in zip(cuts[:-1], cuts[1:]):
        m = (x0 + x1) / 2
        z = bed if a < m < a + wide else next((q[2] for q in parts if q[0] <= m <= q[1]), max(crest - 3.0, bed))
        if out and (abs(out[-1][2] - z) < 0.01 or x1 - x0 < 2.0):
            out[-1] = (out[-1][0], x1, min(z, out[-1][2]))
        else:
            out.append((x0, x1, z))
    return out


def _pool_section(s: float, T: float, lead: list[tuple[float, float, float]], top: float, ax: S2.Axis, end: float) -> Section:
    """The water of the reservoir is in the storage area; this only leads it to the dam."""
    p = ax.at + s * ax.down + ax.middle * ax.left
    line = np.array([p + T / 2 * ax.left, p - T / 2 * ax.left])
    pts = [(0.0, top)]
    for a, b, z in lead:
        pts += [(round(a + 0.4 * (len(pts) > 1), 1), z), (round(b - 0.4 * (b < T - 1.5), 1), z)]
    pts.append((round(T, 1), top))
    deep = min(range(len(lead)), key=lambda i: lead[i][2])
    return Section(s, f"{round(end - s) + 1}", line, T / 2, np.array([x for x, _ in pts]), np.array([z for _, z in pts]), (pts[1 + 2 * deep][0], pts[2 + 2 * deep][0]), [(0.0, 0.035)])
