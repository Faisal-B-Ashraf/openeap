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
from typing import Callable, Container, Optional, Sequence

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPolygon, Point, Polygon

from ..research import downstream as DS
from . import banks
from . import ground as G
from . import ras_cover as RC
from . import large_river, road_tables
from . import ras_scene as S2
from .hms_model import HecError
from .openings import Bank
from .ras_files import Inflow, no_twins
from .still import gets_to, still_ground

FT_PER_MI = 5280.0
RIVER, REACH = "River", "Below dam"
MAX_POINTS = 450  # HEC-RAS takes 500 points a section
MAX_HTAB = 100  # and 100 levels in the table of its hydraulic properties
MAX_N = 18  # and 20 changes of Manning's n
SIDE_FT = 5000.0  # how far up a side valley the river's flood is followed
LEAK_FT = 5.0  # low ground beside the river does not fill if a way out of it lies this much lower than the flood
TURN = math.radians(35.0)  # so much a section may stand off square to the valley where the valley bends
NEAR_SHARE = 0.35  # one of two sections that cross goes where that is nearer to the stream than this share of its length to that side
BACK_SHARE = 0.25  # the stream runs in a loop where the way down the valley is less than this share of the way along the stream
SPREAD = 1.0  # HEC's manual: a flood gathers at 1 foot to the side per foot down the valley, and spreads at 1 to 1 at the most
MOUTH_FT = 1000.0  # the water beside the river comes from at least so much of it
OVER_LOOK_FT = 2.0  # how much higher than in the first look the flood may stand in the end, for the ground it covers
OVER_LOW_FT = 1.0  # the finite volume solution stands this much above the river's own level at the most, where the bed drops
SCOUR_FT = 2640.0  # how far below the dam the channel may be cut down to the streambed
FOOT_FT = 250.0  # the ground at the foot of the dam is the lowest this far below the first section
POUR_FT = 150.0  # so far below the first section the ground is cleared for the breach: the foot of the dam can still lie there, with a narrow channel through it
NEXT_VALLEY_FT = 2.0  # ground this much lower than the stream's own bed belongs to another valley
FALL_FT = 150.0  # the slope of the bed at a place is that over so far up and down the stream, so that a sudden drop gets sections on both sides
WIDER = 0.25  # from there on the distance between sections grows by this share of the way
COVER_FT, BESIDE_FT = 2.0, 400.0  # ground on the stream's line this much higher than its bed within so far above and below: a farm road over a culvert, the deck of a footbridge, the yard over a covered stretch, or a
# narrow channel that the lidar's cells miss
CLEAR_FT = 300.0  # from the section along a road bank to the next ones: between sections close together and unlike each other HEC-RAS swung to 7 times the flow
STUB_FT = 20.0  # length of the two sections in the reservoir. They hold its water too, so that is taken off the storage area's curve.
ACROSS_FT = 22.0  # from the lower one of them to the first section below the dam, in the file. A quarter of it belongs to the reservoir in the solver's cells. With the real distance to the foot of
# the dam (100 to 400 ft) the sections hold more than a small reservoir has near its bottom, and the flood a mile below a dam in Arkansas came out up to 12% too large. At 12 ft it is unstable.
OVER_GROUND_FT = 0.2  # a road stands at least this much over the ground of its section. Where the two lines run into one, HEC-RAS can put two points at the same place and refuse the model.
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
    lasts: bool = False  # its still ground never carries flow itself, only the water above that elevation does: beside and along roads
    side: Optional[np.ndarray] = None  # (width, ground) of the side valleys beside it: they hold water but carry none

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


def closer(v: "Valley", first: float, end: float, step: float, least: float) -> Callable[[float], float]:
    """How far apart the sections may stand at each place: Samuels' rule with the depth and the slope of the bed there, no less than `least`. Where a stream drops over the bank of a large river,
    the flow of a flood swings between two sections 500 ft apart, one above and one below the drop, and the water above it stands too high."""
    s, low = lowest(v, first, end)
    bed = np.minimum.accumulate(low)  # a road or a leftover bank across the stream is no drop
    k = int(FALL_FT / 25.0)
    fall = (np.r_[np.full(k, bed[0]), bed[:-k]] - np.r_[bed[k:], np.full(k, bed[-1])]) / (2 * FALL_FT) if len(s) > k and np.isfinite(bed).all() else np.zeros(len(s))
    deep = np.maximum(v.water.at(s) - bed, 1.0) if v.water is not None else np.interp(s, v.k, v.depth)
    own = np.clip(0.15 * deep / np.maximum(fall, 1e-5), min(least, step), step)
    for i in range(1, len(own)):  # from there they stand wider and wider again
        own[i] = min(own[i], own[i - 1] + WIDER * 25.0)
    for i in range(len(own) - 2, -1, -1):
        own[i] = min(own[i], own[i + 1] + WIDER * 25.0)
    return lambda x: float(np.interp(x, s, own))


@dataclass
class Water:
    """What a first run shows of the largest flood: how high it stands along the river, and the ground past the end of the terrain that it may run on to."""
    s: np.ndarray
    top: np.ndarray
    beyond: Polygon = Polygon()

    def at(self, s) -> np.ndarray:
        return np.interp(s, self.s, self.top)

    @classmethod
    def of(cls, b: S2.Built, top: np.ndarray) -> "Water":
        v = b.scene.valley
        return cls(np.array([x.s for x in v]), top, past_the_terrain(v, top + OVER_LOOK_FT, b.ground, b.scene.past, b.scene.dam_line))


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
        bed = float(np.nanmin(self.ground.at(p + near[:, None] * left)))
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
            k = max(ridge if shut else k, 1)
            cut.append(t[k] > limit + step)
            ends.append(sign * t[max(int(limit / step), 1) if cut[-1] else k])
            low.append(not len(run) and not shut and not cut[-1])
        off = np.arange(ends[0], ends[1] - step / 2, -step)
        z = self.ground.at(p + off[:, None] * left)
        for i in (0, -1):
            z[i] = max(z[i], top) if cut[i] else z[i]
        return off, z, low[0], low[1]


def along_the_top(v: Valley, p: np.ndarray, ang: float, t: np.ndarray, z: np.ndarray, crest: np.ndarray) -> np.ndarray:
    """The ground of a bank section with the road's own profile, taken along its crest, because roads are seldom straight. The opening at the stream is part of it."""
    x, level, _ = banks.profile(v.ground, crest)
    at = shapely.get_coordinates(shapely.line_interpolate_point(LineString(crest), x)) - p
    u = np.maximum.accumulate((at @ np.array([math.sin(ang), -math.cos(ang)])))  # to the right, as the crest runs
    ok = np.isfinite(level)
    road = np.interp(-t, u[ok], level[ok], left=np.nan, right=np.nan)
    return np.where(np.isfinite(road), road, z)


def poured_out(sta: np.ndarray, z: np.ndarray, c: float, floor: float, half: float, slope: float) -> tuple[np.ndarray, np.ndarray]:
    """A section at the foot of the dam as the breach leaves it: the breach goes on through whatever is left of the dam there. Otherwise the flood stands behind that sill, and the flow
    through the breach swings once the reservoir is nearly empty."""
    s = np.unique(np.r_[sta, [x for x in (c - half, c + half) if sta[0] < x < sta[-1]]])
    return s, np.minimum(np.interp(s, sta, z), floor + np.maximum(np.abs(s - c) - half, 0.0) / max(slope, 0.1))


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


def short_of_crossing(lines: list[tuple[float, np.ndarray, float]], ends: np.ndarray, roads: Container[float] = (), gap: float = 10.0) -> np.ndarray:
    """How far each section may go to the left and to the right of the stream so that it ends short of those it would cross: on the inner side of a sharp bend the ground would count twice.
    ends: how far they would like to go. A section along a road is cut short only by another road: the whole length of its bank holds the water back."""
    most = np.array(ends, float)
    for q in _crossings(lines, ends):
        road = [lines[i][0] in roads for i, *_ in q]
        for (i, side, t), own in zip(q, road):
            if not own or all(road):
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


def _feet(gr: G.Ground, channel: np.ndarray, road, crest: np.ndarray, off: float, near: float, room: float) -> dict[int, float]:
    """How far from a road's crest the sections above (-1) and below it (1) stand: where its fill has ended at the stream. A fill can be much wider on one side, with a ramp or a second road on it.
    HEC-RAS refused a road whose lower section still stood on the fill, because its opening lay under the ground there. near: feet beside the stream that are looked at; room: the most."""
    high = road.over - road.bed
    least = min(float(np.clip(30.0 + 2.5 * high, 60.0, 0.5 * CLEAR_FT + 50.0)), room)
    left = np.array([-math.sin(road.angle), math.cos(road.angle)])
    t = np.arange(-near, near + 1.0, max(gr.step, 5.0))
    out = {}
    for sign in (-1, 1):
        far = np.arange(least, max(room, least) + 1.0, 10.0)
        low = np.array([np.nanmin(np.r_[gr.at(_stream_beside(channel, crest, road.angle, sign * x) + t[:, None] * left), 1e9]) for x in far])
        ended = np.flatnonzero(low <= road.bed + off + max(2.0, 0.25 * high))
        out[sign] = float(far[ended[0] if len(ended) else np.argmin(low)])
    return out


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


def _nodes(spans: list[_Span], out: list[Section], gr: G.Ground, off: float, end: float) -> list:
    """The roads as nodes, each between its two sections. In the file the two stand as close together as the road and its culvert allow, because the solver's cells cover only a part of
    the length across a structure; the length that takes away goes to the stretches above and below."""
    from .road_files import Node, barrel_ft, road_width
    from .road_ground import profile

    by, nodes = {round(x.s, 1): i for i, x in enumerate(out)}, []
    for m in spans:
        i, j = by.get(round(m.s - m.reach[-1], 1)), by.get(round(m.s + m.reach[1], 1))
        if i is None or j != i + 1:
            continue
        up, down, wide = out[i], out[j], road_width(m.way)
        x, z = profile(gr, m.line)
        p = shapely.get_coordinates(shapely.line_interpolate_point(LineString(m.line), x))
        sides = []
        for q in (up, down):
            u = (q.line[-1] - q.line[0]) / max(np.hypot(*(q.line[-1] - q.line[0])), 1e-9)
            sta = (p - q.line[0]) @ u
            o = np.argsort(sta)
            s = np.unique(np.round(np.r_[0.0, sta[(sta > 0) & (sta < q.sta[-1])], q.sta[-1]], 1))
            sides.append(_over_ground((s, np.interp(s, sta[o], z[o])), q))  # past the ends of what is known the road goes on level
        pipe = max(wide, min(barrel_ft(m.way), up.lengths[1] - 2.0))
        gone = (up.lengths[1] - pipe - 2.0) / 2
        if gone > 0 and i > 0:
            out[i - 1].lengths = tuple(round(q + gone, 1) for q in out[i - 1].lengths)
            down.lengths = tuple(round(q + gone, 1) for q in down.lengths) if down.lengths[1] else down.lengths
        up.lengths = (round(pipe + 2.0, 1),) * 3
        m.way.top = round(float(sides[0][1].min()) - off, 2)
        nodes.append(Node(m.way, f"{round(end - m.s) + 1}", up, down, sides[0], sides[1], off, 1.0, wide, pipe))
    return nodes


def _over_ground(top: tuple[np.ndarray, np.ndarray], x: Section) -> tuple[np.ndarray, np.ndarray]:
    """A road's profile by the stations of a section, just over the section's own ground where that is higher: a road can run down along the valley past its crossing, and the water beside it
    has to get over the ground there. HEC-RAS refuses a road that lies under the bed of the stream."""
    s = np.unique(np.r_[top[0], x.sta[(x.sta > top[0][0]) & (x.sta < top[0][-1])]])
    return s, np.maximum(np.interp(s, *top), np.interp(s, x.sta, x.z) + OVER_GROUND_FT)


def _joins(out: list[Section], nodes: list, s: float) -> int:
    """The section where a side stream with its mouth at s comes in: the nearest one that HEC-RAS takes, on the stream's own side of every road. It refuses an inflow in the stretches that
    touch a structure ("Lateral inflows cannot be within one cross section of an internal boundary")."""
    at = {id(x): i for i, x in enumerate(out)}
    ups = [at[id(n.up)] for n in nodes]  # each road stands between this section and the next
    free = [i for i in range(1, len(out) - 1) if all(i not in (u - 1, u, u + 1) for u in ups)] or list(range(1, len(out) - 1))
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


def build(run, sheet, http=None, say: Callable[[str], None] = lambda s: None, water: Optional[Water] = None, more: float = 1.0, case: str = "") -> S2.Built:
    """The 1D model of the project. water: what a first run shows; the sections then go up to that, and the side valleys it backs into hold it.
    more: how much further than the list says the sections may go to get there. case: see ras_scene.build."""
    from . import road_ground, roads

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
    n = S2._open_crossings(roads.others(rc, ways, v, case, to), gr, river, float(v.get("opening_ft") or 0.0))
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
    tops, spans = {}, []  # an open bank gets a section along its top; a closed one, or a structure, stands between two sections at its feet
    for w, q, i in crests:
        s = w.road.s
        if not first + CLEAR_FT < s < end - CLEAR_FT or any(abs(s - k) <= CLEAR_FT for k in [*tops, *(m.s for m in spans)]):
            continue
        if w.how == "open":
            tops[s] = (np.array(w.road.at), w.road.angle, q, w.road.level + off)
        else:
            other = min((abs(s - x.road.s) for x, *_ in crests if x is not w), default=math.inf)
            near = max(own or RC.bankfull_width_ft(rc.area_at(s / FT_PER_MI)), 40.0)
            spans.append(_Span(w, s, q, i, _feet(gr, channel, w.road, q[i], off, near, float(np.clip(other / 2 - 20.0, 60.0, CLEAR_FT - 50.0)))))
    fixed = dict(tops)
    for m in spans:
        for sign in (-1, 1):
            fixed[m.s + sign * m.reach[sign]] = (_stream_beside(channel, m.line[m.at], m.way.road.angle, sign * m.reach[sign]), m.way.road.angle)
    banks_at = [s for s in banks_at if all(abs(s - k) > CLEAR_FT for k in fixed)]
    apart = float(v["xs_spacing_ft"])
    want = places(end, first, apart, banks_at, [x["station_ft"] for x in secs], on=list(fixed), closer=closer(val, first, end, apart, float(v["xs_closest_ft"])))
    want = on_the_bed(val, want, fixed, banks_at)
    lines = cut_lines(val, want, fixed=fixed)
    if len(lines) < 5:
        raise HecError("Too few cross sections fit below the dam. Lower their spacing on the HEC-RAS list.")
    per = {k: q for k, _, q in cover.table} if cover is not None else {}
    out: list[Section] = []
    below = {s: (crest_, _stream_beside(channel, p, a, -150.0)) for s, (p, a, crest_, _) in tops.items()}  # the road under or below a section, and the stream above it
    below |= {m.s - m.reach[-1]: (m.line, fixed[m.s - m.reach[-1]][0]) for m in spans}
    chain = []
    bed, cut, dry, sill = run.project.breach_bottom + off, (0.0, 0.0), math.inf, 0.0
    breaches = [(float(v[f"{k}_bottom_width_ft"]), float(v[f"{k}_side_slope"])) for k in ("sdf", "sunny_day") if v.get(f"{k}_bottom_width_ft") is not None]
    pour, slope = max(breaches, default=(0.0, 1.0))
    pour /= 2.0
    likes = [val.reach(q, ang, s)[0] for s, q, ang in lines]
    likes = np.array([(t[0], -t[-1]) for t in likes])
    most = short_of_crossing(lines, side_limits(lines, likes), fixed)
    opens = int((likes > most + 2 * max(gr.step, 5.0)).any(axis=1).sum())
    for (s, q, ang), limit in zip(lines, most):
        t, z, open_l, open_r = val.reach(q, ang, s, tuple(limit))
        if s in tops:
            z = along_the_top(val, q, ang, t, z, tops[s][2])
        left = np.array([-math.sin(ang), math.cos(ang)])
        ends = np.array([q + t[0] * left, q + t[-1] * left])
        sta = t[0] - t
        ok = np.isfinite(z)
        sta, z = sta[ok], z[ok]
        width = own or RC.bankfull_width_ft(rc.area_at(s / FT_PER_MI))
        near = np.flatnonzero(np.abs(sta - t[0]) <= max(width, 40.0))
        if len(near) < 2 or len(sta) < 6:
            continue
        c = float(sta[near[np.argmin(z[near])]])
        b = (max(c - width / 2, sta[0] + 1.0), min(c + width / 2, sta[-1] - 1.0))
        b = (round(b[0], 1), round(b[1], 1))
        if s in tops:  # a bridge has no woods in it: the stream's own n from one side of the opening to the other
            b = slot(sta, z, c, tops[s][3], max(3 * width, 100.0)) or b
        inside, floor = (sta > b[0]) & (sta < b[1]), bed - 0.1 - 0.0002 * (s - first)
        if s - first <= FOOT_FT and inside.any():
            dry = min(dry, float(z[inside].min()))
        if s - first <= SCOUR_FT and inside.any() and z[inside].min() > floor:
            cut = (max(cut[0], float(z[inside].min()) - floor), s - first)
            z = np.where(inside, floor, z)
        if v["breach_floor"] and breaches and s - first <= POUR_FT:
            x, down = poured_out(sta, z, c, floor, pour, slope)
            deep = float((np.interp(x, sta, z) - down).max())
            if deep > 1.0:
                sta, z, sill = x, down, max(sill, deep)
                b = (round(max(c - pour, sta[0] + 1.0), 1), round(min(c + pour, sta[-1] - 1.0), 1))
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
        full, zfull = sta, z
        over = _water_to(gr, *below[s], ends, s in tops) if s in below else None
        sta, z = thin(sta, z, list(b))
        out.append(Section(s, f"{round(end - s) + 1}", ends, c, sta, z, b, ns, ineffective=still_ground(full, zfull, ns, b, over, road=s in fixed), open_end=(open_l, open_r), bank=s in tops, lasts=s in fixed))
        chain.append(val.stream_at(s)[1])
    for i, (a, b) in enumerate(zip(out[:-1], out[1:])):
        ch = max(chain[i + 1] - chain[i], 1.0)
        lob, rob = (float(np.hypot(*(_over(b, k) - _over(a, k)))) for k in (0, 1))
        least = 0.4 * min(ch, float(np.hypot(*(b.at - a.at))))  # over the plain the flood takes the short way across a loop of the stream
        a.lengths = tuple(round(float(np.clip(q, least, 1.6 * ch)), 1) for q in (lob, ch, rob))
        if a.bank:
            # HEC-RAS turns the loss at a section into a force on the water around it. At the section above a road that is the water of the whole plain. It rocked against that force, by 20,000 cfs at
            # a road in Illinois. So the opening gets both losses, and both numbers are the same: HEC-RAS 6.6 takes the one for an expansion where the water contracts.
            a.loss = (min(float(v["bank_expansion"]) + float(v["bank_contraction"]), 1.0),) * 2
    mean = [(float(line.project(Point(to.transform(*t["mouth"])))), large_river.own_flow(t)) for t in rc.joining(float(v["length_mi"])) if t.get("mouth")]
    nodes = _nodes(spans, out, gr, off, end)
    for k in nodes:
        k.stands = road_tables.standing(k)
    held = {i: max(x.bed, k.down.bed) + k.stands for i, x in enumerate(out) for k in nodes if k.up is x and k.shut}
    before = low_water(out, lambda s: float(v["pilot_cfs"]) + float(v["sunny_inflow_cfs"]) + sum(q for k, q in mean if k <= s), float(v["outlet_slope"]), held=held)
    # HEC-RAS holds the water between two sections at one level, near that of the upper one
    wet = np.maximum(before, np.r_[before[0], before[:-1]]) + OVER_LOW_FT
    for x, level in zip(out, wet):
        _fill(x, level)
    for k in nodes:
        k.top_up, k.top_down = _over_ground(k.top_up, k.up), _over_ground(k.top_down, k.down)

    if cut[0] > 1.0:
        to_ = "the streambed at the dam" if run.project.breach.bottom_elev_ft is None else "the bottom of the breach"
        notes.append(f"The lidar shows the water of the stream below the dam, not its bed. The channel is cut down to {to_} ({run.project.breach_bottom:g} ft) down to "
                     f"{first + cut[1]:,.0f} ft below the dam, at most {cut[0]:.0f} ft deep, so that the breach can drain.")
    if sill > 2.0:
        notes.append(f"The foot of the dam still lies in the first {POUR_FT:.0f} ft of the model, at most {sill:.0f} ft above the bottom of the breach. The breach goes on through it, as wide as in the "
                     "dam: otherwise the flood would stand behind that sill.")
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
    width = min(float(v["dam_width_ft"]), 20.0)  # HEC-RAS draws it and does not compute with it
    across = max(width + 2.0, ACROSS_FT)
    up[1].lengths = (across,) * 3
    in_them = lambda e: sum((b - a) * max(e - z, 0.0) for a, b, z in lead)  # noqa: E731 (wet area)
    ev = [(e, round(max(q - in_them(e) * (STUB_FT + across / 4) / 43560.0, 0.0), 2)) for e, q in S2._storage(run, off)]
    ev = S2.rising(ev)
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
    notes += rc.full_rivers(float(v["length_mi"])) + (rc.road_beyond(float(v["length_mi"])) if v.get("roads") != "open" else []) + roads.summary([m.way for m in nodes] + [w for w, _, _ in crests if w.how == "open"], run)
    there = [m.way for m in nodes] + [w for w, _, _ in crests if w.how == "open" and w.road.s in tops]
    lost = [w for w, _, _ in crests if all(w is not q for q in there)]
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
    if water is not None:
        acres = _side_storage(out, water.at([x.s for x in out]) + OVER_LOOK_FT, gr, wet, way.past, [(m.up.s + m.down.s) / 2 for m in nodes], dam_line)
        if acres >= 1.0:
            notes.append(f"About {acres:,.0f} acres of side valleys that the largest flood backs into count as storage beside the river.")
    line_ = np.array([up[0].at, up[1].at] + [q.at for q in out])
    sc = Scene1D(d.name, line_, up + out, f"{round(end) + 1}", S2._pool(ax, way.known, L), ev, dam_line, prof, width, C, 1.0, out[-1].line,
                 float(v["outlet_slope"]), float(v["pilot_cfs"]), inflows, float(v["htab_ft"]), float(v["xs_spacing_ft"]), nodes, way.past)
    say(f"1D model: {len(out)} cross sections over {end / FT_PER_MI:.1f} miles, on average {np.mean([x.sta[-1] for x in out]):,.0f} ft long")
    walls = [Bank(b.s, b.sta, b.z, a.sta, a.z) for a, b in zip(out[:-2], out[1:-1]) if b.bank]
    return S2.Built(sc, gr, epsg, off, shift + from_left, shift, shift + L, low, river[:np.searchsorted(val.sta, end) + 1], ax, notes, cover, walls, there, secs, dry if math.isfinite(dry) else math.nan)


@dataclass
class Sides:
    """The side valleys that the flood backs into, beyond the ends of the sections, and the river's water beside them."""
    ground: object  # Polygon or MultiPolygon, empty where there are none
    edge: np.ndarray  # points along the ends of the sections
    level: np.ndarray  # the river's water at each
    cell: np.ndarray  # the nearest section of each
    s: np.ndarray  # how far down the river each is
    x0: float = 0.0
    y1: float = 0.0
    step: float = 1.0
    of: Optional[np.ndarray] = None  # pixels: the edge point where the water of each comes from
    closed: object = None  # where the flood is not followed: behind the dam and past the end of the model

    def nearest(self, p: np.ndarray) -> np.ndarray:
        """The edge point whose water stands at each of the points in the side valleys."""
        from scipy.spatial import cKDTree

        if self.of is None:
            return cKDTree(self.edge).query(p)[1]
        c = np.clip(((p[:, 0] - self.x0) / self.step).astype(int), 0, self.of.shape[1] - 1)
        r = np.clip(((self.y1 - p[:, 1]) / self.step).astype(int), 0, self.of.shape[0] - 1)
        return self.of[r, c]


def side_valleys(v: list[Section], top: np.ndarray, ground: G.Ground, area, past: Optional[Polygon] = None, dam: Optional[np.ndarray] = None, foot: bool = False) -> Sides:
    """Ground beyond the ends of the sections that is lower than the river's water where the two meet, no lower than the river's bed there, and joined to the
    flood; at most SIDE_FT away. past: the ground beyond the lower end of the model. dam: the dam's line; a valley that meets the stream at the foot of the dam fills beside it, not
    behind it. foot: with the ground between the first section and the dam."""
    at, level, bed, near, s = [], [], [], [], []
    if foot:
        p, q = v[0].line[0], v[0].line[-1]
        at.append(p + np.linspace(0.0, 1.0, max(int(np.hypot(*(q - p)) / 30.0), 1) + 1)[:, None] * (q - p))
        n = len(at[0])
        level.append(np.full(n, float(top[0])))
        bed.append(np.full(n, v[0].low - 1.0))
        near.append(np.zeros(n, int))
        s.append(np.full(n, v[0].s))
    for k in range(len(v) - 1):
        for end in (0, -1):
            p, q = v[k].line[end], v[k + 1].line[end]
            f = np.linspace(0.0, 1.0, max(int(np.hypot(*(q - p)) / 30.0), 1) + 1)
            at.append(p + f[:, None] * (q - p))
            level.append(top[k] * (1 - f) + top[k + 1] * f)
            bed.append(v[k].low * (1 - f) + v[k + 1].low * f - 1.0)
            near.append(k + (f > 0.5))
            s.append(v[k].s * (1 - f) + v[k + 1].s * f)
    out = Sides(MultiPolygon(), np.vstack(at), np.concatenate(level), np.concatenate(near).astype(int), np.concatenate(s))
    behind = _far_side(v[0].line[0], v[0].line[-1], v[1].at, 1000.0) if dam is None else _far_side(dam[0], dam[-1], v[0].at, 0.0)
    out.closed = shapely.unary_union([behind, _far_side(v[-1].line[0], v[-1].line[-1], v[-2].at, 0.0), *([past] if past is not None else [])])
    _spread(out, np.concatenate(bed), ground, area, v)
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


def _spread(o: Sides, bed: np.ndarray, ground: G.Ground, area, v: list[Section], near_ft: float = 60.0) -> None:
    """Let the water run from the edge points over the low ground outside `area`, but not into o.closed nor past the end of the model. A place gets its water from the nearest edge point that its own piece of low ground is
    joined to, not from one across a ridge; and where the river falls fast, from one further down, as low as the place itself. Ground lower than that fills only where nothing leads out of it."""
    from rasterio import features
    from rasterio.transform import from_origin
    from scipy.ndimage import distance_transform_edt, label
    from scipy.spatial import cKDTree

    wet = np.flatnonzero(ground.at(o.edge) < o.level)
    if not len(wet):
        return
    at, level, floor = o.edge[wet], o.level[wet], bed[wet]
    s = max(15.0, ground.step)
    gx1, gy0 = ground.x0 + ground.z.shape[1] * ground.step, ground.y1 - ground.z.shape[0] * ground.step
    (x0, y0), (x1, y1) = np.maximum(at.min(axis=0) - SIDE_FT, (ground.x0, gy0)), np.minimum(at.max(axis=0) + SIDE_FT, (gx1, ground.y1))
    nr, nc = int((y1 - y0) / s), int((x1 - x0) / s)
    if nr < 1 or nc < 1:
        return
    tf = from_origin(x0, y1, s, s)
    known = features.rasterize([(area, 1), (o.closed, 2)], out_shape=(nr, nc), transform=tf, dtype="uint8")
    r, c = np.nonzero(known == 0)
    p = np.column_stack((x0 + (c + 0.5) * s, y1 - (r + 0.5) * s))
    z = ground.at(p)
    known = known == 1  # the pixels whose water is known: of the sections, too high for any, or within reach
    known[r[z >= level.max()], c[z >= level.max()]] = True
    m = z < level.max()
    r, c, p, z = r[m], c[m], p[m], z[m]
    far, i = cKDTree(at).query(p, distance_upper_bound=SIDE_FT)
    m = np.isfinite(far)
    r, c, p, z, far, i = r[m], c[m], p[m], z[m], far[m], i[m]
    m = _past_end(v, p)
    if m.any():
        grid = np.zeros((nr, nc), bool)
        grid[r[m], c[m]] = True
        o.closed = shapely.unary_union([o.closed, *(shapely.geometry.shape(g) for g, _ in features.shapes(grid.astype("uint8"), mask=grid, transform=tf))])
        r, c, p, z, far, i = r[~m], c[~m], p[~m], z[~m], far[~m], i[~m]
    known[r, c] = True
    plain = i.copy()
    beside = np.flatnonzero((far <= near_ft + 2 * s) & (z < level[i]) & (z >= floor[i]))  # where the water leaves the edge
    first = i[beside]

    def from_(can: np.ndarray, m: np.ndarray) -> None:
        """The pixels m get their water from the nearest of the edge points `can` where the river's bed is no higher than they are."""
        foot = np.floor(z[m])
        o = np.argsort(foot, kind="stable")
        for q in np.split(m[o], np.flatnonzero(np.diff(foot[o])) + 1):
            fit = can[floor[can] <= np.floor(z[q[0]])]
            d, j = cKDTree(at[fit]).query(p[q], distance_upper_bound=SIDE_FT) if len(fit) else (np.full(len(q), np.inf), None)
            ok = np.isfinite(d)
            if ok.any():
                i[q[ok]] = fit[j[ok]]
            good[q] = ok & (z[q] < level[i[q]])

    good = (z < level[i]) & (z >= floor[i])
    if (z < floor[i]).any():
        from_(np.arange(len(at)), np.flatnonzero(z < floor[i]))
    for _ in range(5):
        grid = np.zeros((nr, nc), bool)
        grid[r[good], c[good]] = True
        piece = label(grid)[0][r, c]
        joined = np.unique(np.column_stack((piece[beside], first))[good[beside]], axis=0)  # the edge points that each piece of low ground is joined to
        good &= np.isin(piece, joined[:, 0])
        wrong = good & ~np.isin(piece.astype(np.int64) * len(at) + i, joined[:, 0].astype(np.int64) * len(at) + joined[:, 1])
        if not wrong.any():
            break
        for k in np.unique(piece[wrong]):
            from_(joined[joined[:, 0] == k, 1], np.flatnonzero(wrong & (piece == k)))
    m, water = _pools(known, r, c, z, np.where(good, i, -1), np.where((far <= 2 * s) & (z < level[plain]), plain, -1), level)
    i[m], good[m] = water, True
    if not good.any():
        return
    grid = np.zeros((nr, nc), bool)
    grid[r[good], c[good]] = True
    of = np.zeros((nr, nc), int)
    of[r[good], c[good]] = wet[i[good]]
    o.of = of[tuple(distance_transform_edt(~grid, return_distances=False, return_indices=True))]
    o.x0, o.y1, o.step = float(x0), float(y1), s
    o.ground = shapely.unary_union([shapely.geometry.shape(g) for g, _ in features.shapes(grid.astype("uint8"), mask=grid, transform=tf)]).buffer(1.0).difference(o.closed)


def _pools(known: np.ndarray, r: np.ndarray, c: np.ndarray, z: np.ndarray, of: np.ndarray, beside: np.ndarray, level: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Low ground that fills because the water next to it runs in and nothing leads out of it, such as a quarry beside the river. A hillside that falls away from the river does not fill.
    known: pixels that are among the points, or of the sections, or too high for any water; r, c, z: the points' pixels and ground; of: the edge point their water comes from, -1 where they
    are dry; beside: the edge point right beside them whose water runs onto them, -1 for none. Returns (which points fill, from which edge point)."""
    from scipy.ndimage import distance_transform_edt, label

    shape = known.shape[0] + 2, known.shape[1] + 2  # with a rim, so that every pixel has four neighbors
    r, c = r + 1, c + 1
    source = np.full(shape, -1)
    source[r, c] = np.where(of >= 0, of, beside)
    if (source < 0).all():
        return np.zeros(0, int), np.zeros(0, int)
    wet = np.zeros(shape, bool)
    wet[r, c] = of >= 0
    near = source[tuple(distance_transform_edt(source < 0, return_distances=False, return_indices=True))][r, c]  # each place would fill to the level of the water nearest to it
    low = np.flatnonzero((of < 0) & (z < level[near]))
    grid = np.zeros(shape, bool)
    grid[r[low], c[low]] = True
    n = label(grid)[0][r[low], c[low]]
    top = np.full(shape, -np.inf)  # how high the ground or the water stands. Not known: it may lead anywhere
    top[1:-1, 1:-1][known] = np.inf
    top[r, c] = np.maximum(z, level[near])
    shut, fed = np.ones(int(n.max(initial=0)) + 1, bool), np.zeros(int(n.max(initial=0)) + 1, bool)
    fed[n[beside[low] >= 0]] = True
    for a, b in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        q = r[low] + a, c[low] + b
        shut[n[top[q] < level[near[low]] - LEAK_FT]] = False
        fed[n[wet[q]]] = True
    low = low[shut[n] & fed[n]]
    return low, near[low]


def past_the_terrain(v: list[Section], top: np.ndarray, ground: G.Ground, past: Optional[Polygon] = None, dam: Optional[np.ndarray] = None) -> Polygon:
    """Where the flood beside the sections comes to the end of the terrain: the ground to get too, as far as a flood is followed up a side valley. Empty where the terrain holds it."""
    sides = side_valleys(v, top, ground, _along(v), past, dam)
    rims = [shapely.get_coordinates(shapely.segmentize(g.exterior, 60.0)) for g in getattr(sides.ground, "geoms", [sides.ground]) if not g.is_empty]
    edge = sides.edge[ground.at(sides.edge) < sides.level]
    p = np.vstack([edge, *rims])
    gone = np.concatenate([np.zeros(len(edge)), *(np.hypot(*(x - sides.edge[sides.nearest(x)]).T) for x in rims)])  # how far the water has come from the river
    a, far = np.arange(8) * math.pi / 4, 2.5 * max(15.0, ground.step)
    around = p[:, None] + far * np.column_stack((np.cos(a), np.sin(a)))
    ends = np.isnan(ground.at(around.reshape(-1, 2))).reshape(-1, 8).any(axis=1)
    if past is not None:
        ends &= ~shapely.contains_xy(past.buffer(2 * far), p)
    if not ends.any():
        return Polygon()
    return shapely.unary_union(shapely.buffer(shapely.points(p[ends]), np.maximum(SIDE_FT - gone[ends], far)))


def _along(v: list[Section]):
    """The ground between the first section and the last."""
    return shapely.unary_union([between(a, b).buffer(0.5) for a, b in zip(v[:-1], v[1:])])


def _far_side(p: np.ndarray, q: np.ndarray, seen: np.ndarray, wider: float) -> Polygon:
    """The ground on the far side of the line from p to q, seen from a point."""
    u = (q - p) / np.hypot(*(q - p))
    n = np.array([-u[1], u[0]])
    n = n if n @ (seen - (p + q) / 2) < 0 else -n
    p, q = p - wider * u - n, q + wider * u - n
    return Polygon([p, q, q + 2 * SIDE_FT * n, p + 2 * SIDE_FT * n])


def _hydraulics(x: Section, deep: float = 30.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(levels, flow area, conveyance, water width) of a section at 600 levels up to `deep` feet over its bed. Ground where the water stands still at a level does not count there."""
    level = x.low + np.arange(1, 601) * deep / 600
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


def low_water(out: list[Section], flow: Callable[[float], float], slope: float, deep: float = 30.0, held: Optional[dict[int, float]] = None) -> np.ndarray:
    """How high the river stands at each section before the flood: steady flow, section by section from the lower end up, nowhere below critical depth. deep: the most to expect.
    held: the level that a blocked road holds the water at, by the number of the section above it."""
    level, below = np.zeros(len(out)), None
    for i in range(len(out) - 1, -1, -1):
        x, q = out[i], max(flow(out[i].s), 1.0)
        z, a, k, t = _hydraulics(x, deep)
        head = z + (q / a) ** 2 / 64.4
        full = np.flatnonzero(a * np.sqrt(32.2 * a / t) >= q)
        c = int(full[0]) if len(full) else len(z) - 1  # critical depth
        fits = k[c:] * math.sqrt(slope) >= q if below is None else head[c:] - x.lengths[1] * (2 * q / (k[c:] + below[1])) ** 2 >= below[0]
        j = c + (int(np.argmax(fits)) if fits.any() else len(fits) - 1)
        j = max(j, min(int(np.searchsorted(z, (held or {}).get(i, -math.inf))), len(z) - 1))
        level[i], below = z[j], (head[j], k[j])
    return level


def _fill(x: Section, level: float) -> None:
    """Take the ground behind ridges up to where the river stands before the flood."""
    left, right = x.sta <= x.banks[0], x.sta >= x.banks[1]
    ridge = np.where(left, np.maximum.accumulate(np.where(left, x.z, -np.inf)[::-1])[::-1], np.where(right, np.maximum.accumulate(np.where(right, x.z, -np.inf)), x.z))
    for a, b, _ in x.ineffective:
        behind = (x.sta > a) & (x.sta < b) | (x.sta == x.sta[0]) & (a <= x.sta[0]) | (x.sta == x.sta[-1]) & (b >= x.sta[-1])  # with the ends of the section
        x.z = np.where(behind & (ridge > x.z), np.maximum(x.z, np.minimum(level, ridge - 0.1)), x.z)


def _side_storage(out: list[Section], top: np.ndarray, gr: G.Ground, low: np.ndarray, past: Optional[Polygon] = None, roads: Sequence[float] = (), dam: Optional[np.ndarray] = None,
                  points: int = 25) -> float:
    """Give the sections the side valleys beside them as a strip past their end, as wide at each level as holds the same water. A flood spreads at most as fast to the side as down the
    valley (SPREAD), so the water at a place comes from a stretch that reaches as far up and down the river as the place is away from it. All of it at the nearest section would make a strip
    of miles there, and the solution would swing. The stretch ends at a road, which holds the water back. An open road has a section along its top, with little more than the opening in it. That one
    gets none, because beside the road the water stands as high as above it or below it. low: what the river fills before the flood; roads: how far down the river the others stand. Returns the
    acres."""
    sides = side_valleys(out, top, gr, _along(out), past, dam)
    if sides.ground.is_empty:
        return 0.0
    step = max(15.0, gr.step)
    x0, y0, x1, y1 = sides.ground.bounds
    X, Y = np.meshgrid(np.arange(x0, x1, step) + step / 2, np.arange(y0, y1, step) + step / 2)
    p = np.column_stack((X.ravel(), Y.ravel()))
    p = p[shapely.contains_xy(sides.ground, p[:, 0], p[:, 1])]
    z = gr.at(p)
    p, z = p[~np.isnan(z)], z[~np.isnan(z)]
    if not len(z):
        return 0.0
    e = sides.nearest(p)
    s, tops = np.array([x.s for x in out]), [i for i, x in enumerate(out) if x.bank]
    stops = np.unique(np.clip(np.r_[s[0], np.sort(np.r_[roads, s[tops]]), s[-1]], s[0], s[-1]))
    k = np.clip(np.searchsorted(stops, sides.s[e], side="right") - 1, 0, len(stops) - 2)
    half = np.maximum(np.hypot(*(p - sides.edge[e]).T) / SPREAD, MOUTH_FT / 2)
    a, b = np.maximum(sides.s[e] - half, stops[k]), np.minimum(sides.s[e] + half, stops[k + 1])
    of = np.r_[s[0], (s[1:] + s[:-1]) / 2, s[-1]]  # the stretch of the river that each section stands for
    for i in tops:
        of[i] = of[i + 1] = s[i]
    for i, x in enumerate(out):
        share = np.clip(np.minimum(b, of[i + 1]) - np.maximum(a, of[i]), 0.0, None) / np.maximum(b - a, 1.0)
        mine = share > 1e-4
        q = np.maximum(z[mine] + top[i] - sides.level[e[mine]], max(x.low, low[i]))  # as deep below the flood as it lies below the flood at the valley's mouth
        o = np.argsort(q)
        long = ((out[i - 1].lengths[2] if i else 0.0) + (x.lengths[2] if i < len(out) - 1 else 0.0)) / 2
        q, width = q[o], np.cumsum(share[mine][o]) * step**2 / max(long, 1.0)
        if len(q) < 2 or width[-1] < 10.0:
            continue
        n = np.unique(np.searchsorted(width, np.linspace(0.0, width[-1], points)[1:]))  # points a good part of a foot apart: HEC-RAS refuses two at one place
        x.side = np.round(np.column_stack((np.r_[0.0, width[n]], np.r_[q[0], q[n]])), 2)
    return len(z) * step**2 / 43560.0


def _over(x: Section, side: int) -> np.ndarray:
    """The middle of the flow on one overbank."""
    a, b = x.line
    u = (b - a) / max(np.hypot(*(b - a)), 1e-9)
    t = x.banks[0] * 0.6 if side == 0 else x.banks[1] + 0.4 * (x.sta[-1] - x.banks[1])
    return a + t * u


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
