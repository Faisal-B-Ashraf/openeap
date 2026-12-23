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
from typing import Callable, Optional

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPolygon, Point, Polygon

from ..research import downstream as DS
from . import ground as G
from . import ras_cover as RC
from . import ras_read
from . import ras_scene as S2
from .hms_model import HecError
from .openings import Bank
from .ras_files import Inflow

FT_PER_MI = 5280.0
RIVER, REACH = "River", "Below dam"
MAX_POINTS = 450  # HEC-RAS takes 500 points a section
MAX_HTAB = 100  # and 100 levels in the table of its hydraulic properties
MAX_N = 18  # and 20 changes of Manning's n
MAX_INEFF = 8
SIDE_FT = 5000.0  # how far up a side valley the river's flood is followed
SCOUR_FT = 2640.0  # how far below the dam the channel may be cut down to the streambed
CLEAR_FT = 300.0  # from the section along a road bank to the next ones: between sections close together and unlike each other HEC-RAS swung to 7 times the flow
STUB_FT = 20.0  # length of the two sections in the reservoir; its water is in the storage area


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
    ineffective: list[tuple[float, float, float]] = field(default_factory=list)  # (from, to, holds still water up to this elevation)
    open_end: tuple[bool, bool] = (False, False)  # the ground there is lower than the section should reach
    bank: bool = False  # it runs along the top of a road or railroad bank
    loss: Optional[tuple[float, float]] = None  # (expansion, contraction) on the way to the next section, as shares of the change in velocity head
    side: Optional[np.ndarray] = None  # (width, ground) of the side valleys beside it: they hold water but carry none

    @property
    def low(self) -> float:
        return float(self.z.min())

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


def places(end: float, first: float, step: float, keep_off: list[float], results_at: list[float] = (), gap: float = 75.0, on: list[float] = ()) -> np.ndarray:
    """Distances below the dam for the sections: close together at the dam, then every `step`, none beside or on the banks of `keep_off`. The one
    nearest to each place where results are reported moves there. The banks of `on` get one each, with none close beside it."""
    out, d = [first], min(step, 100.0)
    while out[-1] + d < end - 0.5 * step:
        out.append(out[-1] + d)
        d = min(step, d * 1.25)
    out.append(end)
    taken = {0, len(out) - 1}
    for s in results_at:
        i = int(np.argmin(np.abs(np.array(out) - s)))
        if i not in taken and out[i - 1] + 90.0 < s < out[i + 1] - 90.0:
            out[i] = float(s)
            taken.add(i)
    keep = [s for i, s in enumerate(out) if i in (0, len(out) - 1) or not (any(abs(s - k) < gap for k in keep_off) or any(abs(s - k) < CLEAR_FT for k in on))]
    return np.unique(np.r_[keep, list(on)])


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
    water: Optional[tuple[np.ndarray, np.ndarray]] = None  # (stations, water levels) of a first run: used instead of the screening flood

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
        """The valley's direction: the river's chord over a valley width both ways, so that bends of the stream do not count."""
        h = float(np.clip(np.interp(s, self.k, self.half["left"] + self.half["right"]), 500.0, 1500.0))
        a, b = max(s - h, 0.0), min(s + h, self.sta[-1])
        p, q = (np.array([np.interp(x, self.sta, self.river[:, 0]), np.interp(x, self.sta, self.river[:, 1])]) for x in (a, b))
        return math.atan2(*(q - p)[::-1])

    def reach(self, p: np.ndarray, angle: float, s: float) -> tuple[np.ndarray, np.ndarray, bool, bool]:
        """(offsets, ground) of the section through p, + to the left; and whether each end stays under the height it should reach."""
        left = np.array([-math.sin(angle), math.cos(angle)])
        deep = float(np.interp(s, self.k, self.depth))
        step = max(self.ground.step, 5.0)
        near = np.arange(-60.0, 61.0, step)
        bed = float(np.nanmin(self.ground.at(p + near[:, None] * left)))
        if self.water is not None:
            deep = max(float(np.interp(s, *self.water)) - bed, 1.0)
        top = bed + deep + max(self.rise * deep, 5.0)
        ends, low = [], []
        for sign, side in ((1, "left"), (-1, "right")):
            most = self.more * (1.5 * float(np.interp(s, self.k, self.half[side])) + self.room)
            t = np.arange(0.0, most + step, step)
            z = self.ground.at(p + sign * t[:, None] * left)
            gone = np.flatnonzero(np.isnan(z))
            z = z[:gone[0]] if len(gone) else z
            above = z >= top
            run = np.flatnonzero(above[:-3] & above[1:-2] & above[2:-1] & above[3:]) if len(z) > 4 else np.array([], int)
            k = int(run[0]) + 1 if len(run) else len(z) - 1
            ends.append(sign * t[max(k, 1)])
            low.append(not len(run))
        off = np.arange(ends[0], ends[1] - step / 2, -step)
        return off, self.ground.at(p + off[:, None] * left), low[0], low[1]


def road_bank(v: Valley, s: float, least_ft: float = 3.0) -> Optional[tuple[np.ndarray, float, float, float]]:
    """(point, direction of the valley there, height, level at which water runs over) of the line along the top of the road bank that crosses the stream near s: the line that holds
    water back the highest before it runs over somewhere beside the opening, over what the ground above and below it does. None under `least_ft`."""
    p0, a0 = v.stream_at(s)[0], v.heading(s)
    wide = {side: float(np.clip(0.95 * np.interp(s, v.k, v.half[side]), 150.0, 1000.0)) for side in v.half}
    best = None
    for turn in np.radians(np.arange(-55, 56, 5.0)):
        a = a0 + turn
        down, left = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        far = 1.0 / math.cos(turn)  # a line off square crosses more of the valley
        t = np.r_[-np.arange(40.0, far * wide["right"] + 1.0, 15.0), np.arange(40.0, far * wide["left"] + 1.0, 15.0)]  # not the opening itself
        z = np.array([v.ground.at(p0 + k * down + t[:, None] * left) for k in range(-280, 281, 20)])
        if np.isnan(z).mean(axis=1).max() > 0.2:
            continue
        near = np.array([np.fmax.reduce(z[i - 2:i + 3]) for i in range(2, len(z) - 2)])  # within 40 ft up or down the stream: roads are seldom straight
        top = np.nanpercentile(near, 15, axis=1)  # the water passes the lowest parts first; a gap in a few places is another small opening
        off = np.nanmean(np.clip(top[:, None] - z[2:-2], 0.0, 30.0), axis=1)  # how far the line itself lies under that, on average
        for i in range(7, 18):  # 100 ft up and down the stream
            h = top[i] - max(top[i - 5], top[i - 7], top[i + 5], top[i + 7])
            score = h - 0.1 * off[i]  # of lines that hold back the same, the one that keeps to the road
            if best is None or score > best[3] + 1e-6:
                best = (p0 + (20.0 * i - 240.0) * down, a, float(h), score, float(top[i]))
    if best is None or best[2] < least_ft:
        return None
    p, a, h, _, over = best
    left = np.array([-math.sin(a), math.cos(a)])
    on = shapely.get_coordinates(LineString(v.channel).intersection(LineString([p - 250.0 * left, p + 250.0 * left])))
    return (on[np.argmin(np.hypot(*(on - p).T))] if len(on) else p), a, h, over  # where the line crosses the stream


def along_the_top(v: Valley, p: np.ndarray, ang: float, t: np.ndarray, z: np.ndarray, height: float) -> np.ndarray:
    """The ground of a bank section with the road where it is highest within 40 ft up or down the stream, because roads are seldom straight.
    The opening, from the stream to where the road first comes up on each side, stays as it is."""
    down, left = np.array([math.cos(ang), math.sin(ang)]), np.array([-math.sin(ang), math.cos(ang)])
    top = np.fmax.reduce([v.ground.at(p + k * down + t[:, None] * left) for k in np.arange(-40.0, 41.0, 10.0)])
    c = int(np.argmin(np.where(np.abs(t) <= 60.0, z, np.inf)))  # the stream, where the line crosses it
    up = (top >= z[c] + 0.6 * height) & (np.abs(t - t[c]) > 10.0)
    a = c - int(np.argmax(up[c::-1])) if up[c::-1].any() else 0
    b = c + int(np.argmax(up[c:])) if up[c:].any() else len(t) - 1
    k = np.arange(len(t))
    return np.where((k <= a) | (k >= b), np.fmax(z, top), z)


def slot(sta: np.ndarray, z: np.ndarray, c: float, over: float, widest: float) -> Optional[tuple[float, float]]:
    """The edges of the opening in a bank, 0.6 of the way up to where water runs over it. None when it is wider than `widest`: then ground beside the
    stream lies in the opening too."""
    k = int(np.argmin(np.abs(sta - c)))
    dry = z >= z[k] + 0.6 * (over - z[k])
    if dry[k] or not dry[:k].any() or not dry[k:].any():
        return None
    a, b = float(sta[k - int(np.argmax(dry[k::-1]))]), float(sta[k + int(np.argmax(dry[k:]))])
    return (round(a, 1), round(b, 1)) if b - a <= widest else None


def cut_lines(v: Valley, at: np.ndarray, turns: int = 60, fixed: Optional[dict] = None) -> list[tuple[float, np.ndarray, float]]:
    """(distance, point on the stream, direction of the valley) of each section, turned until neighbours do not cross. One that still does goes.
    fixed: distance -> (point, direction) of the sections that stay as they are."""
    fixed = fixed or {}
    P = [fixed[s][0] if s in fixed else v.stream_at(s)[0] for s in at]
    ang = np.unwrap([fixed[s][1] if s in fixed else v.heading(s) for s in at])
    hold = np.array([s in fixed for s in at])

    def lines(which=None, old=None):
        out = list(old) if old else [None] * len(P)
        for i in (range(len(P)) if which is None else which):
            off, *_ = v.reach(P[i], ang[i], at[i])
            left = np.array([-math.sin(ang[i]), math.cos(ang[i])])
            out[i] = LineString([P[i] + off[0] * left, P[i] + off[-1] * left])
        return out

    def crossing(L):
        return [(i, j) for i in range(len(L)) for j in range(i + 1, min(i + 12, len(L))) if L[i].intersects(L[j])]

    L = lines()
    for _ in range(turns):
        bad = crossing(L)
        if not bad:
            break
        touch = sorted({k for i, j in bad for k in range(max(i - 2, 0), min(j + 3, len(P)))})
        new = ang.copy()
        for k in touch:
            if hold[k]:
                continue
            a, b = max(k - 1, 0), min(k + 1, len(P) - 1)
            new[k] = 0.25 * ang[a] + 0.5 * ang[k] + 0.25 * ang[b]
        ang = new
        L = lines(touch, L)
    keep = list(range(len(P)))
    while True:
        bad = crossing([L[k] for k in keep])
        if not bad:
            break
        count = np.bincount([k for q in bad for k in q], minlength=len(keep)) * np.where(hold[keep], 0.45, 1.0)
        count[[0, -1]] = -1  # the first and the last one stay
        keep.pop(int(np.argmax(count)))
    return [(float(at[k]), P[k], float(ang[k])) for k in keep]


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


def still_water(sta: np.ndarray, z: np.ndarray, banks: tuple[float, float], least_ft: float = 60.0, deep_ft: float = 2.0) -> list[tuple[float, float, float]]:
    """Low ground behind higher ground, seen from the stream: it stores water but carries none until the water passes the ridge."""
    out = []
    for side in (-1, 1):
        k = np.flatnonzero(sta >= banks[1]) if side > 0 else np.flatnonzero(sta <= banks[0])[::-1]
        if len(k) < 3:
            continue
        top = np.maximum.accumulate(z[k])
        i = 1
        while i < len(k):
            if z[k[i]] >= top[i - 1]:
                i += 1
                continue
            j = i
            while j < len(k) and z[k[j]] < top[i - 1]:
                j += 1
            a, b = sta[k[i - 1]], sta[k[min(j, len(k) - 1)]]
            if abs(b - a) >= least_ft and top[i - 1] - z[k[i:j]].min() >= deep_ft:
                out.append((float(min(a, b)), float(max(a, b)), round(float(top[i - 1]), 2)))
            i = j + 1
    out.sort(key=lambda q: q[0] - q[1])  # the widest ones, if there are many
    return sorted(out[:MAX_INEFF])


# ------------------------------------------------------------------ the scene


def _clear_of_dam(val: Valley, ax: S2.Axis, foot: float, end: float) -> float:
    """How far down the river the stream has come `foot` feet away from the dam's line. It may run along the dam before it turns away."""
    s = np.arange(0.0, min(10.0 * foot, 0.3 * end), 10.0)
    off = np.array([(val.stream_at(x)[0] - ax.at) @ ax.down for x in s])
    near = np.flatnonzero(off < foot)
    near = near[near < np.argmax(off >= foot)] if (off >= foot).any() else near  # a later bend back past the dam does not count
    return float(s[near[-1]] + 10.0) if len(near) and near[-1] + 1 < len(s) else foot


def build(run, sheet, http=None, say: Callable[[str], None] = lambda s: None, water: Optional[tuple] = None, more: float = 1.0) -> S2.Built:
    """The 1D model of the project. water: (stations, highest water) of a first run that rose above the end of a section; the sections then go up to
    that. more: how much further than the list says they may go to get there."""
    d, v = run.project.dam, sheet.values()
    rc = S2.Reach.of(run)
    off, epsg, toe, notes = S2.datum_of(v), int(v["epsg"]), float(v["toe_ft"]), []
    to = S2.projection(epsg)
    way = S2.valley_of(run, rc, v, to)
    river, secs = way.river, way.secs
    L, crest = float(d.crest_length_ft), d.crest + off
    gr, ax, ro = S2.dam_in_ground(run, rc, way.known, to, epsg, off, toe, v, http, say, notes)
    spots = [to.transform(c["longitude"], c["latitude"]) for c, _ in S2.openings(rc) if rc.within([c], float(v["length_mi"]))]
    n = S2._open_crossings(spots, gr, river, 0.0) if spots else 0
    cover = S2._cover(rc, gr, river, way.known, epsg, v, http, say, notes) if str(v["n_by"]) == "cover" else None
    channel = cover.line if cover is not None else RC.channel_line(gr, river)

    val = Valley(river, channel, secs, gr, float(v["xs_rise"]), float(v["margin_ft"]), more, water)
    end = min(secs[-1]["station_ft"], float(val.sta[-1]))
    foot = toe if sheet.var("toe_ft").changed else S2.foot_of_dam(gr, ax, ro, L, toe)
    first = _clear_of_dam(val, ax, max(foot, 30.0), end)
    if first > toe + 15.0:
        notes.append(f"The first cross section stands {first:.0f} ft down the river from the dam, where the dam's face has ended in the lidar ({foot:.0f} ft from its centerline).")
    line = LineString(river)
    banks_at = [line.project(Point(to.transform(c["longitude"], c["latitude"]))) for c in rc.within(rc.crossings, float(v["length_mi"]))]
    tops = {}
    if str(v["banks"]) == "open":
        for p in spots:
            s = float(line.project(Point(p)))
            top = road_bank(val, s) if first + CLEAR_FT < s < end - CLEAR_FT else None
            if top is not None and all(abs(s - k) > CLEAR_FT for k in tops):
                tops[s] = top
    banks_at = [s for s in banks_at if all(abs(s - k) > CLEAR_FT for k in tops)]
    want = places(end, first, float(v["xs_spacing_ft"]), banks_at, [x["station_ft"] for x in secs], on=list(tops))
    lines = cut_lines(val, want, fixed=tops)
    if len(lines) < 5:
        raise HecError("Too few cross sections fit below the dam. Lower their spacing on the HEC-RAS list.")
    per = {k: q for k, _, q in cover.table} if cover is not None else {}
    own = float(v.get("channel_ft") or 0.0)
    out: list[Section] = []
    chain = []
    bed, cut = d.streambed_elev_ft + off, (0.0, 0.0)
    for s, q, ang in lines:
        t, z, open_l, open_r = val.reach(q, ang, s)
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
        inside, floor = (sta > b[0]) & (sta < b[1]), bed - 0.1 - 0.0002 * (s - first)
        if s - first <= SCOUR_FT and inside.any() and z[inside].min() > floor:
            cut = (max(cut[0], float(z[inside].min()) - floor), s - first)
            z = np.where(inside, floor, z)
        full, zfull = sta, z
        sta, z = thin(sta, z, list(b))
        out.append(Section(s, f"{round(end - s) + 1}", ends, c, sta, z, b, ns, ineffective=still_water(full, zfull, b), open_end=(open_l, open_r), bank=s in tops))
        chain.append(val.stream_at(s)[1])
    for i, (a, b) in enumerate(zip(out[:-1], out[1:])):
        ch = max(chain[i + 1] - chain[i], 1.0)
        lob, rob = (float(np.hypot(*(_over(b, k) - _over(a, k)))) for k in (0, 1))
        a.lengths = tuple(round(float(np.clip(q, 0.4 * ch, 1.6 * ch)), 1) for q in (lob, ch, rob))
        if a.bank or b.bank:
            a.loss = (float(v["bank_expansion"]), float(v["bank_contraction"]))

    if cut[0] > 1.0:
        notes.append(f"The lidar shows the water of the stream below the dam, not its bed. The channel is cut down to the streambed at the dam ({d.streambed_elev_ft:g} ft) down to "
                     f"{first + cut[1]:,.0f} ft below it, at most {cut[0]:.0f} ft deep, so that the breach can drain.")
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
    shift = W if first_notch else 0.0
    up = [_pool_section(s, T, bed, crest + 25.0, ax, end) for s in (-(STUB_FT + 10.0), -10.0)]
    up[0].lengths = (STUB_FT,) * 3
    up[1].lengths = (round(out[0].s + 10.0, 1),) * 3
    ev = [(e, round(max(q - T * max(e - bed, 0.0) * STUB_FT / 43560.0, 0.0), 2)) for e, q in S2._storage(run, off)]
    ev = S2.rising(ev)
    middle = ax.at + ax.middle * ax.left
    dam_line = np.array([middle + T / 2 * ax.left, middle, middle - T / 2 * ax.left])
    inflows = []
    inner = out[1:-1]
    for t_ in rc.within(rc.side_streams, float(v["length_mi"])):
        if not t_.get("mouth"):
            continue
        s = float(line.project(Point(to.transform(*t_["mouth"]))))
        if s > end:
            continue
        sec = min(inner, key=lambda q: abs(q.s - s))
        have = next((i for i in inflows if i.name == sec.rs), None)
        if have is None:
            inflows.append(Inflow(sec.rs, sec.line, streams=[t_]))
        else:
            have.streams.append(t_)
    stand = [x for x in out if x.bank]
    if n:
        notes.append(f"{n} road and railroad crossings were solid in the lidar and were opened in the terrain, as wide as the stream beside them.")
    if stand:
        notes.append(f"{len(stand)} road and railroad banks across the valley are in the model, each as a cross section along its top with its opening: river mile "
                     + ", ".join(f"{x.s / FT_PER_MI:.1f}" for x in stand) + ".")
    rest = len(rc.crossings) - len(stand)
    if rest > 0:
        notes.append(f"The other {rest} road and railroad crossings hold no water back in this 1D model: a low bank, a small culvert, or no room for a section.")
    out[-1].lengths = (0.0, 0.0, 0.0)
    short = sum(any(x.open_end) for x in out)
    if short:
        notes.append(f"{short} of {len(out)} cross sections end on ground lower than the height they should reach (a side valley or a flat divide). HEC-RAS puts "
                     "a wall there.")
    if water is not None:
        acres = _side_storage(out, np.interp([x.s for x in out], *water) + 2.0, gr)
        if acres >= 1.0:
            notes.append(f"About {acres:,.0f} acres of side valleys that the largest flood backs into count as storage beside the river.")
    dist = max(10.0 - float(v["dam_width_ft"]) / 2, 1.0)
    width = min(float(v["dam_width_ft"]), out[0].s + 10.0 - dist - 2.0)
    line_ = np.array([up[0].at, up[1].at] + [q.at for q in out])
    sc = Scene1D(d.name, line_, up + out, f"{round(end) + 1}", S2._pool(ax, way.known, L), ev, dam_line, prof, width, C, dist, out[-1].line,
                 float(v["outlet_slope"]), float(v["pilot_cfs"]), inflows, float(v["htab_ft"]), float(v["xs_spacing_ft"]))
    say(f"1D model: {len(out)} cross sections over {end / FT_PER_MI:.1f} miles, on average {np.mean([x.sta[-1] for x in out]):,.0f} ft long")
    walls = [Bank(b.s, b.sta, b.z, a.sta, a.z) for a, b in zip(out[:-2], out[1:-1]) if b.bank]
    return S2.Built(sc, gr, epsg, off, shift + from_left, shift, shift + L, low, river[:np.searchsorted(val.sta, end) + 1], ax, notes, cover, walls)


@dataclass
class Sides:
    """The side valleys that the flood backs into, beyond the ends of the sections, and the river's water beside them."""
    ground: object  # Polygon or MultiPolygon, empty where there are none
    edge: np.ndarray  # points along the ends of the sections
    level: np.ndarray  # the river's water at each
    cell: np.ndarray  # the nearest section of each

    def nearest(self, p: np.ndarray) -> np.ndarray:
        from scipy.spatial import cKDTree

        return cKDTree(self.edge).query(p)[1]


def side_valleys(v: list[Section], top: np.ndarray, ground: G.Ground, area) -> Sides:
    """Ground beyond the ends of the sections that is lower than the river's water beside it, no lower than the river's bed, and joined to the
    flood; at most SIDE_FT away."""
    at, level, bed, near = [], [], [], []
    for k in range(len(v) - 1):
        for end in (0, -1):
            p, q = v[k].line[end], v[k + 1].line[end]
            f = np.linspace(0.0, 1.0, max(int(np.hypot(*(q - p)) / 30.0), 1) + 1)
            at.append(p + f[:, None] * (q - p))
            level.append(top[k] * (1 - f) + top[k + 1] * f)
            bed.append(v[k].low * (1 - f) + v[k + 1].low * f - 1.0)
            near.append(k + (f > 0.5))
    out = Sides(MultiPolygon(), np.vstack(at), np.concatenate(level), np.concatenate(near).astype(int))
    wet = ground.at(out.edge) < out.level
    g = ras_read.low_ground(out.edge[wet], out.level[wet], area, ground, 60.0, SIDE_FT, max(15.0, ground.step), np.concatenate(bed)[wet]) if wet.any() else None
    if g is not None:  # not behind the dam, nor past the end of the model
        out.ground = g.buffer(1.0).difference(shapely.unary_union([_beyond(v[0], v[1]), _beyond(v[-1], v[-2])]))
    return out


def _beyond(a: Section, b: Section) -> Polygon:
    """The ground on the far side of section a, seen from section b."""
    p, q = a.line[0], a.line[-1]
    u = (q - p) / np.hypot(*(q - p))
    n = np.array([-u[1], u[0]])
    n = n if n @ (b.at - a.at) < 0 else -n
    p, q = p - 1000.0 * u - n, q + 1000.0 * u - n
    return Polygon([p, q, q + 2 * SIDE_FT * n, p + 2 * SIDE_FT * n])


def _side_storage(out: list[Section], top: np.ndarray, gr: G.Ground, points: int = 25) -> float:
    """Give each section the side valleys beside it as a strip past its end, as wide at each level as holds the same water. Returns their acres."""
    sides = side_valleys(out, top, gr, shapely.unary_union([between(a, b).buffer(0.5) for a, b in zip(out[:-1], out[1:])]))
    if sides.ground.is_empty:
        return 0.0
    step = max(15.0, gr.step)
    x0, y0, x1, y1 = sides.ground.bounds
    X, Y = np.meshgrid(np.arange(x0, x1, step) + step / 2, np.arange(y0, y1, step) + step / 2)
    p = np.column_stack((X.ravel(), Y.ravel()))
    p = p[shapely.contains_xy(sides.ground, p[:, 0], p[:, 1])]
    z = gr.at(p)
    p, z = p[~np.isnan(z)], z[~np.isnan(z)]
    mine = sides.cell[sides.nearest(p)]
    for i, x in enumerate(out):
        q = np.sort(np.maximum(z[mine == i], x.low))
        long = ((out[i - 1].lengths[2] if i else 0.0) + (x.lengths[2] if i < len(out) - 1 else 0.0)) / 2
        width = np.arange(1, len(q) + 1) * step**2 / max(long, 1.0)
        if len(q) < 2 or width[-1] < 10.0:
            continue
        k = np.unique(np.linspace(0, len(q) - 1, points).round().astype(int))
        x.side = np.round(np.column_stack((np.r_[0.0, width[k]], np.r_[q[0], q[k]])), 2)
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
    return [(round(a, 1), q) for a, q in runs if a < b[0] - 1.0] + [(b[0], round(n, 3)), (b[1], after)] + [(round(a, 1), q) for a, q in runs if a > b[1] + 1.0]


def _pool_section(s: float, T: float, bed: float, top: float, ax: S2.Axis, end: float) -> Section:
    """A box as wide as the dam: the water of the reservoir is in the storage area, this only leads it to the dam."""
    p = ax.at + s * ax.down + ax.middle * ax.left
    line = np.array([p + T / 2 * ax.left, p - T / 2 * ax.left])
    sta = np.array([0.0, 1.0, round(T - 1.0, 1), round(T, 1)])
    return Section(s, f"{round(end - s) + 1}", line, T / 2, sta, np.array([top, bed, bed, top]), (1.0, round(T - 1.0, 1)), [(0.0, 0.035)])
