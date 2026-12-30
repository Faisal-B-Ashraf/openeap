"""The tables of the roads in a 1D model.

HEC-RAS works out before a run how high the water stands above every bridge and culvert for each flow, alone and with the water below it at one level after the other. The run
itself only reads these tables, and it goes wrong where they do:
- A table ends at the level and at the flow that the geometry file names. With more water than that the run turns unstable, often in its very first step.
- The levels of a table never fall. One level that HEC-RAS solved too high therefore holds for every larger flow until the true level passes it, and the water above the road stands
  too high without a word about it. Culverts deep under water do this, so a blocked road leaks through a small bridge opening instead (road_files.DRAIN)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

STILL_FT = 0.02  # levels closer than this are the same one
STANDS = 1.5  # a level that holds while the flow grows this many times stands still
TOO_HIGH_FT = 0.5  # and matters when it lies this far over the curve around it
SMALL_FLOW = 0.1  # but not where it ends below this share of the flood's peak at the road: then it only concerns the water that stands there before the flood
WIDEST_FT = 40.0  # of the leak of a blocked road
PRESS_FT = 0.5  # of water more above the road than below it press the river's own flow through a leak that lies under water
CREST_STEP = 1.0  # along a road, in the units of the model
OVER_ROAD_FT = 0.3  # a flood runs over a road when its pond stands so much above the crest
ROOM = 1.2  # so much more than its own largest flow a plan without a breach gets. A breach never lets all of `through` go, so its floods stay far from a table's end: at most 60% of it in 183 runs. Without one the flood comes right up to
# it, and from the last point that it has worked out, at 99% of that flow, HEC-RAS draws straight up to the highest level of the table. FEMA's 100-year flow stood 3.8 ft too high above a highway in Nebraska
OVER_FT = 3.0  # the flood runs up to about so deep over another dam while that fails: 2.4 ft in South Carolina
HELD_FT = 1.0  # so much more water above a blocked road than its own table asks for is too much
MORE, TRIES = 1.35, 4  # a table with a wrong level is made again for so many times the flow, this often at most: its points move, and the wrong one goes
LOOK_TRIES = 2  # in a first look at how high the water rises, only for a table that ends below the flood
HARDLY_FT = 0.1  # a table that is so little better than the one in the model is not worth another run
BACK = "did not get better that way. Going back to the best one"
DRY = "counts on ground beside it that this flood does not reach. Running it again with that ground still, as in FEMA's file"
ENDS_FT = 1000.0  # what a table that ends below the flood counts: worse than any level it can have wrong
CUT = 0.9  # a table that ends below this share of the flow asked for was cut off
SPIKE, STANDS_MIN = 1.5, 2.0  # a flow so many times larger than any that stands for so many minutes is none that comes to a road, see _comes
KNOWN_FT = 0.3  # so far from HEC-RAS's steady flow a table may have FEMA's flood above one of FEMA's bridges. Of 196 bridges nine tenths are within 0.2 ft
KNOWN_FROM = 0.5  # that says something about a flood with this share of FEMA's flow at least
LEFT_BEHIND = 0.25  # what a wrong level counts that the flood grows well past, against one that its highest water stands at


@dataclass
class Step:
    """A stretch of a table where the level stands still though the flow grows."""
    lo: float  # cfs
    hi: float
    level: float
    over_ft: float  # at its start, over the curve around it. With `steady` how far it is from that
    steady: Optional[float] = None  # the level that HEC-RAS's steady flow has for this one flow, see against_steady
    ends: bool = False  # the table ends at `lo`, and `hi` comes to the road, see ends_early

    def matters(self, peak: float) -> bool:
        """Whether a flood with this peak at the road comes by it with much of its water."""
        return self.lo < peak and self.hi >= SMALL_FLOW * peak

    def at_peak(self, peak: float) -> bool:
        """Whether that flood's highest water comes from it. A flood that grows well past it finds the right level there."""
        return peak <= 1.1 * self.hi


@dataclass
class Table:
    """What HEC-RAS worked out for one road."""
    name: str
    rs: str
    q: np.ndarray  # nothing below it holds the water back
    z: np.ndarray
    below: list = field(default_factory=list)  # (flow, level) with the water below the road at one level each

    @property
    def most(self) -> float:
        """The largest flow it holds."""
        return float(self.q[-1])

    def steps(self) -> list[Step]:
        return wrong_steps(self.q, self.z)

    def level(self, q: float, below: float) -> float:
        """How high the water stands above the road when this much flows over it, with the water below the road at that level."""
        free, tails = float(np.interp(q, self.q, self.z)), [float(z[0]) for _, z in self.below]
        if not tails:
            return free
        at = float(np.interp(below, tails, np.arange(len(tails))))
        i, k = int(at), min(int(at) + 1, len(tails) - 1)
        low, high = (float(np.interp(q, *self.below[n])) for n in (i, k))
        return max(free, low + (at - i) * (high - low))


def wrong_steps(q: np.ndarray, z: np.ndarray, over: float = TOO_HIGH_FT) -> list[Step]:
    """Where the level stands still at a height that the points before and after it do not lead to. One wrong level can stand on another: at a bridge below a dam in Tennessee (TN18731) the table went from 574.3 to 586.1 ft with 6%
    more flow, stood there while the flow grew 1.2 times, and then at 587.2 ft while it grew 1.4 times. Neither of the two holds long enough to be found by itself."""
    n, stands, i = len(q), [], 1
    while i < n - 1:
        j = i
        while j + 1 < n and z[j + 1] - z[i] < STILL_FT:
            j += 1
        if j > i:
            stands.append((i, j))
        i = max(j, i + 1)
    out, k = [], 0
    while k < len(stands):
        i, m = stands[k][0], k
        while True:
            j = stands[m][1]
            if j + 1 < n and q[i - 1] > 0 and q[j] >= STANDS * q[i]:
                a, b, x = (math.log(v) for v in (q[i - 1], q[j + 1], q[i]))
                high = float(z[i] - z[i - 1] - (z[j + 1] - z[i - 1]) * (x - a) / max(b - a, 1e-9))
                if high >= over:
                    out.append(Step(float(q[i]), float(q[j]), float(z[i]), high))
                    k = m
                    break
            if m + 1 == len(stands) or stands[m + 1][0] > j + 1:
                break
            m += 1
        k += 1
    return out


def hydraulic(f, of: str):
    """The group with the tables that HEC-RAS makes of a model's "Cross Sections" or "Structures", in an open geometry or result file. None without one.
    HEC-RAS 6.6 calls it "Property Tables", 6.2 "Hyd Property Tables"."""
    g = f.get(f"Geometry/{of}") or {}
    return next((g[k] for k in g if k.endswith("Property Tables")), None)


def read(f) -> dict[str, Table]:
    """The tables in an open geometry or result file of HEC-RAS, by river station. A station that another reach has as well goes by its full name."""
    g, out = hydraulic(f, "Structures"), {}
    for name in g or {}:
        x = g[name]
        if not hasattr(x, "keys") or "Info" not in x or "Values" not in x:
            continue
        info, v = x["Info"][()].astype(int), x["Values"][()].astype(float)
        curves = [v[a:a + n] for a, n in info if n > 1]
        rs = re.search(r"\(([^()]*)\)\s*$", name)
        rs = rs.group(1).strip() if rs else ""
        if curves:
            out[rs if rs and rs not in out else name] = Table(name, rs, curves[0][:, 0], curves[0][:, 1], [(c[:, 0], c[:, 1]) for c in curves[1:]])
    return out


def rim(b) -> float:
    """The level up to which a piece of ineffective ground in a file of HEC-RAS carries no flow. Where the model has none, HEC-RAS writes "not a number", and the ground never carries any."""
    return float(np.nan_to_num(b["Elevation"], nan=np.inf))


def section(f, j: int, ft: float = 1.0):
    """Cross section number j of a 1D model in an open file of HEC-RAS as a ras1d.Section in feet, with what a steady flow needs of it. ft: feet in the model's unit."""
    from .ras1d import Section

    g = f["Geometry/Cross Sections"]
    a, part = g["Attributes"][()][j], lambda name, info: g[name][()][int(g[info][()][j][0]):][:int(g[info][()][j][1])]
    ground, n = (part(k, i).astype(float) for k, i in (("Station Elevation Values", "Station Elevation Info"), ("Manning's n Values", "Manning's n Info")))
    still = part("Ineffective Blocks", "Ineffective Info") if "Ineffective Blocks" in g else ()
    left, right = (float(a[f"{k} Bank"]) * ft for k in ("Left", "Right"))
    return Section(0.0, "", np.zeros((2, 2)), (left + right) / 2, ground[:, 0] * ft, ground[:, 1] * ft, (left, right), [(float(x) * ft, float(y)) for x, y in n],
                   (float(np.nan_to_num(a["Len Channel"])) * ft,) * 3, [(float(b["Left Sta"]) * ft, float(b["Right Sta"]) * ft, rim(b) * ft) for b in still],
                   lasts=bool(len(still)) and bool(still[0]["Permanent"]))


def crests(f) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The crest of every bridge and culvert of a 1D model in an open file of HEC-RAS, by the name of its table: (by the road's upper line, by its lower line), each [level, water level from which on it counts]
    every CREST_STEP along the road, and the upper line's level as if no ground in front of it were ineffective.

    HEC-RAS 6.6 works out the flow over a road with each of the two lines, as far as its own cross section reaches, and takes the smaller flow. A line counts above the ground of its section. Over
    ineffective ground it counts above that ground's level where the area is permanent, else with all of its height once the water stands above that level (all by trial; the manuals do not say it).
    Bridges that go by the energy equation alone when they are under water are left out."""
    g, x = f.get("Geometry/Structures"), f.get("Geometry/Cross Sections")
    if g is None or x is None or any(k not in g for k in ("Attributes", "Table Info", "Profile Data")) or "Station Elevation Values" not in x:
        return {}
    rows, tables, lines = (g[k][()] for k in ("Attributes", "Table Info", "Profile Data"))
    if not {"Groupname", "US RS", "DS RS"} <= set(rows.dtype.names) or "DS BR Weir Profile (Count)" not in (tables.dtype.names or ()):
        return {}
    info, points = x["Station Elevation Info"][()], x["Station Elevation Values"][()].astype(float)
    still, blocks = (x[k][()] if k in x else None for k in ("Ineffective Info", "Ineffective Blocks"))
    sections = {tuple(r[k] for k in ("River", "Reach", "RS")): i for i, r in enumerate(x["Attributes"][()])}
    energy = {int(r["Structure ID"]) for r in g["Bridge Coefficient Attributes"][()] if int(r["Use High Standard Step"])} if "Bridge Coefficient Attributes" in g else set()
    out = {}
    for n, (a, t) in enumerate(zip(rows, tables)):
        two, whole = [], None
        for side in ("US", "DS"):
            i = sections.get(tuple(a[f"{side} {k}"] for k in ("River", "Reach", "RS")))
            first, many = (int(t[f"{side} BR Weir Profile ({k})"]) for k in ("Index", "Count"))
            if i is None or many < 2:
                break
            road, ground = lines[first:first + many].astype(float), points[int(info[i][0]):int(info[i][0]) + int(info[i][1])]
            at = np.arange(ground[0, 0], ground[-1, 0], CREST_STEP)
            z, opens = np.maximum(np.interp(at, *road.T, left=np.inf, right=np.inf), np.interp(at, *ground.T)), np.full(len(at), -np.inf)
            whole = z[np.isfinite(z)] if whole is None else whole
            for b in blocks[int(still[i][0]):int(still[i][0]) + int(still[i][1])] if still is not None and blocks is not None else ():
                there = (at >= b["Left Sta"]) & (at <= b["Right Sta"])
                if b["Permanent"] or rim(b) == np.inf:
                    z = np.where(there, np.maximum(z, rim(b)), z)
                else:
                    opens = np.where(there, rim(b), opens)
            two.append(np.column_stack((z, opens))[np.isfinite(z)])
        if len(two) == 2 and all(map(len, two)) and n not in energy:
            out[a["Groupname"].decode("utf-8", "replace").strip()] = (two[0], two[1], whole)
    return out


# ------------------------------------------------------------------ OpenEAP's own models


def dam_flow(pl) -> float:
    """More than the dam can let go in a plan: the whole breach under the highest water in the reservoir, and all that flows in."""
    return float(np.max(pl.pool_inflow[1])) + (through(pl.breach, max(pl.pool_start_elev, pl.breach.trigger_elev)) if pl.breach is not None else 0.0)


def through(b, level: float) -> float:
    """The flow through a whole breach with the water at this level."""
    h = level - b.bottom_elev
    return b.weir_coef * h**1.5 * (b.bottom_width_ft + 0.4 * (b.left_slope + b.right_slope) * h)


def most(sc, plans: list, places: Optional[list] = None) -> list[float]:
    """The largest flow that can come to each road, or to each of these places: what the dam lets go, the peak of every side stream above it and the breach of every other dam above it, for the worst plan."""
    order = {x.rs: i for i, x in enumerate(sc.sections)}
    stands = {k.rs: order[k.up.rs] for k in sc.nodes}

    def there(pl, i: int) -> float:
        sides = sum(float(np.max(q)) for rs, (_, q) in pl.side_inflows.items() if order.get(rs, len(order)) <= i)
        return (dam_flow(pl) + sides + sum(through(b, b.trigger_elev + OVER_FT) for (*_, rs), b in pl.others if stands[rs] < i)) * (ROOM if pl.breach is None else 1.0)

    return [max(there(pl, order[k.up.rs]) for pl in plans) for k in (sc.nodes if places is None else places)]


def over_road(sta: np.ndarray, z: np.ndarray, q: float, coef: float) -> float:
    """The level at which q runs over a road with this profile."""
    x = np.linspace(sta[0], sta[-1], 801)
    low, y, dx = float(z.min()), np.interp(x, sta, z), float(sta[-1] - sta[0]) / 800
    lo, hi = 0.0, 400.0
    for _ in range(40):
        h = (lo + hi) / 2
        lo, hi = (lo, h) if coef * float((np.clip(low + h - y, 0.0, None) ** 1.5).sum()) * dx >= q else (h, hi)
    return low + hi


def size(sc, plans: list) -> None:
    """Make the table of every road large enough for the largest flow that the plans can bring to it, and the leak of a blocked one large enough for the river's own flow."""
    from .ras1d import low_water
    from .ras1d_files import first_flows

    starts = [first_flows(sc, pl) for pl in plans]
    for k, q in zip(sc.nodes, most(sc, plans)):
        i = at(sc, k)
        least = min(f[i] for f in starts)
        if k.weir:
            k.outlet = outlet(k, least, max(f[i] for f in starts))
        elif k.shut:
            k.leak = leak(k, least, float(low_water(sc.sections[i + 1:], lambda s: least, sc.outlet_slope, sea=sc.outlet_level)[0]))[:2]
        resize(sc, k, q)


def at(sc, k) -> int:
    """The number of the section above a road."""
    return next(n for n, x in enumerate(sc.sections) if x is k.up)


def standing(k) -> float:
    """How deep the river is to stand above a blocked road before the flood: a tenth of the road's height, 1.5 to 3 ft, so that the ground above the road is as good as empty when the flood comes."""
    return float(np.clip(0.1 * (float(np.min(k.top_up[1])) - max(k.up.bed, k.down.bed)), 1.5, 3.0))


def leak(k, q: float, water: float = -math.inf) -> tuple[float, float, float]:
    """The opening that lets q through a blocked road, and how deep the river then stands above the road: (width, height, depth). A 1D model needs some flow in the river from the start. Without this way
    out it would fill the ground above the road before the flood comes, and the flood would find no room there.
    water: how high the river stands below the road by itself. Its size is measured on the ground beside the road, not on a flat bed: in Oklahoma the creek is a narrow V there, a quarter was left of an
    opening 11 ft wide and 2 ft high, and the pond above the road was full to the brim before the flood came.
    The opening reaches above the river's own water in it, so that this runs through freely. Where the river stands deeper below the road than that, it lies under water and stays small. In Nebraska the
    river stood 9 ft deep there. An opening that reached above it let 616 cfs through the closed road, more than ran over its top."""
    from .road_files import DRAIN, LEAK_FLOW

    bed = max(k.up.bed, k.down.bed)
    x = np.arange(0.125 - WIDEST_FT / 2, WIDEST_FT / 2, 0.25)
    ground = [np.interp(s.mid + x, s.sta, s.z) - bed for s in (k.up, k.down)]
    lets = lambda wide, deep: 0.75 * min(float((np.clip(deep - z[np.abs(x) < wide / 2], 0.0, None) ** 1.5).sum()) for z in ground)  # noqa: E731
    deep, tall = standing(k), float(np.min(k.top_up[1])) - bed
    if water - bed > deep:
        least = q / (LEAK_FLOW * math.sqrt(64.4 * PRESS_FT))  # square feet
        open_ = lambda wide, high: 0.25 * min(float(np.clip(high - z[np.abs(x) < wide / 2], 0.0, None).sum()) for z in ground)  # noqa: E731
        for high in np.arange(DRAIN[1], max(tall - 1.0, DRAIN[1]) + 0.01, 0.5):
            wide = next((w for w in np.arange(DRAIN[0], WIDEST_FT, 0.5) if open_(w, high) >= least), None)
            if wide is not None:
                return round(float(wide), 1), round(float(high), 1), water - bed + PRESS_FT
    while lets(WIDEST_FT, deep) < q and deep < tall:
        deep += 0.1
    wide = next((w for w in np.arange(DRAIN[0], WIDEST_FT, 0.5) if lets(w, deep) >= q), WIDEST_FT)
    return round(float(wide), 1), round(max(min(1.3 * max(deep, water - bed), tall - 1.0), DRAIN[1]), 1), deep


def outlet(k, least: float, most: float) -> list[tuple[float, float]]:
    """How the river's own flow gets past a blocked road that stands in the model as a weir: (level, flow) of a rating curve. least, most: that flow when the runs start.
    It passes with the river just above its bed, or the flood would find no room above the road, and hardly grows with the flood, since nothing else gets through a blocked road. The curve rises all the way:
    where it is level, HEC-RAS can begin with the river at any height, and began with it at the road's crest."""
    bed, low = max(k.up.bed, k.down.bed), float(np.min(k.top_up[1]))
    much = max(1.5 * least, 1.1 * most)
    return [(round(bed + 0.05, 2), 0.0), (round(bed + min(standing(k), 0.7 * (low - bed)), 2), round(least, 2)), (round(low, 2), round(much, 2)), (round(low + 200.0, 2), round(1.02 * much, 2))]


def pond_over(above, at_road, q: float, level: float) -> float:
    """How high the water stands in the last stretch above a road when q runs over the road steadily and stands at this level right above it: the middle between its two sections (ras1d.Section), as in HEC-RAS's
    cells. Above a high road that is the road's own pond. On a steep stream, or where the road is hardly higher than the bed, it is feet more."""
    from .ras1d import low_water

    return float(low_water([above, at_road], lambda s: q, 1.0, deep=max(level - at_road.bed, 5.0) + 15.0, held={1: level}).mean())


def settled(q: np.ndarray) -> int:
    """The output right before the flow at a place moves for the first time. Up to there the run has not settled, see ras1d_run.settle."""
    moves = np.flatnonzero(q != q[0])
    return max(int(moves[0]) - 1, 0) if len(moves) else 0


def held_up(hdf, sc, r) -> list:
    """The blocked roads above which a run holds more water than they do: (node, how many feet more at the highest water). r: that run (ras_read.Plan).

    Where the stream falls steeply under a road and the water below it stands lower than the bed above it, HEC-RAS 6.6's finite volume solver lets the flow shoot through the last cross section above the road, and
    needs a higher pond to do so. Below a dam in South Carolina, where the stream falls 22 ft, the pond stood 3.4 ft too high and 13% of the flood's peak was missing further down, in New York it was 4.5 ft. A
    weir across the river with the same crest keeps to the weir formula."""
    import h5py

    from .ras1d import FALLS_FT

    decks = [k for k in sc.nodes if k.shut and not k.weir and k.way.parts.get("kind", "wall") == "wall" and k.up.bed > k.down.bed + FALLS_FT]
    if not decks:
        return []
    with h5py.File(hdf, "r") as f:
        have = read(f)
    out, at = [], {id(x): i for i, x in enumerate(sc.valley)}
    for k in decks:
        t, i = have.get(k.rs), at[id(k.up)]
        flow, tail = np.abs(r.face_flow[:, i]), r.wse[:, i + 1]
        m = int(r.wse[:, i].argmax())
        pond = float(r.wse[m, i])
        if t is None or pond < float(np.min(k.top_up[1])) + OVER_ROAD_FT:
            continue

        def needs(j: int) -> float:
            q, below = float(flow[j]), float(tail[j])
            return pond_over(sc.valley[max(i - 1, 0)], k.up, q, max(t.level(q, below), below))

        high = pond - max(needs(j) for j in {m, int(flow.argmax())})  # the largest flow, too: why, see falls.measured
        if high > HELD_FT:
            out.append((k, high))
    return out


def resize(sc, k, q: float) -> None:
    """One road's table for flows up to q. HEC-RAS cuts it off where its level for that flow does not fit under the highest one named, so that one gets room."""
    from .road_files import WEIR

    k.most = float(f"{q:.2g}")
    k.high = highest(sc, k, k.top_up, k.most, WEIR)


def highest(sc, k, crest: Optional[tuple[np.ndarray, np.ndarray]], q: float, coef: float) -> float:
    """The highest level that the table of a road needs so that q still fits into it: where the river without the road carries it, or where it runs over the road's crest, with room above."""
    from .ras1d import low_water

    top = max(float(low_water(sc.sections[at(sc, k):], lambda s: q, sc.outlet_slope, 150.0, sea=sc.outlet_level)[:2].max()), k.up.low)
    low = k.up.low
    if crest is not None:
        low = float(np.min(crest[1]))
        top = max(top, over_road(*crest, q, coef), low)
    return round(top + max(10.0, 0.25 * (top - low)), 1)


def against_steady(t: Optional[Table], k, peak: float) -> Optional[Step]:
    """Where the table of one of FEMA's bridges (their_model.bridges) has FEMA's own flood at another level than HEC-RAS's steady flow in FEMA's model: the same flow, with the water below the bridge at the same level. Its curve can look
    right all the same: below a dam in Nevada (NV00147) it had 7,709 cfs 3 ft too high, with every point a little over the last one. peak: the largest flow of a flood there."""
    up, down = k.beside
    if t is None or len(up.after) != 1 or down is None or up.known is None or down.known is None:
        return None
    (above, q), (below, _) = up.known, down.known
    if peak < KNOWN_FROM * q or q > t.most:
        return None
    off = abs((z := t.level(q, below)) - above)
    return Step(q, q, z, off, above) if off >= KNOWN_FT else None


def ends_early(t: Optional[Table], q: float) -> Optional[Step]:
    """Where a table ends below the flow q that comes to its road. HEC-RAS cuts a table off at the first level that does not fit under the highest one named in the geometry file, and at single flows it finds one that lies thousands of
    feet up. Past the end it draws on from the last two points. At a culvert below a dam in South Carolina (SC00100) the table ended at 792 instead of 1,566 cfs, with 6 ft between its last two points. FEMA's flow there is 1,305 cfs, so
    the run began with the water 380 ft above the ground, and HEC-RAS broke it off within a minute with every way of computing. The step's level is the last one that HEC-RAS found: the table's last point is only where the way
    up to those thousands of feet passes the highest level named. In South Carolina the table reached the whole flood once the ground beside the culvert whose rim lay below that level flowed from the bed up."""
    return Step(t.most, q, float(t.z[-2 if len(t.z) > 1 else -1]), ENDS_FT, ends=True) if t is not None and t.most < q else None


def broken_off(hdf, sc, first, said: str = "") -> list:
    """The roads whose table can be why HEC-RAS broke a run off, as `wrong` has them: it ends below the flow that is there from the start (first: by section of the valley), or HEC-RAS cut it off and says that it read it past its end
    (said: its messages)."""
    past = set(re.findall(r"^\s*At River.*R\.S\.\s+(\S+)\s*$", said, re.M))
    return wrong(hdf, sc, np.asarray(first, float)[None, :], past)


def _comes(q: np.ndarray, every_min: float) -> float:
    """The largest flow that comes to a road (q: by output, one every so many minutes). A run that is not stable has single outputs of many times its flood, and a table that reached that far would cure nothing: in Indiana 1.8 million
    cfs, where the flood had 18,000. Results that are written more seldom don't tell such a moment from a sharp flood."""
    in_a_row = 1 + int(STANDS_MIN / max(every_min, 0.1) + 0.01)
    stands = float(np.lib.stride_tricks.sliding_window_view(q, in_a_row).min(axis=1).max()) if len(q) >= in_a_row else 0.0
    return float(q.max()) if len(q) < in_a_row or q.max() <= SPIKE * stands else stands


def wrong(hdf, sc, flows: np.ndarray, past: Optional[set] = None, every_min: float = math.inf) -> list:
    """The roads whose table holds a wrong level that matters for the flood of this run, the bridges of FEMA's own model with them: (node, its wrong steps, how many feet off the table is for this flood), the worst
    first. flows: by output and section of the valley. past: only for a run that was broken off, see there. every_min: the time between two outputs."""
    import h5py

    from . import their_model
    from .ras1d_files import structures

    stand = [(k, k.rs) for k in sc.nodes] + [(k, rs) for k in their_model.bridges(sc) if k.up.table is not None for rs in structures(k.up)[:len(k.up.theirs.after)]]
    if not stand:
        return []
    with h5py.File(hdf, "r") as f:
        have = read(f)
    out, at = {}, {id(x): i for i, x in enumerate(sc.valley)}
    for k, rs in stand:
        t = have.get(rs)
        there = _comes(np.abs(flows[:, at[id(k.up)]]), every_min)
        if past is not None and t is not None and rs in past and t.most < CUT * (asked := k.most if hasattr(k, "way") else k.up.table[1]):
            there = max(there, asked)
        if short := ends_early(t, there):
            out.setdefault(k.rs, (k, []))[1].append((ENDS_FT, short))
        if short or past is not None:
            continue
        bad = [(s.over_ft * (1.0 if s.at_peak(there) else LEFT_BEHIND), s) for s in (t.steps() if t else ()) if s.matters(there)]
        if not hasattr(k, "way") and (s := against_steady(t, k, there)) is not None:
            bad.append((0.0 if k.up.theirs.settled else s.over_ft, s))
        if bad:
            out.setdefault(k.rs, (k, []))[1].extend(bad)  # FEMA's file can have two openings in one road
    found = [(k, sorted(bad, key=lambda x: -x[0])) for k, bad in out.values()]
    return sorted(((k, [s for _, s in bad], bad[0][0]) for k, bad in found), key=lambda x: -x[2])


@dataclass
class _Tried:
    """One of the tables that a road had while a flood was computed again and again."""
    state: tuple  # what its node has in the model
    off: float  # wrong, below
    steps: list

    @property
    def points(self) -> tuple:
        """What the flows hang on that it is worked out for."""
        return self.state[-1] if isinstance(self.state[-1], tuple) else self.state


class Tries:
    """Other tables for the roads of one flood.

    HEC-RAS works a table out flow by flow, and at some flows it finds a wrong level, but not at those right beside them. So a table with a wrong level is made again with other points. The new one can have a wrong
    level where the last one had none: at a bridge in Kansas the second table was 0.7 ft off and the third one 6.3 ft. So each road ends with the best of its tables. A level that comes back with other points is not
    chance but HEC-RAS's way, and is left.

    Ground beside a road of FEMA's that flows from the bed up (TheirSection.past_rims) belongs only into a flood that stands over the rim of that ground. Whether it does shows in the run without the rim. If not, the rim is
    there again for the rest of this flood."""

    def __init__(self, sc, left: int = TRIES):
        self.sc, self.left, self.over = sc, left, left < 1
        self.had: dict[str, tuple] = {}  # by river station: the node, its tables
        self.water: dict[str, tuple] = {}  # by river station: how high this flood stands right above and right below a road of FEMA's where it does not reach a rim

    def next(self, bad: list, wse: Optional[np.ndarray] = None) -> list:
        """After a run, bad: wrong(…). The roads with another table for the next one: (node, how it was made, its worst step). The step is None where a road goes back to a table that it had. Empty: the flood stays as it is.
        wse: the water by output and section of the valley."""
        if wse is not None and (dry := self._dry(wse)):
            return dry
        now = {k.rs: (steps, off) for k, steps, off in bad}
        for k, _, _ in bad:
            self.had.setdefault(k.rs, (k, []))
        for rs, (k, tables) in self.had.items():
            steps, off = now.get(rs, ([], 0.0))
            tables[:] = [t for t in tables if not _same(t.state, _state(k))] + [_Tried(_state(k), off, steps)]
        new, back = [], []
        for k, tables in () if self.over else self.had.values():
            best = min(tables[::-1], key=lambda t: t.off + (0.0 if t is tables[-1] else HARDLY_FT))
            if best.off and self.left and not all(_again(s, best, tables) for s in best.steps):
                new.append((k, _other(self.sc, k, tables, self.water.get(k.rs)), max(tables[-1].steps or best.steps, key=lambda s: s.over_ft)))
                continue
            if not hasattr(k, "way") and any(s.steady is not None for t in tables for s in t.steps):  # a way that brings FEMA's flood no closer to steady flow goes again: it moves the smaller floods all the same
                best = min((t for t in tables if t.off <= best.off + HARDLY_FT), key=lambda t: (_ways(t.state), t is not tables[-1], t.off))
            if not _same(best.state, _state(k)):
                _put(k, best.state)
                back.append((k, BACK, None))
        for k, tables in self.had.values():  # the next floods need not try the same ways again
            if not hasattr(k, "way") and all(k is not q for q, *_ in new) and any(t.state[0][0].flat for t in tables) and any(s.steady is not None for t in tables if _same(t.state, _state(k)) for s in t.steps):
                k.up.theirs = replace(k.up.theirs, settled=True)
        self.left -= bool(new)
        self.over = self.over or bool(back) and not new
        return sorted(new, key=lambda x: -x[2].over_ft) + back

    def now(self) -> list[tuple]:
        """What the table of each road is made of at the moment, for `back`."""
        from . import their_model

        return [(k, _state(k)) for k in [*self.sc.nodes, *their_model.bridges(self.sc)]]

    @staticmethod
    def back(then: list[tuple]) -> None:
        """Give the roads the tables again that they had then (now)."""
        for k, state in then:
            if not _same(_state(k), state):
                _put(k, state)

    def _dry(self, wse: np.ndarray) -> list:
        """The roads beside which a rim is out of the model that this flood does not reach. It is in there again after this."""
        from . import their_model

        out, at = [], {id(x): i for i, x in enumerate(self.sc.valley)}
        for k in their_model.bridges(self.sc):
            was, high = _state(k), tuple(float(wse[:, at[id(x)]].max()) for x in (k.up, k.down))
            k.beside = tuple(x if x is None or x.past is None else x.past_rims(min(x.past, top)) for x, top in zip(k.beside, high))
            if not _same(was, _state(k)):
                self.water[k.rs] = tuple(map(min, high, self.water.get(k.rs, high)))
                _, tables = self.had.get(k.rs, (k, []))
                tables[:] = [t for t in tables if not _same(t.state, was)]
                out.append((k, DRY, None))
        return out


def as_made(sc) -> dict[str, tuple]:
    """How the table of each road is made at the moment, by river station: the road's name, and what the table hangs on. The ground beside a road that a flood does not reach is left out: every flood has that as its own water
    stands (Tries._dry)."""
    from . import their_model

    return {k.rs: (k.way.road.name, *_state(k)) for k in sc.nodes} | {k.rs: (k.name, k.up.table, *(getattr(k.up.theirs, x) for x in ("alone", "over", "drowned", "flat"))) for k in their_model.bridges(sc)}


def _state(k) -> tuple:
    return (k.most, k.high) if hasattr(k, "way") else (k.beside, k.up.table)


def _ways(state: tuple) -> int:
    """How many things about one of FEMA's bridges are computed in another way than the study has it."""
    (up, *rest), _ = state
    return up.alone + up.over + any(x is not None and x.past is not None for x in (up, *rest)) + up.drowned + up.flat


def _put(k, state: tuple) -> None:
    if hasattr(k, "way"):
        k.most, k.high = state
    else:
        k.beside, k.up.table = state


def _same(a: tuple, b: tuple) -> bool:
    return all(x is y for x, y in zip(a[0], b[0])) and a[1] == b[1] if isinstance(a[-1], tuple) else a == b


def _again(step: Step, of: _Tried, tables: list) -> bool:
    """Whether this step of one table stands in another one as well that has other points."""
    return any(t.points != of.points and abs(s.level - step.level) < TOO_HIGH_FT and 0.8 < s.lo / max(step.lo, 1e-9) < 1.25 for t in tables for s in t.steps)


def _other(sc, k, tables: list, water: Optional[tuple] = None) -> str:
    """Give a road a table that it did not have in this flood. tables: those that it had, in the order of their last runs. water: see Tries."""
    if hasattr(k, "way"):
        resize(sc, k, MORE * max(t.state[0] for t in tables))
        return "with other points in that table"
    _put(k, max((t.state for t in tables), key=lambda s: (_ways(s), s[1][1])))
    steps = [s for t in tables for s in t.steps]
    worst = max(steps, key=lambda s: s.over_ft)
    return k.more(MORE, worst.level, water, k.up.theirs.drowned or any(s.steady is not None for s in steps))


__all__ = ["MORE", "SMALL_FLOW", "TRIES", "Step", "Table", "Tries", "against_steady", "as_made", "broken_off", "dam_flow", "ends_early", "leak", "most", "over_road", "read", "resize", "size", "standing", "wrong", "wrong_steps"]
