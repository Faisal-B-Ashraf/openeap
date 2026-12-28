"""The tables of the roads in a 1D model.

HEC-RAS works out before a run how high the water stands above every bridge and culvert for each flow, alone and with the water below it at one level after the other. The run
itself only reads these tables, and it goes wrong where they do:
- A table ends at the level and at the flow that the geometry file names. With more water than that the run turns unstable, often in its very first step.
- The levels of a table never fall. One level that HEC-RAS solved too high therefore holds for every larger flow until the true level passes it, and the water above the road stands
  too high without a word about it. Culverts deep under water do this, so a blocked road leaks through a small bridge opening instead (road_files.DRAIN)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

STILL_FT = 0.02  # levels closer than this are the same one
STANDS = 1.5  # a level that holds while the flow grows this many times stands still
TOO_HIGH_FT = 0.5  # and matters when it lies this far over the curve around it
SMALL_FLOW = 0.1  # but not where it ends below this share of the flood's peak at the road: then it only concerns the water that stands there before the flood
WIDEST_FT = 40.0  # of the leak of a blocked road
PRESS_FT = 0.5  # of water more above the road than below it press the river's own flow through a leak that lies under water
CREST_STEP = 1.0  # along a road, in the units of the model
OVER_ROAD_FT = 0.3  # a flood runs over a road when its pond stands so much above the crest
OVER_FT = 3.0  # the flood runs up to about so deep over another dam while that fails: 2.4 ft in South Carolina
HELD_FT = 1.0  # so much more water above a blocked road than its own table asks for is too much
MORE, TRIES = 1.35, 4  # a table with a wrong level is made again for so many times the flow, this often at most: its points move, and the wrong one goes


@dataclass
class Step:
    """A stretch of a table where the level stands still though the flow grows."""
    lo: float  # cfs
    hi: float
    level: float
    over_ft: float  # at its start, over the curve around it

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
    """Where the level stands still at a height that the points before and after it do not lead to."""
    out, i, n = [], 1, len(q)
    while i < n - 1:
        j = i
        while j + 1 < n and z[j + 1] - z[i] < STILL_FT:
            j += 1
        if j > i and j + 1 < n and q[i - 1] > 0 and q[j] >= STANDS * q[i]:
            a, b, x = (math.log(v) for v in (q[i - 1], q[j + 1], q[i]))
            high = float(z[i] - z[i - 1] - (z[j + 1] - z[i - 1]) * (x - a) / max(b - a, 1e-9))
            if high >= over:
                out.append(Step(float(q[i]), float(q[j]), float(z[i]), high))
        i = max(j, i + 1)
    return out


def read(f) -> dict[str, Table]:
    """The tables in an open geometry or result file of HEC-RAS, by river station. A station that another reach has as well goes by its full name."""
    g, out = f.get("Geometry/Structures/Property Tables"), {}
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


def section(f, j: int, ft: float = 1.0):
    """Cross section number j of a 1D model in an open file of HEC-RAS as a ras1d.Section in feet, with what a steady flow needs of it. ft: feet in the model's unit."""
    from .ras1d import Section

    g = f["Geometry/Cross Sections"]
    a, part = g["Attributes"][()][j], lambda name, info: g[name][()][int(g[info][()][j][0]):][:int(g[info][()][j][1])]
    ground, n = (part(k, i).astype(float) for k, i in (("Station Elevation Values", "Station Elevation Info"), ("Manning's n Values", "Manning's n Info")))
    still = part("Ineffective Blocks", "Ineffective Info") if "Ineffective Blocks" in g else ()
    left, right = (float(a[f"{k} Bank"]) * ft for k in ("Left", "Right"))
    return Section(0.0, "", np.zeros((2, 2)), (left + right) / 2, ground[:, 0] * ft, ground[:, 1] * ft, (left, right), [(float(x) * ft, float(y)) for x, y in n],
                   (float(np.nan_to_num(a["Len Channel"])) * ft,) * 3, [tuple(float(b[k]) * ft for k in ("Left Sta", "Right Sta", "Elevation")) for b in still],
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
    energy = {int(r["Structure ID"]) for r in g["Bridge Coefficient Attributes"][()] if int(r["Method"]) == 0} if "Bridge Coefficient Attributes" in g else set()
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
                if b["Permanent"]:
                    z = np.where(there, np.maximum(z, b["Elevation"]), z)
                else:
                    opens = np.where(there, b["Elevation"], opens)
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


def most(sc, plans: list) -> list[float]:
    """The largest flow that can come to each road: what the dam lets go, the peak of every side stream above it and the breach of every other dam above it, for the worst plan."""
    order = {x.rs: i for i, x in enumerate(sc.sections)}
    stands = {k.rs: order[k.up.rs] for k in sc.nodes}

    def there(pl, i: int) -> float:
        sides = sum(float(np.max(q)) for rs, (_, q) in pl.side_inflows.items() if order.get(rs, len(order)) <= i)
        return dam_flow(pl) + sides + sum(through(b, b.trigger_elev + OVER_FT) for (*_, rs), b in pl.others if stands[rs] < i)

    return [max(there(pl, stands[k.rs]) for pl in plans) for k in sc.nodes]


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
    from .ras1d import low_water
    from .road_files import WEIR

    k.most = float(f"{q:.2g}")
    river = low_water(sc.sections[at(sc, k):], lambda s: k.most, sc.outlet_slope, 150.0, sea=sc.outlet_level)[:2]
    low = float(np.min(k.top_up[1]))
    top = max(over_road(*k.top_up, k.most, WEIR), float(river.max()), low, k.up.low)
    k.high = round(top + max(10.0, 0.25 * (top - low)), 1)


def wrong(hdf, sc, flows: np.ndarray) -> list:
    """The roads whose table holds a wrong level that matters for the flood of this run: (node, step). flows: by output and section of the valley."""
    import h5py

    if not sc.nodes:
        return []
    with h5py.File(hdf, "r") as f:
        have = read(f)
    out, at = [], {id(x): i for i, x in enumerate(sc.valley)}
    for k in sc.nodes:
        t = have.get(k.rs)
        there = float(np.abs(flows[:, at[id(k.up)]]).max())
        bad = [s for s in t.steps() if s.matters(there)] if t else []
        if bad:
            out.append((k, max(bad, key=lambda s: s.over_ft)))
    return out


__all__ = ["MORE", "SMALL_FLOW", "TRIES", "Step", "Table", "dam_flow", "leak", "most", "over_road", "read", "resize", "size", "standing", "wrong", "wrong_steps"]
