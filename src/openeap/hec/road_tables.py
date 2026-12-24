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


# ------------------------------------------------------------------ OpenEAP's own models


def dam_flow(pl) -> float:
    """More than the dam can let go in a plan: the whole breach under the highest water in the reservoir, and all that flows in."""
    q, b = float(np.max(pl.pool_inflow[1])), pl.breach
    if b is not None:
        h = max(pl.pool_start_elev, b.trigger_elev) - b.bottom_elev
        q += b.weir_coef * h**1.5 * (b.bottom_width_ft + 0.4 * (b.left_slope + b.right_slope) * h)
    return q


def most(sc, plans: list) -> list[float]:
    """The largest flow that can come to each road: what the dam lets go and the peak of every side stream above it, for the worst plan."""
    order = {x.rs: i for i, x in enumerate(sc.sections)}
    return [max(dam_flow(pl) + sum(float(np.max(q)) for rs, (_, q) in pl.side_inflows.items() if order.get(rs, len(order)) <= order[k.up.rs]) for pl in plans) for k in sc.nodes]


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
    from .ras1d_files import first_flows

    starts = [first_flows(sc, pl) for pl in plans]
    for k, q in zip(sc.nodes, most(sc, plans)):
        k.leak = leak(min(f[at(sc, k)] for f in starts), k.stands or standing(k))
        resize(sc, k, q)


def at(sc, k) -> int:
    """The number of the section above a road."""
    return next(n for n, x in enumerate(sc.sections) if x is k.up)


def standing(k) -> float:
    """How deep the river stands above a blocked road before the flood: a quarter of the road's height, at most 5 ft."""
    return float(np.clip(0.25 * (float(np.min(k.top_up[1])) - max(k.up.bed, k.down.bed)), 1.5, 5.0))


def leak(q: float, deep: float) -> tuple[float, float]:
    """The opening (width, height) that lets q through a blocked road with that much water above it. A 1D model needs some flow in the river from the start. Without this way out it would
    fill the ground above the road before the flood comes, and the flood would find no room there."""
    from .road_files import DRAIN

    return round(max(q / (3.0 * deep**1.5), DRAIN[0]), 1), round(max(0.8 * deep, DRAIN[1]), 1)


def resize(sc, k, q: float) -> None:
    """One road's table for flows up to q. HEC-RAS cuts it off where its level for that flow does not fit under the highest one named, so that one gets room."""
    from .ras1d import low_water
    from .road_files import WEIR

    k.most = float(f"{q:.2g}")
    river = low_water(sc.sections[at(sc, k):], lambda s: k.most, sc.outlet_slope, 150.0)[:2]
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
