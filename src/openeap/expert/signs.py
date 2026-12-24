"""The signs of a finished HEC-RAS run: some hundred numbers that say how it stands to physics, to good practice and to what is known about the dam.

Ratios are natural logarithms (0: as expected, 0.69: twice as much, -0.69: half). Heights are parts of the dam's height, times are parts of the
time they belong to, so that a 20 ft dam and a 200 ft dam speak the same language. What cannot be worked out is NaN: a model without an
OpenEAP project still has the signs that its own result file supports.

The checks (checks.py) put these numbers to the rules an experienced modeler uses; the trained models (model.py) read the same numbers.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

from ..hec import ras_settings as RS
from ..hec.ras_read import FLIPS, off_the_pool, steps_to_compare
from ..hec.road_tables import SMALL_FLOW, Step
from .case import Case, _acft

G = 32.174
MILE = 5280.0
SWINGS = 1.0  # quick ups and downs of the flow, added up, as a part of its peak. Sound runs reach 0.9, a 1D run on a stream like a waterfall 14
NAN = float("nan")
FROEHLICH = lambda v, h: 35.3147 * 0.607 * (v * 1233.48) ** 0.295 * (h * 0.3048) ** 1.24  # noqa: E731  acre-feet, feet -> cfs (1995a)


def log(a: Any, b: Any = 1.0) -> float:
    """ln(a/b), NaN when there is nothing to compare."""
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return NAN
    return max(min(math.log(a / b), 12.0), -12.0) if a > 0 and b > 0 and math.isfinite(a) and math.isfinite(b) else NAN


def part(a: Any, b: Any) -> float:
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return NAN
    return max(min(a / b, 1e3), -1e3) if b and math.isfinite(a) and math.isfinite(b) else NAN


def num(x: Any) -> float:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return NAN
    return x if math.isfinite(x) else NAN


def middle(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else NAN


def most(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.max()) if len(x) else NAN


class Look:
    """One case with the few quantities that everything else is measured by."""

    def __init__(self, c: Case):
        self.c, self.k = c, c.known or {}
        d, kd = c.dam, self.k.get("dam") or {}
        self.kd, self.kb, self.storm, self.reach, self.sug = kd, self.k.get("breach"), self.k.get("storm"), self.k.get("reach") or {}, self.k.get("suggested") or {}
        self.t, self.q = c.t, c.series.get("dam_flow", np.zeros(0))
        self.pool = c.series.get("pool", np.zeros(0))
        self.crest_low, self.crest = crest_of(d.get("crest"), num(d.get("breach_center_ft")), num(kd.get("spillway_ft")), num(kd.get("crest_ft")))
        a = c.along
        self.bed, self.steep = foot_of(a) if not c.mesh.get("apart") else (NAN, NAN)
        own = self.crest - self.bed
        self.height = num(kd.get("height_ft")) if kd.get("height_ft") else (own if own > 0 else NAN)
        self.sane = self.height if self.height > 0 else 30.0
        self.curve = np.array(c.reservoir["curve"], float) if c.reservoir.get("curve") else None
        self.known_curve = np.array(self.k["curve"], float) if self.k.get("curve") else None
        self.peak = most([self.q.max(), num((d.get("often") or {}).get("peak_cfs"))]) if len(self.q) else NAN  # the outputs for the maps can miss it
        self.i_peak = int(self.q.argmax()) if len(self.q) else 0
        self.flood = self.k.get("flood")
        b = d.get("breach_hr")
        self.t_breach = float(b) if b is not None else NAN
        self.broke = bool(d.get("breach")) and math.isfinite(num(d.get("bottom_width_ft")))
        self.pool_at_breach = float(np.interp(self.t_breach, self.t, self.pool)) if self.broke and len(self.pool) and math.isfinite(self.t_breach) else NAN
        self.dt = float(np.median(np.diff(self.t))) if len(self.t) > 1 else NAN
        self.base = float(self.q[0]) if len(self.q) else NAN
        n = len(c.s)
        self.side_peak, self.side_first, self.side_acft = (np.asarray(a.get(k, np.zeros(n)), float) for k in ("side_peak", "side_first", "side_acft"))
        # the places where the dam's own flood is what moves: above the first side stream of any size, and above the water that stream backs up
        self.calm = self.side_peak <= 0.3 * max(self.peak, 1.0) if n and self.peak == self.peak else np.ones(n, bool)
        if n and not self.calm.all() and self.calm.sum() >= 3 and len(a.get("top", ())) == n:
            free = self.calm & (np.asarray(a["bed"], float) >= float(a["top"][np.flatnonzero(~self.calm)[0]]))
            free &= np.cumprod(free | (np.arange(n) < 3)).astype(bool)
            if free.sum() >= 3:
                self.calm = free
        alone = self.calm.sum() >= 3
        if not alone:  # a river several times its size comes in right at the dam: nowhere is the dam's flood the only one
            self.calm = np.ones(n, bool)
        qp = np.asarray(a.get("q_peak", np.zeros(n)), float)
        first = np.asarray(c.flow[0], float) if c.flow.size else np.zeros(n)
        carry = np.flatnonzero(self.calm & (qp - first >= 0.02 * max(self.peak, 1.0))) if n and self.peak == self.peak else np.zeros(0, int)
        self.last = int(carry[-1]) if len(carry) else (int(np.flatnonzero(self.calm)[-1]) if n else 0)  # the last place that the dam's flood still reaches
        # where a good part of that flood goes by, and not a river several times its size: a bank across the valley can hold it back, and a river can run right beside the dam's stream
        self.passes = self.calm & (qp - first >= 0.1 * self.peak) & (qp <= 1.5 * self.peak) if n and alone and self.peak == self.peak else np.zeros(n, bool)

    def volume(self, h: float) -> float:
        """Acre-feet below level h on the model's own storage curve."""
        return curve_at(self.curve, h)


def curve_at(curve, h) -> float:
    if curve is None or not math.isfinite(num(h)):
        return NAN
    top = curve[-1]
    more = 0.0
    if h > top[0] and len(curve) > 1:
        more = (h - top[0]) * (top[1] - curve[-2][1]) / max(top[0] - curve[-2][0], 1e-6)
    return float(np.interp(h, curve[:, 0], curve[:, 1]) + more)


def foot_of(along: dict) -> tuple[float, float]:
    """(the ground right below the dam, the slope of the valley floor there). On a steep slope the floor falls several feet within the first few hundred."""
    z, s = (np.asarray(along.get(k, ()), float) for k in ("path_bed", "path_s"))
    if not len(z) or len(s) != len(z):
        return NAN, NAN
    near = s <= max(2000.0, s[min(3, len(s) - 1)])
    steep = max(-float(np.polyfit(s[near], z[near], 1)[0]), 0.0) if near.sum() > 2 and np.ptp(s[near]) > 0 else 0.0
    return float((z[:4] + steep * (s[:4] - s[0])).min()), steep


def crest_of(profile, breach_at: float = NAN, spillway: float = NAN, crest: float = NAN) -> tuple[float, float]:
    """(lowest point, the level most of the crest lies at) of the dam's profile. Where the spillway is longer than the dam itself, that level is the spillway's; the breach, which is in the
    embankment, or the known level of the spillway tells. The crest is then the widest level above it: the ends can stand on a hillside. crest: its level on record. At a dam in Connecticut
    the hillside took more of the line than the dam. Of the levels that a fifth of the line beside the spillway has, the one nearest to the record is the dam's."""
    if not profile or len(profile) < 2:
        return NAN, NAN
    p = np.asarray(profile, float)
    x, z = p[:, 0], p[:, 1]
    w = np.diff(x)
    mid = (z[:-1] + z[1:]) / 2
    ok = w > 0
    if not ok.any():
        return float(z.min()), float(np.median(z))
    o = np.argsort(mid[ok])
    run = np.cumsum(w[ok][o])
    low, level = float(z.min()), float(mid[ok][o][np.searchsorted(run, 0.35 * run[-1])])  # the ends climb the valley's sides
    beside = mid[ok] > low + 0.3 if abs(low - spillway) < 0.3 else np.ones(int(ok.sum()), bool)
    if math.isfinite(crest) and beside.any():
        levels, which = np.unique(np.round(mid[ok][beside], 1), return_inverse=True)
        wide = np.bincount(which, w[ok][beside])
        real = np.flatnonzero(wide >= 0.2 * wide.sum())
        if len(real):
            return low, float(mid[ok][beside][which == real[np.argmin(np.abs(levels[real] - crest))]].mean())
    above = mid[ok][o] > level + 0.3
    in_dam = x[0] <= breach_at <= x[-1] and float(np.interp(breach_at, x, z)) > level + 0.3
    if level - low < 0.3 and above.any() and (in_dam or abs(level - spillway) < 0.3):
        up, share = mid[ok][o][above], w[ok][o][above]
        levels, which = np.unique(np.round(up, 1), return_inverse=True)
        wide = np.bincount(which, share)
        i = int(np.argmax(wide))
        return low, float(up[which == i].mean() if wide[i] > 0.4 * share.sum() else up[np.searchsorted(np.cumsum(share), 0.35 * share.sum())])
    return low, level


def signs(c: Case) -> dict[str, float]:
    """Every sign this case supports; the names are in SIGNS."""
    out: dict[str, float] = {}
    x = Look(c)
    for f in (_water, _pool, _storm, _breach, _shape, _start, _valley, _ground, _edges, _settings, _one):
        try:
            with np.errstate(all="ignore"):
                f(x, c, out)
        except (KeyError, IndexError, ValueError, TypeError, ZeroDivisionError, OverflowError) as e:
            c.gaps.append(f"signs {f.__name__[1:]}: {type(e).__name__}: {e}")
    return {k: num(v) for k, v in out.items()}


# ------------------------------------------------------------------ water: where it comes from and where it goes


def _gone(q: np.ndarray) -> int:
    """How many outputs there are until the flood has left the dam: until its flow has fallen to a tenth of the peak. All of them where it never does."""
    i = int(q.argmax())
    low = np.flatnonzero(q[i:] <= 0.1 * q[i])
    return i + int(low[0]) + 1 if len(low) else len(q)


def _flow_and_pool(x: Look, c: Case, o: dict, t: np.ndarray, q: np.ndarray, v: np.ndarray, into: Optional[np.ndarray]) -> None:
    """The flow written at the dam against what the pool lost. t in hours, q and into in cfs, v in acre-feet."""
    mean, pool = (q[1:] + q[:-1]) / 2, x.pool
    if len(c.series.get("often_t", ())) and x.curve is not None:  # the flood of a small reservoir is over within a few outputs for the maps
        often = c.series["often_t"]
        into = np.interp(often, t, into) if into is not None else None
        t, q, mean, pool = often, c.series["often_flow"], c.series["often_mean"], c.series["often_pool"]
        v = np.array([x.volume(h) for h in pool])
    hours = np.maximum(np.diff(t), 1e-9)
    left = -np.diff(v) * 43560.0 / 3600.0 / hours + ((into[1:] + into[:-1]) / 2 if into is not None else 0.0)
    if len(q) > FLIPS and c.kind == "2d":  # a 1D model solves the dam together with the sections beside it, and those hold water of their own
        o["dam.flips"] = float(off_the_pool(q, left, mean, steps_to_compare(t, pool, q, x.curve) if x.curve is not None and len(pool) == len(q) else FLIPS).max())
    n = _gone(q)
    if x.broke and q[n - 1] <= 0.1 * q.max() and (q[:n] > 0.5 * q.max()).sum() >= 5:  # what was made or lost by the time the flood had left the dam; from fewer outputs around the peak the sum is not good to 1%
        out, came = (float((a[:n - 1] * hours[:n - 1]).sum()) * 3600.0 / 43560.0 for a in (mean, left))
        o["water.made_early"] = part(out - came, max(came, 1.0))


def _water(x: Look, c: Case, o: dict) -> None:
    q, t = x.q, x.t
    o["water.error_pct"] = abs(num(c.quality.get("volume_error_pct")))
    left = _acft(t, q)
    into = c.series.get("pool_in")
    v = c.series.get("pool_volume")
    if v is not None and len(v):
        o["water.dam_balance"] = part(left - ((v[0] - v[-1]) + (_acft(t, into) if into is not None else 0.0)), max(abs(left), 1.0))
        o["water.pool_left"] = part(v[-1], v.max())
        if len(q) == len(v):
            _flow_and_pool(x, c, o, t, q, v, into)
    if x.broke and math.isfinite(x.pool_at_breach):
        have = x.volume(x.pool_at_breach) - x.volume(num(c.dam.get("bottom_ft")))
        o["water.released"] = log(left, have + (_acft(t, into) if into is not None else 0.0))
    # what passes each place down the valley against what left the dam and came in from the sides
    if c.flow.size:
        by = np.trapezoid(c.flow, t, axis=0) * 3600 / 43560 / np.maximum(left + x.side_acft, 1.0)
        clear = x.calm & (np.arange(len(by)) > (0 if c.kind == "1d" else 1))  # right below the dam water can still go round the line it is counted at
        clear = clear if clear.any() else x.calm
        o["water.passes_least"], o["water.passes_most"] = float(by[clear].min()), float(by[clear].max())
        o["water.passes_mid"], o["water.out_share"] = float(np.interp(0.5, c.s / c.s[-1], by)), float(by[x.last])


# ------------------------------------------------------------------ the reservoir


def _pool(x: Look, c: Case, o: dict) -> None:
    H, kd = x.sane, x.kd
    pool, crest, bed = num(kd.get("pool_ft")), num(kd.get("crest_ft")), num(kd.get("bed_ft"))
    if len(x.pool):
        o["pool.start_gap"] = (x.pool[0] - pool) / H
        o["pool.start_share"] = part(x.pool[0] - bed, crest - bed) if math.isfinite(crest) else part(x.pool[0] - x.bed, x.crest - x.bed)
        o["pool.peak_over_crest"] = (x.pool.max() - (crest if math.isfinite(crest) else x.crest)) / H
        o["pool.rise"] = (x.pool.max() - x.pool[0]) / H
        if x.storm:
            o["pool.peak_vs_hms"] = (x.pool.max() - max(x.storm["pool"])) / H
            o["pool.start_vs_hms"] = (x.pool[0] - float(np.interp(x.storm["start_hr"], x.storm["t"], x.storm["pool"]))) / H
    v = x.curve
    if v is not None and len(v) > 1:
        o["storage.at_pool"] = log(curve_at(v, pool), kd.get("normal_acft"))
        o["storage.at_crest"] = log(curve_at(v, crest if math.isfinite(crest) else x.crest), kd.get("max_acft"))
        o["storage.top_gap"] = (v[-1][0] - (crest if math.isfinite(crest) else x.crest)) / H
        o["storage.pool_over_top"] = (x.pool.max() - v[-1][0]) / H if len(x.pool) else NAN
        wet = v[v[:, 1] > 0.002 * v[-1][1]]
        o["storage.floor_gap"] = (wet[0][0] - (bed if math.isfinite(bed) else x.bed)) / H if len(wet) else NAN
        at = pool if math.isfinite(pool) else (x.pool[0] if len(x.pool) else NAN)
        acres = (curve_at(v, at + 0.5) - curve_at(v, at - 0.5))
        o["storage.acres"] = log(acres, kd.get("acres"))
        o["storage.mean_depth"] = part(part(curve_at(v, at), acres), H)  # 1/3 for a cone, 1 for a box
        if x.known_curve is not None and len(x.pool):
            z = np.linspace(x.pool[0], max(x.pool.max(), x.pool[0] + 0.05 * H), 7)
            o["storage.vs_known"] = middle([log(curve_at(v, q), curve_at(x.known_curve, q)) for q in z])


# ------------------------------------------------------------------ the storm


def slower(t: np.ndarray, q: np.ndarray, ht: np.ndarray, hq: np.ndarray) -> float:
    """How many times as long a flood takes as another one that has the same values: the time between them was entered wrong. 1 for the same flood, NaN for a different one."""
    most = max(float(hq.max()), 1e-9)
    off = lambda k: float(np.mean(np.abs(q - np.interp(t / k, ht, hq)))) / most  # noqa: E731
    k = min(np.exp(np.linspace(-2.1, 2.1, 127)), key=off)
    k = min(k * np.linspace(0.96, 1.04, 17), key=off)
    if off(k) < 0.1 and off(k) < 0.5 * off(1.0):
        return float(k)
    return 1.0 if off(1.0) < 0.1 else NAN


def _storm(x: Look, c: Case, o: dict) -> None:
    into, t = c.series.get("pool_in"), x.t
    sqmi = num(x.kd.get("sqmi"))
    side = c.series.get("in_flow")
    if into is not None and len(into):
        vol = _acft(t, into)
        o["storm.runoff_in"] = part(vol * 12, sqmi * 640)
        o["storm.peak_per_sqmi"] = log(into.max(), sqmi)
        o["storm.creager"] = part(into.max(), 46 * sqmi ** (0.894 * sqmi**-0.048)) if sqmi > 0 else NAN  # Creager's C: above 100 no flood on record
        if x.storm:
            ht, hq = np.asarray(x.storm["t"]) - x.storm["start_hr"], np.asarray(x.storm["inflow"])
            here = (ht >= 0) & (ht <= t[-1])
            if here.sum() > 1:
                o["storm.volume_vs_hms"] = log(vol, _acft(ht[here], hq[here]))
                o["storm.peak_vs_hms"] = log(into.max(), hq[here].max())
                o["storm.pace_vs_hms"] = log(slower(t, into, ht, hq), 1.0)
                i = int(np.argmax(x.storm["pool"]))
                o["storm.hours_after_peak_pool"] = float(t[-1] - ht[i])
    if side is not None and x.storm:
        o["sides.volume_vs_dam"] = part(_acft(t, side), max(_acft(t, into), 1.0)) if into is not None else NAN
    path = num(c.mesh.get("path_ft")) / MILE
    here = [s for s in x.reach.get("streams") or [] if s.get("sqmi") and s["mile"] < path - 0.1 and s.get("storm", not s.get("river"))]
    o["sides.area_vs_dam"] = part(sum(s["sqmi"] for s in here), sqmi)
    if side is not None and into is not None and x.storm and here:
        expected = _acft(t, into) * sum(s["sqmi"] for s in here) / max(sqmi, 1e-6)
        o["sides.volume_vs_area"] = log(max(_acft(t, side), 1e-3 * expected), expected)
    sides = (x.storm or {}).get("sides")
    if side is not None and sides:  # what HEC-HMS sends down the same streams in the same hours
        ht, end = np.asarray(x.storm["t"]) - x.storm["start_hr"], num(x.reach.get("modeled_mi"))
        each = [(w["mile"], _acft(t, np.interp(t, ht, w["q"])) if w["q"] else (w["mean_cfs"] or 0.0) * t[-1] * 3600 / 43560) for w in sides]
        least, all_ = (sum(v for mile, v in each if mile < end + more) for more in (-0.25, 0.25))  # one that joins right at the model's end can be in it or not
        has = _acft(t, side)
        if all_ > 0:
            o["sides.volume_vs_hms"] = log(max(has, 1e-3 * all_), min(max(has, least), all_))
    if len(x.q):
        least = np.min(c.flow[1:3][:, x.calm]) if c.flow.size and len(c.flow) > 2 else x.q[:3].min()
        o["flow.least_share"] = part(max(least - _by_nature(x, c), 0.0), x.peak)
        o["flow.base_vs_mean"] = log(max(x.base, 1e-3), x.reach.get("mean_cfs")) if x.flood == "sunny_day" else NAN


def _by_nature(x: Look, c: Case) -> float:
    """The flow that a storm run begins with anyway, cfs: a run can start in the middle of the storm. From HEC-HMS, else what the reservoir gets first where a flood follows."""
    if x.storm:
        return max(float(np.interp(x.storm["start_hr"], x.storm["t"], x.storm[k])) for k in ("inflow", "outflow"))
    into = c.series.get("pool_in")
    return float(into[0]) if into is not None and len(into) and into.max() > 2 * into[0] else 0.0


# ------------------------------------------------------------------ the dam and its breach


def level_pool(curve, pool: float, bottom: float, width: float, slope: float, hours: float, coef: float, inflow=None, progress=None, crest: float = NAN, hole: Optional[tuple[float, float]] = None,
               beside: tuple[float, float] = (0.0, 0.0)) -> tuple[float, float]:
    """(peak cfs, hours to it) of the flow through a dam while a breach opens, by storage and weir flow alone, without the water below: the most a level reservoir can give.

    The breach grows as HEC-RAS 6.6 lets it (found by experiment at nine dams, in 1D and 2D): wider and deeper at one pace, at which the larger of its bottom width and its depth would be reached when
    the breach is formed; the smaller of the two is there sooner. crest: the level it starts from. hole: (its level, the orifice coefficient) where the dam is piping. The hole grows as a square around
    its level at the same pace. When its top reaches the pool the roof falls in; from then on the bottom goes down and the sides lean over evenly until the breach is formed.
    beside: (what the rest of the dam lets through with the pool as it is now, the level where that ends)."""
    if curve is None or not all(map(math.isfinite, (pool, bottom, width, slope, hours, coef))) or pool <= bottom or len(curve) < 2:
        return NAN, NAN
    e, s = curve[:, 0], curve[:, 1]
    v = curve_at(curve, pool)
    hours = max(hours, 1e-3)
    end = hours * 3 + 2 * 12.1 * v / max(FROEHLICH(max(v, 0.01), pool - bottom), 1.0)
    n = 1500
    dt = end / n
    best = (0.0, 0.0)
    h = pool
    grow = np.array(progress, float).T if progress else None
    crest = crest if math.isfinite(crest) and crest > bottom else pool
    side = max(width, crest - bottom)
    fell: Optional[tuple[float, float]] = None  # how far the breach had formed when the roof fell in, and where its bottom was
    for i in range(n):
        f = min((i + 0.5) * dt / hours, 1.0)
        f = float(np.interp(f, *grow)) if grow is not None else f
        b, lean = min(side * f, width), 1.0
        if hole is None:
            z = max(crest - side * f, bottom)
        else:
            top, z = hole[0] + side * f / 2, max(hole[0] - side * f / 2, bottom)
            if fell is None and (top >= h or f >= 1.0):
                fell = (min(f, 0.999), z)
            if fell is not None:
                lean = min(max((f - fell[0]) / (1.0 - fell[0]), 0.0), 1.0)
                z = fell[1] - (fell[1] - bottom) * lean
        if hole is not None and fell is None:
            q = hole[1] * b * (top - z) * math.sqrt(64.4 * max(h - (top + z) / 2, 0.0))
        else:
            d = max(h - z, 0.0)
            q = coef * b * d**1.5 + 0.8 * coef * slope * lean * d**2.5
        if beside[0] > 0 and h > beside[1]:
            q += beside[0] * ((h - beside[1]) / max(pool - beside[1], 0.01)) ** 1.5
        if q > best[0]:
            best = (q, (i + 0.5) * dt)
        v = v + ((float(np.interp((i + 0.5) * dt, *inflow)) if inflow is not None else 0.0) - q) * dt * 3600 / 43560
        if v <= 0:
            break
        h = float(np.interp(v, s, e)) if v < s[-1] else e[-1] + (v - s[-1]) * (e[-1] - e[-2]) / max(s[-1] - s[-2], 1e-6)
        if f >= 1 and q < 0.5 * best[0]:
            break
    return best


def alone(x: Look, coef: float = 2.6) -> tuple[float, float]:
    """(peak cfs, hours to it) that the model's own reservoir and breach give without HEC-RAS. 2.6 is a sound weir coefficient, whatever the model has."""
    d, own, into = x.c.dam, x.c.dam.get("set") or {}, x.c.series.get("pool_in")
    if not x.broke:
        return NAN, NAN
    bottom, slope, p = num(d.get("bottom_ft")), middle([num(d.get("left_slope")), num(d.get("right_slope"))]), x.pool_at_breach
    crest = x.crest if math.isfinite(x.crest) else p
    before = float(np.interp(x.t_breach, x.t, x.q)) if len(x.q) else 0.0
    return level_pool(x.curve, p, bottom, num(d.get("bottom_width_ft")), slope, num(own.get("hours") if own.get("hours") else d.get("formed_hr")), coef, (x.t - x.t_breach, into) if into is not None else None,
                      own.get("progress"), crest, _hole(x, x.c, own, crest, bottom), (before, min(x.crest_low, p)))


def _hole(x: Look, c: Case, own: dict, crest: float, bottom: float) -> Optional[tuple[float, float]]:
    """(level, orifice coefficient) of the hole that a piping breach begins with. None for one that begins at the crest."""
    top, low = (c.series.get(k, np.zeros(0)) for k in ("breach_top", "breach_bottom"))
    seen = np.flatnonzero(np.isfinite(top)) if len(top) and len(top) == len(low) else ()
    if own.get("piping") is False or own.get("piping") is None and not (len(seen) and float(np.nanmin(top)) < crest - 1):
        return None
    at = num(own.get("piping_ft"))
    if not math.isfinite(at) and len(seen):
        at = float(top[seen[0]] + low[seen[0]]) / 2  # it grows up and down at one pace
    return (at, 0.5) if bottom <= at < x.pool_at_breach else None


def pace(x: Look, c: Case) -> tuple[float, float, int]:
    """Does the breach open at the pace that the plan gives it? How far it is off at most (a share of its width, + ahead), the largest growth beyond the plan's from one output to the
    next, and at which output that begins. NaN, NaN, -1 where it can't be told."""
    d, wide = c.dam, c.series.get("breach_width")
    own = d.get("set") or {}
    width, formed = num(d.get("bottom_width_ft")), num(own.get("hours") if own.get("hours") else d.get("formed_hr"))
    depth = (x.crest if math.isfinite(x.crest) else x.pool_at_breach) - num(d.get("bottom_ft"))
    if not own or own.get("method") not in (None, "own values"):  # the plan is not at hand, or HEC-RAS's physical breach sets its own pace
        return NAN, NAN, -1
    if wide is None or not width > 0 or not formed > 4 * x.dt or not math.isfinite(x.t_breach):
        return NAN, NAN, -1
    s = np.clip((x.t - x.t_breach) / formed, 0.0, 1.0)
    plan = np.array(own.get("progress") or [[0.0, 0.0], [1.0, 1.0]], float)
    # HEC-RAS 6.6 widens and deepens it at one pace: the larger of its final width and its height over the formation time, so a narrow one has its width early
    want, has = np.minimum(np.interp(s, plan[:, 0], plan[:, 1]) * max(1.0, depth / width if depth == depth else 1.0), 1.0), wide / width
    on = (s > 0.05) & (s < 1.0)
    if on.sum() < 3:
        return NAN, NAN, -1
    off, more = (has - want)[on], np.diff(has) - np.diff(want)
    return float(off[np.argmax(np.abs(off))]), float(more.max()), int(np.argmax(more))


def _breach(x: Look, c: Case, o: dict) -> None:
    H, d, kb = x.sane, c.dam, x.kb
    wanted = x.flood in ("sunny_day", "sdf") if x.flood else bool(d.get("breach"))
    at = num((d.get("set") or {}).get("trigger_ft"))
    # the plan has a breach, but the result file says nothing about it, or not even about the dam
    untold = not d.get("breach") and (bool(d.get("set")) or not d.get("name")) and not (len(x.pool) and x.pool.max() < at - 0.05)
    o["breach.wanted"], o["breach.happened"] = float(wanted), NAN if untold else float(x.broke)
    crest, bed = num(x.kd.get("crest_ft")), num(x.kd.get("bed_ft"))
    o["dam.crest_gap"] = (x.crest - crest) / H
    o["dam.lowest_gap"] = (x.crest_low - num(x.kd.get("spillway_ft"))) / H
    o["dam.lowest_below"] = (x.crest - x.crest_low) / H
    o["dam.height_own"] = log(x.crest - x.bed, x.kd.get("height_ft")) if x.crest > x.bed else (-3.0 if math.isfinite(x.crest - x.bed) else NAN)
    o["dam.coef"] = num(d.get("weir_coef"))
    o["dam.bed_gap"] = (x.bed - bed) / H
    o["dam.foot_gap"] = (num(x.kd.get("foot_ft")) - bed) / H  # the ground the lidar shows there. The 1D model cuts a channel into it
    if len(x.pool) and len(x.q):
        o["dam.over_at_start"] = (x.pool[0] - x.crest_low) / H
        o["dam.over_at_peak"] = (x.pool.max() - x.crest_low) / H
        o["flow.dam_start_share"] = part(x.base, x.peak)
    o["peak.per_mean"] = log(x.peak, x.reach.get("mean_cfs"))
    o["peak.vs_height"] = log(x.peak, 65 * H**1.85)  # USBR's envelope of dam failures, cfs and feet
    if x.storm:
        o["peak.vs_hms_out"] = log(x.peak, max(x.storm["outflow"]))
    own = d.get("set") or {}  # the breach as the plan file asks for it
    if own.get("trigger_ft") is not None and own.get("at_level", True) and len(x.pool):
        o["breach.trigger_vs_pool"] = (own["trigger_ft"] - x.pool.max()) / H
        o["breach.trigger_vs_start"] = (own["trigger_ft"] - x.pool[0]) / H
    o["breach.coef"] = num(own.get("weir_coef"))
    if not x.broke:
        return
    width, bottom, slope = num(d.get("bottom_width_ft")), num(d.get("bottom_ft")), middle([num(d.get("left_slope")), num(d.get("right_slope"))])
    p, formed = x.pool_at_breach, num(own.get("hours") if own.get("hours") else d.get("formed_hr"))
    highest = float(x.pool.max()) if len(x.pool) else NAN
    top = x.crest if math.isfinite(x.crest) else p
    depth = top - bottom
    o["breach.width_heights"] = part(width + slope * depth, depth)
    top_of_hole = c.series.get("breach_top")
    if own.get("piping") if own.get("piping") is not None else top_of_hole is not None and np.isfinite(top_of_hole).any():
        o["breach.hole"] = part(max(width, 0.0), width + slope * depth)  # HEC-RAS lets water through a hole only over the bottom width
    o["breach.slope"] = slope
    down = next((z for z in (num(x.kd.get("bottom_ft")), bed, x.bed) if math.isfinite(z)), NAN)  # as far as the breach should go: where the user has said, or to the streambed
    o["breach.depth_share"] = part(top - bottom, top - down)
    o["breach.bottom_vs_bed"] = (bottom - down) / H
    o["breach.in_ground"] = (num(d.get("breach_ground_ft")) - bottom) / H  # 2D: HEC-RAS lets no water out below the ground of the cells there
    o["breach.feet_per_hour"] = log(depth, max(formed, 0.5 * x.dt if math.isfinite(x.dt) else 0.02))  # downward erosion; embankments seldom exceed 300 ft/h
    o["breach.start_vs_crest"] = (p - top) / H
    o["breach.start_vs_peak_pool"] = (p - highest) / H
    have = x.volume(p) - x.volume(bottom)
    o["peak.vs_froehlich"] = log(x.peak, FROEHLICH(have, p - bottom)) if have > 0 and p > bottom else NAN
    o["breach.time_vs_drain"] = log(max(formed, 0.02), 2 * 12.1 * have / x.peak) if x.peak > 0 else NAN  # hours the reservoir would take at the peak flow
    # Froehlich (2008) for this model's own water: average width and time
    if have > 0 and p > bottom:
        m3, hb = have * 1233.48, max(depth, 1.0) * 0.3048
        o["breach.width_vs_froehlich"] = log(width + slope * depth, 0.27 * (1.3 if highest > top else 1.0) * m3 ** (1 / 3) / 0.3048)
        o["breach.time_vs_froehlich"] = log(max(formed, 0.4 * x.dt), 63.2 * math.sqrt(m3 / (9.81 * hb**2)) / 3600)
    o["breach.growth_gap"], o["breach.growth_jump"], _ = pace(x, c)
    o["breach.cut_off"] = float(bool(d.get("cut_off")))
    if len(x.q):
        back = np.maximum(-x.q, 0.0)
        if c.series.get("pool_volume") is not None and len(x.t) > 2:  # with the water level on both sides the flow written down jumps from step to step while the pool goes on falling
            back = np.minimum(back, np.maximum(np.gradient(c.series["pool_volume"] * 43560.0, x.t * 3600.0), 0.0))
        o["dam.backwards"] = part(float(np.max(back[x.t >= x.t_breach], initial=0.0)), x.peak)
    q1, t1 = alone(x)
    o["peak.vs_own_breach"] = log(x.peak, q1)
    o["peak.hours_vs_own"] = log(max(x.t[x.i_peak] - x.t_breach, 0.5 * x.dt), max(t1, 0.5 * x.dt))
    if kb:
        wide = lambda w, z: max(w + (z if z == z else slope) * depth, 0.5)  # noqa: E731 - on average, as the formulas count: a V has no bottom width
        o["breach.width_ratio"] = log(wide(width, slope), wide(num(kb.get("width_ft")), num(kb.get("slope")))) if kb.get("width_ft") is not None else NAN
        o["breach.hours_ratio"] = log(max(formed, 0.4 * x.dt), kb.get("hours"))
        o["breach.start_gap"] = (p - num(kb.get("pool_ft"))) / H
        o["peak.vs_expected"] = log(x.peak, kb.get("peak_cfs"))
        r = kb.get("regressions") or {}
        o["peak.vs_largest_known"] = log(x.peak, max((num(v) for v in r.values() if v), default=NAN))
        o["peak.vs_smallest_known"] = log(x.peak, min((num(v) for v in r.values() if v), default=NAN))
        if x.storm:
            i = int(np.argmax(x.storm["pool"]))
            o["breach.hours_before_peak_pool"] = x.storm["t"][i] - x.storm["start_hr"] - x.t_breach
    b = c.series.get("breach_flow")
    if b is not None and b.max() > 0:  # the coefficient that the flow through the full breach points to, while the water below does not hold it back
        tail = c.series.get("tail", np.full(len(x.t), -np.inf))
        w = c.series["breach_width"]
        zb = c.series["breach_bottom"]
        d1 = x.pool - zb
        ok = (w > 0.5 * width) & (d1 > 1.0) & (np.nan_to_num(tail, nan=-1e9) < zb + 0.6 * d1) & (b > 0.2 * b.max())
        if ok.any():
            o["breach.coef_seen"] = middle(b[ok] / (w[ok] * d1[ok] ** 1.5 + 0.8 * slope * d1[ok] ** 2.5))
        o["breach.held_back"] = part(np.nanmax((tail - bottom)[max(x.i_peak - 1, 0):x.i_peak + 2]), p - bottom)
        o["dam.beside_breach"] = part(x.q[x.i_peak] - b[x.i_peak], x.peak)


# ------------------------------------------------------------------ the shape of the flood


def wiggle(q: np.ndarray) -> float:
    """How much a hydrograph goes up and down beyond one rise and one fall, as a part of its rise (or of a quarter of its peak, for a flow that hardly changes)."""
    top = _rise(q)
    return float(np.abs(np.diff(q)).sum() / top - (q.max() - q[0]) / top - (q.max() - q[-1]) / top) if top > 0 else NAN


def _rise(q: np.ndarray) -> float:
    return max(float(q.max() - q.min()), 0.25 * float(q.max()))


def pool_fall(x: Look, step_s: float) -> float:
    """How many feet the reservoir falls in one step of the computation while the flood runs out of it."""
    if len(x.pool) < 3 or len(x.q) != len(x.pool) or not x.peak > 0:
        return NAN
    busy = 0.5 * (x.q[1:] + x.q[:-1]) > 0.05 * x.peak
    fall = -np.diff(x.pool) / np.maximum(np.diff(x.t) * 3600.0, 1e-9) * step_s
    return middle(fall[busy & (fall > 0)])


def quick_wiggle(q: np.ndarray, dt: float, step_s: float = NAN) -> float:
    """The part of it that is gone after evening the flow out over 20 minutes (or five outputs, or ten steps of the computation, where those are longer). Slower ups and downs are real water: at a
    dam in Ohio the flood of a larger stream comes back up the valley, stops the dam's flood and lets it go again, 2.7 times the peak when all is added up. A run of weeks or months counts by its
    worst three days: the small ups and downs of a real river add up too."""
    long = int(round(72 / dt)) if dt > 0 else len(q)
    if len(q) > 1.5 * long > 3 and _rise(q) > 0:
        parts = [p for i in range(0, len(q) - long // 2, long // 2) if _rise(p := q[i:i + long]) > 0]
        return max(quick_wiggle(p, dt, step_s) * _rise(p) / _rise(q) for p in parts)
    even = _evened(q, dt, step_s)
    return max(wiggle(q) - wiggle(even), 0.0) if len(even) and even.max() > 0 else wiggle(q)


def _evened(q: np.ndarray, dt: float, step_s: float) -> np.ndarray:
    """A series evened out over 20 minutes, five outputs or ten steps, whichever is longest. Empty for a run shorter than that."""
    n = int(round(max(1 / 3, 5 * dt, 10 * step_s / 3600 if step_s > 0 else 0.0) / dt)) | 1 if dt > 0 else len(q)
    return np.convolve(np.pad(q, n // 2, mode="edge"), np.full(n, 1 / n), "valid") if n < len(q) else np.zeros(0)


def rocks(c: Case, i: int) -> float:
    """How far the water level at a place goes up and down with the quick swings of the flow there, feet from low to high."""
    if c.level.shape != c.flow.shape or len(c.t) < 3:
        return NAN
    h = c.level[:, i]
    even = _evened(h, float(np.median(np.diff(c.t))), num(c.plan.get("step_s")))
    return 2 * float(np.nanpercentile(np.abs(h - even), 95)) if len(even) else NAN


def between_banks(s: np.ndarray, roads: Sequence[float], near: float = 2640.0) -> np.ndarray:
    """The places between two road banks close to each other, and the one just above them. There a flood comes back from the lower one as a wave and goes to and fro for a while, and that is no error
    of the computation: in Indiana it did so for a quarter of an hour between a railroad and a highway. roads: the place just above each."""
    out, at = np.zeros(len(s), bool), sorted(roads)
    for a, b in zip(at, at[1:]):
        out |= (np.asarray(s) > a - 1.0) & (np.asarray(s) < b + 1.0) & (b - a < near)
    return out


def _moves(x: Look, c: Case) -> np.ndarray:
    """The places where enough water comes by to judge how it moves, and where no wave between two banks makes it move."""
    back = between_banks(c.s, [r["s_ft"] for r in c.mesh.get("roads") or ()])
    return (c.flow.max(axis=0) >= 0.1 * max(x.peak, 10.0)) & (~back | back[x.calm].all())


def quick_by_place(x: Look, c: Case) -> np.ndarray:
    """The quick ups and downs of the flow (quick_wiggle) at each place, NaN where they do not count. Below the first large side stream they count half in 2D: a line across the valley cuts that stream
    too, more than once where it winds, and at a dam in Kansas the stream's own small jumps added up to the flood's peak that way."""
    step = num(c.plan.get("step_s"))
    return np.array([quick_wiggle(c.flow[:, j], x.dt, step) * (1.0 if x.calm[j] or c.kind == "1d" else 0.5) if on else NAN for j, on in enumerate(_moves(x, c))])


def _shape(x: Look, c: Case, o: dict) -> None:
    t, q = x.t, x.q
    if len(q) < 4:
        return
    o["shape.dam_wiggle"] = wiggle(q)
    o["shape.dam_wiggle_early"] = wiggle(q[:_gone(q)])
    step = num(c.plan.get("step_s"))
    o["shape.dam_quick"] = quick_wiggle(q, x.dt, step)
    o["shape.dam_negative"] = part(min(q.min(), 0.0), x.peak)
    o["shape.dam_end_share"] = part(q[-1], x.peak)
    i = x.i_peak
    before = q[:i + 1]
    low = np.flatnonzero(before < 0.1 * x.peak + 0.9 * before.min())
    rise = float(t[i] - t[low[-1]]) if len(low) else float(t[i])
    o["shape.outputs_in_rise"] = part(rise, x.dt)
    o["shape.jump"] = part(np.abs(np.diff(q)).max(), x.peak)
    if c.flow.size:
        f = c.flow[:, x.calm]
        tops = np.maximum(f.max(axis=0), 1.0)
        w = np.array([wiggle(f[:, j]) for j in np.flatnonzero(_moves(x, c)[x.calm])])
        o["shape.valley_wiggle"], o["shape.valley_wiggle_mid"] = most(w), middle(w)
        o["shape.valley_quick"] = most(quick_by_place(x, c))
        o["shape.valley_negative"] = float((f.min(axis=0) / np.maximum(tops, 0.05 * x.peak)).min())
        when = f.argmax(axis=0)
        moved = tops - f[0] >= 0.02 * x.peak  # where more than the river's own flow comes by
        o["run.peaks_at_end"] = float((when >= len(t) - 2)[moved].mean()) if moved.any() else NAN
        g = c.flow[:, x.last]
        top, at = max(float(g.max()), 1.0), int(g.argmax())
        o["run.last_share"] = part(g[-1] - g[0], top - g[0])
        o["run.last_peak_when"] = part(t[at], t[-1])
        o["run.last_vs_dam"] = log(top, x.peak)
        o["run.reached"] = part(c.s[x.last], c.s[-1])
        o["run.hours"] = float(t[-1])
        o["run.after_last_peak"] = part(t[-1] - t[at], max(t[at] - (x.t_breach if math.isfinite(x.t_breach) else 0.0), x.dt))
        o["run.still_high"] = float(g[-1] - g[0] >= 0.5 * (top - g[0]))
        side = c.series.get("in_flow")
        if side is not None and len(side) and side.max() > 0:
            o["run.sides_at_end"] = part(side[-1], side.max())
        end = c.flow[:, -1]  # the river's own flood at the lower end, which can come long after the dam's
        o["run.end_rising"] = part(end[-1] - end[-1 - max(len(end) // 10, 1)], max(float(end.max()), 1.0)) if end.argmax() >= len(end) - 2 and end[-1] - end[0] >= 0.1 * x.peak else 0.0


# ------------------------------------------------------------------ the flood on its way down the valley


def start_wave(x: Look, c: Case) -> np.ndarray:
    """By place: how much more the river carries in the first minutes, before the dam lets go, than at its lowest in the first hour. HEC-RAS guesses the water at the start; where the
    guess is too high that water runs down the valley as a flood of its own, and the level falls behind it. Where the level does not fall, a river further down backs up instead."""
    t = c.t - c.t[0]
    up = x.q > x.base + 0.05 * x.peak if len(x.q) == len(t) else np.zeros(len(t), bool)
    till = min(1 / 6, float(t[max(int(up.argmax()) - 1, 0)]) if up.any() else 1.0)
    q, h, at = np.abs(c.flow), c.level, np.arange(c.flow.shape[1])
    high = q[t <= till].argmax(axis=0)
    low = np.where(np.arange(len(t))[:, None] >= high, q, np.inf)[t <= 1.0].argmin(axis=0)  # after it: a river that only rises has no such wave
    more = q[high, at] - q[low, at]
    if h.shape == q.shape:
        fell = h[t <= till].max(axis=0) - h[low, at]
        more = np.where(fell <= 0.05, 0.0, more)
    with np.errstate(invalid="ignore"):
        return np.where(quick_by_place(x, c) > SWINGS, 0.0, more)  # one that goes up and down through the whole run has no start of its own


def quickest_rise(x: Look, c: Case) -> float:
    """Seconds from the last time the flow was below a tenth of the flood to its peak, at the place where that is shortest. HEC's practical time step in 1D is a twentieth of it."""
    if not c.flow.size or len(c.t) < 3:
        return NAN
    q, out = np.abs(c.flow), []
    for k in np.flatnonzero(q.max(axis=0) - q[0] > 0.05 * q.max()):
        p, first = int(q[:, k].argmax()), q[0, k]
        low = np.flatnonzero(q[:p, k] <= first + 0.1 * (q[p, k] - first))
        out.append(c.t[p] - c.t[low[-1]])  # the first output is always one
    return 3600.0 * float(min(out)) if out else NAN


def over_step(c: Case, road: dict) -> float:
    """How many feet the flood's highest water above a road stands over the wrong stretch in the road's table. Where the water below the road backs it up that high, HEC-RAS takes the level from another
    curve of the table: in HEC's own dam break the wrong stretch ends at the flood's peak flow, and the water stands 7 ft above it."""
    if not c.level.size:
        return NAN
    return float(np.nanmax(c.level[:, int(np.argmin(np.abs(c.s - road["s_ft"])))])) - road["step"][2]


def table_passes(c: Case, road: dict) -> bool:
    """Whether the flood grows past the wrong stretch in a road's table without losing much to it. Until then the water above the road stands too high, by a wedge that reaches as far up
    as the valley's slope lets it, and the flood has to fill that first."""
    step, flow, a = Step(*road["step"]), road["flow_cfs"], c.along
    if step.hi < SMALL_FLOW * flow:
        return True
    if step.at_peak(flow) and not over_step(c, road) > 1.0 or not len(a.get("path_bed", ())) or not len(a.get("width", ())) or not c.flow.size:
        return False
    s, z = np.asarray(a["path_s"], float), np.asarray(a["path_bed"], float)
    near = (s <= road["s_ft"]) & (s >= road["s_ft"] - 5280.0)
    slope = max((z[near][0] - z[near][-1]) / np.ptp(s[near]), 1e-4) if near.sum() > 1 and np.ptp(s[near]) > 0 else 1e-4
    i = int(np.argmin(np.abs(c.s - road["s_ft"])))
    water = float(np.trapezoid(np.maximum(c.flow[:, i] - c.flow[0, i], 0.0), c.t)) * 3600.0
    return 0.5 * step.over_ft * min(step.over_ft / slope, road["s_ft"]) * num(a["width"][i]) < 0.02 * water


def _moving(along: dict, what: str) -> np.ndarray:
    """The area or the width of the water that flows. A 1D section can also hold water that only stands there: a side valley, a pond."""
    return along.get(f"flow_{what}", along[what])


def _start(x: Look, c: Case, o: dict) -> None:
    if not c.flow.size or len(c.t) < 4 or not x.peak > 0:
        return
    w = start_wave(x, c)
    later = np.abs(c.flow)[c.t - c.t[0] > 1 / 6].max(axis=0)
    o["start.wave"] = most(w / np.maximum(later, 0.1 * x.peak))


def odd_section(c: Case, beside: float = 100.0) -> tuple[float, int, bool]:
    """(feet, which of all sections, beside a road): the bed between the banks of a 1D model that stands farthest above both its neighbours, or below them (less than 0). Beside a road it counts
    by half: the bed is cut for the opening there, and the next section is close by."""
    s, bed = (np.asarray(c.along.get(k, ()), float) for k in ("path_s", "path_channel" if "path_channel" in c.along else "path_bed"))
    if len(bed) < 3:
        return 0.0, 0, False
    off = bed[1:-1] - np.clip(bed[1:-1], np.minimum(bed[:-2], bed[2:]), np.maximum(bed[:-2], bed[2:]))
    road = np.zeros(len(off), bool)
    for q in c.mesh.get("roads") or []:
        road |= np.abs(s[1:-1] - q["s_ft"]) < beside
    i = int((np.abs(off) * np.where(road, 0.5, 1.0)).argmax())
    return float(off[i]), i + 1, bool(road[i])


def steepest(along: dict, over: float = 200.0, most: float = 0.1) -> tuple[float, float, float, float]:
    """Where the bed of a 1D model is steepest over at least `over` feet: (its fall per foot there; where the reach around it that is steeper than `most` begins and ends, in feet below the dam; how
    far the bed falls over that reach)."""
    s, z = (np.asarray(along.get(k, ()), float) for k in ("path_s", "path_bed"))
    ends = np.searchsorted(s, s + over - 0.5)
    got = [((z[i] - z[j]) / (s[j] - s[i]), i, j) for i, j in enumerate(ends) if i < j < len(s)]
    if not got:
        return NAN, NAN, NAN, NAN
    fall, i, j = max(got)
    while i > 0 and z[i - 1] - z[i] > most * (s[i] - s[i - 1]):
        i -= 1
    while j < len(s) - 1 and z[j] - z[j + 1] > most * (s[j + 1] - s[j]):
        j += 1
    return float(fall), float(s[i]), float(s[j]), float(z[i] - z[j])


def _valley(x: Look, c: Case, o: dict) -> None:
    a, s, H = c.along, c.s, x.sane
    if len(s) < 5 or not len(a.get("q_peak", ())):
        return
    q, bed, top = np.maximum(a["q_peak"], 0.0), a["bed"], a["top"]
    L = float(s[-1])
    deep = np.maximum(top - bed, 0.0)
    share = np.maximum(q - x.side_first, 0.0) / max(x.peak, 1.0)
    for name, at in (("a", 0.12), ("b", 0.35), ("c", 0.65), ("d", 0.97)):
        o[f"valley.peak_{name}"] = float(np.interp(at * L, s, share))
        o[f"valley.deep_{name}"] = float(np.interp(at * L, s, deep)) / H
        o[f"sides.peak_{name}"] = float(np.interp(at * L, s, x.side_peak)) / max(x.peak, 1.0)
    o["valley.miles"] = L / MILE
    # peaks that grow without water joining: against the largest flow upstream plus everything that comes in from the sides
    w = q[x.calm][(0 if c.kind == "1d" else 1):]
    if len(w) > 2:
        o["valley.gain"] = most((w[1:] - np.maximum.accumulate(w)[:-1] - np.diff(x.side_peak[x.calm][-len(w):])) / max(x.peak, 1.0))
    if len(w) > 2:
        o["valley.spike"] = most(w[1:-1] / np.maximum(np.maximum(w[:-2], w[2:]), 1.0))
        o["valley.dip"] = float((w[1:-1] / np.maximum(np.minimum(w[:-2], w[2:]), 1.0)).min())
    drop = np.where(x.calm[1:] & (q[:-1] > 0.05 * x.peak), 1 - q[1:] / np.maximum(q[:-1], 1.0), 0.0)
    if len(drop):
        i = int(drop.argmax())
        o["valley.drop_most"], o["valley.drop_widens"] = float(drop[i]), log(a["width"][i + 1], a["width"][i])
    if c.kind == "1d":
        o["valley.steepest"] = steepest(a)[0]
        o["ground.odd_section"] = odd_section(c)[0] / H
    # the slope of the water at the peak, and the roughness that this flow, size and slope point to
    slope = np.full(len(s), np.nan)
    slope[1:-1] = (top[:-2] - top[2:]) / (s[2:] - s[:-2])
    A, W, n = _moving(a, "area"), _moving(a, "width"), a["n"]
    v = q / np.maximum(A, 1.0)
    R = A / np.maximum(W, 1.0)
    ok = (slope > 1e-5) & (A > 1) & (W > 1) & (q > 0.02 * x.peak) & (R > 0.3)
    back = np.where(ok, 1.486 * R ** (2 / 3) * np.sqrt(np.where(ok, slope, 1)) / np.maximum(v, 1e-3), np.nan)
    o["rough.n"] = middle(n)
    o["rough.n_low"] = float(np.nanpercentile(n, 10)) if np.isfinite(n).any() else NAN
    o["rough.back_n"] = middle(back)
    o["rough.back_ratio"] = middle(np.log(np.where(ok, back, np.nan) / n))
    o["rough.vs_suggested"] = log(middle(n), x.sug.get("n"))
    froude = v / np.sqrt(G * np.maximum(R, 0.05))
    o["speed.mid"], o["speed.most"] = middle(v[A > 1]), most(v[A > 1])
    o["speed.froude"], o["speed.froude_most"] = middle(froude[A > 1]), most(froude[A > 1])
    # the flood's travel. Its peak moves at least as fast as a flood wave down a slope, which is 5/3 of the water's own speed, and at most as fast as a wave on standing water, as in the pond behind a road.
    # Side valleys and ponds beside the river have to fill as well, which slows it by as much as they make the water wider
    tp = a["t_peak"]
    start = float(x.t[x.i_peak])
    far = x.passes & (tp > start + 0.5 * x.dt)
    far &= s > 0.25 * (s[far][-1] if far.any() else 0.0)
    if far.any():
        o["travel.fps"] = middle((s[far]) / ((tp[far] - start) * 3600))
        own, dx = np.maximum(v, 0.05), np.diff(s, prepend=0.0)
        beside = np.clip(W / np.maximum(a["width"], 1.0), 0.02, 1.0)
        slow, fast, took = np.cumsum(dx / (5 / 3 * own * beside)), np.cumsum(dx / (own + np.sqrt(G * np.maximum(R, 0.05)))), (tp - start) * 3600
        dt = x.dt * 3600  # peaks are known to the time between two results
        o["travel.vs_water"] = middle(np.log(np.clip(took[far], fast[far] - dt, np.maximum(slow, fast)[far] + dt) / took[far]))  # above 0: faster than any wave, below 0: slower
    if x.calm.sum() > 2:
        o["travel.backwards"] = float((np.diff(tp[x.calm]) < -1.5 * x.dt).mean())
    o["valley.slope"] = part(bed[0] - bed[-1], L)
    o["valley.froude_like"] = log(max(part(bed[0] - bed[-1], L), 1e-6))
    # against the lidar sections, scaled from their flow to this one
    k = x.reach.get("sections") or []
    if k:
        m = np.array([z["mile"] for z in k]) * MILE
        g, kq, kd, kw, ks = (np.array([num(z.get(w)) for z in k]) for w in ("ground_ft", "q_cfs", "depth_ft", "width_ft", "slope"))
        in_ = (s >= m[0] - 0.05 * L) & (s <= m[-1])
        if in_.any():
            at = lambda z: np.interp(s, m, z)  # noqa: E731
            f = np.maximum(q, 1.0) / np.maximum(at(kq), 1.0)
            o["valley.depth_vs_lidar"] = middle(np.log(np.maximum(deep, 0.1) / np.maximum(at(kd) * f**0.4, 0.1))[in_])
            o["valley.width_vs_lidar"] = middle(np.log(np.maximum(a["width"], 1.0) / np.maximum(at(kw) * f**0.2, 1.0))[in_])
            o["ground.vs_lidar"] = middle((bed - at(g))[in_]) / H
            o["ground.vs_lidar_most"] = most(np.abs(bed - at(g))[in_]) / H
            o["ground.slope_vs_lidar"] = log(max(part(bed[0] - bed[-1], L), 1e-5), max(part(g[0] - np.interp(s[-1], m, g), max(min(s[-1], m[-1]) - m[0], 1.0)), 1e-5))
    # the wet area against the volume that made it: mean depth of the flood
    acres = num(c.mesh.get("wet_acres"))
    if acres > 0:
        o["valley.mean_depth"] = part(part(_acft(x.t, x.q), acres), H)


# ------------------------------------------------------------------ the ground of the model


def _ground(x: Look, c: Case, o: dict) -> None:
    H, m = x.sane, c.mesh
    s, bed, top = (c.along.get(k, np.zeros(0)) for k in ("path_s", "path_bed", "path_top"))
    if len(s) > 4:
        up = np.diff(bed)
        o["ground.climbs"] = float(np.clip(up, 0, None).sum()) / H
        o["ground.climb_most"] = float(up.max()) / H
        low = np.minimum.accumulate(bed)
        o["ground.behind_bank"] = float((bed - low).max()) / H  # the highest ground on the water's own way above what lies upstream of it
        drop = -np.diff(top)
        ds = np.maximum(np.diff(s), 1.0)
        o["water.step_most"] = float((drop - np.clip(-up, 0, None)).max()) / H  # water falling where the ground does not: a road bank
        flat = drop < 0.1 * np.maximum((bed[0] - bed[-1]) / max(s[-1] - s[0], 1.0), 1e-5) * ds
        o["water.flat_share"] = float((ds * flat).sum() / ds.sum())
    for k in ("small_hollows", "hollows"):
        o[f"ground.{k}"] = num(m.get(k))
    o["ground.small_hollow"] = part(m.get("small_hollow_ft"), H)
    o["ground.wide_hollow"] = part(m.get("wide_hollow_ft"), H)
    o["ground.spike"] = part(m.get("spike_ft"), H)
    o["ground.relief"] = part(num(m.get("high_ft")) - num(m.get("low_ft")), H)
    o["valley.deepest"] = part(m.get("deepest_ft"), H)


# ------------------------------------------------------------------ the edges of the model


def _edges(x: Look, c: Case, o: dict) -> None:
    m, H = c.mesh, x.sane
    o["edge.wet_share"] = part(m.get("edge_wet"), m.get("edge_cells"))
    o["edge.deepest"] = part(m.get("edge_deepest_ft"), H)
    slopes = [v for v in c.ends.get("normal_depth_slopes") or [] if v]
    ways = c.ends.get("lines") or []
    if c.kind == "2d":
        o["outlet.ways_out"] = float(sum(1 for w in ways if w.get("kind") != "flow hydrograph"))
        o["outlet.kept"] = part(num(sum(w.get("acft") or 0.0 for w in ways if w.get("kind") != "flow hydrograph")), max(_acft(x.t, x.q), 1.0)) if len(x.q) else NAN
    s, bed, top = (c.along.get(k, np.zeros(0)) for k in ("path_s", "path_bed", "path_top"))
    if len(s) > 8:
        L = s[-1] - s[0]
        last, end = s > s[-1] - 0.4 * L, s > s[-1] - 0.08 * L
        fall = max(-float(np.polyfit(s[last], bed[last], 1)[0]), 1e-6) if last.sum() > 3 else NAN
        out = slopes[0] if len(slopes) == 1 else (min(slopes, key=lambda v: abs(log(v, fall))) if slopes and math.isfinite(fall) else NAN)
        given = x.sug.get("outlet_slope")
        if not (c.kind == "2d" and m.get("tied") and not o["outlet.ways_out"]):  # the slope at the end of the 1D river beside the 2D area is not this area's
            o["outlet.vs_valley"] = log(out, max(fall, 2e-5))
            o["outlet.vs_suggested"] = log(out, given)
            o["outlet.slope"] = log(out)
        deep = top - bed
        o["outlet.depth_vs_above"] = log(max(middle(deep[end]), 0.05), max(middle(deep[last & ~end]), 0.05))
        if last.sum() > 3 and end.sum() > 1:
            w1 = (top[last & ~end][0] - top[last & ~end][-1]) / max(s[last & ~end][-1] - s[last & ~end][0], 1.0)
            w2 = (top[end][0] - top[end][-1]) / max(s[end][-1] - s[end][0], 1.0)
            o["outlet.water_slope"] = log(max(w2, 1e-6), max(w1, 1e-6))


# ------------------------------------------------------------------ cells, steps, tolerances


def _settings(x: Look, c: Case, o: dict) -> None:
    m, p, q = c.mesh, c.plan, c.quality
    w = c.along.get("width", np.zeros(0))
    step = num(p.get("step_s"))
    cell = num(m.get("cell_ft"))
    if c.kind == "2d":
        w = w[x.passes] if x.broke and x.passes.any() and len(w) == len(x.passes) else w  # with the dam intact the whole valley's flood is what counts
        o["cells.across"] = middle(w / cell) if len(w) else NAN
        o["cells.across_least"] = float(np.nanpercentile(w / cell, 10)) if np.isfinite(w).any() else NAN
        o["cells.count"] = log(m.get("cells"))
        fits = [num(x.sug.get("cell_ft")), max(middle(w) / RS.ACROSS, 20.0) if x.flood == "sunny_day" and np.isfinite(w).any() else NAN]  # that flood has a mesh of its own
        o["cells.vs_suggested"] = log(cell, np.nanmin(fits)) if np.isfinite(fits[0]) else NAN
        o["cells.vs_height"] = part(cell, x.sane)
        o["step.courant"], o["step.courant_most"] = num(m.get("courant_99")), num(m.get("courant_max"))
        o["speed.fastest"], o["speed.fast"] = num(m.get("fastest_fps")), num(m.get("fast_99_fps"))
        eq = p.get("equation") or ""
        o["plan.diffusion"] = float("diffusion" in eq) if eq else NAN
    v = c.along["q_peak"] / np.maximum(_moving(c.along, "area"), 1.0) if len(c.along.get("area", ())) else np.zeros(0)
    if c.kind == "1d" and len(v):
        o["step.courant"] = part(most(v) * 1.5 * step, max(cell, 1.0))
    formed = num((c.dam.get("set") or {}).get("hours") or c.dam.get("formed_hr"))
    o["step.in_formation"] = log(formed * 3600, step) if x.broke else NAN
    o["step.in_rise"] = log(quickest_rise(x, c), step)
    o["step.seconds"] = log(step)
    o["output.vs_formation"] = log(p.get("output_s"), max(formed, 0.4 * num(x.dt)) * 3600) if x.broke else NAN
    o["output.seconds"] = log(p.get("output_s"))
    o["plan.theta"], o["plan.tolerance"], o["plan.max_iterations"] = num(p.get("theta")), num(p.get("ws_tol_ft")), num(p.get("max_iterations"))
    o["quality.iterations"], o["quality.at_most"] = num(q.get("iterations_mean")), num(q.get("hit_max_pct"))
    o["quality.iteration_error"], o["quality.level_error"] = num(q.get("iteration_error_ft")), num(q.get("ws_error_ft"))
    o["quality.finished"] = {True: 1.0, False: 0.0}.get(c.finished, NAN)


# ------------------------------------------------------------------ cross sections


def _one(x: Look, c: Case, o: dict) -> None:
    if c.kind != "1d":
        return
    m, a = c.mesh, c.along
    o["sections.length_vs_line"] = num(m["length_off"]) if m.get("length_off") is not None else log(m.get("path_ft"), m.get("line_ft"))
    if m.get("length_off") is not None:
        o["sections.length_odd"] = abs(log(*m["length_odd"][1:])) if m.get("length_odd") else 0.0
    o["sections.vs_suggested"] = log(m.get("cell_ft"), x.sug.get("spacing_ft"))
    if len(a.get("width", ())):
        w, deep = a["width"], np.maximum(a["top"] - a["bed"], 0.1)
        o["sections.channel_share"] = middle(a["channel"] / np.maximum(w, 1.0))
        o["sections.river_share"] = middle(a["low_width"] / np.maximum(np.minimum(a["channel"], w), 1.0)) if "low_width" in a else NAN  # of what the flood covers between the banks
        o["sections.gap_widths"] = part(m.get("cell_ft"), middle(w))
        fall = max(o.get("valley.slope", NAN), 1e-5)
        o["sections.gap_vs_samuels"] = log(m.get("cell_ft"), 0.15 * middle(deep) / fall)
        o["sections.longest_vs_mid"] = log(m.get("longest_gap_ft"), m.get("cell_ft"))
        o["sections.n_contrast"] = middle(np.log(a["n_beside"] / a["n_channel"]))
    roads = m.get("roads") or []
    if roads:
        o["roads.table_over"] = max((q["step"][3] for q in roads if q["step"] and not table_passes(c, q)), default=0.0) / x.sane
        o["roads.table_room"] = min(log(q["table_cfs"], q["flow_cfs"]) for q in roads)
