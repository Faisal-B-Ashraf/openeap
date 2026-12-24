"""The silent-mistake checks: what an experienced modeler looks at after HEC-RAS says "Finished Successfully".

Every rule holds one or two signs (signs.py) against physics, against HEC's own guidance or against what is known about the dam. The limits are set
so that sound models of real dams pass: tools/expert_lab/score.py counts, for each rule, how often it speaks up about a sound run and how often it
finds the mistake it is there for. A sign that a model does not support is NaN, and a comparison with NaN is false: the rule then keeps quiet.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Iterator, NamedTuple, Optional

import numpy as np

from ..hec import ras_settings as RS
from ..hec.ras_files import MOST_BEFORE_DOUBLE
from ..hec.road_tables import SMALL_FLOW
from .case import Case
from .finding import Finding, Place, in_order
from .signs import MILE, NAN, SWINGS, Look, curve_at, middle, num, odd_section, over_step, pace, pool_fall, quick_by_place, rocks, signs, start_wave, steepest, table_passes

FLOOD = {"sunny_day": "sunny-day failure", "sdf": "design flood with the dam failing", "sdf_no_breach": "design flood with the dam holding"}
# what a storage curve is off by when its volumes are in another unit (acre-feet expected)
VOLUMES = {43.56: "thousands of cubic feet", 43560.0: "cubic feet", 1 / 3.0689: "millions of gallons", 1.2335: "thousands of cubic meters", 1233.48: "cubic meters", 1 / 1.9835: "cfs-days",
           1613.33: "cubic yards", 0.1: "a decimal point one place too far left", 10.0: "a decimal point one place too far right", 1 / 43.56: "a second conversion from thousands of cubic feet",
           3.0689: "a second conversion from millions of gallons", 1.9835: "a second conversion from cfs-days"}
CMS = math.log(35.3147)
STEP_FT, POND_FT = 3.0, 150.0  # something stands across the valley where the highest water falls this much more over a short way than the valley does, and stands level this far above it
RULES: list[Callable] = []


# ------------------------------------------------------------------ numbers in words


def three(v: float) -> float:
    return float(f"{v:.3g}") if math.isfinite(v) else v


def ft(v: float) -> str:
    return f"{v:,.1f} ft"


def cfs(v: float) -> str:
    return f"{three(v):,.0f} cfs" if abs(v) >= 100 else f"{three(v):,g} cfs"


def acft(v: float) -> str:
    return f"{three(v):,.0f} acre-feet" if abs(v) >= 100 else f"{three(v):,g} acre-feet"


def hrs(v: float) -> str:
    return f"{v:.1f} hours" if v >= 2 else f"{v * 60:.0f} minutes" if v * 60 >= 1.5 else f"{v * 3600:.0f} seconds"


def every(s: float) -> str:
    return f"{s:g} seconds" if s < 120 else f"{s / 60:g} minutes" if s < 7200 else f"{s / 3600:g} hours"


def times(r: float) -> str:
    """A natural logarithm of a ratio as "3.2 times" or "a third of"."""
    x = math.exp(r)
    if x >= 1.095:
        return f"{x:.2g} times" if x < 10 else f"{x:,.0f} times"
    return f"{x * 100:.0f}% of" if x > 0.01 else f"{x * 100:.1g}% of"


def _row(names: list[str]) -> str:
    """Names as one says them: A, B and C. Of many only the first few."""
    names = names if len(names) < 6 else [*names[:4], f"{len(names) - 4} more"]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def percent(v: float) -> str:
    return f"{v * 100:.0f}%" if v >= 0.095 else f"{v * 100:.1f}%"


# ------------------------------------------------------------------ one run under examination


class Exam:
    def __init__(self, c: Case, z: Optional[dict] = None):
        self.c, self.x = c, Look(c)
        self.z = signs(c) if z is None else z
        self.kd, self.kb, self.H, self.kind = self.x.kd, self.x.kb or {}, self.x.sane, c.kind
        self.flood = self.x.flood or ("sdf" if c.dam.get("breach") else "")
        self.own = c.dam.get("set") or {}
        self.breaks = self("breach.wanted") == 1
        self.map = _map_miles(c)

    def __call__(self, name: str) -> float:
        return self.z.get(name, NAN)

    def known(self, key: str) -> float:
        return num(self.kd.get(key))

    def at(self, i: int, all: bool = False) -> str:
        """A place down the valley, as the user finds it in HEC-RAS. all: i counts every cross section of a 1D model, not only those that were measured."""
        s, rs = (self.c.along["path_s"], self.c.mesh.get("path_rs")) if all else (self.c.s, self.c.mesh.get("stations"))
        mile = f"{self.mile(s[i]):.2f} miles below the dam"
        return f"{mile} (river station {rs[i]})" if self.kind == "1d" and rs else mile

    def place(self, i: int, says: str = "", all: bool = False) -> Place:
        s, path, xy = float((self.c.along["path_s"] if all else self.c.s)[i]), self.c.mesh.get("path"), (None, None)
        if path and len(path) > 1:
            xy = tuple(float(np.interp(s, self.c.mesh["path_at"], np.array(path, float)[:, k])) for k in (0, 1))
        return Place(says or self.at(i, all), round(self.mile(s), 3), *xy)

    def mile(self, s: float) -> float:
        """Miles below the dam at so many feet along the model's own path. In OpenEAP's models they count along the stream map, like those on its maps and lists: a flood cuts the stream's loops short."""
        return float(np.interp(s, *self.map)) if self.map else float(s) / MILE

    def say(self, id: str, severity: str, says: str, confidence: float = 0.8, on: tuple[str, ...] = (), places=(), evidence=(), **numbers: Any) -> Finding:
        return Finding(id, severity, says, list(evidence), list(places), confidence, "rule", run=self.x.flood or "", signs=[k for k in on if math.isfinite(self(k))],
                       numbers={k: v for k, v in numbers.items() if v is not None and v == v})


def _map_miles(c: Case) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Feet along the model's own path and the miles along the stream map there. None where that map is not known, as in a model that somebody else made."""
    import shapely

    river, path = (np.array(x or (), float) for x in (((c.known or {}).get("reach") or {}).get("river"), c.mesh.get("path")))
    if len(river) < 2 or len(path) < 2:
        return None
    s = np.unique(np.r_[c.mesh["path_at"], np.arange(0.0, c.mesh["path_at"][-1], 200.0)])
    at = shapely.points(np.column_stack([np.interp(s, c.mesh["path_at"], path[:, k]) for k in (0, 1)]))
    mile = np.interp(shapely.line_locate_point(shapely.linestrings(river[:, :2]), at), np.r_[0.0, np.cumsum(np.hypot(*np.diff(river[:, :2], axis=0).T))], river[:, 2])
    return s, (np.maximum.accumulate(mile) + np.minimum.accumulate(mile[::-1])[::-1]) / 2  # beside a loop the nearest place on the stream can lie further down or back


def rule(f: Callable[[Exam], Iterator[Finding]]):
    RULES.append(f)
    return f


def examine(c: Case, z: Optional[dict] = None) -> list[Finding]:
    """Everything the rules have to say about one finished run, the worst first."""
    e = Exam(c, z)
    found: list[Finding] = []
    for f in RULES:
        try:
            found += list(f(e))
        except (KeyError, IndexError, ValueError, TypeError, ZeroDivisionError, OverflowError) as err:
            c.gaps.append(f"check {f.__name__}: {type(err).__name__}: {err}")
    return in_order(settle(found))


# one mistake often sets off several rules: the first one named explains the others, which then stay as its evidence
EXPLAINS = {
    "old_results": {"breach_uneven", "breach_never", "breach_early", "breach_no_effect", "side_double", "side_missing", "inflow_units", "inflow_routed", "inflow_other", "inflow_interval", "start_jump"},
    "floodway": {"sections_narrow", "mesh_narrow"},
    "terrain_metres": {"datum_shift", "outlet_steep", "outlet_flat", "peak_out_of_range", "breach_shallow", "cells_coarse", "sections_sparse", "mesh_narrow", "sections_narrow", "wave_speed", "terrain_holes", "pool_high",
                       "pool_low", "crest_low", "fast_flow_1d", "step_long", "volume_error", "oscillation", "wide_plain_1d"},
    "datum_shift": {"crest_low", "pool_low", "pool_high", "storage_datum", "storage_units", "storage_off", "breach_shallow", "spillway_missing", "peak_out_of_range"},
    "storage_units": {"storage_off", "storage_datum", "peak_out_of_range", "breach_width", "breach_narrow", "breach_wide", "breach_fast", "breach_slow"},
    "storage_datum": {"storage_off", "peak_out_of_range"},
    "storage_lidar": {"storage_off", "storage_datum", "storage_units", "peak_out_of_range", "breach_wide", "breach_slow", "cells_coarse", "wide_plain_1d"},
    "inflow_units": {"side_double", "side_missing", "peak_out_of_range", "river_governs"},
    "inflow_interval": {"peak_out_of_range", "run_short", "breach_early", "side_missing"},
    "breach_never": {"peak_out_of_range", "run_short", "cells_coarse", "pilot_high", "river_governs", "wide_plain_1d"},
    "n_slip": {"n_low", "n_high", "wave_speed", "outlet_steep", "outlet_flat", "step_long"},
    "step_long": {"oscillation", "volume_error", "flow_jump_1d", "not_converged"},
    "steep_1d": {"oscillation", "flow_jump_1d", "fast_flow_1d", "not_converged"},
    "dam_flow_apart": {"oscillation", "flow_jump_1d", "not_converged"},
    "double_count": {"breach_uneven", "flow_flips"},
    "breach_uneven": {"flow_flips"},
    "courant_pair": {"breach_uneven"},
    "tolerance_loose": {"not_converged", "volume_error"},
    "reservoir_tolerance": {"volume_error"},
    "breach_shallow": {"peak_out_of_range"},
    "breach_coef": {"peak_out_of_range"},
    "pool_low": {"peak_out_of_range"},
    "no_outlet": {"outlet_flat", "outlet_steep"},
    "output_coarse": {"flood_stopped", "flow_flips", "breach_early", "pilot_high", "peak_out_of_range", "step_long", "volume_error", "oscillation"},
    "breach_fast": {"output_coarse", "step_long", "peak_out_of_range"},
    "terrain_holes": {"oscillation", "volume_error", "flow_jump_1d", "not_converged"},
    "breach_slow": {"peak_out_of_range"},
    "breach_in_ground": {"peak_out_of_range", "breach_shallow", "breach_uneven", "ground_high", "flow_flips", "volume_error", "oscillation", "wave_speed"},
    "section_spike": {"oscillation", "volume_error", "volume_account", "flow_jump_1d", "fast_flow_1d", "not_converged", "steep_1d", "wave_speed", "wide_plain_1d", "sections_sparse", "terrain_holes"},
    "breach_narrow": {"peak_out_of_range"},
    "breach_no_bottom": {"oscillation", "flow_jump_1d", "breach_fast"},
    "road_table_short": {"oscillation", "volume_error", "flow_jump_1d", "not_converged"},
    "road_table_step": {"flow_jump_1d", "wide_plain_1d"},
}


def settle(found: list[Finding]) -> list[Finding]:
    """One finding for each problem; keep the causes, and turn what follows from them into their evidence."""
    ids: dict[str, Finding] = {}
    for f in in_order(found):
        if f.id in ids:
            ids[f.id].evidence.append(f.says)
        else:
            ids[f.id] = f
    out, gone = [], set()
    for f in ids.values():
        cause = next((ids[a] for a, b in EXPLAINS.items() if a in ids and a not in gone and f.id in b and a != f.id and ids[a].confidence >= f.confidence - 0.3), None)
        if cause is None:
            out.append(f)
        else:
            cause.evidence.append(f.says)
            gone.add(f.id)
    return out


@rule
def newer_model(e: Exam):
    """The model was changed after the run."""
    other, saved = e.c.plan.get("changed") or [], e.c.plan.get("geometry_saved")
    if other:
        yield e.say("old_results", "wrong", f"These results are older than the model beside them. Changed since: {'; '.join(other[:4])}{'; and more' if len(other) > 4 else ''}{'; and the geometry' if saved else ''}. "
                    "Run the plan again before you use them.", 0.97)
    elif saved:
        yield e.say("old_results", "check", f"The geometry was saved again on {saved}, after this run. If anything but its name was changed in it, these results belong to the model as it was before.", 0.8)


# ------------------------------------------------------------------ the breach


@rule
def floodway(e: Exam):
    n, base = num(e.c.plan.get("closed")), e.c.plan.get("base_plan")
    if n > 0 or base:
        yield e.say("floodway", "wrong", f"This plan closes part of the valley{f' at {n:.0f} cross sections' if n > 0 else ''}, the way it is done to find a floodway. The flood has less room in it than it really has: the water stands too high between "
                    f"the two lines, and the ground beyond them stays dry.{f' The same flood in the whole valley is in the plan {base}.' if base else ''}", 0.95, (), has=n)


@rule
def rest_of_the_model(e: Exam):
    m = e.c.mesh
    left = m.get("left_out") or {}
    reaches, areas = left.get("reaches") or [], left.get("areas") or []
    if reaches or areas:
        way = f"through the 2D area {m['area']}" if e.kind == "2d" else f"down the river reach {m.get('reach')}"
        rest = [f"the {one if len(names) == 1 else many} {_row(names)}" for names, one, many in ((reaches, "river reach", "river reaches"), (areas, "2D area", "2D areas")) if names]
        yield e.say("part_unseen", "note", f"The checks followed the flood {way}. They did not look at {' or '.join(rest)}, which {'is' if len(reaches) + len(areas) == 1 else 'are'} in this run too.", 1.0)


@rule
def breach_never(e: Exam):
    if not e.breaks or e("breach.happened") != 0:
        return
    top, at = float(e.x.pool.max()) if len(e.x.pool) else NAN, num(e.own.get("trigger_ft"))
    why = f" The breach waits for the pool to reach {ft(at)}, and the pool never gets above {ft(top)}." if at > top else " No breach opens in the results."
    yield e.say("breach_never", "wrong", f"This run should show the {FLOOD.get(e.flood, 'dam failing')}, but the dam stands to the end.{why}", 0.98, ("breach.happened", "breach.trigger_vs_pool"), has=at, expected=top)


@rule
def breach_early(e: Exam):
    p, want = e.x.pool_at_breach, num(e.kb.get("pool_ft"))
    if e.flood != "sdf" or not e("breach.start_gap") < -0.04 or want - p < 1:
        return
    soon = e("breach.hours_before_peak_pool")
    yield e.say("breach_early", "wrong" if e("breach.start_gap") < -0.08 else "check", f"The dam breaks while the flood is still coming in: at a pool of {ft(p)}, {ft(want - p)} below the highest pool of the design flood"
                f"{f' and {hrs(soon)} before it' if soon > 0.1 else ''}. The water that should add to the failure passes afterwards.", 0.9, ("breach.start_gap", "breach.hours_before_peak_pool"), has=p, expected=want)


@rule
def breach_size(e: Exam):
    if not e.x.broke or not e.breaks:
        return
    d = e.c.dam
    top = e.x.crest if math.isfinite(e.x.crest) else e.x.pool_at_breach
    depth = top - num(d.get("bottom_ft"))
    w, z = num(d.get("bottom_width_ft")), middle([num(d.get("left_slope")), num(d.get("right_slope"))])
    if w < -0.05:
        yield e.say("breach_negative", "wrong", f"The breach has a bottom width of {w:.1f} ft, less than nothing. HEC-RAS takes it without a word and works out a flow that no real breach has.", 0.99, ("breach.width_heights",), has=w, expected=0.0,
                    evidence=["The side slopes alone take up more than the average width the formula gave. That happens with a small reservoir behind a high dam."])
        return
    has = w + (z * depth if z * depth == z * depth else 0.0)
    hole = e("breach.hole")
    if hole < 0.25:
        falls = e.x.t[(e.x.t >= e.x.t_breach) & (e.x.q > e.x.base + 0.05 * e.x.peak)]
        yield e.say("breach_no_bottom", "wrong" if hole < 0.1 else "check", f"The dam fails by piping, and the breach is {ft(w)} wide at its bottom, but {ft(has)} on average. As long as the hole has a roof, HEC-RAS lets water through "
                    f"only over the bottom width. So {'nothing' if hole < 0.02 else 'hardly anything'} runs out at first{f', for {hrs(float(falls[0]) - e.x.t_breach)},' if len(falls) and falls[0] > e.x.t_breach else ''} and then the "
                    "whole flood comes at once, when the roof falls in.", 0.9, ("breach.hole",), has=w, expected=0.5 * has,
                    evidence=["Found by experiment with HEC-RAS 6.6: the flow through the hole is that of a rectangle of the bottom width. At a dam in Ohio the jump made the 1D model unstable."])
    given = math.isfinite(e("breach.width_ratio"))
    r = e("breach.width_ratio") if given else e("breach.width_vs_froehlich")
    near, far = (0.4, 0.7) if given else (0.8, 1.2)
    if abs(r) > near:
        want = has * math.exp(-r)
        other = e("breach.width_vs_froehlich")
        rng = e("breach.width_heights")
        yield e.say("breach_wide" if r > 0 else "breach_narrow", "wrong" if abs(r) > far else "check",
                    f"The breach is {ft(has)} wide on average ({ft(w)} at the bottom), {times(r)} the {ft(want)} that {'the formula behind this project gives' if given else 'Froehlich (2008) gives for this much water'}. "
                    f"{'A wider breach lets the reservoir out faster, so the flood comes out too high.' if r > 0 else 'A narrow breach holds the water back, so the flood comes out too low.'}",
                    0.85 if abs(r) > far else 0.65, ("breach.width_ratio", "breach.width_vs_froehlich", "breach.width_heights"), has=has, expected=want,
                    evidence=[f"On average it is {rng:.1f} times as wide as the dam is high. HEC's table of agency guidance goes from 0.5 to 5 times for earth and rockfill dams."] if rng == rng and not 0.5 <= rng <= 5 else
                    ([f"Froehlich (2008) for this model's own reservoir gives {times(-other)} this width."] if given and abs(other) > 0.6 else []))
    formed = num(e.own.get("hours") if e.own.get("hours") else d.get("formed_hr"))
    given = math.isfinite(e("breach.hours_ratio"))
    r = e("breach.hours_ratio") if given else e("breach.time_vs_froehlich")
    near, far = (0.6, 0.95) if given else (1.0, 1.5)
    if r != r and formed < 0.1:  # the reservoir's volume is not known: cross sections run through it
        yield e.say("breach_fast", "check", f"The breach takes {hrs(formed)} to form. HEC's table of agency guidance gives 0.1 to 4 hours for earth and rockfill dams and 0.1 to 0.5 hours for concrete gravity dams. Only a concrete arch dam "
                    "goes faster. A sudden breach makes the flood too high right below the dam.", 0.65, ("breach.feet_per_hour",), has=formed, expected=0.1)
    if abs(r) > near:
        want = num(e.kb.get("hours")) if given else formed * math.exp(-r)
        fast = depth / max(formed, 1e-3)
        hw = 0.3048 * (e.x.pool_at_breach - num(d.get("bottom_ft")))
        other = not given and r < 0 and abs(formed / (0.02 * hw + 0.25) - 1) < 0.15  # a model from elsewhere may well use the second formula that HEC names
        yield e.say("breach_formula" if other else "breach_slow" if r > 0 else "breach_fast", "note" if other else "wrong" if abs(r) > far else "check",
                    f"The breach takes {hrs(formed)} to form; {'the formula behind this project gives' if given else 'Froehlich (2008) gives'} {hrs(want)}. "
                    + ("It is the time by Von Thun and Gillette (1990) for a dam that resists erosion. HEC advises to run a model with the breach of several formulas and to compare the floods."
                       if other else "A slow breach lets the reservoir drain while it opens, so the flood comes out too low and too late." if r > 0 else
                       "A sudden breach makes the flood too high right below the dam."),
                    0.85 if abs(r) > far else 0.65, ("breach.hours_ratio", "breach.time_vs_froehlich", "breach.feet_per_hour"), has=formed, expected=want,
                    evidence=[f"It cuts down {fast:,.0f} ft per hour. Embankment dams that failed seldom eroded faster than about 300 ft per hour."] if fast > 400 else
                    ([f"HEC's table of agency guidance gives 0.1 to 4 hours for earth and rockfill dams; this is {formed:.1f} hours."] if formed > 4 else []))
    share = e("breach.depth_share")
    bed = next((z for z in (e.known("bottom_ft"), e.known("bed_ft"), e.x.bed) if math.isfinite(z)), NAN)
    up = num(d.get("bottom_ft")) - bed
    if share < 0.8 and up > 2 and not num(d.get("bottom_ft")) < foot_of(e) + 0.5:  # down on the ground there it can't go any further: ground_high
        yield e.say("breach_shallow", "wrong" if share < 0.7 else "check", f"The breach stops at {ft(num(d.get('bottom_ft')))}, {ft(up)} above the streambed. The water below that level stays in the reservoir, so the flood comes out too small.",
                    0.85, ("breach.depth_share", "breach.bottom_vs_bed"), has=num(d.get("bottom_ft")), expected=bed)
    up = e("breach.in_ground") * e.H
    if up > max(1.5, 0.05 * e.H):
        ground, least, off = (num(d.get(k)) for k in ("breach_ground_ft", "least_ground_ft", "least_ground_at_ft"))
        off -= num(d.get("breach_center_ft"))
        lower = ground - least > 0.5 * up and abs(off) > 100
        yield e.say("breach_in_ground", "wrong" if up > 0.12 * e.H else "check", f"The breach goes down to {ft(ground - up)}, but the ground of the cells that it opens onto lies at {ft(ground)}, {ft(up)} higher. HEC-RAS lets no water "
                    f"out below that ground, and says nothing about it, so the flood comes out too small.{f' The lowest ground beside the dam, {ft(least)}, lies {abs(off):,.0f} ft along the dam from the middle of the breach: it may stand at the wrong place.' if lower else ''}",
                    0.9, ("breach.in_ground", "breach.bottom_vs_bed"), has=ground, expected=ground - up)
    k = e("breach.coef") / (0.5521 if e.c.plan.get("si") else 1.0)
    if k < 2.35 or k > 3.4:
        yield e.say("breach_coef", "wrong" if k < 2.0 or k > 3.7 else "check", f"The breach has a weir coefficient of {e('breach.coef'):.2f}. HEC's range is 2.6 to 3.3 for an earthen dam (US units). "
                    f"The flow through the breach goes up and down with it one for one.", 0.95, ("breach.coef", "breach.coef_seen"), has=e("breach.coef"), expected=2.6)


@rule
def breach_growth(e: Exam):
    gap, jump, back = e("breach.growth_gap"), e("breach.growth_jump"), e("dam.backwards")
    off = max(abs(gap), jump) if gap == gap else NAN
    if off > 0.05:
        x, formed = e.x, num(e.own.get("hours") if e.own.get("hours") else e.c.dam.get("formed_hr"))
        i = pace(x, e.c)[2]
        yield e.say("breach_uneven", "wrong" if off > 0.12 else "check", f"The breach does not open the way the plan says. It falls {'behind' if gap < 0 else 'ahead'} by up to {percent(abs(gap))} of its width"
                    + (f" and then grows by {ft(float(np.diff(e.c.series['breach_width'])[i]))} at once, {hrs(x.t[i + 1] - x.t_breach)} after it began" if jump > 0.05 else "") + ". The peak right below the dam then comes from "
                    "how HEC-RAS computes, not from the dam.", 0.85, ("breach.growth_gap", "breach.growth_jump", "dam.backwards"), has=jump, expected=0.0,
                    evidence=[f"Right after it, up to {cfs(back * x.peak)} run back into the reservoir."] if back > 0.05 else ([f"The plan gives it {hrs(formed)} to form."] if formed == formed else []))
    flips = e("dam.flips")
    if flips > 0.1:  # up to 0.09 in 54 sound runs, where the flood stands behind a blocked road and the flow through the breach stops within a minute
        yield e.say("flow_flips", "wrong" if flips > 0.3 else "check", f"The flow that HEC-RAS wrote at the dam is not what the reservoir lost. Over five outputs in a row they are up to {percent(flips)} of the peak apart. "
                    "HEC-RAS works this flow out from the water levels of the step before, and it can jump up and down from one step to the next. The valley gets the average, so the depths there hold, "
                    "but the hydrograph at the dam does not.", 0.8, ("dam.flips", "dam.backwards"), has=flips, expected=0.0)
    if back > 0.1 and not off > 0.05:
        yield e.say("flow_backwards", "check", f"Up to {cfs(back * e.x.peak)} run through the dam backwards, into the reservoir. After a dam fails its water runs out until both sides stand level.", 0.7, ("dam.backwards",), has=back)


# ------------------------------------------------------------------ the reservoir


@rule
def pool_at_start(e: Exam):
    if not len(e.x.pool):
        return
    p, sunny = float(e.x.pool[0]), e.flood == "sunny_day"
    r, want = (e("pool.start_gap"), e.known("pool_ft")) if sunny else (e("pool.start_vs_hms"), NAN)
    if not sunny and e.x.storm:
        want = float(np.interp(e.x.storm["start_hr"], e.x.storm["t"], e.x.storm["pool"]))
    d = p - want
    if abs(r) < 0.06 or not abs(d) > 0.7:
        return
    v, w = e.x.volume(p), e.x.volume(want)
    of = "the normal pool" if sunny else "the pool HEC-HMS has at that hour"
    yield e.say("pool_low" if d < 0 else "pool_high", "wrong" if abs(r) > 0.15 else "check", f"The run starts with the reservoir at {ft(p)}, {ft(abs(d))} {'below' if d < 0 else 'above'} {of} ({ft(want)})."
                + (f" The reservoir then holds {acft(v)} instead of {acft(w)}." if v == v and w == w else ""), 0.8, ("pool.start_gap", "pool.start_vs_hms"), has=p, expected=want)


@rule
def storage(e: Exam):
    v = e.x.curve
    if v is None or len(v) < 2:
        return
    a, b, k = e("storage.at_pool"), e("storage.at_crest"), e("storage.vs_known")
    both = [q for q in (a, b, k) if math.isfinite(q)]
    if both:
        r = float(np.median(both))
        if max(abs(q) for q in both) > 0.18:
            unit = min(VOLUMES, key=lambda u: abs(r - math.log(u)))
            same = max(both) - min(both) < 0.12
            shift = _shift(e)
            crest = e.known("crest_ft")
            where, want = (("normal pool", e.known("normal_acft")) if math.isfinite(a) else ("the crest", e.known("max_acft")))
            level = e.known("pool_ft") if math.isfinite(a) else crest
            has = curve_at(v, level)
            whose = "the dam's record says" if want == want else "the project's curve gives"
            says = f"At {where} ({ft(level)}) the model's reservoir holds {acft(has)}; {whose} {acft(want if want == want else curve_at(e.x.known_curve, level))}."
            floor = e("storage.floor_gap")
            if floor > 0.4 and (a if math.isfinite(a) else r) < -0.9:
                start = float(v[np.flatnonzero(v[:, 1] > 0.002 * v[-1][1])[0]][0])
                yield e.say("storage_lidar", "wrong", f"{says} The curve starts at {ft(start)}, {ft(floor * e.H)} above the streambed. It looks made from lidar, which sees the water's surface and not the reservoir's floor: the water that lay there on the "
                            "day of the flight is missing.", 0.92, ("storage.floor_gap", "storage.at_pool", "storage.at_crest"), has=has, expected=want, starts=start)
            elif same and abs(r - math.log(unit)) < 0.06:
                yield e.say("storage_units", "wrong", f"{says} That is {times(r)} the record, the factor between acre-feet and {VOLUMES[unit]}." if "decimal" not in VOLUMES[unit] and "second" not in VOLUMES[unit] else
                            f"{says} That is {times(r)} the record, which looks like {VOLUMES[unit]}.", 0.9, ("storage.at_pool", "storage.at_crest", "storage.vs_known"), has=has, expected=want, factor=unit)
            elif shift is not None:
                yield e.say("storage_datum", "wrong" if abs(shift) > 0.1 * e.H else "check", f"{says} The curve fits the record when it is moved {ft(abs(shift))} {'down' if shift > 0 else 'up'}, so it seems to be on another "
                            "vertical datum than the dam.", 0.8, ("storage.at_pool", "storage.at_crest", "storage.vs_known"), shift=shift, has=has, expected=want)
            elif abs(r) > 0.25:
                yield e.say("storage_off", "wrong" if abs(r) > 0.7 else "check", f"{says} The breach flood grows and shrinks with that volume.", 0.7, ("storage.at_pool", "storage.at_crest", "storage.vs_known"), has=has, expected=want)
    over, top = e("storage.pool_over_top"), float(v[-1][0])
    if over > 0.005:
        yield e.say("storage_capped", "wrong" if over > 0.03 else "check", f"The reservoir rises {ft(over * e.H)} above the last point of its storage curve ({ft(top)}). Beyond that point HEC-RAS only guesses how much water there is.", 0.95,
                    ("storage.pool_over_top", "storage.top_gap"), has=top, expected=float(e.x.pool.max()))
    elif e("storage.top_gap") < -0.06:
        yield e.say("storage_capped", "check", f"The storage curve ends at {ft(top)}, {ft(-e('storage.top_gap') * e.H)} below the top of the dam. This flood stays under it, a larger one would not.", 0.8, ("storage.top_gap",), has=top,
                    expected=e.x.crest)


def _shift(e: Exam) -> Optional[float]:
    """Feet that the model's storage curve lies above the known one, when a shift alone explains the difference."""
    v, k = e.x.curve, e.x.known_curve
    if v is None or len(v) < 2:
        return None
    if k is not None and len(k) > 3:
        q = np.linspace(max(0.15 * k[-1][1], k[1][1]), 0.95 * min(k[-1][1], v[-1][1]), 9)
        a, b = (np.interp(q, c[:, 1], c[:, 0]) for c in (v, k))
    elif math.isfinite(e.known("normal_acft")) and math.isfinite(e.known("max_acft")) and e.known("max_acft") > 1.15 * e.known("normal_acft"):
        a = np.interp([e.known("normal_acft"), e.known("max_acft")], v[:, 1], v[:, 0])
        b = np.array([e.known("pool_ft"), e.known("crest_ft")])
    else:
        return None
    d = a - b
    m = float(np.median(d))
    return m if math.isfinite(m) and abs(m) > max(0.04 * e.H, 0.5) and float(np.ptp(d)) < 0.25 * abs(m) + 0.01 * e.H else None


# ------------------------------------------------------------------ elevations: the dam against its papers and against the ground


@rule
def elevations(e: Exam):
    bed, crest, H = e.known("bed_ft"), e.known("crest_ft"), e.H
    r = e.x.bed / bed if bed > 100 else (e.x.bed / (e.x.crest - e.x.sane) if not math.isfinite(bed) and e.x.crest > 200 else NAN)
    if 0.285 < r < 0.325 or 3.1 < r < 3.45:
        yield e.say("terrain_metres", "wrong", f"The ground below the dam lies at {ft(e.x.bed)} in the model, where the streambed is at {ft(bed if bed == bed else e.x.crest - e.x.sane)}: {r:.3f} times, the factor between feet and meters.", 0.97,
                    ("dam.bed_gap", "dam.height_own", "ground.slope_vs_lidar"), has=e.x.bed, expected=bed, factor=r)
        return
    c, p, b = e("dam.crest_gap"), e("pool.start_gap") if e.flood == "sunny_day" else e("pool.start_vs_hms"), e("dam.bed_gap")
    shift = _shift(e)
    with_crest = lambda v: abs(v) > 0.03 and abs(c - v) < 0.25 * abs(c)  # noqa: E731 - False where v is unknown
    if abs(c) > 0.03 and abs(c * H) > 0.5 and (with_crest(p) or shift is not None and with_crest(shift / H)):
        what, way, on = "the pool" if with_crest(p) else "the reservoir's storage curve", f"{ft(abs(c) * H)} {'higher' if c > 0 else 'lower'}", ("dam.crest_gap", "pool.start_gap", "pool.start_vs_hms", "dam.bed_gap")
        if with_crest(b):
            yield e.say("datum_shift", "note", f"The dam, {what} and the ground all lie {way} in the model than in the project. The model is on another vertical datum than the project, and the flood is right all the same. "
                        "Take that difference into account before you compare water levels.", 0.85, on, shift=c * H)
        else:
            yield e.say("datum_shift", "wrong" if abs(c) > 0.08 else "check", f"The top of the dam and {what} are both {way} in the model than in the project, by the same amount, while the ground is not. "
                        "The dam seems to be on another vertical datum than the terrain.", 0.9, on, shift=c * H)
    elif c < -0.035 and c * H < -0.5:
        yield e.say("crest_low", "wrong" if c < -0.1 else "check", f"The top of the dam is at {ft(e.x.crest)} in the model, {ft(-c * H)} lower than the crest in the project ({ft(crest)}). Water goes over the dam too early, and the breach starts from "
                    "too low a pool.", 0.85, ("dam.crest_gap", "dam.lowest_below"), has=e.x.crest, expected=crest)
    elif c > 0.05 and c * H > 1:
        yield e.say("crest_high", "check", f"The top of the dam is at {ft(e.x.crest)} in the model, {ft(c * H)} higher than the crest in the project ({ft(crest)}). The pool can rise too high before water goes over.", 0.75, ("dam.crest_gap",),
                    has=e.x.crest, expected=crest)
    # the first cells reach some hundred feet down the valley from the foot of the dam, which lies up to 3.5 times its height from the crest. And where the lidar itself shows that foot lower than
    # the record, the dam is higher than on paper, which is asked before the model is made, and nothing is wrong with the terrain
    foot = e.known("foot_ft")
    base, called = (foot, "the ground the lidar shows at the dam's foot") if foot < bed else (bed, "the streambed in the project")
    deep = base - e.x.bed
    if deep > 0.2 * H and deep > 3 + (600 + 3.5 * H) * e.x.steep:
        yield e.say("ground_low", "check", f"Right below the dam the ground in the model is {ft(deep)} lower than {called} ({ft(base)}). Either the terrain and the dam are on different datums, or there is a pit in the terrain, or the dam is higher than its record says.",
                    0.6, ("dam.bed_gap",), has=e.x.bed, expected=base)

    up = (foot_of(e) - bed) / H
    if up > 0.3 and up * H > 6 and not math.isfinite(e.known("bottom_ft")):
        yield e.say("ground_high", "check", f"On paper the dam is {ft(H)} high. The lidar shows its top only {ft(H - up * H)} above the ground or the water at its foot. HEC-RAS can't open a breach below that ground"
                    f"{', so OpenEAP cuts a channel into it' if e.x.bed < foot_of(e) - 2 else ''}, while the size and the time of the breach are worked out for {ft(H)}.", 0.6, ("dam.foot_gap", "dam.bed_gap"),
                    has=foot_of(e), expected=bed, height=H, above=H - up * H)


def foot_of(e: Exam) -> float:
    """The ground at the foot of the dam: the lidar's where it is known, for the 1D model cuts a channel into it, else the model's own."""
    return e.known("foot_ft") if math.isfinite(e.known("foot_ft")) else e.x.bed


@rule
def spillway(e: Exam):
    d = e.c.dam
    if d.get("gates") or d.get("culverts"):
        return
    gap, want = e("dam.lowest_gap"), e.known("spillway_ft")
    if gap > 0.06 and gap * e.H > 1 and e("dam.lowest_below") < 0.5 * (e.x.crest - want) / e.H and not e("dam.crest_gap") > 0.04:
        yield e.say("spillway_missing", "wrong" if e.flood != "sunny_day" else "check", f"The dam has no spillway in the model: its spillway crest is at {ft(want)}, but the lowest point of the dam's profile is {ft(e.x.crest_low)}. The design flood "
                    "then has to go over the top.", 0.85, ("dam.lowest_gap", "dam.lowest_below", "pool.peak_vs_hms"), has=e.x.crest_low, expected=want)
    k = e("dam.coef") / (0.5521 if e.c.plan.get("si") else 1.0)
    if (k < 2.2 or k > 4.1) and e.flood != "sunny_day":
        yield e.say("dam_coef", "wrong" if k < 1.8 or k > 4.5 else "check", f"The dam and its spillway have a weir coefficient of {e('dam.coef'):.2f}. About 2.6 to 3.1 fits a broad crest, up to 4 an ogee spillway (US units).", 0.95, ("dam.coef", "pool.peak_vs_hms"),
                    has=e("dam.coef"), expected=2.6)


# ------------------------------------------------------------------ the storm


@rule
def flows_in(e: Exam):
    q, v = e("storm.peak_vs_hms"), e("storm.volume_vs_hms")
    into = e.c.series.get("pool_in")
    out = float(max(e.x.storm["outflow"])) if e.x.storm else NAN
    if q < -0.07 and v > -0.35 and into is not None and abs(float(into.max()) - out) < 0.04 * out:
        yield e.say("inflow_routed", "wrong", f"The flood into the reservoir peaks at {cfs(float(into.max()))}, which is what HEC-HMS lets out of the dam. The flood that enters the reservoir peaks at {cfs(float(max(e.x.storm['inflow'])))}. The reservoir now "
                    "holds the same flood back twice.", 0.93, ("storm.peak_vs_hms", "storm.volume_vs_hms"), has=float(into.max()), expected=float(max(e.x.storm["inflow"])))
    elif abs(q) > 0.15 and into is not None:
        r = v if math.isfinite(v) else q
        want = float(max(e.x.storm["inflow"])) if e.x.storm else NAN
        unit = abs(abs(r) - CMS) < 0.2
        yield e.say("inflow_units" if unit else "inflow_other", "wrong" if abs(q) > 0.25 else "check", f"The flood into the reservoir peaks at {cfs(float(into.max()))} in HEC-RAS and at {cfs(want)} in HEC-HMS"
                    + (", the factor between cubic feet and cubic meters per second." if unit else f". HEC-RAS gets {times(r)} the water of the design flood."), 0.97 if unit else 0.85,
                    ("storm.peak_vs_hms", "storm.volume_vs_hms", "storm.creager"), has=float(into.max()), expected=want, factor=math.exp(r))
    elif abs(e("storm.pace_vs_hms")) > 0.2 and into is not None:
        k = math.exp(e("storm.pace_vs_hms"))
        yield e.say("inflow_interval", "wrong", f"The flood into the reservoir has the values that HEC-HMS gives, but it goes by {f'{k:.2g} times as slowly' if k > 1 else f'{1 / k:.2g} times as fast'}, so the reservoir gets {times(v)} the "
                    "water. The time between two values was entered wrong.", 0.95, ("storm.pace_vs_hms", "storm.volume_vs_hms"), has=k, expected=1.0)
    elif not math.isfinite(q) and e("storm.creager") > 130 and into is not None:
        yield e.say("inflow_units", "check", f"The flood into the reservoir peaks at {cfs(float(into.max()))} from {e.known('sqmi'):g} square miles. No flood on record in the United States is that large for its drainage area (Creager's C = "
                    f"{e('storm.creager'):.0f}; about 100 is the envelope).", 0.75, ("storm.creager", "storm.peak_per_sqmi"), has=float(into.max()))
    if e("storm.runoff_in") > 50:
        yield e.say("inflow_units", "check", f"{e('storm.runoff_in'):.0f} inches of runoff from the whole drainage area flow into the reservoir. No storm in the United States brings that much.", 0.8, ("storm.runoff_in",))
    s, hms = e("sides.volume_vs_hms"), math.isfinite(e("sides.volume_vs_hms"))
    s = s if hms else e("sides.volume_vs_area")
    whose = "HEC-HMS gives them" if hms else "their drainage areas would give in this storm"
    if s < (-0.3 if hms else -2.3):
        yield e.say("side_missing", "check", f"The side streams below the dam bring in only {percent(math.exp(s))} of the water {whose}. Without their floods the valley is too dry before the dam's flood comes.", 0.9 if hms else 0.6,
                    ("sides.volume_vs_hms", "sides.volume_vs_area", "sides.area_vs_dam"), factor=math.exp(s))
    elif s > (0.3 if hms else 1.8):
        yield e.say("side_double", "check", f"The side streams below the dam bring in {times(s)} the water {whose}. They may be counted twice.", 0.9 if hms else 0.55, ("sides.volume_vs_hms", "sides.volume_vs_area", "sides.area_vs_dam"), factor=math.exp(s))
    if e.kind == "1d" and e.breaks and e("flow.least_share") > 0.1:
        yield e.say("pilot_high", "wrong" if e("flow.least_share") > 0.2 else "check", f"The river runs with {cfs(float(e.x.peak * e('flow.least_share')))} all the time{' on top of what the storm brings' if e.x.storm else ''} to keep the model stable, {percent(e('flow.least_share'))} of the peak. HEC's rule is about 1%, and "
                    "never above 10%: it makes the flood too high and too early.", 0.85, ("flow.least_share", "flow.base_vs_mean"), has=float(e.x.peak * e("flow.least_share")), expected=0.01 * e.x.peak)


# ------------------------------------------------------------------ the ground, the mesh and the sections


@rule
def roughness(e: Exam):
    n, r = e("rough.n"), e("rough.vs_suggested")
    want = n * math.exp(-r) if r == r else NAN
    if n < 0.012 or n > 0.35 or 1.9 < abs(r) < 2.7:
        yield e.say("n_slip", "wrong", f"Manning's n is {n:.3g} for the flood as a whole{f', {times(r)} the {want:.3g} that the land cover gives' if want == want else ''}. That looks like a decimal point in the wrong place: valleys lie between about 0.03 and 0.15.", 0.95,
                    ("rough.n", "rough.vs_suggested", "rough.back_n"), has=n, expected=want if want == want else 0.06)
    elif abs(r) > 0.42:
        yield e.say("n_low" if r < 0 else "n_high", "wrong" if abs(r) > 0.8 or n < 0.02 else "check" if abs(r) > 0.65 else "note", f"Manning's n is {n:.3g} for the flood as a whole, {times(r)} the {want:.3g} that the land cover gives. "
                    f"{'The water then runs too fast and too shallow.' if r < 0 else 'The water then runs too slowly and too deep, and the arrival times come out too late.'}", 0.7 if abs(r) > 0.6 else 0.6,
                    ("rough.n", "rough.vs_suggested", "travel.vs_water"), has=n, expected=want)


@rule
def mesh(e: Exam):
    m = e.c.mesh
    if e.kind != "2d":
        return
    a, cell = e("cells.across"), num(m.get("cell_ft"))
    if a < 3.0:  # 2.3 and 2.8 cells across at two real dams: half of the way 1.4 and 2.0 ft too low, against 6.6 and 3.8
        yield e.say("cells_coarse", "wrong" if a < 1.5 else "check", f"The flood is only {a:.1f} cells wide over half of its way ({cell:,.0f} ft cells); HEC asks for five to seven. Water then jumps from cell to cell over ground it should run "
                    "around, and comes out too low: by 1 to 3 ft at two real dams where the same flood was run again with small cells.", 0.75,
                    ("cells.across", "cells.vs_suggested", "cells.vs_height"), has=cell, expected=max(cell * a / RS.ACROSS, 10.0))
    w, d = e("edge.wet_share"), num(m.get("edge_deepest_ft"))
    if w > 0.09 and d > 1.5:
        yield e.say("mesh_narrow", "wrong" if w > 0.16 and d > 3 else "check", f"Water stands against the edge of the 2D area along {percent(w)} of it, up to {ft(d)} deep. It would spread further than the model lets it.", 0.8, ("edge.wet_share", "edge.deepest"),
                    [Place(f"{ft(float(q[2]) if len(q) > 2 else d)} deep at the edge", x=float(q[0]), y=float(q[1])) for q in (m.get("edge_at") or [])[:5] if isinstance(q[0], (int, float))], has=d)


@rule
def cross_sections(e: Exam):
    m = e.c.mesh
    if e.kind != "1d":
        return
    w, d = e("edge.wet_share"), num(m.get("edge_deepest_ft"))
    if w > 0.08 and d > 0.5:
        at = m.get("edge_at") or []
        yield e.say("sections_narrow", "wrong" if w > 0.2 and d > 2 else "check", f"At {int(m.get('edge_wet') or 0)} of {int(m.get('edge_cells') or 0)} cross sections the water stands higher than the section's end, by up to {ft(d)}. HEC-RAS then puts a glass wall there, and "
                    f"the water comes out too deep. The worst: river station{'s' if len(at) > 1 else ''} {', '.join(str(q[0]) for q in at[:4])}.", 0.85, ("edge.wet_share", "edge.deepest"), has=d)
    r, odd = e("sections.length_vs_line"), m.get("length_odd")
    if abs(r) > 0.2:
        yield e.say("lengths_wrong", "wrong", f"The reach lengths between the cross sections are {times(r) if r > 0 else f'only {percent(math.exp(r))}'} as long as the river line between them. They add up to {num(m.get('path_ft')) / MILE:.2f} miles, "
                    f"and the line is {num(m.get('line_ft')) / MILE:.2f} miles long." + (" That is the factor between feet and meters." if abs(abs(r) - 1.188) < 0.08 else ""), 0.95, ("sections.length_vs_line",),
                    has=num(m.get("path_ft")), expected=num(m.get("path_ft")) / math.exp(r), factor=math.exp(r))
    elif odd:
        rs, has, real = odd
        yield e.say("lengths_wrong", "wrong" if has < real else "check", f"At river station {rs} the reach length to the next cross section is {has:,.0f} ft, "
                    + (f"but the straight way there is {real:,.0f} ft. No river is shorter than that." if has < real else f"but along the river line it is {real:,.0f} ft."), 0.9 if has < real else 0.7,
                    ("sections.length_odd",), has=has, expected=real, factor=has / real)
    scale = num(m.get("map_scale"))
    if scale > 0:
        about = float(f"{max(scale, 1 / scale):.2g}")
        yield e.say("no_map", "note", f"The model is drawn as a sketch and not on a map: the drawing is about {about:,.0f} times {'smaller' if scale < 1 else 'larger'} than the cross sections' own stations say. "
                    "HEC-RAS computes the same flood from it. But the flood can't be laid on a map, and the reach lengths can't be checked against the river.", 0.95, (), has=scale, expected=1.0)
    g, v = e("sections.gap_vs_samuels"), e("sections.vs_suggested")
    if (g > 1.0 or v > 0.9) and not abs(r) > 0.2:
        cell, seen = num(m.get("cell_ft")), ("sections.gap_vs_samuels", "sections.vs_suggested", "sections.gap_widths")
        if v < 0.4:  # as close as the largest flood asks for, and this one is smaller: its Samuels limit is short, but little comes of it
            yield e.say("sections_sparse", "note", f"The cross sections are {cell:,.0f} ft apart. That is close enough for the largest flood. For this smaller one HEC's rule (Samuels) names {cell * math.exp(-g):,.0f} ft. "
                        "It matters little: at two dams closer sections (once a half, once a third of the distance) changed the peak flows by 1 and 2% and the water level by less than 1.5 ft at 9 of 10 places.",
                        0.4, seen, has=cell, expected=cell * math.exp(-g))
        else:
            want = cell * math.exp(-max(g, v)) if g > 1.0 else cell * math.exp(-v)
            yield e.say("sections_sparse", "check", f"The cross sections are {cell:,.0f} ft apart. For this depth and slope HEC's rule (Samuels) asks for about {cell * math.exp(-g):,.0f} ft or less. A steep flood wave gets flattened between them.",
                        0.7, seen, has=cell, expected=want)
    c, river = e("sections.channel_share"), e("sections.river_share")
    if c > 0.6 and (e.x.sug or not river > 0.5):  # in a model that OpenEAP did not make: a river that fills more than half of it before the flood is that wide, and the flood stays in it
        yield e.say("banks_wide", "check" if c < 0.85 else "wrong", f"The bank stations take in {percent(min(c, 1.0))} of the flooded width"
                    + (f", and before the flood the river fills {percent(river) if river >= 0.01 else 'less than 1%'} of that" if river == river else "")
                    + ". So the whole valley floor counts as channel and gets the channel's n and velocity.", 0.85, ("sections.channel_share", "sections.river_share", "sections.n_contrast"), has=c)
    drop, wide = e("valley.drop_most"), e("valley.drop_widens")
    if drop > 0.4 and wide > 1.0:
        a = e.c.along
        q = np.maximum(a["q_peak"], 1.0)
        lost = np.where(e.x.calm[1:] & (q[:-1] > 0.05 * e.x.peak), 1 - q[1:] / q[:-1], 0.0)
        i = int(lost.argmax())
        yield e.say("wide_plain_1d", "check", f"Between {e.at(i)} and {e.at(i + 1)} the peak falls from {cfs(q[i])} to {cfs(q[i + 1])}, where the water gets {times(wide)} as wide ({a['width'][i]:,.0f} to {a['width'][i + 1]:,.0f} ft). A cross section has one water "
                    "level over its whole width, so 1D fills the plain at once and loses the flood. A 2D model lets it run out over the plain.", 0.8, ("valley.drop_most", "valley.drop_widens"), [e.place(i), e.place(i + 1)])
    a, w = e.c.along["q_peak"], e("start.wave")
    if w > 0.2:
        first = start_wave(e.x, e.c)
        later = np.abs(e.c.flow)[e.x.t - e.x.t[0] > 1 / 6].max(axis=0)
        share = first / np.maximum(later, 0.1 * e.x.peak)
        i = int(np.argmax(share >= 0.7 * share.max()))  # where it begins
        low = float(np.abs(e.c.flow)[e.x.t - e.x.t[0] <= 1 / 6, i].max() - first[i])
        yield e.say("start_jump", "wrong" if w > 0.5 else "check", f"At {e.at(i)} the river starts with {cfs(low + float(first[i]))} and falls to {cfs(low)} within the first hour, before the dam's flood gets there. HEC-RAS guessed "
                    "the water too high at the start, and that water runs down the valley as a flood of its own. Peaks and arrival times further down can be that wave's.", 0.9, ("start.wave",), [e.place(i)], has=low + float(first[i]), expected=low)
    river, comes, most = num(e.c.ends.get("starts_cfs")), num(e.c.ends.get("comes_in_cfs")), float(np.max(a))
    if max(river, comes) > 1.5 * min(river, comes) and abs(comes - river) > 0.1 * most:
        high, what = comes > 0.5 * most, "wave" if comes > river else "drop"
        after = f"Arrival times in the first hours can be that {what}'s." if high else f"The flood is much larger, so only the first hours show that {what}."
        yield e.say("start_step", "check" if high else "note", f"The river starts with {cfs(river)}, but {cfs(comes)} come in at its upper end from the first step on. So the run begins with a {what} of its own that runs down "
                    f"the valley. {after} HEC asks for the same flow in both places.", 0.85, (), has=river, expected=comes)
    s = e("valley.spike")
    if s > 1.3 and not w > 0.2:
        w = a[1:-1] / np.maximum(np.maximum(a[:-2], a[2:]), 1.0)
        i = int(np.where(e.x.calm[1:-1], w, 0.0).argmax()) + 1
        level, jump = e.c.level[:, i], int(e.c.flow[:, i].argmax())
        early = float(level.max() - level[jump])  # so much more water comes later: the map does not show the moment of the jump
        usual = np.abs(e.c.flow[:, i]) <= 1.1 * max(a[i - 1], a[i + 1])
        more = float(level.max() - level[usual].max()) if usual.any() else math.inf  # what the jump adds to the highest level
        if early > 0.5:
            told = f" The water rises another {ft(early)} there afterwards, so the highest levels do not come from it, and the flow further down does not either."
        else:
            told = f" It lifts the highest level there by {'less than 0.1 ft' if more < 0.1 else ft(more)} only, and the flood further down does not show it." if more < 0.5 else ""
        yield e.say("flow_jump_1d", "note" if told else "wrong" if s > 1.6 else "check",
                    f"At {e.at(i)} the peak flow is {cfs(a[i])}, {s:.1f} times that of the sections above and below it. Water does not do that: the solution swings there.{told}", 0.85, ("valley.spike",), [e.place(i)], has=s)
    if e("valley.steepest") > 0.1:  # the most that HEC's manual gives 1D
        _, up, down, fall = steepest(e.c.along)
        q = np.abs(e.c.flow)
        more = np.abs(np.diff(q, axis=0)).sum(axis=0) - 2 * q.max(axis=0) + q[0] + q[-1]
        worst = float(e.c.s[int(np.argmax(more))])  # where the flow swings most
        shaky = (s > 1.3 or e("shape.valley_quick") > SWINGS) and up - 500 <= worst <= down + MILE
        yield e.say("steep_1d", "check" if shaky else "note", f"Between {e.mile(up):.2f} and {e.mile(down):.2f} miles below the dam the stream falls {fall:,.0f} ft, {100 * fall / (down - up):.0f} ft in every 100. HEC gives 1 in 10 as the limit for 1D"
                    + (", and the flow does swing there" if shaky else "") + ". Its 2D solver handles such a reach, and the jump of the water at its foot, much more robustly.", 0.9 if shaky else 0.4, ("valley.steepest", "speed.froude_most"),
                    has=fall / (down - up), expected=0.1)
    if e("speed.froude_most") > 1.0:
        yield e.say("fast_flow_1d", "note", f"The water runs faster than a wave can travel at some sections (Froude number {e('speed.froude_most'):.1f}). 1D models get shaky there, and critical depth may stand in for the real level.", 0.6, ("speed.froude_most",))


@rule
def one_section(e: Exam):
    if e.kind != "1d":
        return
    off, i, road = odd_section(e.c)
    deep = 0.0
    if e.c.level.size and 0 < i < len(e.c.along["path_bed"]) - 1:  # a deep river has holes and bars of its own: 8 ft in 25 ft of water in HEC's examples of dams on the Mississippi
        bed = np.asarray(e.c.along.get("path_channel", e.c.along["path_bed"]), float)
        deep = float(np.interp(e.c.along["path_s"][i], e.c.s, e.c.level[0])) - max(bed[i - 1], bed[i + 1])
    if abs(off) > max(10.0 if road else 6.0, 0.06 * e.H, 0.5 * deep):  # in sound models of 42 real dams none stood out by more than 3 ft, and beside a road 5 ft, but for a mill yard over a creek
        deep = float(np.median(e.c.along["path_top"] - e.c.along["path_bed"]))
        yield e.say("section_spike", "wrong" if off > 0.5 * deep else "check", f"The bed of the cross section at {e.at(i, all=True)} lies {ft(abs(off))} {'higher' if off > 0 else 'lower'} than at both of its "
                    "neighbours. " + ("It stands across the river like a dam and holds the flood back." if off > 0 else "The river falls into that hole and has to climb out of it, which can upset the solution.")
                    + " A digit typed wrong does that, or a section surveyed on another datum"
                    + (", or a section where something covers the stream in the terrain: a farm road over a culvert, a footbridge, the yard of a mill." if off > 0 else "."), 0.85, ("ground.odd_section",), [e.place(i, all=True)], has=off)


@rule
def road_tables(e: Exam):
    for q in e.c.mesh.get("roads") or []:
        i = int(np.argmin(np.abs(e.c.s - q["s_ft"]))) if len(e.c.s) else 0
        at, most, flow = f"river station {q['rs']} ({e.mile(q['s_ft']):.2f} miles below the dam)", q["table_cfs"], q["flow_cfs"]
        if q["step"]:
            lo, hi, level, over = q["step"]
            small, past, above = hi < SMALL_FLOW * flow, table_passes(e.c, q), over_step(e.c, q)
            yield e.say("road_table_step", "note" if past else "wrong" if over > 2 else "check", f"HEC-RAS's table for the road at {at} holds the water above it at {level:.1f} ft for every flow from {cfs(lo)} to {cfs(hi)}, "
                        f"and {cfs(lo)} stands about {ft(over)} lower by the points around it. HEC-RAS solved one point too high and carried it on."
                        + (f" The flood there reaches {cfs(flow)}, so only the water that stands above the road before the flood comes is too high." if small else
                           (f" The flood there reaches {cfs(flow)}, where the table is right again," if flow > 1.1 * hi else
                            f" The highest water of this flood stands {ft(above)} above that, because the water below the road backs it up,")
                           + " and the water that is held back before that is less than 2% of the flood. Its highest level stays right." if past else ""), 0.9, ("roads.table_over",), [e.place(i)], has=level, expected=level - over)
        if flow > most > 0:
            yield e.say("road_table_short", "wrong", f"HEC-RAS's table for the road at {at} ends at {cfs(most)}, and {cfs(flow)} came to it. Past its end HEC-RAS guesses the water above the road, and the run often turns unstable there.", 0.9,
                        ("roads.table_room",), [e.place(i)], has=most, expected=flow)


@rule
def ground(e: Exam):
    m = e.c.mesh
    pit, spike = num(m.get("small_hollow_ft")), num(m.get("spike_ft"))
    if e.kind == "2d" and (pit > max(0.45 * e.H, 12) or spike > max(0.9 * e.H, 30)):
        deep = pit > max(0.45 * e.H, 12)
        yield e.say("terrain_holes", "check", (f"There is a hole {ft(pit)} deep and only a few cells wide in the valley floor" if deep else f"A few cells stand {ft(spike)} above the ground around them") + ". Real ground seldom looks like that: missing lidar data or a "
                    "bridge left in the terrain does.", 0.65, ("ground.small_hollow", "ground.spike", "ground.small_hollows"), has=pit if deep else spike)


# ------------------------------------------------------------------ the downstream end


@rule
def outlet(e: Exam):
    if e.kind == "2d" and e("outlet.ways_out") == 0 and not e.c.mesh.get("tied"):  # a plain behind a levee gives its water back to the river
        yield e.say("no_outlet", "wrong", "Nothing lets the water out at the downstream end of the 2D area. HEC-RAS says nothing about it; the flood piles up there as behind a dam.", 0.97, ("outlet.ways_out", "outlet.depth_vs_above"))
        return
    r, g = e("outlet.vs_valley"), e("outlet.vs_suggested")
    k = g if math.isfinite(g) else r
    if abs(r) > 1.7 and (not math.isfinite(g) or abs(g) > 1.2):
        s = math.exp(e("outlet.slope"))
        yield e.say("outlet_steep" if r > 0 else "outlet_flat", "check", f"The slope at the downstream end is {s:.2g}, {times(r)} the valley's own slope there ({s * math.exp(-r):.2g}). "
                    f"{'The water runs off too fast and too shallow' if r > 0 else 'The water backs up and gets too deep'} near the end of the model.", 0.8, ("outlet.vs_valley", "outlet.vs_suggested", "outlet.water_slope", "outlet.depth_vs_above"), has=s,
                    expected=s * math.exp(-k))
    if e("sides.peak_d") > 1.0 and e.breaks:
        q = float(e.x.side_peak[-1])
        i = int(np.flatnonzero(e.x.side_peak > e.x.peak)[0]) if (e.x.side_peak > e.x.peak).any() else len(e.c.s) - 1
        yield e.say("river_governs", "note", f"From {e.at(i)} on, the floods of the side streams ({cfs(q)}) are larger than the dam's ({cfs(e.x.peak)}). The water there is the river's own flood; compare the run with the dam holding to see what the failure adds.", 0.9,
                    ("sides.peak_d",), [e.place(i)])


# ------------------------------------------------------------------ how it was computed


@rule
def computation(e: Exam):
    p, c = e.c.plan, e("step.courant")
    step = num(p.get("step_s"))
    if e("plan.diffusion") == 1 and (e.breaks or e.flood == "sdf_no_breach"):
        yield e.say("diffusion", "check", "The run uses the diffusion wave equations. They leave out the momentum of the water, and HEC says a dam break always needs the full equations."
                    + ("" if e.breaks else " Here the dam holds, but this flood is held against the one where it fails, so both need the same equations."), 0.95, ("plan.diffusion",))
    most = 5.0 if e("plan.diffusion") == 1 else 2.0
    few = e("step.in_formation") < math.log(15)
    slow = e.kind == "1d" and not e.breaks and e("step.in_rise") >= math.log(20)  # HEC: on medium to large rivers a twentieth of the time of rise will do in 1D, whatever the Courant number
    rise = math.exp(e("step.in_rise")) if e.kind == "1d" and not e.breaks and not few else NAN
    if c > most and rise < 20:
        yield e.say("step_long", "wrong" if e.flood and c > 2 * most else "check", f"The computation interval of {every(step)} is long: at one place the flow rises to its peak within {'one step' if rise < 1.5 else f'{rise:.0f} steps'}, and HEC's practical rule for 1D is a twentieth of that "
                    "time. The wave comes out flatter and later than it is.", 0.75, ("step.in_rise", "step.courant"), has=step, expected=step * rise / 20)
    elif (c > most and not slow) or few:
        formed = num(e.own.get("hours") or e.c.dam.get("formed_hr"))
        yield e.say("step_long", "wrong" if c > 2 * most or e("step.in_formation") < math.log(6) else "check", f"The computation interval of {every(step)} is too long: " + (f"the water crosses {c:.1f} cells in one step (Courant number; HEC's limit is 1 to 3)." if c > most else
                    f"the breach opens within {formed * 3600 / step:.0f} steps, and HEC asks for at least 20 while the flood rises."), 0.8, ("step.courant", "step.in_formation"), has=step, expected=step * min(most / 2 / c if c > most else 1, formed * 180 / step if few else 1))
    if e("plan.tolerance") > 0.05 or (e.kind == "2d" and e("plan.max_iterations") < 6):
        tries = f" or after {e('plan.max_iterations'):.0f} tries" if e("plan.max_iterations") < 6 else ""
        yield e.say("tolerance_loose", "check", f"HEC-RAS may stop looking for the solution of a step while it is still {e('plan.tolerance'):g} ft off{tries}. Its defaults are 0.01 ft and 20 tries.", 0.85,
                    ("plan.tolerance", "plan.max_iterations"), has=e("plan.tolerance"), expected=0.01)
    v = e("water.error_pct")
    early = 100 * abs(e("water.made_early"))
    if v > 2.0:
        late = early < 1.0 and v < 5.0
        yield e.say("volume_error", "note" if late else "wrong" if v > 10 else "check", f"HEC-RAS lost or made {v:.1f}% of the water ({acft(abs(num(e.c.quality.get('volume_error_acft'))))}). "
                    + (f"It was {early:.1f}% when the flood had left the dam. The rest came later, while the last water ran out between two levels that are almost the same, and changes neither the peaks nor the depths."
                       if late else "In a good model it is well under 1%."), 0.7, ("water.error_pct", "water.made_early"), has=v)
    off, fall = num(e.c.plan.get("sa_tol_ft")), pool_fall(e.x, step)
    if e.kind == "2d" and off > 0.5 * fall and v > 1.0:
        yield e.say("reservoir_tolerance", "check" if v > 2.0 else "note", f"HEC-RAS may leave the reservoir's level {off:g} ft off at the end of a computation step, and the reservoir falls by only {fall:.3f} ft in one. So it goes on "
                    f"without having balanced the step, and the errors add up: the valley got {v:.1f}% more or less water than the reservoir lost ({acft(abs(num(e.c.quality.get('volume_error_acft'))))}).", 0.85,
                    ("water.error_pct",), has=off, expected=0.0001)
    said = num(e.c.quality.get("volume_error_hec_pct"))
    if said > 2.0 and v < 1.0:
        yield e.say("volume_account", "note", f"HEC-RAS reports a volume error of {said:.1f}%, but {'nothing' if v < 0.1 else f'only {v:.1f}%'} is missing in the cells its solver works with. Its account adds the river up from the "
                    "cross sections instead. This number is no reason to change the model.", 0.9, ("water.error_pct",), has=said, expected=v)
    if e("quality.level_error") > 0.5:
        yield e.say("not_converged", "wrong" if e("quality.level_error") > 5 else "check", f"In some step the water level was still {ft(e('quality.level_error'))} off when HEC-RAS went on to the next one.", 0.75, ("quality.level_error", "quality.at_most"),
                    [Place(f"{q['area']}, cell {q['cell']}" if q.get("area") else str(q["cell"]), x=(q.get("at") or [None])[0], y=(q.get("at") or [None, None])[1]) for q in (e.c.quality.get("cells") or [])[:3]], has=e("quality.level_error"))
    if e("breach.cut_off") == 1:
        t, own = float(e.c.t[-1]), e.own
        yield e.say("run_short", "wrong", f"The run stops after {hrs(t)}, while the breach is still opening: the plan gives it {hrs(own['hours'])}, and the run ends {hrs(t - e.x.t_breach)} after it began. "
                    "The peak at the dam and everything below it can come out too low.", 0.97, ("breach.cut_off", "run.hours"), has=t)
    elif e("run.peaks_at_end") > 0.05 or (e.breaks and e("run.last_share") > 0.95 and e("run.last_peak_when") > 0.85 and e("run.last_vs_dam") > math.log(0.05)):
        t = float(e.c.t[-1])
        yield e.say("run_short", "wrong", f"The run stops after {hrs(t)}, while the water is still {'rising' if e('run.peaks_at_end') > 0.05 else 'near its highest'} {e.at(e.x.last)}. The highest water further down never happens in the model.", 0.9,
                    ("run.peaks_at_end", "run.last_share", "run.last_peak_when", "run.reached"), [e.place(e.x.last)], has=t)
    elif e.flood != "sunny_day" and e("run.end_rising") > 0.01:
        yield e.say("run_short", "check", f"The run stops after {hrs(float(e.c.t[-1]))}, while the river at the lower end of the model is still rising: by {percent(e('run.end_rising'))} in the last tenth of the run. The dam's own flood is "
                    "through, but the storm's flood, with the side streams in it, has not reached its highest there. The map shows less water at that end than the storm brings.", 0.8, ("run.end_rising", "run.hours"),
                    [e.place(len(e.c.s) - 1)], has=float(e.c.t[-1]))
    out, formed = num(p.get("output_s")), num(e.own.get("hours") or e.c.dam.get("formed_hr"))
    finer = num((e.c.dam.get("often") or {}).get("every_s"))
    if e.breaks and e.x.broke and e("output.vs_formation") > math.log(0.8):
        yield e.say("output_coarse", "wrong" if e("output.vs_formation") > math.log(1.6) else "check", f"Results are written every {every(out)}, but the breach forms in {hrs(formed)}. "
                    + (f"HEC-RAS's hydrographs, written every {every(finer)}, have the flow at the dam. But down the valley the peak falls between two outputs, so the levels over time and the arrival times miss it." if finer < 0.2 * formed * 3600 else
                       "The peak falls between two outputs, so the hydrograph and the arrival times miss it."), 0.85,
                    ("output.vs_formation", "shape.outputs_in_rise"), has=out, expected=max(60.0, formed * 3600 / 10))


@rule
def adjusting(e: Exam):
    """The interval that HEC-RAS adjusts by itself."""
    p = e.c.plan
    n, low, high = num(p.get("double_after")), num(p.get("courant_min")), num(p.get("courant_max"))
    if n > MOST_BEFORE_DOUBLE and not num(p.get("doublings")) < 1:
        gap = e("breach.growth_gap")
        off = max(abs(gap), e("breach.growth_jump")) if gap == gap else 0.0
        yield e.say("double_count", "wrong" if off > 0.12 else "check" if off > 0.05 else "note", f"The plan asks HEC-RAS to wait {n:.0f} steps before it doubles its interval. HEC-RAS takes a number over {MOST_BEFORE_DOUBLE} as 1, without a word, "
                    "and doubles as soon as the water is slow enough.", 0.95, ("breach.growth_gap", "breach.growth_jump"), has=n, expected=float(MOST_BEFORE_DOUBLE))
    if low > 0.5 * high:
        yield e.say("courant_pair", "check", f"HEC-RAS halves its interval above a Courant number of {high:g} and doubles it below {low:g}. A step that is halved then falls below the lower number at once, so the interval goes up and down without end"
                    + (", and each time it doubles, the breach stands still for a step." if e.breaks else "."), 0.9, (), has=low, expected=float(f"{0.4 * high:.2g}"))


@rule
def dam_formula(e: Exam):
    d = e.c.dam.get("apart")
    if d and d["hours"] >= 0.25:
        a, b = d["formula_cfs"], d["passes_cfs"]
        yield e.say("dam_flow_apart", "wrong" if abs(a - b) > 0.25 * e.x.peak else "check", f"For {d['hours']:.1f} hours HEC-RAS lets another flow through the dam than its own formula gives. {d['at_hr']:.1f} hours into the run {cfs(b)} "
                    f"run in the river below, and with the pool at {ft(num(d.get('pool_ft')))} the dam should pass {cfs(a)}. The pool, the flow out of the dam and the time of a failure are then wrong.", 0.9, (), has=b, expected=a, hours=d["hours"])


@rule
def friction(e: Exam):
    high, less = e.c.along.get("path_high"), e.c.along.get("path_carries")
    if high is None or not high.max() >= 1.0:
        return
    i, j, many = int(np.argmax(high)), int(np.argmin(less)), int((high >= 1.0).sum())
    two, quick = _two_levels(e, j), quick_by_place(e.x, e.c)
    if two and quick[np.abs(e.c.s - e.c.along["path_s"][j]).argmin()] > SWINGS:
        two += " It does: the flow there goes up and down again and again, so its peak and its time are not to be used."
    yield e.say("friction_1d", "check" if high[i] >= 1.5 or many >= 0.05 * len(high) else "note", f"The highest water stands about {ft(high[i])} too high {e.at(i, True)}, and at least 1 ft too high at {many} of {len(high)} cross sections. "
                f"HEC-RAS's 1D finite volume solver lets the valley carry less than HEC-RAS's own tables of the sections say, {percent(1 - less[j])} less {e.at(j, True) if j != i else 'there'}. It works with one hydraulic radius for each side "
                f"of the valley, so shallow water on a wide flat slows the whole side.{two}", 0.85, (), [e.place(k, all=True) for k in dict.fromkeys((i, j))], has=high[i])


@rule
def losses(e: Exam):
    q = e.c.mesh.get("loss_apart")
    if q and e.c.plan.get("method_1d") == "finite volume":
        yield e.say("loss_swapped", "note", f"At {q['many']} of {len(e.c.along['path_loss'])} cross sections the two loss coefficients for unsteady flow differ, for example {q['contraction']:g} for a contraction and "
                    f"{q['expansion']:g} for an expansion {e.at(q['at'], True)}. HEC-RAS 6.6 uses them the other way round when it computes with finite volume in 1D: the number for an expansion works where the water "
                    "contracts, and the number for a contraction where it expands.", 0.9, (), [e.place(q["at"], all=True)], has=q["expansion"], expected=q["contraction"])


def _two_levels(e: Exam, i: int) -> str:
    """A sentence about two levels that fit one flow at or beside section i of a 1D model, where the solver's friction makes such a pair."""
    fold = e.c.along.get("path_fold")
    if fold is None:
        return ""
    k = max(range(max(i - 2, 0), min(i + 3, len(fold))), key=lambda k: np.ptp(fold[k]))
    return "" if np.ptp(fold[k]) < 1.0 else f" At river station {e.c.mesh['path_rs'][k]} the same flow fits at {ft(fold[k, 0])} and at {ft(fold[k, 1])}, so the level can jump from one to the other."


@rule
def swings(e: Exam):
    a, b, early = e("shape.dam_quick"), e("shape.valley_quick"), e("shape.dam_wiggle_early")
    if a > SWINGS and early < 0.3 and not b > SWINGS and e.x.broke:
        yield e.say("oscillation", "note", f"After the reservoir has run out, the flow through the breach swings back and forth, {a:.1f} times the peak when all swings are added up. The water then stands at almost the "
                    "same level on both sides. The peaks and the depths do not come from it.", 0.85, ("shape.dam_quick", "shape.dam_wiggle_early"), has=a)
    elif a > SWINGS or b > SWINGS:
        i = int(np.nanargmax(quick_by_place(e.x, e.c))) if b > a and e.c.flow.size else None
        more = " The gates seem to chase the water level." if i is None and num(e.c.dam.get("gates")) > 0 else ""
        if i is not None:
            up = rocks(e.c, i)
            more = f" The water level there moves by {ft(up)} with it, so the depths are hardly touched, but the flow and its time are not to be used." if up < 0.3 else ""
            loss, j = e.c.along.get("path_loss"), int(np.abs(e.c.along["path_s"] - e.c.s[i]).argmin()) if "path_s" in e.c.along else 0
            if loss is not None and loss[max(j - 1, 0):j + 2].any():
                more += (f" Loss coefficients for unsteady flow are set there, up to {loss[max(j - 1, 0):j + 2].max():g}. HEC-RAS turns them into a force on the water around the section. Above a narrow opening "
                         "that is the water of the whole plain, and it can rock against that force.")
            two = _two_levels(e, j)
            if two and e.c.along["path_high"].max() >= 1.0:
                return  # the finding on the solver's friction says it
            more += two
        yield e.say("oscillation", "wrong" if max(a, b) > 3 else "check", f"The flow {'out of the dam' if i is None else 'at ' + e.at(i)} goes up and down {'within minutes' if e.x.dt < 0.2 else 'from one result to the next'}, again and again: {max(a, b):.1f} times the peak when all of it is added up. "
                    f"A real flood rises and falls more slowly.{more}", 0.75, ("shape.dam_quick", "shape.valley_quick", "shape.jump"), [] if i is None else [e.place(i)], has=max(a, b))


# ------------------------------------------------------------------ does the answer make sense


@rule
def sense(e: Exam):
    if not (e.x.broke and e.breaks):
        return
    own, back = e("peak.vs_own_breach"), e("breach.held_back")
    coef = num(e.own.get("weir_coef")) / (0.5521 if e.c.plan.get("si") else 1.0)
    room = math.log(min(max(coef if coef == coef else 3.3, 2.6), 3.3) / 2.6)  # the estimate has 2.6; HEC's range for breaches goes up to 3.3
    if own > room + 0.06:
        most = e.x.peak * math.exp(room - own)
        yield e.say("peak_out_of_range", "wrong" if own > room + 0.2 else "check", f"The peak out of the dam ({cfs(e.x.peak)}) is {100 * (e.x.peak / most - 1):.0f}% more than this reservoir can push through this breach "
                    f"({cfs(most)}, worked out from its storage and the weir equation, with nothing holding the water back). The solution swings or a unit is wrong.", 0.85,
                    ("peak.vs_own_breach", "peak.vs_froehlich", "peak.vs_largest_known"), has=e.x.peak, expected=most)
    elif e("peak.vs_largest_known") > 0.35:
        yield e.say("peak_out_of_range", "check", f"The peak out of the dam ({cfs(e.x.peak)}) is {times(e('peak.vs_largest_known'))} the largest that the formulas from past failures give for this dam.", 0.6, ("peak.vs_largest_known", "peak.vs_froehlich"), has=e.x.peak,
                    expected=e.x.peak * math.exp(-e("peak.vs_largest_known")))
    elif e("peak.vs_smallest_known") < -1.3 and not back > 0.8:
        yield e.say("peak_out_of_range", "check", f"The peak out of the dam ({cfs(e.x.peak)}) is only {times(e('peak.vs_smallest_known'))} the smallest that the formulas from past failures give for this dam.", 0.6, ("peak.vs_smallest_known", "peak.vs_froehlich"), has=e.x.peak,
                    expected=e.x.peak * math.exp(-e("peak.vs_smallest_known")))
    v = e("travel.vs_water")
    if v > 0.3 or v < -1.1:  # 124 sound runs of the lab: never faster than a wave can be, and at most 1.8 times as slow as a flood wave down a slope
        yield e.say("wave_speed", "check", f"The flood's peak moves down the valley at {e('travel.fps'):.1f} ft/s, {times(v) if v > 0 else 'only ' + percent(math.exp(v))} as fast as such water should carry it.", 0.55, ("travel.vs_water", "travel.fps"), has=e("travel.fps"), expected=e("travel.fps") * math.exp(-v))


class Bank(NamedTuple):
    """Something that stands across the valley and holds the flood up."""
    i: int  # its place on the path
    fall: float  # how many feet more the highest water falls there over a short way than the valley does
    pond: float  # where the level water above it begins, feet below the dam
    comes: float  # the largest flow that comes to that water, cfs
    past: float  # the largest flow that gets past the bank


def banks(c: Case, peak: float = 0.0, over: float = 300.0) -> list[Bank]:
    """Every such place, down the valley: the highest water stands level above it and falls behind it. On a steep reach it falls everywhere. peak: the flow at the dam, for water that stands against it."""
    s, z = (np.asarray(c.along.get(k, ()), float) for k in ("path_s", "path_top"))
    if len(s) < 5 or len(s) != len(z) or not c.flow.size:
        return []
    q, slope, last = np.nan_to_num(np.abs(c.flow)).max(axis=0), max(float(np.nanmedian(-np.diff(z) / np.maximum(np.diff(s), 1.0))), 0.0), len(s) - 1
    out = []
    for i in np.flatnonzero(s[:-1] >= 100.0):
        j = min(max(int(np.searchsorted(s, s[i] + over, side="right")) - 1, i + 1), last)
        fall = float(z[i] - z[j] - slope * (s[j] - s[i]))
        if fall >= STEP_FT:
            higher = np.flatnonzero(z[:i] > z[i] + 1.0)
            pond = float(s[higher[-1] + 1]) if len(higher) else 0.0
            if s[i] - pond < POND_FT and not any(abs(r["s_ft"] - s[i]) < 100.0 for r in c.mesh.get("roads") or ()):
                continue
            come = float(np.interp(np.linspace(max(pond - 200.0, 0.0), s[i], 40), c.s, q).max())
            out.append(Bank(int(i), fall, pond, max(come, peak) if pond <= 200.0 else come, float(np.interp(s[i] + 500.0, c.s, q))))
    return out


@rule
def flood_stopped(e: Exam):
    """A closed road can stand up to a flood like a second dam. HEC-RAS lets it stand whatever runs over it, and the maps below it show next to nothing."""
    if not (e.x.broke and e.breaks):
        return
    own, s, there = e("peak.vs_own_breach"), np.asarray(e.c.along.get("path_s", ()), float), banks(e.c, e.x.peak)
    held = [b for b in there if b.pond <= 200.0 and s[b.i] <= 3000.0] if own <= math.log(0.9) else []  # the water above it stands against the dam
    first = next((b for b in there if b.past < 0.5 * b.comes), max(held, key=lambda b: b.fall, default=None))
    if first is None:
        return
    b = max((b for b in there if abs(s[b.i] - s[first.i]) < 500.0), key=lambda b: b.fall)
    miles = e.mile(s[b.i])
    road = any(abs(r["s_ft"] - s[b.i]) < 100.0 for r in e.c.mesh.get("roads") or ()) or any(-0.05 < m - miles < 0.12 for m in ((e.c.known or {}).get("reach") or {}).get("roads") or ())
    where = f"{e.at(b.i, all=True)}{', where a road crosses the river' if road else ''}"
    if first.past < 0.5 * first.comes:
        says = f"Something across the valley stops most of this flood {where}: {cfs(first.comes)} come to it and {cfs(first.past)} get past."
        says += f" Below it the maps show {'hardly any' if first.past < 0.1 * first.comes else 'a much smaller'} flood."
    else:
        says = f"Something across the valley holds this flood back {where}."
    if first in held:
        says += f" The water it holds stands against the dam, so the breach lets out {cfs(e.x.peak)} at most, where {cfs(e.x.peak * math.exp(-own))} would come with nothing below it."
    yield e.say("flood_stopped", "check", f"{says} {'A closed road does that' if road else 'A closed road, a railroad or another dam does that'}, and HEC-RAS lets it stand whatever runs over it. "
                "In the real flood an opening can stay clear or the bank can wash out.", 0.9, ("peak.vs_own_breach", "breach.held_back"), [e.place(b.i, all=True)],
                [f"The highest water falls by {ft(b.fall)} there within a few steps."], has=first.past, expected=first.comes, mile=miles, pond=e.mile(b.pond), road=float(road))


# ------------------------------------------------------------------ several runs of one model, side by side


def compare(runs: dict[str, Case], rural: bool = False) -> list[Finding]:
    """What shows only when the floods are held against each other. runs: {sunny_day | sdf | sdf_no_breach: Case} of one model."""
    a, b = runs.get("sdf"), runs.get("sdf_no_breach")
    out: list[Finding] = []
    if a is None or b is None or len(a.s) != len(b.s) or not len(a.s) or not np.allclose(a.s, b.s, rtol=0.02, atol=50):
        return out
    e = Exam(a)
    up = a.along["top"] - b.along["top"]
    q = a.along["q_peak"] / np.maximum(b.along["q_peak"], 1.0)
    least = 2.0 if rural else 1.0
    big = ((a.known or {}).get("reach") or {}).get("large_river")  # FEMA P-946 ends the study at a large river with room for what the failure brings
    if up[-1] > least and not (big and big["mile"] - 0.3 <= a.s[-1] / 5280 <= big["end_mi"] + 0.3 and a.along["q_peak"][-1] - b.along["q_peak"][-1] <= big["holds_cfs"]):
        out.append(e.say("river_too_short", "check", f"At the end of the model the failure still adds {ft(float(up[-1]))} to the design flood. FEMA's guide follows it until that is 2 ft or less, and 1 ft or less in built-up areas or where people cannot be warned in time.", 0.85,
                         (), [e.place(len(a.s) - 1)], has=float(up[-1]), expected=least))
    if e.x.broke and (q[: max(len(q) // 2, 1)] < 0.95).any():
        i = int(q.argmin())
        out.append(e.say("breach_no_effect", "wrong", f"With the dam failing, the peak {e.at(i)} is {cfs(a.along['q_peak'][i])}, less than with the dam holding ({cfs(b.along['q_peak'][i])}). The two runs do not belong together, or one of them is wrong.", 0.85,
                         (), [e.place(i)]))
    return out
