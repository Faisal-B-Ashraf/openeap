"""The silent-mistake checks: what an experienced modeler looks at after HEC-RAS says "Finished Successfully".

Every rule holds one or two signs (signs.py) against physics, against HEC's own guidance or against what is known about the dam. The limits are set
so that unaltered models of real dams pass: tools/expert_lab/score.py counts, for each rule, how often it speaks up about an unaltered run and how often it
finds the mistake it is there for. A sign that a model does not support is NaN, and a comparison with NaN is false: the rule then keeps quiet.
"""

from __future__ import annotations

import math
import re
from dataclasses import replace
from typing import Any, Callable, Iterator, NamedTuple, Optional

import numpy as np

from ..breach import rigid_kind
from ..hec import ras_settings as RS
from ..hec.ras_files import MOST_BEFORE_DOUBLE
from ..hec.ras_read import UNSOLVED_FT, UNSOLVED_PCT, left_of
from ..hec.road_tables import SMALL_FLOW, TOO_HIGH_FT, over_below
from ..research.place import toward
from ..research.reservoir import said_by
from ..volumes import MOST
from . import geometry, messages
from .case import Case
from .finding import Finding, Place, in_order
from .signs import (FLIPPED, FLOW_COUNTS, MILE, NAN, SWINGS, Look, against_fema, all_that_comes, came_before, curve_at, flickers, from_the_sides, held_up, log, middle, num, odd_section, over_step, pace, part_of_road, piled_up, pool_fall, quick_by_place, rocks, shakes, signs, start_wave, starts_from, steepest, still_rises, swings_without_the_flood,
                    table_passes, widening)

BED_GONE = 0.2, 1.0, 40.0  # of FEMA's sections, by so many feet at least and at most: more is another unit
SAME_SHIFT_FT = 0.3
POND_HIGH_FT = 1.0  # that much higher than the flow over the road needs it, a pond above a road is held up by the solver
PART_HIGH_FT = 0.5  # that much too high the water above a road has to stand before it is asked about
ROOM_OFF = 0.1  # the room between the cross sections, by this much of what the valley has. Lengths taken by HEC's manual make 3 to 9% too much of it in most of HEC's own examples
ROOM_MATTERS = 0.05  # and it matters where the flood farther down comes out this much smaller or larger because of it
FLOOD = {"sunny_day": "sunny-day failure", "sdf": "design flood with the dam failing", "sdf_no_breach": "design flood with the dam holding"}
# what a storage curve is off by when its volumes are in another unit (acre-feet expected)
VOLUMES = {43.56: "thousands of cubic feet", 43560.0: "cubic feet", 1 / 3.0689: "millions of gallons", 1.2335: "thousands of cubic meters", 1233.48: "cubic meters", 1 / 1.9835: "cfs-days",
           1613.33: "cubic yards", 0.1: "a decimal point one place too far left", 10.0: "a decimal point one place too far right", 1 / 43.56: "a second conversion from thousands of cubic feet",
           3.0689: "a second conversion from millions of gallons", 1.9835: "a second conversion from cfs-days",
           1 / 1.2335: "a second conversion from thousands of cubic meters"}
CMS = math.log(35.3147)
MISSED, STOOD, MID_STORM = 0.03, 0.3, 0.15  # parts of the storm's water that had come, of the run's water that stood in the valley, and of the largest flow that came in when the run began
NO_STORM = 0.05  # of the dam's own flood: what comes into a model at most, and is no storm but the stream's everyday flow. Of 83 storm runs of the lab the smallest storm had 0.12 of it
FILLED, FILLED_WRONG = 0.05, 0.2  # so much of all that a storm brings stands in the valley when its run begins, more than on a day without a storm: ask, or call it wrong
TRICKLE_CFS = 100.0  # what a dam's failure lets out is no flood below this: it stays in the stream's channel
LITTLE = 0.01  # of what the reservoir holds in this flood at its highest, or of the full reservoir where the failure lets out next to nothing: so much more or less water at a low level is nothing to ask about. A dry dam has 0.1 acre-feet on
# record at its normal pool, and the two cross sections of a 1D model in its reservoir hold more
LITTLE_FT = 1.0  # FEMA's guide follows a dam's failure down the river until it raises the water by less than this, also where houses stand close together
HELD_FT, HELD_NOTE = 1.0, 0.5  # the submergence exponent holds the reservoir this much higher than HEC's own curve would: ask, or only say so
PILED, PILED_NOTE, PILE_FT = 0.06, 0.04, 0.25  # the water that piles up this much at least in the cells below a breach keeps back this part of its flow: ask, or only say so
REACH_LEAST = 1.2  # cells that reach this many breach widths beyond the breach let as much out as the full flow equations do (ras_settings.BREACH_CELLS): what still stands higher there does so in a real valley too
OFF_FT, FALLS = 0.5, 0.7  # the level above a road is off by this much; water passes over a crest through critical depth while the water below stands lower than about this part of the height above
STILL = 0.7  # of what the ground beside the stream would carry, and the model keeps still. In OpenEAP's own models it is 0.43 at most
ALIKE, ALIKE_FT, MANY_ALIKE = 3, 1000.0, 5  # so many cross sections in a row with the same ground over such a stretch, or so many anywhere. The four sections at a bridge are often copies of one or two
SWAPPED = -0.25  # ln(n beside the stream / n in it). In 1,000 unaltered runs it is -0.12 at least
TOO_DEEP_FT, TOO_DEEP = 2.0, 0.06  # the breach goes that far below the streambed, in feet and by the dam's height
ELSEWHERE, NEAR_MI = 0.25, 0.3  # this part of the side streams' water comes into the river that many miles or more from the place where they join it
STEP_FT, POND_FT = 3.0, 150.0  # something stands across the valley where the highest water falls this much more over a short way than the valley does, and stands level this far above it
WIDENS = 10.0  # a storage curve whose volume grows with a higher power of the depth than this between the lake and the top of the dam. The ground around 186 real lakes has 8.6 at most, nineteen in twenty less than 4.8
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

    def road(self, q: dict) -> list[Place]:
        """The place of a road of a 1D model (case._roads_1d), by the cross section above it, among all of them and not only those that were measured: these can stand a third of a mile away."""
        way = self.c.along.get("path_s")
        every = way is not None and len(way) > 0
        s = np.asarray(way if every else self.c.s, float)
        return [self.place(int(np.argmin(np.abs(s - q["s_ft"]))), all=every)] if len(s) else []

    def beside(self, xy: Any) -> list[Place]:
        """A point of the model as a place beside the river. Nothing where the run was measured before such points were kept."""
        path = self.c.mesh.get("path")
        if not xy or not path or len(path) < 2:
            return []
        s = np.linspace(0.0, float(self.c.mesh["path_at"][-1]), 2000)
        way = np.column_stack([np.interp(s, self.c.mesh["path_at"], np.array(path, float)[:, k]) for k in (0, 1)])
        mile = self.mile(float(s[np.hypot(*(way - np.array(xy, float)).T).argmin()]))
        return [Place(f"{mile:.2f} miles below the dam", round(mile, 3), float(xy[0]), float(xy[1]))]

    def fema(self) -> dict[str, list[float]]:
        """{river station: [bed, left bank, right bank, feet to the next one]} of the cross sections that OpenEAP took out of FEMA's own model, as they stand there."""
        return {str(q[0]): [float(v) for v in q[1:5]] for q in (self.c.known or {}).get("fema") or ()} if self.kind == "1d" else {}

    def beds_of_fema(self) -> set[int]:
        """Which cross sections of the model (all of them, down the river) have their bed as in FEMA's own model."""
        have, bed = self.fema(), np.asarray(self.c.along.get("path_channel", ()), float)
        return {i for i, rs in enumerate(self.c.mesh.get("path_rs") or ()) if rs in have and i < len(bed) and abs(bed[i] - have[rs][0]) < 0.1} if have else set()

    def banks_of_fema(self) -> bool:
        """The channel is as wide as in FEMA's own model at every measured section that comes from there, and most come from there."""
        have, wide, rs = self.fema(), np.asarray(self.c.along.get("channel", ()), float), self.c.mesh.get("stations") or ()
        mine = [abs(w - (have[k][2] - have[k][1])) < 1.0 for k, w in zip(rs, wide) if k in have] if have else []
        return len(mine) > 0.5 * len(rs) and all(mine)

    def still_in_fema(self, at: list) -> bool:
        """FEMA's own model keeps the same ground still at these cross sections, up to a level over this flood. at: [[river station, the flood's level, [[from, to], ...]], ...]"""
        have = {str(q[0]): q[6] for q in (self.c.known or {}).get("fema") or () if len(q) > 6} if self.kind == "1d" else {}
        return bool(at) and all(rs in have and all(any(c - 1.0 <= a and b <= d + 1.0 and top > level for c, d, top in have[rs]) for a, b in shut) for rs, level, shut in at)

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
    return in_order(settle(found + _broke(e)))


LOOKS_AT = {"water": "the water that comes in and goes out", "pool": "the reservoir", "storm": "the storm", "breach": "the dam and its breach", "shape": "the shape of the flood", "start": "the start of the run",
            "valley": "the flood on its way down the valley", "ground": "the ground", "edges": "the edges of the model and its lower end", "settings": "cells, steps and tolerances", "one": "the cross sections"}
READS = {"plan": "the settings of the plan", "time": "the times", "dam": "the dam and its breach", "has": "what the model is made of", "reservoir": "the reservoir", "two": "the flood in the 2D area",
         "one": "the flood at the cross sections", "narrow": "the narrowest cross sections", "behind": "the ground behind ridges", "room": "the room between the cross sections", "ends": "the water that comes in and goes out",
         "friction": "the friction at the cross sections", "quality": "HEC-RAS's own errors and iterations", "switches": "ground that begins to carry flow all at once", "since": "changes in the model after the run"}


def no_flood(e: Exam) -> str:
    """What to add where the dam's failure lets out next to nothing, as out of a dry reservoir; empty for a flood. How HEC-RAS computes it is then nothing to ask about."""
    return f"The failure lets out no more than {cfs(e.x.peak)}, which stays in the stream's channel, so nothing in the plan hangs on it." if e.breaks and e.x.peak < TRICKLE_CFS else ""


def _broke(e: Exam) -> list[Finding]:
    """A look at the run that broke has checked nothing, and nobody would know."""
    lines = [g for g in dict.fromkeys(e.c.gaps) if g.startswith(("signs ", "check ", "read "))]
    if not lines or not e.c.kind and not e.c.finished:
        return []
    if not e.c.kind:
        return [e.say("check_broke", "check", "HEC-RAS finished this run, but OpenEAP could not read the flood in its results, by a mistake of its own. So nobody has checked this run.", 1.0, evidence=lines)]
    parts = [g.split(":")[0].split(" ", 1) for g in lines]
    broke = list(dict.fromkeys((READS if a == "read" else LOOKS_AT).get(b, b.replace("_", " ")) for a, b in parts))
    return [e.say("check_broke", "note", f"{'A look' if len(broke) == 1 else f'{len(broke)} looks'} of OpenEAP's at this run broke off, by a mistake of its own. So nobody has checked {_row(broke)} here.", 1.0, evidence=lines)]


# one mistake often sets off several rules: the first one named explains the others, which then stay as its evidence
EXPLAINS = {
    "old_results": {"breach_uneven", "breach_never", "breach_early", "breach_no_effect", "side_double", "side_missing", "inflow_units", "inflow_routed", "inflow_other", "inflow_interval", "start_jump"},
    "floodway": {"sections_narrow", "mesh_narrow"},
    "terrain_metres": {"datum_shift", "outlet_steep", "outlet_flat", "peak_out_of_range", "breach_shallow", "cells_coarse", "sections_sparse", "mesh_narrow", "sections_narrow", "wave_speed", "terrain_holes", "pool_high",
                       "pool_low", "crest_low", "fast_flow_1d", "step_long", "volume_error", "oscillation", "wide_plain_1d"},
    "datum_shift": {"crest_low", "pool_low", "pool_high", "storage_datum", "storage_units", "storage_off", "breach_shallow", "breach_deep", "spillway_missing", "spillway_low", "peak_out_of_range"},
    "crest_low": {"spillway_low"},
    "still_switches": {"not_converged", "volume_error", "oscillation", "flow_jump_1d"},
    "plain_ineffective": {"sections_narrow", "still_switches", "road_table_short", "run_short", "wave_speed", "not_converged", "oscillation", "flow_jump_1d", "volume_error"},
    "terrain_shifted": {"breach_in_ground", "ground_high", "ground_low", "datum_shift", "terrain_holes", "mesh_narrow", "peak_out_of_range"},
    "sections_copied": {"section_spike", "flow_jump_1d", "sections_sparse"},
    "creek_filled": {"section_spike", "banks_wide", "sections_narrow", "n_high", "wave_speed", "still_switches"},
    "end_level": {"outlet_flat", "outlet_steep", "run_short", "sections_narrow"},
    "breach_deep": {"peak_out_of_range"},
    "pilot_high": {"pool_fed"},
    "pool_fed": {"run_short", "peak_out_of_range", "breach_early", "inflow_other"},
    "n_default": {"n_low", "n_high"},
    "n_swapped": {"n_low", "n_high", "wave_speed"},
    "spillway_low": {"pool_low", "peak_out_of_range"},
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
    "outlet_shut": {"outlet_flat", "outlet_steep", "mesh_narrow", "run_short"},
    "output_coarse": {"flood_stopped", "flow_flips", "breach_early", "pilot_high", "peak_out_of_range", "step_long", "volume_error", "oscillation", "flow_jump_1d"},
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
        cause = next((ids[a] for a, b in EXPLAINS.items() if a in ids and a not in gone and f.id in b and a != f.id and ids[a].confidence >= f.confidence - 0.3
                      and ids[a].numbers.get("explains", f.severity == "note" or ids[a].severity != "note")), None)  # a mere note does not answer a question, unless it says so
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
    lake, near, at = float(e.x.pool.max()) if len(e.x.pool) else NAN, num(e.c.dam.get("above_ft")), num(e.own.get("trigger_ft"))
    top = min(lake, near) if near == near else lake
    why = " No breach opens in the results."
    spill = e.known("spillway_ft")
    if at > lake:
        why = f" The breach waits for the pool to reach {ft(at)}, and the pool never gets above {ft(top)}."
        if e.flood == "sunny_day" and at > spill + 1.0:
            why += (f" The lowest spillway begins to flow at {ft(spill)}, so the lake runs out through it before the breach begins. Either the level from which the dam fails is too high, or something holds the water there, such as "
                    "gates or boards.")
    elif at > top:
        why = f" The breach waits for {at:,.2f} ft. The lake gets to {lake:,.2f} ft, but HEC-RAS looks at the water right above the dam, which already runs there and only reaches {top:,.2f} ft."
    meant = f"This run should show the {FLOOD.get(e.flood, 'dam failing')}" if e.x.sug else "The plan opens a breach in the dam"  # what somebody else's run was made for is not known
    yield e.say("breach_never", "wrong", f"{meant}, but the dam stands to the end.{why}", 0.98, ("breach.happened", "breach.trigger_vs_pool"), has=at, expected=top)


def _steadied(e: Exam) -> bool:
    """Whether a 2D model of OpenEAP's has all that keeps the flow through a drowned breach from jumping, and the jumping still came when the breach stood that deep in water. No setting stops it then
    but a shorter step, and the flood in the valley has passed its peak with a steady flow."""
    p = e.c.plan
    return num(p.get("submergence")) >= 3 and num(p.get("courant_min")) <= 0.11 and num(p.get("step_s")) <= 1.01 * num(e.x.sug.get("step_s")) and e.x.jumps_drowned >= 0.9 \
        and e.x.jumps_from > e.x.t[e.x.i_peak]


@rule
def breach_drowned(e: Exam):
    """The exponent that steadies the flow over a drowned weir also lowers it. Where the breach is deep in water while it lets out the most, that costs a part of the peak. Not in 2D with cells right below the
    breach that reach far enough: there an exponent of 3 lets as much out as the full flow equations do, and HEC's own curve up to a fifth too much."""
    if not e.breaks or e("breach.cells_reach") >= REACH_LEAST:
        return
    held, share = held_up(e.x, e.c)
    n = num(e.c.plan.get("submergence"))
    if not held >= HELD_NOTE:
        return
    if e("breach.piled_share") >= PILED_NOTE and held_up(e.x, e.c, num(e.c.dam.get("around_ft")))[0] < HELD_NOTE:  # it is that deep only in the one cell below it: breach_piled says so
        return
    i = e.x.i_peak
    yield e.say("breach_drowned", "check" if held >= HELD_FT else "note", f"The breach stands deep in water while it lets out the most: below the dam the water is at {100 * share:.0f}% of the height above it. HEC-RAS lets less water "
                f"through then, and the plan's submergence exponent of {n:g} lowers that further. It holds the reservoir {ft(held)} higher than HEC's own curve would, so the peak at the dam ({cfs(e.x.peak)}) comes out too low.", 0.9,
                ("breach.held_up", "breach.held_back"), evidence=[f"At {hrs(float(e.x.t[i]))} the water stands at {ft(float(e.x.pool[i]))} above the dam and at {ft(float(e.c.series['tail'][i]))} below it, and the bottom of the breach at "
                f"{ft(float(e.c.series['breach_bottom'][i]))}."], has=held, expected=0.0, exponent=n)


@rule
def breach_piled(e: Exam):
    """HEC-RAS brings the flow of a breach to rest in the cells that it pours into, and holds the breach back for the water that piles up there. With its default exponent of 1 for drowned weirs, which lets more
    through than the full flow equations, the two come out even in short cells."""
    share, long = e("breach.piled_share"), e("breach.cells_reach")
    if not e.breaks or not share >= PILED_NOTE or long >= REACH_LEAST or num(e.c.plan.get("submergence")) <= 1.25:
        return
    pile, _, i = piled_up(e.x, e.c)
    if pile < PILE_FT:
        return
    tail = float(e.c.series["tail"][i])
    yield e.say("breach_piled", "check" if share >= PILED else "note", f"The water piles up in the mesh cells that the breach pours into. While the breach lets out the most, it stands {ft(pile)} higher there than in the cells "
                f"around. HEC-RAS holds the breach back for the water in these cells: by its own formula about {100 * share:.0f}% less gets out than with the level around them. "
                + (f"They reach only {long:.1f} times the breach's width beyond it, and with such short cells " if math.isfinite(long) else "In short cells ") + "7 to 14% too little water left the breach where OpenEAP held HEC-RAS "
                f"against the full flow equations. The peak at the dam ({cfs(e.x.peak)}) then comes out too low.", 0.85, ("breach.piled_share", "breach.piled_ft", "breach.cells_reach", "breach.held_back"),
                evidence=[f"At {hrs(float(e.x.t[i]))} the water stands at {ft(tail)} in the cells below the breach, at {ft(tail - pile)} around them, and at {ft(float(e.x.pool[i]))} above the dam."], has=tail, expected=tail - pile)


@rule
def breach_early(e: Exam):
    p, want = e.x.pool_at_breach, num(e.kb.get("pool_ft"))
    if e.flood != "sdf" or not e("breach.start_gap") < -0.04 or want - p < 1:
        return
    soon = e("breach.hours_before_peak_pool")
    yield e.say("breach_early", "wrong" if e("breach.start_gap") < -0.08 else "check", f"The dam breaks while the flood is still coming in: at a pool of {ft(p)}, {ft(want - p)} below the highest pool of the design flood"
                f"{f' and {hrs(soon)} before it' if soon > 0.1 else ''}. The water that should add to the failure passes afterwards.", 0.9, ("breach.start_gap", "breach.hours_before_peak_pool"), has=p, expected=want)


WALLS = {  # how a dam of concrete, masonry or timber fails, by breach.RIGID: (narrower and wider than OpenEAP's suggestion by this much is asked about, as logs; the longest time to form, hours; why)
    "blocks": ((-0.4, 0.1), 0.5, "FERC lets one or more blocks of a concrete or masonry dam fail, together usually no more than half of its length."),
    "arch": ((-0.25, 0.1), 0.1, "An arch leans on both sides of the valley and goes as a whole."),
    "crib": ((-0.7, 0.25), 1.0, "FERC gives a timber crib dam a breach of one to five times its height."),
}


def wall_breach(e: Exam, kind: str, has: float, w: float, formed: float):
    """Width and time of the breach of a dam that does not wash away, against the agencies' ranges. The formulas from failed embankments say nothing about it."""
    (less, more), longest, why = WALLS[kind]
    r = e("breach.width_ratio")
    if r < less or r > more:
        want = has * math.exp(-r)
        yield e.say("breach_wide" if r > 0 else "breach_narrow", "check", f"The breach is {ft(has)} wide on average ({ft(w)} at the bottom), {times(r)} the {ft(want)} that OpenEAP suggests for such a dam. {why} "
                    f"{'A wider breach lets the reservoir out faster, so the flood comes out higher.' if r > 0 else 'A narrow breach holds the water back, so the flood comes out lower. Say in the sign-off which part of the dam goes.'}",
                    0.8, ("breach.width_ratio",), has=has, expected=want)
    if formed > 1.05 * longest or formed < 0.05 and kind != "arch":
        slow = formed > longest
        yield e.say("breach_slow" if slow else "breach_fast", "wrong" if formed > 3 * longest else "check", f"The breach takes {hrs(formed)} to form. FERC and HEC give {'at most' if kind == 'arch' else '0.1 to'} {longest:g} hours for such a dam. "
                    + ("A slow breach lets the reservoir drain while it opens, so the flood comes out too low and too late." if slow else "A faster breach makes the flood right below the dam higher."),
                    0.8, ("breach.hours_ratio",), has=formed, expected=longest if slow else 0.1)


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
    formed = num(e.own.get("hours") if e.own.get("hours") else d.get("formed_hr"))
    given = math.isfinite(e("breach.width_ratio"))
    wall = rigid_kind(e.x.kd.get("kind")) if given else None
    if wall:
        yield from wall_breach(e, wall, has, w, formed)
    upright = not given and abs(z) < 0.05 and formed < 0.55  # somebody else's model, which does not say what the dam is built of
    maybe = ["The breach has upright sides and is open within minutes. FERC lets a dam of concrete or masonry fail like that, over up to half of its length, and an arch as a whole. If this dam is one, the breach is right."] if upright else []
    r = NAN if wall else e("breach.width_ratio") if given else e("breach.width_vs_froehlich")
    near, far = (0.4, 0.7) if given else (0.8, 1.2)
    if abs(r) > near:
        want = has * math.exp(-r)
        other = e("breach.width_vs_froehlich")
        rng = e("breach.width_heights")
        yield e.say("breach_wide" if r > 0 else "breach_narrow", "wrong" if abs(r) > far and not maybe else "check",
                    f"The breach is {ft(has)} wide on average ({ft(w)} at the bottom), {times(r)} the {ft(want)} that {'the formula behind this project gives' if given else 'Froehlich (2008) gives for this much water'}. "
                    f"{'A wider breach lets the reservoir out faster, so the flood comes out too high.' if r > 0 else 'A narrow breach holds the water back, so the flood comes out too low.'}",
                    0.85 if abs(r) > far else 0.65, ("breach.width_ratio", "breach.width_vs_froehlich", "breach.width_heights"), has=has, expected=want,
                    evidence=maybe or ([f"On average it is {rng:.1f} times as wide as the dam is high. HEC's table of agency guidance goes from 0.5 to 5 times for earth and rockfill dams."] if rng == rng and not 0.5 <= rng <= 5 else
                                       [f"Froehlich (2008) for this model's own reservoir gives {times(-other)} this width."] if given and abs(other) > 0.6 else []))
    elif hole >= 0.25 and given and abs(low := log(w, num(e.kb.get("width_ft")))) > near:
        side = num(e.kb.get("slope"))
        yield e.say("breach_wide" if low > 0 else "breach_narrow", "check", f"The breach is {ft(w)} wide at its bottom, {times(low)} the {ft(num(e.kb.get('width_ft')))} that the formula behind this project gives, with sides of {z:.1f}:1 and not {side:.1f}:1. "
                    "On average the two are about as wide. But the dam fails by piping, and as long as the hole has a roof HEC-RAS lets water through over the bottom width only. "
                    f"So the reservoir runs out {'faster' if low > 0 else 'more slowly'}, and the peak comes out {'too high' if low > 0 else 'too low'}.", 0.65, ("breach.hole", "breach.width_ratio"), has=w, expected=num(e.kb.get("width_ft")),
                    evidence=["At two dams run with a bottom twice as wide and upright sides the peak was 23 and 24% higher."] if low > 0 else [])
    given = math.isfinite(e("breach.hours_ratio"))
    r = NAN if wall else e("breach.hours_ratio") if given else e("breach.time_vs_froehlich")
    near, far = (0.6, 0.95) if given else (1.0, 1.5)
    if r != r and formed < 0.1 and not wall:  # the reservoir's volume is not known: cross sections run through it
        yield e.say("breach_fast", "check", f"The breach takes {hrs(formed)} to form. HEC's table of agency guidance gives 0.1 to 4 hours for earth and rockfill dams and 0.1 to 0.5 hours for concrete gravity dams. Only a concrete arch dam "
                    "goes faster. A sudden breach makes the flood too high right below the dam.", 0.65, ("breach.feet_per_hour",), has=formed, expected=0.1)
    if abs(r) > near:
        want = num(e.kb.get("hours")) if given else formed * math.exp(-r)
        fast = depth / max(formed, 1e-3)
        hw = 0.3048 * (e.x.pool_at_breach - num(d.get("bottom_ft")))
        other = not given and r < 0 and abs(formed / (0.02 * hw + 0.25) - 1) < 0.15  # a model from elsewhere may well use the second formula that HEC names
        yield e.say("breach_formula" if other else "breach_slow" if r > 0 else "breach_fast", "note" if other else "wrong" if abs(r) > far and not maybe else "check",
                    f"The breach takes {hrs(formed)} to form; {'the formula behind this project gives' if given else 'Froehlich (2008) gives'} {hrs(want)}. "
                    + ("It is the time by Von Thun and Gillette (1990) for a dam that resists erosion. HEC advises to run a model with the breach of several formulas and to compare the floods."
                       if other else "A slow breach lets the reservoir drain while it opens, so the flood comes out too low and too late." if r > 0 else
                       "A sudden breach makes the flood too high right below the dam."),
                    0.85 if abs(r) > far else 0.65, ("breach.hours_ratio", "breach.time_vs_froehlich", "breach.feet_per_hour"), has=formed, expected=want,
                    evidence=maybe or ([f"It cuts down {fast:,.0f} ft per hour. Embankment dams that failed seldom eroded faster than about 300 ft per hour."] if fast > 400 else
                                       [f"HEC's table of agency guidance gives 0.1 to 4 hours for earth and rockfill dams; this is {formed:.1f} hours."] if formed > 4 else []))
    share, deep = e("breach.depth_share"), e("breach.water_share")
    bed = next((z for z in (e.known("bottom_ft"), e.known("bed_ft"), e.x.bed) if math.isfinite(z)), NAN)
    up = num(d.get("bottom_ft")) - bed
    if (share < 0.8 or deep < 0.8) and up > 2 and not num(d.get("bottom_ft")) < foot_of(e) + 0.5:  # down on the ground there it can't go any further: ground_high
        yield e.say("breach_shallow", "wrong" if share < 0.7 else "check", f"The breach stops at {ft(num(d.get('bottom_ft')))}, {ft(up)} above the streambed. The water below that level stays in the reservoir, so the flood comes out too small."
                    + ("" if share < 0.8 else f" The reservoir stands only {ft(e.x.pool_at_breach - bed)} above the streambed when the dam fails, so that is {percent(1 - deep)} of its depth."),
                    0.85, ("breach.depth_share", "breach.water_share", "breach.bottom_vs_bed"), has=num(d.get("bottom_ft")), expected=bed)
    down = min(bed, foot_of(e)) - num(d.get("bottom_ft"))
    if e.kind == "1d" and down > max(TOO_DEEP_FT, TOO_DEEP * e.H):  # in 2D the ground of the cells holds the water back: breach_in_ground
        yield e.say("breach_deep", "wrong" if down > 0.15 * e.H else "check", f"The breach goes down to {ft(num(d.get('bottom_ft')))}, {ft(down)} below the streambed at the dam. HEC-RAS lets the water fall that deep, as if the ground under the dam washed out too, "
                    "so more runs out than the valley floor lets through and the flood comes out too large.", 0.85, ("breach.bottom_vs_bed", "breach.depth_share"), has=num(d.get("bottom_ft")), expected=min(bed, foot_of(e)))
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
        yield e.say("breach_coef", "wrong" if k < 2.0 or k > 3.7 else "check", f"The breach has a weir coefficient of {e('breach.coef'):.2f}. HEC's range is 2.6 to 3.3 (US units). "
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
    if flips > FLIPPED:
        own = bool(e.x.sug) and e.kind == "2d" and (flips <= 0.3 or _steadied(e))  # then ras_read.follow_the_pool has taken the flow from the pool
        late = e.x.jumps_from - e.x.t[e.x.i_peak]  # NaN in a model that somebody else made
        valley = "The valley gets the average, so the depths there hold, but the hydrograph at the dam does not. " if late > 0 else \
            "The valley gets the average. Where the flow jumps while it is at its highest, that average can be off too, and the depths with it. "  # 2.6 times the flow at a dam in North Carolina
        yield e.say("flow_flips", "note" if own else "wrong" if flips > 0.3 else "check", f"The flow that HEC-RAS wrote at the dam is not what the reservoir lost. Over five outputs in a row they are up to {percent(flips)} of the peak apart. "
                    "HEC-RAS works this flow out from the water levels of the step before, and it can jump up and down from one step to the next. " + valley
                    + (f"It begins {hrs(late)} after the peak, when the water below the dam stands at {100 * e.x.jumps_drowned:.0f}% of the height above it. " if late > 0 and e.x.jumps_drowned > 0.8 else "")
                    + ("OpenEAP's own results take what the reservoir lost instead." if own else "The falling pool tells what really left: what flowed in less what the reservoir gained."), 0.8, ("dam.flips", "dam.backwards"), has=flips, expected=0.0)
    if back > 0.1 and not off > 0.05:
        yield e.say("flow_backwards", "check", f"Up to {cfs(back * e.x.peak)} run through the dam backwards, into the reservoir. After a dam fails its water runs out until both sides stand level.", 0.7, ("dam.backwards",), has=back)


# ------------------------------------------------------------------ the reservoir


@rule
def pool_at_start(e: Exam):
    if not len(e.x.pool):
        return
    p, sunny = float(e.x.pool[0]), e.flood == "sunny_day"
    r, want = (e("pool.start_gap"), starts_from(e.kd)) if sunny else (e("pool.start_vs_hms"), NAN)
    if not sunny and e.x.storm:
        want = float(np.interp(e.x.into_storm, e.x.storm["t"], e.x.storm["pool"]))
    d, given = p - want, p + e("pool.ran_down") * e.H
    of = "the pool HEC-HMS has at that hour" if not sunny else "the level that the failure should start from" if abs(want - e.known("pool_ft")) > 0.05 else "the normal pool"
    if d > 0 and not sunny and e.c.level.size and float(e.c.level[0, 0]) >= want:
        return  # the water below the dam stands higher than that by itself, as above a closed road close by. HEC-HMS lets the dam's outflow fall freely
    if abs(r) < 0.06 or not abs(d) > 0.7:
        if given - want > max(0.06 * e.H, 0.7) and given - p > 0.5 * (given - want):
            yield e.say("pool_high", "check", f"The flow file gives the reservoir {ft(given)} to start with, {ft(given - want)} above {of} ({ft(want)}). By the time the run begins it has run down to {ft(p)}, and that water is a flood of its own in the "
                        "valley.", 0.8, ("pool.ran_down", "pool.start_gap", "pool.start_vs_hms"), has=given, expected=want)
        return
    v, w = e.x.volume(p), e.x.volume(want)
    yield e.say("pool_low" if d < 0 else "pool_high", "wrong" if abs(r) > 0.15 else "check", f"The run starts with the reservoir at {ft(p)}, {ft(abs(d))} {'below' if d < 0 else 'above'} {of} ({ft(want)})."
                + (f" The reservoir then holds {acft(v)} instead of {acft(w)}." if v == v and w == w else ""), 0.8, ("pool.start_gap", "pool.start_vs_hms"), has=p, expected=want)


@rule
def storage(e: Exam):
    v = e.x.curve
    if v is None or len(v) < 2:
        return
    a, b, k = e("storage.at_pool"), e("storage.at_crest"), e("storage.vs_known")
    full = min((q for q in (curve_at(v, e.known("crest_ft")), e.known("max_acft")) if math.isfinite(q)), default=0.0)
    little = LITTLE * (full if no_flood(e) or not len(e.x.pool) else min(full, curve_at(v, e.x.pool.max())))
    if abs(a) > 0.18 and abs(curve_at(v, e.known("pool_ft")) - e.known("normal_acft")) < little:
        a = NAN
    if abs(k) > 0.18 and all(abs(curve_at(v, z) - curve_at(e.x.known_curve, z)) < little for z in (e.x.pool[0], e.x.pool.max())):
        k = NAN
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
            whose, ref = said_by(e.kd.get("acft_by"))
            whose = whose if want == want else "the project's curve gives"
            says = f"At {where} ({ft(level)}) the model's reservoir holds {acft(has)}; {whose} {acft(want if want == want else curve_at(e.x.known_curve, level))}."
            floor = e("storage.floor_gap")
            if floor > 0.4 and (a if math.isfinite(a) else r) < -0.9:
                start = float(v[np.flatnonzero(v[:, 1] > 0.002 * v[-1][1])[0]][0])
                yield e.say("storage_lidar", "wrong", f"{says} The curve starts at {ft(start)}, {ft(floor * e.H)} above the streambed. It looks made from lidar, which sees the water's surface and not the reservoir's floor: the water that lay there on the "
                            "day of the flight is missing.", 0.92, ("storage.floor_gap", "storage.at_pool", "storage.at_crest"), has=has, expected=want, starts=start)
            elif same and abs(r - math.log(unit)) < 0.06:
                yield e.say("storage_units", "wrong" if abs(r) > 0.3 or math.isfinite(k) else "check", f"{says} That is {times(r)} {ref}, the factor between acre-feet and {VOLUMES[unit]}." if "decimal" not in VOLUMES[unit] and "second" not in VOLUMES[unit] else
                            f"{says} That is {times(r)} {ref}, which looks like {VOLUMES[unit]}.", 0.9, ("storage.at_pool", "storage.at_crest", "storage.vs_known"), has=has, expected=want, factor=unit)
            elif shift is not None:
                yield e.say("storage_datum", "wrong" if abs(shift) > 0.1 * e.H else "check", f"{says} The curve fits {ref} when it is moved {ft(abs(shift))} {'down' if shift > 0 else 'up'}, so it seems to be on another "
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


@rule
def widens(e: Exam):
    """A reservoir wider at its top than any valley makes it: the volumes of a record at levels that don't go with them. In its own list OpenEAP has asked about it (volumes.look)."""
    v, low = e.x.curve, float(e.x.pool[0]) if len(e.x.pool) else NAN
    if v is None or e.x.sug or not math.isfinite(e.x.crest):
        return
    top = min(e.x.crest, float(v[-1][0]))
    b = widening(v, low, top, e.x.bed)
    if b > WIDENS and top - low > 0.01 * e.H:
        yield e.say("storage_widens", "check", widens_says(v, low, top, b, "the storage curve"), 0.75, (), has=b, expected=MOST)


def widens_says(curve, low: float, top: float, b: float, name: str) -> str:
    more, under = curve_at(curve, top) - curve_at(curve, low), curve_at(curve, low) - curve_at(curve, low - 1.0)
    return (f"Between the water's level at the start ({ft(low)}) and {ft(top)} {name} gains {acft(more)}. For that the lake would have to cover {three(more / (top - low)):,.0f} acres there"
            + (f", and right below that level it has {three(under):,.0f}" if under > 0 and more / (top - low) > 1.5 * under else "") + f". So the volume grows with the {b:.0f}th power of the depth. In a cone that is the third power, and in the flattest "
            "lakes the 4.5th. Such a curve comes from two volumes on a record at levels that don't go with them. A reservoir that opens so wide swallows a storm that should run over the dam.")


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
                        "Take that difference into account before you compare water levels.", 0.85, on, shift=c * H, explains=True)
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
    if gap > 0.03 and gap * e.H > 1 and e("dam.lowest_below") < 0.5 * (e.x.crest - want) / e.H and not e("dam.crest_gap") > 0.04:
        yield e.say("spillway_missing", "wrong" if e.flood != "sunny_day" else "check", f"The dam has no spillway in the model: its spillway crest is at {ft(want)}, but the lowest point of the dam's profile is {ft(e.x.crest_low)}. The design flood "
                    "then has to go over the top.", 0.85, ("dam.lowest_gap", "dam.lowest_below", "pool.peak_vs_hms"), has=e.x.crest_low, expected=want)
    if gap < -0.03 and -gap * e.H > 1:
        q = float(e.x.q[0]) if len(e.x.q) and len(e.x.pool) and e.x.pool[0] > e.x.crest_low else 0.0
        yield e.say("spillway_low", "wrong", f"The lowest point of the dam's profile is at {ft(e.x.crest_low)}, {ft(-gap * e.H)} below the spillway's crest ({ft(want)}). The reservoir runs down to that level by itself, flood or no flood"
                    + (f": {cfs(q)} leave it when the run begins." if q >= 1 else "."), 0.85, ("dam.lowest_gap", "dam.over_at_start", "flow.dam_start_share"), has=e.x.crest_low, expected=want)
    k = e("dam.coef") / (0.5521 if e.c.plan.get("si") else 1.0)
    if (k < 2.2 or k > 4.1) and e.flood != "sunny_day":
        yield e.say("dam_coef", "wrong" if k < 1.8 or k > 4.5 else "check", f"The dam and its spillway have a weir coefficient of {e('dam.coef'):.2f}. About 2.6 to 3.1 fits a broad crest, up to 4 an ogee spillway (US units).", 0.95, ("dam.coef", "pool.peak_vs_hms"),
                    has=e("dam.coef"), expected=2.6)


# ------------------------------------------------------------------ the storm


def fed(e: Exam, into: Optional[np.ndarray], storm: Optional[np.ndarray], more: float) -> Optional[Finding]:
    """Water that comes into the reservoir all the time: on top of the storm's own flood, or on a day without a storm more than the stream brings. storm: that flood by HEC-HMS at the outputs of the run. more: what comes in on top of it."""
    if storm is not None:
        v, most = e("storm.volume_vs_hms"), float(storm.max())
        if not (v > 0.1 and more > 2 * RS.LEAST_CFS and float(np.mean(np.abs(into - more - storm))) < 0.03 * most):
            return None
        pilot = e.kind == "1d" and num((e.c.known.get("chosen") or {}).get("pilot_cfs")) > 0.5 * more  # the least flow of the river goes into the reservoir too, and somebody has raised it
        return e.say("pilot_high" if pilot else "pool_fed", "wrong" if more > 0.25 * most else "check", f"{cfs(more)} flow into the reservoir all the time on top of the flood that HEC-HMS gives, {percent(more / most)} of that flood's peak. In all the reservoir gets "
                     f"{percent(math.expm1(v))} more water than the storm brings.", 0.9, ("storm.volume_vs_hms", "storm.peak_vs_hms", "flow.dam_start_share"), has=more, expected=0.0, factor=math.exp(v))
    brings = [num(e.x.reach.get(k)) for k in ("mean_cfs", "held_cfs")]
    if into is None or not len(into) or e.x.flood != "sunny_day" or not np.isfinite(brings).any():
        return None
    has, usual = float(np.median(into)), max(float(np.nanmax(brings)), RS.LEAST_CFS)
    if has < 3 * usual or has < 0.05 * e.x.peak:  # in an unaltered 1D model the least flow of the river comes on top: twice as much at most
        return None
    return e.say("pool_fed", "wrong" if has > 0.2 * e.x.peak else "check", f"{cfs(has)} flow into the reservoir all the time, on a day without a storm. The stream brings about {cfs(usual)}. It is {percent(has / e.x.peak)} of the flood below the dam, "
                 "and it goes on after the lake has run out.", 0.9, ("flow.dam_start_share",), has=has, expected=usual, factor=has / usual)


@rule
def flows_in(e: Exam):
    q, v, above = e("storm.peak_vs_hms"), e("storm.volume_vs_hms"), e.c.known.get("above") or {}
    into = e.c.comes_in
    out = float(max(e.x.storm["outflow"])) if e.x.storm else NAN
    storm = np.interp(e.x.t + e.x.into_storm, e.x.storm["t"], e.x.storm["inflow"]) if e.x.storm and into is not None and len(into) == len(e.x.t) else None
    more = float(np.percentile(into - storm, 25)) if storm is not None else NAN  # comes in all the time
    if always := fed(e, into, storm, more):  # the storm itself is the right one
        yield always
    elif q < -0.07 and v > -0.35 and into is not None and abs(float(into.max()) - out) < 0.04 * out:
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
    elif v > 0.1 and more > 2 * RS.LEAST_CFS:
        yield e.say("pilot_high" if e.kind == "1d" else "inflow_other", "check", f"The flood into the reservoir has the peak that HEC-HMS gives, but {percent(math.expm1(v))} more water in all: about {cfs(more)} come in all the time "
                    "on top of the storm.", 0.85, ("storm.volume_vs_hms", "flow.dam_start_share"), has=more, expected=0.0, factor=math.exp(v))
    elif not math.isfinite(q) and "peak_cfs" in above and into is not None:  # a sunny day: only the flood of the dams above
        want = above["peak_cfs"]
        r = math.log(max(float(into.max()), 1.0) / want)
        if abs(r) > 0.15:
            yield e.say("inflow_other", "wrong" if abs(r) > 0.25 else "check", f"The flood into the reservoir peaks at {cfs(float(into.max()))}. The breach of the dam above sends {cfs(want)} down to it.", 0.85, ("storm.peak_per_sqmi",),
                        has=float(into.max()), expected=want, factor=math.exp(r))
    elif not math.isfinite(q) and e("storm.creager") > 130 and into is not None:
        yield e.say("inflow_units", "check", f"The flood into the reservoir peaks at {cfs(float(into.max()))} from {e.known('sqmi'):g} square miles. No flood on record in the United States is that large for its drainage area (Creager's C = "
                    f"{e('storm.creager'):.0f}; about 100 is the envelope).", 0.75, ("storm.creager", "storm.peak_per_sqmi"), has=float(into.max()))
    if e("storm.runoff_in") - above.get("acft", 0.0) * 12 / (640 * max(e.known("sqmi"), 0.01)) > 50:
        yield e.say("inflow_units", "check", f"{e('storm.runoff_in'):.0f} inches of runoff from the whole drainage area flow into the reservoir. No storm in the United States brings that much.", 0.8, ("storm.runoff_in",))
    s, hms = e("sides.volume_vs_hms"), math.isfinite(e("sides.volume_vs_hms"))
    s = s if hms else e("sides.volume_vs_area")
    whose = "HEC-HMS gives them" if hms else "their drainage areas would give in this storm"
    if s < (-0.3 if hms else -2.3):
        yield e.say("side_missing", "check", f"The side streams below the dam bring in only {percent(math.exp(s))} of the water {whose}. Without their floods the valley is too dry before the dam's flood comes.", 0.9 if hms else 0.6,
                    ("sides.volume_vs_hms", "sides.volume_vs_area", "sides.area_vs_dam"), factor=math.exp(s))
    elif s > (0.3 if hms else 1.8):
        yield e.say("side_double", "check", f"The side streams below the dam bring in {times(s)} the water {whose}. They may be counted twice.", 0.9 if hms else 0.55, ("sides.volume_vs_hms", "sides.volume_vs_area", "sides.area_vs_dam"), factor=math.exp(s))
    if e.kind == "1d" and e.breaks and e("flow.least_share") > 0.1 and e("breach.happened") != 0:  # beside a dam that stands to the end every flow is large
        yield e.say("pilot_high", "note" if no_flood(e) else "wrong" if e("flow.least_share") > 0.2 else "check", f"The river runs with {cfs(float(e.x.peak * e('flow.least_share')))} all the time{' on top of what the storm brings' if e.x.storm else ''} to keep the model stable, {percent(e('flow.least_share'))} of the peak. HEC's rule is about 1%, and "
                    f"never above 10%: it makes the flood too high and too early. {no_flood(e)}".rstrip(), 0.85, ("flow.least_share", "flow.base_vs_mean"), has=float(e.x.peak * e("flow.least_share")), expected=0.01 * e.x.peak)


# ------------------------------------------------------------------ the ground, the mesh and the sections


def stays_in_the_bed(e: Exam) -> bool:
    """Whether this flood stays in a stream that is no wider than streams of its size are, as a storm does that the dam holds back. In West Virginia one of 53 cfs ran in a brook 20 to 34 ft wide.
    By the known drainage areas: the banks of a model can also stand far out on the plain."""
    from ..hec.ras_cover import bankfull_width_ft

    dam, reach, banks = e.c.known.get("dam") or {}, e.c.known.get("reach") or {}, np.asarray(e.c.along.get("channel", ()), float)
    sizes = [num(dam.get("sqmi")), *(num(x.get("sqmi")) for x in reach.get("streams") or () if num(x.get("mile")) <= num(reach.get("modeled_mi")))]
    return e("sections.channel_share") > 0.6 and sizes[0] > 0 and middle(banks) <= 2.0 * bankfull_width_ft(float(np.nansum(sizes)))


@rule
def roughness(e: Exam):
    n, r, gives, theirs = e("rough.n"), e("rough.vs_suggested"), "the land cover gives", against_fema(e.c)
    known = theirs == theirs  # FEMA's levels confirm its roughness, so a smaller difference counts
    if known:
        r, gives = theirs, "FEMA's model of this river has, as OpenEAP takes it over for a dam failure"
    elif stays_in_the_bed(e):
        r, gives = log(n, e.x.sug.get("channel_n")), "OpenEAP suggests for the channel that this flood stays in"
    want = n * math.exp(-r) if r == r else NAN
    if n < 0.012 or n > 0.35 or 1.9 < abs(r) < 2.7:
        yield e.say("n_slip", "wrong", f"Manning's n is {n:.3g} for the flood as a whole{f', {times(r)} the {want:.3g} that {gives}' if want == want else ''}. That looks like a decimal point in the wrong place: valleys lie between about 0.03 and 0.15.", 0.95,
                    ("rough.n", "rough.vs_suggested", "rough.back_n"), has=n, expected=want if want == want else 0.06)
    elif abs(r) > (0.14 if known else 0.42):
        yield e.say("n_low" if r < 0 else "n_high", "wrong" if abs(r) > (0.42 if known else 0.8) or n < 0.02 else "check" if known or abs(r) > 0.65 else "note", f"Manning's n is {n:.3g} for the flood as a whole, {times(r)} the {want:.3g} that {gives}. "
                    f"{'The water then runs too fast and too shallow.' if r < 0 else 'The water then runs too slowly and too deep, and the arrival times come out too late.'}", 0.9 if known else 0.7 if abs(r) > 0.6 else 0.6,
                    ("rough.n", "rough.vs_suggested", "travel.vs_water"), has=n, expected=want)


@rule
def one_roughness(e: Exam):
    """The stream and the ground beside it with the same n, or the wrong way round."""
    m, a, c = e.c.mesh, e.c.along, e("sections.n_contrast")
    lowest, low, n, high = (num(m.get(k)) for k in ("n_01", "n_10", "n_50", "n_90"))
    every, creek = high - low < 5e-4 and not lowest < n - 5e-4, num(e.x.sug.get("channel_n"))  # in a valley full of woods the stream still has its own
    # the 2D area's own value, and no smoother ground at all: the stream has it too. Some ground can be rougher, as OpenEAP has it right below a dam
    most = abs(n - num(m.get("default_n"))) < 5e-4 and lowest > n - 5e-4 and not n < 1.1 * creek
    if e.kind == "2d" and (every or most) and num(m.get("wet_cells")) > 50 and (e.c.known.get("chosen") or {}).get("n_by") != "one":
        r = e("rough.vs_suggested")
        yield e.say("n_default", "check" if e.x.sug else "note", f"{'All' if every else 'Most'} of the ground that the flood covers has one Manning's n, {n:.3g}{'' if every else ', and none has less'}: the stream, the fields and the woods alike."
                    + (" It is what HEC-RAS takes where no land cover belongs to the geometry." if abs(n - num(m.get("default_n"))) < 5e-4 else "")
                    + (f" With the land cover the flood as a whole had {n * math.exp(-r):.3g}." if abs(r) > 0.05 else ""), 0.9, ("rough.n", "rough.vs_suggested"), has=n, expected=n * math.exp(-r) if r == r else None)
    if e.kind == "1d" and c < SWAPPED:
        creek, beside = (middle(np.asarray(a.get(k, ()), float)) for k in ("n_channel", "n_beside"))
        yield e.say("n_swapped", "wrong" if e.x.sug and c < 2 * SWAPPED else "check", f"Manning's n is {creek:.3g} in the stream and only {beside:.3g} on the ground beside it. In nearly every valley it is the other way round: water runs more easily in a stream than "
                    "through grass, brush and trees. The two may have been exchanged.", 0.85, ("sections.n_contrast",), has=creek, expected=beside)


MANY_TIMES = 4.0  # the size that OpenEAP suggests. Up to 3.75 times it, unaltered runs of the lab said the same as those with small cells
DEEP_EDGE = 0.8  # of the flood's own depth. At unaltered models up to 0.75, where the mesh ends in the valley of a larger river


def flood_depth(c: Case) -> float:
    """How deep the flood runs over the bed of the stream, at half of its way at least."""
    top, bed = (np.asarray(c.along.get(k, []), float) for k in ("top", "bed"))
    return middle(top - bed) if len(top) and len(top) == len(bed) else NAN


@rule
def mesh(e: Exam):
    m = e.c.mesh
    if e.kind != "2d":
        return
    a, cell = e("cells.across"), num(m.get("cell_ft"))
    if a < 3.0 and e.flood == "sunny_day" and cell <= 1.05 * RS.CELLS[0]:  # 34 cfs below a dry dam in South Carolina, 6 ft wide: the same model written again would have the same cells
        yield e.say("cells_coarse", "check", f"The sunny-day flood is only about {max(a * cell, 1.0):.0f} ft wide over half of its way, and {cell:g} ft is the smallest cell that OpenEAP lays. So its levels and times are rough: at two real dams "
                    "a flood of two or three cells came out 1 to 3 ft too low. It matters where somebody lives right beside the stream.", 0.75, ("cells.across", "cells.vs_suggested", "cells.vs_height"), has=cell, least=1.0)
    elif a < 3.0:  # 2.3 and 2.8 cells across at two real dams: half of the way 1.4 and 2.0 ft too low, against 6.6 and 3.8
        yield e.say("cells_coarse", "wrong" if a < 1.5 else "check", f"The flood is only {a:.1f} cells wide over half of its way ({cell:,.0f} ft cells); HEC asks for five to seven. Water then jumps from cell to cell over ground it should run "
                    "around, and comes out too low: by 1 to 3 ft at two real dams where the same flood was run again with small cells.", 0.75,
                    ("cells.across", "cells.vs_suggested", "cells.vs_height"), has=cell, expected=max(cell * a / RS.ACROSS, 10.0))
    elif (far := e("cells.vs_suggested")) > math.log(MANY_TIMES):  # only known for a model that OpenEAP made
        want = cell * math.exp(-far)
        yield e.say("cells_coarse", "check", f"The cells are {cell:,.0f} ft wide, {times(far)} the {want:,.0f} ft that OpenEAP suggests here. {f'The flood is {a:.0f} of them wide, which is enough for its size. But the' if a == a else 'The'} stream, narrow places and the openings of roads "
                    "then lie inside of a cell. At a dam in Wisconsin cells six times as wide left the flows within 3%, and beside open roads the water came out up to 4 ft too low.", 0.6,
                    ("cells.vs_suggested", "cells.across"), has=cell, expected=want)
    w, d = e("edge.wet_share"), num(m.get("edge_deepest_ft"))
    deep = w > 0.05 and d > max(DEEP_EDGE * flood_depth(e.c), 5.0)  # a short piece of it, where the flood runs along the edge
    if w > 0.09 and d > 1.5 or deep:
        yield e.say("mesh_narrow", "wrong" if w > 0.16 and d > 3 else "check", f"Water stands against the edge of the 2D area along {percent(w)} of it, up to {ft(d)} deep{', about as deep as the flood itself' if deep else ''}. "
                    "It would spread further than the model lets it.", 0.8, ("edge.wet_share", "edge.deepest"),
                    [Place(f"{ft(float(q[2]) if len(q) > 2 else d)} deep at the edge", x=float(q[0]), y=float(q[1])) for q in (m.get("edge_at") or [])[:5] if isinstance(q[0], (int, float))], has=d)


@rule
def cross_sections(e: Exam):
    m = e.c.mesh
    if e.kind != "1d":
        return
    w, d = e("edge.wet_share"), num(m.get("edge_deepest_ft"))
    if w > 0.08 and d > 0.5:
        at = m.get("edge_at") or []
        theirs = bool(at) and str(at[0][0]) in e.fema()
        yield e.say("sections_narrow", "wrong" if w > 0.2 and d > 2 else "check", f"At {int(m.get('edge_wet') or 0)} of {int(m.get('edge_cells') or 0)} cross sections the water stands higher than the section's end, by up to {ft(d)}. HEC-RAS then puts a glass wall there, and "
                    f"the water comes out too deep. The worst: river station{'s' if len(at) > 1 else ''} {', '.join(str(q[0]) for q in at[:4])}."
                    + (" FEMA drew its cross sections for the 100-year flood. OpenEAP has already made their ends longer where the ground and the cross sections beside them left room." if theirs else ""), 0.85, ("edge.wet_share", "edge.deepest"),
                    has=d, fema=1.0 if theirs else None)
    r, odd = e("sections.length_vs_line"), m.get("length_odd")
    if abs(r) > 0.2:
        yield e.say("lengths_wrong", "wrong", f"The reach lengths between the cross sections are {times(r) if r > 0 else f'only {percent(math.exp(r))}'} as long as the river line between them. They add up to {num(m.get('path_ft')) / MILE:.2f} miles, "
                    f"and the line is {num(m.get('line_ft')) / MILE:.2f} miles long." + (" That is the factor between feet and meters." if abs(abs(r) - 1.188) < 0.08 else ""), 0.95, ("sections.length_vs_line",),
                    has=num(m.get("path_ft")), expected=num(m.get("path_ft")) / math.exp(r), factor=math.exp(r))
    elif odd:
        rs, has, real = odd
        theirs = abs((e.fema().get(str(rs)) or [NAN] * 4)[-1] - has) < 1.0  # in South Carolina FEMA's file has a section 10 ft below one whose length still goes to the next but one, 200 ft away
        yield e.say("lengths_wrong", "note" if theirs else "wrong" if has < real else "check", ("FEMA's own model has it so. " if theirs else "") + f"At river station {rs} the reach length to the next cross section is {has:,.0f} ft, "
                    + (f"but the straight way there is {real:,.0f} ft. No river is shorter than that." if has < real else f"but along the river line it is {real:,.0f} ft." if m.get("line_ft") is not None else f"but by the river stations and by the river line it is {real:,.0f} ft at most."), 0.9 if has < real else 0.7,
                    ("sections.length_odd",), has=has, expected=real, factor=has / real)
    room, q = e("sections.room"), m.get("room")
    if abs(room) > ROOM_OFF:
        more, qp = room > 0, np.asarray(e.c.along.get("q_peak", ()), float)
        # What the valley leaves of a flood on its way, to the power of the room for it. At ten dams run with the old lengths and with the right ones this told the change of the design flood within a few percent.
        # Of a flood that a closed road stops there is hardly anything left, whatever the room is
        left = float(qp[qp >= 0.1 * qp[0]].min() / qp[0]) if len(qp) and qp[0] > 0 else NAN
        off = 1.0 - left ** abs(math.expm1(room))
        here = "" if not off < 1.0 else f", here by up to about {percent(off)}" if off >= 0.01 else ", here by less than 1%"
        fitted = bool(e.x.sug) and e.x.flood == "sunny_day"  # one geometry for all floods, and OpenEAP fits its lengths to the design flood
        yield e.say("room_between", "note" if off < ROOM_MATTERS or fitted else "check", f"Between its cross sections the model holds {percent(abs(math.expm1(room)))} {'more' if more else 'less'} of the flood than the ground between their lines on the map has room for: "
                    f"{q['model_acft']:,.0f} and not {q['ground_acft']:,.0f} acre-feet at the highest water. HEC-RAS multiplies the flow areas with the reach lengths on both sides of the channel, and these are "
                    f"{'longer' if more else 'shorter'} than the ground between the sections. The {'more' if more else 'less'} of a flood the valley holds, the {'smaller and later' if more else 'larger and earlier'} it comes farther down{here}. "
                    f"The largest difference is between river stations {q['most_at'][0]} and {q['most_at'][1]}: {q['most_acft'][0]:,.0f} and not {q['most_acft'][1]:,.0f} acre-feet."
                    + (" OpenEAP fits the lengths to the design flood, and this smaller flood fills other parts of the ground." if fitted else ""), 0.8, ("sections.room",),
                    has=q["model_acft"], expected=q["ground_acft"], factor=math.exp(room))
    scale = num(m.get("map_scale"))
    if scale > 0:
        about = float(f"{max(scale, 1 / scale):.2g}")
        yield e.say("no_map", "note", f"The model is drawn as a sketch and not on a map: the drawing is about {about:,.0f} times {'smaller' if scale < 1 else 'larger'} than the cross sections' own stations say. "
                    "HEC-RAS computes the same flood from it. But the flood can't be laid on a map, and the reach lengths can't be checked against the river.", 0.95, (), has=scale, expected=1.0)
    g, v = e("sections.gap_vs_samuels"), e("sections.vs_suggested")
    if (g > 1.0 or v > 0.6) and not abs(r) > 0.2:
        cell, seen = num(m.get("cell_ft")), ("sections.gap_vs_samuels", "sections.vs_suggested", "sections.gap_widths")
        small = v < 0.4  # as close as the largest flood asks for, and this one is smaller: its Samuels limit is short, but little comes of it
        if small and g > 1.6 and v > 0.15:
            yield e.say("sections_sparse", "check", f"The cross sections are {cell:,.0f} ft apart, {times(v)} the {cell * math.exp(-v):,.0f} ft that OpenEAP takes at most. For a flood as small as this one HEC's rule (Samuels) names {cell * math.exp(-g):,.0f} ft. "
                        "Between sections that far apart a short flood runs out into a long, low wave: at two dams in the Carolinas only a quarter and 40% of its flow came to a place six miles down.",
                        0.65, seen, has=cell, expected=cell * math.exp(-v))
        elif len(whole := e.fema()) > 0.5 * len(rs := e.c.mesh.get("path_rs") or ()) and set(whole) <= set(rs):  # the user has no closer ones, and a survey is worth more than a rule of thumb
            yield e.say("sections_sparse", "note", f"The cross sections are {cell:,.0f} ft apart, as in FEMA's own model. For a dam failure HEC's rule (Samuels) asks for about {cell * math.exp(-max(g, 0.0)):,.0f} ft or less here. "
                        "The steep front of the flood gets flattened a little between sections that far apart.", 0.6, seen, has=cell, expected=cell * math.exp(-max(g, 0.0)))
        elif small:
            yield e.say("sections_sparse", "note", f"The cross sections are {cell:,.0f} ft apart. That is close enough for the largest flood. For this smaller one HEC's rule (Samuels) names {cell * math.exp(-g):,.0f} ft. "
                        "It matters little: at four dams closer sections, down to a third of the distance, changed the peak flow by less than 20% and the water level by less than 1.5 ft at nine places in ten.",
                        0.4, seen, has=cell, expected=cell * math.exp(-g))
        else:
            want = cell * math.exp(-max(g, v)) if g > 1.0 else cell * math.exp(-v)
            if g > 0:
                far = f". For this depth and slope HEC's rule (Samuels) asks for about {cell * math.exp(-g):,.0f} ft or less. A steep flood wave gets flattened between them."
            else:
                far = f", {times(v)} the {cell * math.exp(-v):,.0f} ft that OpenEAP takes at most."
                if g == g:
                    far += f" HEC's rule (Samuels) allows up to {cell * math.exp(-g):,.0f} ft for this depth and slope, but it does not look at how fast a flood rises."
                far += " The steep front of a dam failure's flood gets flattened between sections that far apart."
            yield e.say("sections_sparse", "check", f"The cross sections are {cell:,.0f} ft apart{far}", 0.7, seen, has=cell, expected=want)
    c, river = e("sections.channel_share"), e("sections.river_share")
    if c > 0.6 and (e.x.sug or not river > 0.5) and not stays_in_the_bed(e):  # in a model that OpenEAP did not make: a river that fills more than half of it before the flood is that wide, and the flood stays in it
        theirs = e.banks_of_fema()
        yield e.say("banks_wide", "note" if theirs else "check" if c < 0.85 else "wrong", f"The bank stations take in {percent(min(c, 1.0))} of the flooded width"
                    + (f", and before the flood the river fills {percent(river) if river >= 0.01 else 'less than 1%'} of that" if river == river else "")
                    + (". FEMA's own model has them there, and this flood is not much wider than the stream." if theirs else ". So the whole valley floor counts as channel and gets the channel's n and velocity."), 0.85, ("sections.channel_share", "sections.river_share", "sections.n_contrast"), has=c)
    q = m.get("behind")
    if q and not e.x.sug and q["rise_ft"] >= 1.0 and q["ridge_ft"] >= 0.5:  # in its own model OpenEAP has followed the water over the ground
        yield e.say("behind_ridge", "check", f"From river station {q['rs'][0]} to {q['rs'][1]}, at {q['many']} cross sections in a row, low ground on the {q['side']} is under water in the model although a ridge between it and the "
                    f"stream stands {ft(q['ridge_ft'])} over the highest water, up to {ft(q['highest_ft'])}. A cross section has one water level over its whole width, so HEC-RAS lets {percent(q['share'])} of the flow run there. "
                    f"Without it the water would stand about {ft(q['rise_ft'])} higher along the stream, and come sooner further down. "
                    + ("By the cross sections the water can come in only at the lower end, where it stands still. Is there another way in, such as a gap in the ridge?" if q["below"] else
                       "The cross sections show no way in. Is there one, such as a gap in the ridge?"), 0.8, (),
                    [e.place(q["first"], all=True), e.place(q["last"], all=True)], has=q["share"], expected=0.0)
    q = m.get("switches")
    if q and q["gain"] >= 0.3 and (not e.c.finished or (q["steps"] >= 10 and num(q.get("error_ft")) > 0.5)):  # there, not somewhere else in the run
        up, level = e.c.finished or not q["falls"], f"{q['level_ft']:,.1f} {q['unit']}"
        what = f"{q['wide_ft']:,.0f} ft of ground {'behind a levee' if q['levee'] else 'in an ineffective area'}"
        yield e.say("still_switches", "check", (f"HEC-RAS did not settle at or beside river station {q['rs']}. When the water there passes {level}, {what} begins to carry flow" if e.c.finished else
                    f"When HEC-RAS broke off, the water at river station {q['rs']} was just {'rising' if up else 'falling'} past {level}. At that level {what} {'begins to carry' if up else 'stops carrying'} flow")
                    + f" with its whole depth of {ft(q['deep_ft'])}, so what the cross section can carry {'grows' if up else 'shrinks'} by {percent(q['gain'] if up else q['gain'] / (1 + q['gain']))} from one moment to the next.",
                    0.75, (), [e.place(q["at"], all=True)], has=q["gain"], expected=0.0)
    drop, wide = e("valley.drop_most"), e("valley.drop_widens")
    if drop > 0.4 and wide > 1.0:
        a = e.c.along
        q = np.maximum(a["q_peak"], 1.0)
        lost = np.where(e.x.calm[1:] & (q[:-1] > 0.05 * e.x.peak), 1 - q[1:] / q[:-1], 0.0)
        i = int(lost.argmax())
        if not _ponds(e, i):  # what a closed road holds back is no plain: flood_stopped asks about it
            yield e.say("wide_plain_1d", "check", f"Between {e.at(i)} and {e.at(i + 1)} the peak falls from {cfs(q[i])} to {cfs(q[i + 1])}, where the water gets {times(wide)} as wide ({a['width'][i]:,.0f} to {a['width'][i + 1]:,.0f} ft). A cross section has one water "
                        "level over its whole width, so 1D fills the plain at once and loses the flood. A 2D model lets it run out over the plain.", 0.8, ("valley.drop_most", "valley.drop_widens"), [e.place(i), e.place(i + 1)])
    a, w = e.c.along["q_peak"], e("start.wave")
    if w > 0.1:
        first = start_wave(e.x, e.c)
        later = np.abs(e.c.flow)[e.x.t - e.x.t[0] > 1 / 6].max(axis=0)
        share = first / np.maximum(later, 0.1 * e.x.peak)
        i = int(np.argmax(share >= 0.7 * share.max()))  # where it begins
        low = float(np.abs(e.c.flow)[e.x.t - e.x.t[0] <= 1 / 6, i].max() - first[i])
        after = no_flood(e) or ("Peaks and arrival times further down can be that wave's." if w > 0.2 else "The dam's flood is much larger, so only the first hours show that wave.")
        yield e.say("start_jump", "note" if no_flood(e) else "wrong" if w > 0.5 else "check" if w > 0.2 else "note", f"At {e.at(i)} the river starts with {cfs(low + float(first[i]))} and falls to {cfs(low)} within the first hour, before the dam's flood gets there. "
                    f"HEC-RAS guessed the water too high at the start, and that water runs down the valley as a flood of its own. {after}", 0.9, ("start.wave",), [e.place(i)], has=low + float(first[i]), expected=low)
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
    theirs, bed = e.beds_of_fema(), np.asarray(e.c.along.get("path_channel", e.c.along["path_bed"]), float)
    theirs = {i for i in theirs if {i - 1, i + 1} <= theirs}
    for but in (theirs, ()) if theirs else ((),):  # first those that are not as FEMA's own model has them
        off, i, road = odd_section(e.c, but=but)
        deep = 0.0
        if e.c.level.size and 0 < i < len(bed) - 1:  # a deep river has holes and bars of its own: 8 ft in 25 ft of water in HEC's examples of dams on the Mississippi
            deep = float(np.interp(e.c.along["path_s"][i], e.c.s, e.c.level[0])) - max(bed[i - 1], bed[i + 1])
        if abs(off) <= max(10.0 if road else 6.0, 0.06 * e.H, 0.5 * deep):  # in unaltered models of 42 real dams none stood out by more than 3 ft, and beside a road 5 ft, but for a mill yard over a creek
            continue
        deep = float(np.median(e.c.along["path_top"] - e.c.along["path_bed"]))
        yield e.say("section_spike", "note" if theirs and not but else "wrong" if off > 0.5 * deep else "check", f"The bed of the cross section at {e.at(i, all=True)} lies {ft(abs(off))} {'higher' if off > 0 else 'lower'} than at both of its "
                    "neighbours. " + ("It stands across the river like a dam and holds the flood back." if off > 0 else "The river falls into that hole and has to climb out of it, which can upset the solution.")
                    + (" FEMA's own model has it so." if theirs and not but else " A digit typed wrong does that, or a section surveyed on another datum"
                       + (", or a section where something covers the stream in the terrain: a farm road over a culvert, a footbridge, the yard of a mill." if off > 0 else ".")), 0.85, ("ground.odd_section",), [e.place(i, all=True)], has=off)
        return


@rule
def creek_of_fema(e: Exam):
    """FEMA's cross sections are surveyed down to the bed, and the lidar sees the water. Whoever takes the sections' ground from a terrain again loses the bed, and nothing in HEC-RAS says so."""
    have, bed = e.fema(), np.asarray(e.c.along.get("path_channel", ()), float)
    off = {i: float(bed[i] - have[rs][0]) for i, rs in enumerate(e.c.mesh.get("path_rs") or ()) if rs in have and i < len(bed)}
    high = {i: v for i, v in off.items() if v > BED_GONE[1]}
    v = np.array(list(high.values()))
    if len(high) >= max(BED_GONE[0] * len(off), 3) and v.max() < BED_GONE[2] and (len(high) < len(off) or np.ptp(v) > SAME_SHIFT_FT):  # all of them by the same: another datum
        i = max(high, key=high.get)
        yield e.say("creek_filled", "wrong", f"At {len(high)} of the {len(off)} cross sections of FEMA's model the bed of the stream lies higher than in FEMA's file, by {ft(middle(v))} in the middle and {ft(high[i])} at {e.at(i, all=True)}. FEMA's sections were "
                    "surveyed down to the bed. The lidar sees only the water, so the bed gets lost when the sections take their ground from a terrain again, as with \"Elevation Profiles from Terrain\" in RAS Mapper. The stream then carries less, and the water "
                    "stands too high. FEMA's published levels no longer confirm this model.", 0.95, ("rough.back_ratio",), [e.place(i, all=True)], has=middle(v), expected=0.0)


@rule
def road_tables(e: Exam):
    for q in e.c.mesh.get("roads") or []:
        i = int(np.argmin(np.abs(e.c.s - q["s_ft"]))) if len(e.c.s) else 0
        at, most, flow = f"river station {q['rs']} ({e.mile(q['s_ft']):.2f} miles below the dam)", q["table_cfs"], q["flow_cfs"]
        if q["step"]:
            lo, hi, level, over = q["step"]
            small, past, above, off = hi < SMALL_FLOW * flow, table_passes(e.c, q), over_step(e.c, q), min(q.get("off_ft", over), over_below(e.c.level, i) if e.c.level.ndim == 2 else over)
            yield e.say("road_table_step", "note" if past or off < TOO_HIGH_FT else "wrong" if off > 2 else "check", f"HEC-RAS's table for the road at {at} holds the water above it at {level:.1f} ft for every flow from {cfs(lo)} to {cfs(hi)}, "
                        f"and {cfs(lo)} stands about {ft(over)} lower by the points around it. HEC-RAS solved one point too high and carried it on."
                        + ("" if past else f" The flood there reaches {cfs(flow)}, right below that. HEC-RAS draws straight up to the wrong level from the last right point of the table, so the water above the road stands up to {ft(off)} too high, "
                           "and what is held back there keeps the flow from growing past it." if flow <= lo else f" The flood there reaches {cfs(flow)}, so the water above the road stands up to {ft(off)} too high.")
                        + (f" The flood there reaches {cfs(flow)}, so only the water that stands above the road before the flood comes is too high." if small else
                           (f" The flood there reaches {cfs(flow)}, where the table is right again," if flow > 1.1 * hi else
                            f" The highest water of this flood stands {ft(above)} above that, because the water below the road backs it up,")
                           + " and the water that is held back before that is less than 2% of the flood. Its highest level stays right." if past else ""), 0.9, ("roads.table_over",), e.road(q), has=level, expected=level - over)
        if flow > most > 0:
            yield e.say("road_table_short", "wrong", f"HEC-RAS's table for the road at {at} ends at {cfs(most)}, and {cfs(flow)} came to it. Past its end HEC-RAS guesses the water above the road, and the run often turns unstable there.", 0.9,
                        ("roads.table_room",), e.road(q), has=most, expected=flow)


@rule
def road_part(e: Exam):
    road = lambda q: f"the road at river station {q['rs']} ({e.mile(q['s_ft']):.2f} miles below the dam)"  # noqa: E731
    for q in (q for q in e.c.mesh.get("roads") or () if q.get("shut")):
        s = q["shut"]
        yield e.say("road_part", "wrong", f"HEC-RAS lets hardly any water over {road(q)}, however high the flood stands above it. The highest water of this run stands {ft(s['over_ft'])} over the lowest point of the road, and HEC-RAS's table for that road "
                    f"holds {cfs(s['table_cfs'])} there. By the weir formula the road's crest lets {cfs(s['crest_cfs'])} over. So the water above that road stands far too high, and the places below it get only a small part of the flood. Do not go by this "
                    "run, neither above that road nor below it.", 0.95, ("roads.part",), e.road(q), has=s["table_cfs"], expected=s["crest_cfs"])
    high, q = part_of_road(e.c)
    if high >= PART_HIGH_FT:
        p, at = q["part"], road(q)
        yield e.say("road_part", "check", (f"HEC-RAS counts only {p['ft']:,.0f} ft of {at}, and the flood runs over {p['whole_ft']:,.0f} ft of it." if p["ft"] < 0.95 * p["whole_ft"] else  # as long, but higher
                                           f"The flood runs over {p['whole_ft']:,.0f} ft of {at}, and HEC-RAS counts a part of that as if the road stood higher there.")
                    + " HEC-RAS works out the flow over a road with its upper line and with its lower line, each only as far as its own cross section reaches, and where the ground beside it is ineffective only above that ground's level. It takes the "
                    f"smaller one. At the highest water that is {cfs(p['cfs'])}. The whole road would let {cfs(p['whole_cfs'])} over, or the same flood with the water {ft(high)} lower.", 0.85, ("roads.part",), e.road(q),
                    has=p["cfs"], expected=p["whole_cfs"])


@rule
def fall_under_road(e: Exam):
    """In 1D, where the stream falls steeply under a road: the level that HEC-RAS writes above the road, and the pond that its solver has there."""
    worst = max((q for q in e.c.mesh.get("roads") or () if q.get("under")), key=lambda q: (q["under"]["high_ft"] > POND_HIGH_FT, q["under"]["pond_ft"] - q["under"]["written_ft"]), default=None)
    if worst is None:
        return
    u = worst["under"]
    off, high = u["pond_ft"] - u["written_ft"], u["high_ft"]
    falls = f" The stream's bed falls {ft(u['falls_ft'])} under this road, and there HEC-RAS 6.6 writes a level between the pond and the water below the road." if u["falls_ft"] > 1.0 else ""
    yield e.say("fall_under_road", "check" if high > POND_HIGH_FT else "note", f"Right above the road at river station {worst['rs']} ({e.mile(worst['s_ft']):.2f} miles below the dam) HEC-RAS writes {ft(off)} less water than stands there: its finite volume "
                f"solver has the pond at {u['pond_ft']:,.1f} ft, and the cross section got {u['written_ft']:,.1f} ft.{falls} OpenEAP goes by the pond. HEC-RAS's own maps and profiles show the lower level."
                + (f" The pond itself stands {ft(high)} higher than {cfs(u['flow_cfs'])} over this road need by HEC-RAS's own table of it, so the solver holds back more water than the road does, and the flood further down can be too small." if high > POND_HIGH_FT else ""), 0.9, (), e.road(worst),
                has=u["written_ft"], expected=u["pond_ft"])


@rule
def held_above_a_fall(e: Exam):
    """In 1D, where the ground falls steeply and no road or dam stands there: the pond that the finite volume solver holds above the fall."""
    there = sorted(e.c.mesh.get("falls") or (), key=lambda q: -q["high_ft"])
    if not there:
        return
    worst, way = there[0], np.asarray(e.c.along["path_s"], float)
    more = f" The same happens at {len(there) - 1} more place{'s' if len(there) > 2 else ''}, less there." if len(there) > 1 else ""
    yield e.say("fall_held_high", "check", f"Above river station {worst['rs']} ({e.mile(worst['s_ft']):.2f} miles below the dam) the water stands {ft(worst['high_ft'])} higher than this flow needs. Right below it the ground falls "
                f"{ft(worst['drop_ft'])}, and HEC-RAS's 1D finite volume solver holds the water up above such an edge without a message. The depths there are too large by about as much, and a small flood can stop at such a place.{more}",
                0.85, (), [e.place(int(np.argmin(np.abs(way - q["s_ft"]))), all=True) for q in there[:5]], has=worst["high_ft"], expected=0.0)


@rule
def ground(e: Exam):
    m = e.c.mesh
    pit, spike = num(m.get("small_hollow_ft")), num(m.get("spike_ft"))
    if e.kind == "2d" and (pit > max(0.45 * e.H, 12) or spike > max(0.9 * e.H, 30)):
        deep = pit > max(0.45 * e.H, 12)
        there = e.beside(m.get("small_hollow_xy" if deep else "spike_xy"))
        at = f", {there[0].says}" if there else ""
        yield e.say("terrain_holes", "check", (f"There is a hole {ft(pit)} deep and only a few cells wide in the ground that the flood covers{at}" if deep else f"A few cells stand {ft(spike)} above the ground around them{at}")
                    + ". Real ground seldom looks like that: missing lidar data or a bridge left in the terrain does.", 0.65, ("ground.small_hollow", "ground.spike", "ground.small_hollows"), there, has=pit if deep else spike)


@rule
def beside_the_river(e: Exam):
    q = e.c.mesh.get("beside") or {}
    off = math.hypot(num(q.get("east_ft")), num(q.get("north_ft")))
    if geometry.lies_beside(q):
        yield e.say("terrain_shifted", "wrong" if q["lower_ft"] > 3 * geometry.LOWER_FT and q["least_ft"] > 2 * geometry.LEAST_FT else "check", f"The ground in the model seems to lie about {off:,.0f} ft too far {toward((0.0, 0.0), (q['east_ft'], q['north_ft']))}. "
                    f"Under the stream, as the stream map and the lidar have it, the lowest ground of the cells {'stands ' + ft(q['high_ft']) + ' above the streambed' if q['high_ft'] > 0.5 else 'is not the lowest around'}. With the ground moved back it "
                    f"would lie {ft(q['lower_ft'])} lower on average, and lower all along the way.", 0.85, (), has=off, expected=0.0, lower=q["lower_ft"])


@rule
def the_same_ground(e: Exam):
    q = e.c.mesh.get("copied") or {}
    many = q.get("last", 0) - q.get("first", 0) + 1
    if many < ALIKE or many < MANY_ALIKE and q["ft"] < ALIKE_FT:
        return
    ground = np.array([(x["mile"], x["ground_ft"]) for x in e.x.reach.get("sections") or () if x.get("ground_ft") is not None], float).reshape(-1, 2)
    path, down = np.asarray(e.c.along["path_s"], float), q["down_ft"]
    falls = -float(np.diff(np.interp([e.mile(path[q[k]]) for k in ("first", "last")], *ground.T))[0]) if len(ground) > 1 else NAN
    much = many >= MANY_ALIKE or q["ft"] > 0.15 * path[-1]
    yield e.say("sections_copied", "wrong" if e.x.sug else "check" if much else "note", f"From river station {q['rs'][0]} to {q['rs'][1]}, {many} cross sections in a row have the same ground, point by point"
                + (f", and the last lies {ft(abs(down))} {'lower' if down > 0 else 'higher'} than the first" if abs(down) > 0.05 else ", at the same level") + f". They stand for {q['ft']:,.0f} ft of the river"
                + (f", and the streambed falls {ft(falls)} on that way" if falls > 1.0 and abs(falls - down) > 1.0 else "") + ". No valley repeats itself like that. They look like copies of one section, so the model doesn't know the ground there.",
                0.9, (), [e.place(q["first"], all=True), e.place(q["last"], all=True)], has=float(many), expected=1.0)


@rule
def nothing_beside(e: Exam):
    q = e.c.mesh.get("still") or {}
    if q and q["share"] > STILL and q["many"] > 0.5 * q["of"]:
        theirs = e.still_in_fema(q.get("at") or [])  # a small flood below an Ohio dam (OH00515) stays under the rims that FEMA set for its own
        yield e.say("plain_ineffective", "note" if theirs else "wrong" if e.x.sug else "check", f"At {q['many']} of {q['of']} cross sections the model lets no water flow beside the stream's own channel. "
                    + (f"FEMA's own model has it so: that ground lies behind a rim or a levee, and this flood stays below its top. If the water gets there in fact, the ground carries {percent(q['carries'])} of the flood, and the water stands lower than "
                       "in the model." if theirs else f"All of that ground is marked as ineffective, or lies behind a levee, up to a level that the flood doesn't reach. It would carry {percent(q['carries'])} of the flood. So the stream has to carry "
                       "everything, and the water in the model stands too high."), 0.85, (), has=q["share"], expected=0.0)


# ------------------------------------------------------------------ the downstream end


@rule
def outlet(e: Exam):
    if e.kind == "2d" and e("outlet.ways_out") == 0 and not e.c.mesh.get("tied"):  # a plain behind a levee gives its water back to the river
        yield e.say("no_outlet", "wrong", "Nothing lets the water out at the downstream end of the 2D area. HEC-RAS says nothing about it; the flood piles up there as behind a dam.", 0.97, ("outlet.ways_out", "outlet.depth_vs_above"))
        return
    s = e.c.ends.get("shut") or {}
    if s.get("share", 0.0) > 0.25 and s["deep_ft"] > 0.5:
        most = s["share"] > 0.5 and s["deep_ft"] > 1.0
        yield e.say("outlet_shut", "wrong" if most else "check", f"The downstream end holds the water at {s['level_ft']:.1f} ft, but the ground stands higher along {s['shut_ft']:,.0f} of the {s['of_ft']:,.0f} ft of it "
                    f"that the flood reaches. HEC-RAS lets no water out there, though the flood stands {ft(s['deep_ft'])} deep on that ground, and says nothing about it. "
                    f"{'The valley fills up behind it as behind a dam' if most else 'The rest has to pass through the lower parts, so the water backs up'}.", 0.95 if most else 0.8, ("outlet.shut", "outlet.shut_deep"),
                    has=s["level_ft"], expected=s["ground_ft"])
    r, g = e("outlet.vs_valley"), e("outlet.vs_suggested")
    k = g if math.isfinite(g) else r
    if abs(r) > 1.7 and (not math.isfinite(g) or abs(g) > 1.2):
        s = math.exp(e("outlet.slope"))
        yield e.say("outlet_steep" if r > 0 else "outlet_flat", "check", f"The slope at the downstream end is {s:.2g}, {times(r)} the valley's own slope there ({s * math.exp(-r):.2g}). "
                    f"{'The water runs off too fast and too shallow' if r > 0 else 'The water backs up and gets too deep'} near the end of the model.", 0.8, ("outlet.vs_valley", "outlet.vs_suggested", "outlet.water_slope", "outlet.depth_vs_above"), has=s,
                    expected=s * math.exp(-k))
    yield from held_there(e)
    if e("sides.peak_d") > 1.0 and e.breaks:
        q = float(e.x.side_peak[-1])
        i = int(np.flatnonzero(e.x.side_peak > e.x.peak)[0]) if (e.x.side_peak > e.x.peak).any() else len(e.c.s) - 1
        yield e.say("river_governs", "note", f"From {e.at(i)} on, the floods of the side streams ({cfs(q)}) are larger than the dam's ({cfs(e.x.peak)}). The water there is the river's own flood; compare the run with the dam holding to see what the failure adds.", 0.9,
                    ("sides.peak_d",), [e.place(i)])


def held_there(e: Exam) -> Iterator[Finding]:
    """A level that is given at the lower end of a 1D model where OpenEAP knows of no water that could hold it, against the level that the flood has there on the valley's slope."""
    q, reach = e.c.ends.get("held"), e.x.reach
    end = num(reach.get("modeled_mi"))
    if not q or not reach.get("sections") or any(num((reach.get(k) or {}).get("mile")) < end + 1.0 for k in ("river_end", "large_river")):
        return
    needs, over = q["normal_ft"] - q["bed_ft"], q["level_ft"] - q["normal_ft"]
    if abs(over) > max(2.0, 0.3 * needs):
        far = min(over / q["slope"], float(e.c.along["path_s"][-1])) / MILE
        yield e.say("end_level", "wrong" if abs(over) > max(5.0, needs) else "check", f"The lower end of the model holds the water at {q['level_ft']:,.1f} ft, {ft(q['level_ft'] - q['bed_ft'])} above the streambed there. OpenEAP knows of no lake, sea or large river that would do "
                    f"that. By the slope of the valley the flood stands about {ft(needs)} deep there, at {q['normal_ft']:,.1f} ft. "
                    + (f"So the water backs up from the end, over as much as {far:.1f} miles, and stands too high there." if over > 0 else "So the water is pulled out of the model, and stands too low near its end."),
                    0.8, ("outlet.depth_vs_above",), [e.place(len(e.c.s) - 1)], has=q["level_ft"], expected=round(q["normal_ft"], 1))


@rule
def at_another_place(e: Exam):
    """The side streams bring what HEC-HMS gives them, and it comes into the river somewhere else. Only in 1D: a 2D area gets a side stream where its valley enters the mesh, which can lie abreast of a place far above its mouth."""
    each, has = from_the_sides(e.x), e.x.side_acft
    if e.kind != "1d" or not each or not len(has) or not has[-1] > 0 or not abs(e("sides.volume_vs_hms")) < 0.3:
        return
    mile = np.array([e.mile(s) for s in e.c.s])
    by = lambda m: np.array([sum(v for at, v in each if at <= x + m) for x in mile])  # noqa: E731
    early, late = (has - by(NEAR_MI)) / has[-1], (by(-NEAR_MI) - has) / has[-1]
    first = early.max() >= late.max()
    k = int((early if first else late).argmax())
    if max(early.max(), late.max()) > ELSEWHERE:
        yield e.say("side_at_first", "wrong" if max(early.max(), late.max()) > 2 * ELSEWHERE else "check", f"The side streams bring as much water as HEC-HMS gives them, but not at the right places. Down to {e.at(k)} the model gets {acft(has[k])} from them, "
                    f"and by the places where they join the river it would be {acft(by(NEAR_MI if first else -NEAR_MI)[k])}. {'So the river carries their floods where they have not joined it yet, and stands too high there' if first else 'So the river lacks their floods, and stands too low there'}.",
                    0.85, ("sides.volume_vs_hms",), [e.place(k)], has=float(has[k]), expected=float(by(NEAR_MI if first else -NEAR_MI)[k]))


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
        yield e.say("step_long", "note" if no_flood(e) else "wrong" if c > 2 * most or e("step.in_formation") < math.log(6) else "check", f"The computation interval of {every(step)} is too long: " + (f"the water crosses {c:.1f} cells in one step (Courant number; HEC's limit is 1 to 3)." if c > most else
                    f"the breach opens within {formed * 3600 / step:.0f} steps, and HEC asks for at least 20 while the flood rises.") + (f" {no_flood(e)}" if no_flood(e) else ""), 0.8, ("step.courant", "step.in_formation"), has=step, expected=step * min(most / 2 / c if c > most else 1, formed * 180 / step if few else 1))
    if e("plan.tolerance") > 0.05 or (e.kind == "2d" and e("plan.max_iterations") < 6):
        tries = f" or after {e('plan.max_iterations'):.0f} tries" if e("plan.max_iterations") < 6 else ""
        yield e.say("tolerance_loose", "check", f"HEC-RAS may stop looking for the solution of a step while it is still {e('plan.tolerance'):g} ft off{tries}. Its defaults are 0.01 ft and 20 tries.", 0.85,
                    ("plan.tolerance", "plan.max_iterations"), has=e("plan.tolerance"), expected=0.01)
    v, said = e("water.error_pct"), num(e.c.quality.get("volume_error_hec_pct"))
    early = 100 * abs(e("water.made_early"))
    cells = e.kind == "1d" and said != v and not math.isnan(said)  # counted in the cells of the finite volume solver: none of 568 unaltered runs made or lost half a percent there
    if v > (1.0 if cells else 2.0):
        late = early < 1.0 and v < 5.0 and not cells  # in 1D most of it comes from one place in the river, at the height of the flood
        yield e.say("volume_error", "note" if late else "wrong" if v > 10 else "check", f"HEC-RAS lost or made {v:.1f}% of the water ({acft(abs(num(e.c.quality.get('volume_error_acft'))))}). "
                    + (f"It was {early:.1f}% when the flood had left the dam. The rest came later, while the last water ran out between two levels that are almost the same, and changes neither the peaks nor the depths."
                       if late else "It is usually well under 1%."), 0.7, ("water.error_pct", "water.made_early"), has=v)
    off, fall = num(e.c.plan.get("sa_tol_ft")), pool_fall(e.x, step)
    if e.kind == "2d" and off > max(0.5 * fall, 1.5e-4) and v > 1.0:  # 0.0001 ft is as fine as it gets
        yield e.say("reservoir_tolerance", "check" if v > 2.0 else "note", f"HEC-RAS may leave the reservoir's level {off:g} ft off at the end of a computation step, and the reservoir falls by only {fall:.2g} ft in one. So it goes on "
                    f"without having balanced the step, and the errors add up: the valley got {v:.1f}% more or less water than the reservoir lost ({acft(abs(num(e.c.quality.get('volume_error_acft'))))}).", 0.85,
                    ("water.error_pct",), has=off, expected=0.0001)
    if said > 2.0 and v < 1.0:
        yield e.say("volume_account", "note", f"HEC-RAS reports a volume error of {said:.1f}%, but {'nothing' if v < 0.1 else f'only {v:.1f}%'} is missing in the cells its solver works with. Its account adds the river up from the "
                    "cross sections instead. This number is no reason to change the model.", 0.9, ("water.error_pct",), has=said, expected=v)
    if (left := left_of(e.c.quality)) and (how := left.matters(e.kind)):
        yield e.say("not_converged", how, left.says(e.kind), 0.85, ("quality.iteration_error", "quality.at_most"), _unsettled(e), has=left.pct if e.kind == "1d" else left.spread_pct, expected=UNSOLVED_PCT[e.kind][0])
    if e("breach.cut_off") == 1:
        t, own = float(e.c.t[-1]), e.own
        yield e.say("run_short", "wrong", f"The run stops after {hrs(t)}, while the breach is still opening: the plan gives it {hrs(own['hours'])}, and the run ends {hrs(t - e.x.t_breach)} after it began. "
                    "The peak at the dam and everything below it can come out too low.", 0.97, ("breach.cut_off", "run.hours"), has=t)
    elif e("run.peaks_at_end") > 0.05 or (e.breaks and e("run.last_share") > 0.98 and e("run.last_peak_when") > 0.85 and e("run.last_vs_dam") > math.log(0.05) and _more_comes(e)):
        t, late = float(e.c.t[-1]), e("run.peaks_at_end") > 0.05
        comes, rise = _late_water(e) if late else (e.x.peak, math.inf)
        little = comes < min(0.05 * e.x.peak, 500.0) and rise < LITTLE_FT
        yield e.say("run_short", "note" if little else "wrong", f"The run stops after {hrs(t)}, while the water is still {'rising' if late else 'near its highest'} {e.at(e.x.last)}. "
                    + (f"It is little: at the end no more than {cfs(comes)} over the first flow came there or were on their way, and the water stood {ft(rise)} higher. " if little else "")
                    + "The highest water further down never happens in the model.", 0.9,
                    ("run.peaks_at_end", "run.last_share", "run.last_peak_when", "run.reached"), [e.place(e.x.last)], has=t)
    elif e.flood != "sunny_day" and e("run.end_rising") > 0.01:
        yield e.say("run_short", "check", f"The run stops after {hrs(float(e.c.t[-1]))}, while the river at the lower end of the model is still rising: by {percent(e('run.end_rising'))} in the last tenth of the run. The dam's own flood is "
                    "through, but the storm's flood, with the side streams in it, has not reached its highest there. The map shows less water at that end than the storm brings.", 0.8, ("run.end_rising", "run.hours"),
                    [e.place(len(e.c.s) - 1)], has=float(e.c.t[-1]))
    elif (up := e("run.level_rising")) > 0.2:
        t, i = float(e.c.t[-1]), still_rises(e.x, e.c)[1]
        comes = float((e.c.flow[-1] - e.c.flow[0])[max(i - 4, 0):i + 1].max())
        trickle = comes < min(0.05 * e.x.peak, 500.0)  # North Carolina: 90 cfs into the pond behind a closed road, 14 hours after a flood of 6,100 cfs
        yield e.say("run_short", "note" if trickle else "wrong" if up > 0.3 else "check", f"The run stops after {hrs(t)}, while the water is still rising {e.at(i)}: by {ft(up)} in the last tenth of the run. "
                    + ("" if e.c.flow[:, i].argmax() >= len(e.c.t) - 2 else "The most flow has passed, but the water goes on filling the valley there, as it does behind a closed road. ")
                    + (f"No more than {cfs(comes)} still come to it, the last of what the roads higher up held back. " if trickle else "")
                    + "Its highest level never happens in the model.", 0.85, ("run.level_rising", "run.hours"), [e.place(i)], has=t)
    out, formed = num(p.get("output_s")), num(e.own.get("hours") or e.c.dam.get("formed_hr"))
    finer = num((e.c.dam.get("often") or {}).get("every_s"))
    if e.breaks and e.x.broke and e("output.vs_formation") > math.log(0.8):
        yield e.say("output_coarse", "note" if no_flood(e) else "wrong" if e("output.vs_formation") > math.log(1.6) else "check", f"Results are written every {every(out)}, but the breach forms in {hrs(formed)}. "
                    + (f"HEC-RAS's hydrographs, written every {every(finer)}, have the flow at the dam. But down the valley the peak falls between two outputs, so the levels over time and the arrival times miss it." if finer < 0.2 * formed * 3600 else
                       "The peak falls between two outputs, so the hydrograph and the arrival times miss it.") + (f" {no_flood(e)}" if no_flood(e) else ""), 0.85,
                    ("output.vs_formation", "shape.outputs_in_rise"), has=out, expected=max(60.0, formed * 3600 / 10))
    elif (lost := e("output.misses")) > 0.1:
        t, q = e.x.often[:2]
        high = float((q > 0.5 * q.max()).sum() * np.median(np.diff(t))) * 3600  # seconds above half of the peak
        yield e.say("output_coarse", "check" if lost > 0.2 else "note", f"The maps' results are written every {every(out)}, but the flood at the dam stands above half of its peak for only {hrs(high / 3600)}. So they miss {percent(lost)} of the peak "
                    "that HEC-RAS's hydrograph at the dam has. The highest levels are right, because HEC-RAS keeps them from every step. The peak flows in the first mile below the dam come out too low.", 0.8,
                    ("output.misses", "output.vs_formation"), has=out, expected=max(60.0, high / 6), explains=False)  # what it misses is the top of the flood right below the dam, and nothing else comes from that


@rule
def start_of_the_storm(e: Exam):
    """A storm run that begins when the storm is well under way. A 2D valley starts dry and misses the water that came before; a river in 1D starts from a steady flow, which fills every pond above a closed road."""
    missed, stood, first = e("run.missed"), e("water.stood"), e("run.starts_at")
    full, late = e.kind == "1d" and stood > STOOD and not first < MID_STORM, missed > MISSED
    if e.flood == "sunny_day" or not (full and (late or first == first) or late and e.kind == "2d"):
        return
    if not e.x.storm and all_that_comes(e.c).max() < NO_STORM * e.x.peak:  # a dam's failure on a sunny day, in a run that is read without its project: nobody has said which flood it is
        return
    came, all_ = came_before(e.x)
    says = (f"The run begins {hrs(e.x.into_storm)} into the storm, when {acft(came)} of its {acft(all_)} have come already ({percent(missed)}). " if late else
            f"The run begins when {percent(first)} of the storm's largest flow already comes in. ")
    yield e.say("starts_late", "wrong" if full or missed > 3 * MISSED else "check", says + (
        f"HEC-RAS starts a river from a steady flow, as if it had run like that for ever. So {acft(num(e.c.quality.get('stood_acft')))} stand in the valley at the first moment, {percent(stood)} of all the water that comes in "
        "during the run. The ponds above the roads are full before the storm has filled them, and hold nothing of the flood back." if full else
        "The valley starts dry in the model, so that water is missing. The ponds above the roads fill from the flood instead, and less of it gets past them."), 0.9, ("run.missed", "water.stood", "run.starts_at"),
        has=missed if late else first, expected=0.01)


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
    if d and d["hours"] >= 0.25 and not abs(d["formula_cfs"] - d["passes_cfs"]) < FLOW_COUNTS * np.nanmax(np.abs(e.c.flow), initial=0.0):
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
def told(e: Exam):
    """What HEC-RAS wrote about a run that it finished, where there is something to know about it."""
    yield from (f for f in messages.read(e.c.messages) if f.severity == "note")


@rule
def under_the_ground(e: Exam):
    """A structure that lies under the ground of its cells. HEC-RAS says so in its log, and goes on."""
    if low := sorted(e.c.mesh.get("buried") or [], key=lambda q: q["level_ft"] - q["ground_ft"]):
        q = low[0]
        up = q["ground_ft"] - q["level_ft"]
        yield e.say("opening_in_ground", "check" if up > 0.5 else "note", f"At {q['where']} a {q['what']} begins at {ft(q['level_ft'])}, {ft(up)} under the lowest ground of the cell that it opens onto. HEC-RAS wrote that into its log and went on. "
                    "What lies under the ground is shut, so less water gets through, and the levels beside it can jump or never settle." + (f" The same is said of {len(low) - 1} more." if len(low) > 1 else ""),
                    0.9, (), e.beside(q.get("at")), has=q["level_ft"], expected=q["ground_ft"])
    q = max(e.c.mesh.get("raised") or [], key=lambda q: q["ft"], default=None)
    if q and q["ft"] >= 0.25:
        yield e.say("weir_raised", "check" if q["ft"] >= 1.0 else "note", f"The crest of {q['where']} lay up to {ft(q['ft'])} under the lowest ground of the cells beside it, {q['at_ft']:,.0f} ft along its line. HEC-RAS raised it to that ground and "
                    "went on, so the water runs over it later than over the crest that was typed.", 0.9, (), has=q["ft"], expected=0.0)


@rule
def from_rest(e: Exam):
    """The water right below a dam, a bridge or a culvert, where HEC-RAS's 1D finite volume solver lets it start from rest."""
    high = []
    for q in e.c.mesh.get("from_rest", []):
        too = min(q["lost_ft"], q["rest_ft"]) - 2 * q["head_ft"]  # so much it costs too where the stretches are equally long
        if q["on_ft"] > 2 * q["across_ft"] and too >= 0.75:
            high.append((too, q))
    if not high:
        return
    too, q = max(high, key=lambda h: h[0])
    more = f", and at {len(high) - 1} more place{'s' if len(high) > 2 else ''} below a structure by 0.75 ft or more" if len(high) > 1 else ""
    yield e.say("start_from_rest", "check" if too >= max(1.5, 0.05 * q["deep_ft"]) else "note",
                f"Right below {'the dam' if q['dam'] else 'a structure'}, at river station {q['rs']}, the highest water stands about {ft(too)} too high{more}. HEC-RAS's 1D finite volume solver finds no speed inside a structure, so the water starts "
                f"from rest behind it. It gains its whole speed over the {q['across_ft']:,.0f} ft across the structure, and HEC-RAS counts that loss for half of the next {q['on_ft']:,.0f} ft as well: {ft(q['lost_ft'])} here. "
                + ("Water that stands too high there holds back the flow through the breach. At a dam in Nebraska the peak came out 11% too small." if q["dam"] else "The water above the structure can come out too high for it."),
                0.85, (), [e.place(int(np.abs(e.c.along["path_s"] - q["s_ft"]).argmin()), all=True)], has=q["on_ft"], expected=q["across_ft"])


@rule
def losses(e: Exam):
    q = e.c.mesh.get("loss_apart")
    if q and e.c.plan.get("method_1d") == "finite volume":
        yield e.say("loss_swapped", "note", f"At {q['many']} of {len(e.c.along['path_loss'])} cross sections the two loss coefficients for unsteady flow differ, for example {q['contraction']:g} for a contraction and "
                    f"{q['expansion']:g} for an expansion {e.at(q['at'], True)}. HEC-RAS (6.6 and 7.0.1) uses them the other way round when it computes with finite volume in 1D: the number for an expansion works where the water "
                    "contracts, and the number for a contraction where it expands.", 0.9, (), [e.place(q["at"], all=True)], has=q["expansion"], expected=q["contraction"])


def _late_water(e: Exam) -> tuple[float, float]:
    """For the places whose flow is highest when the run ends: how much more than at the start comes there by then or is on its way from above, in cfs, and how much higher the water stands there, in feet. In New York it was 32 cfs
    and 0.8 ft, three days after a flood of 1,292 cfs that closed roads had stopped miles above: the river's own water, which went on filling a flat valley."""
    f, h = e.c.flow, np.nan_to_num(e.c.level, nan=-1e9)
    late = np.flatnonzero(e.x.calm & (f.argmax(axis=0) >= len(f) - 2) & (f.max(axis=0) - f[0] >= 0.02 * e.x.peak)) if f.size and h.shape == f.shape else ()
    return (float((f[-1] - f[0])[:late[-1] + 1].max()), float((h[-1] - h[0])[late].max())) if len(late) else (e.x.peak, math.inf)


def _more_comes(e: Exam) -> bool:
    """Whether more water passes somewhere above the last place that the flood reaches than there when the run ends. Where less does, the highest has come: at a dam in Rhode Island a closed road let its pond's most water
    through an hour before the run ended, and 6 miles below the dam the river stood within a tenth of a percent of its highest."""
    q = e.c.flow[-1, :e.x.last + 1] if e.c.flow.size else np.zeros(0)
    return not len(q) or bool(np.nanmax(q) > 1.02 * q[-1])


def _unsettled(e: Exam) -> list[Place]:
    """The cells, or the cross sections, whose water level HEC-RAS left more than half a foot off, the most frequent first."""
    out, names = [], e.c.mesh.get("path_rs") or []
    for q in [q for q in e.c.quality.get("cells") or [] if q["error_ft"] > UNSOLVED_FT][:3]:
        at = [] if e.kind == "1d" else e.beside(q.get("at"))
        if at:
            out.append(replace(at[0], says=f"cell {q['cell']}, {at[0].says}"))
        elif e.kind == "1d":
            out.append(e.place(names.index(q["cell"]), all=True) if q["cell"] in names else Place(f"river station {q['cell']}"))
        else:
            out.append(Place(f"cell {q['cell']} of {q['area']}"))
    return out


def _two_levels(e: Exam, i: int) -> str:
    """A sentence about two levels that fit one flow at or beside section i of a 1D model, where the solver's friction makes such a pair."""
    fold = e.c.along.get("path_fold")
    if fold is None:
        return ""
    k = max(range(max(i - 2, 0), min(i + 3, len(fold))), key=lambda k: np.ptp(fold[k]))
    return "" if np.ptp(fold[k]) < 1.0 else f" At river station {e.c.mesh['path_rs'][k]} the same flow fits at {ft(fold[k, 0])} and at {ft(fold[k, 1])}, so the level can jump from one to the other."


CALM = 0.3  # a flow whose quick ups and downs add up to less than this part of its peak
SHAKES = 0.25  # a flow that goes up and down by less than this part of its peak, while its water level hardly moves


@rule
def swings(e: Exam):
    found = list(_at_places(e))
    if e.kind == "1d" and not any(f.severity != "note" for f in found):
        found = list(_between_places(e)) or found
    yield from found


def _between_places(e: Exam) -> Iterator[Finding]:
    """A 1D flow that jumps up and down between the places that are measured. In Ohio 25 of them stood on 15 miles of river, and between two the flow of a flood jumped between 9,000 and 380,000 cfs."""
    by = e.c.along.get("path_swings")
    if by is None or not len(by) or by.max() <= SWINGS:
        return
    i = a = b = int(by.argmax())
    while a > 0 and by[a - 1] > CALM:
        a -= 1
    while b < len(by) - 1 and by[b + 1] > CALM:
        b += 1
    yield e.say("oscillation", "wrong" if by[i] > 3 else "check", f"The flow at {e.at(i, True)} goes up and down {'within minutes' if e.x.dt < 0.2 else 'from one result to the next'}, again and again: {by[i]:.1f} times "
                f"the peak when all of it is added up. It does so at {b - a + 1} cross section{'s' if b > a else ''} in a row. A real flood rises and falls more slowly. The highest water there belongs to these jumps, so it can be "
                "many feet too high.", 0.75, ("shape.valley_quick",), [e.place(i, all=True)], has=float(by[i]))


def _at_places(e: Exam) -> Iterator[Finding]:
    a, b, early = e("shape.dam_quick"), e("shape.valley_quick"), e("shape.dam_wiggle_early")
    late = a > SWINGS and early < 0.3 and e.x.broke
    if a > SWINGS or b > SWINGS:
        by = quick_by_place(e.x, e.c) if b > (SWINGS if late else a) and e.c.flow.size else np.zeros(0)
        i = int(np.nanargmax(by)) if len(by) else None
        if late and (i is None or swings_without_the_flood(e.x, e.c, i)):  # and what swings below the dam then comes from there
            yield e.say("oscillation", "note", f"After the reservoir has run out, the flow through the breach swings back and forth, {a:.1f} times the peak when all swings are added up. The water then stands at almost "
                        "the same level on both sides. The peaks and the depths do not come from it.", 0.85, ("shape.dam_quick", "shape.dam_wiggle_early"), has=a)
            return
        if i is not None and 0 < i < len(by) - 1 and by[i - 1] < CALM and by[i + 1] < CALM and flickers(e.c, i):
            yield e.say("oscillation", "note", f"The flow at {e.at(i)} flickers from one result to the next while the places above and below it are calm, and the water level there moves "
                        + (f"by {ft(rocks(e.c, i))} only. HEC-RAS's 1D solver does that beside a road once the pond has reached its top: a small change of the level fills or empties the last stretch above the road. "
                           if e.kind == "1d" else "no more than beside it. In 2D the water does that where much of it comes out of a structure into one or two cells: it goes to and fro between them. ")
                        + "The flood itself does not come from it. Take the flow from the places beside this one.", 0.8, ("shape.valley_quick",), [e.place(i)], has=by[i])
            return
        if i is not None and swings_without_the_flood(e.x, e.c, i):
            yield e.say("oscillation", "note", f"Before the flood comes to a place {e.at(i)} or after it has passed there, with less than two fifths of its peak in the river, the flow goes up and down within minutes, "
                        f"again and again: {by[i]:.1f} times the peak when all of it is added up. The flood itself, its highest water and its time do not come from it.", 0.8, ("shape.valley_quick",), [e.place(i)], has=by[i])
            return
        if i is not None and e.kind == "1d" and rocks(e.c, i) < 0.3 and (part := shakes(e.c, i)) < SHAKES:  # in South Carolina by a tenth, above the mouth of a stream eight times as large
            yield e.say("oscillation", "note", f"The flow at {e.at(i)} flickers by up to {percent(part)} of its peak from one result to the next, and the water level there moves by {ft(rocks(e.c, i))} only. HEC-RAS's 1D solver does that where "
                        "the water below holds the level, above the mouth of a larger stream for example. The depths and the maps do not come from it. Take the flow from the places beside this one.", 0.8, ("shape.valley_quick",),
                        [e.place(i)], has=by[i])
            return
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
            rest = [int(k) for k in np.flatnonzero(np.nan_to_num(by) > SWINGS) if k != i]
            if rest:
                k = max(rest, key=lambda k: by[k])
                more += f" It does so at {len(rest)} more of the {len(by)} places that were measured, most of all {e.at(k)}: {by[k]:.1f} times."
            elif i == len(by) - 1 and by[i - 1] < CALM:
                more += " The model ends there, and the places above it are calm."
        much = a if i is None else b
        yield e.say("oscillation", "wrong" if much > 3 else "check", f"The flow {'out of the dam' if i is None else 'at ' + e.at(i)} goes up and down {'within minutes' if e.x.dt < 0.2 else 'from one result to the next'}, again and again: {much:.1f} times the peak when all of it is added up. "
                    f"A real flood rises and falls more slowly.{more}", 0.75, ("shape.dam_quick", "shape.valley_quick", "shape.jump"), [] if i is None else [e.place(i)], has=much)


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
        most, river = e.x.peak * math.exp(-e("peak.vs_largest_known")), float(np.interp(e.x.t_breach, e.x.t, e.x.q)) if len(e.x.q) and math.isfinite(e.x.t_breach) else 0.0
        river = max(river, 0.0)  # the formulas give what the failure lets go. At a dam in California half of the peak was the river's own flood, which came out of the dam before it failed
        if (over := math.log(e.x.peak / (most + river))) > 0.35:
            yield e.say("peak_out_of_range", "check", f"The peak out of the dam ({cfs(e.x.peak)}) is {times(over)} the largest that the formulas from past failures give for this dam"
                        + (f", with the {cfs(river)} that came out of it before it failed." if river > 0.05 * most else "."), 0.6, ("peak.vs_largest_known", "peak.vs_froehlich"), has=e.x.peak, expected=most + river)
    elif e("peak.vs_smallest_known") < -1.3 and not back > 0.8:
        yield e.say("peak_out_of_range", "check", f"The peak out of the dam ({cfs(e.x.peak)}) is only {times(e('peak.vs_smallest_known'))} the smallest that the formulas from past failures give for this dam.", 0.6, ("peak.vs_smallest_known", "peak.vs_froehlich"), has=e.x.peak,
                    expected=e.x.peak * math.exp(-e("peak.vs_smallest_known")))
    v = e("travel.vs_water")
    if v > 0.3 or v < -1.1:  # 124 unaltered runs of the lab: never faster than a wave can be, and at most 1.8 times as slow as a flood wave down a slope
        yield e.say("wave_speed", "check", f"The flood's peak moves down the valley at {e('travel.fps'):.1f} ft/s, {times(v) if v > 0 else 'only ' + percent(math.exp(v))} as fast as such water should carry it.", 0.55, ("travel.vs_water", "travel.fps"), has=e("travel.fps"), expected=e("travel.fps") * math.exp(-v))


class Bank(NamedTuple):
    """Something that stands across the valley and holds the flood up."""
    i: int  # its place on the path
    fall: float  # how many feet more the highest water falls there over a short way than the valley does
    pond: float  # where the level water above it begins, feet below the dam
    comes: float  # the largest flow that comes to that water, cfs
    past: float  # the largest flow that gets past the bank
    aside: float = 0.0  # and what runs out of the river over the levees there at most, which nothing across the valley holds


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
            # at the places where the flow is known, never between two of them: a closed road can stand there, and the flow falls at once
            a, b = (int(np.searchsorted(c.s, x, side="right")) for x in (max(pond - 200.0, 0.0), s[i] + 50.0))
            come = float(q[max(a - 1, 0):max(b, 1)].max())
            aside = sum(x["peak_cfs"] for x in c.mesh.get("sideways") or () if c.s[max(a - 1, 0)] <= x["s_ft"] <= c.s[min(b, len(q) - 1)])
            out.append(Bank(int(i), fall, pond, max(come, peak) if pond <= 200.0 else come, float(q[min(b, len(q) - 1)]), aside))
    return out


SQUEEZED = 1.25  # more than so many times critical flow goes through no opening, whatever the water below it does
MUCH, SOME = (0.25, 2.0), (0.1, 1.0)  # this part of the flood there, and so many feet that the water above it stands too low: a question, a note


@rule
def squeezed(e: Exam):
    """HEC-RAS's 2D equations take the flow area of a cell's side at the level above it, also where the water has to fall to get through. So a narrow opening, or the crest of a bank, passes more than fits.
    In 1D a narrow cross section between two wide ones does: the finite volume solver holds the water in it as high as above it."""
    one = e.kind == "1d"
    for x in e.c.mesh.get("squeezes") or ():
        share, times_ = x["flow_cfs"] / max(x["place_cfs"], x["flow_cfs"]), x["flow_cfs"] / max(x["fits_cfs"], 1.0)
        sure, foot = x["flow_cfs"] >= SQUEEZED * x["most_cfs"], x["s_ft"] < 2 * x["cell_ft"]  # at the foot of the dam its own structures decide how large the flood is
        if share < SOME[0] or x["higher_ft"] < SOME[1]:
            continue
        here = [e.place(x["at"], all=True)] if one else e.beside(x["xy"])
        where = here[0].says[0].upper() + here[0].says[1:] if here else "At one place in the mesh"
        through = f"a cross section where the water is {x['wide_ft']:,.0f} ft wide" if one else f"an opening or over a bank about {x['wide_ft']:,.0f} ft wide"
        yield e.say("squeezed", "check" if sure and share >= MUCH[0] and x["higher_ft"] >= MUCH[1] and not foot else "note",
                    f"{where} HEC-RAS sends {cfs(x['flow_cfs'])} through {through}, {times_:.1f} times what fits. With the water that stands above it, no more than about {cfs(x['fits_cfs'])} "
                    f"can pass: the most that any opening passes is critical flow. For so much to get through, the water above would have to stand up to {ft(x['higher_ft'])} higher. So the flood above this place can be higher than the "
                    + ("maps show. How large it is, the dam decides." if foot else "maps show, and the flood below it comes out too large."), 0.9 if sure else 0.75, (), here,
                    [f"At {hrs(x['hr'])} the water stands at {ft(x['above_ft'])} above and at {ft(x['below_ft'])} below, and the lowest ground in between at {ft(x['bottom_ft'])}. "
                     + (f"In the narrow section itself it stands at {ft(x['own_ft'])}, although speeding it up takes height." if one else "The whole step happens across one row of cell sides.")],
                    has=x["flow_cfs"], expected=x["fits_cfs"], higher=x["higher_ft"], share=share, mile=here[0].mile if here else None)


@rule
def over_the_road(e: Exam):
    """HEC's rule for a structure in a 2D area: the weir formula where the water falls over it, the 2D equations where it stands deep under water. Each of them is off by feet in the other's place."""
    for w in e.c.mesh.get("weirs") or ():
        s = np.asarray(e.c.along.get("path_s", ()), float)
        if not len(s):
            return
        i = int(np.argmin(np.abs(s - w["s_ft"])))
        name = re.sub(r"^[LR]?\d+ ", "", w["name"]) or "the structure"  # OpenEAP numbers its roads. L and R are the parts beside a bridge
        where, high, low = f"{name}, {e.at(i, all=True)}", w["formula_ft"] - w["free_ft"], w["free_ft"] - w["over_ft"]
        over, crest = ("through the opening in", "its bottom") if w.get("opening") else ("over", "the crest")  # of an open road the lowest place of the crest is the bottom of its opening
        deep = f"the water below it at {100 * w['share']:.0f}% of that height"
        if not w["by_2d"] and high >= OFF_FT:
            yield e.say("road_drowned", "check", f"The flood stands {ft(w['over_ft'])} over {'the bottom of the opening in ' if w.get('opening') else ''}{where}, and {deep}. HEC-RAS takes the water {over.split()[0]} it by the weir formula, and with a submergence exponent of {w['exponent']:g} that holds "
                        f"the water above it about {ft(high)} too high.", 0.9, (), [e.place(i, all=True)], [f"{cfs(w['flow_cfs'])} run {over.split()[0]} it. By HEC-RAS's own curve they need {ft(w['free_ft'])} of water over {crest}, with the exponent "
                        f"{ft(w['formula_ft'])}."], has=w["over_ft"], expected=w["over_ft"] - high, mile=e.mile(s[i]), share=w["share"])
        elif w["by_2d"] and w["share"] < FALLS and low >= max(2 * OFF_FT, 0.15 * w["free_ft"]):
            other = bool(e.x.sug) and e.x.flood == "sdf_no_breach"  # OpenEAP chose for the flood of the failing dam, which drowns the road. Both floods run on one geometry
            yield e.say("weir_by_2d", "note" if other else "check", f"Water falls freely {over} {where}: it stands {ft(w['over_ft'])} over {crest}, and {f'below {crest} on the other side' if not w['share'] else deep}. HEC-RAS computes the water {over.split()[0]} it "
                        f"with the 2D equations, which let too much over a fall. By the weir formula the same flow stands {ft(low)} higher above it."
                        + (" The flood with the dam failing drowns the road, and OpenEAP chose the way for that one." if other else ""), 0.85, (), [e.place(i, all=True)], [f"{cfs(w['flow_cfs'])} run {over.split()[0]} it."],
                        has=w["over_ft"], expected=w["free_ft"], mile=e.mile(s[i]), share=w["share"])


OPEN = 0.7  # part of a bridge's own opening that the ground of the mesh leaves free


@rule
def bridge_filled(e: Exam):
    """A bridge in a 2D area whose opening is closed in the terrain. What HEC-RAS lets through it goes through the sides of the cells, not through the bridge's sections."""
    s = np.asarray(e.c.along.get("path_s", ()), float)
    for b in e.c.mesh.get("bridges") or ():
        free = b["free_ft2"] / b["room_ft2"]
        if free >= OPEN or not len(s):
            continue
        i, name = int(np.argmin(np.abs(s - b["s_ft"]))), re.sub(r"^[LR]?\d+ ", "", b["name"]) or "the bridge"
        left = f"leaves only {100 * free:.0f}% of its opening free" if free >= 0.01 else "closes its whole opening"
        yield e.say("bridge_filled", "check", f"The ground of the mesh under {name}, {e.at(i, all=True)}, {left}: it stands at {ft(b['low_ft'])} or higher there, and the bridge's own sections have the bed at {ft(b['bed_ft'])}. In a 2D area "
                    "the water goes through the sides of the cells below the bridge, and these stand on the terrain. The sections only say how much the bridge holds it back. So the flood stands higher above this road than the bridge would "
                    "make it, less comes past it, and HEC-RAS says nothing about it.", 0.9, (), [e.place(i, all=True)], [f"Under the deck there are {b['room_ft2']:,.0f} square feet by the bridge's sections and {b['free_ft2']:,.0f} by the "
                    "sides of the cells."], has=b["free_ft2"], expected=b["room_ft2"], mile=e.mile(s[i]), share=free)


def _ponds(e: Exam, i: int) -> bool:
    """Whether the flood gets smaller between place i and the next one because something across the valley holds it there."""
    path = np.asarray(e.c.along.get("path_s", ()), float)
    return len(path) > 0 and any(e.c.s[i] - 100.0 <= path[b.i] <= e.c.s[i + 1] + 500.0 and b.past < 0.7 * b.comes for b in banks(e.c, e.x.peak))


AT_FT = 250.0  # a structure this near to the place where the water falls is what holds it. In the lab they stood up to 211 ft apart, for the path has a point per cell of the mesh
SILL = 0.3  # the ground below the dam holds the flood when it stands over the bottom of the breach by this part of the reservoir's depth above that bottom


def _built(e: Exam, at: float) -> tuple[bool, str]:
    """Whether a road or another structure stands so many feet below the dam, and its name in a model that the check did not get from OpenEAP."""
    mesh = e.c.mesh
    if "structures" in mesh:
        near = min((r for r in mesh["structures"] if r["off_ft"] < AT_FT and abs(r["s_ft"] - at) < AT_FT), key=lambda r: abs(r["s_ft"] - at), default=None)
        return near is not None, near["name"] if near and not e.x.sug else ""
    # in 1D, and in a 2D run that was measured before the places of its structures were kept: a road of the map can lie on the ground without a bank
    return any(abs(r["s_ft"] - at) < 100.0 for r in mesh.get("roads") or ()) or any(-0.05 < m - e.mile(at) < 0.12 for m in ((e.c.known or {}).get("reach") or {}).get("roads") or ()), ""


def _rubs(e: Exam, b: Bank) -> bool:
    """Whether the friction of the valley explains the fall of the water at such a place, by Manning's equation at the measured places on both sides of it. Right below a dam that fails the roughness is twice the usual one, as HEC advises,
    and there the water of a deep flood can fall by 4 ft over 400 ft with nothing across the valley (SC01765)."""
    s, z = (np.asarray(e.c.along[k], float) for k in ("path_s", "path_top"))
    area, width, n, q = (np.asarray(e.c.along.get(k, ()), float) for k in ("flow_area", "flow_width", "n", "q_peak"))
    if any(len(v) != len(e.c.s) for v in (area, width, n, q)):
        return False
    j = min(max(int(np.searchsorted(s, s[b.i] + 300.0, side="right")) - 1, b.i + 1), len(s) - 1)  # as far down as banks() looks
    near = slice(max(int(np.searchsorted(e.c.s, s[b.i], side="right")) - 1, 0), int(np.searchsorted(e.c.s, s[j])) + 1)
    with np.errstate(all="ignore"):
        slope = (np.abs(q) * n / (1.486 * area * (area / width) ** (2 / 3))) ** 2
    slope = slope[near][np.isfinite(slope[near])]
    return len(slope) > 0 and float(z[b.i] - z[j] - slope.max() * (s[j] - s[b.i])) < STEP_FT


@rule
def flood_stopped(e: Exam):
    """A closed road can stand up to a flood like a second dam. HEC-RAS lets it stand whatever runs over it, and the maps below it show next to nothing."""
    if not (e.x.broke and e.breaks):
        return
    own, s = e("peak.vs_own_breach"), np.asarray(e.c.along.get("path_s", ()), float)
    shut = min((q["s_ft"] for q in e.c.mesh.get("roads") or () if q.get("shut")), default=math.inf)  # HEC-RAS's own table stops the flood there, and no bank: road_part says so. What is left of it below means nothing
    there = [b for b in banks(e.c, e.x.peak) if s[b.i] + 500.0 < shut]
    held = [b for b in there if b.pond <= 200.0 and s[b.i] <= 3000.0 and (_built(e, s[b.i])[0] or not _rubs(e, b))] if own <= math.log(0.9) else []  # the water above it stands against the dam
    first = next((b for b in there if b.past + b.aside < 0.5 * b.comes), max(held, key=lambda b: b.fall, default=None))
    if first is None:
        return
    b = max((b for b in there if abs(s[b.i] - s[first.i]) < 500.0), key=lambda b: b.fall)
    miles, up, (road, name) = e.mile(s[b.i]), 0.0, _built(e, s[b.i])
    where = f"{e.at(b.i, all=True)}{f', at {name}' if name else ', where a road crosses the river' if road else ''}"
    if not road and s[b.i] <= 3000.0:  # the ground right below the dam, as far as the water has to climb it
        low, lake, bed = num(e.c.dam.get("bottom_ft")), num(e.c.dam.get("above_ft")), np.asarray(e.c.along.get("path_bed", ()), float)
        high = float(np.nanmax(bed[s <= s[b.i] + 300.0])) - low if len(bed) == len(s) and np.isfinite(bed[s <= s[b.i] + 300.0]).any() else 0.0
        up = high if high > SILL * (lake - low) > 0 else 0.0
    if first.past + first.aside < 0.5 * first.comes:
        says = f"Something across the valley stops most of this flood {where}: {cfs(first.comes)} come to it and {cfs(first.past)} get past."
        says += f" Below it the maps show {'hardly any' if first.past < 0.1 * first.comes else 'a much smaller'} flood."
    else:
        says = f"Something across the valley holds this flood back {where}."
    if first in held:
        says += f" The water it holds stands against the dam, so the breach lets out {cfs(e.x.peak)} at most, where {cfs(e.x.peak * math.exp(-own))} would come with nothing below it."
    if up:
        why = (f"The ground does that: between the dam and this place it stands up to {ft(up)} higher than the bottom of the breach, so only the top {ft(max(lake - low - up, 0.0))} of the {ft(lake - low)} of water above that bottom "
               "can run out. Either the bottom is too low, because the height on record counts from the foundation, or the terrain does not show the creek there, or a culvert.")
    else:
        why = f"{name or ('A closed road' if road else 'A closed road, a railroad or another dam')} does that, and HEC-RAS lets it stand whatever runs over it. In the real flood an opening can stay clear or the bank can wash out."
    yield e.say("flood_stopped", "check", f"{says} {why}", 0.9, ("peak.vs_own_breach", "breach.held_back"), [e.place(b.i, all=True)],
                [f"The highest water falls by {ft(b.fall)} there within a few steps."], has=first.past, expected=first.comes, mile=miles, pond=e.mile(b.pond), road=float(road), ground=up,
                **({"at_dam": e.x.peak, "free": e.x.peak * math.exp(-own)} if first in held else {}))


ASIDE = (0.02, 0.1)  # this part of the flood's water runs out of a 1D model over levees and banks, for good: a note, a question


@rule
def lost_over_levees(e: Exam):
    """A lateral structure that leads nowhere takes what runs over it out of the model for good. FEMA's studies compute a levee like that. The land behind it gets the water all the same, and no map shows it:
    in Nebraska 64% of a dam's sunny-day flood went that way."""
    gone = sorted((x for x in e.c.mesh.get("sideways") or () if not x["to"] and x["acft"] > 0), key=lambda x: x["s_ft"])
    if not gone or len(e.c.t) < 2 or not e.c.flow.size:
        return
    flood, lost = float(np.trapezoid(np.nan_to_num(e.c.flow), e.c.t, axis=0).max()) * 3600.0 / 43560.0, sum(x["acft"] for x in gone)
    if lost < ASIDE[0] * flood:
        return
    a, b, most = gone[0], gone[-1], max(gone, key=lambda x: x["acft"])
    where = f"{e.mile(a['s_ft']):.1f} miles below the dam (river station {a['rs']})" if len(gone) == 1 else \
        f"{len(gone)} places from {e.mile(a['s_ft']):.1f} to {e.mile(b['s_ft']):.1f} miles below the dam (river stations {a['rs']} to {b['rs']})"
    rows = e.c.along.get("path_s", ())
    yield e.say("lost_over_levees", "check" if lost >= ASIDE[1] * flood else "note",
                f"At {where} the flood runs over a levee or a bank and out of the model. {acft(lost)} leave the river there, {percent(lost / max(flood, lost))} of this flood, and HEC-RAS takes them out for good. The land behind gets that water "
                "in the real flood. No map shows it, and further down the flood comes out too small.", 0.95, (), [e.place(int(np.argmin(np.abs(np.asarray(rows, float) - most["s_ft"]))), all=True)] if len(rows) else [],
                [f"The most leaves at river station {most['rs']}: {acft(most['acft'])}, up to {cfs(most['peak_cfs'])}."], has=lost, expected=0.0, mile=e.mile(most["s_ft"]))


# ------------------------------------------------------------------ several runs of one model, side by side


def _filled_first(runs: dict[str, Case]) -> list[Finding]:
    """1D: storm runs that begin with much more water in the valley than the sunny-day run. HEC-RAS settles a river at its first flow, however long it takes to fill what the closed roads hold back."""
    calm, out = runs.get("sunny_day"), []
    for c in (runs.get(k) for k in ("sdf", "sdf_no_breach")):
        if calm is None or c is None or c.kind != "1d" or not len(c.s) or len(c.s) != len(calm.s) or not np.allclose(c.s, calm.s, rtol=0.02, atol=50):
            continue
        e = Exam(c)
        stood, dry, all_, had = num(c.quality.get("stood_acft")), num(calm.quality.get("stood_acft")), num(c.quality.get("came_acft")), came_before(e.x)[0]
        more = stood - dry - (had if had == had else 0.0)
        if more > FILLED * all_:
            out.append(e.say("starts_full", "wrong" if more > FILLED_WRONG * all_ else "check", f"When this run begins, {acft(stood)} stand in the valley already. In the run without a storm it is {acft(dry)}. HEC-RAS lets a river start as if "
                             f"its first flow had run like that for ever, and the dam lets {cfs(float(c.flow[0, 0]))} through at that moment." + (f" By then the storm had brought {acft(had)}." if had == had else "")
                             + " So the ponds above the roads are full before the flood comes. They hold nothing of it back, and it arrives larger below them.", 0.9, (), has=stood, expected=dry))
    return out


LOWERED_FT = 0.5  # so far a failure may lower the design flood in 1D before it is asked about, see _lowered
RISE = "FEMA's guide follows it until that is 2 ft or less, and 1 ft or less in built-up areas or where people cannot be warned in time."


def compare(runs: dict[str, Case], least: float = 1.0, rule: str = RISE) -> list[Finding]:
    """What shows only when the floods are held against each other. runs: {sunny_day | sdf | sdf_no_breach: Case} of one model. least: how many feet the failure may still add to the design flood where the model ends,
    and the rule that says so."""
    a, b = runs.get("sdf"), runs.get("sdf_no_breach")
    out = _filled_first(runs)
    if a is None or b is None or len(a.s) != len(b.s) or not len(a.s) or not np.allclose(a.s, b.s, rtol=0.02, atol=50):
        return out
    e = Exam(a)
    up = a.along["top"] - b.along["top"]
    q = a.along["q_peak"] / np.maximum(b.along["q_peak"], 1.0)
    reach = (a.known or {}).get("reach") or {}
    big, end = reach.get("large_river"), reach.get("river_end")  # FEMA P-946 ends the study at a large river with room for what the failure brings, and at the sea
    if up[-1] > least and not (end and a.s[-1] / 5280 >= end["mile"] - 0.3) and not (big and big["mile"] - 0.3 <= a.s[-1] / 5280 <= big["end_mi"] + 0.3 and a.along["q_peak"][-1] - b.along["q_peak"][-1] <= big["holds_cfs"]):
        out.append(e.say("river_too_short", "check", f"At the end of the model the failure still adds {ft(float(up[-1]))} to the design flood, the incremental rise. {rule}", 0.85, (), [e.place(len(a.s) - 1)],
                         has=float(up[-1]), expected=least))
    if e.x.broke and (q[: max(len(q) // 2, 1)] < 0.95).any():
        i = int(q.argmin())
        out.append(e.say("breach_no_effect", "wrong", f"With the dam failing, the peak {e.at(i)} is {cfs(a.along['q_peak'][i])}, less than with the dam holding ({cfs(b.along['q_peak'][i])}). The two runs do not belong together, or one of them is wrong.", 0.85,
                         (), [e.place(i)]))
    elif e.x.broke and (low := _lowered(a, b)) is not None:
        i, by = low
        out.append(e.say("breach_no_effect", "wrong", f"With the dam failing, the highest water {e.at(i, all=True)} is {ft(by)} lower than with the dam holding. A failure only adds water, so the two runs were made with different models, "
                         "or one of them is wrong.", 0.9, (), [e.place(i, all=True)], has=-by))
    return out


def _lowered(a: Case, b: Case) -> Optional[tuple[int, float]]:
    """The cross section where the failure makes the design flood lowest against the same flood with the dam holding, and by how many feet, or None where that is nowhere worth a word. In 1D only: in 2D the cells on the dam's own slope
    fall dry when it is gone. In the lab's 118 pairs of floods in 1D it is 0.17 ft at most. In Indiana (IN00578) it was 2.6 ft: HEC-RAS had a new table for a bridge between the two floods."""
    s, t = (np.asarray(c.along.get("path_s", ()), float) for c in (a, b))
    if a.kind != "1d" or not len(s) or len(s) != len(t) or not np.allclose(s, t, atol=5.0):
        return None
    down = np.nan_to_num(np.asarray(b.along["path_top"], float) - np.asarray(a.along["path_top"], float))
    i = int(down.argmax())
    return (i, float(down[i])) if down[i] > LOWERED_FT else None
