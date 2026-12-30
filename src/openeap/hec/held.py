"""FEMA's 100-year flow held in the solver that a dam failure runs on, until the river stands still.

FEMA's levels were compared in HEC-RAS's steady flow alone. The flood of a dam failure runs in the 1D unsteady solver, which counts friction in another way (their_friction.py): steady flow gave FEMA's levels at 32 of 32 sections below a dam in Iowa (IA02944), and the
same flow held in the unsteady solver on the same sections stood within half a foot at 20 of them. So where a 1D model is to count as validated, its levels come from that solver."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import ras1d_run, ras_files, road_tables, their_friction, their_model
from .hms_model import HecError
from .ras_scene import FT_PER_MI

SHORTEST_HR, HOURS_A_MILE, LONGEST_HR = 4, 0.75, 24  # how long the flow is held: the river begins close to where it ends, for HEC-RAS's first guess is a steady one
RISES = (0.1, 0.55)  # shares of the flow in its first hours where HEC-RAS goes unstable with all of it in the river from the first moment on
STILL_FT = 0.03  # a level that moves by less in the last hour stands still
SWINGS_FT = 0.1  # a level that goes up and down by more, and again and again, does not come to rest
SAME_FLOW = 0.02  # share by which the flow at a section may miss the study's. Next to a structure HEC-RAS takes no flow in
RUNS = 0.25  # share by which the flow that HEC-RAS computes there may miss the one of its steady run. What leaves over banks and side weirs differs between the two, by 16% at a dam in Nebraska (NE01690), and at 53 other dams the flow was right within 2%


@dataclass
class Held:
    s: np.ndarray  # how far below the dam the sections stand in which the flow was held (Scene1D.valley), ft
    wse: np.ndarray  # the level there. Where it goes up and down, the middle between its highest and lowest
    there: np.ndarray  # whether the study's flow runs at that section as in the study, see hold
    moves_ft: float  # how much the level still moved in the last hour, at most
    swings: np.ndarray  # how much the level goes up and down there although the flow stands still, see swinging

    def at(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(level, whether the study's flow runs there, how much the level goes up and down) at the sections of another look. Above FEMA's first section stand our own, laid out anew for the water that the last look gave: below a dam in
        Iowa (IA00807) there was one fewer of them then, and the comparison broke off."""
        return np.interp(s, self.s, self.wse), np.interp(s, self.s, self.there) > 0.99, np.interp(s, self.s, self.swings)


def comes_in(sc, steps: list[tuple[float, float]], low: bool = False) -> dict[str, float]:
    """River station: what comes in there of the study's flow (steps: how much it is from a distance down the river on). HEC-RAS has it from the next section on, so it comes in at the section above. It takes none within one section of a structure
    or of the model's ends. Then the nearest one on the same side of every structure is taken, and some sections there have another flow than in the study.
    low: the first of it only right above the study's first section, else right below the dam, so that it has its speed when it gets there.
    The little water that OpenEAP lets run out of the reservoir so that the river never falls dry (pilot_cfs) is a part of the study's flow, not more of it: 49 of 2,050 cfs below a dam in New York (NY00095), a tenth of a foot."""
    out, at = sc.valley, {id(x): i for i, x in enumerate(sc.valley)}
    ups = [at[id(k.up)] for k in [*sc.nodes, *their_model.bridges(sc)]]
    free = [i for i in range(1, len(out) - 1) if all(i not in (u - 1, u, u + 1) for u in ups)]
    if not free:
        return {}
    side, had, bay = {}, min(sc.pilot_cfs, steps[0][1]), lambda i: sum(u < i for u in ups)  # noqa: E731
    for n, (s, q) in enumerate(steps):
        if n and abs(q - had) < 0.5:
            continue
        here = next((i for i, x in enumerate(out) if x.s >= s - 1.0), len(out) - 1) if n or low else 1
        same = [i for i in free if bay(i) == bay(here)]
        i = max((i for i in same if i < here), default=min(same or free, key=lambda i: abs(i - here)))
        side[out[i].rs] = side.get(out[i].rs, 0.0) + q - had
        had = q
    return side


def _moves(r) -> float:
    """How much the level moved in the last hour, at the section where it moved most: from its lowest to its highest. Its last value alone against the one an hour before can be the same by chance where it goes up and down."""
    return float(np.ptp(r.wse[int(np.searchsorted(r.t_hr, r.t_hr[-1] - 1.0)):], axis=0).max())


def _runs(r, sc, flow: Callable[[float], float]) -> np.ndarray:
    """Whether the study's flow runs down the river at each section in the last hour. HEC-RAS can stand still with another one. In Ohio (OH00515) the dam stands on a creek shortly above the Great Miami River. The finite volume solver broke off
    with the river's 22,700 cfs in that creek, and in the finite difference solver all of it ran up the creek and over the dam into the lake, which rose to 380 ft above its crest: 0 of 40 sections within half a foot, and 40 of 40 in steady flow."""
    q, study = r.face_flow[int(np.searchsorted(r.t_hr, r.t_hr[-1] - 1.0)):].mean(axis=0), np.array([flow(x.s) for x in sc.valley])
    return np.abs(q - study) <= RUNS * np.abs(study)


def swinging(wse: np.ndarray, t_hr: np.ndarray) -> np.ndarray:
    """How much the level at each section goes up and down in the last third of a run in which the flow stands still. Above an 18 ft drop of the bed below a dam in Iowa (IA01052) HEC-RAS's finite volume solver never came to rest: 1,086 to
    1,091.6 ft and back every three hours, while the flow before and after it was the same all the time. A level that only rises or falls is on its way, and its last value is the best one."""
    w = wse[int(np.searchsorted(t_hr, t_hr[-1] * 2 / 3)):]
    out = np.ptp(w, axis=0)
    return np.where((out > SWINGS_FT) & (np.abs(np.diff(w, axis=0)).sum(axis=0) > 1.5 * out), out, 0.0)


def hold(b, v: dict, sheet, prog, out: Path, steps: list[tuple[float, float]], top: np.ndarray, water, timeout_s: float, say: Callable[[str], None] = lambda s: None,
         flow: Optional[Callable[[float], float]] = None) -> Optional[Held]:
    """The study's flow (steps, see comes_in) in the model b, held until the levels stand still. top: those of steady flow; flow: how much of it steady flow has at a distance below the dam. None: HEC-RAS did not do it, and `say` tells why.
    Below a dam in Indiana (IN00578) the finite volume solver left every other step before the level at one section below a bridge had settled. All levels stood still, 27 of 27 within half a foot of FEMA's. For its unsolved steps OpenEAP
    threw that run away and took the finite difference solver, for which FEMA's roughness is not made: 19 of 27. So that solver comes last: where the other one goes unstable, the flow first rises slowly (SC00231, unstable in its first ten
    seconds)."""
    from . import ras_model, ras_run
    from .fema_check import SID, TITLE

    sc = b.scene
    ways = [comes_in(sc, steps), comes_in(sc, steps, low=True)]
    ways = ways[:1 + (ways[1] != ways[0])]
    if not ways[0]:
        say("FEMA's flow could not be held in the solver of the dam failure: every section stands beside a structure. The comparison is the one of steady flow")
        return None
    study = np.array([next((q for s, q in reversed(steps) if s <= x.s + 1.0), steps[0][1]) for x in sc.valley])
    theirs = np.array([x.s >= steps[0][0] - 1.0 for x in sc.valley])
    runs = (lambda r: _runs(r, sc, flow)) if flow is not None else lambda r: np.ones(len(sc.valley), bool)
    down = lambda r: bool(runs(r)[theirs].mean() > 0.5)  # noqa: E731
    hours = int(np.clip(math.ceil(HOURS_A_MILE * sc.valley[-1].s / FT_PER_MI), SHORTEST_HR, LONGEST_HR))
    crest = min(z for _, z in sc.dam_profile)
    pool = float(top[0]) if top[0] > crest else max(sc.elev_volume[0][0] + 0.5, crest - 5.0)  # nothing runs over the dam, to either side
    still = lambda q, rises=(): (60, np.r_[[k * q for k in rises], np.full(LONGEST_HR + 2 - len(rises), q)])  # noqa: E731
    tries = ras1d_run.attempts(v, sheet)
    mine, other = ([x for x in tries if (x[0] == tries[0][0]) == same] for same in (True, False))
    starts = [((), mine), (RISES, mine), ((), other)][:3 if other else 2]
    for side in ways:
        say("Running HEC-RAS with FEMA's 100-year flow held in the solver of the dam failure")
        for k, (rises, how) in enumerate(starts):
            pl = ras_files.Plan(SID, TITLE, datetime(2000, 1, 1), LONGEST_HR, round(pool, 2), still(sc.pilot_cfs), {rs: still(q, rises) for rs, q in side.items()}, interval=ras_model._interval(float(v["step_s"])),
                                mapping_interval="10MIN", hydrograph_s=600.0, theta=float(v["theta"]), cores=int(v["cores"]), submergence_exponent=float(v["submergence_exponent"]), one=ras_model.one_d(v, sc.dam_rs), tables=False)
            road_tables.size(sc, [pl])
            their_model.size(sc, [pl], water)
            prj, why = ras_files.write(sc, [pl], out, ras_run.version_text(prog)), ""
            try:
                for more in (1, 3):
                    pl.hours = min(more * (hours + len(rises)), LONGEST_HR)
                    r = ras1d_run.compute(prog, prj, 1, pl, b, list(how), timeout_s, lambda s: say(s),  # not the progress of the whole run itself, which would take this for one of its steps
                                          stands=lambda r: _moves(r) <= STILL_FT and down(r))
                    if (moves := _moves(r)) <= STILL_FT or not down(r):  # more hours do not turn a flow around
                        break
                if not down(r):
                    why = "in its solution that flow does not run down the river"
                break
            except HecError as e:
                why = str(e)[:200]
                if k + 1 < len(starts):
                    say(f"HEC-RAS did not get through with {'that slow rise' if rises else 'all of that flow in the river from the first moment on'} ({why}). " + ("Trying its other solver" if rises else "Letting the flow rise slowly"))
        if not why:
            break
        say(f"HEC-RAS did not hold FEMA's flow in the solver of the dam failure ({why}). " + ("The comparison is the one of steady flow" if side is ways[-1] else "Letting it in right above FEMA's first cross section"))
    if why:
        return None
    # Where all of it is let in it begins from rest, and the level at the first section that has it holds the height that it needs to get going: 1.3 ft below a dam in Iowa. A dam failure comes from above with its own speed.
    # And beside a structure right below the dam the study's flow cannot come in where the study has it
    let_in = sc.pilot_cfs + np.r_[0.0, np.cumsum([side.get(x.rs, 0.0) for x in sc.valley])[:-1]]
    there = (np.abs(let_in - study) <= SAME_FLOW * np.abs(study)) & runs(r)
    there[next(i for i, x in enumerate(sc.valley) if x.rs in side) + 1] = False
    swings = swinging(r.wse, r.t_hr) if moves > STILL_FT else np.zeros(len(sc.valley))
    last = r.wse[int(np.searchsorted(r.t_hr, r.t_hr[-1] * 2 / 3)):]
    return Held(np.array([x.s for x in sc.valley]), np.where(swings > 0, (last.min(axis=0) + last.max(axis=0)) / 2, r.wse[-1]), there, round(moves, 2), swings)


def above_the_roads(sc, got: Held) -> list[list]:
    """[its station in FEMA's file, feet below the dam, feet] at each structure of FEMA's model above which the solver has the study's flood, held in the model sc, that much higher than HEC-RAS's steady flow. The report names the largest.
    A table can be off that no way of computing puts right, or the solver takes its own equation for an open river there (stretch.Road): above a highway's culvert below a dam in South Carolina (SC01285) it held FEMA's 5,481 cfs at 275.2 ft
    instead of 273.3."""
    out = []
    for x, y in zip(sc.valley, sc.valley[1:]):
        if x.theirs is None or y.theirs is None or not (x.theirs.after or x.theirs.closed) or x.theirs.known is None or y.theirs.known is None:
            continue
        level, there, _ = got.at(np.array([x.s, y.s]))
        above, below = (float(z) for z in level)
        of = [t.theirs.known[0] for t in (x, y)]
        more = above - of[0] - their_friction.share(*of, float(y.theirs.z.min())) * (below - of[1])  # what the road itself does: a miss that is there below it, too, came up the river
        if there.all() and abs(more) >= road_tables.KNOWN_FT:
            out.append([x.theirs.rs, round(float(x.s), 1), round(more, 2)])
    return out


__all__ = ["Held", "above_the_roads", "comes_in", "hold"]
