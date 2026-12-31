"""Dams above this one that fail too: the flood of each enters the reservoir in the HEC-RAS runs, and can bring it to the top of this dam.

OpenEAP's model begins at the reservoir. So the breach of a dam further up is computed on its own (cascade.simulate, from its record and the breach that the engineer approved), and its flood is put into
the reservoir whole, a little later: what the valley between the two dams holds back is left out, which is the safe side.

Sunny day: the dam above fails first. Where its flood brings the reservoir to the top of this dam, this dam fails then and not before. Where it does not, this dam fails when the reservoir stands
highest: FEMA P-946 (Section 8.2) has the flood of a dam above routed through the reservoir of this one on a fair-weather day too. The list has the other way: this dam fails at the start as it would
without it, and the flood from above comes on top. Design flood: both fail in the same storm, and the flood from above gets to the reservoir when that is at its highest.

The breach formulas go by the water behind the dam when it fails. So on the sunny day the breach is worked out for that fuller reservoir (`first`) and not for the normal pool: at a dam in Michigan 180
acre-feet stood behind it by then, and not 57."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Optional

import numpy as np

from .. import cascade as C
from ..plain import in_a_row

GROUP = "Other dams above this one"
MPH = 5.0  # how fast a dam-break flood runs down a valley (the same as in the screening corridor's first guess)
STEP_MIN = 1  # of the flow into the reservoir on a sunny day
WHEN = {"highest": "When that flood has filled the reservoir as far as it does", "start": "At the start, with that flood still on its way"}
SHORT, SHORT_FT = 0.05, 0.1  # this dam fails so much of the rise, and at least so many feet, before the highest level: HEC-RAS's own can come out a little lower
SQFT_PER_ACRE = 43560.0


@dataclass
class Wave:
    """The breach flood of a dam above as it reaches the reservoir."""
    name: str
    t_hr: np.ndarray  # from the failure of its dam
    q_cfs: np.ndarray
    lag_hr: float  # until it reaches the reservoir

    @property
    def peak(self) -> float:
        return float(self.q_cfs.max())

    @property
    def peak_hr(self) -> float:
        return float(self.t_hr[int(self.q_cfs.argmax())])

    @property
    def acft(self) -> float:
        return float(np.trapezoid(self.q_cfs, self.t_hr) * 3600 / SQFT_PER_ACRE)

    def at(self, t: np.ndarray, start: float) -> np.ndarray:
        """Its flow at the even hours t when it reaches the reservoir at `start`. The volume stays right where the steps are long against its peak."""
        q = np.interp(t - start, self.t_hr, self.q_cfs, left=0.0, right=0.0)
        whole = start + self.t_hr[-1] <= t[-1] and q.any()
        return q * self.acft / (float(np.trapezoid(q, t)) * 3600 / SQFT_PER_ACRE) if whole else q


@dataclass
class Sunny:
    """What the floods from above do to the reservoir on a sunny day, as long as this dam holds."""
    inflow: np.ndarray  # every STEP_MIN minutes
    level: np.ndarray  # of the reservoir at the same times, by level-pool routing
    crest: float  # the top of this dam

    @property
    def highest_ft(self) -> float:
        return float(self.level.max())

    @property
    def tops_hr(self) -> Optional[float]:
        """When the reservoir reaches the top of this dam. None: never."""
        return self._reaches(self.crest)

    def _reaches(self, ft: float) -> Optional[float]:
        over = np.flatnonzero(self.level >= ft)
        return float(over[0]) * STEP_MIN / 60.0 if len(over) else None

    def fails(self, v: dict) -> Optional[tuple[float, float]]:
        """(pool level, hour) at which this dam fails. None: at the start, as it would without the dams above."""
        if self.tops_hr is not None:
            return self.crest, self.tops_hr
        rise = self.highest_ft - float(self.level[0])
        if v.get("above_sunny_day") == "start" or rise <= 2 * SHORT_FT:
            return None
        ft = round(self.highest_ft - max(SHORT * rise, SHORT_FT), 2)
        return ft, self._reaches(ft)

    def flow(self, hours: float) -> np.ndarray:
        """The flow into the reservoir over a run that long."""
        more = int(np.ceil(hours * 60 / STEP_MIN)) + 1 - len(self.inflow)
        return np.r_[self.inflow, np.full(max(more, 0), self.inflow[-1])]


class First(NamedTuple):
    """What it means for this dam that others above it fail first on the sunny day."""
    level_ft: float  # of its reservoir when it fails, on the project's datum
    over: bool  # the water has reached the top of the dam
    who: str  # the dams above

    def label(self, kind: str) -> str:
        """The name of the failure. kind: how the dam would fail without them, "piping" or "structural"."""
        how = "overtopping" if self.over and kind == "piping" else kind
        return f"Sunny-day (fair weather) {how} failure after {self.who} failed" + ("" if self.over else f", with the pool at {self.level_ft:,.1f} ft")


def var(row: dict, name: str) -> str:
    from .other_dams import _key

    return f"above_{_key(row['key'])}_{name}"


def _rows(run) -> list[dict]:
    return [r for r in C.rows(run.project, run.evidence()) if r["position"] == "upstream" and (r["state"] in ("fails", "ask") or r.get("include") is not None) and C.usable(r)]


def failing(run) -> list[dict]:
    return [r for r in _rows(run) if r["include"]]


def add(s, run) -> None:
    """The variables of the dams above: whether each fails too, and the flood that it sends down."""
    rows = _rows(run)
    if not rows:
        return
    s.group = GROUP
    top = run.project.dam.name
    for r in rows:
        name = str(r.get("name") or r["key"])
        s.input(f"cascade_dams.{r['key']}.include", f"{name}, {C.where(r)}: does it fail too?",
                ("Its breach flood runs into the reservoir. " if r["include"] else "Nobody has said yet, so it holds for now. " if r["include"] is None else "") + C.finding(r, top) + ".", computed=False, kind="yesno", unsaid=True)
        if not r["include"]:
            continue
        h = C.simulate(r)
        s.add(var(r, "peak_cfs"), f"{name}: peak of its breach flood", round(float(h.peak_cfs), -1), "Worked out from its height, its storage and the breach that the breach stage asks you to approve. The whole of it is taken to reach the reservoir.",
              units="cfs", low=1, high=5e7, source="OpenEAP's breach simulation")
        s.add(var(r, "acft"), f"{name}: water that its breach brings", round(C.storage(r)), "All that its reservoir holds at the top of the dam.", units="ac-ft", low=1, high=5e7, source="National Inventory of Dams")
        s.add(var(r, "lag_hr"), f"{name}: time its flood takes to the reservoir", _lag(r), f"Its distance at {MPH:g} miles an hour.", units="hr", low=0, high=72)
    if any(r["include"] for r in rows):
        s.add("above_sunny_day", f"Sunny day: {top} fails", "highest", "Where the flood from above brings the reservoir to the top of the dam, it fails then, whatever stands here. Where it does not, FEMA P-946 (Section 8.2) still "
              "has that flood routed through the reservoir. The more water stands behind the dam when it fails, the larger the flood below it.", kind="choice", choices=WHEN)


def _lag(row: dict) -> float:
    return round(float(row.get("distance_mi") or 0.0) / MPH, 2)


def waves(run, v: dict) -> list[Wave]:
    """The breach floods from above, with the peak and the volume on the list."""
    out = []
    for r in failing(run):
        h = C.simulate(r)
        q, t = np.asarray(h.q_cfs, float), np.asarray(h.t_hr, float)
        end = int(np.flatnonzero(q > 0.002 * q.max())[-1]) + 1
        q, t = np.r_[q[:end], 0.0], np.r_[t[:end], t[end - 1] + 0.05]
        k = float(v.get(var(r, "peak_cfs")) or h.peak_cfs) / float(q.max())
        long = float(v.get(var(r, "acft")) or C.storage(r)) / (k * float(np.trapezoid(q, t)) * 3600 / SQFT_PER_ACRE)
        lag = v.get(var(r, "lag_hr"))
        out.append(Wave(str(r.get("name") or r["key"]), t * long, q * k, _lag(r) if lag is None else float(lag)))
    return out


def sunny(run, v: dict, start_ft: float, hours: float) -> Optional[Sunny]:
    """The floods from above on a sunny day, and what they do to a reservoir that stands at start_ft. None without any."""
    from ..hydrology import Reservoir, route

    ws = waves(run, v)
    if not ws:
        return None
    d = run.project.dam
    long = max(hours, max(w.lag_hr + float(w.t_hr[-1]) for w in ws) + 1.0)
    t = np.arange(int(np.ceil(long * 60 / STEP_MIN)) + 1) * STEP_MIN / 60.0
    q = float(v.get("sunny_inflow_cfs") or 0.0) + sum(w.at(t, w.lag_hr) for w in ws)
    return Sunny(q, np.asarray(route(Reservoir(d), q, STEP_MIN / 60.0, start_ft, substeps=2).elev, float), float(d.crest))


def first(run, start_ft: float) -> Optional[First]:
    """At which level this dam fails on the sunny day when dams above it fail first. For the breach stage, which comes before the HEC-RAS list: of that only what somebody has changed counts here.
    None where no dam above fails, and where this one fails at the start as it would without them."""
    mine = run.project.models
    v = {k: mine.number("ras", k) for k in mine.ras if str(k).startswith("above_")}
    v.update(sunny_inflow_cfs=mine.number("ras", "sunny_inflow_cfs"), above_sunny_day=str(mine.ras.get("above_sunny_day") or "").strip().lower())
    wave = sunny(run, v, start_ft, 1.0)
    late = wave.fails(v) if wave is not None else None
    return First(late[0], wave.tops_hr is not None, in_a_row([str(r.get("name") or r["key"]) for r in failing(run)])) if late is not None else None


def fails_at(elev: np.ndarray, trigger_ft: float) -> int:
    """The step of the storm at which this dam begins to fail: when its reservoir reaches the trigger, or stands highest where it never gets there."""
    over = np.flatnonzero(np.asarray(elev, float) >= trigger_ft - 0.005)
    return int(over[0]) if len(over) else int(np.argmax(elev))


def with_storm(ws: list[Wave], t: np.ndarray, q: np.ndarray, fails_hr: float) -> np.ndarray:
    """The flow into the reservoir in the design flood with the floods from above, each with its peak at the hour when this dam begins to fail."""
    return q + sum(w.at(t, max(fails_hr - w.peak_hr, 0.0)) for w in ws)


def said(ws: list[Wave], x: Sunny, v: dict, main: str) -> list[str]:
    """What the notes of the runs say about it."""
    who = " and ".join(w.name for w in ws)
    one, late = len(ws) == 1, x.fails(v)
    brings = f"{who} above {main} fail{'s' if one else ''} too. {'Its breach brings' if one else 'Their breaches bring'} {sum(w.acft for w in ws):,.0f} acre-feet to the reservoir, {max(w.peak for w in ws):,.0f} cfs at the peak. "
    if x.tops_hr is not None:
        sunny_day = f"On the sunny day {'it fails' if one else 'they fail'} first, the flood brings the reservoir to the top of {main} after about {x.tops_hr:.1f} hours, and {main} fails then. "
    elif late is not None:
        sunny_day = (f"On the sunny day {'it fails' if one else 'they fail'} first. The flood raises the reservoir by {x.highest_ft - x.level[0]:.1f} ft, to {x.crest - x.highest_ft:.1f} ft under the top of {main}, so it does not run over the dam. "
                     f"In this run {main} fails when its reservoir stands highest, after about {late[1]:.1f} hours. ")
    else:
        sunny_day = (f"On the sunny day the reservoir rises to {x.highest_ft:,.1f} ft at most, {x.crest - x.highest_ft:.1f} ft under the top of {main}, so that flood alone does not bring {main} down. In this run {main} fails at the start as it "
                     "would without it, and the flood from above comes on top. ")
    return [brings + sunny_day + f"In the design flood the flood from above reaches the reservoir when {main} begins to fail."]
