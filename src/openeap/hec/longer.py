"""A HEC-RAS model that ends where the dam's failure still matters: how small its share in the flood has to be before a study may end, how much longer the model should be, and the run that goes on there
once the user has said yes.

The incremental rise is how much higher the design flood gets at a place when the dam fails than when it holds. FEMA P-946 (8.1.2) follows the design flood down to where that is 2 ft or less. It asks for 1 ft where the
land is not rural, or where people cannot be warned and get out in time. For a sunny-day failure (8.1.1) it names other ends: the flood stays in the channel, no homes stand in its way and none are to be expected, or it
runs into a large reservoir, a bay or the ocean.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional, Sequence

import numpy as np

from ..plain import Unreadable
from ..research import gaps
from ..research.downstream import BIN_MI
from .hms_model import HecError
from .large_river import LargeRiver, left
from .river_end import RiverEnd

REFERENCE = "FEMA P-946 (2013), 8.1.1 and 8.1.2"
RULE = "FEMA P-946 lets a study end where the dam's failure raises the design flood by 2 ft or less, and by 1 ft or less near towns and where people cannot be warned in time."
SUNNY_ENDS = "The study of a sunny-day failure may also end where the flood stays in the channel, or where no homes stand in its way and none are to be expected."
OPEN_FT, TIGHT_FT = 2.0, 1.0  # what the failure may still add at the end of a study: in open country, and where people live close together or have no time to leave
BUILT_UP = 200.0  # buildings to the square mile. As many homes the Census Bureau asked of land to count as urban in 2020
LEAST_WIDE_MI = 0.25  # a narrower flood counts as this wide, or two farms in a gorge would be a town
WARNED_HR = 1.0  # the Bureau of Reclamation (DSO-99-06) calls a warning adequate that comes more than an hour ahead of the flood
SUNNY_FT = 1.0  # from here on the sunny-day flood is one: what the arrival times count from
DEPTH_POWER = 0.45  # how the depth of a flood goes with its flow in a valley
FALLS = 0.15  # below the river that OpenEAP has looked at, the rise loses this much a mile. At 249 dams of the expert lab that gives 1.4 times the true length in the middle
ROOM, ROOM_MI = 1.25, 0.5  # the length on paper is stretched by this. In 224 trials the model was then long enough in 94 of 100 (2 ft) and 88 of 100 (1 ft)
MOST = 3.0  # and in one step it gets at most this many times as long as the last one, and a mile
FAR_MI = 100.0  # how far down a river OpenEAP looks


@dataclass(frozen=True)
class End:
    """What the floods still do at the last cross section of a model."""
    mile: float
    adds_ft: Optional[float] = None  # the incremental rise. None where the design flood was not run both ways
    after_hr: Optional[float] = None  # the design flood gets there so long after the failure begins
    sunny: bool = False  # the sunny-day flood still raises the river there by 1 ft or more
    sunny_ft: Optional[float] = None  # by how much. None in results that do not say
    depth_ft: float = 0.0  # how deep that flood is there


@dataclass(frozen=True)
class Limit:
    """What the failure may still add to the design flood where the study ends."""
    ft: float
    why: str  # one or more sentences: OpenEAP's reason for its own number, also where the user has another
    own: Optional[float] = None  # OpenEAP's number, where the user has another

    @property
    def users(self) -> bool:
        return self.own is not None


@dataclass(frozen=True)
class Offer:
    """A longer model."""
    to_mi: float
    look_mi: Optional[float] = None  # OpenEAP has to look so far down the river first. None: it has
    until: str = ""  # why the model may end there in any case, as in "where the stream runs into the Savannah River"
    guess_mi: Optional[float] = None  # how far it will probably have to go in the end, where that is more than one step


def rises(scenarios: dict[str, list[dict]]) -> list[tuple[float, float]]:
    """The incremental rise at each cross section down the river: [(river mile, ft)]. Empty where the design flood was not run both with and without the failure."""
    held = sorted((float(r["river_mile"]), float(r["peak_wse_ft"])) for r in scenarios.get("sdf_no_breach", []) if r.get("peak_wse_ft") is not None)
    fails = sorted((float(r["river_mile"]), float(r["peak_wse_ft"])) for r in scenarios.get("sdf", []) if r.get("peak_wse_ft") is not None)
    out = []
    for mile, top in fails:
        near = min(held, key=lambda x: abs(x[0] - mile), default=None)
        if near is not None and abs(near[0] - mile) < 0.05:
            out.append((mile, top - near[1]))
    return out


def sunny_rises(scenarios: dict[str, list[dict]]) -> list[tuple[float, float]]:
    """How much the flood of a sunny-day failure raises the river at each cross section: [(river mile, ft)]. Empty in results that do not say."""
    return sorted((float(r["river_mile"]), float(r["rise_ft"])) for r in scenarios.get("sunny_day", []) if r.get("rise_ft") is not None)


def under(rise: Sequence[tuple[float, float]], ft: float) -> Optional[float]:
    """The river mile from which on the failure adds no more than so many feet. None where it still adds more at the last section."""
    over = [i for i, (_, x) in enumerate(rise) if x > ft]
    if not over:
        return rise[0][0] if rise else None
    return None if over[-1] == len(rise) - 1 else rise[over[-1] + 1][0]


def falls(rise: Sequence[tuple[float, float]]) -> str:
    """How the incremental rise goes down the river, in words. rise: of rises()."""
    if not rise:
        return ""
    (at, most), (mile, last) = max(rise, key=lambda x: x[1]), rise[-1]
    if most < 0.05:
        return "The dam's failure raises the design flood nowhere by as much as 0.1 ft."
    low = {f"{m:.1f}": f"{ft:g} ft or less from river mile {m:.1f} on" for ft in (OPEN_FT, TIGHT_FT) if most > ft and (m := under(rise, ft)) is not None}  # where both begin at one place the smaller one says it all
    return (f"The dam's failure raises the design flood by {'up to ' if len(rise) > 1 else ''}{most:.1f} ft, {'right below the dam' if at < 0.05 else f'at river mile {at:.1f}'}." + (f" This incremental rise is {' and '.join(low.values())}." if low else "")
            + (f" At river mile {mile:.1f}, where the model ends, it is {'still ' if last > TIGHT_FT else ''}{max(last, 0.0):.1f} ft." if len(rise) > 1 else ""))


def sunny_falls(rise: Sequence[tuple[float, float]]) -> str:
    """The same of the sunny-day flood. rise: of sunny_rises()."""
    (at, most), (mile, last) = max(rise, key=lambda x: x[1]), rise[-1]
    return (f"How much the flood of a sunny-day failure raises the river: up to {most:.1f} ft, {'right below the dam' if at < 0.05 else f'at river mile {at:.1f}'}. At river mile {mile:.1f}, where the model ends, it is "
            f"{'still ' if last >= SUNNY_FT else ''}{max(last, 0.0):.1f} ft. The model is long enough where it is less than {SUNNY_FT:g} ft.")


def end_of(scenarios: dict[str, list[dict]]) -> Optional[End]:
    """None without the results of a flood with the failure."""
    last = {sid: max(rows, key=lambda r: r["river_mile"]) for sid, rows in scenarios.items() if rows}
    if not any(sid in last for sid in ("sdf", "sunny_day")):
        return None
    a, b, c = last.get("sdf"), last.get("sdf_no_breach"), last.get("sunny_day") or {}
    both = a and b and abs(a["river_mile"] - b["river_mile"]) < 0.05
    return End(max(r["river_mile"] for r in last.values()), a["peak_wse_ft"] - b["peak_wse_ft"] if both else None, a.get("arrival_hr") if a else None, c.get("arrival_hr") is not None,
               c.get("rise_ft"), c.get("max_depth_ft") or 0.0)


# ------------------------------------------------------------------ how small is small


def _homes(ev) -> dict[int, tuple[int, int]]:
    """{half mile of the river: (buildings in the flood's way, people in them)}"""
    out: dict[int, tuple[int, int]] = {}
    for g in ev.first("downstream.buildings") or []:
        k = int(float(g["river_mile"]) // BIN_MI)
        n, who = out.get(k, (0, 0))
        out[k] = (n + int(g.get("count") or 0), who + int(g.get("population") or 0))
    return out


def _town(ev, sections: list[dict], a: float, b: float) -> Optional[tuple[float, int]]:
    """The first half mile of the river between two miles where the buildings in the flood's way stand as close as in a town: (where it begins, how many)."""
    at, wide = [float(x["river_mile"]) for x in sections], [(float(x["left_ft"]) + float(x["right_ft"])) / 5280.0 for x in sections]
    for k, (n, _) in sorted(_homes(ev).items()):
        if (k + 1) * BIN_MI > a and k * BIN_MI < b and n >= BUILT_UP * BIN_MI * max(float(np.interp((k + 0.5) * BIN_MI, at, wide)), LEAST_WIDE_MI):
            return k * BIN_MI, n
    return None


def _hours(h: float) -> str:
    m = round(60 * h)
    return f"{m} minutes" if m < 100 else f"{m // 60}:{m % 60:02d} hours"


def _number(n: int, one: str, many: str) -> str:
    return f"{n:,} {one if n == 1 else many}"


def suggested(ev, sections: list[dict], end: End) -> tuple[float, str]:
    """What the failure may still add where the study ends, and why: from the people on the way down to where it adds less than 1 ft. sections: of the screening flood."""
    if end.adds_ft is None or end.adds_ft <= TIGHT_FT:
        return OPEN_FT, ""  # it may end there either way
    if ev is None or not sections:
        return TIGHT_FT, _unknown("nobody has looked the river below the dam up")
    to, seen = max(_down_to(sections, end, TIGHT_FT), end.mile + BIN_MI), float(sections[-1]["river_mile"])
    town = _town(ev, sections, end.mile, to)
    if town:
        return TIGHT_FT, (f"Further down, {_number(town[1], 'building stands', 'buildings stand')} in the flood's way in the half mile from river mile {town[0]:g} on. That is as close as in a town ({BUILT_UP:g} and more to "
                          "the square mile).")
    if not ev.get("downstream.buildings"):
        return TIGHT_FT, _unknown(gaps.why(ev, "downstream.buildings") or "the buildings below the dam have not been looked up")
    if end.mile > seen - BIN_MI:
        return TIGHT_FT, _unknown(f"it has looked down to river mile {seen:.1f} so far")
    n = sum(x[0] for k, x in _homes(ev).items() if (k + 1) * BIN_MI > end.mile and k * BIN_MI < to)
    stand = f"{_number(n, 'building stands', 'buildings stand')} in the flood's way there" if n else "no building stands in the flood's way there"
    if n and end.after_hr is not None and end.after_hr <= WARNED_HR:
        return TIGHT_FT, (f"Further down, {stand.removesuffix(' there')}, and the flood comes to the end of the model {_hours(end.after_hr)} after the dam begins to fail. To warn people and get them out takes more than "
                          "an hour (Bureau of Reclamation, DSO-99-06).")
    late = f", and the flood needs {_hours(end.after_hr)} to the end of the model" if n and end.after_hr is not None else ""
    return OPEN_FT, f"Below the end of the model lies open country: {stand}{late}. Take 1 ft if the people further down have no reliable way to be warned."


def _unknown(why: str) -> str:
    return f"OpenEAP does not know who lives further down: {why.rstrip('.')}. So it goes by the smaller of the two numbers."


def limit(run, end: End, sections: list[dict], own: Optional[float] = None) -> Limit:
    """The user's own number (own, or that of the project file, or that of a limits file of their own), else OpenEAP's."""
    ft, why = suggested(run.evidence(), sections, end)
    own = own or run.project.end_rise_ft
    if own is None and (said := float(run.limits["hydraulics"]["incremental_rise_ft_significant"])) != OPEN_FT:
        own = said
    return Limit(ft, why) if own is None or own == ft else Limit(own, why, ft)


# ------------------------------------------------------------------ how long


def _shape(sections: list[dict], sunny: bool) -> tuple[np.ndarray, np.ndarray]:
    """(river miles, how much the failure adds there on paper): of the quick flood that the look-up follows down the river. Only its shape counts: HEC-RAS has the size."""
    m, q, y = (np.array([float(x[k]) for x in sections]) for k in ("river_mile", "q_cfs", "depth_ft"))
    share = np.clip(np.array([left(x) for x in sections]) / np.maximum(q, 1.0), 0.0, 1.0)
    return m, y * (share**DEPTH_POWER if sunny else 1.0 - (1.0 - share) ** DEPTH_POWER)


def _falls_to(m: np.ndarray, adds: np.ndarray, at: float, now: float, ft: float) -> float:
    """The river mile where a rise that is `now` at mile `at` has come down to so many feet. Further down than anybody has looked it falls evenly."""
    far = np.linspace(at, max(float(m[-1]), at), 400)
    g = now / max(float(np.interp(at, m, adds)), 0.05) * np.interp(far, m, adds)
    over = np.flatnonzero(g > ft)
    if not len(over):
        return at
    return float(far[over[-1] + 1]) if over[-1] < len(far) - 1 else float(far[-1]) + math.log(float(g[-1]) / ft) / FALLS


def _down_to(sections: list[dict], end: End, ft: float) -> float:
    return _falls_to(*_shape(sections, False), end.mile, float(end.adds_ft or 0.0), ft)


def offer(sections: list[dict], end: End, ft: float, river: Optional[LargeRiver] = None, mouth: Optional[RiverEnd] = None, last: bool = False) -> Optional[Offer]:
    """How far down the model should go. None where nothing is left to follow, or where there is no river further down. river, mouth: where a study may end in any case. last: nothing comes below the last section."""
    seen = math.floor(100.0 * float(sections[-1]["river_mile"]) + 1e-6) / 100.0
    falls, to = [], []
    if end.adds_ft is not None and end.adds_ft > ft:
        falls.append(_down_to(sections, end, ft))
        to.append(end.mile + ROOM * (falls[-1] - end.mile) + ROOM_MI)
    if end.sunny:
        falls.append(_falls_to(*_shape(sections, True), end.mile, max(end.sunny_ft or end.depth_ft, SUNNY_FT), SUNNY_FT))
        to.append(falls[-1])
    if not to or end.mile > FAR_MI - 0.5 or last and end.mile > seen - 0.1:
        return None
    guess, step, ends = max(to), MOST * end.mile + 1.0, seen if last else FAR_MI
    far = min(guess, step)
    for x, stop, where in ((river, river and river.end_mi, "where the stream runs into {0.name}"), (mouth, mouth and mouth.mile, "where the river {0.says}")):
        if x is not None and end.mile < stop - 0.3 and stop <= seen + 0.05:
            if stop - 0.3 <= far:
                return Offer(min(stop, seen), until=where.format(x))
            ends = min(ends, stop)
    far = min(max(math.ceil(2.0 * far - 0.01), math.ceil(2.0 * end.mile + 0.99)) / 2.0, FAR_MI)
    got = Offer(min(far, seen)) if far <= seen or last or max(falls) <= seen and end.mile < seen - 0.5 else Offer(far, look_mi=further(far))
    guess = min(math.ceil(2.0 * guess - 0.01) / 2.0, ends)
    return replace(got, guess_mi=guess) if guess > max(step, got.to_mi) + 0.5 else got


def further(miles: float) -> float:
    """How far down the river to look for a model of this length: a little past its end, where another road or stream can matter."""
    return min(float(math.ceil(max(miles + 1.0, 1.1 * miles))), FAR_MI)


# ------------------------------------------------------------------ in words


@dataclass(frozen=True)
class Longer:
    """What the page, the gate and the troubleshooter say where a model ends."""
    end: End
    limit: Limit
    offer: Optional[Offer] = None
    past: str = ""  # who is not on the maps yet, as a sentence
    seen_mi: float = 0.0  # how far down the river OpenEAP has looked
    no_further: bool = False  # nothing comes below the river looked at: it ends in the sea, say
    at_water: bool = False  # the model ends where the stream runs into a large river, or where the river itself ends. There the room for the flood counts, and not what the failure adds
    stuck: str = ""  # why OpenEAP can't make a longer model where one is needed
    changed: bool = False  # somebody changed the model in HEC-RAS, and a longer one is OpenEAP's own again

    @property
    def still(self) -> list[str]:
        """What the floods still do there, as parts of a sentence. Empty where the study may end."""
        e = self.end
        return ([f"the dam's failure still raises the design flood by {e.adds_ft:.1f} ft"] if e.adds_ft is not None and e.adds_ft > self.limit.ft else []) + (
            [f"the sunny-day flood still raises the river by {f'{e.sunny_ft:.1f} ft' if e.sunny_ft is not None and e.sunny_ft >= SUNNY_FT else '1 ft or more'}"] if e.sunny else [])

    @property
    def rule(self) -> str:
        """What the design flood is held against here, and why."""
        x = self.limit
        return f"{RULE} " + (f"This project goes by {x.ft:g} ft. OpenEAP would take {x.own:g} ft. {x.why}" if x.users else f"OpenEAP goes by {x.ft:g} ft here. {x.why}").rstrip()

    @property
    def step(self) -> str:
        """That the offer is only a step, where it is."""
        return f"OpenEAP guesses that the model has to go down to about river mile {self.offer.guess_mi:g} in the end. From a model of {self.end.mile:.3g} miles such a guess is rough." if self.offer and self.offer.guess_mi else ""

    @property
    def way(self) -> str:
        """How a longer model comes about, or why it can't."""
        o = self.offer
        if o is None:
            return self.stuck
        return (f"A model down to river mile {o.to_mi:g}, {o.until}, is long enough." if o.until else f"{self.step} The next one goes down to mile {o.to_mi:g} and shows more." if o.guess_mi else
                f"A model down to river mile {o.to_mi:g} should be long enough.") + (
            f" OpenEAP has looked {self.seen_mi:.3g} miles down the river so far and looks further first." if o.look_mi else "") + (
            " It is OpenEAP's own model again, without what somebody changed in HEC-RAS." if self.changed else "") + (
            f" The button below this line on the page Run and review makes it, or `openeap models <project file> --to-mile {o.to_mi:g}`.")


def not_on_the_maps(ev, mile: float) -> str:
    """Who and what the flood on paper reaches below the end of the model, as far as OpenEAP has looked."""
    if ev is None:
        return ""
    rows = [x for k, x in _homes(ev).items() if (k + 0.5) * BIN_MI > mile]
    n, who = sum(x[0] for x in rows), sum(x[1] for x in rows)
    past = lambda key: sum(float(x.get("river_mile") or 0.0) > mile + 0.1 for x in ev.first(key) or [])  # noqa: E731
    roads, places = past("downstream.road_crossings"), past("downstream.critical_facilities")
    parts = ([_number(n, "building", "buildings") + (f" with about {who:,} people" if who else "")] if n else []) + ([_number(places, "school, hospital or other important place", "schools, hospitals and other important places")] if places else []) + (
        [_number(roads, "road or railroad crossing", "road and railroad crossings")] if roads else [])
    return f"Further down, the river comes to {', '.join(parts[:-1]) + ' and ' + parts[-1] if len(parts) > 1 else parts[0]} that a flood can reach and that are not on these maps." if parts else ""


def of(run, scenarios: dict[str, list[dict]], ours: bool = True, ft: Optional[float] = None) -> Optional[Longer]:
    """What there is to say about the end of these runs. ours: OpenEAP made the model, so it can make a longer one. ft: what the failure may still add there, in the place of the number that counts today. None without a
    flood with the failure."""
    from . import ras_model
    from .ras_scene import Reach

    end = end_of(scenarios)
    if end is None:
        return None
    try:
        reach = Reach.of(run)
    except HecError:
        reach = None
    sections = reach.sections if reach is not None else []
    lim, ev = limit(run, end, sections, ft), run.evidence()
    if not ours or reach is None:
        return Longer(end, lim, past=not_on_the_maps(ev, end.mile), stuck="Extend the HEC-RAS model further down the river.")
    way = offer(sections, end, lim.ft, reach.large_river, reach.river_end, reach.last)
    stuck = "" if way else f"OpenEAP looks at most {FAR_MI:g} miles down a river. Model the rest by hand." if end.mile > FAR_MI - 0.5 else f"{reach.no_further}, so there is no river to model further down."
    water = any(x is not None and x.ends(end.mile) for x in (reach.large_river, reach.river_end))
    return Longer(end, lim, way, not_on_the_maps(ev, end.mile), reach.length_mi, reach.last, water, stuck, bool(ras_model.last(run).get("by_hand")))


def before(run, mile: float) -> Optional[Longer]:
    """The same before HEC-RAS has run, for a model that is to end at this mile: from the quick flood on paper. Held against 66 HEC-RAS runs, it was right about the end of the model at 54. None where the study may end
    there, or where no longer model can be made."""
    from .ras_scene import Reach

    try:
        reach = Reach.of(run)
    except HecError:
        return None
    if any(x is not None and x.ends(mile) for x in (reach.large_river, reach.river_end)):
        return None
    end = End(mile, float(np.interp(mile, *_shape(reach.sections, False))))
    lim = limit(run, end, reach.sections)
    way = offer(reach.sections, end, lim.ft, reach.large_river, reach.river_end, reach.last) if (end.adds_ft or 0.0) > lim.ft else None
    return Longer(end, lim, way, not_on_the_maps(run.evidence(), mile), reach.length_mi, reach.last) if way else None


def now(run, ft: Optional[float] = None) -> Optional[Longer]:
    """The same of the results that the project has from OpenEAP's own runs. None without them."""
    from . import ras_model
    from .ras import profiles

    try:
        return of(run, profiles(ras_model.results(run)), ft=ft)
    except (HecError, Unreadable, OSError):
        return None


__all__ = ["End", "Limit", "Longer", "Offer", "REFERENCE", "RULE", "SUNNY_ENDS", "before", "end_of", "falls", "further", "limit", "not_on_the_maps", "now", "of", "offer", "rises", "suggested", "sunny_falls", "sunny_rises", "under"]
