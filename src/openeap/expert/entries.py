"""What the user typed on the variable lists, looked at before a program runs: a value in other units than the list asks for, on another datum, or far from
what the dam's own data gives. A run takes such a value without a word and gives a wrong flood."""

from __future__ import annotations

import copy
import difflib
import math
from typing import Iterator, Optional

from ..hec import settings as ST
from . import road_entries
from .finding import Finding, Fix, Option, Question
from .fixes import KEEP, kind_of

FAR = 2.5  # times the suggestion, or its inverse
# units on the list: (what may have been typed instead, how many of those go into one of the list's)
SLIPS = {
    "ft": (("inches", 12.0), ("meters", 0.3048)), "miles": (("feet", 5280.0), ("kilometers", 1.609344)), "hr": (("minutes", 60.0), ("seconds", 3600.0)),
    "min": (("seconds", 60.0), ("hours", 1 / 60)), "s": (("minutes", 1 / 60),), "in": (("millimeters", 25.4), ("centimeters", 2.54), ("feet", 1 / 12)),
    "in/hr": (("millimeters per hour", 25.4), ("centimeters per hour", 2.54)), "sq mi": (("acres", 640.0), ("square kilometers", 2.589988)), "cfs": (("cubic meters per second", 0.0283168),),
    "%": (("a fraction", 0.01),), "": (("a value with the decimal point one place off", 10.0), ("a value with the decimal point one place off", 0.1), ("percent", 100.0)),
}
PAIRS = ("breach_no_bottom", "courant_pair")  # findings about two values together, which the checks of a finished run know as well
NEAR = 0.04  # a slip fits when the value is this close to the converted suggestion (the user's own number differs a little from OpenEAP's)


def look(sheets: dict[str, ST.Sheet], datum: float = 0.0, height: float = math.nan) -> list[Finding]:
    """One finding for every value that looks like a slip. datum: NAVD88 minus the project's elevations; height: of the dam."""
    return [f for s in sheets.values() for f in _astray(s)] + [f for s in sheets.values() for v in s.vars if v.changed and v.kind == "number" and not v.key.startswith("road_") for f in _one(v, datum, height)] + (
        [*road_entries.look(sheets["ras"], datum), *_pairs(sheets["ras"], height)] if "ras" in sheets else [])  # what stands under a road is held against the road, not against OpenEAP's guess


def _pairs(s: ST.Sheet, height: float) -> Iterator[Finding]:
    """Values that are fine one by one and wrong together. After a run the checks see the same, but with these two HEC-RAS can go unstable first, and it does not say why."""
    has, typed = s.values(), {v.key for v in s.changed}
    for sid, flood in (("sdf", "design flood"), ("sunny_day", "sunny-day failure")):
        width, slope = (f"{sid}_{x}" for x in ("bottom_width_ft", "side_slope"))
        if has.get(f"{sid}_mode") != "piping" or not {width, slope, f"{sid}_mode"} & typed or not height > 0 or width not in has:
            continue
        w, wide = float(has[width]), float(has[width]) + float(has[slope]) * height
        if w < 0.25 * wide:
            yield Finding("breach_no_bottom", "check", f"In the {flood} the dam fails by piping, and the breach is {w:,.1f} ft wide at its bottom, but about {wide:,.0f} ft on average. As long as the hole has a roof, HEC-RAS lets water "
                          "through only over the bottom width. So hardly anything runs out at first, and then the whole flood comes at once, or HEC-RAS goes unstable.", confidence=0.9, source="entry", run=sid, about=width,
                          numbers={"has": w, "expected": 0.5 * wide})
    low, high = (float(has.get(k) or math.nan) for k in ("courant_min", "courant_max"))
    if low > 0.5 * high and {"courant_min", "courant_max"} & typed:
        yield Finding("courant_pair", "check", f"HEC-RAS is to halve its interval above a Courant number of {high:g} and to double it below {low:g}. A step that is halved then falls below the lower number at once, so the interval goes up and "
                      "down without end.", confidence=0.9, source="entry", about="courant_min", numbers={"has": low, "expected": float(f"{0.4 * high:.2g}")})


def one(v: ST.Var, datum: float = 0.0, height: float = math.nan) -> Optional[Finding]:
    """The same for a value that has just been typed."""
    return next(_one(v, datum, height), None) if v.changed and v.kind == "number" else None


def _astray(s: ST.Sheet) -> Iterator[Finding]:
    """What was typed into the project file by hand and is used nowhere: a value that its line can't take, and a name that is written wrong."""
    where = f"models.{s.program}"
    for key, why in s.refused.items():
        v = s.var(key)
        yield _asked("entry_refused", v, f"The project file has {s.own(key)!r} for {v.label} ({where}.{key}), and the list can't take it. {why}. So the run would use OpenEAP's value, {v.shown_suggestion}{_u(v)}, and not yours.",
                     [Fix(f"{v.label}: {v.shown_suggestion}{_u(v)} (OpenEAP's value)", {s.program: {key: None}}, v.why, kind=kind_of(key), sure=0.7)], "Which value should the runs use?")
    for key, x in s.astray.items():
        if key.startswith(("road_", "cascade_", "above_")):  # of a road or another dam that is no longer in the model
            continue
        near = difflib.get_close_matches(key, [v.key for v in s.vars if v.kind != "note" and v.key not in s.refused], 1, 0.75)
        if near and key not in _other_kind(s):
            v = s.var(near[0])
            yield _asked("entry_unknown", v, f"The project file has a value for {key} ({x}) under {where}. The list has no line of that name, so nothing uses it. The nearest one is {near[0]}: {v.label}, now {v.shown}{_u(v)}.",
                         [Fix(f"{v.label}: {x}{_u(v)}", {s.program: {key: None, near[0]: x}}, "Your value under the right name.", kind=kind_of(near[0]), sure=0.8),
                          Fix(f"Take {key} out", {s.program: {key: None}}, f"{v.label} stays at {v.shown}{_u(v)}.", kind="solver", sure=0.5)], f"Did you mean {near[0]}?", key)


def _other_kind(s: ST.Sheet) -> set[str]:
    """The names on the list of the other kind of HEC-RAS model. A value for 2D waits in the project file while 1D is chosen."""
    if s.program != "ras":
        return set()
    from ..hec import session

    run = copy.copy(s.run)
    run.project = s.run.project.model_copy(deep=True)
    run.project.models.ras["method"] = "1d" if s.get("method") == "2d" else "2d"
    return {v.key for v in session.sheet(run, "ras").vars}


def _asked(id: str, v: ST.Var, says: str, fixes: list[Fix], question: str, about: str = "") -> Finding:
    options = [Option(f.label, f.effect, f.changes) for f in fixes] + [Option(KEEP, "The runs use OpenEAP's value, and the report says so.", {})]
    return Finding(id, "check", says, confidence=0.95, source="entry", fixes=fixes, question=Question(id, question, options, 0, ""), about=about or v.key)


def _level(v: ST.Var) -> bool:
    return "datum" in v.units or v.key.endswith(("_elev_ft", "_trigger_ft"))


def _one(v: ST.Var, datum: float, height: float) -> Iterator[Finding]:
    try:
        x, s = float(v.value), float(v.suggested)
    except (TypeError, ValueError):
        return
    if _level(v):
        yield from _elevation(v, x, s, datum, height)
        return
    if x <= 0 or s <= 0:
        return
    r = math.log(x / s)
    unit = v.units.split(",")[0]
    if abs(r) > 0.8 or kind_of(v.key) == "input" and abs(r) > 0.45:  # a small change is a choice
        for name, k in SLIPS.get(unit, ()):
            if abs(r - math.log(k)) < NEAR and (k > 1.5 or k < 0.67):
                same = "about the same" if abs(r - math.log(k)) > 0.002 else "the same"
                yield _finding("entry_units", v, x, s, f"{v.label} is {v.shown}{_u(v)}, and OpenEAP has {v.shown_suggestion}{_u(v)}. That is {same} value in {name}. "
                               + (f"The list wants {_long(unit)}." if unit else "Look at the decimal point."), 0.9, x / k, f"{v.shown} {name}" if unit else "")
                return
    if kind_of(v.key) == "input" and abs(r) > math.log(FAR):
        yield _finding("entry_far", v, x, s, f"{v.label} is {v.shown}{_u(v)}, {_times(x / s)} the {v.shown_suggestion}{_u(v)} that OpenEAP works out from the dam's own data. The flood follows it.", 0.6)


def _elevation(v: ST.Var, x: float, s: float, datum: float, height: float) -> Iterator[Finding]:
    d = x - s
    if abs(datum) > 5 and abs(d - datum) < max(1.0, 0.02 * abs(datum)):
        yield _finding("entry_datum", v, x, s, f"{v.label} is {v.shown} ft, {abs(d):.1f} ft {'above' if d > 0 else 'below'} OpenEAP's {v.shown_suggestion} ft. That is just the difference between NAVD88 and this project's own elevations "
                       f"({datum:+.1f} ft), so it looks like a NAVD88 elevation. The list wants the project's own.", 0.92, x - datum, f"{v.shown} ft NAVD88")
    elif s > 20 and abs(x / s - 0.3048) < 0.02:
        yield _finding("entry_units", v, x, s, f"{v.label} is {v.shown}, and OpenEAP has {v.shown_suggestion} ft. That is the same elevation in meters. The list wants feet.", 0.9, x / 0.3048, f"{v.shown} meters")
    elif height == height and abs(d) > 0.5 * height:
        yield _finding("entry_far", v, x, s, f"{v.label} is {v.shown} ft, {abs(d):.1f} ft {'above' if d > 0 else 'below'} the {v.shown_suggestion} ft that OpenEAP works out. The whole dam is only {height:.0f} ft high.", 0.75)


def _finding(id: str, v: ST.Var, x: float, s: float, says: str, sure: float, meant: float = math.nan, words: str = "") -> Finding:
    """meant: the user's own number in the units of the list, when the slip says which it is; words: the number as it was meant."""
    kind = kind_of(v.key)
    fixes = [Fix(f"{v.label}: {v.shown_suggestion}{_u(v)} (OpenEAP's value)", {v.program: {v.key: None}}, v.why, kind=kind, sure=sure)]
    own = float(f"{meant:.4g}") if not _level(v) else round(meant, 2)
    if meant == meant and abs(own - s) > 0.005 * abs(s) and (v.low is None or own >= v.low) and (v.high is None or own <= v.high):  # not just OpenEAP's value again
        fixes.insert(0, Fix(f"{v.label}: {own:g}{_u(v)}", {v.program: {v.key: own}}, f"That is your {words} in the units of the list." if words else "Your own number with the decimal point in its place.", kind=kind, sure=sure))
    options = [Option(f.label, f.effect, f.changes) for f in fixes] + [Option(KEEP, "The runs use your value, and the report says why.", {})]
    return Finding(id, "check", says, confidence=sure, source="entry", fixes=fixes, question=Question(id, f"Is {v.shown}{_u(v)} what you meant?", options, 0, ""), about=v.key, numbers={"has": x, "expected": s})


def _u(v: ST.Var) -> str:
    return f" {v.units.split(',')[0]}" if v.units else ""


def _long(unit: str) -> str:
    return {"ft": "feet", "hr": "hours", "min": "minutes", "s": "seconds", "in": "inches", "in/hr": "inches per hour", "sq mi": "square miles", "cfs": "cubic feet per second", "%": "percent"}.get(unit, unit)


def _times(r: float) -> str:
    return f"{r:,.1f} times" if r >= 1 else f"only {100 * r:.0f}% of"
