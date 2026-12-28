"""A HEC-HMS model that somebody else made, looked over: every watershed, every reach and every reservoir of one run.

    look(r, known)     what is wrong or odd in it. r: what hec/hms_read.py computed; known: what OpenEAP knows about the dam, when there is a project of it
    sums(r)            the run in a few numbers

Such a model may be a design flood, a storm of the past or a unit hydrograph, and may have thirty watersheds and three reservoirs. So a rule holds for each of them by itself, one finding names all
places where it does not, and what only a design flood has to fulfil is not asked of a storm of the past.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Iterator, Optional

import numpy as np

from ..hec.hms_read import Block, Element, Model, Ran, outlets, places
from . import messages, storm, trained
from .checks import WIDENS, acft, cfs, ft, hrs, widening, widens_says
from .finding import Finding, Place
from .storm import NAN, creager, log2, usual_lag

DESIGN = re.compile(r"pmp|pmf|spf|probable|design|\bidf|\b(2|5|10|20|25|50|75|100|200|250|500|750|1,?000|2,?000|2,?500|5,?000|10,?000)[ -]?-?(yr|year)|\b1 (in|/) ?\d|aep|percent|hypothetical|hmr", re.I)
PAST = re.compile(r"calib|valid|event|observ|histor|(?<!\d)(18|19|20)\d\d(?!\d)|\b(jan|feb|mar|apr|may|jun|jul|aug|sept?|oct|nov|dec)[a-z]* ?'?\d\d\b", re.I)
HARMLESS = re.compile(r"(WARNING (10312|20657|21360|25404|40503|40013|40017|40257|42294|45242)|ERROR (10308|21353))\b")
# rain that is missing (`_storm` looks where), measured flow and snow that the run is only compared with, shorter steps in a reservoir, plants that drink a little more or less
MADE_UP = re.compile(r"hypothetical|frequency|hmr|standard project|scs", re.I)  # ways of HEC-HMS to make a storm that never fell
SLOWEST, FASTEST = 2.6, 3.3  # a lag six times as long as usual for the size of a watershed, or a tenth of it, as in a town with storm drains (powers of two)
WEIR = (2.4, 4.2)  # HEC gives 2.6 to 4.0 for spillways and 2.6 to 3.3 for the tops of dams, in feet
WETTEST = {24: 50.0, 72: 60.0}  # inches: the probable maximum precipitation of the Gulf coast stays below (HMR 51: 47 in 24 hours, 55 in 72)
MUCH_A_DAY = 15.0  # inches: in 33 of the 50 states no rain gage has the record of such a day (NOAA's State Climate Extremes Committee), so a storm of the past that brings it may be in millimeters
SPILLS = ("Spillway", "Dam Top")
OWN_SIDE = re.compile(r"joins the river .* below the dam", re.I)  # so OpenEAP writes a side stream of the valley into its own models. HEC-RAS takes it from there
SLIPS = ((640.0, "Acres typed as square miles"), (2.59, "Square kilometers typed as square miles"), (1 / 2.59, "Square miles typed as square kilometers"), (259.0, "Hectares typed as square miles"),
         *((10.0**i, "Digits that are lost or a decimal point in the wrong place") for i in (-3, -2, -1, 1, 2, 3)))  # what an area is too large by


def num(x: float, places: int = 3) -> str:
    """1390 as 1,390 and 0.02345 as 0.0234: what a person would write."""
    return f"{x:,.0f}" if abs(x) >= 10 ** (places - 1) else f"{x:.{places}g}"


def purpose(r: Ran) -> str:
    """"design", "past", or "unit" for a run that puts one inch on the watershed. "" where nothing tells."""
    m = r.model
    rain = [w["rain_in"] for w in (watershed(r, e) for e in m.of("Subbasin")) if w["rain_in"] == w["rain_in"]]
    if rain and max(rain) < 1.1 and min(rain) > 0.9:
        return "unit"
    if MADE_UP.search(m.storm):
        return "design"
    names = _names(m)
    if DESIGN.search(names):
        return "design"
    if PAST.search(names) or m.hours > 14 * 24:  # weeks of rain are a record of what fell
        return "past"
    return "design" if rain and max(rain) > 8 else ""


def largest(m: Model) -> bool:
    """Whether this is the probable maximum storm itself, and not a share of it."""
    return bool(re.search(r"pmp|pmf|probable", _names(m), re.I)) and not re.search(r"half|percent|%|\d", m.run)


def _names(m: Model) -> str:
    """What the author called this run and its storm."""
    return " | ".join([m.run, m.basin, *(b.name for b in m.met if b.kind == "Meteorology"), *(g for v in m.rain_gages.values() for g in v), *(e.name for e in m.of("Source"))])


def _share(x: np.ndarray, n: int) -> float:
    c = np.concatenate([[0.0], np.cumsum(np.nan_to_num(x))])
    n = min(max(n, 1), len(x))
    return float((c[n:] - c[:-n]).max())


def watershed(r: Ran, e: Element) -> dict[str, float]:
    """One watershed in a few numbers. NaN where the run does not tell."""
    dt, area = r.model.dt_min / 60.0, e.num("Area")
    q, rain, kept, off = (r.get(e.name, x) for x in ("FLOW", "PRECIP-INC", "PRECIP-LOSS", "PRECIP-EXCESS"))
    if kept is not None and off is not None and (rain is None or r.model.snow):
        rain = kept + off
    o = {"area_sqmi": area, "rain_in": NAN, "runoff_in": NAN, "runoff_share": NAN, "burst_1h": NAN, "day_in": NAN, "three_days_in": NAN, "peak_cfs": NAN, "end_vs_peak": NAN, "peak_place": NAN,
         "creager": NAN, "base_share": NAN, "steps_on_rise": NAN, "lag_hr": NAN, "lag_vs_area": NAN, "unit_in": NAN}
    if rain is not None:
        o["rain_in"] = float(np.nansum(rain))
        o["day_in"], o["three_days_in"] = _share(rain, round(24 / dt)), _share(rain, round(72 / dt))
        o["burst_1h"] = _share(rain, round(1 / dt)) / o["day_in"] if o["day_in"] > 0 and dt <= 1 else NAN
        if off is not None and o["rain_in"] > 0:
            o["runoff_in"] = float(np.nansum(off))
            o["runoff_share"] = o["runoff_in"] / o["rain_in"]
    if q is not None and np.nanmax(q) > 0:
        i, top = int(np.nanargmax(q)), float(np.nanmax(q))
        o["peak_cfs"], o["end_vs_peak"], o["peak_place"], o["creager"] = top, float(q[-1]) / top, i / max(len(q) - 1, 1), creager(top, area)
        base = r.get(e.name, "FLOW-BASE")
        o["base_share"] = float(base[i]) / top if base is not None else 0.0
    g = r.graphs.get(e.name.upper())
    if g is not None and len(g) > 2 and np.nanmax(g) > 0:
        o["steps_on_rise"] = float(np.nanargmax(g))
        o["lag_hr"] = max((o["steps_on_rise"] - 0.5) * dt, 0.1 * dt)  # from the middle of the burst to the top of the unit hydrograph
        o["unit_in"] = float(np.nansum(g)) * dt * 3600 / (area * 5280**2) * 12 * (25.4 if r.model.metric else 1) if area > 0 else NAN  # the water of one inch, in a metric model of one millimeter
    elif not r.series:
        o["lag_hr"] = next((x for x in (e.num("Lag") / 60.0, e.num("Snyder Tp"), 0.6 * e.num("Time of Concentration")) if x > 0), NAN)
    if o["lag_hr"] == o["lag_hr"] and area > 0:
        o["lag_vs_area"] = log2(o["lag_hr"], usual_lag(area))
    return o


def look(r: Ran, known: Optional[dict] = None, dam: str = "") -> list[Finding]:
    """The findings of this run. dam: the reservoir that the project's dam makes, where the model has several."""
    m, kind = r.model, purpose(r)
    w = {e.name: watershed(r, e) for e in m.of("Subbasin")}
    found = [*_ends(m), *_storm(r, w, kind), *_watersheds(r, w, kind), *_reaches(r), *(f for e in m.of("Reservoir") for f in _reservoir(r, e, kind))]
    here = the_dam(m, dam)
    if known and here is not None:
        place, o = _against_the_place(r, here, w, known, kind)
        found = [*place, *(f for f in found if f.id not in {x.id for x in place})]  # what is known about the dam says more than the bare run about the same mistake
        found = trained.join("hms", o, found) if o else found
    if not {f.id for f in found} & {"hms_dry", "hms_little_rain", "hms_little_runoff", "hms_loss_rate_odd", "hms_storm_cut"}:  # those give the reason for it
        found += _no_flood(r, w, kind)
    seen = {SAME.get(f.id, f.id): f for f in found}
    more = []
    for f in _said(r):
        if (it := seen.get(SAME.get(f.id, f.id))) is None:
            if f.id == "hms_step_long" and (odd := [x.confidence for x in found if x.id in ("hms_peaking_odd", "hms_lag_odd") and x.severity != "note"]):  # a time with a slipped decimal point is shorter than any step
                f.confidence = min(f.confidence, min(odd) - 0.05)
            more.append(_warned_reach(r, f) if f.id == "hms_reach_odd" and r.series else f)
        else:  # HEC-HMS saw it too
            it.evidence += [x for x in f.evidence if x not in it.evidence]
    return _causes_first(found) + more


SAME = {"hms_step_long": "hms_step_rough", "hms_unknown_word": "hms_no_losses", "hms_link": "hms_loose_end"}  # what HEC-HMS says about a thing that a check has found as well
CAUSES = {"hms_dry", "hms_rain_running", "hms_too_much_rain", "hms_little_rain", "hms_storm_cut", "hms_step_rough", "hms_lag_odd", "hms_peaking_odd", "hms_loss_rate_odd", "hms_no_losses", "hms_area_drawn", "hms_loose_end", "hms_storage_odd",
          "hms_unit_volume", "hms_weir_coef", "hms_spill_over_top", "hms_reach_speed", "hms_no_flood"}
FOLLOW = {"hms_run_short", "hms_little_runoff", "hms_base_flow", "hms_peak_odd", "hms_reach_odd", "hms_reach_table", "hms_rain_coarse", "hms_table_end", "hms_water_lost", "hms_out_above_in", "hms_start_high"}


def before(m: Model) -> list[Finding]:
    """What makes HEC-HMS compute for ever or stop without a word, seen in the model's files. Then it is not started at all."""
    if re.search(r"hmr", m.storm, re.I) and m.dt_min > 180:
        return [Finding("hms_pmp_step", "stops", f"The storm is an HMR 52 storm, and the run computes in steps of {hrs(m.dt_min / 60)}. HEC-HMS 4.13 can't make that storm with steps of more than 3 hours: with 4 hours it stops and names no "
                        "reason, and with 6 or 12 hours it computes for ever. So OpenEAP did not start it.", [f"Precipitation method: {m.storm}", f"Time interval: {m.dt_min:g} minutes"], confidence=0.97, signs=["step_min"],
                        numbers={"has": float(m.dt_min), "expected": 15.0})]
    return []


def _no_flood(r: Ran, w: dict[str, dict], kind: str) -> Iterator[Finding]:
    """A run whose flows only fall from the values they start with. The rain is too small, lies beside the run, or all of it soaks in."""
    flows = {e.name: q for e in r.model.elements.values() if (q := r.get(e.name, "FLOW")) is not None and len(q)}
    own = [q for n, q in flows.items() if n in w]
    if kind == "unit" or not own or any(np.nanmax(q) > max(1.15 * q[0], 0.01) for q in own):
        return
    if any(np.nanmax(q) > 1.15 * sum(x[0] for x in own) + 0.01 for q in flows.values()):  # a source or a dam that breaks makes the flood
        return
    rain, off = ([x[k] for x in w.values() if x[k] == x[k]] for k in ("rain_in", "runoff_in"))
    fell = f"At most {max(rain):.2g} in of rain fall, and {max(off, default=0.0):.2g} in of it run off." if rain else "HEC-HMS found no rain for it."
    yield Finding("hms_no_flood", "wrong" if kind == "design" else "check", f"This run holds no flood. No flow rises by more than a seventh over the value it starts with, which is {cfs(max(q[0] for q in flows.values()))} at the most. {fell}",
                  confidence=0.85, signs=["rain_in", "runoff_in"], numbers={"has": max(rain, default=0.0), "expected": 2.0})


def too_much(f: Finding) -> bool:
    """A mistake that puts far more water into the model than there is. Then no table is long enough and no lake large enough."""
    return f.id in ("hms_too_much_rain", "hms_rain_running", "hms_area_drawn") and f.severity != "note" or f.id == "hms_lag_odd" and "Acres typed" in f.says


def _warned_reach(r: Ran, f: Finding) -> Finding:
    """HEC-HMS warns by the numbers of a reach alone, and `_reaches` found nothing that dips or grows. With a time step a little outside its range that settles it. Far outside, a number is wrong: ten times the K moves
    the flood by hours and still lets it out smoothly."""
    names = [n for n in re.findall(r'for reach "([^"]+)"', r.said) if n in r.model.elements]
    far = max((max(low / r.model.dt_min, r.model.dt_min / high) for low, high in (_range(r.model.elements[n]) for n in names) if high > 0), default=9.0)
    if far <= 3:
        f.severity = "note"
        f.says += " The flow out of " + ("it" if len(names) == 1 else "them") + " is smooth in this run, so that changes little."
    f.evidence += [f"{n}: {_steps(r.model, n)}" for n in dict.fromkeys(names[:3])]
    return f


def _causes_first(found: list[Finding]) -> list[Finding]:
    """A lag of thirty hours makes the run end before its peak. Both are true, and the lag is what has to be mended: it comes first, as grave as what it brings along."""
    behind = {"hms_storage_odd"} if any(map(too_much, found)) else set()
    if any(f.id == "hms_area_drawn" and f.severity != "note" for f in found):  # HEC-HMS lays an HMR 52 storm over the area that is typed
        behind |= {"hms_little_rain", "hms_lag_odd"}
    causes, follow = ([f for f in found if f.id in x and f.severity != "note"] for x in (CAUSES - behind, FOLLOW | behind))
    if causes and follow:
        first = max(causes, key=lambda f: (f.severity == "wrong", f.confidence))
        if any(f.severity == "wrong" for f in follow):
            first.severity = "wrong"
        for f in follow:
            f.confidence = min(f.confidence, min(c.confidence for c in causes) - 0.05)
    return found


def _said(r: Ran) -> Iterator[Finding]:
    """What HEC-HMS itself said. Nothing that a finished run says has stopped it."""
    text = "\n".join(ln for ln in r.said.splitlines() if not HARMLESS.search(ln))
    for f in messages.read(text, "hms"):
        f.severity = "check" if f.severity == "stops" and r.series else f.severity
        yield f
    lines = {m[1]: re.sub(r"\s+", " ", ln).strip() for ln in reversed(text.splitlines()) if (m := re.match(r"\s*((?:WARNING|ERROR) \d+)", ln))}  # the first of each number
    new = [ln for ln in reversed(lines.values()) if not messages.read(ln, "hms")]
    if new and r.series:
        yield Finding("hms_warned", "note", "HEC-HMS finished the run and wrote warnings that OpenEAP does not know.", new[:8], confidence=0.6, source="hec")


def the_dam(m: Model, name: str = "") -> Optional[Element]:
    """The reservoir with this name, else the one with the most land above it."""
    own = m.of("Reservoir")
    if name:
        return next((e for e in own if e.name.lower() == name.strip().lower()), None)
    return max(own, key=lambda e: (land(m, e.name), e.name), default=None)


def land(m: Model, name: str) -> float:
    """The square miles whose water comes to this element."""
    return float(np.nansum([e.num("Area") for e in m.above(name) if e.kind == "Subbasin"] or [0.0]))


def sums(r: Ran) -> dict[str, Any]:
    """The run in a few numbers, for the first lines of the answer."""
    m, w = r.model, {e.name: watershed(r, e) for e in r.model.of("Subbasin")}
    rain = [(x["rain_in"], x["area_sqmi"]) for x in w.values() if x["rain_in"] == x["rain_in"] and x["area_sqmi"] > 0]
    out: dict[str, Any] = {"run": m.run, "runs": m.runs, "purpose": purpose(r), "watersheds": len(w), "sqmi": float(np.nansum([x["area_sqmi"] for x in w.values()] or [0.0])), "hours": m.hours, "step_min": m.dt_min,
                           "rain_in": sum(a * b for a, b in rain) / sum(b for _, b in rain) if rain else None, "reservoirs": []}
    for e in m.of("Reservoir"):
        i, o, z = (r.get(e.name, x) for x in ("FLOW-COMBINE", "FLOW", "ELEVATION"))
        out["reservoirs"].append({"name": e.name, "sqmi": land(m, e.name), "in_cfs": None if i is None else float(np.nanmax(i)), "out_cfs": None if o is None else float(np.nanmax(o)),
                                  "start_ft": None if z is None else float(z[0]), "highest_ft": None if z is None else float(np.nanmax(z)), "top_ft": _least(e, "Dam Top", "elevation"), "breaks": breaks(e)})
    return out


def head(r: Ran) -> list[str]:
    """The run in plain sentences: which one it is, how much rain, what the reservoirs do."""
    s, n = sums(r), len(r.model.of("Subbasin"))
    what = {"design": ", a design flood", "past": ", a storm of the past" if s["hours"] < 60 * 24 else ", a long stretch of the past", "unit": ", one inch of runoff"}.get(s["purpose"], "")
    land_ = f"{n} watershed{'s' if n != 1 else ''} with {num(s['sqmi'])} square miles" if n else "No watershed"
    out = [f"The run '{s['run']}'{what}: {land_}" + (f", {s['rain_in']:.1f} in of rain" if s["rain_in"] is not None else "") + f", {hrs(s['hours'])} in steps of {s['step_min']:g} minutes."]
    others = [x for x in s["runs"] if x != s["run"]]
    if others:
        out.append(f"The project has {len(others)} more run{'s' if len(others) != 1 else ''}: {places(others, 6)}.")
    for x in s["reservoirs"]:
        flows = f"{cfs(x['in_cfs'])} flow in at most" if x["in_cfs"] is not None else "nothing is known about its inflow"
        flows += f", {cfs(x['out_cfs'])} flow out" if x["out_cfs"] is not None else ""
        pool = f" The pool goes from {ft(x['start_ft'])} up to {ft(x['highest_ft'])}" + (f", and the top of the dam is at {ft(x['top_ft'])}." if x["top_ft"] is not None else ".") if x["highest_ft"] is not None else ""
        out.append(f"{x['name']}: {flows}.{pool}" + (" The dam breaks in this run." if x["breaks"] else ""))
    return out


def _least(e: Element, kind: str, key: str) -> Optional[float]:
    z = [e.num(k, p) for p in e.block.parts(kind) for k, _ in p.keys if key in k.lower() and "apron" not in k.lower() and "invert" not in k.lower()]
    z = [x for x in z if x == x]
    return min(z) if z else None


def breaks(e: Element) -> bool:
    """Whether the dam fails in this model."""
    return any(re.search(r"breach|break", k, re.I) and v and not re.search(r"^(no|none|off)$", v, re.I) for k, v in e.block.keys)


def _each(id: str, severity: str, rows: list[tuple[str, float]], say: Callable[[str, float], str], others: str, sure: float, sign: str, expected: float, worst: Callable = max) -> Iterator[Finding]:
    """One finding for all places where a rule does not hold. The worst of them is told with its number, the others by name."""
    if rows:
        name, x = worst(rows, key=lambda a: a[1])
        rest = [n for n, _ in rows if n != name]
        yield Finding(id, severity, say(name, x) + (f" {others} {places(rest)}." if rest else ""), confidence=sure, signs=[sign], places=[Place(n) for n in [name, *rest]] if len(rest) > 4 else [], numbers={"has": x, "expected": expected})


# ------------------------------------------------------------------ how the pieces hang together


def _circles(m: Model) -> Iterator[Finding]:
    told: set[frozenset] = set()
    for e in m.elements.values():
        way = [e.name]
        while (down := m.elements[way[-1]].down) in m.elements and down not in way:
            way.append(down)
        if down in way and (loop := way[way.index(down):]) and frozenset(loop) not in told:
            told.add(frozenset(loop))
            yield Finding("hms_loop", "stops", f"{' flows to '.join([*loop, loop[0]])}. Water can't run in a circle, and HEC-HMS stops there without a word about it.", confidence=0.97, signs=["circle"])


def _ends(m: Model) -> Iterator[Finding]:
    yield from _circles(m)
    lost = [(e.name, 1.0) for e in m.elements.values() if e.down and e.down not in m.elements]
    yield from _each("hms_loose_end", "wrong", lost, lambda n, _: f"{n} flows to '{m.elements[n].down}', which this basin model does not have. Its water is lost.", "The same at", 0.9, "loose_end", 0.0)
    ends = [e for e in outlets(m) if not e.down]
    if len(ends) > 1:
        size = {e.name: land(m, e.name) + (e.num("Area") if e.kind == "Subbasin" else 0.0) for e in ends}
        places_ = [e for e in ends if e.kind not in ("Subbasin", "Reach")]  # a watershed and a river lead somewhere; a dam, a junction or a sink may be the end
        main = max(places_ or ends, key=lambda e: (size[e.name], e.kind != "Subbasin"))
        loose = [(e.name, size[e.name]) for e in ends if e is not main and not OWN_SIDE.search(e.block.get("Description"))]
        if loose and size[main.name] > 2 * max(s for _, s in loose) or main.kind != "Subbasin" and any(m.elements[n].kind == "Subbasin" or places_ and m.elements[n].kind == "Reach" for n, _ in loose):  # several streams side by side may be meant
            yield from _each("hms_loose_end", "check", loose, lambda n, x: f"{n}{f' ({num(x)} square miles)' if x > 0 else ''} flows nowhere, so its water does not reach {main.name}.", "The same at", 0.75, "loose_end", 0.0)


# ------------------------------------------------------------------ the storm and the time window


def _storm(r: Ran, w: dict[str, dict], kind: str) -> Iterator[Finding]:
    m = r.model
    wet = {n: x["rain_in"] for n, x in w.items() if x["rain_in"] == x["rain_in"]}
    if wet and max(wet.values()) < 0.01:
        yield Finding("hms_dry", "wrong", "No rain falls in this run at all.", confidence=0.95, signs=["rain_in"], numbers={"has": 0.0, "expected": 1.0})
    elif wet and kind == "design" and largest(m) and max(wet.values()) < 5:
        yield Finding("hms_little_rain", "wrong", f"At most {max(wet.values()):.2g} in of rain fall in this storm. The probable maximum precipitation brings more than that everywhere in the United States, over most of the country 20 to 50 in.",
                      confidence=0.85, signs=["rain_in"], numbers={"has": max(wet.values()), "expected": 25.0})
    if wet and max(wet.values()) > 0.5:
        dry = [(n, x) for n, x in wet.items() if x < 0.02 * max(wet.values())]
        yield from _each("hms_dry", "wrong" if kind == "design" else "check", dry, lambda n, x: f"No rain falls on {n}, while {max(wet, key=wet.get)} gets {max(wet.values()):.1f} in.", "None falls on", 0.85, "rain_in", 1.0, min)
    elif wet and kind == "design" and max(wet.values()) < 0.5:
        yield Finding("hms_little_rain", "wrong", f"Only {max(wet.values()):.2f} in of rain falls in the whole storm. A design storm brings several times as much.", confidence=0.9, signs=["rain_in"], numbers={"has": max(wet.values()), "expected": 6.0})
    for hours, key in ((24, "day_in"), (72, "three_days_in")):
        much = [(n, x[key]) for n, x in w.items() if x[key] > WETTEST[hours]]
        if much:
            slip = " Millimeters typed as inches make such a storm." if max(x for _, x in much) / 25.4 > 1 else ""
            yield from _each("hms_too_much_rain", "wrong", much, lambda n, x: f"{x:,.0f} in of rain fall on {n} in {hours} hours. The largest storm that is thought possible in the United States brings {47 if hours == 24 else 55} in.{slip}",
                             "The same at", 0.9, key, WETTEST[hours])
            break
    else:
        wild = [(n, x["day_in"]) for n, x in w.items() if x["day_in"] > MUCH_A_DAY] if kind != "design" else []
        yield from _each("hms_too_much_rain", "check", wild, lambda n, x: f"{x:,.0f} in of rain fall on {n} within 24 hours, in a storm that is not a design storm. In 33 of the 50 states no rain gage's official record for one day reaches {MUCH_A_DAY:g} in. "
                         f"If the numbers are millimeters, it was {x / 25.4:.1f} in.", "The same at", 0.8, "day_in", MUCH_A_DAY)
    gages = {g: x for g, x in r.rain.items() if x["hours"] < 240 and x["total_in"] > 0.5}  # one storm, not the record of years
    if not any(max(x["day_in"], x["three_days_in"]) > WETTEST[24] for x in w.values()):  # HEC-HMS stopped at this storm, or only takes its shape from the gage
        much = [(g, x["total_in"]) for g, x in gages.items() if x["total_in"] > (WETTEST[24] if x["hours"] <= 24 else WETTEST[72] if x["hours"] <= 72 else 100.0)]
        yield from _each("hms_too_much_rain", "wrong", much, lambda g, x: f"The rain gage {g} holds {x:,.0f} in of rain within {hrs(gages[g]['hours'])}. The largest storm that is thought possible in the United States brings 55 in in three days."
                         " Millimeters typed as inches, or the running total of a storm taken for the rain of each step, make such a gage.", "The same at", 0.95, "gage_in", WETTEST[72])
    grows = [(g, x["total_in"]) for g, x in r.rain.items() if x.get("only_grows")]
    yield from _each("hms_rain_running", "check", grows, lambda g, x: f"The rain at the gage {g} grows from step to step and never falls, as a running total does. HEC-HMS takes every value for the rain of one step and adds them up to {num(x)} in. "
                     f"If they are a running total, the storm brought {r.rain[g]['last_in']:.3g} in.", "The same at", 0.9, "gage_in", 0.0)
    cut = [(g, x["in_run_in"] / x["total_in"]) for g, x in gages.items() if x["in_run_in"] < 0.95 * x["total_in"]]
    yield from _each("hms_storm_cut", "wrong" if cut and min(x for _, x in cut) < 0.8 else "check", cut,
                     lambda g, x: f"The run covers {100 * x:.0f}% of the storm at {g}. The rest of its {r.rain[g]['total_in']:.1f} in falls before the run starts or after it ends.", "A part is missing also at", 0.85, "rain_in_run", 1.0, min)
    late = [(g, x["beside_in"]) for g, x in r.rain.items() if g not in gages and x.get("beside_in", 0.0) > max(x["in_run_in"], 0.5)] if m.hours <= 14 * 24 else []  # a gage with a record of years
    yield from _each("hms_storm_cut", "check", late, lambda g, x: f"The gage {g} has {x:.1f} in of rain in the day before the run starts and the day after it ends, and only {r.rain[g]['in_run_in']:.1f} in during the run. The run may miss the "
                     "larger part of the storm.", "The same at", 0.8, "rain_in_run", 0.0)
    holes = [(g, float(x["gaps"])) for g, x in r.rain.items() if x["gaps"] and x["in_run_in"] > 0.2]
    small = kind == "past" and all(x <= 0.25 * min(m.hours, r.rain[g]["hours"]) * 60 / r.rain[g]["step_min"] for g, x in holes)  # gages of the past fail for a day now and then
    yield from _each("hms_rain_gaps", "note" if small else "check", holes, lambda g, x: f"The record of the rain gage {g} has {x:.0f} gaps between its first and its last rain in this run. HEC-HMS counts them as dry.", "Gaps have also", 0.75, "rain_gaps", 0.0)
    coarse = []
    for n, names in m.rain_gages.items():
        step = min((r.rain[g]["step_min"] for g in names if g in r.rain), default=NAN) / 60.0
        if n in w and step > m.dt_min / 60.0 and step > 1.05 * w[n]["lag_hr"]:
            coarse.append((n, step / w[n]["lag_hr"]))
    yield from _each("hms_rain_coarse", "check" if kind == "design" else "note", coarse, lambda n, x: f"The rain on {n} comes in steps of {hrs(x * w[n]['lag_hr'])}, and this watershed answers within {hrs(w[n]['lag_hr'])}. "
                     "The heaviest minutes are averaged away, and the peak comes out too low.", "The same at", 0.75, "rain_step", 0.3)
    flat = [(n, x["burst_1h"]) for n, x in w.items() if x["burst_1h"] < 0.1 and x["day_in"] > 2] if kind == "design" else []
    yield from _each("hms_storm_flat", "check", flat, lambda n, x: f"The heaviest hour brings only {100 * x:.0f}% of the rain of its day on {n}. In 24-hour design storms it brings 17 to 45%, and less only over hundreds of square miles.",
                     "The same at", 0.75, "burst_1h", 0.3, min)
    # the end of the run
    last = [(e.name, r.get(e.name, "FLOW")) for e in (outlets(m) if not m.of("Reservoir") else m.of("Reservoir"))]
    late = [(n, 1.0) for n, q in last if q is not None and np.nanmax(q) > 0 and int(np.nanargmax(q)) > 0.97 * (len(q) - 1)]
    late += [(e.name, 1.0) for e in m.of("Reservoir") if (z := r.get(e.name, "ELEVATION")) is not None and np.nanmax(z) - np.nanmin(z) > 0.5 and int(np.nanargmax(z)) > 0.985 * (len(z) - 1) and e.name not in dict(late)]
    if late:
        yield from _each("hms_run_short", {"design": "wrong", "past": "note"}.get(kind, "check"), late, lambda n, _: f"The water at {n} is still rising when the run ends, so the peak is not in the results.", "The same at", 0.9, "peak_place", 0.5)
    elif kind == "design":
        inflow = {e.name: r.get(e.name, "FLOW-COMBINE") for e in m.of("Reservoir")}
        left = [(n, float(q[-1] / np.nanmax(q))) for n, q in inflow.items() if q is not None and np.nanmax(q) > 0 and q[-1] > 0.1 * np.nanmax(q)]
        yield from _each("hms_run_short", "check", left, lambda n, x: f"When the run ends, {100 * x:.0f}% of the peak still flows into {n}. The end of the flood is missing.", "The same at", 0.75, "end_vs_peak", 0.05)


# ------------------------------------------------------------------ the watersheds


def _watersheds(r: Ran, w: dict[str, dict], kind: str) -> Iterator[Finding]:
    m = r.model
    rough = [(n, x["steps_on_rise"]) for n, x in w.items() if x["steps_on_rise"] < 4]
    worst = min((x for _, x in rough), default=9)
    yield from _each("hms_step_rough", "wrong" if worst < 2 else "check", rough, lambda n, x: f"The unit hydrograph of {n} rises in {x:.0f} time step{'s' if x != 1 else ''} of {m.dt_min:g} minutes. HEC asks for five to ten, or the peak falls "
                     "between two of them.", "Fewer than four also at", 0.85, "points_on_rise", 5.0, min)
    odd = [(n, x["unit_in"]) for n, x in w.items() if abs(x["unit_in"] - 1) > 0.05]  # every method of HEC-HMS keeps to one inch. A table that somebody typed may not
    yield from _each("hms_unit_volume", "wrong" if any(abs(x - 1) > 0.1 for _, x in odd) else "check", odd, lambda n, x: f"The unit hydrograph of {n} holds {x:.2f} in of runoff and not one inch. So {100 * abs(x - 1):.0f}% "
                     + (f"of the water that should run off {n} is lost." if x < 1 else f"more water runs off {n} than should."), "The same at", 0.9, "unit_volume", 1.0)
    more = [(n, x["runoff_share"]) for n, x in w.items() if x["runoff_share"] > 1.02 and x["rain_in"] > 0.5]
    yield from _each("hms_more_than_rain", "wrong", more, lambda n, x: f"More water runs off {n} ({w[n]['runoff_in']:.1f} in) than rain falls ({w[n]['rain_in']:.1f} in).", "The same at", 0.9, "runoff_share", 0.9)
    if kind != "unit":
        paved = [(e.name, e.num("Percent Impervious Area")) for e in m.of("Subbasin") if e.num("Percent Impervious Area") > 95 and e.num("Area") > 0.5]
        yield from _each("hms_no_losses", "check", paved, lambda n, x: f"{x:.0f}% of {n} is entered as impervious, so all of its rain runs off. Even in the middle of a city some ground is open.", "The same at", 0.8, "impervious", 10.0)
        all_of_it = [(n, x["runoff_share"]) for n, x in w.items() if 0.993 < x["runoff_share"] <= 1.02 and x["rain_in"] > 2 and n not in dict(paved)]
        yield from _each("hms_no_losses", "check", all_of_it, lambda n, x: f"All of the {w[n]['rain_in']:.1f} in of rain on {n} runs off. Even on wet clay some of it stays in the ground.", "The same at", 0.75, "runoff_share", 0.9)
    if kind == "design":
        little = [(n, x["runoff_share"]) for n, x in w.items() if x["rain_in"] > 4 and x["runoff_share"] < 0.15]
        yield from _each("hms_little_runoff", "check", little, lambda n, x: f"Only {w[n]['runoff_in']:.1f} in of the {w[n]['rain_in']:.1f} in of rain on {n} runs off. A design storm this large fills the ground, and most of its rain runs off.",
                         "The same at", 0.75, "runoff_share", 0.5, min)
        base = [(n, x["base_share"]) for n, x in w.items() if x["base_share"] > 0.1 and not m.elements[n].num("Initial Flow/Area Ratio") > 30]
        yield from _each("hms_base_flow", "check", base, lambda n, x: f"Base flow is {100 * x:.0f}% of the peak out of {n}. In a flood this large it is a few percent at most.", "The same at", 0.7, "base_share", 0.02)
    huge = [(n, x["creager"]) for n, x in w.items() if x["creager"] > 320 and x["area_sqmi"] > 0.3]
    yield from _each("hms_peak_odd", "check", huge, lambda n, x: f"The peak out of {n} is {cfs(w[n]['peak_cfs'])} from {num(w[n]['area_sqmi'])} square miles (Creager's C of {x:.0f}). The largest floods ever measured in the United States "
                     "have a C near 100, and design floods for dams reach about 200.", "As high is it at", 0.7, "creager", 80.0)
    odd = [(n, abs(x["lag_vs_area"])) for n, x in w.items() if not -FASTEST <= x["lag_vs_area"] <= SLOWEST and x["lag_vs_area"] == x["lag_vs_area"] and not x["steps_on_rise"] < 2]
    acres = {n for n, _ in odd if w[n]["area_sqmi"] > 600 and abs(log2(w[n]["lag_hr"], usual_lag(w[n]["area_sqmi"] / 640))) < FASTEST}
    yield from _each("hms_lag_odd", "check", odd, lambda n, x: f"{n} has {num(w[n]['area_sqmi'])} square miles and answers to rain within {hrs(w[n]['lag_hr'])}. Watersheds of this size usually take about {hrs(usual_lag(w[n]['area_sqmi']))}."
                     + (" Acres typed as square miles make such a watershed." if n in acres else " Minutes typed as hours, or the other way round, make such a difference." if abs(2**x / 60 - 1) < 0.6 else ""), "As far off are", 0.65, "lag_vs_area", 0.0)
    drawn = [(n, abs(log2(w[n]["area_sqmi"], x))) for n, x in r.shapes.items() if n in w and w[n]["area_sqmi"] > 0 and not 0.9 < w[n]["area_sqmi"] / x < 1.1]
    if drawn:
        slips = {n: what for n, _ in drawn for k, what in SLIPS if abs(w[n]["area_sqmi"] / r.shapes[n] / k - 1) < 0.03}
        yield from _each("hms_area_drawn", "check" if slips else "note", [x for x in drawn if x[0] in slips] or drawn, lambda n, _: f"{n} has {num(w[n]['area_sqmi'], 4)} square miles in this model, and its shape on the map of HEC-HMS has {num(r.shapes[n], 4)}."
                         + (f" {slips[n]} make exactly this difference." if n in slips else ""), "The two differ also at", 0.9 if slips else 0.6, "area_drawn", 1.0)
    yield from _loss_rates(m)


def _loss_rates(m: Model) -> Iterator[Finding]:
    """The numbers of the loss and transform methods that lie outside of HEC's ranges."""
    of = lambda key: [(e.name, e.num(key)) for e in m.of("Subbasin") if e.num(key) == e.num(key)]  # noqa: E731
    fast = [(n, x) for n, x in of("Constant Loss Rate") if x > 0.6]
    yield from _each("hms_loss_rate_odd", "wrong" if fast and max(x for _, x in fast) > 3 else "check", fast, lambda n, x: f"The ground of {n} takes in {x:.2g} in of rain every hour. HEC gives 0.30 to 0.45 for the sandiest soils (group A)."
                     + (" Millimeters typed as inches make such a rate." if 0.05 < x / 25.4 < 0.5 and x > 1.2 else ""), "More than 0.6 also at", 0.8, "loss_rate", 0.3)
    first = [(n, x) for n, x in of("Initial Loss") if x > 4]
    yield from _each("hms_loss_rate_odd", "check", first, lambda n, x: f"The ground of {n} takes in the first {x:.3g} in of rain before any of it runs off. HEC's own examples have 0 to 2 in."
                     + (" Millimeters typed as inches make such a number." if x < 80 else ""), "More than 4 in also at", 0.75, "first_loss", 1.0)
    river = of("Initial Flow/Area Ratio") + [(n, x / m.elements[n].num("Area")) for n, x in of("Initial Baseflow") if m.elements[n].num("Area") > 0]
    yield from _each("hms_base_flow", "check", [(n, x) for n, x in river if x > 30], lambda n, x: f"Before the storm {num(x)} cfs flow from every square mile of {n}. Rivers in the United States carry 0.1 to 3 cfs per square mile on most days, and 10 after "
                     "weeks of rain.", "More than 30 also at", 0.8, "base_start", 1.0)
    cn = [(n, x) for n, x in of("Curve Number") if x < 30 or x > 99.5]
    yield from _each("hms_loss_rate_odd", "check", cn, lambda n, x: f"{n} has a curve number of {x:.0f}. The NRCS's own tables go from 30, woods on deep sand, to 98, pavement.", "Outside of them also", 0.8, "cn", 75.0)
    peaking = [(n, x) for n, x in of("Snyder Cp") if x < 0.3 or x > 0.9]
    yield from _each("hms_peaking_odd", "check", peaking, lambda n, x: f"Snyder's peaking coefficient of {n} is {x:.2g}. HEC gives a range of 0.4 to 0.8.", "Outside of it also", 0.75, "snyder_cp", 0.6, lambda a, key: max(a, key=lambda b: abs(b[1] - 0.6)))
    clark = [(e.name, e.num("Storage Coefficient") / (e.num("Storage Coefficient") + e.num("Time of Concentration"))) for e in m.of("Subbasin") if e.num("Storage Coefficient") >= 0 and e.num("Time of Concentration") > 0]
    clark = [(n, x) for n, x in clark if x < 0.1 or x > 0.92]
    yield from _each("hms_peaking_odd", "check", clark, lambda n, x: f"Clark's storage coefficient of {n} is {m.elements[n].num('Storage Coefficient'):.3g} hours beside a time of concentration of {m.elements[n].num('Time of Concentration'):.3g}. "
                     + ("Hardly anything holds the water back, so the peak comes out very sharp." if x < 0.1 else "The storage outweighs everything, so the flood is drawn out and its peak is lost."), "As far apart are they at", 0.65, "clark_ratio", 0.5,
                     lambda a, key: max(a, key=lambda b: abs(b[1] - 0.5)))


# ------------------------------------------------------------------ the reaches


def _reaches(r: Ran) -> Iterator[Finding]:
    m = r.model
    up, dips, late, stays, low, pace, long = [], [], [], [], {}, [], []
    for e in m.of("Reach"):
        miles, takes, typed = r.shapes.get(e.name, 0.0), next((x for x in (e.num("Muskingum K"), e.num("Lag") / 60.0) if x > 0), NAN), e.num("Length") / 5280.0
        if miles > 0.2 and not 1 < miles * 5280 / 3600 / takes < 25 and takes == takes:
            pace.append((e.name, abs(log2(miles * 5280 / 3600 / takes, 5.0))))
        if miles > 0.2 and typed > 0 and not 0.5 < typed / miles < 2:
            long.append((e.name, abs(log2(typed, miles))))
        out = r.get(e.name, "FLOW")
        into = [q for x in m.elements.values() if x.down.lower() == e.name.lower() and (q := r.get(x.name, "FLOW")) is not None]
        q = r.get(e.name, "FLOW-COMBINE")
        q = q if q is not None else np.sum(into, axis=0) if into else None
        if out is None or q is None or not np.nanmax(q) > 0:
            continue
        top, i = float(np.nanmax(q)), int(np.nanargmax(q))
        if np.nanmax(out) > 1.02 * top:
            up.append((e.name, float(np.nanmax(out)) / top))
        elif (dip := float(np.nanmax(np.fmin(np.fmin.accumulate(q[: i + 1]), out[0]) - out[: i + 1]))) > 0.05 * top:  # a river never carries less than the least that has come into it so far
            dips.append((e.name, dip / top))
        elif np.nanmax(out) < 0.25 * top and np.nansum(out) < 0.5 * np.nansum(q):
            stays.append((e.name, 1 - float(np.nansum(out) / np.nansum(q))))
            low[e.name] = 100 * float(np.nanmax(out)) / top
        name = e.block.get("Storage Outflow Table Name") or e.block.get("Storage-Outflow Table")
        if name in r.tables and np.nanmax(out) > 0.999 * r.tables[name][1].max():  # the outflow, not the inflow: a reach with much room lets far less out than comes in
            late.append((e.name, float(r.tables[name][1].max())))
    hours = {n: next(x for x in (m.elements[n].num("Muskingum K"), m.elements[n].num("Lag") / 60.0) if x > 0) for n, _ in pace}
    yield from _each("hms_reach_speed", "check", pace, lambda n, _: f"The flood takes {hrs(hours[n])} through {n}, which is {r.shapes[n]:.1f} miles long on HEC-HMS's own map. That is {num(r.shapes[n] * 5280 / 3600 / hours[n], 2)} ft/s, and floods in rivers "
                     "run at 2 to 15 ft/s.", "Far from that is also", 0.85, "reach_speed", 0.0)
    yield from _each("hms_reach_speed", "check", long, lambda n, _: f"{n} is typed as {num(m.elements[n].num('Length'), 4)} ft long, and on HEC-HMS's own map it has {num(5280 * r.shapes[n], 4)} ft.", "Far from the map is also", 0.8, "reach_length", 0.0)
    yield from _each("hms_reach_odd", "check", up, lambda n, x: f"The flood leaves {n} {100 * (x - 1):.0f}% larger than it comes in. A river without side streams never makes a flood larger.", "The same at", 0.8, "reach_gain", 1.0)
    yield from _each("hms_reach_odd", "check", dips, lambda n, x: f"Before the flood comes, the flow out of {n} drops by {100 * x:.0f}% of the peak below what it was. {_steps(m, n)}", "The same at", 0.75, "reach_dip", 0.0)
    yield from _each("hms_reach_swallows", "wrong", stays, lambda n, x: f"{100 * x:.0f}% of the water that flows into {n} has not come out of it when the run ends. The flood that leaves it is {'less than 1' if low[n] < 1 else f'only {low[n]:.0f}'}% as high as "
                     "the one that comes in.", "The same at", 0.8, "reach_stays", 0.05)
    yield from _each("hms_reach_table", "check", late, lambda n, x: f"The flow out of {n} rises to the last row of its storage table, {cfs(x)}. HEC-HMS knows nothing beyond it.", "At the end of the table is also", 0.8, "reach_table", 1.0)


def _steps(m: Model, name: str) -> str:
    e = m.elements[name]
    k, x, n = e.num("Muskingum K"), e.num("Muskingum x"), max(e.num("Muskingum Steps"), 1.0)
    low, high = _range(e)
    return (f"With a K of {k:g} hours, an X of {x:g} and {n:.0f} step{'s' if n != 1 else ''}, Muskingum routing needs a time step between {low:.0f} and {high:.0f} minutes. It is {m.dt_min:g}." if k > 0 and not low <= m.dt_min <= high else
            "The steps in time and along the reach do not go together.")


def _range(e: Element) -> tuple[float, float]:
    """The least and the largest time step, in minutes, at which Muskingum routing with these numbers is stable."""
    k, x, n = e.num("Muskingum K"), e.num("Muskingum x"), max(e.num("Muskingum Steps"), 1.0)
    return 60 * 2 * k * x / n, 60 * 2 * k * (1 - x) / n


# ------------------------------------------------------------------ the reservoirs


def _coefficients(e: Element) -> list[tuple[str, float, Block]]:
    return [(k, p.num(k), p) for p in e.block.parts(*SPILLS) for k, _ in p.keys if re.search(r"coefficient", k, re.I) and not re.search(r"gate|orifice|loss|pier|abut|expon|contract", k, re.I) and p.num(k) == p.num(k)]


def _reservoir(r: Ran, e: Element, kind: str) -> Iterator[Finding]:
    m = r.model
    into, out, z, v = (r.get(e.name, x) for x in ("FLOW-COMBINE", "FLOW", "ELEVATION", "STORAGE"))
    say = lambda id, severity, says, sure, sign, has, expected: Finding(id, severity, says, confidence=sure, signs=[sign], numbers={"has": has, "expected": expected})  # noqa: E731
    top, sill, fails = _least(e, "Dam Top", "elevation"), _least(e, "Spillway", "crest elevation"), breaks(e)
    # what stands in the files
    for k, x, p in _coefficients(e):
        low, high = WEIR
        feet = x * 1.811 if e.metric else x
        if not low <= feet <= high:
            metric = not e.metric and 1.3 < x < 2.3
            yield say("hms_weir_coef", "check", f"The {p.kind.lower()} of {e.name} has a coefficient of {x:g}. HEC gives {'2.6 to 4.0' if p.kind == 'Spillway' else '2.6 to 3.3'} in feet{' and 1.45 to 1.8 in meters' if metric or e.metric else ''}."
                      + (" This one looks like a metric one in a model in feet, and lets out about half of what it should." if metric else ""), 0.8, "weir_coef", x, 3.0)
    if top is not None and sill is not None and sill >= top - 0.01:
        yield say("hms_spill_over_top", "wrong", f"The spillway of {e.name} begins at {ft(sill)}, and the top of the dam is at {ft(top)}. So water runs over the dam before the spillway takes any.", 0.9, "sill_ft", sill, top)
    if z is None or not np.isfinite(z).any():
        return
    name = e.block.get("Elevation-Storage Table") or e.block.get("Elevation-Area Table")
    if name in r.tables and np.nanmax(z) >= r.tables[name][0].max() - 0.02 and np.nanmax(z) - np.nanmin(z) > 0.5:
        yield say("hms_table_end", "wrong", f"The pool of {e.name} rises to {ft(float(np.nanmax(z)))}, the end of its table '{name}' ({ft(float(r.tables[name][0].max()))}). HEC-HMS knows nothing above it.", 0.9, "pool_to_top_of_table",
                  float(r.tables[name][0].max() - np.nanmax(z)), 5.0)
    if top is not None and np.nanmax(z) > top + 0.05:
        over = float(np.nansum(z > top) * m.dt_min / 60.0)
        yield say("hms_overtopped", "note", f"The water runs over the top of the dam at {e.name} for {hrs(over)}, {ft(float(np.nanmax(z)) - top)} deep at most ({ft(float(np.nanmax(z)))} against {ft(top)}).", 0.95, "over_top_ft",
                  float(np.nanmax(z)) - top, 0.0)
    if into is None or out is None or not np.nanmax(into) > 0:
        return
    peak, sqmi = float(np.nanmax(into)), land(m, e.name)
    if kind == "design" and largest(m) and sqmi > 0.3 and creager(peak, sqmi) < 18:  # of the whole reservoir: the storm's far ends get less rain, so a single watershed may well stay below
        yield say("hms_peak_odd", "check", f"The peak into {e.name} is {cfs(peak)} from {num(sqmi)} square miles (Creager's C of {creager(peak, sqmi):.0f}). Probable maximum floods have a C of 30 to 200.", 0.65, "creager", creager(peak, sqmi), 80.0)
    if v is not None and name in r.tables:
        table = r.tables[name]
        room, acres = float(table[1].max() - table[1].min()), float((table[1].max() - table[1].min()) / max(table[0].max() - table[0].min(), 0.1))
        if peak > 20 and room * 43560 / peak < 30 * m.dt_min:
            yield say("hms_storage_odd", "check", f"The table of {e.name} holds {acft(room)} in all, and the peak that flows in ({cfs(peak)}) fills that within {room * 43560 / peak:,.0f} seconds. The run has steps of {m.dt_min:g} minutes. "
                      "Storage in thousands of acre-feet makes such a table.", 0.75, "fill_s", room * 43560 / peak, 3600.0)
        elif sqmi > 0 and acres > 0.6 * 640 * sqmi:
            yield say("hms_storage_odd", "check", f"The table of {e.name} gains {acft(acres)} with every foot. So its lake would cover {num(acres / 640)} square miles, and only {num(sqmi)} drain to it."
                      + (" Cubic feet taken for acre-feet make such a table." if acres / 43560 < 0.3 * 640 * sqmi else ""), 0.85, "lake_vs_land", acres / 640 / sqmi, 0.05)
        elif e.block.get("Elevation-Storage Table"):
            curve, high = np.column_stack(table[:2]), min(np.inf if top is None else top, float(table[0].max()))
            b = widening(curve, float(z[0]), high)
            if b > WIDENS:
                yield say("hms_storage_odd", "check", widens_says(curve, float(z[0]), high, b, f"the table of {e.name}"), 0.75, "widens", b, 3.0)
    if kind == "design" and float(out[0]) > max(0.12 * peak, 3 * float(into[0]), 20):
        yield say("hms_start_high", "check", f"When the run starts, {cfs(float(out[0]))} leave {e.name} and {cfs(float(into[0]))} flow in. It starts fuller than an open spillway would let it get, and runs off before the flood comes.", 0.7,
                  "start_out_cfs", float(out[0]), float(into[0]))
    if not fails and np.nanmax(out) > 1.05 * peak and float(z[0]) >= float(np.nanmax(z)) - 0.9 * (float(np.nanmax(z)) - float(np.nanmin(z))):
        yield say("hms_out_above_in", "check", f"{e.name} lets out more ({cfs(float(np.nanmax(out)))}) than flows in ({cfs(peak)}). A dam that stands never makes a flood larger.", 0.7, "out_vs_in", float(np.nanmax(out)) / peak, 1.0)
    hours = lambda q: float(np.nansum((q[1:] + q[:-1]) / 2)) * m.dt_min / 60.0 * storm.ACFT  # noqa: E731
    if v is not None and hours(into) > 0 and not any(re.search(r"evaporation|seepage", k, re.I) and x and not re.search(r"zero|none", x, re.I) for k, x in e.block.keys):
        gone = (hours(into) - hours(out) - float(v[-1] - v[0])) / hours(into)
        if abs(gone) > 0.03:
            yield say("hms_water_lost", "check", f"{100 * abs(gone):.0f}% of the water that flows into {e.name} {'is gone' if gone > 0 else 'comes from nowhere'}: outflow and storage do not add up to the inflow.", 0.75, "water_lost", gone, 0.0)
    if fails:
        yield from _failure(r, e, into, out, z, v)


def _failure(r: Ran, e: Element, into: np.ndarray, out: np.ndarray, z: np.ndarray, v: Optional[np.ndarray]) -> Iterator[Finding]:
    """A dam break inside HEC-HMS: the flood it lets out beside the floods of real dams that failed (Froehlich 1995)."""
    if v is None:
        return
    i = int(np.nanargmax(out - into))  # where the reservoir empties fastest
    j = int(np.nanargmax(z[: i + 1]))
    head, acre = float(z[j] - np.nanmin(z[j:])), float(v[j] - np.nanmin(v[j:]))
    if head < 3 or acre < 10:
        return
    usual = 0.607 * (acre * 1233.482) ** 0.295 * (head * 0.3048) ** 1.24 * 35.3147
    ratio, own = float(out[i] - into[i]) / usual, float(np.nanmax(out))
    if not 1 / 4 < ratio < 4:
        yield Finding("hms_failure_odd", "check", f"The dam at {e.name} fails in this run and lets out {cfs(own)}. Dams that failed with {ft(head)} of water and {acft(acre)} let out about {cfs(usual)}. That is {'less than a quarter' if ratio < 1 else 'more than four times'}.",
                      confidence=0.65, signs=["failure_peak"], numbers={"has": own, "expected": usual})
    else:
        yield Finding("hms_failure", "note", f"The dam at {e.name} fails in this run and lets out {cfs(own)}. Dams that failed with {ft(head)} of water and {acft(acre)} let out about {cfs(usual)} (Froehlich 1995).", confidence=0.9, signs=["failure_peak"], numbers={"has": own, "expected": usual})


# ------------------------------------------------------------------ against what OpenEAP knows about the dam


def _against_the_place(r: Ran, dam: Element, w: dict[str, dict], known: dict, kind: str) -> tuple[list[Finding], dict[str, float]]:
    """(findings, signs): all watersheds above the dam as one, held against the project: the area, the rain, the losses, the levels, the storage and the outlets. Levels may stand on another datum
    than the project's (known["datum_ft"])."""
    m = r.model
    own = [e for e in m.above(dam.name) if e.kind == "Subbasin"]
    area = np.array([w[e.name]["area_sqmi"] for e in own])
    z, v, into, out = (r.get(dam.name, x) for x in ("ELEVATION", "STORAGE", "FLOW-COMBINE", "FLOW"))
    name, leaves = dam.block.get("Elevation-Storage Table"), dam.block.get("Storage-Outflow Table")
    if not own or not np.nansum(area) > 0 or any(x is None for x in (z, v, into, out)) or name not in r.tables:
        return [], {}
    part = lambda what: np.sum([np.nan_to_num(x) * a for y, a in zip(own, area) if (x := r.get(y.name, what)) is not None] or [np.zeros(len(r.t))], axis=0) / np.nansum(area)  # noqa: E731
    fall, e, s = part("PRECIP-LOSS") + part("PRECIP-EXCESS"), *r.tables[name]
    k, shift = _on_one_datum(known, dam, e)
    if shift is None:
        return [Finding("hms_level_apart", "check", f"The levels of {dam.name} do not fit this project: its table goes from {ft(float(e[0]))} to {ft(float(e[-1]))}, and the dam stands from {ft(float(known['bed_ft']))} to "
                        f"{ft(float(known['crest_ft']))}. The two may be on different vertical datums, or this is another dam.", confidence=0.7, signs=["level_shift"], numbers={"has": float(e[-1]), "expected": float(known["crest_ft"])})], {}
    lets = np.interp(s, *r.tables[leaves]) if leaves in r.tables else np.interp(e, *_rating(z, out))
    ratios = [x for x in (y.num("Flow Ratio") for y in own) if x == x]
    base = [q[0] for y in own if (q := r.get(y.name, "FLOW-BASE")) is not None]
    plan = {"dt_min": m.dt_min, "duration_hr": m.hours, "reservoir": {"elev": e, "storage": s, "outflow": lets, "start_elev": float(z[0])},
            "subbasins": [{"area": float(np.nansum(area)), "ratio": min(ratios, default=1.0), "rain": fall[1:], "baseflow": float(sum(base)) / min(ratios, default=1.0), **(_methods(own[0], w[own[0].name]) if len(own) == 1 else _MIXED)}]}
    o = storm.signs(plan, r.t, into, out, z, v, NAN, k)
    if leaves not in r.tables:  # then the run shows what the outlets pass, and only up to its own highest pool
        o = {x: y for x, y in o.items() if not x.startswith(("outflow_", "top_in", "capacity", "table_top"))}
    if kind != "design":
        o = {x: y for x, y in o.items() if x not in ("rain_vs_need", "rain_vs_100yr", "loss_vs_known", "runoff_vs_known", "ratio_vs_need", "burst_1h")}
    found = storm.examine(o, "PMF" in str(k.get("need")) and min(ratios, default=1.0) > 0.4 and kind == "design", k) if len(own) == 1 else list(storm._against_the_place(o, k))
    sill, crest, top = _least(dam, "Spillway", "crest elevation"), _least(dam, "Dam Top", "elevation"), float(np.nanmax(z))
    for has, want, id, what in ((sill, k.get("spillway_ft"), "hms_spillway_level", "The spillway's crest"), (crest, k.get("crest_ft"), "hms_top_level", "The top of the dam")):
        if has is not None and want is not None and abs(has - want) > max(1.5, 0.05 * (k["crest_ft"] - k["bed_ft"])):
            found.append(Finding(id, "check", f"{what} is at {ft(has)} in this model and at {ft(want)} in the project.", confidence=0.75, signs=[id], numbers={"has": has, "expected": want}))
    if crest is None and leaves not in r.tables and top > k["crest_ft"] + 0.05:
        found.append(Finding("hms_no_top", "check", f"The pool of {dam.name} rises to {ft(top)}, {ft(top - k['crest_ft'])} over the top of the dam, and the model has no dam top that lets water over. So all of it goes through the "
                             "spillway.", confidence=0.8, signs=["pool_over_crest"], numbers={"has": top, "expected": k["crest_ft"]}))
    return found, o if len(own) == 1 and leaves in r.tables and kind == "design" else {}


_MIXED = {"loss": "", "transform": "", "lag_hr": NAN, "impervious": 0.0}


def _methods(e: Element, w: dict[str, float]) -> dict[str, Any]:
    """The loss and the unit hydrograph of a watershed, as hms_model.plan names them."""
    out: dict[str, Any] = {"loss": "", "transform": "", "lag_hr": w["lag_hr"], "impervious": e.num("Percent Impervious Area") if e.num("Percent Impervious Area") == e.num("Percent Impervious Area") else 0.0}
    cn, lost, held = e.num("Curve Number"), e.num("Initial Abstraction"), e.num("Constant Loss Rate")
    if cn > 0:
        out |= {"loss": "scs", "cn": cn, "ia_ratio": lost / (1000.0 / cn - 10.0) if lost == lost and cn < 99.9 else 0.2}
    elif held == held:
        out |= {"loss": "initial_constant", "initial": e.num("Initial Loss") if e.num("Initial Loss") == e.num("Initial Loss") else 0.0, "constant": held}
    how = e.block.get("Transform").lower()
    if how == "none":
        out["transform"] = "none"
    elif how == "clark" and e.num("Time of Concentration") > 0:
        out |= {"transform": "clark", "tc_hr": e.num("Time of Concentration"), "r_hr": e.num("Storage Coefficient")}
    elif how == "scs" and e.num("Lag") > 0:
        kind = e.block.get("Unitgraph Type")
        named = re.search(r"\d{3}", kind)
        out |= {"transform": "scs", "lag_hr": e.num("Lag") / 60.0, "prf": float(named[0]) if named else 284.0 if "delmarva" in kind.lower() else 484.0}
    return out


def _rating(z: np.ndarray, out: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    i = np.argsort(z)
    return z[i], np.maximum.accumulate(out[i])


def _on_one_datum(known: dict, dam: Element, e: np.ndarray) -> tuple[dict, Optional[float]]:
    """What is known, with its levels on the model's datum, and the shift. None where neither the project's own datum nor NAVD88 fits."""
    levels = ("crest_ft", "bed_ft", "pool_ft", "spillway_ft")
    marks = [(x, known.get(k)) for x, k in ((_least(dam, "Spillway", "crest elevation"), "spillway_ft"), (_least(dam, "Dam Top", "elevation"), "crest_ft")) if x is not None and known.get(k) is not None]
    best = None
    for shift in dict.fromkeys((0.0, float(known.get("datum_ft") or 0.0))):
        inside = e[0] - 5 <= known["pool_ft"] + shift <= e[-1] + 5
        off = max((abs(x - want - shift) for x, want in marks), default=0.0)
        if inside and (best is None or off < best[0]):
            best = (off, shift)
    if best is None:
        return known, None
    return {**known, **{k: known[k] + best[1] for k in levels if known.get(k) is not None}}, best[1]
