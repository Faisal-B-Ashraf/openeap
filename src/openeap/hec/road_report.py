"""What the gate report and the EAP say about the roads: what stood at each one in the model, who gave its size, and what the flood did there."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from ..gates import Status
from ..plain import in_a_row, read_rows

HOLDS_FT = 2.0  # a road that holds the water back by so much: what is under it matters
REF = "HEC-RAS 1D Technical Reference Manual, Modeling Bridge and Culvert Crossings (dam breaks); FEMA P-946 (2013)"
AROUND = 0.5  # of the flow past a closed road: so much of it gets around the bank, or the plan doesn't speak of it
FLOODS = {"sunny_day": "sunny-day breach", "sdf": "design flood breach", "sdf_no_breach": "design flood, dam intact"}


def read(results: Path) -> list[dict[str, Any]]:
    """The rows of roads.csv with numbers as numbers."""
    f = Path(results) / "roads.csv"
    if not f.exists():
        return []
    return [{k: _number(k, v) for k, v in r.items()} for r in read_rows(f)]


def _number(key: str, x: str) -> Any:
    if key not in ("river_mile", "road_ft", "peak_flow_cfs", "level_above_ft", "level_below_ft", "bed_above_ft", "bed_fall_ft", "over_road_ft", "over_from_hr", "through_cfs", "around_cfs"):
        return x
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def both(rows: list[dict[str, Any]]) -> set[tuple[str, float]]:
    """The roads (name, mile) that the model ran open too."""
    return {(r["road"], r["river_mile"]) for r in rows if r.get("run") == "open" and not str(r["what"]).startswith("blocked")}


def held(r: dict[str, Any]) -> Optional[float]:
    """By how many feet a road holds the water back: how much higher it stands above the road than below it, without what the streambed falls from the one place to the other. In a steep valley that alone is several feet.
    At a fall the depth below says nothing about the depth above. There a blocked road holds back what lies between the streambed above it and its top, as far as the water fills that."""
    a, b = r.get("level_above_ft"), r.get("level_below_ft")
    if a is None or b is None:
        return None
    head = a - b - (r.get("bed_fall_ft") or 0.0)
    return max(head, min(a, r["road_ft"]) - r["bed_above_ft"]) if at_fall(r) and str(r["what"]).startswith("blocked") else head


def at_fall(r: dict[str, Any]) -> bool:
    """The water below the road stands lower than the streambed above it, as below a mill dam."""
    b, bed = r.get("level_below_ft"), r.get("bed_above_ft")
    return b is not None and bed is not None and b < bed


def holds(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The blocked roads that hold the flood back by HOLDS_FT or more where the model did not run them open too: at each the flood where they do so most, with `head_ft`."""
    two = both(rows)
    return _most([r for r in rows if (r["road"], r["river_mile"]) not in two and str(r["what"]).startswith("blocked")])


def narrow(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The open roads that hold the flood back by HOLDS_FT or more, and whose opening is as wide as OpenEAP guessed it."""
    return _most([r for r in rows if str(r["what"]).startswith("open") and "width" in str(r.get("guessed") or "")])


def _most(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Of each road that holds the flood back by HOLDS_FT or more the flood where it does so most, with `head_ft`."""
    worst: dict[tuple, dict] = {}
    for r in rows:
        k, head = (r["road"], r["river_mile"]), held(r)
        if head is not None and head >= HOLDS_FT and head > worst.get(k, {"head_ft": 0.0})["head_ft"]:
            worst[k] = {**r, "head_ft": round(head, 1)}
    return sorted(worst.values(), key=lambda r: -r["head_ft"])


def stands(r: dict[str, Any]) -> str:
    """How a road stands in the model, in a few words: "is blocked in this model", "is open in this model, 20 ft wide", "has a structure in this model (box culvert, 8 by 6 ft)"."""
    how = str(r["what"]).split(":")[0].split(" and cut down")[0]
    one, _, size = how.partition(", ")
    return f"is {one} in this model" + (f", {size}" if size else "") if one in ("open", "blocked") else f"has a structure in this model ({how})"


def around(r: dict[str, Any]) -> bool:
    """The flood gets past this closed road beside its bank rather than over it."""
    return (r.get("around_cfs") or 0.0) > max(AROUND * (r.get("peak_flow_cfs") or 0.0), 100.0)


def gate(rep, rows: list[dict[str, Any]]) -> None:
    """What stands at the roads, and which of it OpenEAP guessed."""
    if not rows:
        return
    names: dict[tuple[float, str], list[str]] = {}
    for r in rows:
        what = str(r["what"])
        names.setdefault((r["river_mile"], r["road"]), []).append(what.split(":")[0] if what.startswith("blocked") else what)
    two = any(r.get("run") for r in rows)

    def how(ways: list[str]) -> str:
        ways = [*dict.fromkeys(ways)]
        return ways[-1] if len(ways) > 1 else ways[0] + " both times" * two  # of a road that ran both ways, how it was open

    said = "; ".join(f"{road} (mile {mile:g}) {how(w)}" for (mile, road), w in sorted(names.items()))
    guessed = {(r["river_mile"], r["road"]): r["guessed"] for r in rows if r.get("guessed")}
    n = len(names)
    text = f"{n} road or railroad bank{'s' if n > 1 else ''} across the valley in the model{', computed with the roads blocked and with the roads open' if two else ''}: {said}."
    if past := [*dict.fromkeys(f"{r['road']} (mile {r['river_mile']:g})" for r in rows if around(r))]:
        text += f" The flood gets around {in_a_row(past)}: most of its water passes where the bank ends or lies lower, for example at the underpass of a street. OpenEAP closes only the opening at the stream."
    if guessed:
        text += " Assumed by OpenEAP, because no public record has it: " + "; ".join(f"{road} (mile {mile:g}): {g.replace('; ', ', ')}" for (mile, road), g in sorted(guessed.items())) + ". Enter the real sizes, or accept them."
    rep.add("hydraulics.crossings", "hydraulics", Status.SIGNOFF if guessed else Status.INFO, text, REF, value=said + ("|" + ";".join(guessed.values()) if guessed else ""))


def blocks(rows: list[dict[str, Any]], offset_ft: Optional[float] = None) -> list[tuple]:
    """The roads in the EAP's appendix: what stood there, and what each flood did. offset_ft: from the project's elevations, in which the roads are measured, to NAVD88, which the rest of the valley's tables have."""
    rows = [r for r in rows if r["scenario"] in ("sunny_day", "sdf")]
    if not rows:
        return []
    from ..eap.sheets import hmm

    two = any(r.get("run") for r in rows)
    fmt = lambda x, n=1: "" if x is None else f"{x:,.{n}f}"  # noqa: E731
    named = lambda r: r["road"] + (f" ({r['run']})" if two else "")  # noqa: E731

    def over(r: dict) -> str:
        if not r["over_road_ft"]:
            return "dry, flows around" if around(r) else "dry"
        t = r["over_from_hr"]
        return fmt(r["over_road_ft"]) + ("" if t is None else ", before the breach" if t <= 0 else f" from {hmm(t)}") + (", most flows around" if around(r) else "")  # 0: the run begins with water on the road, as where a closed road stands in the river's own way

    def back(r: dict) -> str:
        return "" if held(r) is None else fmt(max(held(r), 0.0))

    places: dict[tuple, dict[str, dict]] = {}
    stood: dict[tuple, dict[str, dict]] = {}
    for r in sorted(rows, key=lambda r: (r["river_mile"], r.get("run") or "")):
        places.setdefault((r["river_mile"], named(r)), {})[r["scenario"]] = r
        stood.setdefault((r["river_mile"], r["road"]), {}).setdefault(r.get("run") or "", r)
    floods = [s for s in ("sunny_day", "sdf") if any(s in q for q in places.values())]
    runs = list(dict.fromkeys(c for q in stood.values() for c in q))
    head = ["Road", "River mile", *([f"Roads {c}" for c in runs] if two else ["What the flood finds"]), f"Top of the road (ft{', NAVD88' if offset_ft is not None else ', project elevation'})"]
    body, guessed = [], {}
    for (mile, name), q in stood.items():
        for r in q.values():
            if r.get("guessed"):
                guessed[name] = r["guessed"].replace("; ", ", ")
        finds = [str(q[c]["what"]).split(":")[0] + (" (assumed)" if q[c].get("guessed") else "") if c in q else "" for c in runs]
        top = next((r["road_ft"] for r in q.values() if r["road_ft"] is not None), None)
        body.append([name, fmt(mile, 2), *finds, fmt(None if top is None else top + (offset_ft or 0.0))])
    did = [[name, fmt(mile, 2), *(x for s in floods for x in ((fmt(q[s]["peak_flow_cfs"], 0), back(q[s]), over(q[s])) if s in q else ("", "", "")))] for (mile, name), q in places.items()]
    out: list[tuple] = [("p", "Roads and railroads on a bank across the valley hold the flood back until it runs over them. What stood at each one in the HEC-RAS model"
                         + (". The model ran twice, with the roads blocked and with the roads open, and the maps show the worse of the two at every place" if two else "") + ":"), ("table", head, body)]
    if guessed:
        out.append(("p", "Assumed by OpenEAP, because no public record has it: " + "; ".join(f"{name}: {what}" for name, what in guessed.items()) + "."))
    return [*out, ("p", "What each flood did there. Held back is how much higher the water stood above the road than below it, without what the streambed itself falls there. Over the road is the deepest water on it, with the time from the start of the breach until the water ran over it (h:mm)."
                        + (" Where the flood flows around a road, most of its water passes where the road's bank ends or lies lower, for example at the underpass of a street." if any(around(r) for r in rows) else "")),
            ("table", ["Road", "River mile", *(f"{FLOODS.get(s, s).capitalize()}: {x}" for s in floods for x in ("largest flow (cfs)", "held back (ft)", "over the road (ft)"))], did)]


__all__ = ["blocks", "gate", "held", "holds", "read"]
