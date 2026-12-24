"""What the gate report and the EAP say about the roads: what stood at each one in the model, who gave its size, and what the flood did there."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..gates import Status
from ..plain import read_rows

HOLDS_FT = 2.0  # water this much higher above a road than below it: what is under the road matters. A river falls less than that over the same distance
REF = "HEC-RAS 1D Technical Reference Manual, Modeling Bridge and Culvert Crossings (dam breaks); FEMA P-946 (2013)"
FLOODS = {"sunny_day": "sunny-day breach", "sdf": "design flood breach", "sdf_no_breach": "design flood, dam intact"}


def read(results: Path) -> list[dict[str, Any]]:
    """The rows of roads.csv with numbers as numbers."""
    f = Path(results) / "roads.csv"
    if not f.exists():
        return []
    return [{k: _number(k, v) for k, v in r.items()} for r in read_rows(f)]


def _number(key: str, x: str) -> Any:
    if key not in ("river_mile", "road_ft", "peak_flow_cfs", "level_above_ft", "level_below_ft", "over_road_ft", "over_from_hr"):
        return x
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def both(rows: list[dict[str, Any]]) -> set[tuple[str, float]]:
    """The roads (name, mile) that the model ran open too."""
    return {(r["road"], r["river_mile"]) for r in rows if r.get("run") == "open" and not str(r["what"]).startswith("blocked")}


def holds(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The blocked roads that hold the flood back by HOLDS_FT or more where the model did not run them open too: at each the flood where they do so most, with `head_ft`."""
    two = both(rows)
    worst: dict[tuple, dict] = {}
    for r in rows:
        k = (r["road"], r["river_mile"])
        if k in two or not str(r["what"]).startswith("blocked") or r["level_above_ft"] is None or r["level_below_ft"] is None:
            continue
        head = r["level_above_ft"] - r["level_below_ft"]
        if head >= HOLDS_FT and head > worst.get(k, {"head_ft": 0.0})["head_ft"]:
            worst[k] = {**r, "head_ft": round(head, 1)}
    return sorted(worst.values(), key=lambda r: -r["head_ft"])


def gate(rep, rows: list[dict[str, Any]]) -> None:
    """What stands at the roads, and which of it OpenEAP guessed."""
    if not rows:
        return
    seen = {(r["road"], r["river_mile"], r.get("run", ""), r["what"]): r for r in rows}
    names = {}
    for (road, mile, case, what), r in seen.items():
        names.setdefault((mile, road), []).append((f"{case}: " if case else "") + what.split(":")[0] if what.startswith("blocked") else (f"{case}: " if case else "") + what)
    said = "; ".join(f"{road} (mile {mile:g}) {' and '.join(dict.fromkeys(w))}" for (mile, road), w in sorted(names.items()))
    guessed = {(r["river_mile"], r["road"]): r["guessed"] for r in rows if r.get("guessed")}
    n = len(names)
    text = f"{n} road or railroad bank{'s' if n > 1 else ''} across the valley in the model: {said}."
    if guessed:
        text += " Assumed by OpenEAP, because no public record has it: " + "; ".join(f"{road} (mile {mile:g}): {g.replace('; ', ', ')}" for (mile, road), g in sorted(guessed.items())) + ". Enter the real sizes, or accept them."
    rep.add("hydraulics.crossings", "hydraulics", Status.SIGNOFF if guessed else Status.INFO, text, REF, value=said + ("|" + ";".join(guessed.values()) if guessed else ""))


def blocks(rows: list[dict[str, Any]]) -> list[tuple]:
    """The roads in the EAP's appendix: what stood there, and what the flood did."""
    rows = [r for r in rows if r["scenario"] in ("sunny_day", "sdf")]
    if not rows:
        return []
    two = any(r.get("run") for r in rows)
    fmt = lambda x, n=1: "" if x is None else f"{x:,.{n}f}"  # noqa: E731
    body = [[r["road"] + (f" ({r['run']})" if two else ""), fmt(r["river_mile"], 2), str(r["what"]).split(":")[0] + (f". Assumed: {r['guessed'].replace('; ', ', ')}" if r.get("guessed") else ""),
             FLOODS.get(r["scenario"], r["scenario"]), fmt(r["peak_flow_cfs"], 0), fmt(r["road_ft"]), fmt(r["level_above_ft"]), fmt(r["level_below_ft"]),
             (f"{fmt(r['over_road_ft'])} from {fmt(r['over_from_hr'], 2)} h" if r["over_from_hr"] is not None else fmt(r["over_road_ft"])) if r["over_road_ft"] else "dry"]
            for r in sorted(rows, key=lambda r: (r["scenario"] != "sunny_day", r["river_mile"], r.get("run", "")))]
    return [("p", "Roads and railroads on a bank across the valley hold the flood back until it runs over them. What stood at each one in the HEC-RAS model, and what the flood did there"
             + (". Both ways were run, and the maps show the worse of the two at every place" if two else "") + ":"),
            ("table", ["Road", "River mile", "What the flood finds", "Flood", "Largest flow (cfs)", "Road (ft)", "Water above it (ft)", "Water below it (ft)", "Over the road (ft)"], body)]


__all__ = ["blocks", "gate", "holds", "read"]
