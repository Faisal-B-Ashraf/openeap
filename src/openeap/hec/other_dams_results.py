"""What the other dams on the stream did in the HEC-RAS runs: did the flood run over each one, did it fail, when, and how much water came past it. Written to other_dams.csv beside the other results."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

from ..gates import Status
from ..plain import read_rows
from .other_dams import KIND, OVER_LAKE_FT, runs_over

OVER_FT = 0.5  # water this deep over the top of a dam that is taken to hold: a dam of earth may well not
FLOODS = {"sunny_day": "sunny-day flood", "sdf": "design flood", "sdf_no_breach": "design flood without a failure"}
REF = "FERC Engineering Guidelines Ch. 6, Section 6-3.2.2 H; FEMA P-946 (2013), Section 4.5"


def name_in(sc, way) -> Optional[str]:
    """How HEC-RAS's results name the structure of a dam: the connection in 2D, the river station in 1D. None where the model has no room for it."""
    for k in getattr(sc, "links", None) or getattr(sc, "nodes", None) or ():
        if k.way is way:
            return getattr(k, "name", None) or k.rs
    return None


def rows(sid: str, ways: list, sc, pl, off: float, zero: float) -> list[dict[str, Any]]:
    """One row for each other dam in the model: the highest water behind it, when that ran over its top, when its breach began, and the largest flow past it. Levels are on the project's elevations,
    times in hours after the breach of this dam."""
    out = []
    for w in ways:
        r, x = w.road, pl.structures.get(name_in(sc, w) or "")
        if r.kind != KIND or x is None:
            continue
        level, top = x.above - off, r.level
        fails = w.dam is not None and sid != "sdf_no_breach"
        began = x.breach_hr
        if fails and began is None:  # HEC-RAS 6.6 writes that only for the first breach of a model
            there = np.flatnonzero(level >= w.dam.starts.get(sid, w.dam.trigger) - 0.005)
            began = float(x.t_hr[there[0]]) if len(there) else None
        over = np.flatnonzero(level > top)
        after = lambda t: "" if t is None else round(float(t) - zero, 2)  # noqa: E731
        out.append({"scenario": sid, "key": r.dam["key"], "dam": r.name, "river_mile": r.mile, "top_ft": round(top, 1), "highest_ft": round(float(level.max()), 1), "over_top_ft": round(max(float(level.max()) - top, 0.0), 1),
                    "over_top_from_hr": after(x.t_hr[over[0]] if len(over) else None), "fails": "yes" if fails else "no", "breach_hr": after(began), "peak_flow_cfs": round(float(x.flow.max())),
                    "peak_hr": after(x.t_hr[int(x.flow.argmax())]), "runs_over": "yes" if runs_over(r) else ""})
    return out


def missing(run, built) -> dict[str, str]:
    """The other dams within the reach of the model that are not in it, by their keys, and why."""
    from .roads import not_found

    out = {x["key"]: x["why"] for x in not_found(run)}
    for w in built.ways:
        if w.road.kind == KIND and any(name_in(built.of(sid).scene, k) is None for sid in ("sunny_day", "sdf") for k in built.of(sid).ways if k.road.key == w.road.key):
            out[w.road.dam["key"]] = "there is no room for it in the model: this dam, another bank or the edge of the model is too close"
    return out


def read(results: Path) -> list[dict[str, Any]]:
    """The rows of other_dams.csv with numbers as numbers."""
    f = Path(results) / "other_dams.csv"
    if not f.exists():
        return []
    words = ("scenario", "key", "dam", "fails", "run", "runs_over")
    return [{k: v if k in words else None if v in ("", None) else float(v) for k, v in r.items()} for r in read_rows(f)]


def too_deep(r: dict[str, Any]) -> bool:
    """Whether the flood stood so deep over the top of a dam that it may well not hold. One with a lake that runs over it all the time stands up to that, and to a little more."""
    return r["over_top_ft"] > OVER_FT + (OVER_LAKE_FT if r.get("runs_over") else 0.0)


def broke(rs: list[dict[str, Any]], sid: Optional[str] = None) -> set[str]:
    """The dams (their keys) whose breach opened: in the flood `sid`, or in any."""
    return {r["key"] for r in rs if r["breach_hr"] is not None and sid in (None, r["scenario"])}


def _when(h: float, main: str) -> str:
    m = abs(h) * 60
    much = f"{m:.0f} minutes" if m < 90 else f"{m / 60:.1f} hours"
    return f"{much} {'before' if h < 0 else 'after'} {main}"


def told(rs: list[dict[str, Any]], key: str, main: str) -> str:
    """What one dam did, flood by flood, in one or two sentences. main: the name of the dam that the project is about."""
    out = ["Its lake stands as high as its top in the lidar, so water runs over all of it at any time."] if any(r["key"] == key and r.get("runs_over") for r in rs) else []
    for r in (r for r in rs if r["key"] == key):
        run = f", with the roads {r['run']}" if r.get("run") else ""
        flood = f"{FLOODS.get(r['scenario'], r['scenario'])}{run}"
        if r["breach_hr"] is not None:
            out.append(f"In the {flood} it fails {_when(r['breach_hr'], main)} and {r['peak_flow_cfs']:,.0f} cfs come past it.")
        elif r["over_top_ft"] > 0:
            out.append(f"In the {flood} the water runs up to {r['over_top_ft']:.1f} ft deep over its top and it holds; {r['peak_flow_cfs']:,.0f} cfs come past it.")
        else:
            out.append(f"In the {flood} the water stays {r['top_ft'] - r['highest_ft']:.1f} ft below its top and it holds.")
    return " ".join(out)


def gate(rep, rs: list[dict[str, Any]], titles: dict[str, str], main: str) -> None:
    """One line for each other dam in the runs, and a question for the one that is taken to hold while the flood runs over it."""
    for key in dict.fromkeys(r["key"] for r in rs):
        mine = [r for r in rs if r["key"] == key]
        name, cid = titles.get(key) or mine[0]["dam"], f"hydraulics.cascade.{key}"
        fails, over = any(r["fails"] == "yes" for r in mine), max(mine, key=lambda r: r["over_top_ft"])
        if fails and not broke(mine):
            rep.add(cid, "hydraulics", Status.WARN, f"{name} is set to fail too, but the flood from {main} never brings its water high enough: {told(mine, key, main)} So the maps show the flood without its failure. If it can fail another "
                    "way, change the water level at which it starts to fail on the HEC-RAS list; if not, say that it holds.", REF, "never failed")
        elif fails and any(r["fails"] == "yes" and r["breach_hr"] is None and too_deep(r) for r in mine):
            rep.add(cid, "hydraulics", Status.WARN, f"{name} is set to fail too, and holds in a flood that runs over it. {told(mine, key, main)} The storm alone brings most of that water, and the flood from {main} adds too little to start its breach. "
                    f"To see it fail there, say no to \"in the design flood it fails when the flood from this dam arrives\" on the HEC-RAS list: it then fails as soon as the water is over its top.", REF, "held under water")
        elif not fails and too_deep(over):
            alone = [r for r in mine if r["scenario"] == "sdf_no_breach" and too_deep(r)]
            why = "It was not made for a flood so deep, and if it fails, its water comes on top of this flood." if over.get("runs_over") else (
                "FERC and FEMA take an earth dam that is overtopped to fail, and its water would then come on top of this flood.")
            rep.add(cid, "hydraulics", Status.WARN, f"{name} is taken to hold, but the flood runs {'deep ' if over.get('runs_over') else ''}over it. {told(mine, key, main)} {why} "
                    + (f"The design storm alone overtops it, even if {main} holds. " if alone else "") + f"Does it fail too? Say so on the page HEC models, step 2, or in the setup (cascade_dams.{key}.include), and run HEC-RAS again.", REF, f"{over['over_top_ft']:.1f} ft over its top")
        else:
            rep.add(cid, "hydraulics", Status.INFO, f"{name}: {told(mine, key, main)}", REF, "failed" if broke(mine) else "held")


def includes(rs: list[dict[str, Any]], names: dict[str, str], floods: Iterable[str]) -> str:
    """What the maps say about the other dams that are set to fail: which of them do in which of the breach floods. '' without one."""
    keys = [k for k in dict.fromkeys(r["key"] for r in rs if r["fails"] == "yes")]
    ran = [s for s in ("sunny_day", "sdf") if s in floods]
    always = [k for k in keys if all(k in broke(rs, s) for s in ran)]
    out = [f"Includes the cascade failure of {' and '.join(names.get(k, k) for k in always)}."] if always else []
    for k in (k for k in keys if k not in always):
        there = [FLOODS[s] for s in ran if k in broke(rs, s)]
        out.append(f"Includes the cascade failure of {names.get(k, k)} in the {there[0]} only: the other flood does not bring it down." if there else
                   f"{names.get(k, k)} would fail too if the flood ran over it, but no flood here brings its water that high.")
    return " ".join(out)
