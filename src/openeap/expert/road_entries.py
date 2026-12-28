"""The culverts, bridges and gates that the user entered, looked at before HEC-RAS runs: do they fit under the road, do they stand on the stream's bed, and are they in feet?"""

from __future__ import annotations

from typing import Iterator

from ..hec import roads as RD
from ..hec import settings as ST
from .finding import Finding, Fix, Option, Question
from .fixes import KEEP

PIPES_IN = {12, 15, 18, 21, 24, 27, 30, 33, 36, 42, 48, 54, 60, 66, 72, 78, 84, 90, 96, 102, 108, 114, 120, 132, 144}  # the sizes round pipes are made in, inches
COVER_FT = 1.0  # what the road's level in the lidar may be off by


def look(s: ST.Sheet, datum: float = 0.0) -> list[Finding]:
    """datum: NAVD88 minus the project's elevations."""
    from ..hec.ras_scene import NO_FETCH, Reach

    asked = RD.one_by_one(s)
    if not asked:
        return []
    rows = {f"road_{r.key}": r for r in RD.measured(s.run, Reach.of(s.run), s.values(), NO_FETCH) or []}
    return [f for v, more in asked if v.key in rows for f in _road(rows[v.key], {x.key[len(v.key) + 1:]: x for x in more}, datum)]


def _road(r: RD.Road, p: dict[str, ST.Var], datum: float) -> Iterator[Finding]:
    kind = p["kind"].value if "kind" in p else ""
    if kind not in RD.KINDS:
        return
    deep, name = r.level - r.bed, f"{r.name} (mile {r.mile:g})"  # the road beside the stream, as RD.suggest has it: where water first runs over it, it can be much lower
    x = {k: float(v.value) for k, v in p.items() if v.kind == "number"}
    if kind in ("weir", "gate") or kind in RD.CULVERTS:
        yield from _level(r, name, p["bottom_ft"], x["bottom_ft"], datum, deep, kind)
    if kind in RD.CULVERTS:
        round_ = RD.CULVERTS[kind]["shape"] == 1
        size = p["width_ft"] if round_ else p["height_ft"]
        room = r.level - x["bottom_ft"] if abs(x["bottom_ft"] - r.bed) < 0.5 * deep else deep
        yield from _tall(r, name, "culvert", size, x["width_ft"] if round_ else x["height_ft"], room, {} if round_ else p, x)
    elif kind == "bridge":
        yield from _tall(r, name, "opening under the bridge", p["height_ft"], x["height_ft"], deep, {}, x)
    elif kind == "gate":
        yield from _tall(r, name, "gate", p["height_ft"], x["height_ft"], r.level - x["bottom_ft"] if x["bottom_ft"] < r.level else deep, p, x)


def _tall(r: RD.Road, name: str, what: str, v: ST.Var, h: float, room: float, others: dict[str, ST.Var], x: dict[str, float]) -> Iterator[Finding]:
    """Higher than the road stands above the stream."""
    if h <= room + COVER_FT:
        return
    feet = h / 12.0
    if h >= 12 and feet <= room + COVER_FT and (round(h) in PIPES_IN and abs(h - round(h)) < 0.01 or h > 3 * room):
        both = {v.key: _tidy(feet)}
        w = others.get("width_ft")
        if w is not None and w is not v and x["width_ft"] >= 12:  # both sides of a box come from the same drawing
            both[w.key] = _tidy(x["width_ft"] / 12.0)
        yield _finding("entry_units", v, f"The {what} under {name} is {h:g} ft high, and the road stands only {r.level - r.bed:.0f} ft above the stream. {h:g} inches are {_tidy(feet):g} ft, and that fits.", 0.92,
                       [Option(f"Change it to {_tidy(feet):g} ft", f"{h:g} is taken as inches.", {"ras": both})], h, _tidy(feet))
        return
    yield _finding("road_fit", v, f"The {what} under {name} is {h:g} ft high, but the road stands only {r.level - r.bed:.0f} ft above the stream (from the lidar), so it does not fit under it. HEC-RAS refuses it, or lets water through "
                   "where the road is.", 0.85, [Option(f"Go back to {v.shown_suggestion} ft", "What fits under the road, as OpenEAP filled it in.", {"ras": {v.key: None}})] if v.changed else [], h, max(room - 1.0, 0.5))


def _level(r: RD.Road, name: str, v: ST.Var, at: float, datum: float, deep: float, kind: str) -> Iterator[Finding]:
    """The bottom of a culvert or gate, or the low spot of the road: at the stream, and not above the road."""
    what = {"gate": "sill of the gates", "weir": "low spot"}.get(kind, "bottom of the culvert")
    top = r.over if kind == "weir" else r.level
    lo, hi = r.bed - max(3.0, 0.3 * deep), top + COVER_FT if kind == "weir" else r.bed + 0.6 * deep
    if lo <= at <= hi:
        return
    if abs(datum) > max(deep, 3.0) and lo <= at - datum <= hi:
        yield _finding("entry_datum", v, f"The {what} at {name} is at {at:,.1f} ft, and the stream there at {r.bed:,.1f} ft on this project's elevations. {at:,.1f} ft fits when it is NAVD88, which is {datum:,.1f} ft higher here.", 0.92,
                       [Option(f"Change it to {at - datum:,.2f} ft", "The same level on the project's elevations.", {"ras": {v.key: round(at - datum, 2)}})], at, round(at - datum, 2))
        return
    where = f"{at - top:,.0f} ft above the road" if at > top else f"{at - r.bed:,.0f} ft above the stream" if at > r.bed else f"{r.bed - at:,.0f} ft under the stream's bed"
    yield _finding("road_fit", v, f"The {what} at {name} is at {at:,.1f} ft, {where}. The lidar has the stream there at {r.bed:,.1f} ft and the road at {top:,.1f} ft on this project's elevations.", 0.85,
                   [Option(f"Go back to {v.shown_suggestion} ft", "The level that the lidar gives.", {"ras": {v.key: None}})] if v.changed else [], at, r.bed)


def _finding(id: str, v: ST.Var, says: str, sure: float, options: list[Option], has: float, want: float) -> Finding:
    fixes = [Fix(o.label, o.changes, o.means, kind="geometry", sure=sure) for o in options]
    options = options + [Option(KEEP, "The report carries your reason.", {})]
    return Finding(id, "check", says, confidence=sure, source="entry", fixes=fixes, question=Question(id, f"Is {v.shown} ft what you meant?", options, 0, ""), about=v.key,
                   numbers={"has": has, "expected": want})


def _tidy(x: float) -> float:
    return round(x, 2) if abs(x - round(x, 1)) > 0.01 else round(x, 1)


__all__ = ["look"]
