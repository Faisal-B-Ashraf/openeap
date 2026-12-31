"""The troubleshooter: looks at every HEC-HMS and HEC-RAS run, says what is wrong and why, asks before it changes anything that the flood depends on, and
keeps the record of what was changed, by whom and what it did to the answer.

    look(run)                     a finished run: the silent-mistake checks on every flood
    stopped(run, error)           a run that HEC refused or gave up on: its message in plain words, and what may have led to it
    decide(project, run, ...)     the user's answer: change it, or keep it for a reason
    numbers(run), compare(...)    the results before and after

Everything it finds is in out/hec/doctor.json, everything it did in out/hec/doctor_log.json and, to read, doctor_log.md.
"""

from __future__ import annotations

import json
import math
from dataclasses import fields, replace
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Optional

from ..breach import rigid_kind
from ..hec import by_hand
from ..hec.hms_model import HecError
from ..plain import in_a_row, plain, read_kept, read_rows, write_text
from ..progress import when
from . import checks, entries, messages, storm, trained, versions
from .finding import Finding, Fix, Option, Place, Question, in_order, problems
from .fixes import Desk, with_fixes
from .signs import Look, alone, num, signs

FOUND, LOG, LOG_TEXT = "doctor.json", "doctor_log.json", "doctor_log.md"
PROGRAMS = {"hms": "HEC-HMS", "ras": "HEC-RAS"}
FLOODS = {"sunny_day": "Sunny-day breach", "sdf": "Design flood breach", "sdf_no_breach": "Design flood, dam intact", "look": "First look"}
SAME = 0.15  # a decision to keep something holds while the number it was about stays this close
# what can upset a run before it ends, and shows in the settings it started with
LEADS_TO_TROUBLE = {"step_long", "breach_fast", "breach_coef", "terrain_metres", "terrain_holes", "datum_shift", "sections_sparse", "cells_coarse", "n_slip", "n_low", "outlet_steep", "tolerance_loose",
                    "storage_units", "storage_capped", "still_switches", "crest_low", "lengths_wrong", "inflow_units", "pool_high", "breach_shallow", "breach_no_bottom", "breach_negative", "breach_deep", "sections_copied",
                    "terrain_shifted", "n_swapped", "end_level"}
CHECKS = len([p for p in problems().values() if p.of in ("ras", "hms") and not p.loud])
UPSET = ("ras_unstable", "ras_stuck", "ras_too_long", "ras_unknown")  # HEC-RAS broke off, and its words don't name the reason
AT_ROAD_MI = 0.15  # a road stands this close to the place that a check names
LANES_MI = 0.05  # two banks this close together, such as those of a highway's two roadways, hold one pond
OPEN_MODEL = "In the model with the roads open."  # the first evidence of what was found there, where the roads were run both ways
LEAKS = 0.2, 0.02  # a blocked road's bank lets this share of the flow past the road through, and this share of the dam's flood
TRIES = 2  # times OpenEAP changes how HEC-RAS computes by itself after a run went unstable


def folder(run) -> Path:
    return Path(run.outdir) / "hec"


# ------------------------------------------------------------------ what is there to look at


def desk(run) -> Desk:
    """The variable lists of the project, as far as they can be made."""
    from ..hec import longer, ras_settings, settings

    sheets = {}
    for program, make in (("hms", settings.hms), ("ras", ras_settings.ras)):
        try:
            sheets[program] = make(run)
        except (HecError, KeyError, ValueError, TypeError, AttributeError):
            continue
    d = Desk(sheets)
    off = d.number("datum_offset_ft")
    return Desk(sheets, off if off == off else float(run.project.datum_offset_ft or 0.0), log=log(run), peak_cfs=ras_settings.smaller_peak(run), end=longer.now(run))


def cases(run, project: str) -> dict:
    """The finished plans of a HEC-RAS project, measured, each with what is known about the dam."""
    from ..hec import ras_model
    from .case import read_ras
    from .context import from_run

    out, prj = {}, Path(project)
    for i, sid in enumerate(ras_model.wanted(run), 1):
        hdf = prj.with_suffix(f".p{i:02d}.hdf")
        if hdf.exists():
            out[sid] = read_ras(hdf, from_run(run, sid))
    return out


def look(run) -> list[Finding]:
    """Everything the checks have to say about the runs as they stand, worst first. [] with nothing found, and nothing to look at is not nothing found: see state()."""
    from ..hec import longer, ras_model

    found: list[Finding] = []
    meta, _ = ras_model.current(run)
    end = longer.now(run) if meta is not None else None
    n, twice, gone = 0, [], []
    if meta is not None:
        for way, project in (meta.get("models") or {"": meta["project"]}).items():  # with the roads run both ways there are two
            cs = cases(run, project)
            gone += [(ras_model.RUNS[sid].lower() + (" with the roads open" if way == "open" else ""), Path(project).parent) for sid in ras_model.wanted(run) if sid not in cs]
            got = [f for c in cs.values() for f in seen(c)] + (checks.compare(cs, end.limit.ft, end.rule) if end else checks.compare(cs))
            if theirs := by_hand.changed(Path(project).parent):
                late = any(f.id == "old_results" for f in got)  # changed once more after it was computed
                got = [f for f in got if f.id != "old_results"]  # the same, said better
                for f in got if theirs.plans else ():
                    f.evidence.insert(0, "In the model as somebody changed it.")
                peaks = {ras_model.RUNS[sid].lower(): (Look(c).peak, (meta["summary"].get(sid) or {}).get("peak_dam_flow_cfs")) for sid, c in cs.items()}
                got.append(_theirs(theirs, "ras", ras_model.folder(run) / "openeap_run.json", peaks, late, "by_hand" in meta))
            twice = twice or [x for sid, c in cs.items() for x in [again(sid, c)] if x]
            if way == "open":
                for f in got:
                    f.evidence.insert(0, OPEN_MODEL)
            if way != "open" and any(c.kind == "2d" for c in cs.values()):
                got += leaking(run, {sid: Look(c).peak for sid, c in cs.items()})
            found += got + ([] if n or not cs else versions.examine(max(cs.values(), key=lambda c: len(c.plan.get("has") or []))))  # once: every run is of the same version
            n += len(cs)
        found = _at_dams(run, _at_roads(run, found, meta.get("fema_bridges"))) + ([_gone(run, meta, gone, not n)] if gone else [])
    d = desk(run)
    found = with_fixes([f for f in merge(found) if not _by_openeap(f, d)], d) + rained(run, d)
    known = {f.id for f in found}
    found = in_order(found + [f for f in entered(run, d) if not (f.id in entries.PAIRS and f.id in known)])  # what a run has shown as well is said once
    _mind(run, found)
    _write(run, {"state": "looked", "of": _today(run), "runs": n, "checks": CHECKS, "twice": twice}, found)
    return found


def _gone(run, meta: dict, gone: list[tuple[str, Path]], all_: bool) -> Finding:
    """The EAP has the floods, but HEC-RAS's own files of them are not there any more, and the checks read those. gone: (the flood, where its file should be)."""
    had = read_kept(folder(run) / FOUND, {})
    if (had.get("of") or {}).get("ras") != meta["fingerprint"]:
        last = []
    elif before := next((x for x in had["findings"] if x["id"] == "results_gone"), None):
        last = before["evidence"]
    else:
        open_ = [finding(x) for x in had["findings"] if not x.get("kept") and x["severity"] != "note"]
        last = [f"When OpenEAP looked at them last, {when(datetime.fromisoformat(had['at']).timestamp())}, " + (f"this was open: {'; '.join(dict.fromkeys(f.title for f in open_))}." if open_ else "nothing was open.")]
    which, it = "these runs" if all_ else f"the {' and the '.join(x for x, _ in gone)}", "it" if len(gone) == 1 and not all_ else "them"
    return Finding("results_gone", "check", f"OpenEAP could not look over {which}: HEC-RAS's own results of {it} are not in {gone[0][1]} any more. The maps and tables of the EAP still show {it}, but the checks "
                   "for mistakes that HEC-RAS does not report read those files.", evidence=last, confidence=0.95, numbers={"has": float(len(gone)), "expected": 0.0})


def _theirs(c: by_hand.Changed, program: str, done: Path, peaks: Optional[dict] = None, late: bool = False, taken: bool = False) -> Finding:
    """Somebody opened OpenEAP's model in HEC-RAS or HEC-HMS and changed it. The EAP does not know of that. done: the file that OpenEAP wrote when it had read the results; peaks: the largest flow at the dam in
    each flood, {flood: (in the results that stand there now, in the EAP)}; late: something was changed again after the last run; taken: the EAP rests on a changed run already."""
    at = f"{c.when:%B} {c.when.day}, {c.when.year}" if c.when else "a later day"
    own = datetime.fromtimestamp(done.stat().st_mtime)
    rests = f"{'the changed run that was taken on' if taken else 'the run that OpenEAP made on'} {own:%B} {own.day}"
    again_ = "and computed it there" if c.plans else "and did not compute it again"
    more = [f"Largest flow at the dam in the changed run, and in the EAP: {'; '.join(f'{k} {a:,.0f} and {b:,.0f} cfs' for k, (a, b) in peaks.items() if b)}."] if peaks and c.plans else []
    ready = program == "ras" and bool(c.plans) and not c.stale and not late
    if program == "ras" and not ready:
        more.append("The EAP can take the changed run as soon as every flood is computed with the changes: press Compute in HEC-RAS for " + ("every plan again." if late or not c.stale else
                    f"plan{'s' if len(c.stale) > 1 else ''} {', '.join(map(str, c.stale))}."))
    return Finding("changed_by_hand" if program == "ras" else "hms_changed_by_hand", "wrong" if c.plans else "check",
                   f"Somebody changed OpenEAP's {PROGRAMS[program]} model after OpenEAP had run it (last on {at}), {again_}. The maps and tables of the EAP do not have that change: "
                   f"they come from {rests}. The next run of OpenEAP writes its own model again.", evidence=[f"Changed: {x}." for x in c.lines[:12]] +
                   ([f"And {len(c.lines) - 12} more."] if len(c.lines) > 12 else []) + more, confidence=0.97, numbers={"has": float(len(c.lines)), "expected": 0.0, "ready": float(ready)})


def again(sid: str, c) -> Optional[dict]:
    """The peak at the dam a second time, without HEC-RAS: from the reservoir's storage, the breach and the weir equation."""
    x = Look(c)
    coef = num((c.dam.get("set") or {}).get("weir_coef"))
    cfs, hours = alone(x, coef if coef > 0 else 2.6)
    return {"flood": sid, "hec_ras_cfs": round(x.peak), "alone_cfs": round(cfs), "alone_hr": round(hours, 3)} if math.isfinite(cfs) and x.peak > 0 else None


def seen(c) -> list[Finding]:
    """One finished run through the checks, and past the trained part, which has only seen embankments fail and let out a flood."""
    z, known = signs(c), c.known or {}
    found = checks.examine(c, z)
    if c.kind in ("1d", "2d") and (rigid_kind((known.get("dam") or {}).get("kind")) or checks.no_flood(checks.Exam(c, z))):
        return versions.name(c, in_order(found))
    return versions.name(c, in_order(trained.join(c.kind, z, found, known.get("flood", ""))))


def _today(run) -> dict[str, Optional[str]]:
    """What the results on disk belong to, by program; None without results of today's inputs."""
    from ..hec import hms_model, ras_model

    hms, meta = hms_model.current(run)[0], ras_model.current(run)[0]
    models = [by_hand.mark(Path(p).parent) for p in (meta.get("models") or {"": meta["project"]}).values()] if meta else None  # somebody may change the model that these results were made with
    return {"hms": hms.meta.get("fingerprint") if hms is not None else None, "ras": (meta or {}).get("fingerprint"), "files": plain(models), "hms_files": plain(by_hand.mark(hms_model.folder(run))) if hms else None}


def held(run, stopped: Iterable[tuple[Finding, str]] = ()) -> list[Finding]:
    """The blocked roads that hold the flood back, where the answer to what is under them changes the maps. stopped: what the checks said about roads that let next to nothing past, each with the road's name."""
    from ..hec import ras_model, road_report

    rows = road_report.holds(road_report.read(ras_model.results(run)))
    if not rows:
        return []
    them = "it" if len(rows) == 1 else "them"
    return [_holding(rows, stopped, "", f"The model has {them} blocked; if debris does not close {them}, more water goes down the valley, sooner.")]


def guessed(run, stopped: Iterable[tuple[Finding, str]] = ()) -> list[Finding]:
    """The open roads that hold the flood back although nobody has said how wide their openings are, and no record has it: then OpenEAP's guess rules the flood below them."""
    from ..hec import ras_model, road_report

    rows = road_report.narrow(road_report.read(ras_model.results(run)))
    if not rows:
        return []
    says = ("That width is a guess: no public record has it, so OpenEAP took the width of the stream there." if len(rows) == 1 else
            "Those widths are guesses: no public record has them, so OpenEAP took the width of the stream at each.") + " Under a wider bridge more water goes down the valley, sooner."
    f = _holding(rows, stopped, "{}, and ", says)
    f.numbers["open"] = 1.0
    return [f]


def _holding(rows: list[dict], stopped: Iterable[tuple[Finding, str]], stands: str, then: str) -> Finding:
    """The question about roads that hold the flood back (road_report.holds, road_report.narrow). stands: how each one stands in the model, where that has to be said; then: what it means."""
    from ..hec import road_report

    most, road = max(stopped, key=lambda x: x[0].numbers["expected"] - x[0].numbers["has"], default=(None, ""))
    beside = lambda d: "level with the road" if abs(d) < 0.05 else f"{abs(d):,.1f} ft {'over' if d > 0 else 'under'} the road"  # noqa: E731
    says = "; ".join(f"{r['road']} (mile {r['river_mile']:g}) {stands.format(road_report.stands(r))}holds the water back by {r['head_ft']:.0f} ft in the {road_report.FLOODS.get(r['scenario'], r['scenario'])}"
                     for r in rows[:4])
    return Finding("road_holds", "check", ("" if most is None else _past(most, road)) + says + (f"; and {len(rows) - 4} more" if len(rows) > 4 else "") + f". {then}",
                   evidence=[f"{r['road']}: {r['peak_flow_cfs']:,.0f} cfs at most. Upstream the water stands {beside(r['level_above_ft'] - r['road_ft'])}, downstream {beside(r['level_below_ft'] - r['road_ft'])}"
                             for r in rows], places=[Place(r["road"], r["river_mile"]) for r in rows], confidence=0.9, run=rows[0]["scenario"], numbers={"has": rows[0]["head_ft"], "expected": 0.0},
                   about=" ".join(dict.fromkeys(r["key"] for r in rows)))


def _past(f: Finding, to: str) -> str:
    """What the checks measured at a bank across the valley: how much of the flood comes to it and gets past it, and how much less the breach lets out where the water above the bank stands against the dam."""
    from ..hec import road_report

    n, flood, says = f.numbers, road_report.FLOODS.get(f.run, f.run), ""
    if n["has"] < 0.5 * n["expected"] or "free" not in n:
        says = f"In the {flood} {checks.cfs(n['expected'])} come to {to} and only {checks.cfs(n['has'])} get past, so the maps show {'little' if n['has'] < 0.25 * n['expected'] else 'a smaller'} flood below it. "
    if "free" in n:
        says += ("The" if says else f"In the {flood} the") + f" water above {to} stands against the dam, so the breach lets out {checks.cfs(n['at_dam'])} at most, where {checks.cfs(n['free'])} would come with nothing below it. "
    return says


def leaking(run, peaks: dict[str, float]) -> list[Finding]:
    """Blocked roads in a 2D model whose bank lets the flood through below its top. It only holds the water where sides of the cells lie along its crest: with a plain grid, a dam in Tennessee got a flood
    30% too large half a mile below its first road. Water that gets around the end of a bank is another matter (road_report.around). peaks: the largest flow at the dam in each flood, cfs."""
    from ..hec import ras_model, road_report

    rows = [r for r in road_report.read(ras_model.results(run)) if str(r["what"]).startswith("blocked") and r.get("run") != "open" and r.get("through_cfs") and r["peak_flow_cfs"]]
    rows = [r for r in rows if r["through_cfs"] > max(LEAKS[0] * r["peak_flow_cfs"], LEAKS[1] * peaks.get(r["scenario"], math.inf), 100.0)]
    if not rows:
        return []
    w = max(rows, key=lambda r: r["through_cfs"])
    also = list(dict.fromkeys(r["road"] for r in rows if r["road"] != w["road"]))
    return [Finding("bank_leaks", "wrong", f"In the {road_report.FLOODS.get(w['scenario'], w['scenario'])} {checks.cfs(w['through_cfs'])} of the {checks.cfs(w['peak_flow_cfs'])} that get past {w['road']} (mile {w['river_mile']:g}), which is blocked in "
                    "this model, run through its bank below its top, inside cells that reach across it"
                    + (f". The same at {in_a_row(also)}." if also else "."), places=[Place(r["road"], r["river_mile"]) for r in rows], confidence=0.85,
                    run=w["scenario"], numbers={"has": w["through_cfs"], "expected": 0.0}, about=" ".join(dict.fromkeys(r["key"] for r in rows)))]


def _in_open(f: Finding) -> bool:
    """Whether a finding is of the model with the roads open, where they were run both ways."""
    return f.evidence[:1] == [OPEN_MODEL]


def _road(f: Finding, rows: list[dict]) -> Optional[dict]:
    """The road that stands where a finding names a place, as it was in that flood, and not one above the water that is held there. A flood that a road turns aside can leave its pond some way from the crossing:
    then the road along that pond that holds the water back most."""
    from ..hec import road_report

    mile, pond = f.numbers["mile"], f.numbers.get("pond", 0.0)
    rows = [r for r in rows if r["river_mile"] >= pond]
    head = lambda r: math.nan if (h := road_report.held(r)) is None else h  # noqa: E731
    r = min(rows, key=lambda r: (abs(r["river_mile"] - mile), r["scenario"] != f.run), default=None)
    if r is not None and abs(r["river_mile"] - mile) <= AT_ROAD_MI:
        return max((x for x in rows if x["scenario"] == r["scenario"] and x.get("run") == r.get("run") and abs(x["river_mile"] - r["river_mile"]) <= LANES_MI and head(x) > head(r)), key=head, default=r)
    return max((r for r in rows if r["scenario"] == f.run and r["river_mile"] <= mile and head(r) >= road_report.HOLDS_FT), key=head, default=None)


def _at_roads(run, found: list[Finding], theirs: Optional[dict[str, list[float]]] = None) -> list[Finding]:
    """A road that stops the flood is asked about once, by its name and with the other roads that hold water back. One that was also run open is not, for the maps hold the worse of the two, unless its opening
    is a guess that holds the flood back in that model too. theirs: the miles of the bridges that FEMA's own model has on this river, by the model that they stand in (ras_model.run). Some are on no list of roads."""
    from ..hec import other_dams_results as other, ras_model, road_report

    rows, dams = road_report.read(ras_model.results(run)), [r["river_mile"] for r in other.read(ras_model.results(run))]
    name = lambda r: (r["road"], r["river_mile"])  # noqa: E731
    two, closed, narrow = road_report.both(rows), {name(r) for r in road_report.holds(rows)}, {name(r) for r in road_report.narrow(rows)}
    rest, by_closed, by_narrow, theirs = [], [], [], theirs or {}
    for f in found:
        if f.id != "flood_stopped" or f.numbers.get("ground"):  # "ground": it is no road that holds the water
            rest.append(f)
            continue
        way = "open" if _in_open(f) else "blocked"
        miles, r = theirs.get(way, theirs.get("", ())), _road(f, [x for x in rows if (x.get("run") or way) == way])
        if abs((at := min(miles, key=lambda m: abs(m - f.numbers["mile"]), default=math.inf)) - f.numbers["mile"]) <= AT_ROAD_MI:
            listed = r is not None and abs(r["river_mile"] - at) <= LANES_MI and "FEMA's model" in f"{r['what']} {r.get('by')}"
            at_theirs = f"{r['road']}, FEMA's bridge {at:g} miles below the dam," if listed else f"FEMA's bridge {at:g} miles below the dam"
            rest.append(replace(f, says=f"{_past(f, at_theirs)}The bridge has the opening that FEMA's model gives it. The rest of its bank stands in HEC-RAS whatever runs over it and however long. "
                                "In the real flood it can wash out, and then more water goes down the valley, sooner.", numbers={**f.numbers, "road": 1.0, "fema": 1.0}))
            continue
        if r is None:  # "road": the checks see one of the map there
            rest.append(_not_closed(f) if f.numbers.get("road") and all(abs(x - f.numbers["mile"]) > AT_ROAD_MI for x in dams) else f)
        elif name(r) in closed:
            by_closed.append((f, r["road"]))
        elif name(r) in narrow and (name(r) not in two or _in_open(f)):
            by_narrow.append((f, r["road"]))
        elif name(r) not in two:
            rest.append(_not_closed(f, r))
    return rest + held(run, by_closed) + guessed(run, by_narrow)


def _not_closed(f: Finding, r: Optional[dict] = None) -> Finding:
    """The checks see a bank and a road beside it, and call the road closed. This one is open in the model, or it hardly holds the water back, or it has no bank there at all (no r). Then something else stands
    there, or the flood spreads out."""
    from ..hec import road_report

    spreads = "Either the valley is so wide there that it takes up much of the flood, or a bank that is on no map stands across it."
    place, beside = f"a place {f.places[0].says}" if f.places else "a place in the valley", {**f.numbers, "road": 0.0, "beside": 1.0}
    if r is None:
        return replace(f, says=f"{_past(f, place)}It is not the road there: the lidar shows no bank under it. {spreads}", numbers=beside)
    head = road_report.held(r)
    if head is None:
        return f
    at, by = f"{r['road']} (mile {r['river_mile']:g})", {"the lidar": ", as the lidar shows it", "you": ", as you have entered it", "National Bridge Inventory": ", by the National Bridge Inventory"}.get(str(r.get("by")), "")
    if head >= road_report.HOLDS_FT:
        return replace(f, says=f"{_past(f, at)}The road {road_report.stands(r)}{by}. The rest of its bank stands in HEC-RAS whatever runs over it and however long. In the real flood it can wash out, and then more water "
                       "goes down the valley, sooner.", about=r["key"], numbers={**f.numbers, "road": 1.0, "open": 1.0})
    if road_report.at_fall(r):  # an opening over a fall: how high the water would stand without the road, nothing here tells
        return replace(f, says=f"{_past(f, place)}{at} {road_report.stands(r)}, and the streambed falls by {r['bed_fall_ft']:.0f} ft there. Either its opening is too narrow for this flood, or the valley above it is so wide that it "
                       "takes up much of it.", about=r["key"], numbers={**f.numbers, "road": 1.0, "open": 1.0, "guess": float("width" in str(r.get("guessed") or ""))})
    return replace(f, says=f"{_past(f, place)}It is not the road there: {at} {road_report.stands(r)}, and holds the water back by less than {road_report.HOLDS_FT:.0f} ft. {spreads}", numbers=beside)


def _at_dams(run, found: list[Finding]) -> list[Finding]:
    """Another dam that is taken to hold though the flood runs over it is asked about by its name, in place of what the checks say about something across the valley there. One that is on record there and not in the
    model is named."""
    from ..hec import other_dams_results as other, ras_model, roads
    from ..hec.other_dams import ASIDE, SAME

    rows, out = other.read(ras_model.results(run)), []
    for key in dict.fromkeys(r["key"] for r in rows if r["fails"] == "no"):
        mine = [r for r in rows if r["key"] == key]
        r = max(mine, key=lambda r: r["over_top_ft"])
        if any(x["fails"] == "yes" for x in mine):
            continue
        near = [f for f in found if f.id == "flood_stopped" and abs(f.numbers["mile"] - r["river_mile"]) <= AT_ROAD_MI]
        found = [f for f in found if all(f is not x for x in near)]
        if other.too_deep(r):
            stops = max(near, key=lambda f: f.numbers["expected"] - f.numbers["has"], default=None)
            says = f"{r['dam']} (mile {r['river_mile']:g}) is taken to hold, and the {other.FLOODS.get(r['scenario'], r['scenario'])} runs up to {r['over_top_ft']:.1f} ft deep over its top. "
            if stops is not None:
                past = next((x["peak_flow_cfs"] for x in mine if x["scenario"] == stops.run), stops.numbers["has"])
                says += f"In the {other.FLOODS.get(stops.run, stops.run)} it holds much of the water back: {checks.cfs(stops.numbers['expected'])} come to it and {checks.cfs(past)} get past. "
            out.append(Finding("dam_overtopped", "check", says + ("Water runs over it at any time, but it was not made for a flood so deep. If it fails, its own water comes on top of this flood." if r.get("runs_over") else
                                                                  "An earth dam can wash out then, and its own water would come on top of this flood."), confidence=0.9, numbers={"has": r["over_top_ft"], "expected": 0.0}, places=[Place(r["dam"], r["river_mile"])],
                               evidence=[other.told(mine, key, run.project.dam.name)], about=key, run=r["scenario"]))
    for gone in (x for x in roads.not_found(run) if x["why"] not in (SAME, ASIDE)):
        for f in found:
            if f.id == "flood_stopped" and f.numbers.get("road") == 0.0 and not f.numbers.get("ground") and not f.about and abs(f.numbers["mile"] - gone["mile"]) <= AT_ROAD_MI:
                f.says += f" {gone['name']} stands there on record (mile {gone['mile']:g}), and it is not in the model as a dam: {gone['why']}."
                f.about = gone["key"]
    return found + out


def rained(run, d: Optional[Desk] = None) -> list[Finding]:
    """What the checks have to say about the HEC-HMS run."""
    from ..hec import hms_model

    theirs = by_hand.changed(hms_model.folder(run)) if hms_model.current(run)[0] is not None else None
    found = in_order(storm.look(run) + ([_theirs(theirs, "hms", hms_model.folder(run) / "openeap_inputs.json")] if theirs else []))
    if found:
        found = with_fixes(found, d or desk(run))
        _mind(run, found)
    return found


def entered(run, d: Optional[Desk] = None) -> list[Finding]:
    """Values on the variable lists that look like a slip. This needs no results: it can be asked before a program runs."""
    d = d or desk(run)
    found = [f for f in entries.look(d.sheets, d.datum, float(run.project.dam.height_ft or math.nan)) if not _by_answer(d, f)]
    if any(f.about for f in found) and "hms" in d.sheets:
        does = {e["key"]: storm.in_words(e) for e in storm.effects(run, d.sheets["hms"], {f.about for f in found})}
        for f in found:
            f.evidence += [does[f.about]] if f.about in does else []
    with_fixes([f for f in found if not f.fixes], d)
    _mind(run, found)
    return found


def _by_answer(d: Desk, f: Finding) -> bool:
    """The value was not typed. It is the way out that the user took when OpenEAP asked about something it found in a run."""
    last = next(((r, c) for r in reversed(d.log) if r.get("did") == "changed" for c in r.get("changes", ()) if c.get("key") == f.about), None)
    return last is not None and last[0].get("source") not in ("asked", "entry") and _close({"has": last[1].get("now")}, f.numbers)


def before_ras(run) -> str:
    """Why HEC-RAS should wait: the flood that HEC-HMS made cannot be right. "" when nothing stands in the way, or the user keeps it."""
    bad = [f for f in rained(run) if f.severity == "wrong" and not f.kept and f.id != "hms_changed_by_hand"]  # what somebody changed in HEC-HMS is not in the flood that OpenEAP takes
    if not bad:
        return ""
    look(run)
    return (f"HEC-HMS finished, but its flood cannot be right, so OpenEAP has not started HEC-RAS with it. {bad[0].title}: {bad[0].says}"
            + (f" What you can do: {bad[0].fixes[0].label}." if bad[0].fixes else ""))


def _by_openeap(f: Finding, d: Desk) -> bool:
    """A roughness that differs from the valley's average, though every value is the one that OpenEAP takes from the land cover: the flood just runs where the
    ground is rougher or smoother than the average."""
    return f.id in ("n_low", "n_high") and not any(v.changed for p, s in d.sheets.items() for v in s.vars if v.key in f.problem.keys.get(p, ()))


def merge(found: Iterable[Finding]) -> list[Finding]:
    """The same problem in several floods becomes one finding that names them."""
    out: dict[str, Finding] = {}
    for f in in_order(list(found)):
        g = out.get(f.id + f.about)
        if g is None:
            out[f.id + f.about] = f
            f.runs = [f.run] if f.run else []
        elif f.run and f.run not in g.runs:
            g.runs.append(f.run)
            g.evidence.append(f"{FLOODS.get(f.run, f.run)}: {f.says}")
        elif f.says != g.says and f.evidence and f.evidence[0].startswith("In the model with"):
            g.evidence.append(f"{f.evidence[0][:-1]}: {f.says}")
    return in_order(list(out.values()))


def stopped(run, e: HecError, program: str = "ras") -> list[Finding]:
    """Why HEC stopped, worst first, with the ways out. e.words holds everything the program said."""
    program = e.program or program
    found = [] if e.words else _finished_wrong(run, e)
    found = found or messages.explain(e.words or str(e), program, e.flood)
    if program == "ras" and found[0].id in UPSET:
        found += _led_to_it(run, e)
    found = with_fixes(found, desk(run))
    _write(run, {"state": "stopped", "program": program, "flood": e.flood, "error": str(e)}, found)
    return found


def _finished_wrong(run, e: HecError) -> list[Finding]:
    """HEC-RAS finished, and OpenEAP cannot use what it got, such as a dam that did not fail."""
    from .case import read_ras
    from .context import from_run

    if not e.results or not Path(e.results).is_file() or e.flood == "look":
        return []
    c = read_ras(Path(e.results), from_run(run, e.flood))
    if not c.finished:
        return []
    found = [f for f in checks.examine(c) if f.severity == "wrong"]
    for f in found[:1]:
        f.severity = "stops"
    return found


def _led_to_it(run, e: HecError) -> list[Finding]:
    from .case import read_ras
    from .context import from_run

    hdf = Path(e.results)
    if not hdf.is_file():
        return []
    try:
        return led_to_it(read_ras(hdf, from_run(run, e.flood) if e.flood in FLOODS and e.flood != "look" else {}))
    except (OSError, KeyError, ValueError, TypeError, HecError):
        return []


def led_to_it(c) -> list[Finding]:
    """What in the model may have upset a run that broke off: the checks that need only its settings, on whatever HEC-RAS wrote before."""
    got = [f for f in checks.examine(c) if f.id in LEADS_TO_TROUBLE]
    for f in got:
        f.severity, f.says = "check", f"This may have led to it: {f.says}"
    return got[:3]


# ------------------------------------------------------------------ kept on disk


def _finite(x: Any) -> Any:
    """The same data with nothing where a number is missing: JSON has no NaN."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    return [_finite(v) for v in x] if isinstance(x, list) else x


def _write(run, head: dict, found: list[Finding]) -> None:
    folder(run).mkdir(parents=True, exist_ok=True)
    d = {**head, "at": datetime.now().isoformat(timespec="seconds"), "findings": [f.as_dict() for f in found]}
    write_text(folder(run) / FOUND, json.dumps(_finite(plain(d)), indent=1, default=str))


def finding(d: dict) -> Finding:
    """A finding read back from doctor.json."""
    own = {f.name for f in fields(Finding)}
    d = {k: v for k, v in d.items() if k in own}
    d["places"] = [Place(**p) for p in d.get("places") or []]
    d["fixes"] = [Fix(**x) for x in d.get("fixes") or []]
    q = d.get("question")
    d["question"] = Question(**{**q, "options": [Option(**o) for o in q["options"]]}) if q else None
    return Finding(**d)


def state(run) -> dict:
    """What the last look found: {state: looked | stopped | none, findings: [Finding, ...], ...}. A look at results that have changed since is made again."""
    from ..hec import ras_model

    f = folder(run) / FOUND
    d = read_kept(f, {"state": "none", "findings": []})
    if d["state"] != "stopped":
        now = _today(run)
        if not any(now.values()):
            return {"state": "none", "findings": []}  # nothing has run, or the inputs changed since: the old results say nothing about them
        if d["state"] == "none" or d.get("of") != now:
            look(run)
            d = json.loads(f.read_text(encoding="utf-8"))
    d["findings"] = [finding(x) for x in d["findings"]]
    if d["state"] == "looked":
        _mind(run, d["findings"])
        d["ras_old"] = not d.get("runs") and bool(ras_model.current(run)[1])  # HEC-RAS did finish, for other inputs
    return d


# ------------------------------------------------------------------ the user's word


def name_of(f: Finding) -> str:
    """A finding's name in the gate report, on the pages and in the terminal: its kind, and what it is about. Two can be of one kind, such as two typed values that look wrong, or two dams that the flood overtops."""
    about = f.about.split()
    return f.id + (f".{about[0]}" if about else "") + (f"+{len(about) - 1}" if len(about) > 1 else "")


def key_of(f: Finding) -> str:
    return f"{f.problem.of}.{f.id}" + (f".{f.about}" if f.about else "")


def _mind(run, found: list[Finding]) -> None:
    """What the user decided to keep stays decided, as long as the number it was about has not moved."""
    for f in found:
        k = run.project.decisions.get(key_of(f))
        f.kept = k.reason if k is not None and _close(k.numbers, f.numbers) else ""


def _close(a: dict, b: dict) -> bool:
    x, y = a.get("has"), b.get("has")
    if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
        return True
    return abs(x - y) <= SAME * max(abs(x), abs(y), 1e-9)


def keep(project: Path, run, f: Finding, reason: str, who: str = "user") -> None:
    """The user knows better: the finding stays on record with the reason, and is not asked again."""
    from ..guide import Draft

    reason = reason.strip()
    if len(reason) < 3:
        raise ValueError("Say in a few words why it is right as it is. The report carries that reason.")
    d = Draft.load(Path(project))
    entry = {"reason": reason, "on": date.today().isoformat(), "about": f.says, "numbers": {k: v for k, v in f.numbers.items() if isinstance(v, (int, float)) and math.isfinite(v)}}
    d.data.setdefault("decisions", {})[key_of(f)] = entry
    d.save()
    _log(run, {"who": who, "did": "kept", **_about(f), "why": reason})


def change(project: Path, run, f: Finding, changes: dict, who: str = "user", why: str = "") -> list[str]:
    """Set what a way out sets. Returns what changed, in words. The programs are not run here."""
    from ..guide import Draft

    before, said, rows = _set(project, run, changes)
    d = Draft.load(Path(project))
    if (d.data.get("decisions") or {}).pop(key_of(f), None) is not None:
        d.save()
    if rows:
        _log(run, {"who": who, "did": "changed", **_about(f), "changes": rows, "why": why, "before": before})
    return said


def asked(project: Path, run, program: str, key: str, to: Any, words: str) -> list[str]:
    """Set one variable because the user told the helper to. It stands in the same log as every other change, with the user's words."""
    before, said, rows = _set(project, run, {program: {key: to}})
    if rows:
        _log(run, {"who": "user", "did": "changed", "problem": "asked", "title": f"{rows[0]['label']}, changed at your word", "says": f'You wrote: "{words.strip()[:300]}"', "flood": "", "source": "asked",
                   "numbers": {}, "changes": rows, "why": "", "before": before})
    return said


def _set(project: Path, run, changes: dict) -> tuple[dict, list[str], list[dict]]:
    """(the answers before, what changed in words, the same for the log)"""
    from ..hec import session
    from ..hec.settings import bare, coerce

    before, said, rows = numbers(run), [], []
    for program, c in changes.items():
        if program not in PROGRAMS or not c:
            continue
        s = session.sheet(run, program)
        old = {k: session.find(s, k) for k in c if k not in s.astray}
        rows += [{"program": program, "key": k, "label": k, "from": str(s.own(k)), "to": "taken out of the project file, where nothing used it", "units": ""} for k in c if k in s.astray]
        for k, v in old.items():
            now = v.suggested if c[k] is None else coerce(v, c[k])
            left = bool(v.zero) and now == 0
            rows.append({"program": program, "key": v.key, "label": v.label, "from": bare(v, v.value), "to": bare(v, now) if left or c[k] is None else str(c[k]), "units": "" if left else v.units, "was": v.value, "now": now})
        said += session.edit(project, run, program, c)
    return before, said, rows


def write_again(run, f: Finding, who: str = "user") -> None:
    """Forget that the model on disk is current, so that the next run writes it anew: for a model that was changed outside OpenEAP."""
    from ..hec import hms_model, ras_model

    before, of = numbers(run), "hms" if f.problem.of == "hms" else "ras"
    (hms_model.folder(run) / "results.json" if of == "hms" else ras_model.folder(run) / "openeap_run.json").unlink(missing_ok=True)
    _log(run, {"who": who, "did": "changed", **_about(f), "changes": [{"program": of, "label": f"The {PROGRAMS[of]} model", "from": "as it was", "to": "written again by OpenEAP"}], "why": "", "before": before})


def take(run, f: Finding, who: str = "user") -> list[str]:
    """The run of a model that somebody changed in HEC-RAS becomes the one that the EAP takes."""
    from ..hec import ras_taken

    before = numbers(run)
    said = f"as somebody changed it in HEC-RAS. {ras_taken.named(ras_taken.take(run, who=who))}"
    _log(run, {"who": who, "did": "changed", **_about(f), "changes": [{"program": "ras", "label": "The HEC-RAS model", "from": "as OpenEAP wrote it", "to": said, "units": ""}], "why": "", "before": before})
    look(run)
    ran(run)
    return [f"The EAP now has the floods of the model {said}"]


def _about(f: Finding) -> dict:
    return {"problem": f.id, "title": f.title, "says": f.says, "flood": f.run, "source": f.source, "numbers": {k: v for k, v in f.numbers.items() if isinstance(v, (int, float)) and math.isfinite(v)}}


# ------------------------------------------------------------------ before and after


def numbers(run) -> dict:
    """The answers an emergency action plan rests on, of the runs on disk whether or not the inputs have changed since: for each flood the peak at the dam, and
    the peak flow, level and arrival at a few places down the river."""
    from ..hec import ras_model

    out: dict[str, Any] = {}
    f = ras_model.results(run) / "profiles.csv"
    if not f.exists():
        return out
    rows = read_rows(f)
    for sid in dict.fromkeys(r["scenario"] for r in rows):
        rs = sorted((r for r in rows if r["scenario"] == sid), key=lambda r: float(r["river_mile"]))
        at = [rs[round(i * (len(rs) - 1) / 4)] for i in range(5)] if len(rs) > 5 else rs
        num = lambda x: float(x) if x not in ("", None) else None  # noqa: E731
        out[sid] = [{"mile": float(r["river_mile"]), "peak_cfs": num(r["peak_flow_cfs"]), "level_ft": num(r["peak_wse_ft"]), "arrival_hr": num(r.get("arrival_hr"))} for r in at]
    return out


def compare(a: dict, b: dict) -> list[dict]:
    """The two sets of numbers side by side: one row for each flood and place that both have."""
    out = []
    for sid, rows in (b or {}).items():
        was = {round(r["mile"], 2): r for r in (a or {}).get(sid) or []}
        for r in rows:
            o = was.get(round(r["mile"], 2))
            if o:
                out.append({"flood": FLOODS.get(sid, sid), "river_mile": r["mile"], "peak_before_cfs": o["peak_cfs"], "peak_after_cfs": r["peak_cfs"], "level_before_ft": o["level_ft"],
                            "level_after_ft": r["level_ft"], "arrival_before_hr": o["arrival_hr"], "arrival_after_hr": r["arrival_hr"]})
    return out


def in_words(rows: list[dict]) -> str:
    """What a change did, in one or two sentences."""
    if not rows:
        return "There is nothing to compare yet."
    said = []
    for flood in dict.fromkeys(r["flood"] for r in rows):
        rs = [r for r in rows if r["flood"] == flood]
        top = rs[0]
        a, b = top["peak_before_cfs"], top["peak_after_cfs"]
        move = "stays at" if a and abs(b - a) <= 0.01 * a else ("rises" if b > a else "falls") + f" from {a:,.0f} to" if a else "is"
        level = max(rs, key=lambda r: abs((r["level_after_ft"] or 0) - (r["level_before_ft"] or 0)))
        dz = (level["level_after_ft"] or 0) - (level["level_before_ft"] or 0)
        s = f"{flood}: the peak at the dam {move} {b:,.0f} cfs"
        s += f", the water changes most at mile {level['river_mile']:g}, by {dz:+.1f} ft" if abs(dz) >= 0.05 else ", the water levels stay the same"
        t = [(r, r["arrival_after_hr"] - r["arrival_before_hr"]) for r in rs if r["arrival_after_hr"] is not None and r["arrival_before_hr"] is not None]
        if t:
            r, dt = max(t, key=lambda x: abs(x[1]))
            if abs(dt) >= 1 / 60:
                s += f", and at mile {r['river_mile']:g} the flood comes {checks.hrs(abs(dt))} {'later' if dt > 0 else 'sooner'}"
        said.append(s + ".")
    return " ".join(said)


def what_it_did(entry: dict) -> str:
    """What a change in the log did to the flood, in words, or nothing where there is no run before and after it."""
    table = compare(entry.get("before") or {}, entry.get("after") or {})
    newer = table and entry.get("built_after") is not None and entry.get("built") != entry["built_after"]
    return (in_words(table) if table else "") + (" Part of this can come from OpenEAP itself: a newer version, which builds the HEC-RAS model better, made the second run." if newer else "")


# ------------------------------------------------------------------ in the gate report

ELSEWHERE = {"volume_error": "hydraulics.volume_error", "volume_account": "hydraulics.volume_error", "not_converged": "hydraulics.ws_error",
             "river_too_short": "hydraulics.model_end"}  # the gate has its own line on these


def gates(rep, run) -> None:
    """The findings on the runs OpenEAP made, as lines of the gate of the hydrology or the hydraulics stage. What is wrong closes the gate until it is changed, or kept for a
    reason and signed."""
    from ..gates import Status

    if rep.stage == "hydrology":
        n = _lines(rep, rained(run))
        if not n:
            rep.add("expert.storm", "hydrology", Status.PASS, "OpenEAP looked the HEC-HMS run over for mistakes that HEC-HMS does not report, and nothing is open. That finds the mistakes it knows, and does not validate the flood.")
        return
    d = state(run)
    if d["state"] != "looked" or not (d.get("runs") or any(f.id == "results_gone" for f in d["findings"])):
        return
    twice = d.get("twice") or []
    if twice:
        less = [1 - x["hec_ras_cfs"] / x["alone_cfs"] for x in twice]
        said = "; ".join(f"{FLOODS.get(x['flood'], x['flood']).lower()} {x['alone_cfs']:,} cfs, HEC-RAS {x['hec_ras_cfs']:,} ({'about the same' if abs(y) < 0.005 else f'{100 * abs(y):.0f}% ' + ('less' if y > 0 else 'more')})"
                         for x, y in zip(twice, less))
        rep.add("hydraulics.peak_twice", "hydraulics", Status.PASS if max(map(abs, less)) <= 0.1 else Status.INFO, "The peak flow at the dam, worked out a second time without HEC-RAS from the reservoir's storage, "
                f"the breach and the weir equation, with nothing holding the water back: {said}." + (" Where HEC-RAS has less, the water below the dam holds the flow through the breach back." if max(less) > 0.03 else ""),
                "", f"{100 * max(less, key=abs):.0f}%", "within 10%")
    if not _lines(rep, [f for f in d["findings"] if f.problem.of != "hms" or f.source == "entry"]) and d["runs"]:
        rep.add("expert.checks", "hydraulics", Status.PASS, f"OpenEAP looked over {d['runs']} finished runs with {d.get('checks', 0)} checks for mistakes that HEC-RAS does not report, and nothing is open. "
                "That finds the mistakes it knows, and does not validate the floods.")


def _lines(rep, found: list[Finding]) -> int:
    """One line for each finding. Returns how many are open."""
    from ..gates import Status

    there = {c.id for c in rep.checks if c.status != Status.PASS}
    n = 0
    for f in found:
        if not f.kept and f.severity != "wrong" and (ELSEWHERE.get(f.id) in there or f.id == "dam_overtopped" and any(x.startswith("hydraulics.cascade.") for x in there)):  # each dam has its line
            continue
        status = Status.INFO if f.severity == "note" else (Status.SIGNOFF if f.severity == "wrong" else Status.INFO) if f.kept else Status.FAIL if f.severity == "wrong" else Status.WARN
        n += status in (Status.FAIL, Status.WARN)
        way = next((x for x in f.fixes if x.changes), f.fixes[0] if f.fixes else None)
        says = f"{f.title}{' (' + ', '.join(FLOODS.get(x, x).lower() for x in f.runs) + ')' if f.runs else ''}: {f.says}"
        if f.source == "model" and f.evidence:  # what the trained part looks at stands only there
            says += f" {f.evidence[0]}"
        says += f" Kept as it is, because: {f.kept}" if f.kept else f" What you can do: {way.label if way.changes else way.by_hand}" if way and f.severity != "note" else ""
        has, want = f.numbers.get("has"), f.numbers.get("expected")
        page = f.problem.pages()[:1]
        rep.add(f"expert.{name_of(f)}", rep.stage, status, says, page[0][0] if page else "", _short(has), f"about {_short(want)}" if _short(want) != "" else "")
    return n


def _short(x: Any) -> Any:
    return float(f"{x:.4g}") if isinstance(x, (int, float)) and math.isfinite(x) else ""


# ------------------------------------------------------------------ the log


def log(run) -> list[dict]:
    f = folder(run) / LOG
    return read_kept(f, [])


def _save_log(run, rows: list[dict]) -> None:
    folder(run).mkdir(parents=True, exist_ok=True)
    write_text(folder(run) / LOG, json.dumps(_finite(plain(rows)), indent=1, default=str))
    write_text(folder(run) / LOG_TEXT, as_text(rows))


def _log(run, entry: dict) -> None:
    from ..hec import ras_model

    if "before" in entry:
        entry["built"] = ras_model.built(run)
    _save_log(run, [*log(run), {"at": datetime.now().isoformat(timespec="seconds"), **entry}])


def ran(run) -> None:
    """A run has finished: the changes made since the last one get their "after"."""
    from ..hec import ras_model

    rows, now = log(run), numbers(run)
    if now and any(r["did"] == "changed" and "after" not in r for r in rows):
        for r in rows:
            if r["did"] == "changed" and "after" not in r:
                r["after"], r["built_after"] = now, ras_model.built(run)
        _save_log(run, rows)


def _from_to(c: dict) -> str:
    return f"{c['label']}: from {c['from']} to {c['to']}{' ' + c['units'] if c.get('units') and c['units'] not in str(c['to']) else ''}"


def blocks(run) -> list[tuple]:
    """The log for the plan's appendix: every change after a run with what it did to the flood, and every question that was answered with a reason instead."""
    body = []
    for r in log(run):
        if r["did"] == "kept":
            did, then = "Kept as it is", f"Reason given: {r['why']}"
        else:
            did, then = "; ".join(_from_to(c) for c in r.get("changes") or []), what_it_did(r) or "No run before and after it to compare."
        body.append([r["at"].replace("T", " ")[:16], "Asked for by the user" if r.get("source") == "asked" else r["title"], did, then, "OpenEAP" if r["who"] == "OpenEAP" else "the user"])
    if not body:
        return []
    return [("p", "OpenEAP checks every finished HEC-HMS and HEC-RAS run. What was changed after a run or kept with a reason, and what that did to the flood. OpenEAP changes by itself only how HEC-RAS computes, "
                  "never what goes into the model. All numbers before and after are in hec/doctor_log.md."),
            ("table", ["When", "What was found", "What was done", "What that did", "By"], body)]


def as_text(rows: list[dict]) -> str:
    """The log to read."""
    out = ["# What the troubleshooter found, and what was done about it", ""]
    for r in rows:
        who = "OpenEAP by itself (it only changes how HEC-RAS computes)" if r["who"] == "OpenEAP" else "the user"
        out += [f"## {r['at'].replace('T', ' ')[:16]}  {r['title']}", "", r["says"], ""]
        if r["did"] == "kept":
            out += [f"Kept as it is. Reason given: {r['why']}", ""]
            continue
        out += [f"Changed by {who}:", ""] + [f"- {_from_to(c)}" for c in r.get("changes") or []] + [""]
        if r.get("why"):
            out += [r["why"], ""]
        if r.get("after"):
            table = compare(r.get("before") or {}, r["after"])
            if table:
                out += [what_it_did(r), "", "| Flood | River mile | Peak before, cfs | Peak after, cfs | Level before, ft | Level after, ft | Arrival before, hr | Arrival after, hr |", "|---|---|---|---|---|---|---|---|"]
                show = lambda x, d: "" if x is None else f"{x:,.{d}f}"  # noqa: E731
                out += [f"| {t['flood']} | {t['river_mile']:g} | {show(t['peak_before_cfs'], 0)} | {show(t['peak_after_cfs'], 0)} | {show(t['level_before_ft'], 1)} | {show(t['level_after_ft'], 1)} | "
                        f"{show(t['arrival_before_hr'], 2)} | {show(t['arrival_after_hr'], 2)} |" for t in table] + [""]
    return "\n".join(out)


# ------------------------------------------------------------------ in the run


def by_itself(found: list[Finding], tried: int) -> Optional[Fix]:
    """The change OpenEAP may try without asking: only after HEC-RAS lost the solution, only how it computes, and only a few times."""
    if tried >= TRIES or not found or found[0].id != "ras_unstable":
        return None
    return next((x for x in found[0].fixes if x.kind == "numerics" and x.changes and set(x.changes) == {"ras"}), None)


def said(found: list[Finding], e: HecError) -> str:
    """What the user reads first when a run has stopped: the cause in plain words, what to do about it, and what else may lie behind it."""
    if not found or found[0].id.endswith("_unknown"):
        return str(e)
    f = found[0]
    out = [f"{PROGRAMS.get(e.program, 'HEC-RAS')} stopped{' in the ' + FLOODS[f.run].lower() if f.run in FLOODS else ''}. {f.title}: {f.says}"]
    if f.fixes:
        x = f.fixes[0]
        out.append(f"What you can do: {x.label}{'' if x.label.endswith('.') else '.'}")
    out += [g.says for g in found[1:2]]
    return " ".join(out)
