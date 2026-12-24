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
from dataclasses import fields
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Optional

from ..hec.hms_model import HecError
from ..plain import plain, read_rows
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
                    "storage_units", "storage_capped", "crest_low", "lengths_wrong", "inflow_units", "pool_high", "breach_shallow"}
CHECKS = len([p for p in problems().values() if p.of in ("ras", "hms") and not p.loud])
AT_ROAD_MI = 0.15  # a road stands this close to the place that a check names
TRIES = 2  # times OpenEAP changes how HEC-RAS computes by itself after a run went unstable


def folder(run) -> Path:
    return Path(run.outdir) / "hec"


# ------------------------------------------------------------------ what is there to look at


def desk(run) -> Desk:
    """The variable lists of the project, as far as they can be made."""
    from ..hec import ras_settings, settings

    sheets = {}
    for program, make in (("hms", settings.hms), ("ras", ras_settings.ras)):
        try:
            sheets[program] = make(run)
        except (HecError, KeyError, ValueError, TypeError, AttributeError):
            continue
    d = Desk(sheets)
    off = d.number("datum_offset_ft")
    return Desk(sheets, off if off == off else float(run.project.datum_offset_ft or 0.0), log=log(run))


def cases(run, project: str) -> dict:
    """The finished plans of a HEC-RAS project, measured, each with what is known about the dam."""
    from ..hec import ras_model
    from .case import read_ras
    from .context import from_run

    out, prj = {}, Path(project)
    for i, sid in enumerate(ras_model.wanted(run), 1):
        hdf = prj.with_suffix(f".p{i:02d}.hdf")
        if hdf.exists():
            c = read_ras(hdf)
            c.known = from_run(run, sid)
            out[sid] = c
    return out


def look(run) -> list[Finding]:
    """Everything the checks have to say about the runs as they stand, worst first. [] with nothing found, and nothing to look at is not nothing found: see state()."""
    from ..hec import ras_model

    found: list[Finding] = []
    meta, _ = ras_model.current(run)
    n, twice = 0, []
    if meta is not None:
        for way, project in (meta.get("models") or {"": meta["project"]}).items():  # with the roads run both ways there are two
            cs = cases(run, project)
            got = [f for c in cs.values() for f in seen(c)] + checks.compare(cs)
            twice = twice or [x for sid, c in cs.items() for x in [again(sid, c)] if x]
            if way == "open":
                for f in got:
                    f.evidence.insert(0, "In the model with the roads open.")
            found += got + ([] if n or not cs else versions.examine(max(cs.values(), key=lambda c: len(c.plan.get("has") or []))))  # once: every run is of the same version
            n += len(cs)
        found = _at_roads(run, found)
    d = desk(run)
    found = in_order(with_fixes([f for f in merge(found) if not _by_openeap(f, d)], d) + rained(run, d) + entered(run, d))
    _mind(run, found)
    _write(run, {"state": "looked", "of": _today(run), "runs": n, "checks": CHECKS, "twice": twice}, found)
    return found


def again(sid: str, c) -> Optional[dict]:
    """The peak at the dam a second time, without HEC-RAS: from the reservoir's storage, the breach and the weir equation."""
    x = Look(c)
    coef = num((c.dam.get("set") or {}).get("weir_coef"))
    cfs, hours = alone(x, coef if coef > 0 else 2.6)
    return {"flood": sid, "hec_ras_cfs": round(x.peak), "alone_cfs": round(cfs), "alone_hr": round(hours, 3)} if math.isfinite(cfs) and x.peak > 0 else None


def seen(c) -> list[Finding]:
    """One finished run through the checks, and past the trained part."""
    z = signs(c)
    return in_order(trained.join(c.kind, z, checks.examine(c, z), (c.known or {}).get("flood", "")))


def _today(run) -> dict[str, Optional[str]]:
    """What the results on disk belong to, by program; None without results of today's inputs."""
    from ..hec import hms_model, ras_model

    hms, meta = hms_model.current(run)[0], ras_model.current(run)[0]
    return {"hms": hms.meta.get("fingerprint") if hms is not None else None, "ras": (meta or {}).get("fingerprint")}


def held(run, stopped: Iterable[tuple[Finding, str]] = ()) -> list[Finding]:
    """The blocked roads that hold the flood back, where the answer to what is under them changes the maps. stopped: what the checks said about roads that let next to nothing past, each with the road's name."""
    from ..hec import ras_model, road_report

    rows = road_report.holds(road_report.read(ras_model.results(run)))
    if not rows:
        return []
    most, road = max(stopped, key=lambda x: x[0].numbers["expected"] - x[0].numbers["has"], default=(None, ""))
    past = "" if most is None else (f"In the {road_report.FLOODS.get(most.run, most.run)} {checks.cfs(most.numbers['expected'])} come to {road} and only {checks.cfs(most.numbers['has'])} "
                                    "get past, so the maps show little flood below it. ")
    them = "it" if len(rows) == 1 else "them"
    beside = lambda d: "level with the road" if abs(d) < 0.05 else f"{abs(d):,.1f} ft {'over' if d > 0 else 'under'} the road"  # noqa: E731
    says = "; ".join(f"{r['road']} (mile {r['river_mile']:g}) holds the water {r['head_ft']:.0f} ft higher above it than below in the {road_report.FLOODS.get(r['scenario'], r['scenario'])}" for r in rows[:4])
    return [Finding("road_holds", "check", past + says + (f"; and {len(rows) - 4} more" if len(rows) > 4 else "") + f". The model has {them} blocked; if debris does not close {them}, more water goes down the valley, sooner.",
                    evidence=[f"{r['road']}: {r['peak_flow_cfs']:,.0f} cfs at most. Upstream the water stands {beside(r['level_above_ft'] - r['road_ft'])}, downstream {beside(r['level_below_ft'] - r['road_ft'])}"
                              for r in rows], places=[Place(r["road"], r["river_mile"]) for r in rows], confidence=0.9, run=rows[0]["scenario"], numbers={"has": rows[0]["head_ft"], "expected": 0.0},
                    about=" ".join(dict.fromkeys(r["key"] for r in rows)))]


def _road(f: Finding, rows: list[dict]) -> Optional[dict]:
    """The road that stands where a finding names a place. A flood that a road turns aside can leave its pond some way from the crossing: then the road along that pond that holds the water back most."""
    from ..hec import road_report

    mile, pond = f.numbers["mile"], f.numbers.get("pond", f.numbers["mile"])
    r = min(rows, key=lambda r: abs(r["river_mile"] - mile), default=None)
    if r is not None and abs(r["river_mile"] - mile) <= AT_ROAD_MI:
        return r
    head = lambda r: math.nan if None in (r["level_above_ft"], r["level_below_ft"]) else r["level_above_ft"] - r["level_below_ft"]  # noqa: E731
    return max((r for r in rows if r["scenario"] == f.run and pond <= r["river_mile"] <= mile and head(r) >= road_report.HOLDS_FT), key=head, default=None)


def _at_roads(run, found: list[Finding]) -> list[Finding]:
    """A road that stops the flood is asked about once, by its name and with the other roads that hold water back. One that was also run open is not: the maps hold the worse of the two."""
    from ..hec import ras_model, road_report

    rows = road_report.read(ras_model.results(run))
    two, closed = road_report.both(rows), {(r["road"], r["river_mile"]) for r in road_report.holds(rows)}
    where = {id(f): (r["road"], r["river_mile"]) for f in found if f.id == "flood_stopped" for r in [_road(f, rows)] if r is not None}
    return [f for f in found if where.get(id(f)) not in two | closed] + held(run, [(f, where[id(f)][0]) for f in found if where.get(id(f)) in closed])


def rained(run, d: Optional[Desk] = None) -> list[Finding]:
    """What the checks have to say about the HEC-HMS run."""
    found = in_order(storm.look(run))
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
    _mind(run, found)
    return found


def _by_answer(d: Desk, f: Finding) -> bool:
    """The value was not typed. It is the way out that the user took when OpenEAP asked about something it found in a run."""
    last = next(((r, c) for r in reversed(d.log) if r.get("did") == "changed" for c in r.get("changes", ()) if c.get("key") == f.about), None)
    return last is not None and last[0].get("source") not in ("asked", "entry") and _close({"has": last[1].get("now")}, f.numbers)


def before_ras(run) -> str:
    """Why HEC-RAS should wait: the flood that HEC-HMS made cannot be right. "" when nothing stands in the way, or the user keeps it."""
    bad = [f for f in rained(run) if f.severity == "wrong" and not f.kept]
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
    if program == "ras" and found[0].id in ("ras_unstable", "ras_stuck", "ras_too_long", "ras_unknown"):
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
    c = read_ras(Path(e.results))
    if not c.finished:
        return []
    c.known = from_run(run, e.flood)
    found = [f for f in checks.examine(c) if f.severity == "wrong"]
    for f in found[:1]:
        f.severity = "stops"
    return found


def _led_to_it(run, e: HecError) -> list[Finding]:
    """What in the model may have upset the run: the checks that need only its settings, on whatever HEC-RAS wrote before it stopped."""
    from .case import read_ras
    from .context import from_run

    hdf = Path(e.results)
    if not hdf.is_file():
        return []
    try:
        c = read_ras(hdf)
        c.known = from_run(run, e.flood) if e.flood in FLOODS and e.flood != "look" else {}
        got = [f for f in checks.examine(c) if f.id in LEADS_TO_TROUBLE]
    except (OSError, KeyError, ValueError, TypeError, HecError):
        return []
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
    (folder(run) / FOUND).write_text(json.dumps(_finite(plain(d)), indent=1, default=str), encoding="utf-8")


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
    f = folder(run) / FOUND
    d = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"state": "none", "findings": []}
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
    return d


# ------------------------------------------------------------------ the user's word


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
    from ..hec.settings import coerce

    before, said, rows = numbers(run), [], []
    for program, c in changes.items():
        if program not in PROGRAMS or not c:
            continue
        s = session.sheet(run, program)
        old = {k: session.find(s, k) for k in c}
        rows += [{"program": program, "key": v.key, "label": v.label, "from": v.shown, "to": v.shown_suggestion if c[k] is None else str(c[k]), "units": v.units,
                  "was": v.value, "now": v.suggested if c[k] is None else coerce(v, c[k])} for k, v in old.items()]
        said += session.edit(project, run, program, c)
    return before, said, rows


def write_again(run, f: Finding, who: str = "user") -> None:
    """Forget that the model on disk is current, so that the next run writes it anew: for a model that was changed outside OpenEAP."""
    from ..hec import ras_model

    before = numbers(run)
    (ras_model.folder(run) / "openeap_run.json").unlink(missing_ok=True)
    _log(run, {"who": who, "did": "changed", **_about(f), "changes": [{"program": "ras", "label": "The HEC-RAS model", "from": "as it was", "to": "written again by OpenEAP"}], "why": "", "before": before})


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
                s += f", and the flood reaches mile {r['river_mile']:g} {abs(dt) * 60:.0f} minutes {'later' if dt > 0 else 'sooner'}"
        said.append(s + ".")
    return " ".join(said)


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
            rep.add("expert.storm", "hydrology", Status.PASS, "OpenEAP looked the HEC-HMS run over for mistakes that HEC-HMS does not report, and nothing is open.")
        return
    d = state(run)
    if d["state"] != "looked" or not d.get("runs"):
        return
    twice = d.get("twice") or []
    if twice:
        less = [1 - x["hec_ras_cfs"] / x["alone_cfs"] for x in twice]
        said = "; ".join(f"{FLOODS.get(x['flood'], x['flood']).lower()} {x['alone_cfs']:,} cfs, HEC-RAS {x['hec_ras_cfs']:,} ({'about the same' if abs(y) < 0.005 else f'{100 * abs(y):.0f}% ' + ('less' if y > 0 else 'more')})"
                         for x, y in zip(twice, less))
        rep.add("hydraulics.peak_twice", "hydraulics", Status.PASS if max(map(abs, less)) <= 0.1 else Status.INFO, "The peak flow at the dam, worked out a second time without HEC-RAS from the reservoir's storage, "
                f"the breach and the weir equation, with nothing holding the water back: {said}." + (" Where HEC-RAS has less, the water below the dam holds the flow through the breach back." if max(less) > 0.03 else ""),
                "", f"{100 * max(less, key=abs):.0f}%", "within 10%")
    if not _lines(rep, [f for f in d["findings"] if f.problem.of != "hms" or f.source == "entry"]):
        rep.add("expert.checks", "hydraulics", Status.PASS, f"OpenEAP looked over {d['runs']} finished runs with {d.get('checks', 0)} checks for mistakes that HEC-RAS does not report, and nothing is open.")


def _lines(rep, found: list[Finding]) -> int:
    """One line for each finding. Returns how many are open."""
    from ..gates import Status

    there = {c.id for c in rep.checks if c.status != Status.PASS}
    n = 0
    for f in found:
        if ELSEWHERE.get(f.id) in there and not f.kept:
            continue
        status = Status.INFO if f.severity == "note" else (Status.SIGNOFF if f.severity == "wrong" else Status.INFO) if f.kept else Status.FAIL if f.severity == "wrong" else Status.WARN
        n += status in (Status.FAIL, Status.WARN)
        way = next((x for x in f.fixes if x.changes), f.fixes[0] if f.fixes else None)
        says = f"{f.title}{' (' + ', '.join(FLOODS.get(x, x).lower() for x in f.runs) + ')' if f.runs else ''}: {f.says}"
        says += f" Kept as it is, because: {f.kept}" if f.kept else f" What you can do: {way.label if way.changes else way.by_hand}" if way and f.severity != "note" else ""
        has, want = f.numbers.get("has"), f.numbers.get("expected")
        page = f.problem.pages()[:1]
        rep.add(f"expert.{f.id}", rep.stage, status, says, page[0][0] if page else "", _short(has), f"about {_short(want)}" if _short(want) != "" else "")
    return n


def _short(x: Any) -> Any:
    return float(f"{x:.4g}") if isinstance(x, (int, float)) and math.isfinite(x) else ""


# ------------------------------------------------------------------ the log


def log(run) -> list[dict]:
    f = folder(run) / LOG
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else []


def _save_log(run, rows: list[dict]) -> None:
    folder(run).mkdir(parents=True, exist_ok=True)
    (folder(run) / LOG).write_text(json.dumps(_finite(plain(rows)), indent=1, default=str), encoding="utf-8")
    (folder(run) / LOG_TEXT).write_text(as_text(rows), encoding="utf-8")


def _log(run, entry: dict) -> None:
    _save_log(run, [*log(run), {"at": datetime.now().isoformat(timespec="seconds"), **entry}])


def ran(run) -> None:
    """A run has finished: the changes made since the last one get their "after"."""
    rows, now = log(run), numbers(run)
    if now and any(r["did"] == "changed" and "after" not in r for r in rows):
        for r in rows:
            if r["did"] == "changed" and "after" not in r:
                r["after"] = now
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
            table = compare(r.get("before") or {}, r.get("after") or {})
            did = "; ".join(_from_to(c) for c in r.get("changes") or [])
            then = in_words(table) if table else "No run before and after it to compare."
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
                out += [in_words(table), "", "| Flood | River mile | Peak before, cfs | Peak after, cfs | Level before, ft | Level after, ft | Arrival before, hr | Arrival after, hr |", "|---|---|---|---|---|---|---|---|"]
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
