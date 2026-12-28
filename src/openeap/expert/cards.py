"""One finding as the user reads it, the same on the web page, in the terminal and for the AI helper: what is wrong and where, what it means, how to see it in
HEC's own program, HEC's page about it, and the ways out to choose from."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from . import doctor
from .finding import SEVERITIES, Finding, Option
from .fixes import KEEP

MARK = {"stops": "⛔", "wrong": "🔴", "check": "🟠", "note": "🔵"}


def card(f: Finding) -> dict[str, Any]:
    """Everything there is to show about a finding, as plain texts and lists."""
    p = f.problem
    floods = [doctor.FLOODS.get(x, x) for x in (f.runs or ([f.run] if f.run else []))]
    return {"id": f.id, "name": doctor.name_of(f), "mark": MARK[f.severity], "severity": f.severity, "badge": SEVERITIES[f.severity], "title": f.title, "floods": floods, "says": f.says,
            "evidence": list(f.evidence), "where": [x.says for x in f.places], "means": p.means, "causes": list(p.causes), "look": p.look,
            "pages": p.pages(), "sure": f.confidence, "kept": f.kept, "by_hand": [x.by_hand for x in f.fixes if x.by_hand and not x.changes],
            "question": f.question.text if f.question else "", "options": options(f), "recommended": f.question.recommended if f.question else 0}


def options(f: Finding) -> list[Option]:
    """What the user can answer, in the order shown. Without a change that OpenEAP can make, all there is to say is that it is right."""
    if f.question:
        return f.question.options
    return [] if f.severity in ("note", "stops") else [Option(KEEP, "Say why, and the report carries your reason. Or change the model by hand and run it again.", {})]


def open_ones(found: list[Finding]) -> list[Finding]:
    """Those that wait for the user."""
    return [f for f in found if f.severity != "note" and not f.kept]


def to_mile(option: Option) -> Optional[float]:
    """Down to which river mile the run goes after this answer, where OpenEAP has to look further down the river first: for session.start and session.run_programs."""
    return option.changes.get("run", {}).get("to_mile")


def answer(project: Path, run, f: Finding, option: Option, reason: str = "", who: str = "user") -> tuple[list[str], str]:
    """Do what the user picked. Returns what was done in words, and what has to run now: "", "ras" or "all"."""
    if to_mile(option):  # the run does it, and writes it down
        return [f"{option.label}."], "ras"
    if not option.changes:
        doctor.keep(project, run, f, reason, who)
        return [f"Kept as it is: {reason.strip()}"], ""
    if option.changes.get("run", {}).get("take"):
        return doctor.take(run, f, who), ""
    if option.changes.get("run", {}).get("write"):
        doctor.write_again(run, f, who)
    said = doctor.change(project, run, f, option.changes, who, option.means) or [option.label]
    return said, "all" if option.changes.get("hms") or f.problem.of == "hms" else "ras"


def headline(d: dict) -> str:
    """The state of the runs in one sentence, from doctor.state()."""
    found = d["findings"]
    if d["state"] == "none":
        return "There are no finished runs to look at yet. Run HEC-HMS and HEC-RAS first: on the page HEC models, or with `openeap models`."
    if d["state"] == "stopped":
        return f"{doctor.PROGRAMS.get(d.get('program', 'ras'), 'HEC-RAS')} stopped before the end. This is what OpenEAP makes of its message."
    n, kept = len(open_ones(found)), sum(bool(f.kept) for f in found)
    if d.get("runs"):
        said = f"The runs finished, and OpenEAP looked them over ({d.get('checks', 0)} checks on {d['runs']} runs). "
    elif any(f.id == "results_gone" for f in found):
        said = "HEC-RAS finished, but OpenEAP could not look its runs over. "
    else:
        said = f"HEC-HMS finished, and OpenEAP looked its run over. {'The last run of HEC-RAS is out of date.' if d.get('ras_old') else 'HEC-RAS has no finished run yet.'} "
    said += "It found none of the mistakes that it knows, which does not validate the flood." if not n else f"{n} thing{'s' if n > 1 else ''} need{'' if n > 1 else 's'} your eye."
    return said + (f" {kept} you decided to keep as {'they are' if kept > 1 else 'it is'}." if kept else "")


def pick(f: Finding, said: str) -> Optional[Option]:
    """The option meant by a number (from 1), "keep", or a part of its text."""
    opts, s = options(f), said.strip().lower()
    if s.isdigit():
        return opts[int(s) - 1] if 1 <= int(s) <= len(opts) else None
    if s in ("keep", "k"):
        return next((o for o in opts if not o.changes), None)
    return next((o for o in opts if s and s in o.label.lower()), None)
