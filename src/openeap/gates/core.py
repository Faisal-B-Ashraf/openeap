"""Gate framework.

A gate is the list of checks that must hold before the next stage starts.
  PASS     value is within the expected range
  WARN     outside the typical range; the engineer must acknowledge it in the sign-off log
  FAIL     the stage cannot proceed until the input or calculation is fixed
  SIGNOFF  an engineering judgment that only a named PE can approve (never the agent)
  INFO     context only, needs no action (e.g. a range check on a breach method that was not selected)

A stage is open when it has no FAIL and every WARN and SIGNOFF item has a sign-off
record by a person. Sign-offs live in signoffs.yaml next to the project so they are
reviewable and versioned with the work.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from difflib import get_close_matches
from enum import Enum
from importlib import resources
from pathlib import Path
from typing import Any, Optional

import yaml

from ..plain import Said, Unreadable, read_kept, read_typed, to_yaml, write_text


class Status(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"
    SIGNOFF = "SIGNOFF"
    INFO = "INFO"


@dataclass
class Check:
    id: str
    stage: str
    status: Status
    message: str
    reference: str = ""
    value: Any = None
    expected: str = ""

    def __post_init__(self) -> None:
        if self.status in (Status.WARN, Status.SIGNOFF) and (self.value is None or isinstance(self.value, str) and not self.value):
            self.value = mark(self.message)  # nothing to hold an approval to but its own words

    @property
    def headline(self) -> str:
        return first_line(self.message)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["status"] = self.status.value
        return d


SHORT = {"St", "Mt", "Ft", "Dr", "Rd", "Ave", "Hwy", "Rte", "Co", "No", "Fig", "Sec", "Ch", "Inc", "Jr", "Sr", "vs", "approx", "e.g", "i.e", "eq", "U.S"}  # their full stop ends no sentence


def _without_asides(text: str, most: int) -> str:
    """A sentence that is too long, without what stands in parentheses, the last of them first, until it fits. A list with semicolons stays as it is, and so does a formula."""
    asides, depth, start = [], 0, 0
    for i, c in enumerate(text):
        if c == "(":
            start, depth = (start if depth else i), depth + 1
        elif c == ")" and depth:
            depth -= 1
            if depth == 0 and text[start - 1:start] == " " and text[i + 1:i + 2] in ("", " ", ",", ":", "."):
                asides.append((start - 1, i + 1))
        elif c == ";" and depth == 0:
            return text
    for a, b in reversed(asides):
        if len(text) <= most:
            break
        text = text[:a] + text[b:]
    return text


def first_line(text: str, most: int = 150) -> str:
    """The first sentence of a message, or as much of it as fits on a line. A title with a list of floods behind it, as the checks of the HEC runs have, ends at its colon. So does a long sentence
    before its list."""
    text = " ".join(text.split())
    for m in re.finditer(r"(?<=[\w)%\"'])(\.(?= [A-Z0-9\"'])|:(?= [A-Z][a-z]))", text):
        before = text[:m.start()]
        last = before.rsplit(" ", 1)[-1].lstrip("(\"'")
        if before.endswith(")") if m.group() == ":" else (len(last) > 1 or last.isdigit()) and last not in SHORT:
            text = before
            break
    text = text.rstrip(". ")
    text = _without_asides(text, most) if len(text) > most else text
    if len(text) <= most:
        return text
    for end in (text.find(": ", 40, most), text.rfind("; ", 40, most)):
        if end > 0:
            return text[:end]
    return text[:text.rfind(" ", 0, most)].rstrip(" ,;:(") + " …"


@dataclass
class GateReport:
    stage: str
    checks: list[Check] = field(default_factory=list)

    def add(self, *a, **k) -> Check:
        """One more line. A sign-off counts by a line's name, and the review page tells the lines apart by it: a second one of the same name, such as two contacts in one role, gets a number."""
        c = Check(*a, **k) if a else Check(**k)
        there, own, n = {x.id for x in self.checks}, c.id, 1
        while c.id in there:
            n += 1
            c.id = f"{own}.{n}"
        self.checks.append(c)
        return c

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if c.status == Status.FAIL]

    def needs_signoff(self) -> list[Check]:
        return [c for c in self.checks if c.status in (Status.WARN, Status.SIGNOFF)]

    def is_open(self, log: "SignoffLog") -> bool:
        return not self.blocking(log)

    def blocking(self, log: "SignoffLog") -> list[Check]:
        return self.failures + [c for c in self.needs_signoff() if not log.approved(c.id, c.value)]

    def as_dict(self) -> dict:
        return {"stage": self.stage, "checks": [c.as_dict() for c in self.checks]}

    def summary(self) -> str:
        counts = {s: sum(1 for c in self.checks if c.status == s) for s in Status}
        return f"{self.stage}: " + ", ".join(f"{counts[s]} {s.value}" for s in Status)


def range_check(report: GateReport, cid: str, value: float, limits: dict, label: str, units: str = "", ref: str = "") -> Check:
    """Classify `value` against fail_below / guide_below / warn_below / warn_above / guide_above / fail_above. Outside warn_* it is unusual, outside guide_*
    it leaves the range of the agency's guide and the engineer has to say why it stands, outside fail_* it can't be."""
    fb, gb, wb, wa, ga, fa = (limits.get(k) for k in ("fail_below", "guide_below", "warn_below", "warn_above", "guide_above", "fail_above"))
    guide = limits.get("guide", "the range agencies give")
    exp_lo = wb if wb is not None else fb
    exp_hi = wa if wa is not None else fa
    expected = f"{exp_lo if exp_lo is not None else '-inf'} to {exp_hi if exp_hi is not None else 'inf'} {units}".strip()
    v = float(value)
    if fb is not None and v < fb:
        st, why = Status.FAIL, f"below the hard limit {fb}"
    elif fa is not None and v > fa:
        st, why = Status.FAIL, f"above the hard limit {fa}"
    elif gb is not None and v < gb:
        st, why = Status.WARN, f"below {guide} (>= {gb}). Keep it with a reason in the sign-off, or change it"
    elif ga is not None and v > ga:
        st, why = Status.WARN, f"above {guide} (<= {ga}). Keep it with a reason in the sign-off, or change it"
    elif wb is not None and v < wb:
        st, why = Status.WARN, f"below the typical range (>= {wb})"
    elif wa is not None and v > wa:
        st, why = Status.WARN, f"above the typical range (<= {wa})"
    else:
        st, why = Status.PASS, "within the typical range"
    return report.add(cid, report.stage, st, f"{label} = {f'{v:.3g} {units}'.strip()}: {why}", ref, round(v, 4), expected)


def load_limits(path: Optional[str | Path] = None) -> dict:
    if path:
        return read_typed(path)
    return yaml.safe_load(resources.files("openeap.config").joinpath("gate_limits.yaml").read_text(encoding="utf-8"))


LEVEL = re.compile(r"elev|offset")


def mark(x: Any) -> str:
    """A short mark that stands for a text, a list or a model. It is another one as soon as anything in it changes."""
    text = " ".join(x.split()) if isinstance(x, str) else json.dumps(x, sort_keys=True, default=str)
    return "#" + hashlib.sha256(text.encode()).hexdigest()[:12]


def _is_mark(x: Any) -> bool:
    return isinstance(x, str) and re.fullmatch(r"#[0-9a-f]{12}", x) is not None


def said(x: Any) -> str:
    """An approved value as a person reads it."""
    if isinstance(x, dict):
        return ", ".join(f"{k} {said(v)}" for k, v in x.items() if not _is_mark(v))
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return f"{x:,.0f}" if abs(x) >= 1e5 else f"{x:,.6g}"
    text = str(x)
    return text if len(text) <= 120 else text[:117].rstrip() + " …"


def changed(was: Any, now: Any) -> str:
    """What is different from the value that was approved, in words."""
    if isinstance(was, dict) and isinstance(now, dict):
        apart = [k for k in dict.fromkeys([*now, *was]) if k not in was or k not in now or not same_value(was[k], now[k], str(k))]
        new = [f"the {k} has changed" if _is_mark(was.get(k)) or _is_mark(now.get(k)) else f"the {k} went from {said(was.get(k, 'nothing'))} to {said(now.get(k, 'nothing'))}" for k in apart]
        return ", ".join(new[:-1]) + " and " * (len(new) > 1) + new[-1] if new else "nothing has changed"
    if _is_mark(now):
        return "what it says has changed"
    return f"the value went from {said(was)} to {said(now)}"


def who(record: dict) -> str:
    """The person of a decision and its day. A decision written by hand may lack them."""
    return ", ".join(x for x in (str(record.get("engineer") or "somebody"), str(record.get("at") or "")[:10]) if x)


def same_value(a: Any, b: Any, check_id: str = "") -> bool:
    """Whether a value is still the one that was approved. A flow may differ by a thousandth, as from one computer to the next. A level may not: at a dam 5,000 ft above the sea that is 5 ft.
    Where an approval stands for several numbers, each has its name, and all of them have to be the same."""
    try:
        fa, fb = float(a), float(b)
        return abs(fa - fb) <= (0.05 if LEVEL.search(check_id) else 1e-3 * max(1.0, abs(fa), abs(fb)))
    except (TypeError, ValueError):
        if isinstance(a, dict) and isinstance(b, dict):
            return a.keys() == b.keys() and all(same_value(a[k], b[k], str(k)) for k in a)
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):  # a table: the project has its rows as tuples, a proposal as lists
            return len(a) == len(b) and all(same_value(x, y, check_id) for x, y in zip(a, b))
        return str(a) == str(b)


class SignoffLog:
    """Append-only record of human approvals. The agent can request a sign-off but the
    record is only written by a human-facing interface (CLI prompt, web UI, or by editing
    the YAML file directly)."""

    def __init__(self, path: Optional[str | Path] = None):
        self.path = Path(path) if path else None
        self.records: list[dict] = []
        if self.path and self.path.exists():
            self.records = read_typed(self.path) or []
            for n, r in enumerate(self.records if isinstance(self.records, list) else [None], 1):
                if not isinstance(r, dict) or not r.get("check_id") or r.get("decision") not in ("approve", "reject"):
                    raise Unreadable(f"{self.path.name}: entry {n} is no decision. Each one needs `check_id:` and `decision:` with approve or reject.")

    def approved(self, check_id: str, value: Any = None) -> bool:
        """True if the latest decision on `check_id` is an approval of the same value.
        An approval goes stale when anything that it approved changes. One that somebody wrote into the file by hand, with no value, holds for all of them."""
        r = self.get(check_id)
        if not r or r.get("decision") != "approve":
            return False
        if value is None or "value" not in r:
            return True
        return r["value"] is not None and same_value(r["value"], value, check_id)

    def lapsed(self, c: Check) -> str:
        """Who approved this before and what has changed since, where that approval no longer counts. Else nothing."""
        r = self.get(c.id)
        if not r or r.get("decision") != "approve" or self.approved(c.id, c.value):
            return ""
        if r["value"] is None:
            return f"Approved by {who(r)}. The record does not say for which value, so it needs a new look."
        return f"Approved by {who(r)}. Since then {changed(r['value'], c.value)}, so it needs a new look."

    def get(self, check_id: str) -> Optional[dict]:
        for r in reversed(self.records):
            if r["check_id"] == check_id:
                return r
        return None

    def record(self, check_id: str, decision: str, engineer: str, note: str = "", value: Any = None) -> dict:
        if not engineer or not engineer.strip():
            raise ValueError("a sign-off needs the engineer's name")
        if decision not in ("approve", "reject"):
            raise ValueError("decision must be 'approve' or 'reject'")
        r = {
            "check_id": check_id,
            "decision": decision,
            "engineer": engineer.strip(),
            "note": note,
            "value": value,
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        self.records.append(r)
        if self.path:
            write_text(self.path, to_yaml(self.records, allow_unicode=True))
        return r


def find_check(report: Path, check_id: str) -> dict:
    """One line of the gate report that a run has written. A sign-off for a check that is not there, or that no sign-off opens, would be written down and do nothing."""
    there = {c["id"]: c for s in (read_kept(report) or {}).values() for c in s["checks"]}
    if not there:
        raise Said(f"There is no gate report in {report.parent} yet. Do `openeap run` first, so that you know what you approve.")
    if check_id not in there:
        near = get_close_matches(check_id, there, 3, 0.75)
        raise Said(f"The last run has no check called {check_id}." + (f" Did you mean {' or '.join(near)}?" if near else ""))
    if there[check_id]["status"] == Status.FAIL.value:
        raise Said(f"{check_id} has to be mended, and no sign-off opens it: {there[check_id]['message']}")
    return there[check_id]
