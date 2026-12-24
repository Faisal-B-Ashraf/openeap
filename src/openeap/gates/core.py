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

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from importlib import resources
from pathlib import Path
from typing import Any, Optional

import yaml

from ..plain import read_yaml, to_yaml, write_text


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

    def as_dict(self) -> dict:
        d = asdict(self)
        d["status"] = self.status.value
        return d


@dataclass
class GateReport:
    stage: str
    checks: list[Check] = field(default_factory=list)

    def add(self, *a, **k) -> Check:
        c = Check(*a, **k) if a else Check(**k)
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
    return report.add(cid, report.stage, st, f"{label} = {v:.3g} {units}: {why}".replace("  ", " "), ref, round(v, 4), expected)


def load_limits(path: Optional[str | Path] = None) -> dict:
    if path:
        return read_yaml(path)
    return yaml.safe_load(resources.files("openeap.config").joinpath("gate_limits.yaml").read_text(encoding="utf-8"))


def _same(a: Any, b: Any) -> bool:
    try:
        fa, fb = float(a), float(b)
        return abs(fa - fb) <= 1e-3 * max(1.0, abs(fa), abs(fb))
    except (TypeError, ValueError):
        return str(a) == str(b)


class SignoffLog:
    """Append-only record of human approvals. The agent can request a sign-off but the
    record is only written by a human-facing interface (CLI prompt, web UI, or by editing
    the YAML file directly)."""

    def __init__(self, path: Optional[str | Path] = None):
        self.path = Path(path) if path else None
        self.records: list[dict] = []
        if self.path and self.path.exists():
            self.records = read_yaml(self.path) or []

    def approved(self, check_id: str, value: Any = None) -> bool:
        """True if the latest decision on `check_id` is an approval of the same value.
        An approval goes stale when the underlying number changes."""
        r = self.get(check_id)
        if not r or r.get("decision") != "approve":
            return False
        return value is None or r.get("value") is None or _same(r["value"], value)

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
