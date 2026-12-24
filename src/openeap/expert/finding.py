"""What the troubleshooter finds: one problem, in plain words with its numbers, the ways to fix it and, where the user knows best, a question.

The texts about each problem (what it means, where it comes from, how to see it, HEC's page about it) are in data/problems.yaml, those about HEC's
error messages in data/messages.yaml.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import lru_cache
from importlib import resources
from typing import Any, Optional

import yaml

SEVERITIES = {"stops": "HEC stopped", "wrong": "Wrong", "check": "Look at this", "note": "Good to know"}
ORDER = list(SEVERITIES)
SOURCES = {"rule": "a check against physics and HEC's guidance", "entry": "a check of the values you entered", "model": "OpenEAP's trained model", "hec": "a message from HEC's program", "files": "the model's files"}


@dataclass(frozen=True)
class Problem:
    """One entry of the list of known problems."""
    id: str
    title: str
    of: str = "ras"
    kinds: tuple[str, ...] = ("2d", "1d")
    loud: bool = False
    means: str = ""
    causes: tuple[str, ...] = ()
    look: str = ""
    fix: tuple[str, ...] = ()
    keys: dict = field(default_factory=dict)
    refs: tuple[str, ...] = ()
    says: tuple[dict, ...] = ()  # what HEC's programs write when this happens: match (a pattern), tells (the same in plain words)
    after: tuple[str, ...] = ()  # problems that bring this message along

    def pages(self) -> list[tuple[str, str]]:
        """(citation, web address) of the manual pages about it."""
        from .library import library

        out = []
        for r in self.refs:
            p = library().titled(r)
            if p is not None:
                out.append((f"{p.book}, {p.title}", p.url))
        return out


@lru_cache(maxsize=1)
def problems() -> dict[str, Problem]:
    out = {}
    for f in ("problems.yaml", "messages.yaml"):
        d = yaml.safe_load(resources.files("openeap.expert").joinpath("data", f).read_text(encoding="utf-8"))
        out.update({k: Problem(k, **{a: tuple(b) if isinstance(b, list) else b for a, b in v.items()}) for k, v in d.items()})
    return out


@dataclass
class Fix:
    """One way out. changes: {"ras": {key: value}, "hms": {...}, "project": {path: value}}; empty: only the user can do it."""
    label: str
    changes: dict[str, dict[str, Any]] = field(default_factory=dict)
    effect: str = ""  # what it does to the answer
    by_hand: str = ""  # the same in HEC's own windows
    kind: str = "numerics"  # numerics: how it is computed; input: a value the flood depends on; geometry: the ground, the mesh, the structures
    sure: float = 0.5


@dataclass
class Option:
    label: str
    means: str
    changes: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class Question:
    """What only the user can decide. recommended: the option OpenEAP would take, from 0."""
    id: str
    text: str
    options: list[Option]
    recommended: int = 0
    why: str = ""


@dataclass
class Place:
    """Where to look. mile: down the river from the dam; x, y in the model's own coordinates; latitude and longitude when known."""
    says: str
    mile: Optional[float] = None
    x: Optional[float] = None
    y: Optional[float] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None


@dataclass
class Finding:
    id: str
    severity: str
    says: str  # one or two sentences with the numbers
    evidence: list[str] = field(default_factory=list)
    places: list[Place] = field(default_factory=list)
    confidence: float = 0.7
    source: str = "rule"
    fixes: list[Fix] = field(default_factory=list)
    question: Optional[Question] = None
    run: str = ""  # which flood
    signs: list[str] = field(default_factory=list)  # the measured numbers it rests on
    numbers: dict[str, float] = field(default_factory=dict)  # has: what the model has; expected: what it should be about; others by name
    runs: list[str] = field(default_factory=list)  # every flood that shows it
    about: str = ""  # the variable it is about, where the same problem can be found in several
    kept: str = ""  # why the user keeps it as it is

    @property
    def problem(self) -> Problem:
        return problems()[self.id]

    @property
    def title(self) -> str:
        return self.problem.title

    def as_dict(self) -> dict:
        return {**asdict(self), "title": self.title, "means": self.problem.means}


def in_order(found: list[Finding]) -> list[Finding]:
    return sorted(found, key=lambda f: (ORDER.index(f.severity), -f.confidence))
