"""Run the official-source research on a draft that may still be incomplete."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from .. import net, progress
from ..plain import read_text
from .engine import Draft

AFTER = "What the facts say together"
_jobs: dict[Path, "Job"] = {}


def ahead(only=None) -> list[progress.Step]:
    """What run_research goes through, or the named steps of it: progress.total() of them is the time that it takes."""
    from ..research import collect

    return [*collect.ahead(only), progress.Step(AFTER, AFTER, 3.0, "lookup")]


@dataclass
class Job:
    """A look-up in a thread of its own. The page shows how far it is, can be left meanwhile, and finds it again."""
    doing: str  # what the page says while it runs, then when it is through, or when it failed
    done: str
    failed: str
    bar: progress.Bar = field(default_factory=progress.Bar)  # keeps the lines, and knows how far it is
    error: Optional[Exception] = None
    thread: Optional[threading.Thread] = None

    def runs(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def look(self) -> Optional[dict[str, Any]]:
        p = self.bar.progress
        return p and progress.look(p.data(), time.time())

    def says(self) -> tuple[str, str]:
        """What came out, as Markdown: what changed in the project and which steps found nothing, or why there is nothing at all. And whether that is info or a warning."""
        if self.error is not None:
            return f"{self.failed} ({net.in_words(self.error)}). The button below tries it again.", "warning"
        lines = [x.strip().split(" ", 1) for x in self.bar.lines if x.startswith("  ")]  # without the ones that say which step begins
        good, nothing = sum(sign == "✓" for sign, _ in lines), [x for sign, x in lines if sign == "✗"]
        found = f"{'All ' if not nothing else ''}{good} steps found what they look for" + (f", {len(nothing)} did not." if nothing else ".")
        return "\n".join([f"{self.done} {found}", *(f"- {x}" for sign, x in lines if sign not in "✓✗"), *(f"- Nothing from {x}" for x in nothing)]), "info"


def start(path: Path, doing: str, done: str, failed: str, only=None) -> Job:
    """Look the dam of a project file up in the background. Where a look-up of it runs already, that one goes on and no second one begins."""
    path = Path(path).resolve()
    now = _jobs.get(path)
    if now is not None and now.runs():
        return now
    new = _jobs[path] = Job(doing, done, failed)

    def work() -> None:
        try:
            run_research(Draft.load(path), printer=new.bar, only=only)
        except Exception as e:  # noqa: BLE001 - the page says it
            new.error = e

    new.thread = threading.Thread(target=work, daemon=True)
    new.thread.start()
    return new


def job(path: Path) -> Optional[Job]:
    """The look-up of this project file that runs, or that is over and has not been told yet."""
    return _jobs.get(Path(path).resolve())


def told(path: Path) -> None:
    _jobs.pop(Path(path).resolve(), None)


def run_research(draft: Draft, http=None, printer: Callable[[str], None] = print, only=None):
    """Query NID, USGS NLDI, 3DEP and FEMA NFHL for the dam location and save the cited facts.
    Needs only the dam name and location; the more of the project is filled in, the more it checks.
    only: the names of the steps to run (collect.FLOOD_STEPS after a cascade decision). A progress.Bar as printer shows how far it is."""
    from ..project import CascadeDam, Dam, DownstreamStructure, Project, ProjectMeta
    from ..research.collect import collect, derive_proposals
    from ..research.evidence import EvidenceLog
    from . import engine, place

    dam = dict(draft.data.get("dam") or {})
    if dam.get("latitude") is None or dam.get("longitude") is None:
        raise ValueError("The dam location (latitude and longitude) is needed before looking anything up.")
    proj, _ = draft.validate()
    if proj is None:
        d = Dam.model_construct(**{**{k: None for k, f in Dam.model_fields.items() if f.is_required()}, "streambed_elev_ft": 0.0, "name": "dam",
                                   **{k: v for k, v in dam.items() if v is not None}})
        ds = []
        for x in draft.data.get("downstream") or []:
            try:
                ds.append(DownstreamStructure(**x))
            except Exception:
                pass
        proj = Project.model_construct(project=ProjectMeta(name=(draft.data.get("project") or {}).get("name", "draft")),
                                       dam=d, downstream=ds, research_dir=draft.data.get("research_dir", "research"),
                                       datum_offset_ft=draft.data.get("datum_offset_ft"), input_sources=dict(draft.sources),
                                       downstream_dams_reviewed=draft.data.get("downstream_dams_reviewed"),
                                       reach_mi=draft.data.get("reach_mi") or Project.model_fields["reach_mi"].default,
                                       cascade_dams={k: CascadeDam(**v) for k, v in
                                                     (draft.data.get("cascade_dams") or {}).items()})
        complete = False
    else:
        complete = True
    ev = EvidenceLog.load(draft.root / draft.data.get("research_dir", "research") / "facts.json")
    text = lambda: read_text(draft.path) if draft.path and draft.path.exists() else ""  # noqa: E731
    before = text()
    with progress.over(ahead(only), printer) as bar:
        collect(proj, ev, http, printer=bar, only=only, move=True)
        bar.start(AFTER)
        if text() != before:  # somebody has answered a question meanwhile
            draft.data = Draft.load(draft.path).data
        lines = [line for line in (place.settle(draft, ev), engine.settle_area(draft, ev)) if line]
        for line in lines:
            bar(f"  → {line}")
        if lines and draft.path:
            draft.save()
        if place.question(draft, ev):
            try:
                place.picture(draft, ev, http and http.get_bytes)
            except Exception as e:  # noqa: BLE001 - the question can be answered without it
                bar(f"  ! No aerial photo of the places: {net.in_words(e)}")
        if complete:
            derive_proposals(proj, ev)
        ev.save()
    return ev
