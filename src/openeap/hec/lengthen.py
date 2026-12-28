"""Make a HEC-RAS model longer once the user has said yes (longer.py says when that is needed): set its length and, where nobody has looked so far down the river yet, look further first. That brings new roads, homes,
side streams and dams into the project, so it can bring new questions, too.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .. import cascade, net, progress
from ..plain import write_bytes
from . import longer, session, timing
from .hms_model import HecError

WHO = "OpenEAP: the HEC-RAS model has to go further down the river"


class Asks(HecError):
    """The run waits for something that only the user can decide."""


@dataclass
class Way:
    """What comes before the HEC programs run on a longer model."""
    to_mi: float
    look_mi: Optional[float] = None  # look so far down the river first
    exactly: bool = True  # the user chose this length. False: it is OpenEAP's own guess, and a shorter one will do where the river further down says so
    ends: Optional[longer.Longer] = None  # what the last runs do at the end of the model as it was
    decided: set[str] = field(default_factory=set)  # the other dams that the user has seen


def plan(run, to_mi: float) -> Way:
    """Raises HecError where there is no river so far down."""
    from .ras_scene import Reach

    reach, ends = Reach.of(run), longer.now(run)
    if to_mi > reach.length_mi + 0.05 and reach.last:
        raise HecError(f"There is no river to model down to mile {to_mi:g}. {reach.no_further}, at river mile {reach.length_mi:.1f}.")
    return Way(to_mi, longer.further(to_mi) if to_mi > reach.length_mi + 0.05 else None, ends is None or ends.offer is None or abs(ends.offer.to_mi - to_mi) > 0.05, ends,
               {r["key"] for r in cascade.rows(run.project, run.evidence())})


def hms_ran(run) -> bool:
    from .hms_model import folder

    return (folder(run) / "results.json").exists()


def programs(run, what: str = "ras") -> str:
    """HEC-HMS has to run again too where the longer river brings side streams that its last run did not have."""
    from .hms_model import current

    return "all" if what == "all" or current(run)[1] else "ras"


def ready(project: Path, way: Way, say: Callable[[str], None], outdir: Optional[Path] = None, offline: bool = False):
    """Everything that has to be there before the programs run. Returns the project's run with its longer model. Raises Asks where the user has to decide something first."""
    r = _opened(project, outdir, offline)
    if way.look_mi is not None:
        r = _look(project, r, way, say, outdir, offline)
    to = _length(r, way)
    _set(project, r, to, way)
    r = _opened(project, outdir, offline)
    if way.look_mi is not None:
        _ask(r, to, way, say)
    return r


def _opened(project: Path, outdir: Optional[Path], offline: bool):
    r = session.open_run(project, outdir, offline)
    if why := session.prepare(r):
        raise HecError(why)
    return r


def _look(project: Path, run, way: Way, say: Callable[[str], None], outdir: Optional[Path], offline: bool):
    """Look the river up further down, as the setup page does. Where nothing comes of it, the project is as it was."""
    from ..guide import Draft, engine, lookup
    from .ras_scene import Reach

    if offline:
        raise HecError("OpenEAP has to look further down the river first, and that needs the internet. Run it again without --offline.")
    seen, draft = Reach.of(run).length_mi, Draft.load(Path(project))
    facts = draft.root / draft.data.get("research_dir", "research") / "facts.json"
    before = {f: f.read_bytes() for f in (Path(project), facts) if f.exists()}
    draft.record("reach_mi", way.look_mi, WHO)
    draft.save()
    try:
        lookup.run_research(draft, printer=say)
        draft = Draft.load(Path(project))
        engine.autofill(draft, engine.load_catalog(), draft.evidence())
        draft.save()
        r = _opened(project, outdir, offline)
        reach = Reach.of(r)
        if reach.length_mi < seen + 0.2 and not reach.last:
            raise HecError(f"the look-up went down to river mile {reach.length_mi:.1f} again and no further")
    except Exception as e:  # noqa: BLE001 - whatever went wrong, a project without its river would be worse than a short model
        for f, was in before.items():
            write_bytes(f, was)
        raise HecError(f"OpenEAP could not look further down the river: {(str(e) if isinstance(e, HecError) else net.in_words(e)).rstrip('.')}. The project is as it was before. Try it again later.") from e
    return r


def _length(run, way: Way) -> float:
    from .ras_scene import Reach

    to = way.to_mi
    if way.look_mi is not None and not way.exactly and (now := longer.now(run)) is not None:  # the same floods, with what is known about the river further down
        to = min(to, now.offer.to_mi if now.offer else now.end.mile)
    return min(to, Reach.of(run).length_mi)


def _set(project: Path, run, to: float, way: Way) -> None:
    from ..expert import doctor
    from ..expert.finding import Finding

    v = session.find(session.sheet(run, "ras"), "length_mi")
    ends = way.ends
    says = f"The model ends too early. At river mile {ends.end.mile:.1f} {' and '.join(ends.still)}." if ends is not None and ends.still else "The model was to go further down the river."
    doctor.change(project, run, Finding("river_too_short", "check", says, run="sdf"), {"ras": {"length_mi": None if abs(to - float(v.suggested)) < 0.05 else round(to, 2)}}, why="A longer run of the model")


def _ask(run, to: float, way: Way, say: Callable[[str], None]) -> None:
    from .roads import waiting

    s = session.sheet(run, "ras")
    if waiting(s) and not s.open:
        p = progress.of(say)
        p.start(timing.BANKS)
        session.measure_roads(run, say, lambda v: p.at(v["percent"] / 100))
        s = session.sheet(run, "ras")
    dams = [cascade.title(r) for r in cascade.rows(run.project, run.evidence()) if r["state"] == "ask" and r["include"] is None and r["key"] not in way.decided]
    asks = ([f"Would the flood take {' and '.join(dams)} along? Answer that on the page Guided setup."] if dams else []) + (
        [f"The HEC-RAS list on the page HEC models has {len(s.open)} open question{'s' * (len(s.open) > 1)}, the first one: {s.open[0].label}"] if s.open else [])
    if asks:
        raise Asks(f"OpenEAP has looked further down the river, and the model goes down to river mile {to:g} now. Before the HEC programs run, it has to know: {' '.join(asks)} Then start the run on the page HEC models.")


def said(run) -> str:
    """What came of the look, in one line."""
    from .ras_scene import Reach

    return f"OpenEAP knows the river down to mile {Reach.of(run).length_mi:.1f} now, and the HEC-RAS model goes down to mile {float(session.sheet(run, 'ras').get('length_mi')):g}."


__all__ = ["Asks", "Way", "hms_ran", "plan", "programs", "ready", "said"]
