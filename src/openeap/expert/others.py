"""Models that OpenEAP did not make: a HEC-RAS result (.p01.hdf) or a HEC-HMS project (.hms), looked over with the same checks as its own.

    seen = look_over(Path("model.hms"), run="PMF")
    seen.head       the run in plain sentences
    seen.found      what is wrong or odd in it, the worst first
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from .. import progress
from ..computer import awake
from ..plain import Said
from .finding import Finding, in_order

ENDS = "a HEC-RAS result (it ends in .p01.hdf, in the folder of the HEC-RAS project) or a HEC-HMS project (it ends in .hms)"


@dataclass
class Seen:
    program: str  # "HEC-RAS" | "HEC-HMS"
    finished: bool
    head: list[str]
    found: list[Finding]
    compared: bool = False  # with an OpenEAP project of the same dam
    steady: bool = False

    @property
    def verdict(self) -> str:
        from .cards import open_ones

        if self.steady:
            return "HEC-RAS finished this run. It is a steady flow run, and OpenEAP's checks are for floods that come and go."
        n = len(open_ones(self.found))
        did = f"{self.program} finished this run." if self.finished else f"{self.program} did not finish this run." if self.program == "HEC-RAS" else "HEC-HMS could not compute this run."
        return f"{did} " + (f"{n} thing{'s' if n != 1 else ''} to look at." if n else "OpenEAP found none of the mistakes that it knows, which does not validate the flood." if self.finished else "OpenEAP does not know why.")

    @property
    def more(self) -> str:
        """What a project of the same dam would add."""
        return "" if self.compared or not self.finished or self.steady else "Only the run itself was looked at. With an OpenEAP project of the same dam it is also compared with what is known about the dam."


def look_over(file: Path, run: str = "", dam: str = "", project: Optional[Path] = None, flood: str = "", say: Callable[[str], None] = lambda s: None,
              watch: Optional[Callable[[dict], None]] = None) -> Seen:
    """run and dam: for HEC-HMS, the simulation run and the reservoir. flood: for HEC-RAS, which flood of the project the run is. watch: how far HEC-HMS is, for a bar on a page."""
    from .fixes import Desk, with_fixes

    file = Path(file)
    if file.is_dir():
        file = _in_folder(file)
    kind = file.suffix.lower()
    if kind not in (".hdf", ".hms"):
        raise Said(f"{file.name} is not something that OpenEAP can look over. It takes {ENDS}.")
    if not file.exists():
        raise Said(f"There is no file {file}.")
    seen = _hms(file, run, dam, project, say, watch) if kind == ".hms" else _ras(file, project, flood)
    seen.found = with_fixes(in_order(seen.found), Desk(made_here=False))
    return seen


def _in_folder(folder: Path) -> Path:
    own = sorted(folder.glob("*.hms")) or sorted(folder.glob("*.p[0-9][0-9].hdf"))
    if len(own) == 1:
        return own[0]
    raise Said(f"{folder} holds {'several models: ' + ', '.join(f.name for f in own[:8]) if own else 'no model'}. Name the file. OpenEAP takes {ENDS}.")


def _project(path: Optional[Path]) -> Any:
    from ..hec import session as HS

    if path is None:
        return None
    r = HS.open_run(Path(path), offline=True)
    if why := HS.prepare(r):
        raise Said(why)
    return r


def _ras(hdf: Path, project: Optional[Path], flood: str) -> Seen:
    from . import doctor, messages, versions
    from .case import read_ras

    try:
        c = read_ras(hdf)
    except (OSError, KeyError, ValueError) as e:
        raise Said(f"{hdf.name} cannot be read as a HEC-RAS result: {e}") from None
    if project and flood:
        from .context import from_run

        c.known = from_run(_project(project), flood)
    found = doctor.seen(c) if c.finished else messages.explain(c.messages, "ras")
    if not c.finished and found[0].id in doctor.UPSET:
        try:
            found += doctor.led_to_it(c)
        except (KeyError, ValueError, TypeError):  # the file ends where the run did
            pass
        versions.name(c, found)
    return Seen("HEC-RAS", c.finished, [], found, bool(c.known), any(f.id == "ras_steady_run" for f in found))


def why(r: Any, error: str = "") -> list[Finding]:
    """Why HEC-HMS stopped: its own words, and what the model's files alone tell, which is often the reason."""
    from . import basin, messages

    said, files = messages.explain(r.said or error, "hms"), [f for f in basin.look(r) if f.source != "hec"]
    if any(f.severity == "stops" for f in files):  # water that runs in a circle: HEC-HMS stops there and gives no reason
        said = [f for f in said if f.id not in ("hms_unknown", "hms_loop")]
    if said and all(f.id in ("hms_table_top", "hms_reach_top") for f in said):  # more water than a table was made for: where the files hold a reason for too much water, it comes first
        said[0].evidence += [f"The rain gage {g} holds {basin.num(x['total_in'])} in of rain within {basin.hrs(x['hours'])}." for g, x in sorted(r.rain.items(), key=lambda a: -a[1]["total_in"])[:3]]
        said[0].evidence += [f"{e.name} has {basin.num(e.num('Area'))} square miles." for e in sorted(r.model.of("Subbasin"), key=lambda e: -(e.num("Area") or 0))[:3]]
        first = [f for f in files if basin.too_much(f) or f.id in ("hms_base_flow", "hms_no_losses") and f.severity != "note"]
        for f in first:
            f.severity = "stops"
        for f in said if first else []:
            f.confidence = min(f.confidence, min(x.confidence for x in first) - 0.05)
        return [*first, *said, *(f for f in files if f not in first)]
    return [*said, *files]


@awake()
def _hms(file: Path, run: str, dam: str, project: Optional[Path], say: Callable[[str], None], watch: Optional[Callable[[dict], None]] = None) -> Seen:
    from ..hec import hms_read
    from . import basin, storm

    m = hms_read.read(file, run)
    if dam and basin.the_dam(m, dam) is None:
        own = [e.name for e in m.of("Reservoir")]
        raise Said(f"The basin model '{m.basin}' has no reservoir '{dam}'. " + (f"It has: {', '.join(own)}." if own else "It has none."))
    known, p = None, _project(project)
    if p is not None:
        known = {**storm.known(p), "datum_ft": p.project.datum_offset_ft or 0.0}
    if stuck := basin.before(m):
        return Seen("HEC-HMS", False, [], stuck, p is not None)
    bar, ok = progress.Progress([progress.Step("hms", f"HEC-HMS: the run '{m.run}'", hms_read.seconds(m), "hms_others")], say, watch=watch), False
    if isinstance(say, progress.Bar):
        say.follow(bar)
    try:
        r = hms_read.compute(m, bar)
        ok = True
    except hms_read.Stopped as e:
        return Seen("HEC-HMS", False, [], why(e.ran, str(e)), p is not None)
    finally:
        bar.end(ok)
    return Seen("HEC-HMS", True, basin.head(r), basin.look(r, known, dam), p is not None)
