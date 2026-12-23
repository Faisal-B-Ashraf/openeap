"""What the web page, the terminal and the Claude agent share: show the variable lists, change a line, run the programs.

A HEC-RAS run takes minutes to an hour, so the web page starts it as a separate process (`openeap models --run`) that
goes on when the page is closed, and reads its progress from a log file.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Optional

from .. import progress
from . import settings as ST
from .hms_model import HecError

PROGRAMS = {"hms": "HEC-HMS", "ras": "HEC-RAS"}
PROGRESS = "progress.json"
INTRO = ("OpenEAP runs HEC-HMS (the flood into and out of the reservoir) and HEC-RAS (the flood below the dam) for you, and passes the "
         "flows from one to the other. Both programs must be installed on this computer. They are free, from the U.S. Army Corps of Engineers.")


def open_run(project: Path, outdir: Optional[Path] = None, offline: bool = False):
    from ..pipeline import Run
    from ..project import Project

    p = Project.load(project)
    return Run(p, Path(outdir or Path(p.root) / "out"), offline=offline)


def prepare(run) -> str:
    """Run the stages the lists are built from. '' when the lists can be made, else what is missing first."""
    from ..pipeline import stage_breach, stage_hydrology

    for name, stage in (("hydrology", stage_hydrology), ("breach", stage_breach)):
        rep = stage(run)
        if name == "hydrology" and run.cache.get("sdf_routing") is None:
            bad = [c.message for c in rep.failures]
            return "The design flood cannot be computed yet. " + " ".join(bad[:3])
        if name == "breach" and not any(run.record.get(f"breach.{s}.selected_method") for s in ("sunny_day", "sdf")):
            bad = [c.message for c in rep.failures]
            return "The breach cannot be computed yet. " + " ".join(bad[:3])
    return ""


def sheet(run, program: str) -> ST.Sheet:
    from .ras_settings import ras

    return ST.hms(run) if program == "hms" else ras(run)


def edit(project: Path, run, program: str, changes: dict) -> list[str]:
    """Change variables ({key: value, or None for the suggestion}) in project.yaml. Returns what changed; ValueError on a bad value."""
    from ..guide import Draft

    s = sheet(run, program)
    draft = Draft.load(Path(project))
    said = []
    for key, raw in changes.items():
        v = find(s, key)
        if raw is None:
            ST.reset(draft.data, v)
            said.append(f"{v.label}: back to {v.shown_suggestion or 'the suggestion'}{' ' + v.units if v.units else ''}")
        else:
            x = ST.change(draft.data, v, raw)
            said.append(f"{v.label}: {ST.show(v, x)}{' ' + v.units if v.units else ''} (suggested {v.shown_suggestion})")
    draft.save()
    return said


def find(s: ST.Sheet, key: str) -> ST.Var:
    """A variable by its key, its number on the list or its label."""
    k = str(key).strip()
    if k.isdigit() and 1 <= int(k) <= len(s.vars):
        return s.vars[int(k) - 1]
    for v in s.vars:
        if k.lower() in (v.key.lower(), v.label.lower()):
            return v
    raise ValueError(f"There is no variable '{key}' on the {PROGRAMS[s.program]} list")


def run_programs(project: Path, what: str, say: Callable[[str], None] = print, outdir: Optional[Path] = None, offline: bool = False, announce: bool = False) -> None:
    """Run HEC-HMS, HEC-RAS or both on the project as it stands. announce: first say what will happen and how long it takes. Raises HecError when one
    cannot run."""
    from . import hms_model, ras_model
    from .programs import find_hms, find_ras

    need = [("hms", find_hms())] if what in ("hms", "all") else []
    need += [("ras", find_ras())] if what in ("ras", "all") else []
    gone = [p.message() for _, p in need if not p.usable]
    if gone:
        raise HecError(" ".join(gone))
    r = open_run(project, outdir, offline)
    why = prepare(r)
    if why:
        raise HecError(why)
    if "ras" in dict(need) and (why := sheet(r, "ras").unanswered()):  # said before HEC-HMS runs, not after
        raise HecError(why)
    if announce:
        say(ahead_text(r, what))
    with timed(r, what, say) as p:
        for program, prog in need:
            if program == "hms":
                hms_model.run_model(r, p, prog)
                why = prepare(r)  # the breach starts from the pool HEC-HMS found
                if why:
                    raise HecError(why)
            else:
                ras_model.run_model(r, p, prog)
    r.save()


def ahead(run, what: str, changes: Optional[dict] = None) -> dict:
    """What the run will do and how long it takes, to say before it starts: see timing.ahead."""
    from . import timing

    return timing.ahead(run, what, changes)


def answer_times(run, v: ST.Var) -> dict[str, str]:
    """{answer: how long the model then takes} for the question 1D or 2D."""
    from . import timing

    return timing.of_methods(run) if v.key == "method" else {}


def ahead_text(run, what: str, changes: Optional[dict] = None) -> str:
    a = ahead(run, what, changes)
    name = " and ".join(PROGRAMS[k] for k in PROGRAMS if what in (k, "all"))
    return "\n".join([f"Now the modeling: {name}. It takes {a['total']} on this computer.", *(f"  {i}. {x} ({t})" for i, (x, t) in enumerate(a["steps"], 1)), a["note"]])


@contextmanager
def timed(run, what: str, say: Callable[[str], None]):
    """A Progress over the steps of the run, in the place of `say`. Its state is kept in out/hec/progress.json for the web page."""
    from . import timing

    p = progress.Progress(timing.steps(run, what), say, Path(run.outdir) / "hec" / PROGRESS)
    if isinstance(say, progress.Bar):
        say.follow(p)
    ok = False
    try:
        yield p
        ok = True
    finally:
        p.end(ok)


# ------------------------------------------------------------------ in the background, for the web page

_started: dict[str, subprocess.Popen] = {}


def _job(outdir: Path) -> Path:
    return Path(outdir) / "hec" / "job"


def start(project: Path, what: str, outdir: Path) -> None:
    j = _job(outdir)
    j.mkdir(parents=True, exist_ok=True)
    if state(outdir)["running"]:
        raise HecError("HEC-HMS or HEC-RAS is already running for this project.")
    (j / "done.json").unlink(missing_ok=True)
    (j.parent / PROGRESS).unlink(missing_ok=True)
    flags = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if sys.platform == "win32" else {"start_new_session": True}
    with open(j / "log.txt", "w", encoding="utf-8") as log:
        p = subprocess.Popen([sys.executable, "-u", "-X", "utf8", "-m", "openeap.cli", "models", str(Path(project).resolve()), "--outdir", str(Path(outdir).resolve()),
                              "--run", what, "--done-file", str((j / "done.json").resolve())], stdout=log, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, **flags)
    _started[str(j.resolve())] = p
    (j / "job.json").write_text(json.dumps({"pid": p.pid, "what": what, "started": time.time()}))


def _alive(j: Path, pid: int) -> bool:
    p = _started.get(str(j.resolve()))
    if p is not None:
        return p.poll() is None
    if sys.platform == "win32":  # os.kill(pid, 0) would stop the process on Windows
        r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FI", "IMAGENAME eq python*", "/NH"], capture_output=True, text=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return str(pid) in r.stdout
    try:
        return "openeap" in Path(f"/proc/{pid}/cmdline").read_text(errors="replace")
    except OSError:
        return False


def state(outdir: Path) -> dict:
    """{what, running, ok, minutes, lines, error, progress} of the last run started from the page. progress: see progress.look, None before it is known."""
    j = _job(outdir)
    try:
        job = json.loads((j / "job.json").read_text())
    except (OSError, ValueError):
        return {"what": None, "running": False, "ok": None, "minutes": 0.0, "lines": [], "error": "", "progress": None}
    lines = [x for x in (j / "log.txt").read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()] if (j / "log.txt").exists() else []
    out = {"what": job["what"], "running": False, "ok": None, "minutes": 0.0, "lines": lines, "error": "", "progress": progress.read(j.parent / PROGRESS)}
    if (j / "done.json").exists():
        try:
            d = json.loads((j / "done.json").read_text())
            return {**out, "ok": d["ok"], "error": d.get("error", ""), "minutes": (d["ended"] - job["started"]) / 60}
        except (OSError, ValueError, KeyError):
            pass
    if _alive(j, int(job["pid"])):
        return {**out, "running": True, "minutes": (time.time() - job["started"]) / 60}
    return {**out, "ok": False, "error": "The run ended without a result. " + (lines[-1] if lines else "")}


def stop(outdir: Path) -> None:
    """Stop the run started from the page, with the HEC programs under it."""
    j = _job(outdir)
    try:
        pid = int(json.loads((j / "job.json").read_text())["pid"])
    except (OSError, ValueError, KeyError):
        return
    if not _alive(j, pid):
        return
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    else:
        import os
        import signal

        os.killpg(os.getpgid(pid), signal.SIGTERM)
    p = _started.get(str(j.resolve()))
    if p is not None:
        p.wait(timeout=20)
    (j / "done.json").write_text(json.dumps({"ok": False, "error": "Stopped.", "ended": time.time()}))
