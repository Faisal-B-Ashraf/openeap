"""What the web page, the terminal and the Claude agent share: show the variable lists, change a line, run the programs.

A HEC-RAS run takes minutes to an hour, so the web page starts it as a separate process (`openeap models --run`) that
goes on when the page is closed, and reads its progress from a log file.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Optional

from .. import progress
from ..computer import awake, born, full, room, started
from ..plain import read_kept, take_away, write_text
from . import settings as ST
from .hms_model import HecError

PROGRAMS = {"hms": "HEC-HMS", "ras": "HEC-RAS"}
PROGRESS = "progress.json"
AT_WORK = "at_work.json"  # which OpenEAP computes the project's models just now
LEAST_MB = 500.0  # of free room on the disk, or nothing is begun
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
    """Change variables ({key: value, or None for the suggestion}) in project.yaml. Returns what changed; ValueError on a bad value. One change may bring others onto the
    list, as 2D brings its cells and a culvert its sizes: they may follow in the same call."""
    from ..guide import Draft

    s = sheet(run, program)
    draft = Draft.load(Path(project))
    said = []
    for key, raw in changes.items():
        if raw is None and key in s.astray:
            draft.data["models"][program].pop(key, None)
            said.append(f"{key}: taken out of the project file, where nothing used it")
            continue
        try:
            v = find(s, key)
        except ValueError:
            s = sheet(_changed(run, draft.data), program)
            v = find(s, key)
        name = v.label + (" " if v.label.endswith("?") else ": ")
        if raw is None:
            ST.reset(draft.data, v)
            said.append(f"{name}back to {ST.said(v, v.suggested) if v.shown_suggestion else 'the suggestion'}")
        else:
            x = ST.change(draft.data, v, raw)
            said.append(f"{name}{ST.said(v, x)}" + ("" if v.unsaid or ST.same(x, v.suggested) else " (0 leaves it to OpenEAP)" if v.zero and v.suggested == 0 else f" (suggested {v.shown_suggestion})"))
    draft.save()
    return said


def _changed(run, data: dict):
    """The run with the variables as they stand in this project data, which is not saved yet."""
    from ..project import Models

    new = copy.copy(run)
    new.project = run.project.model_copy(update={"models": Models.model_validate(data.get("models") or {})})
    return new


def find(s: ST.Sheet, key: str) -> ST.Var:
    """A variable by its key, its number on the list or its label."""
    k = str(key).strip()
    if k.isdigit() and 1 <= int(k) <= len(s.vars):
        return s.vars[int(k) - 1]
    for v in s.vars:
        if k.lower() in (v.key.lower(), v.label.lower()):
            return v
    raise ValueError(f"There is no variable '{key}' on the {PROGRAMS[s.program]} list")


@awake()
def run_programs(project: Path, what: str, say: Callable[[str], None] = print, outdir: Optional[Path] = None, offline: bool = False, announce: bool = False, again: bool = False,
                 test: bool = False, to_mile: Optional[float] = None) -> None:
    """Run HEC-HMS, HEC-RAS or both on the project as it stands. announce: first say what will happen and how long it takes. again: also the floods that HEC-RAS has finished with the same
    model (kept_runs). test: the dam of the self-test, whose model is cut short and whose roads are a guess, so at the end only what looks wrong is said and not what a study would have to decide.
    to_mile: first make the HEC-RAS model go down to this river mile, and look so far down the river where nobody has yet.
    Raises HecError when one cannot run, and lengthen.Asks when the river further down brings a question for the user."""
    from . import brought_in, fema_check, fema_model, lengthen, ras_model, timing

    need = _need(what)
    r = open_run(project, outdir, offline)
    _alone(r.outdir)
    why = prepare(r) or (little_room(r) if room(r.outdir, progress.home())[0] < LEAST_MB else "")
    if why:
        raise HecError(why)
    way = None if to_mile is None else lengthen.plan(r, to_mile)
    if way is not None and way.look_mi is None:  # the river is known so far down: only the model changes
        r, way = lengthen.ready(project, way, say, outdir, offline), None
        need = _need(what := lengthen.programs(r, what))
    if way is not None:
        what = "all" if lengthen.hms_ran(r) else what
    elif "ras" in dict(need):  # said before HEC-HMS runs, not after
        from .roads import waiting

        if again:
            ras_model.forget_floods(r)
        s = sheet(r, "ras")
        if waiting(s) and not s.open:
            measure_roads(r, say)
            s = sheet(r, "ras")
        if s.open:
            raise HecError(s.unanswered())
    if announce:
        from ..expert import doctor

        say(ahead_text(r, what, to_mile=way.to_mi if way else None))
        for f in doctor.entered(r):  # before the hours of computing, not after them
            if not f.kept and what in ("all", *f.fixes[0].changes):
                say(f"Look at this first: {f.says} If it is a slip: {f.fixes[0].label}")
    with timed(r, what, say, timing.further(r, what, way.to_mi) if way else None) as p:
        if way is not None:
            p.start(timing.FURTHER)
            r = lengthen.ready(project, way, p, outdir, offline)
            need = _need(what := lengthen.programs(r))
            p(lengthen.said(r))
            for s in timing.steps(r, what):
                p.size(s.key, s.base_s)
        for program, prog in need:
            if program == "ras":
                prog = _ras_for(r, prog)
                if why := _storm_wrong(r):
                    raise HecError(why)
                fema_model.first(r, prog, p)
                compared = fema_model.held(r) or fema_check.by_an_older_one(r)
            r = _run_one(project, r, program, prog, p, outdir, offline)
            if program == "ras" and compared:
                fema_model.again(r, prog, p)
    r.save()
    _look_over(r, say, ("note", "check") if test else ("note",))
    if "ras" in dict(need) and (both := brought_in.beside(r)) is not None:
        say(f"{both.says()} {both.how()}")


def little_room(run) -> str:
    """Said where the disk may fill up while HEC-RAS writes. Two whole trials broke off so, and their last words were about files that nobody could open."""
    from . import kept_runs

    mb, at = room(run.outdir, progress.home())
    if mb >= kept_runs.ROOM_GB * kept_runs.GB / 1e6:
        return ""
    return (f"Only {f'{mb:,.0f} MB' if mb < 1000 else f'{mb / 1000:.1f} GB'} are free on the disk with {at}. HEC-RAS can stop in the middle of a flood when it fills up. Make room there, {kept_runs.ROOM_GB:.0f} GB or more"
            + (", and run again." if mb < LEAST_MB else ". Below that OpenEAP keeps no finished floods either, so a run that is cut off begins at the first one again."))


def _need(what: str) -> list[tuple]:
    """The programs that a run needs. HecError where one of them is not here."""
    from .programs import find_hms, find_ras

    need = ([("hms", find_hms())] if what in ("hms", "all") else []) + ([("ras", find_ras())] if what in ("ras", "all") else [])
    if gone := [p.message() for _, p in need if not p.usable]:
        raise HecError(" ".join(gone))
    return need


def _ras_for(run, prog):
    """HEC-RAS for the model of this project: where several versions are installed, 1D and 2D may not take the same one (programs.suited)."""
    from .programs import suited

    return suited(prog, str(sheet(run, "ras").values()["method"]))


def _run_one(project: Path, r, program: str, prog, say, outdir: Optional[Path], offline: bool):
    """One program on the project. When HEC-RAS loses the solution, OpenEAP may change how it computes, never what it computes, and try again. Returns the run,
    which is a new one when something was changed."""
    from ..expert import doctor
    from . import hms_model, ras_model

    tried = 0
    while True:
        try:
            if program == "hms":
                hms_model.run_model(r, say, prog)
                if why := prepare(r):  # the breach starts from the pool HEC-HMS found
                    raise HecError(why)
            else:
                ras_model.run_model(r, say, prog)
            return r
        except PermissionError as e:
            err = hms_model.held(e, program)
        except HecError as e:
            err = e
        if says := full(r.outdir, progress.home()):  # whatever else it looks like: no other time step helps there
            raise HecError(f"{says} That is most likely why {PROGRAMS[program]} did not finish. Make room on that disk, 3 GB or more, and run again. It had stopped with these words: {err}", err.words, err.program or program) from None
        found = doctor.stopped(r, err, program)
        x = doctor.by_itself(found, tried)
        if x is None:
            raise HecError("\n".join([doctor.said(found, err), *_ours(r, program, prog)]), err.words, err.program or program) from None
        tried += 1
        say(f"{found[0].says} OpenEAP changes how HEC-RAS computes, not the flood that goes in, and runs it again. {x.label}")
        doctor.change(project, r, found[0], x.changes, who="OpenEAP", why=x.effect)
        r = open_run(project, outdir, offline)
        if why := prepare(r):
            raise HecError(why)


def _ours(run, program: str, prog) -> list[str]:
    """What OpenEAP's own trials showed about this version of HEC-RAS with such a model, for a run that it did not get through."""
    from ..expert import versions

    return versions.ours(prog.version, versions.expected(str(sheet(run, "ras").values()["method"]))) if program == "ras" and prog else []


def _storm_wrong(run) -> str:
    """Why HEC-RAS should not start with this flood, as the troubleshooter sees it."""
    from ..expert import doctor

    try:
        return doctor.before_ras(run)
    except Exception:  # noqa: BLE001 - a check that breaks must not stop the work
        return ""


def _look_over(run, say: Callable[[str], None], leave: tuple[str, ...] = ("note",)) -> None:
    """The troubleshooter's look at runs that finished. Finishing is not being right."""
    from ..expert import doctor

    try:
        found = doctor.look(run)
        doctor.ran(run)
    except Exception as e:  # noqa: BLE001 - a check that breaks must not take the results along
        say(f"The results are there, but the check of them did not work ({type(e).__name__}: {e}). Look them over with care.")
        return
    ask = [f for f in found if f.severity not in leave and not f.kept]
    if ask:
        say(f"The runs finished. OpenEAP looked them over and has {len(ask)} thing{'s' if len(ask) > 1 else ''} to ask about: " + "; ".join(f.title for f in ask[:4]) + ("; and more" if len(ask) > 4 else ""))
    else:
        say("The runs finished, and OpenEAP's checks found none of the mistakes that they know. That does not validate the floods: only an official source can, such as FEMA's published model of the river, "
            "a stream gauge or high water marks")


def ahead(run, what: str, changes: Optional[dict] = None, to_mile: Optional[float] = None) -> dict:
    """What the run will do and how long it takes, to say before it starts: see timing.ahead. known: what HEC lists as wrong with the installed version of HEC-RAS
    that touches this model, known_page: HEC's list. ours: what OpenEAP's own trials showed about that version."""
    from . import timing

    out = {**timing.ahead(run, what, changes, to_mile), "room": little_room(run)}
    if what in ("ras", "all"):
        from ..expert import versions
        from .programs import find_ras

        ras, v = _ras_for(run, find_ras()), sheet(run, "ras").values()
        out.update(known=versions.before(ras.version, str(v["method"]), v) if ras.usable else [], known_page=versions.page(ras.version), known_for=f"{ras.name} {ras.version}",
                   ours=versions.ours(ras.version, versions.expected(str(v["method"]))) if ras.usable else [])
    return out


def answer_times(run, v: ST.Var) -> dict[str, str]:
    """{answer: how long the model then takes} for the questions it depends on: 1D or 2D, and the roads."""
    from . import timing

    return timing.of_methods(run) if v.key == "method" else timing.of_roads(run) if v.key == "roads" else {}


@awake()
def measure_roads(run, say: Callable[[str], None] = print, watch: Optional[Callable[[dict], None]] = None) -> list:
    """Measure the banks of the roads below the dam, so that each one can be asked about. Fetches the lidar of the valley where it is not here yet."""
    from . import roads, timing

    p, ok = progress.Progress(timing.road_steps(run), say, watch=watch), False
    if isinstance(say, progress.Bar):
        say.follow(p)
    try:
        p.start("ground")
        out = roads.measure(run, p)
        ok = True
        return out
    finally:
        p.end(ok)


def ahead_text(run, what: str, changes: Optional[dict] = None, to_mile: Optional[float] = None) -> str:
    a = ahead(run, what, changes, to_mile)
    name = ("a look further down the river, then " if to_mile else "") + " and ".join(PROGRAMS[k] for k in PROGRAMS if what in (k, "all"))
    known = [f"HEC lists this about {a['known_for']}:", *(f"  - {x}" for x in a["known"]), f"  Its list: {a['known_page']}"] if a.get("known") else []
    return "\n".join([f"Now the modeling: {name}. It takes {a['total']} on this computer.", *(f"  {i}. {x} ({t})" for i, (x, t) in enumerate(a["steps"], 1)), *filter(None, [a["room"]]), a["note"], *(a.get("ours") or []), *known])


def _alone(outdir: Path) -> None:
    """One OpenEAP at a time computes a project's models. A second one, in another window, would write the model's files anew while HEC-RAS reads them."""
    w = read_kept(Path(outdir) / "hec" / AT_WORK) or {}
    if w and w["pid"] != os.getpid() and (b := born(w["pid"])) and abs(b - w["born"]) < 5:
        raise HecError(f"OpenEAP computes the HEC models of this project in another window already. It began {progress.when(w['began'])}. Wait until it is done or stop it there, then run this again.")


@contextmanager
def timed(run, what: str, say: Callable[[str], None], steps: Optional[list] = None):
    """A Progress over the steps of the run, or over other ones, in the place of `say`. Its state is kept in out/hec/progress.json for the web page."""
    from . import timing

    _alone(run.outdir)
    here = Path(run.outdir) / "hec" / AT_WORK
    here.parent.mkdir(parents=True, exist_ok=True)
    write_text(here, json.dumps({"pid": os.getpid(), "born": born(os.getpid()), "began": time.time()}))
    p = progress.Progress(steps or timing.steps(run, what), say, Path(run.outdir) / "hec" / PROGRESS)
    if isinstance(say, progress.Bar):
        say.follow(p)
    ok = False
    try:
        yield p
        ok = True
    finally:
        p.end(ok)
        take_away(here)


# ------------------------------------------------------------------ in the background, for the web page

_started: dict[str, subprocess.Popen] = {}


def _job(outdir: Path) -> Path:
    return Path(outdir) / "hec" / "job"


def start(project: Path, what: str, outdir: Path, again: bool = False, to_mile: Optional[float] = None) -> None:
    """Run the programs beside the page (run_programs), so that it can be closed meanwhile."""
    _beside(outdir, what, ["models", str(Path(project).resolve()), "--outdir", str(Path(outdir).resolve()), "--run", what, *(["--again"] if again else []),
                           *(["--to-mile", f"{to_mile:g}"] if to_mile else []), *(["--offline"] if os.environ.get("OPENEAP_OFFLINE") else [])])


@awake()
def check_fema(project: Path, say: Callable[[str], None] = print, outdir: Optional[Path] = None, offline: bool = False, model: Optional[tuple[Path, Optional[Path]]] = None, whose: str = "fema") -> dict:
    """The river of the project's HEC-RAS model against FEMA's levels (fema_check.check)."""
    from . import fema_check

    if offline:
        raise HecError("The comparison needs FEMA's flood map from the internet.")
    r, prog = _river_ready(project, outdir, offline)
    return fema_check.check(_let_in(project, r, outdir, offline) if model else r, prog, say, model, whose=whose)


def _river_ready(project: Path, outdir: Optional[Path], offline: bool) -> tuple:
    """The run and HEC-RAS, for FEMA's flood through the river of the model."""
    from . import fema_check

    prog = dict(_need("ras"))["ras"]
    r = open_run(project, outdir, offline)
    _alone(r.outdir)
    if why := prepare(r):
        raise HecError(why)
    with fema_check.as_in_the_study(r):  # its roads are open, whatever the project says about them or has not said yet
        s = sheet(r, "ras")
    if s.open:
        raise HecError(s.unanswered())
    return r, _ras_for(r, prog)


def _let_in(project: Path, r, outdir: Optional[Path], offline: bool):
    """The run with the river's own model let in (river_model on the HEC-RAS list): whoever gives one or takes the one that was found wants it."""
    from . import their_model

    if their_model.let_in(r):
        return r
    edit(project, r, "ras", {"river_model": None})
    r = open_run(project, outdir, offline)
    if why := prepare(r):
        raise HecError(why)
    return r


@awake()
def find_fema(project: Path, say: Callable[[str], None] = print, outdir: Optional[Path] = None, offline: bool = False) -> dict:
    """Look for FEMA's own HEC-RAS model of the river (fema_model.find). The project stays as it is."""
    from . import fema_model

    if offline:
        raise HecError("The search needs FEMA's Engineering Library on the internet.")
    r, prog = _river_ready(project, outdir, offline)
    return fema_model.find(r, prog, say)


@awake()
def take_fema(project: Path, say: Callable[[str], None] = print, outdir: Optional[Path] = None, offline: bool = False) -> dict:
    """Put the FEMA model that the search has found into the project, after the user's yes, and hold the river against FEMA's levels again, as it is in the model now."""
    from . import fema_check, fema_model, level

    r, prog = _river_ready(project, outdir, offline)
    r = _let_in(project, r, outdir, offline)
    fema_model.take(r)
    level.keep_whose(r, level.FEMAS)
    return fema_check.check(r, prog, say, study=fema_model.kept_study(r))


def ahead_of_inputs(run) -> str:
    """What the input tests will compute and how long that takes, for the user before they start."""
    from . import input_tests, timing

    todo = input_tests.tests(run)
    return (f"HEC-RAS computes the breach floods {input_tests.how_many(todo)} times in 1D: once with your values, and with a low and a high value of {len(todo)} inputs. "
            f"One time takes {timing.of_methods(run)['1d']} on this computer. Your project and its results stay as they are.")


def test_inputs(project: Path, say: Callable[[str], None] = print, outdir: Optional[Path] = None, offline: bool = False, agreed: Callable[[str], bool] = lambda words: True) -> Optional[dict]:
    """How much each input moves the flood (input_tests.check). agreed: hears how many runs there will be and how long they take, and says whether to start."""
    from . import input_tests
    from .programs import suited

    prog = dict(_need("ras"))["ras"]
    r = open_run(project, outdir, offline)
    _alone(r.outdir)
    if why := prepare(r):
        raise HecError(why)
    if (s := sheet(r, "ras")).open:
        raise HecError(s.unanswered())
    if not agreed(ahead_of_inputs(r)):
        return None
    return input_tests.check(r, suited(prog, "1d"), say)


def start_fema(project: Path, outdir: Path, model: Optional[tuple[Path, Optional[Path]]] = None, whose: str = "fema", way: str = "") -> None:
    """The same beside the page. whose: "yours" for a model of the user's own. way: "find" to look for FEMA's own model, "take" to put the one that was found into the project."""
    _beside(outdir, "fema", ["fema-check", str(Path(project).resolve()), "--outdir", str(Path(outdir).resolve()), *([f"--{way}"] if way else []), *(["--geometry", str(model[0])] if model else []),
                              *(["--flows", str(model[1])] if model and model[1] else []), *(["--mine"] if model and whose == "yours" else [])])


def start_inputs(project: Path, outdir: Path) -> None:
    """The input tests beside the page, which has said how long they take."""
    _beside(outdir, "inputs", ["input-tests", str(Path(project).resolve()), "--outdir", str(Path(outdir).resolve()), "--yes"])


def start_test(folder: Path) -> None:
    """The self-test beside the page. state(folder / "out") says how far it is, like that of any run."""
    _beside(Path(folder) / "out", "test", ["selftest", str(Path(folder).resolve())])


def _beside(outdir: Path, what: str, words: list[str]) -> None:
    """A command of OpenEAP in a process of its own. It writes done.json at its end (--done-file)."""
    j = _job(outdir)
    j.mkdir(parents=True, exist_ok=True)
    if state(outdir)["running"]:
        raise HecError("HEC-HMS or HEC-RAS is already running for this project.")
    (j / "done.json").unlink(missing_ok=True)
    (j.parent / PROGRESS).unlink(missing_ok=True)
    flags = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if sys.platform == "win32" else {"start_new_session": True}
    with open(j / "log.txt", "w", encoding="utf-8") as log:
        p = subprocess.Popen([sys.executable, "-u", "-X", "utf8", "-m", "openeap.cli", *words, "--done-file", str((j / "done.json").resolve())], stdout=log, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, **flags)
    _started[str(j.resolve())] = p
    write_text(j / "job.json", json.dumps({"pid": p.pid, "what": what, "started": time.time()}))


def _alive(j: Path, job: dict) -> bool:
    """Whether the run still goes on. The page may have been started again since, or the computer."""
    p = _started.get(str(j.resolve()))
    return p.poll() is None if p is not None else abs(born(int(job["pid"])) - job["started"]) < 60.0


KEEPS = ("ras", "all", "test")  # what goes on where it stopped
GOES_ON = " OpenEAP keeps every flood that HEC-RAS had finished, so run it again and it goes on from there."


def _cut_off(j: Path, job: dict, lines: list[str]) -> str:
    """What to say about a run that is gone and left no word at its end."""
    last = max([job["started"], *(f.stat().st_mtime for f in (j / "log.txt", j.parent / PROGRESS) if f.exists())])
    why = "because the computer was started again" if started() > last else "without a word: somebody or something ended it, or the computer was switched off"
    said = f" It said last: {lines[-1]}." if lines else ""
    return f"It was cut off {progress.when(last)}, {why}.{said}{GOES_ON if job['what'] in KEEPS else ' Run it again.'}"


def state(outdir: Path) -> dict:
    """{what, running, ok, minutes, lines, error, asks, progress} of the last run started from the page. asks: when it stopped to wait for an answer, None where it did not. progress: see progress.look, None before it
    is known."""
    j = _job(outdir)
    try:
        job = json.loads((j / "job.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"what": None, "running": False, "ok": None, "minutes": 0.0, "lines": [], "error": "", "asks": None, "progress": None}
    lines = [x for x in (j / "log.txt").read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()] if (j / "log.txt").exists() else []
    out = {"what": job["what"], "running": False, "ok": None, "minutes": 0.0, "lines": lines, "error": "", "asks": None, "progress": progress.read(j.parent / PROGRESS)}
    if (j / "done.json").exists():
        try:
            d = json.loads((j / "done.json").read_text(encoding="utf-8"))
            return {**out, "ok": d["ok"], "error": d.get("error", ""), "asks": d["ended"] if d.get("asks") else None, "minutes": (d["ended"] - job["started"]) / 60}
        except (OSError, ValueError, KeyError):
            pass
    if _alive(j, job):
        return {**out, "running": True, "minutes": (time.time() - job["started"]) / 60}
    return {**out, "ok": False, "error": _cut_off(j, job, lines)}


def forget(outdir: Path) -> None:
    """Put away how the last run started from the page ended. What it computed stays."""
    for name in ("job.json", "done.json"):
        take_away(_job(outdir) / name)


def stop(outdir: Path) -> None:
    """Stop the run started from the page, with the HEC programs under it."""
    j = _job(outdir)
    try:
        job = json.loads((j / "job.json").read_text(encoding="utf-8"))
        pid, on = int(job["pid"]), _alive(j, job)
    except (OSError, ValueError, KeyError):
        return
    if not on:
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
    write_text(j / "done.json", json.dumps({"ok": False, "error": "Stopped." + GOES_ON * (job["what"] in KEEPS), "ended": time.time()}))
