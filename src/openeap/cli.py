"""OpenEAP command line."""

from __future__ import annotations

import json
import os
import sys
from datetime import date
from pathlib import Path

import click
import requests

from . import DISCLAIMER, __version__, mistakes, net
from .expert import talk as _talk
from .expert import terminal as _expert
from .guide.dams_terminal import NUMBER
from .guide.dams_terminal import dams_command as _dams
from .hec.hms_model import HecError
from .hec.selftest import selftest_command as _selftest
from .pipeline import STAGES, Run, _said, run_stages
from .plain import Said, slip_of_place, to_yaml, write_text
from .progress import Bar, over, total
from .project import Project, ProjectFile, read_project

ICON = {"PASS": "✓", "WARN": "!", "FAIL": "✗", "SIGNOFF": "✎", "INFO": "·"}
COLOR = {"PASS": "green", "WARN": "yellow", "FAIL": "red", "SIGNOFF": "cyan", "INFO": "white"}


for _out in (sys.stdout, sys.stderr):  # Windows writes to a file in its own code page, which lacks some of the signs used here
    if hasattr(_out, "reconfigure"):
        _out.reconfigure(errors="replace")


def _print_report(rep, log, verbose=False):
    click.secho(f"\n== Gate: {rep.stage} ==  {rep.summary()}", bold=True)
    for c in rep.checks:
        s = c.status.value
        if s in ("PASS", "INFO") and not verbose:
            continue
        done = log.approved(c.id, c.value) if s in ("WARN", "SIGNOFF") else False
        tag = " [signed off]" if done else ""
        click.secho(f"  {ICON[s]} {s:<7} {c.id}{tag}", fg=COLOR[s])
        click.echo(f"      {c.message}")
    state = "OPEN" if rep.is_open(log) else "CLOSED"
    click.secho(f"  gate {state}", fg="green" if state == "OPEN" else "red", bold=True)


def _make_run(project, outdir, offline, limits=None):
    from .gates import load_limits

    p = Project.load(project)
    return Run(p, Path(outdir or Path(p.root) / "out"), limits=load_limits(limits), offline=offline)


def _up_to_date(project, ev=None) -> bool:
    """What OpenEAP has filled in follows the look-up and the rules of this version, before HEC computes with it. The setup page does so each time it opens: floods that were
    computed here with older values would be out of date from then on."""
    from .guide import Draft
    from .guide.engine import follow
    from .research.collect import COLLECTOR_VERSION

    draft = Draft.load(project)
    ev = ev or draft.evidence()
    if ev is not None and 0 < ev.collector < COLLECTOR_VERSION:
        click.secho("An older OpenEAP looked this dam up. This one finds more in the same sources, and reads some of them in another way. Look it up again before HEC computes, "
                    f"or the floods will be out of date afterwards: openeap research {project}", fg="yellow")
    filled = follow(draft, ev)
    if filled:
        click.echo("\nBrought up to date in the project:\n" + "\n".join(f"  ✓ {x}" for x in filled))
    return bool(filled)


class Commands(click.Group):
    """The commands. What goes wrong is said in words, where Python would print the lines at which it stopped."""

    def invoke(self, ctx):
        try:
            return super().invoke(ctx)
        except (Said, HecError) as e:
            raise click.ClickException(str(e)) from None
        except requests.RequestException as e:
            why = net.in_words(e)
            raise click.ClickException(f"{why[:1].upper()}{why[1:]}. What was downloaded before still works with --offline.") from None
        except (click.exceptions.Exit, click.Abort, click.ClickException):
            raise
        except Exception as e:
            raise click.ClickException(mistakes.own(e, f"openeap {ctx.invoked_subcommand}")) from None


@click.group(cls=Commands)
@click.version_option(__version__)
def main():
    """OpenEAP: drafting of dam Emergency Action Plans (FEMA P-64), checked at every stage."""


for _c in (_expert.doctor_command, _expert.check_run, _expert.explain_command, _talk.ask_command, _talk.ai_command, _dams, _selftest):
    main.add_command(_c)


@main.command()
@click.option("--nid", "nid_id", required=True, help="NID ID, e.g. MD00046")
@click.option("-o", "--output", default="project.yaml", type=click.Path())
@click.option("--radius", default=10.0, help="radius (mi) for the nearby-dams query")
def init(nid_id, output, radius):
    """Create a starter project from the public NID record."""
    from .data import nid
    from .guide import Draft

    out = Path(output)
    inputs = out.parent / "inputs"
    draft = Draft.from_nid(out, nid_id)
    notes = draft.data["project"].get("notes", [])
    try:
        near = nid.query_nearby(draft.get("dam.latitude"), draft.get("dam.longitude"), radius)
        write_text(inputs / "nearby_dams.json", json.dumps(near, indent=2))
    except Exception as e:  # network optional
        notes.append(f"nearby-dams query failed: {e}")
    draft.save()
    click.echo(f"wrote {out}")
    for n in notes:
        click.echo(f"  note: {n}")
    click.echo(f"Next: `openeap setup {out}` walks you through what is still needed.")


@main.command()
@click.argument("project", type=click.Path(), default="project.yaml")
@click.option("--nid", "nid_id", help="start a new project from this NID ID")
@click.option("--name", help="dam name (new project without an NID ID)")
@click.option("--lat", type=NUMBER, help="latitude of the crest center")
@click.option("--lon", type=NUMBER, help="longitude of the crest center (negative in the U.S.)")
@click.option("--ai", type=click.Choice(["none", "ollama", "claude"]), default="none", show_default=True,
              help="optional AI helper: a local open-source model through Ollama, or Claude")
@click.option("--model", help="model name for the AI helper (Ollama: any installed model; default the first one)")
@click.option("--research/--no-research", default=None, help="look the dam up in official sources first")
def setup(project, nid_id, name, lat, lon, ai, model, research):
    """Guided setup: asks for each input OpenEAP needs, explains why, reads your files,
    and says what it will assume or calculate for anything you don't have."""
    from .guide.terminal import run_terminal

    if lat is not None and lon is not None and (says := slip_of_place(lat, lon)):
        raise click.BadParameter(f"{says}.", param_hint="--lat, --lon")
    run_terminal(Path(project), nid_id, name, lat, lon, ai, model, research)


@main.command()
@click.argument("project", type=ProjectFile(exists=True))
@click.option("-o", "--outdir", type=click.Path())
@click.option("--offline", is_flag=True, envvar="OPENEAP_OFFLINE", help="never call public web services")
@click.option("--limits", type=click.Path(exists=True), help="custom gate_limits.yaml")
@click.option("--through", type=click.Choice(STAGES), help="run every stage even if a gate is closed, up to this stage")
@click.option("-v", "--verbose", is_flag=True)
def run(project, outdir, offline, limits, through, verbose):
    """Run the deterministic pipeline; stop at the first closed gate."""
    r = _make_run(project, outdir, offline, limits)
    with Bar(sys.stdout if sys.stdout.isatty() else None) as bar:
        reps = run_stages(r, STAGES[: STAGES.index(through) + 1] if through else STAGES, not through, say=bar)
    for rep in reps:
        _print_report(rep, r.signoffs, verbose)
    from .hec import hms, ras

    if "breach" in r.reports:
        files = hms.write_setup(r, r.outdir / "hec") + ras.write_setup(r, r.outdir / "hec")
        click.echo(f"\nHEC setup sheets: {', '.join(f.name for f in files)}" + (". None for HEC-HMS yet: the design flood cannot be computed" if r.record.get("sdf.peak_inflow_cfs") is None else ""))
        if not r.cache.get("ras"):
            click.echo(f"Next: `openeap models {project}` shows every HEC-HMS and HEC-RAS variable and runs both programs.")
    if "eap_files" in r.cache:
        click.echo(f"Draft EAP: {r.cache['eap_files']['docx']}")
        if r.cache.get("eap_said"):
            click.echo(r.cache["eap_said"])
    click.echo(f"Calculation record: {r.outdir / 'calc_record.json'}")
    click.secho(DISCLAIMER, fg="red")


def _print_programs() -> bool:
    from .hec.programs import find_all
    from .hec.selftest import untried
    from .hec.session import INTRO

    click.echo(INTRO)
    programs = find_all()
    for p in programs:
        click.secho(f"  {'✓' if p.usable else '✗'} {p.message()}", fg="green" if p.usable else "red")
    if says := untried(programs):
        click.echo(says)
    return all(p.usable for p in programs)


def _print_sheet(s, advanced: bool = True) -> None:
    from .hec.session import PROGRAMS

    click.secho(f"\n== {PROGRAMS[s.program]}: the variables OpenEAP will use ==", bold=True)
    group = None
    for i, v in enumerate(s.vars, 1):
        if v.advanced and not advanced:
            continue
        if v.group != group:
            group = v.group
            click.secho(f"\n{group}", bold=True)
        units = f" {v.units}" if v.units else ""
        click.secho(f"  {i:>3}. {v.label}: {v.shown or 'not set'}{units}" + ("   (not answered yet; this is the suggestion)" if v in s.open else
                                                                                  f"   (your answer; {v.shown_suggestion} until somebody answers)" if v.changed and v.unsaid else
                                                                                  f"   (you chose it; suggested {v.shown_suggestion}{units})" if v.changed and v.ask else
                                                                                  f"   (you changed it; suggested {v.shown_suggestion}{units})" if v.changed else ""),
                    fg="cyan" if v.changed else None)
        click.echo(f"       {v.why}" + (f" Choices: {'; '.join(map(str, v.choices.values()))}." if v.kind == "choice" else ""))


def _ask(v, run) -> str:
    """A choice that OpenEAP does not make for the user."""
    from .hec.session import answer_times

    click.secho(f"\n{v.label}", bold=True)
    times = answer_times(run, v)
    for k, words in v.choices.items():
        click.echo(f"  {k}: {words}" + (f", takes {times[k]} on this computer" if k in times else "") + ("  (OpenEAP suggests this one)" if k == v.suggested else ""))
    click.echo(f"  {v.why}")
    return click.prompt("Your choice", type=click.Choice([str(k) for k in v.choices], case_sensitive=False))


@main.command()
@click.argument("project", type=ProjectFile(exists=True))
@click.option("-o", "--outdir", type=click.Path())
@click.option("--offline", is_flag=True, envvar="OPENEAP_OFFLINE", help="never call public web services")
@click.option("--list", "show", type=click.Choice(["hms", "ras"]), help="only show the variable list of one program")
@click.option("--set", "sets", multiple=True, metavar="PROGRAM:NAME=VALUE", help="change a variable, e.g. --set ras:cell_ft=75 (repeatable)")
@click.option("--reset", "resets", multiple=True, metavar="PROGRAM:NAME", help="back to OpenEAP's suggestion (repeatable)")
@click.option("--run", "what", type=click.Choice(["hms", "ras", "all"]), help="run without questions")
@click.option("--again", is_flag=True, help="with --run: compute every flood again, also those that HEC-RAS has finished with the same model")
@click.option("--to-mile", type=click.FloatRange(0.25, 100), help="model the river down to this mile and run it, after a look further down the river where that is needed")
@click.option("--own", is_flag=True, help="let the plan and the maps go by the floods that OpenEAP has computed, where the project has the results of another model too")
@click.option("--done-file", type=click.Path(), hidden=True)
def models(project, outdir, offline, show, sets, resets, what, again, to_mile, own, done_file):
    """HEC-HMS and HEC-RAS: look over every variable, change what you want, and let OpenEAP run them.

    With no options it goes through both programs: the list first, your changes, then the run."""
    import time

    from . import road_terminal
    from .expert.terminal import slips
    from .hec import brought_in
    from .hec import session as HS
    from .hec.lengthen import Asks
    from .hec.roads import waiting

    if own:
        click.echo(brought_in.take_own(Path(project)))
        if not (sets or resets or show or what or to_mile):
            return
    out = Path(outdir or Path(Project.load(project).root) / "out")
    _up_to_date(project)

    def fresh():
        r = HS.open_run(project, out, offline)
        why = HS.prepare(r)
        if why:
            raise click.ClickException(why)
        return r

    try:
        for item in [(*x.split(":", 1), "set") for x in sets] + [(*x.split(":", 1), "reset") for x in resets]:
            if len(item) != 3 or item[0] not in HS.PROGRAMS or (item[2] == "set" and "=" not in item[1]):
                raise click.ClickException("Write a change as hms:name=value or ras:name=value")
            k, _, val = item[1].partition("=")
            click.echo("\n".join(HS.edit(Path(project), fresh(), item[0], {k: val if item[2] == "set" else None})))
        if sets or show:
            r = fresh()
            if show:
                _print_sheet(HS.sheet(r, show))
            for program in HS.PROGRAMS:
                if program in {show, *(x.split(":", 1)[0] for x in sets)}:
                    slips(Path(project), r, program, ask_user=False)
        if what or to_mile:
            with Bar(sys.stdout) as bar:
                HS.run_programs(Path(project), what or "ras", bar, out, offline, announce=True, again=again, to_mile=to_mile)
            click.echo("Done.")
        if done_file:
            write_text(done_file, json.dumps({"ok": True, "ended": time.time()}))
        if sets or resets or show or what or to_mile:
            return
        ready = _print_programs()
        for program in HS.PROGRAMS:
            looked = False
            while True:
                s = HS.sheet(fresh(), program)
                first = [v for v in s.open if not road_terminal.is_road(v)][:1]  # the rest of the list depends on the answer
                if first:
                    click.secho("\n".join(HS.edit(Path(project), fresh(), program, {v.key: _ask(v, s.run) for v in first})), fg="cyan")
                    continue
                if waiting(s):
                    with Bar(sys.stdout) as bar:
                        HS.measure_roads(s.run, bar)
                    continue
                if s.open:
                    road_terminal.ask(Path(project), fresh)
                    continue
                _print_sheet(s, advanced=False)
                if not looked:  # what was typed into the project file itself
                    looked = True
                    if slips(Path(project), s.run, program):
                        continue
                more = sum(v.advanced for v in s.vars)
                click.echo(f"\n{more} more settings are at the program's own defaults: `openeap models {project} --list {program}` shows them." if more else "")
                a = click.prompt("Type 'number=value' to change a line, 'number=' for the suggestion, or press Enter to go on", default="", show_default=False)
                if not a.strip():
                    break
                k, eq, val = a.partition("=")
                try:
                    if not eq:
                        raise ValueError("write it as number=value")
                    click.secho("\n".join(HS.edit(Path(project), fresh(), program, {k.strip(): val.strip() or None})), fg="cyan")
                    slips(Path(project), fresh(), program)
                except ValueError as e:
                    click.secho(str(e), fg="red")
            if not ready:
                click.secho(f"{HS.PROGRAMS[program]} was not run: install what is missing first.", fg="yellow")
                continue
            click.echo("\n" + HS.ahead_text(s.run, program))
            if click.confirm(f"Run {HS.PROGRAMS[program]} now?", default=True):
                with Bar(sys.stdout) as bar:
                    HS.run_programs(Path(project), program, bar, out, offline)
    except (HecError, ValueError) as e:
        if done_file:
            write_text(done_file, json.dumps({"ok": False, "error": str(e), "asks": isinstance(e, Asks), "ended": time.time()}))
        raise click.ClickException(str(e)) from None
    except Exception as e:
        if done_file:
            write_text(done_file, json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}", "ended": time.time()}))
        raise


@main.command("input-tests")
@click.argument("project", type=ProjectFile(exists=True))
@click.option("-o", "--outdir", type=click.Path())
@click.option("--offline", is_flag=True, envvar="OPENEAP_OFFLINE", help="never call public web services")
@click.option("--yes", is_flag=True, help="start without asking")
@click.option("--done-file", type=click.Path(), hidden=True)
def input_tests(project, outdir, offline, yes, done_file):
    """Which input moves the breach flood most.

    OpenEAP changes one input at a time to a low and a high value (roughness, width and time of the breach, volume of the reservoir, slope at the lower end), runs HEC-RAS in 1D and ranks them.
    Your project and its results stay as they are."""
    import time

    from .hec import input_tests as IT
    from .hec import session as HS

    def agreed(words: str) -> bool:
        click.echo(words)
        return yes or click.confirm("Start now?")

    try:
        with Bar(sys.stdout) as bar:
            d = HS.test_inputs(Path(project), bar, Path(outdir) if outdir else None, offline, agreed)
        if d is not None:
            click.echo(IT.in_words(d))
        if done_file:
            write_text(done_file, json.dumps({"ok": True, "ended": time.time()}))
    except (HecError, ValueError) as e:
        if done_file:
            write_text(done_file, json.dumps({"ok": False, "error": str(e), "ended": time.time()}))
        raise click.ClickException(str(e)) from None
    except Exception as e:
        if done_file:
            write_text(done_file, json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}", "ended": time.time()}))
        raise


@main.command("eap-text")
@click.argument("project", type=ProjectFile(exists=True))
@click.option("-o", "--outdir", type=click.Path())
@click.option("--offline", is_flag=True, envvar="OPENEAP_OFFLINE", help="never call public web services")
@click.option("--install", type=click.Path(exists=True, dir_okay=False), help="the EAP writer's model file (.gguf). It goes to the Ollama on this computer, once")
def eap_text(project, outdir, offline, install):
    """Let the EAP writer write the plan's running text.

    It is a small open AI model that runs on this computer through Ollama. A program holds every text against the project's numbers, and where it finds something the plan keeps OpenEAP's own wording.
    About 15 to 20 texts, most of a minute each without a graphics card. They are kept, and only written again when their facts change."""
    from .eap import writer

    try:
        if install:
            click.echo("Giving the model to Ollama...")
            writer.install(Path(install))
        if not writer.there():
            raise RuntimeError("The EAP writer is not on this computer, or Ollama is not running. OpenEAP writes the plan without it. With its model file: openeap eap-text project.yaml --install <file.gguf>.")
        r = _make_run(project, outdir, offline)
        with Bar(sys.stdout if sys.stdout.isatty() else None) as bar:
            run_stages(r, STAGES[:-1], say=bar)
        for what, why in writer.write(r, lambda share, words: click.echo(f"  {share:4.0%}  {words}")):
            click.echo(f"  Not used: {what}. {why}")
        with Bar(sys.stdout if sys.stdout.isatty() else None) as bar:
            run_stages(r, STAGES[-1:], say=bar)
    except (RuntimeError, OSError) as e:
        raise click.ClickException(str(e)) from None
    click.echo(next((c.message for c in r.reports["eap"].checks if c.id == "eap.writer"), "No text of the EAP writer is in the plan."))
    click.echo(f"Draft EAP: {r.cache['eap_files']['docx']}")


@main.command("fema-check")
@click.argument("project", type=ProjectFile(exists=True))
@click.option("-o", "--outdir", type=click.Path())
@click.option("--offline", is_flag=True, envvar="OPENEAP_OFFLINE", help="never call public web services")
@click.option("--geometry", type=click.Path(exists=True, dir_okay=False), help="the geometry file of FEMA's own HEC-RAS model of this river (.g01). Its sections, bridges and roughness then become part of your model, in 2D its channel and its bridges")
@click.option("--flows", type=click.Path(exists=True, dir_okay=False), help="the steady flow file that belongs to it (.f01)")
@click.option("--mine", is_flag=True, help="the model is your own and not FEMA's. It needs no flow file: FEMA's published flow goes through it")
@click.option("--find", is_flag=True, help="look for FEMA's own HEC-RAS model of this river in FEMA's Engineering Library and send FEMA's 100-year flow through it. OpenEAP asks before it takes it into your model")
@click.option("--take", is_flag=True, help="take the sections, bridges and roughness of the model that --find has found into your model, in 2D its channel and its bridges")
@click.option("--done-file", type=click.Path(), hidden=True)
def fema_check(project, outdir, offline, geometry, flows, mine, find, take, done_file):
    """Compare the river of your HEC-RAS model with FEMA's levels.

    OpenEAP sends FEMA's 100-year flow through it, with the dam intact and the roads open. The river in the model may be called validated only where it comes within half a foot at 80% of FEMA's sections or more.
    In 1D it takes a few minutes, in 2D half an hour to two hours."""
    import time

    from .gates import load_limits
    from .hec import fema_check as F
    from .hec import fema_model as FM
    from .hec import session as HS

    out, limits = Path(outdir) if outdir else None, load_limits()["fema_validation"]
    try:
        if flows and not geometry or geometry and not flows and not mine:
            raise HecError("FEMA's model needs both files: --geometry and --flows.")
        if find:
            with Bar(sys.stdout) as bar:
                found = HS.find_fema(Path(project), bar, out, offline)
            click.echo(FM.in_words(found, limits))
            b = FM.best(found)
            take = b is not None and b["validated"] and not done_file and click.confirm("Take the sections, bridges and roughness of FEMA's model into your model?")
        if take or not find:
            with Bar(sys.stdout) as bar:
                d = HS.take_fema(Path(project), bar, out, offline) if take else HS.check_fema(Path(project), bar, out, offline, (Path(geometry), Path(flows) if flows else None) if geometry else None, "yours" if mine else "fema")
            click.echo(F.in_words(d, limits) + " " + F.rule(limits))
        if done_file:
            write_text(done_file, json.dumps({"ok": True, "ended": time.time()}))
    except (HecError, ValueError) as e:
        if done_file:
            write_text(done_file, json.dumps({"ok": False, "error": str(e), "ended": time.time()}))
        raise click.ClickException(str(e)) from None
    except Exception as e:
        if done_file:
            write_text(done_file, json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}", "ended": time.time()}))
        raise


@main.command()
@click.argument("project", type=ProjectFile(exists=True))
@click.option("-o", "--outdir", type=click.Path())
@click.option("--offline", is_flag=True, envvar="OPENEAP_OFFLINE")
@click.option("--engineer", prompt="Engineer name (as it will appear in the sign-off log)")
def review(project, outdir, offline, engineer):
    """Walk through every open WARN / SIGNOFF item and record your decision."""
    from .pipeline import STAGE_FUNCS

    r = _make_run(project, outdir, offline)
    for s in STAGES:
        rep = STAGE_FUNCS[s](r)
        pending = [c for c in rep.needs_signoff() if not r.signoffs.approved(c.id, c.value)]
        if rep.failures:
            _print_report(rep, r.signoffs)
            click.secho(f"Fix the FAIL items in '{s}' before reviewing later stages.", fg="red")
            break
        for c in pending:
            click.secho(f"\n[{s}] {c.status.value} {c.id}", fg=COLOR[c.status.value], bold=True)
            click.echo(f"  {c.message}")
            if c.reference:
                click.echo(f"  reference: {c.reference}")
            if was := r.signoffs.lapsed(c):
                click.echo(f"  {was}")
            choice = click.prompt("  approve / reject / skip", type=click.Choice(["a", "r", "s"]), default="s")
            if choice == "s":
                continue
            note = click.prompt("  note", default="", show_default=False)
            r.signoffs.record(c.id, "approve" if choice == "a" else "reject", engineer, note, c.value)
        if not rep.is_open(r.signoffs):
            click.secho(f"Gate '{s}' is still closed.", fg="yellow")
            break
    r.save()


@main.command()
@click.argument("project", type=ProjectFile(exists=True))
@click.argument("check_id")
@click.option("--engineer", required=True)
@click.option("--reject", is_flag=True)
@click.option("--note", default="")
@click.option("--value", default=None, help="the value being approved, where it is not the one in the gate report of the last run; the approval goes stale if it changes")
@click.option("-o", "--outdir", type=click.Path(), help="the folder of the run, where it is not the project's own out/")
def signoff(project, check_id, engineer, reject, note, value, outdir):
    """Record a sign-off for one check (non-interactive)."""
    from .gates import SignoffLog, find_check

    p = Project.load(project)
    log = SignoffLog(Path(p.root) / "signoffs.yaml")
    c = find_check(Path(outdir or Path(p.root) / "out") / "gate_report.json", check_id)
    rec = log.record(check_id, "reject" if reject else "approve", engineer, note, c["value"] if value is None else value)
    click.echo(f"recorded: {rec}")


@main.command()
@click.argument("project", type=ProjectFile(exists=True))
@click.option("-o", "--outdir", type=click.Path())
@click.option("--offline", is_flag=True, envvar="OPENEAP_OFFLINE")
@click.option("--model", default="claude-opus-5-5", show_default=True)
@click.option("--effort", default="high", type=click.Choice(["low", "medium", "high", "xhigh", "max"]), show_default=True)
@click.option("--skip-research", is_flag=True, help="do not run the research agent first")
def agent(project, outdir, offline, model, effort, skip_research):
    """Run the Claude agent: it drives the stages, explains findings, asks you for sign-offs,
    and writes the EAP narrative under the number-provenance check."""
    from .agent import EAPAgent, cli_signoff_prompt, cli_variables_prompt

    _up_to_date(project)
    r = _make_run(project, outdir, offline)
    if not r.evidence().facts and not offline and not skip_research:
        from .research.agent import ResearchAgent

        click.secho("Stage 0: research (official sources and web search)", bold=True)
        click.echo(ResearchAgent(r, model=model, effort=effort).run(printer=click.echo))
    _print_programs()
    ag = EAPAgent(r, signoff_callback=cli_signoff_prompt, model=model, effort=effort, variables_callback=cli_variables_prompt, project_file=Path(project),
                  stream=sys.stdout)
    final = ag.run(printer=lambda s: click.echo(s))
    click.echo("\n" + final)


@main.command()
@click.argument("project", type=ProjectFile(exists=True))
@click.option("--miles", type=click.FloatRange(1, 100), help="how far down the river to look from now on (15 miles unless you change it)")
@click.option("--agent", "use_agent", is_flag=True, help="also let Claude search the web (needs openeap[agent] and an API key)")
@click.option("--model", default="claude-opus-5-5", show_default=True)
@click.option("--effort", default="high", type=click.Choice(["low", "medium", "high", "xhigh", "max"]), show_default=True)
def research(project, miles, use_agent, model, effort):
    """Stage 0: collect cited facts from official sources (and the web with --agent)."""
    from .guide import Draft
    from .research.collect import ahead, collect, derive_proposals

    if miles:
        draft = Draft.load(project)
        draft.record("reach_mi", miles, "user: entered with openeap research --miles")
        draft.save()
    r = _make_run(project, None, offline=False)
    ev = r.evidence()
    if use_agent:
        from .research.agent import ResearchAgent

        final = ResearchAgent(r, model=model, effort=effort).run(printer=click.echo)
        click.echo("\n" + final)
    else:
        click.echo(f"Collecting from official sources ({total(ahead())}):")
        with Bar(sys.stdout) as bar, over(ahead(), bar) as p:
            collect(r.project, ev, printer=p)
        ev.save()
        if _up_to_date(project, ev):
            r = _make_run(project, None, offline=False)
        derive_proposals(r.project, ev)
        ev.save()
    click.echo(f"\n{len(ev.facts)} facts, {len(ev.proposals)} proposed updates -> {ev.path}")
    from .pipeline import stage_research

    _print_report(stage_research(r), r.signoffs, verbose=True)


@main.command("apply-research")
@click.argument("project", type=ProjectFile(exists=True))
def apply_research(project):
    """Apply proposed project updates that an engineer approved in the research gate."""
    import shutil

    from types import SimpleNamespace

    from .intake import place_spillway, spillway_source
    from .research import reservoir
    from .research.evidence import set_dotted
    from .spillway import way

    def source(pr) -> str:
        f = next((f for k in pr.fact_keys for f in ev.get(k)), None)
        if f is None:
            return ""
        says = reservoir.source(f, pr.reason.partition("Below the lake: ")[2].rstrip(".")) if pr.field == "dam.stage_storage" else f.source
        return f"research: {says}, {f.url} (accepted {date.today().isoformat()})"

    r = _make_run(project, None, offline=True)
    ev = r.evidence()
    data = read_project(project)
    applied = []
    for pr in ev.proposals:
        v = pr.value if not isinstance(pr.value, list) else ";".join(map(str, pr.value))
        if r.signoffs.approved(pr.id, v):
            set_dotted(data, pr.field, pr.value)
            if source(pr):
                data.setdefault("input_sources", {})[pr.field] = source(pr)
            applied.append(_said(pr.field, pr.value))
    if not applied:
        click.echo("No approved proposals to apply.")
        return
    dam = data.get("dam") or {}
    moved = place_spillway(dam, way(ev, SimpleNamespace(**dam), data.get("datum_offset_ft")))
    applied += [moved] if moved else []
    spillway_source(data)
    shutil.copy(project, str(project) + ".bak")
    write_text(project, to_yaml(data, allow_unicode=True))
    click.echo(f"Applied (backup at {project}.bak):")
    for a in applied:
        click.echo(f"  {a}")


@main.command()
@click.option("--port", default=8501)
@click.option("--open", "show", is_flag=True, help="Open the page in the browser, or the one that runs already.")
def ui(port, show):
    """Launch the web UI (needs `pip install openeap[ui]`)."""
    import importlib.util
    import subprocess

    from . import page

    if importlib.util.find_spec("streamlit") is None:
        raise click.ClickException('The page needs some more packages. In the folder of OpenEAP, type: pip install -e ".[ui]"')
    there = page.running() if show else None
    if there and there["old"]:
        raise click.ClickException("OpenEAP still runs in another window, with the version from before the update. Close that window, and start OpenEAP again.")
    if there:
        click.echo(f"OpenEAP runs already in another window: http://localhost:{there['port']}")
        page.show(there["port"])
        return
    asked, port = port, next((p for p in range(port, port + 20) if not page.answers(p)), port)
    if port != asked:
        click.echo(f"Something answers at port {asked} already, perhaps OpenEAP itself: http://localhost:{asked}")
    app = Path(__file__).with_name("webui.py")
    click.echo(f"OpenEAP is starting at http://localhost:{port}")
    page.starts(port)
    os.environ.setdefault("STREAMLIT_LOGGER_HIDE_WELCOME_MESSAGE", "true")  # it says the address again, and advertises
    if show:
        page.show_when_it_answers(port)
    # headless: no first-run email prompt (it exits when there is no keyboard); no usage statistics sent; address: Streamlit
    # would otherwise answer every computer on the network, and an EAP holds names and phone numbers; viewer: no button "Deploy", which would put the page on the internet
    sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(app), "--server.port", str(port), "--server.address", "localhost",
                              "--server.headless", "true", "--browser.gatherUsageStats", "false", "--client.toolbarMode", "viewer"]))


if __name__ == "__main__":
    main()
