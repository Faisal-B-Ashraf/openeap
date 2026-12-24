"""OpenEAP command line."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

from . import DISCLAIMER, __version__
from .expert import talk as _talk
from .expert import terminal as _expert
from .pipeline import STAGES, Run, run_stages
from .plain import read_yaml, to_yaml, write_text
from .progress import Bar
from .project import Project, ProjectFile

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


@click.group()
@click.version_option(__version__)
def main():
    """OpenEAP: validation-first drafting of dam Emergency Action Plans (FEMA P-64)."""


for _c in (_expert.doctor_command, _expert.check_run, _expert.explain_command, _talk.ask_command, _talk.ai_command):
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
        (inputs / "nearby_dams.json").write_text(json.dumps(near, indent=2))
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
@click.option("--lat", type=float, help="latitude of the crest center")
@click.option("--lon", type=float, help="longitude of the crest center (negative in the U.S.)")
@click.option("--ai", type=click.Choice(["none", "ollama", "claude"]), default="none", show_default=True,
              help="optional AI helper: a local open-source model through Ollama, or Claude")
@click.option("--model", help="model name for the AI helper (Ollama: any installed model; default the first one)")
@click.option("--research/--no-research", default=None, help="look the dam up in official sources first")
def setup(project, nid_id, name, lat, lon, ai, model, research):
    """Guided setup: asks for each input OpenEAP needs, explains why, reads your files,
    and says what it will assume or calculate for anything you don't have."""
    from .guide.terminal import run_terminal

    run_terminal(Path(project), nid_id, name, lat, lon, ai, model, research)


@main.command()
@click.argument("project", type=ProjectFile(exists=True))
@click.option("-o", "--outdir", type=click.Path())
@click.option("--offline", is_flag=True, help="never call public web services")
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
        click.echo(f"\nHEC setup sheets: {', '.join(f.name for f in files)}")
        if not r.cache.get("ras"):
            click.echo(f"Next: `openeap models {project}` shows every HEC-HMS and HEC-RAS variable and runs both programs.")
    if "eap_files" in r.cache:
        click.echo(f"Draft EAP: {r.cache['eap_files']['docx']}")
    click.echo(f"Calculation record: {r.outdir / 'calc_record.json'}")
    click.secho(DISCLAIMER, fg="red")


def _print_programs() -> bool:
    from .hec.programs import find_all
    from .hec.session import INTRO

    click.echo(INTRO)
    good = True
    for p in find_all():
        good &= p.usable
        click.secho(f"  {'✓' if p.usable else '✗'} {p.message()}", fg="green" if p.usable else "red")
    return good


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
@click.option("--offline", is_flag=True, help="never call public web services")
@click.option("--list", "show", type=click.Choice(["hms", "ras"]), help="only show the variable list of one program")
@click.option("--set", "sets", multiple=True, metavar="PROGRAM:NAME=VALUE", help="change a variable, e.g. --set ras:cell_ft=75 (repeatable)")
@click.option("--reset", "resets", multiple=True, metavar="PROGRAM:NAME", help="back to OpenEAP's suggestion (repeatable)")
@click.option("--run", "what", type=click.Choice(["hms", "ras", "all"]), help="run without questions")
@click.option("--done-file", type=click.Path(), hidden=True)
def models(project, outdir, offline, show, sets, resets, what, done_file):
    """HEC-HMS and HEC-RAS: look over every variable, change what you want, and let OpenEAP run them.

    With no options it goes through both programs: the list first, your changes, then the run."""
    import time

    from . import road_terminal
    from .expert.terminal import slips
    from .hec import session as HS
    from .hec.hms_model import HecError
    from .hec.roads import waiting

    out = Path(outdir or Path(Project.load(project).root) / "out")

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
        for program in dict.fromkeys(x.split(":", 1)[0] for x in sets):
            slips(Path(project), fresh(), program, ask_user=False)
        if show:
            _print_sheet(HS.sheet(fresh(), show))
        if what:
            with Bar(sys.stdout) as bar:
                HS.run_programs(Path(project), what, bar, out, offline, announce=True)
            click.echo("Done.")
        if done_file:
            Path(done_file).write_text(json.dumps({"ok": True, "ended": time.time()}))
        if sets or resets or show or what:
            return
        ready = _print_programs()
        for program in HS.PROGRAMS:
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
            Path(done_file).write_text(json.dumps({"ok": False, "error": str(e), "ended": time.time()}))
        raise click.ClickException(str(e)) from None
    except Exception as e:
        if done_file:
            Path(done_file).write_text(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}", "ended": time.time()}))
        raise


@main.command()
@click.argument("project", type=ProjectFile(exists=True))
@click.option("-o", "--outdir", type=click.Path())
@click.option("--offline", is_flag=True)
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
@click.option("--value", default=None, help="value being approved (from the gate report); approval goes stale if it changes")
def signoff(project, check_id, engineer, reject, note, value):
    """Record a sign-off for one check (non-interactive)."""
    from .gates import SignoffLog

    p = Project.load(project)
    log = SignoffLog(Path(p.root) / "signoffs.yaml")
    rec = log.record(check_id, "reject" if reject else "approve", engineer, note, value)
    click.echo(f"recorded: {rec}")


@main.command()
@click.argument("project", type=ProjectFile(exists=True))
@click.option("-o", "--outdir", type=click.Path())
@click.option("--offline", is_flag=True)
@click.option("--model", default="claude-opus-5-5", show_default=True)
@click.option("--effort", default="high", type=click.Choice(["low", "medium", "high", "xhigh", "max"]), show_default=True)
@click.option("--skip-research", is_flag=True, help="do not run the research agent first")
def agent(project, outdir, offline, model, effort, skip_research):
    """Run the Claude agent: it drives the stages, explains findings, asks you for sign-offs,
    and writes the EAP narrative under the number-provenance check."""
    from .agent import EAPAgent, cli_signoff_prompt, cli_variables_prompt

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
@click.option("--agent", "use_agent", is_flag=True, help="also let Claude search the web (needs openeap[agent] and an API key)")
@click.option("--model", default="claude-opus-5-5", show_default=True)
@click.option("--effort", default="high", type=click.Choice(["low", "medium", "high", "xhigh", "max"]), show_default=True)
def research(project, use_agent, model, effort):
    """Stage 0: collect cited facts from official sources (and the web with --agent)."""
    from .research.collect import collect, derive_proposals

    r = _make_run(project, None, offline=False)
    ev = r.evidence()
    if use_agent:
        from .research.agent import ResearchAgent

        final = ResearchAgent(r, model=model, effort=effort).run(printer=click.echo)
        click.echo("\n" + final)
    else:
        click.echo("Collecting from official sources:")
        collect(r.project, ev, printer=click.echo)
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

    from .intake import spillway_follows_pool
    from .research.evidence import set_dotted

    r = _make_run(project, None, offline=True)
    ev = r.evidence()
    data = read_yaml(project)
    applied = []
    for pr in ev.proposals:
        v = pr.value if not isinstance(pr.value, list) else ";".join(map(str, pr.value))
        if r.signoffs.approved(pr.id, v):
            set_dotted(data, pr.field, pr.value)
            applied.append(f"{pr.field} = {pr.value}")
    if not applied:
        click.echo("No approved proposals to apply.")
        return
    moved = spillway_follows_pool(data.get("dam") or {})
    applied += [moved] if moved else []
    shutil.copy(project, str(project) + ".bak")
    write_text(project, to_yaml(data, allow_unicode=True))
    click.echo(f"Applied (backup at {project}.bak):")
    for a in applied:
        click.echo(f"  {a}")


@main.command()
@click.option("--port", default=8501)
def ui(port):
    """Launch the web UI (needs `pip install openeap[ui]`)."""
    import subprocess

    app = Path(__file__).with_name("webui.py")
    click.echo(f"OpenEAP is starting at http://localhost:{port}")
    # headless: no first-run email prompt (it exits when there is no keyboard); no usage statistics sent; address: Streamlit
    # would otherwise answer every computer on the network, and an EAP holds names and phone numbers
    sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(app), "--server.port", str(port), "--server.address", "localhost",
                              "--server.headless", "true", "--browser.gatherUsageStats", "false"]))


if __name__ == "__main__":
    main()
