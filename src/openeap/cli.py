"""OpenEAP command line."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click
import yaml

from . import DISCLAIMER, __version__
from .pipeline import STAGES, Run, run_all
from .project import Project

ICON = {"PASS": "✓", "WARN": "!", "FAIL": "✗", "SIGNOFF": "✎", "INFO": "·"}
COLOR = {"PASS": "green", "WARN": "yellow", "FAIL": "red", "SIGNOFF": "cyan", "INFO": "white"}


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
@click.argument("project", type=click.Path(exists=True))
@click.option("-o", "--outdir", type=click.Path())
@click.option("--offline", is_flag=True, help="never call public web services")
@click.option("--limits", type=click.Path(exists=True), help="custom gate_limits.yaml")
@click.option("--through", type=click.Choice(STAGES), help="run every stage even if a gate is closed, up to this stage")
@click.option("-v", "--verbose", is_flag=True)
def run(project, outdir, offline, limits, through, verbose):
    """Run the deterministic pipeline; stop at the first closed gate."""
    r = _make_run(project, outdir, offline, limits)
    if through:
        from .pipeline import STAGE_FUNCS

        reps = []
        for s in STAGES[: STAGES.index(through) + 1]:
            reps.append(STAGE_FUNCS[s](r))
        r.save()
    else:
        reps = run_all(r)
    for rep in reps:
        _print_report(rep, r.signoffs, verbose)
    from .hec import hms, ras

    if "breach" in r.reports:
        files = hms.write_setup(r, r.outdir / "hec") + ras.write_setup(r, r.outdir / "hec")
        click.echo(f"\nHEC setup sheets: {', '.join(f.name for f in files)}")
    if "eap_files" in r.cache:
        click.echo(f"Draft EAP: {r.cache['eap_files']['docx']}")
    click.echo(f"Calculation record: {r.outdir / 'calc_record.json'}")
    click.secho(DISCLAIMER, fg="red")


@main.command()
@click.argument("project", type=click.Path(exists=True))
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
@click.argument("project", type=click.Path(exists=True))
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
@click.argument("project", type=click.Path(exists=True))
@click.option("-o", "--outdir", type=click.Path())
@click.option("--offline", is_flag=True)
@click.option("--model", default="claude-opus-5-5", show_default=True)
@click.option("--effort", default="high", type=click.Choice(["low", "medium", "high", "xhigh", "max"]), show_default=True)
@click.option("--skip-research", is_flag=True, help="do not run the research agent first")
def agent(project, outdir, offline, model, effort, skip_research):
    """Run the Claude agent: it drives the stages, explains findings, asks you for sign-offs,
    and writes the EAP narrative under the number-provenance check."""
    from .agent import EAPAgent, cli_signoff_prompt

    r = _make_run(project, outdir, offline)
    if not r.evidence().facts and not offline and not skip_research:
        from .research.agent import ResearchAgent

        click.secho("Stage 0: research (official sources and web search)", bold=True)
        click.echo(ResearchAgent(r, model=model, effort=effort).run(printer=click.echo))
    ag = EAPAgent(r, signoff_callback=cli_signoff_prompt, model=model, effort=effort)
    final = ag.run(printer=lambda s: click.echo(s))
    click.echo("\n" + final)


@main.command()
@click.argument("project", type=click.Path(exists=True))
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
@click.argument("project", type=click.Path(exists=True))
def apply_research(project):
    """Apply proposed project updates that an engineer approved in the research gate."""
    import shutil

    from .research.evidence import set_dotted

    r = _make_run(project, None, offline=True)
    ev = r.evidence()
    data = yaml.safe_load(Path(project).read_text())
    applied = []
    for pr in ev.proposals:
        v = pr.value if not isinstance(pr.value, list) else ";".join(map(str, pr.value))
        if r.signoffs.approved(pr.id, v):
            set_dotted(data, pr.field, pr.value)
            applied.append(f"{pr.field} = {pr.value}")
    if not applied:
        click.echo("No approved proposals to apply.")
        return
    shutil.copy(project, str(project) + ".bak")
    Path(project).write_text(yaml.safe_dump(data, sort_keys=False))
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
    # headless: no first-run email prompt (it exits when there is no keyboard); no usage statistics sent
    sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(app), "--server.port", str(port),
                              "--server.headless", "true", "--browser.gatherUsageStats", "false"]))


if __name__ == "__main__":
    main()
