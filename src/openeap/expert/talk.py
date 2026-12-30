"""The helper in the terminal.

    openeap ask "How far apart may cross sections be?"        a question about HEC-RAS, HEC-HMS or dam failure floods
    openeap ask -p project.yaml "Why is the peak so high?"    the same about your own model, its results and what the checks found
    openeap ask -p project.yaml                               one question after the other
    openeap ai                                                which free model fits this computer, and is it there
    openeap ai --get                                          download it
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Optional

import click

from ..project import ProjectFile
from .terminal import _say

SURE = {"partly": "This only covers a part of the question. Look at the pages below.", "no": "OpenEAP has no sure answer to this."}
OR = {"yes": "Close to it:", "partly": "Or did you mean:", "no": "Did you mean:"}  # what stands above the other questions that OpenEAP can answer
CHOICES = 5  # of them
FORUM = "https://discourse.hecdev.net/"  # HEC's own forum for users. It does not want programs to search it, so OpenEAP only points to it


def helper(kind: str = "auto", model: Optional[str] = None):
    """The model that puts answers into words, or None. auto: a local one when Ollama runs and has a model; else none, which works too."""
    from ..guide import assistant as A

    if kind == "auto":
        running, models, _ = A.ollama_status()
        kind = "ollama" if running and (models or model) else "none"
    if kind == "ollama":
        return A.OllamaProvider(model=model, num_ctx=8192, most=900)
    return A.make_provider(kind, model)


def private(run) -> list[str]:
    """Names that stay on this computer when a question goes to a web service."""
    if run is None:
        return []
    p = run.project
    d = p.dam
    return [x for x in [d.name, d.nid_id, d.owner, d.river, d.county, *(s.name for s in p.downstream), *(y for c in p.contacts for y in (c.name, c.organization, c.phone, c.alt_phone))] if x]


def as_dict(r) -> dict:
    changes = [[{"program": c.program, "name": c.key, "label": c.label, "from": c.was, "to": c.to} for c in g] for g in r.changes]
    return {"answer": r.text, "sure": r.sure, "written_by": r.by or "OpenEAP, without a model", "sources": [{"kind": s.kind, "title": s.title, "text": s.text, "url": s.url} for s in r.sources],
            "changes": changes, "or": r.also[:CHOICES], **({"offer": {"command": r.offer.command, "what": r.offer.ahead}} if r.offer else {}), "not_shown": r.refused}


def show(r) -> None:
    click.echo()
    for part in r.text.splitlines():
        _say(part)
    if r.sure in SURE and not r.text.startswith("I find nothing"):
        _say(SURE[r.sure], fg="yellow")
    seen = set()
    for s in r.sources[:5]:
        if s.kind in ("page", "online", "problem") and s.url and s.url not in seen:
            seen.add(s.url)
            _say(f"{s.title.partition(' [')[0]}  {s.url}", 4, fg="blue")
        elif s.kind == "sum":
            _say("Worked out by OpenEAP by formula, not by the model.", 4, fg="blue")
    if r.also:
        _say(OR[r.sure], 4, dim=True)
        for i, q in enumerate(r.also[:CHOICES], 1):
            _say(f"{i}  {q}", 6, dim=True)
    if r.refused and not r.by:
        _say("The model's own answer is not shown: " + " ".join(r.refused[:2]), 4, fg="yellow")


def _which(group: list):
    """The change to make, or None."""
    if len(group) == 1:
        return group[0] if click.confirm(f"\n  Change '{group[0].label}' from {group[0].was} to {group[0].shown}?", default=False) else None
    click.echo()
    for i, c in enumerate(group, 1):
        _say(f"{i}  {c.label}: from {c.was} to {c.shown}", 4)
    a = click.prompt("  Your choice (a number, or Enter to change nothing)", default="", show_default=False).strip()
    return group[int(a) - 1] if a.isdigit() and 1 <= int(a) <= len(group) else None


@click.command("ask")
@click.argument("question", nargs=-1)
@click.option("-p", "--project", type=ProjectFile(exists=True), help="your project.yaml: then the answer knows your model, its results and what the checks found")
@click.option("-o", "--outdir", type=click.Path())
@click.option("--ai", "kind", type=click.Choice(["auto", "none", "ollama", "claude"]), default="auto", show_default=True, help="who puts the answer into words. auto: a local model when Ollama runs, else OpenEAP alone")
@click.option("--model", help="the name of the model")
@click.option("--online", is_flag=True, help="also look on HEC's site, at the USGS and in Wikipedia. Your question goes there without the names in your project")
@click.option("--json", "as_json", is_flag=True, help="the same for another program")
def ask_command(question, project, outdir, kind, model, online, as_json):
    """Ask about HEC-HMS, HEC-RAS and dam failure floods: a setting, an error message, an odd result, a sum.

    Every answer names its sources, mostly pages of HEC's manuals. With no QUESTION it goes on asking until you press Enter."""
    from ..hec import session as HS
    from ..hec.hms_model import HecError
    from ..progress import Bar
    from ..project import Project
    from . import advisor, doctor
    from .library import Online

    out = Path(outdir or Path(Project.load(project).root) / "out") if project else None

    def fresh():
        if not project:
            return None
        r = HS.open_run(Path(project), out)
        HS.prepare(r)
        return r

    try:
        who, run, talk = helper(kind, model), fresh(), []
    except (RuntimeError, HecError, ValueError) as e:
        raise click.ClickException(str(e)) from None
    net = Online(private=private(run), log=lambda what: None if as_json else click.secho(f"  Asked {what}", dim=True)) if online else None
    text, near = " ".join(question).strip(), []
    while text or not question or near:
        if not text:
            text = click.prompt("Your question" + (", or a number from the list," if near else "") + " (or Enter to stop)", default="", show_default=False).strip()
            text = near[int(text) - 1] if text.isdigit() and 1 <= int(text) <= len(near) else text
            if not text:
                return
        t = time.time()
        with Bar(None if as_json else sys.stderr) as bar:
            r = advisor.ask(text, who, run, doctor.state(run)["findings"] if run is not None else (), None, net, talk, say=lambda s: None if as_json else bar(f"  {s} ..."))
        if as_json:
            click.echo(json.dumps(as_dict(r), indent=1, default=str))
            return
        show(r)
        if r.by:
            click.secho(f"    {r.by}, {time.time() - t:.0f} s", dim=True)
        talk.append((text, r.text))
        if r.offer:
            _say(f"{r.offer.ahead} To start it: `openeap {r.offer.command} {project}`.", fg="cyan")
        need = ""
        for g in r.changes if run is not None else ():
            c = _which(g)
            if c is None:
                continue
            try:
                click.secho("  " + "\n  ".join(doctor.asked(Path(project), run, c.program, c.key, c.to, text)), fg="cyan")
                need = max(need, "all" if c.program == "hms" else "ras", key=["", "ras", "all"].index)
                run = fresh()
            except (HecError, ValueError) as e:
                _say(str(e), fg="red")
        if need:
            click.echo(f"  Run it with `openeap models {project} --run {need}`.")
        near = r.also[:CHOICES] if not question or r.sure != "yes" and sys.stdin.isatty() else []
        if question and not near:
            return
        text = ""
        click.echo()


@click.command("ai")
@click.option("--get", "get", is_flag=True, help="download the model that fits this computer, or the one named with --model")
@click.option("--model", help="another model of Ollama's library")
def ai_command(get, model):
    """The free AI model that puts OpenEAP's answers into words. It runs on this computer with Ollama; nothing is sent anywhere."""
    from ..guide import assistant as A

    running, models, said = A.ollama_status()
    m, mem = A.suggested_model(), A.memory_gb()
    click.echo(said)
    if models:
        click.echo("There now: " + ", ".join(models))
    click.echo(f"This computer has {mem:.0f} GB of memory. OpenEAP suggests {m.name}: {m.says}." if mem else f"OpenEAP suggests {m.name}: {m.says}.")
    want = model or m.name
    if not running:
        return
    if not get:
        if want not in models:
            click.echo(f"`openeap ai --get` downloads it ({m.gb:g} GB)." if want == m.name else f"`openeap ai --get --model {want}` downloads it.")
        return
    if want in models:
        click.echo(f"{want} is there already.")
        return
    try:
        if sys.stdout.isatty():
            with click.progressbar(length=1000, label=f"Downloading {want}") as bar:
                def tell(share: float, words: str) -> None:
                    bar.label = f"Downloading {want}, {words}"
                    bar.update(max(0, int(1000 * share) - bar.pos))

                A.pull(want, tell)
        else:
            A.pull(want)
    except (RuntimeError, OSError) as e:
        raise click.ClickException(str(e)) from None
    click.echo(f"{want} is ready. Try: openeap ask \"Why does my dam breach run go unstable?\"")
