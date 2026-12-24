"""The troubleshooter in the terminal.

    openeap doctor project.yaml          what is wrong with the HEC runs of a project, and what to do about it
    openeap check-run model.p01.hdf      the same checks on any HEC-RAS result, also of a model that OpenEAP did not make
    openeap explain "message"            what an error message of HEC-HMS or HEC-RAS means
"""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import click

from ..project import ProjectFile

COLOR = {"stops": "red", "wrong": "red", "check": "yellow", "note": "blue"}
WIDE = 110


def _say(text: str, indent: int = 2, **style) -> None:
    for part in str(text).splitlines() or [""]:
        click.secho(textwrap.fill(part, WIDE, initial_indent=" " * indent, subsequent_indent=" " * indent, break_long_words=False, break_on_hyphens=False), **style)


def show(f, head: str = "", full: bool = True) -> None:
    from .cards import card

    c = card(f)
    click.echo()
    click.secho(f"{head}{c['badge']}: {c['title']}" + (f"  ({', '.join(c['floods'])})" if c["floods"] else ""), fg=COLOR[c["severity"]], bold=True)
    _say(c["says"])
    for x in c["evidence"] + ([f"Where: {'; '.join(c['where'][:4])}"] if c["where"] else []):
        _say(x, 4)
    if c["kept"]:
        _say(f"You keep it as it is: {c['kept']}", fg="cyan")
    if not full:
        return
    if c["means"]:
        _say(f"What it means: {c['means']}")
    if c["causes"]:
        _say("Usual causes: " + " ".join(c["causes"]))
    if c["look"]:
        _say(f"See it yourself: {c['look']}")
    for book, url in c["pages"][:2]:
        _say(f"HEC's page: {book}  {url}")
    for x in c["by_hand"][:1]:
        _say(f"What to do: {x}")


def ask(f):
    """(the option picked or None to leave it, the reason to keep it)"""
    from .cards import options

    opts = options(f)
    if not opts:
        return None, ""
    _say(f.question.text if f.question else "Is this right for your dam?", bold=True)
    for i, o in enumerate(opts, 1):
        first = f.question is not None and i - 1 == f.question.recommended
        mark = "  (OpenEAP suggests this one)" if first and "OpenEAP's" not in o.label else ""
        _say(f"{i}  {o.label}{mark}", 4, fg="green" if first else None)
        _say(o.means, 7)
    a = click.prompt("  Your choice (a number, or Enter to leave it open)", default="", show_default=False).strip()
    if not a:
        return None, ""
    from .cards import pick

    o = pick(f, a)
    if o is None:
        _say("That is not on the list, so it stays open.", fg="yellow")
        return None, ""
    return o, "" if o.changes else click.prompt("  Why is it right as it is? The report carries your words")


def slips(project: Path, run, program: str, ask_user: bool = True) -> None:
    """Values on one program's list that look like a slip, right after they were typed and before the program runs."""
    from . import cards, doctor

    for f in doctor.entered(run):
        if f.kept or program not in f.fixes[0].changes:
            continue
        show(f, full=False)
        if not ask_user:
            _say(f"If it is a slip: {f.fixes[0].label}")
            continue
        o, reason = ask(f)
        if o is not None:
            click.secho("  " + "\n  ".join(cards.answer(project, run, f, o, reason)[0]), fg="cyan")


def _before_after(run) -> None:
    from . import doctor

    rows = [r for r in doctor.log(run) if r["did"] == "changed" and r.get("after")]
    if rows:
        click.secho("\nWhat the change did", bold=True)
        _say(doctor.in_words(doctor.compare(rows[-1].get("before") or {}, rows[-1]["after"])))


@click.command("doctor")
@click.argument("project", type=ProjectFile(exists=True))
@click.option("-o", "--outdir", type=click.Path())
@click.option("--offline", is_flag=True, help="never call public web services")
@click.option("--list", "only_list", is_flag=True, help="only say what was found, ask nothing")
@click.option("--json", "as_json", is_flag=True, help="the same for another program")
@click.option("--fix", "fixes", multiple=True, metavar="PROBLEM[=N]", help="take the Nth way out of this problem (the first when N is left out), without questions")
@click.option("--keep", "keeps", multiple=True, metavar="PROBLEM=REASON", help="keep it as it is, for this reason")
@click.option("--run", "go", is_flag=True, help="run again after --fix, without questions")
def doctor_command(project, outdir, offline, only_list, as_json, fixes, keeps, go):
    """What went wrong with the HEC runs, or looks wrong although they finished, and what to do about it.

    OpenEAP never changes a value that the flood depends on without your answer."""
    from ..hec import session as HS
    from ..hec.hms_model import HecError
    from ..progress import Bar
    from ..project import Project
    from . import cards, doctor

    path = Path(project)
    out = Path(outdir or Path(Project.load(project).root) / "out")

    def fresh():
        r = HS.open_run(path, out, offline)
        if why := HS.prepare(r):
            raise click.ClickException(why)
        return r

    def again(what: str) -> None:
        with Bar(sys.stdout) as bar:
            HS.run_programs(path, what, bar, out, offline, announce=True)
        _before_after(fresh())

    try:
        r = fresh()
        d = doctor.state(r)
        if as_json:
            click.echo(json.dumps({**{k: v for k, v in d.items() if k != "findings"}, "headline": cards.headline(d),
                                   "findings": [{**cards.card(f), "options": [{"label": o.label, "means": o.means} for o in cards.options(f)]} for f in d["findings"]]}, indent=1, default=str))
            return
        click.secho(cards.headline(d), bold=True)
        need = ""
        by_id = {f.id: f for f in d["findings"]}
        for item in [*fixes, *keeps]:
            k, _, val = item.partition("=")
            if k not in by_id:
                raise click.ClickException(f"'{k}' is not among what was found: {', '.join(by_id) or 'nothing'}")
            f = by_id[k]
            o = cards.pick(f, "keep" if item in keeps else val or "1")
            if o is None or (item in fixes and not o.changes):
                raise click.ClickException(f"There is no such way out of '{k}'.")
            said, what = cards.answer(path, fresh(), f, o, val)
            click.secho("\n".join(said), fg="cyan")
            need = max(need, what, key=["", "ras", "all"].index)
        if not fixes and not keeps:
            wait = cards.open_ones(d["findings"])
            for f in d["findings"]:
                asked = f in wait and not only_list
                show(f, f"{wait.index(f) + 1} of {len(wait)}  " if f in wait else "", full=f in wait)
                if asked:
                    o, reason = ask(f)
                    if o is not None:
                        said, what = cards.answer(path, fresh(), f, o, reason)
                        click.secho("  " + "\n  ".join(said), fg="cyan")
                        need = max(need, what, key=["", "ras", "all"].index)
        if need and (go or not (fixes or keeps) and click.confirm("\nRun the programs again with these changes now?", default=True)):
            again(need)
            click.echo()
            click.secho(cards.headline(doctor.state(fresh())), bold=True)
        elif need:
            click.echo(f"Run them again with `openeap models {project} --run {need}`.")
        if doctor.log(r):
            click.echo(f"Everything that was changed or kept is in {doctor.folder(r) / doctor.LOG_TEXT}")
    except (HecError, ValueError) as e:
        raise click.ClickException(str(e)) from None


@click.command("check-run")
@click.argument("results", type=click.Path(exists=True))
@click.option("--project", type=ProjectFile(exists=True), help="an OpenEAP project of the same dam, to compare with")
@click.option("--flood", type=click.Choice(["sunny_day", "sdf", "sdf_no_breach"]), help="which flood of the project this run is")
@click.option("--json", "as_json", is_flag=True)
def check_run(results, project, flood, as_json):
    """Look over any HEC-RAS unsteady flow result (the .p##.hdf file next to the project), also of a model that OpenEAP did not make."""
    from . import cards, doctor, messages
    from .case import read_ras
    from .finding import in_order
    from .fixes import Desk, with_fixes

    hdf = Path(results)
    if hdf.suffix.lower() != ".hdf":
        raise click.ClickException("This is not a HEC-RAS result. It is the file that ends in .p01.hdf (or .p02.hdf, ...) in the folder of the HEC-RAS project.")
    try:
        c = read_ras(hdf)
    except (OSError, KeyError, ValueError) as e:
        raise click.ClickException(f"{hdf.name} cannot be read as a HEC-RAS result: {e}") from None
    if project and flood:
        from ..hec import session as HS
        from .context import from_run

        r = HS.open_run(Path(project))
        if why := HS.prepare(r):
            raise click.ClickException(why)
        c.known = from_run(r, flood)
    found = doctor.seen(c) if c.finished else messages.explain(c.messages, "ras")
    found = with_fixes(in_order(found), Desk(made_here=False))
    if as_json:
        click.echo(json.dumps([{**cards.card(f), "options": []} for f in found], indent=1, default=str))
        return
    n = len(cards.open_ones(found))
    if any(f.id == "ras_steady_run" for f in found):
        click.secho("HEC-RAS finished this run. It is a steady flow run, and OpenEAP's checks are for floods that come and go.", bold=True)
    else:
        click.secho(("HEC-RAS finished this run. " if c.finished else "HEC-RAS did not finish this run. ") + (f"{n} thing{'s' if n != 1 else ''} to look at." if n else "Nothing looks wrong."), bold=True)
    for f in found:
        show(f)
    if not c.known and c.finished:
        click.echo("\nOnly the run itself was looked at. With --project and --flood it is also compared with what is known about the dam.")


@click.command("explain")
@click.argument("message", nargs=-1, required=True)
@click.option("--program", type=click.Choice(["ras", "hms"]), default="ras", show_default=True)
def explain_command(message, program):
    """What an error message of HEC-RAS or HEC-HMS means, and what to do. MESSAGE: the words, or a file that holds them."""
    from . import messages
    from .fixes import Desk, with_fixes

    text = " ".join(message)
    if len(message) == 1 and len(text) < 500 and Path(text).is_file():
        text = Path(text).read_text(encoding="utf-8", errors="replace")
    for f in with_fixes(messages.explain(text, program), Desk(made_here=False)):
        show(f)
