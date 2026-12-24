"""`openeap setup`: the guided setup in a terminal."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import click

from . import engine as E
from .catalog import load_catalog
from .files import FILE_KINDS, extract_text, read_file


def _show_state(s: E.ItemState, n: int, m: int) -> None:
    r = s.req
    click.echo("")
    click.secho(f"[{n}/{m} settled]  {r.group}: {r.label}" + (f" ({r.units})" if r.units else ""), bold=True)
    click.echo(f"  Needed: {s.need}.  Why: {r.why}")
    click.echo(f"  Goes in: project.yaml -> {r.path}; used by: {', '.join(r.used_by)}")
    if r.get:
        click.echo(f"  Where to find it: {r.get}")
    if s.value is not None:
        click.echo(f"  Current value: {E.fmt(s.value)}" + (f"  [{s.source}]" if s.source else ""))
    click.secho(f"  {s.icon} {s.message}", fg="yellow" if s.status in ("missing", "conflict") else None)


def _enter(req, prompt_fn=click.prompt):
    if req.kind in ("table",):
        click.echo("  Type one 'elevation, storage' pair per line; blank line to finish.")
        rows = []
        while True:
            line = prompt_fn("   ", default="", show_default=False)
            if not line.strip():
                break
            a, b = [x.strip() for x in line.replace("\t", ",").split(",")[:2]]
            rows.append([float(a), float(b)])
        return rows
    if req.kind == "list":
        rows = []
        while True:
            click.echo(f"  Row {len(rows) + 1} (blank first field to finish):")
            row = {}
            for c in req.columns:
                v = prompt_fn(f"    {c}", default="", show_default=False)
                if not v and not row:
                    return rows
                if v:
                    row[c] = v
            rows.append(_typed_row(req.path, row))
    opts = req.options()
    hint = f" ({' / '.join(opts)})" if opts else (f" [{req.units}]" if req.units else "")
    return prompt_fn(f"  Value{hint}")


def _typed_row(path: str, row: dict) -> dict:
    num = {"crest_elev_ft", "length_ft", "coefficient", "latitude", "longitude", "river_mile"}
    out = {}
    for k, v in row.items():
        if k in num:
            out[k] = float(v)
        elif k == "levels":
            out[k] = [int(x) for x in str(v).replace(";", ",").split(",") if x.strip()]
        elif k == "notifies":
            out[k] = [x.strip() for x in str(v).replace(";", ",").split(",") if x.strip()]
        else:
            out[k] = v
    if path == "dam.outlets":
        out.setdefault("coefficient", 3.0)
    return out


def run_terminal(project: Path, nid_id: Optional[str] = None, name: Optional[str] = None, lat: Optional[float] = None,
                 lon: Optional[float] = None, ai: str = "none", model: Optional[str] = None, research: Optional[bool] = None,
                 prompt_fn=click.prompt, confirm_fn=click.confirm) -> E.Draft:
    from .assistant import chat, extract_from_document, make_provider

    from ..hec.programs import find_all
    from ..hec.session import INTRO

    click.echo(INTRO)
    for prog in find_all():
        click.secho(f"  {'✓' if prog.usable else '✗'} {prog.message()}", fg="green" if prog.usable else "yellow")
    project = Path(project)
    if project.exists():
        draft = E.Draft.load(project)
        click.echo(f"Continuing {project}.")
    else:
        if not nid_id and not (name and lat is not None and lon is not None):
            nid_id = prompt_fn("NID ID of the dam (leave blank if it has none)", default="", show_default=False) or None
        if nid_id:
            draft = E.Draft.from_nid(project, nid_id)
            click.echo(f"Started from the National Inventory of Dams record {nid_id}.")
        else:
            name = name or prompt_fn("Dam name")
            lat = lat if lat is not None else float(prompt_fn("Latitude of the crest center (decimal degrees)"))
            lon = lon if lon is not None else float(prompt_fn("Longitude (negative in the U.S.)"))
            draft = E.Draft.new(project, name, lat, lon)
        draft.save()

    provider = None
    if ai and ai != "none":
        try:
            provider = make_provider(ai, model)
            click.echo(f"AI helper: {provider.name}. Values it finds are offered only if the quote checks out.")
        except Exception as e:
            click.secho(f"AI helper not available ({e}); continuing without it.", fg="yellow")

    if draft.evidence() is None and (research if research is not None else
                                     confirm_fn("Look the dam up in official sources now (NID, USGS, FEMA)?", default=True)):
        from .lookup import run_research

        click.echo("Querying official sources:")
        try:
            run_research(draft, printer=click.echo)
        except Exception as e:
            click.secho(f"Research failed: {e}", fg="yellow")

    cat = load_catalog()
    filled = E.autofill(draft, cat)
    if filled:
        click.secho("Filled in automatically from official sources:", bold=True)
        for line in filled:
            click.echo(f"  ✓ {line}")
    draft.save()
    skipped: list[str] = []
    trail, focus = E.Trail(E.answered(E.assess(draft, cat))), None
    while True:
        E.autofill(draft, cat)  # an answer can make more of it computable (e.g. the PMP source)
        states = E.assess(draft, cat)
        q = next((s for s in states if s.req.path == focus), None) or E.next_question(states, tuple(skipped))
        if q is None:
            break
        n, m = E.progress(states)
        _show_state(q, n, m)
        req = q.req
        before = trail.previous(states, req.path)
        onward = [("s", "Skip for now" if q.ask else "Leave it as it is")]
        if before:
            onward.append(("b", f"Back to: {before.req.label}"))
        onward.append(("q", "Save and quit"))
        if req.kind in ("yesno", "pick"):
            keys = ("y", "n") if req.kind == "yesno" else [str(i) for i in range(1, len(req.choices) + 1)]
            menu = [*zip(keys, req.choices), *onward]
            for k, t in menu:
                click.echo(f"   {k}) {t}")
            choice = prompt_fn("  Choose", type=click.Choice([k for k, _ in menu]), show_choices=False)
            if choice == "q":
                draft.save()
                click.echo(f"Saved {draft.path}. Run `openeap setup {draft.path}` to continue.")
                return draft
            if choice == "b":
                focus = trail.back(states, req.path)
                continue
            if choice == "s":
                if q.ask:
                    skipped.append(req.path)
            else:
                had = E.note_of(draft, req)
                E.answer_pick(draft, req, list(keys).index(choice),
                              prompt_fn("  Why (goes in the report)", default=had, show_default=bool(had)))
                draft.save()
            trail.passed(req.path)
            focus = None
            _refresh_place(draft)
            _refresh_flood(draft, skipped)
            continue
        menu = []
        for i, sg in enumerate(q.suggestions[:4], 1):
            menu.append((f"u{i}", f"Use {E.fmt(sg.value)} from {sg.source}"))
        if q.value is not None:
            menu.append(("k", f"Keep {E.fmt(q.value)}"))
        if req.kind != "file":
            menu.append(("e", "Enter it"))
        if req.files:
            menu.append(("f", f"Read it from a file ({FILE_KINDS[req.files[0]]})"))
        if provider and req.kind in ("number", "integer", "text", "choice"):
            menu.append(("d", "Read it from a document with the AI helper"))
        if req.fallback.kind != "none" and q.value is None:
            menu.append(("a", f"I don't have it: {req.fallback.text}"))
        if provider:
            menu.append(("?", "Ask the AI helper"))
        menu += onward
        for k, t in menu:
            click.echo(f"   {k}) {t}")
        choice = prompt_fn("  Choose", type=click.Choice([k for k, _ in menu]), show_choices=False)
        settled = choice[0] in "ukeas"
        try:
            if choice.startswith("u"):
                E.accept_suggestion(draft, req, q.suggestions[int(choice[1:]) - 1])
            elif choice == "k":
                E.keep_value(draft, req, prompt_fn("  Note (where it came from)", default="", show_default=False))
            elif choice == "e":
                E.set_value(draft, req, _enter(req, prompt_fn))
            elif choice == "f":
                path = Path(prompt_fn("  File path"))
                res = read_file(req.files[0], path.read_bytes(), path.name, draft.root, draft.data.get("dam"))
                for note in res.notes:
                    click.echo(f"    - {note}")
                for pr in res.problems:
                    click.secho(f"    ! {pr}", fg="red")
                if res.ok and confirm_fn("  Use it?", default=True):
                    E.set_value(draft, req, res.value, f"file: {path.name} ({E.today()})")
                    settled = True
            elif choice == "d":
                path = Path(prompt_fn("  Document path"))
                ex = extract_from_document(provider, extract_text(path.read_bytes(), path.name), path.name, cat)
                hits = [s for s in ex.accepted]
                click.echo(f"    Found {len(hits)} checked value(s); {len(ex.rejected)} rejected (quote or number did not match).")
                for sg in hits:
                    r2 = cat.get(sg.path)
                    if confirm_fn(f"    {r2.label} = {E.fmt(sg.value)}  \"{sg.quote}\"  Use it?", default=True):
                        E.accept_suggestion(draft, r2, sg)
                        settled = settled or r2.path == req.path
            elif choice == "a":
                E.accept_fallback(draft, req)
            elif choice == "?":
                msg = prompt_fn("  Ask")
                rep = chat(provider, msg, states, q)
                click.echo("  " + rep.reply)
                for sg in rep.suggestions:
                    r2 = cat.get(sg.path)
                    if confirm_fn(f"    Set {r2.label} = {E.fmt(sg.value)}?", default=True):
                        E.accept_suggestion(draft, r2, sg)
                continue
            elif choice == "s":
                if q.ask:
                    skipped.append(req.path)
            elif choice == "b":
                focus = trail.back(states, req.path)
                continue
            elif choice == "q":
                draft.save()
                click.echo(f"Saved {draft.path}. Run `openeap setup {draft.path}` to continue.")
                return draft
        except (ValueError, OSError) as e:
            click.secho(f"  ! {e}", fg="red")
            continue
        draft.save()
        if settled:
            trail.passed(req.path)
            focus = None

    draft.save()
    states = E.assess(draft, cat)
    _summary(draft, states)
    return draft


def _refresh_place(draft: E.Draft) -> None:
    """Look everything up again when another place was chosen for the dam than the one the research went by."""
    from . import place
    from .lookup import run_research

    if not place.stale(draft):
        return
    click.echo("Looking everything up again at the place you chose for the dam:")
    try:
        run_research(draft, printer=click.echo)
    except Exception as e:
        click.secho(f"  Not looked up again ({e}). Look up official sources again when you are online.", fg="yellow")


def _refresh_flood(draft: E.Draft, skipped: list[str]) -> None:
    """Compute the flood corridor again once the cascade questions are answered, if an answer changes it."""
    from ..research.collect import FLOOD_STEPS
    from .lookup import run_research

    if any(s.ask and s.req.kind in ("yesno", "pick") and s.req.path not in skipped for s in E.assess(draft)) or not E.flood_is_stale(draft):
        return
    click.echo("Computing the flood corridor again with your cascade decisions:")
    try:
        run_research(draft, printer=click.echo, only=FLOOD_STEPS)
    except Exception as e:
        click.secho(f"  Not updated ({e}). Look up official sources again when you are online.", fg="yellow")


def _summary(draft: E.Draft, states: list[E.ItemState]) -> None:
    click.echo("")
    click.secho("Setup summary", bold=True)
    for s in states:
        if s.status == "not_needed":
            continue
        click.echo(f"  {s.icon} {s.req.label}: " + (E.fmt(s.value) if s.value is not None else s.message))
    ready = E.readiness(states)
    stop = next((st for st in E.STAGE_ORDER if ready[st]), None)
    if stop is None:
        click.secho(f"\nEverything needed is in. Next: openeap run {draft.path}", fg="green")
    else:
        click.secho(f"\nThe pipeline would stop at the {stop} stage. Still needed: "
                    + ", ".join(s.req.label for s in ready[stop]), fg="yellow")
        click.echo(f"Run `openeap setup {draft.path}` again when you have them, or `openeap run {draft.path}` now.")
