"""The roads below the dam, asked about in the terminal: open or blocked, and the culvert, bridge or gate that the engineer knows of."""

from __future__ import annotations

from pathlib import Path

import click

from .hec import roads
from .hec import session as HS
from .hec.settings import coerce

ENTERED = ("structure", "both")  # the answers that go on with what is there


def is_road(v) -> bool:
    return v.key.startswith("road_")


def choose(v, head: str = "") -> str:
    """The answer to a question with numbered choices; Enter takes the suggestion."""
    keys = list(v.choices)
    click.secho(f"\n{head}{v.label}", bold=True)
    click.echo(f"  {v.why}")
    if v.link:
        click.echo(f"  From above: {v.link}")
    for i, k in enumerate(keys, 1):
        click.echo(f"  {i}: {v.choices[k]}" + ("  (OpenEAP assumes this one)" if k == v.suggested else ""))
    n = click.prompt("Your choice", type=click.IntRange(1, len(keys)), default=keys.index(v.value if v.value in v.choices else v.suggested) + 1)
    return keys[n - 1]


def _enter(v):
    """One size of a structure; Enter takes what OpenEAP filled in."""
    label = v.label.split(": ", 1)[-1]
    if v.kind == "choice":
        return choose(v)
    while True:
        raw = click.prompt(f"  {label[0].upper()}{label[1:]}" + (f" ({v.units})" if v.units else ""), default=v.shown or None, prompt_suffix=": ", show_default=bool(v.shown))
        try:
            return coerce(v, raw)
        except ValueError as e:
            click.secho(f"  {e}", fg="red")


def ask(project: Path, fresh) -> None:
    """Every road that has no answer yet, one after the other, saved as they are given. fresh: opens the project as it is on disk now."""
    s = HS.sheet(fresh(), "ras")
    left = {v.key for v in s.open}
    todo = [(v, more) for v, more in roads.one_by_one(s) if v.key in left or left & {x.key for x in more}]
    for i, (v, _) in enumerate(todo, 1):
        a = choose(v, f"{i} of {len(todo)}. ")
        HS.edit(project, fresh(), "ras", {v.key: a})
        if a in ENTERED:
            _structure(project, fresh, v.key)
    s = HS.sheet(fresh(), "ras")
    two = {v.label.split(": ")[0] for v, _ in roads.one_by_one(s) if v.value == "both"}
    click.secho("\nThe roads in the model:", bold=True)
    for w in roads.answered(s):
        name = f"{w.road.name}, river mile {w.road.mile:g}"
        click.echo(f"  {name}: " + ("blocked in one model; in the other " if name in two else "") + w.said + (f" (guessed: {', '.join(w.guesses)})" if w.guesses else ""))


def _structure(project: Path, fresh, key: str) -> None:
    """What is under one road: its kind first, then the sizes that kind has."""
    done: set[str] = set()
    while True:
        run = fresh()
        left = [v for v in HS.sheet(run, "ras").vars if v.key.startswith(key + "_") and not v.advanced and v.kind != "note" and v.key not in done]
        if not left:
            return
        if not done:
            click.echo("  Enter takes the value in brackets.")
        v = left[0]
        x = _enter(v)
        if x != v.value or v.ask:
            HS.edit(project, run, "ras", {v.key: x})
        done.add(v.key)


__all__ = ["ask", "choose", "is_road"]
