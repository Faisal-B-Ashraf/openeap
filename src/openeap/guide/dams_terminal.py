"""`openeap dams`: the other dams on the stream in a terminal, and a way to add one that the research did not find."""

from __future__ import annotations

from typing import Any, Optional

import click

from .. import cascade as C
from ..plain import number
from ..project import ProjectFile
from . import other_dam as O
from .engine import Draft, answer_cascade, cascade_questions


class Number(click.ParamType):
    """A number on the command line, read as anywhere else in OpenEAP (plain.number)."""
    name = "number"

    def convert(self, value, param, ctx):
        try:
            return number(value)
        except ValueError as e:
            self.fail(f"{e}.", param, ctx)


NUMBER = Number()
STATE = {"fails": "fails too", "holds": "taken to hold", "ask": "not decided yet", "small": "too small to matter", "no_data": "its record lacks the height or the storage"}


@click.command("dams")
@click.argument("project", type=ProjectFile(exists=True))
@click.option("--add", "add", metavar="NAME", help="add a dam that is not on the list: its name, or its ID in the National Inventory of Dams")
@click.option("--change", metavar="KEY", help="change the numbers of a dam on the list")
@click.option("--remove", metavar="KEY", help="take a dam off the list that was entered by hand")
@click.option("--above", is_flag=True, help="the dam to add stands above yours, not below it")
@click.option("--mile", type=NUMBER, help="miles from your dam along the stream")
@click.option("--at", metavar="LAT,LON", help="its latitude and longitude, in place of the miles")
@click.option("--height", "height_ft", type=NUMBER, help="height, streambed to top of dam (ft)")
@click.option("--storage", "max_storage_acft", type=NUMBER, help="water behind it with the pool at the top of the dam (acre-feet)")
@click.option("--surface", "surface_area_acres", type=NUMBER, help="surface of its pond (acres), for a rough storage where nobody knows the real one")
@click.option("--normal-storage", "normal_storage_acft", type=NUMBER, help="water behind it on a normal day (acre-feet)")
@click.option("--crest-length", "crest_length_ft", type=NUMBER, help="length along its top (ft)")
@click.option("--spillway", "max_discharge_cfs", type=NUMBER, help="what its spillway passes with the pool at the top of the dam (cfs)")
@click.option("--type", "dam_type", type=click.Choice(O.TYPES, case_sensitive=False), help="what it is built of")
@click.option("--fails/--holds", "fails", default=None, help="your decision: does it fail too in the breach flood?")
@click.option("--note", help="why, for the report")
def dams_command(project, add: Optional[str], change: Optional[str], remove: Optional[str], above: bool, mile: Optional[float], at: Optional[str], fails: Optional[bool], note: Optional[str], **numbers: Any) -> None:
    """The other dams on the stream, which can fail with yours: lists them, and adds one that is missing.

    \b
    openeap dams project.yaml
    openeap dams project.yaml --add "Old Mill Dam" --mile 1.4 --height 20 --storage 300
    openeap dams project.yaml --add NY00123 --fails
    """
    if sum(map(bool, (add, change, remove))) > 1:
        raise click.UsageError("One of --add, --change and --remove at a time.")
    draft = Draft.load(project)
    key = add or change or remove
    try:
        point = O.point_of(at) if at else None
        if remove:
            O.take_out(draft, remove)
            click.echo(f"{remove} is off the list.")
        elif add:
            key = O.enter(draft, add, "upstream" if above else "downstream", numbers, mile, point)
            click.echo(f"Added as {key}.")
        elif change:
            new = O.change(draft, change, numbers, mile, point)
            click.echo(", ".join(new) if new else "Nothing changed.")
        elif fails is not None or note or at or mile or any(v is not None for v in numbers.values()):
            raise click.UsageError("Say which dam: --add NAME for a new one, --change KEY for one on the list.")
    except ValueError as e:
        raise click.ClickException(str(e)) from e
    if fails is not None and not remove:
        q = next((s for s in cascade_questions(draft, draft.evidence()) if s.req.path == f"cascade_dams.{key}.include"), None)
        if q is None:
            raise click.ClickException(f"{key} is too small to matter, or its height or storage is missing.")
        answer_cascade(draft, q.req, fails, note)
    if key:
        draft.save()
    _show(draft)


def _show(draft: Draft) -> None:
    if draft.evidence() is None:
        click.echo(f"No research yet. Run `openeap research {draft.path}` first: it finds most other dams by itself.")
        return
    rows = O.listed(draft)
    if not rows:
        click.echo("No other dam is known on the stream.")
    for r in rows:
        click.echo(f"  {r['key']}: {C.title(r)}, {C.describe(r)}, {C.where(r)}. {STATE[r['state']][0].upper() + STATE[r['state']][1:]}." + (" Entered by hand." if r.get("by_hand") else ""))
    from .engine import flood_is_stale

    if flood_is_stale(draft):
        click.echo(f"The flood corridor doesn't follow these decisions yet: `openeap setup {draft.path}` computes it again.")
