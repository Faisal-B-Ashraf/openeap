"""The run of OpenEAP's HEC-RAS model as somebody changed it there. An engineer looks at the model in HEC-RAS, corrects something and presses Compute. When they say that this run counts, its floods become
those of the EAP: read, mapped and checked like OpenEAP's own, with every change named in the report. HEC-RAS does not run for that."""

from __future__ import annotations

import json
import shutil
from datetime import date
from pathlib import Path
from typing import Callable

from .. import progress
from ..plain import in_place_of, read_yaml, to_yaml, write_text
from . import by_hand, ras1d_files, ras1d_run, ras_model, ras_read, road_results
from .hms_model import HecError

SHOWN = 8  # so many changes are named in one sentence


def _again(hdf: Path, pl, b) -> ras_read.Plan:
    """One plan's results, read and tidied up as after OpenEAP's own run of it."""
    if pl.one is None:
        r = ras_read.read(hdf, pl.sid)
    else:
        r = ras1d_run.read(hdf, pl.sid, b.scene, pl.breach.trigger_elev if pl.breach else None)
        if pl.sid == "sunny_day":
            ras1d_run.settle(r, ras1d_files.first_flows(b.scene, pl)[2:])
        elif not pl.one.warmup_hr:
            ras1d_run.skip_start(r)
    r.made_early_pct = ras_read.made_early(r, b.scene.elev_volume, pl.pool_inflow)
    if pl.one is None:
        ras_read.follow_the_pool(r, b.scene.elev_volume, pl.pool_inflow)
    if pl.breach is not None and r.breach_hr is None:
        raise HecError(f"The dam does not fail in the {pl.title.lower()} as somebody changed it. An emergency action plan needs that flood.")
    return r


def named(lines: list[str]) -> str:
    """The changes in one sentence."""
    return "; ".join(lines[:SHOWN]) + (f"; and {len(lines) - SHOWN} more" if len(lines) > SHOWN else "")


def take(run, say: Callable[[str], None] = lambda s: None, who: str = "") -> list[str]:
    """Read the changed model's results into the EAP. Returns the changes. Raises HecError with the reason when that is not possible, and the EAP then keeps the floods it has."""
    meta, why = ras_model.current(run)
    if meta is None:
        raise HecError(why or "HEC-RAS has not run yet.")
    models, lines, read = meta.get("models") or {"": meta["project"]}, [], {}
    for case, project in models.items():
        prj = Path(project)
        c = by_hand.changed(prj.parent)
        if c.stale:
            raise HecError(f"Somebody changed the model and did not compute {'plan' if len(c.stale) == 1 else 'plans'} {', '.join(map(str, c.stale))} since. Compute {'it' if len(c.stale) == 1 else 'them'} "
                           "in HEC-RAS first. All floods of the EAP have to come from the same model.")
        try:
            b, plans = by_hand.made_from(prj.parent)
            done = {}
            for i, pl in enumerate(plans, 1):
                say(f"Reading the results of the {pl.title.lower()} from the changed model")
                done[pl.sid] = _again(prj.with_suffix(f".p{i:02d}.hdf"), pl, b)
        except (ValueError, HecError) as e:
            raise HecError(f"OpenEAP can't take this run: {e}. Where cross sections, roads or the dam were added, taken away or renamed, OpenEAP does not find them again. Set the change on the page HEC models "
                           "instead, or bring your model's results in as files (docs/ras_results_format.md).") from None
        lines += [f"Roads {case}: {x}" if case else x for x in by_hand.changed(prj.parent, ever=True).lines]
        read[case] = b, plans, {k: done[k] for k in ras_model.RUNS if k in done}
    out, new = ras_model.results(run), ras_model.folder(run) / "taken"  # beside the EAP's results until every flood is there: the page can be closed or the computer switched off any time
    shutil.rmtree(new, ignore_errors=True)
    note = f"Somebody changed this model in HEC-RAS after OpenEAP had made it, and computed it there. The floods are those of the changed model. Changed: {named(lines)}."
    progress.of(say).start("results")
    say("Flood limits, depths and arrival times of the changed model")
    software, notes, look = f"HEC-RAS {meta['version']}, model changed by hand", [note, *(x for x in meta["notes"] if x not in meta.get("look", []) and not x.startswith(note[:60]))], []
    for case, (b, plans, done) in read.items():
        wide = ras_model.look_at(b, plans, done)
        look += [f"Roads {case}: {x}" if case else x for x in wide]
        how = {"places_of": ras1d_run.Places1D, "method": "1d"} if meta["method"] == "1d" else {}
        summary = ras_read.write_results(done, b, run, new / case if case else new, software, notes + wide, {pl.sid: ras_model.volume(pl) for pl in plans}, **how)
    if len(read) > 1:
        summary = road_results.join(new, list(read))
    f = new / "model.yaml"
    write_text(f, to_yaml({**read_yaml(f), "changed_by_hand": lines}))
    try:
        in_place_of(new, out)
    except OSError as e:
        raise HecError(f"OpenEAP has read the changed run, but it can't put the new results in the place of the old ones: another program has a file open in {out}. Close it and take the run again. ({e})") from None
    for project in models.values():
        by_hand.take(Path(project).parent)
    meta.update(notes=notes + look, look=look, summary=summary, by_hand={"on": date.today().isoformat(), "who": who, "changes": lines})
    write_text(ras_model.folder(run) / "openeap_run.json", json.dumps(meta, indent=1))
    return lines


__all__ = ["named", "take"]
