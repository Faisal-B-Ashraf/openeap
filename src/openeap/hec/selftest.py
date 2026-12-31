"""Does OpenEAP get along with the HEC programs of this computer? `openeap selftest` runs a small dam in Tennessee through them and holds the floods against those of the lab.

HEC-RAS changes from version to version, and OpenEAP writes its files and reads its results without HEC-RAS's own windows. A new version, a computer that is set to another language or a virus
scanner that holds a file can spoil a run. This shows it at a dam whose floods are known, before a study depends on it. Everything the models need lies in config/selftest, so the test needs no
network and gives the same every time. The floods of the lab stand in floods.yaml there, with the versions that made them, and those for HEC-RAS 7 in floods_7.yaml."""

from __future__ import annotations

import json
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

import click
import numpy as np
import yaml

from ..mistakes import ISSUES
from ..plain import read_kept, read_text, whole, write_text
from ..progress import Bar, home, paces
from .hms_model import HecError
from .programs import suited, version_key
from .ras import load_results

DATA = Path(__file__).resolve().parents[1] / "config" / "selftest"
FILES = {"project.yaml": "project.yaml", "atlas14.csv": "inputs/atlas14.csv", "ground.tif": "inputs/ground.tif", "facts.json": "research/facts.json",
         "side_streams.json": "out/hec/ras/ground/side_streams.json"}  # where each belongs in the project
FLOODS = {"sunny_day": "Sunny-day failure", "sdf": "Design flood with failure", "sdf_no_breach": "Design flood without failure"}
WHAT = {"cfs": ("largest flow", 0.03, "cfs"), "ft": ("highest water", 0.5, "ft"), "hr": ("there after", 0.05, "hours")}  # its name, how far apart counts as the same (a share for a flow), the unit
RESULT = "selftest.json"
NAME = "OpenEAP self-test"  # of the project in config/selftest/project.yaml


def here() -> Path:
    """Where the page runs the test. It belongs to the computer and to no project."""
    return home() / "selftest"


def made_with(programs: list) -> dict[str, str]:
    """What a test stands for. Nothing about who uses the computer."""
    from .. import __version__

    return {"openeap": __version__, **{p.name: p.version for p in programs}, **{f"{p.name} in 1D": v for p in programs if (v := suited(p, "1d").version) != p.version}, "system": f"{platform.system()} {platform.release()}", "python": platform.python_version()}


def untried(programs: list, how: str = " `openeap selftest` in a terminal tries both at a small dam whose floods are known.") -> str:
    """Why programs that are installed should be tried first, and how. Nothing once OpenEAP has run them on this computer."""
    if not all(p.usable for p in programs):
        return ""
    if was := read_kept(here() / RESULT, {}).get("made_with"):
        new = [f"{p.name} {p.version}" for p in programs if p.version != was.get(p.name)]
        return f"The test was made before this computer had {' and '.join(new)}.{how}" if new else ""
    return "" if paces() else f"OpenEAP has not run them on this computer yet.{how}"


def lab(programs: list = ()) -> dict[str, Any]:
    """The floods of the lab for these programs: {made_with, miles, cases: {name: {more, set, floods}}}, each case with those of the version that computes it here (programs.suited)."""
    ras = next((p for p in programs if p.name == "HEC-RAS"), None)
    of = {m: yaml.safe_load(read_text(DATA / floods_file(suited(ras, m).version if ras else ""))) for m in ("1d", "2d")}
    return {**of["2d"], "cases": {name: of[case["set"]["method"]]["cases"][name] for name, case in of["2d"]["cases"].items()}}


def floods_file(ras: str) -> str:
    """HEC-RAS 7 has floods of its own. Its 1D solver lets more water over a closed road deep in the flood than that of 6.6, which holds back more than its own table for the road says.
    Right below the dam of the test, above its first road, the water stands half a foot lower with 7.0.1, and the test said that these are not the floods of the lab."""
    return "floods_7.yaml" if version_key(ras) >= (7,) else "floods.yaml"


def make(folder: Path) -> Path:
    """The project of the test in its own folder. What stands there already stays."""
    for name, place in FILES.items():
        f = Path(folder) / place
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            whole(f, lambda part, name=name: shutil.copyfile(DATA / name, part))
    return Path(folder) / "project.yaml"


def floods(results: Path, miles: list[float]) -> dict[str, list[dict[str, Optional[float]]]]:
    """{flood: [{mile, cfs, ft, hr}]} from a folder of results, at these miles below the dam."""
    out = {}
    for sid, rows in load_results(results).scenarios.items():
        rows = sorted((r for r in rows if r["river_mile"] is not None), key=lambda r: r["river_mile"])
        at = [r["river_mile"] for r in rows]

        def there(mile: float, column: str) -> Optional[float]:
            v = np.array([np.nan if r[column] is None else r[column] for r in rows], float)
            x = float(np.interp(mile, at, v)) if at[0] - 0.05 <= mile <= at[-1] + 0.05 else np.nan
            return None if np.isnan(x) else round(x, 3)

        out[sid] = [{"mile": m, "cfs": there(m, "peak_flow_cfs"), "ft": there(m, "peak_wse_ft"), "hr": there(m, "arrival_hr")} for m in miles]
    return out


def compare(here: dict, there: dict) -> list[dict[str, Any]]:
    """Every number of the lab beside the one from here: {flood, mile, what, here, lab, off, same}. off: the share of a flow, else the difference."""
    out = []
    for sid, places in there.items():
        mine = {p["mile"]: p for p in here.get(sid, [])}
        for p in places:
            for what, (_, least, _) in WHAT.items():
                x, y = p.get(what), mine.get(p["mile"], {}).get(what)
                if x is not None:
                    off = None if y is None else abs(y - x) / max(abs(x), 1.0) if what == "cfs" else abs(y - x)
                    out.append({"flood": sid, "mile": p["mile"], "what": what, "here": y, "lab": x, "off": off, "same": off is not None and off <= least})
    return out


def table(rows: list[dict]) -> str:
    form = {"cfs": "{:,.0f}", "ft": "{:.1f}", "hr": "{:.2f}"}
    lines = [" " * 24 + "".join(f"{f'{name}, {unit}':>24s}" for name, _, unit in WHAT.values()), " " * 24 + f"{'here':>14s}{'lab':>10s}" * len(WHAT)]
    for sid in dict.fromkeys(r["flood"] for r in rows):
        lines.append(FLOODS.get(sid, sid))
        for mile in dict.fromkeys(r["mile"] for r in rows if r["flood"] == sid):
            line = f"  {f'{mile:g} miles below':22s}"
            of = {r["what"]: r for r in rows if (r["flood"], r["mile"]) == (sid, mile)}
            for what in WHAT:
                r = of.get(what)
                here = "" if r is None else "missing !" if r["here"] is None else form[what].format(r["here"]) + ("" if r["same"] else " !")
                line += f"{here:>14s}{'' if r is None else form[what].format(r['lab']):>10s}"
            lines.append(line.rstrip())
    return "\n".join(lines)


def verdict(name: str, rows: list[dict]) -> str:
    if gone := sum(r["here"] is None for r in rows):
        return f"{name}: {gone} of {len(rows)} numbers are missing in the results."
    far = {what: max((r["off"] for r in rows if r["what"] == what), default=0.0) for what in WHAT}
    late = f"{60 * far['hr']:.0f}"
    said = f"{100 * far['cfs']:.1f}% in flow, {far['ft']:.1f} ft in the highest water and {late} minute{'' if late == '1' else 's'} in the time until it comes"
    if all(r["same"] for r in rows):
        return f"{name}: these are the floods of the lab, within {said}."
    return f"{name}: these are not the floods of the lab. They are apart by up to {said}. The places are marked with '!'."


def outcome(folder: Path, programs: list) -> list[dict[str, Any]]:
    """[{name, same, said, table}] for each case that ran in this folder with these programs and this version of OpenEAP."""
    done, known = read_kept(Path(folder) / RESULT, {}), lab(programs)["cases"]
    if done.get("made_with") != made_with(programs):
        return []
    out = []
    for name, case in done["cases"].items():
        rows = compare(case["floods"], known[name]["floods"])
        out.append({"name": name, "same": all(r["same"] for r in rows), "said": verdict(name, rows), "table": table(rows)})
    return out


def run(folder: Path, name: str, bar: Callable[[], Any]) -> list[dict[str, Any]]:
    """Run one case of floods.yaml in this folder and hold it against the lab (compare). With the same programs nothing runs twice. bar(): shows how far it is, for `with`.
    The floods, the versions and the times go into selftest.json. It holds nothing about who uses the computer."""
    from . import ras_model, session
    from .programs import find_all

    folder, programs = Path(folder), find_all()
    known = lab(programs)
    if gone := [p.message() for p in programs if not p.usable]:
        raise HecError(" ".join(gone))
    f, kept = make(folder), folder / RESULT
    made, done = made_with(programs), read_kept(kept, {})
    if done.get("made_with") != made:
        if done:  # the floods of the test before stand beside its models. This one is to show that the programs run here today
            ras_model.forget_floods(session.open_run(f, offline=True))
        done = {"made_with": made, "cases": {}}
    if name not in done["cases"]:
        r = session.open_run(f, offline=True)
        if why := session.prepare(r):
            raise HecError(why)
        session.edit(f, r, "ras", known["cases"][name]["set"])
        began = time.time()
        with bar() as say:
            session.run_programs(f, "ras" if done["cases"] else "all", say, offline=True, announce=True, test=True)
        done["cases"][name] = {"minutes": round((time.time() - began) / 60, 1), "floods": floods(ras_model.results(session.open_run(f, offline=True)), known["miles"])}
        write_text(kept, json.dumps(done, indent=1))
    return compare(done["cases"][name]["floods"], known["cases"][name]["floods"])


@click.command("selftest")
@click.argument("folder", default="openeap-selftest", type=click.Path(file_okay=False))
@click.option("--only", type=click.Choice(["1D", "2D"], case_sensitive=False), help="only the 1D or only the 2D model")
@click.option("--more", is_flag=True, help="also with a culvert and bridges under the roads")
@click.option("--done-file", type=click.Path(), hidden=True)
def selftest_command(folder, only, more, done_file):
    """Try HEC-HMS and HEC-RAS on this computer: run a small dam whose floods are known, and compare.

    Do it once after installing, and again after a new version of a HEC program. It needs no network."""
    from .programs import find_all

    for p in find_all():
        click.secho(f"  {'✓' if p.usable else '✗'} {p.message()}", fg="green" if p.usable else "red")
    good, end = True, {"ok": False, "error": ""}
    try:
        for name, case in lab()["cases"].items():
            if case.get("more") and not more or only and not name.startswith(only):
                continue
            click.secho(f"\n== {name} ==", bold=True)
            rows = run(Path(folder), name, lambda: Bar(sys.stdout))
            same = all(r["same"] for r in rows)
            good &= same
            click.echo(f"\n{table(rows)}\n")
            click.secho(verdict(name, rows), fg="green" if same else "red")
        end = {"ok": True}
    except HecError as e:
        end["error"] = f"{name}: {e}"
        raise click.ClickException(end["error"]) from None
    except Exception as e:
        end["error"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        if done_file:  # the page waits for it (session.state)
            write_text(done_file, json.dumps({**end, "ended": time.time()}))
    if not good:
        click.echo(f"Look through the messages above first. If they give no reason, open an issue at {ISSUES} with the file {Path(folder) / RESULT}. It holds the versions, the times and the floods, "
                   "and nothing about you or your projects.")
        sys.exit(1)
