"""How much each input changes the flood: one input at a time is moved to the low and the high end of its range, the breach floods run again, and the inputs are ranked by how far they move the water.

The runs are made in 1D, also where the project's own model is 2D: ten of them would take days there. They stand in a folder of their own, and neither the project nor its results change.
Roughness: 20% down and up for the whole valley (HEC's dam break guidance). Width and time of the breach: from the lowest to the highest of the formulas (FEMA P-946, section 9.6).
Volume of the reservoir: the spread between the record and the lidar. Slope at the model's lower end: half and double. The last two ranges are OpenEAP's choice."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import median
from typing import Callable, Optional

from ..computer import awake
from ..plain import write_text
from . import ras_model, their_model
from . import ras_settings as RS
from .hms_model import HecError
from .ras_scene import folder

DONE, WORK = "input_tests.json", "input_tests"
FLOODS = {"sunny_day": "sunny-day failure", "sdf": "design flood failure"}
ROUGHNESS = 0.2
LEAST_SPREAD = 1.05  # a high value this close to the low one is not worth two runs


@dataclass
class Test:
    key: str
    name: str  # as the user reads it
    low: str  # the two values, in words
    high: str
    basis: str
    changes: tuple[dict, dict]  # variables of the HEC-RAS list
    volume: tuple[float, float] = (1.0, 1.0)  # times the reservoir's volume
    theirs: tuple[float, float] = (1.0, 1.0)  # times the roughness of FEMA's own sections, which the list of variables doesn't hold
    by_flood: dict[str, tuple[str, str]] = field(default_factory=dict)  # the two values in words, where each flood has its own


def _formulas(run, sid: str, key: str) -> list[float]:
    from ..breach import METHODS

    got = [run.record.get(f"breach.{sid}.{m}") or {} for m in METHODS]
    return [float(x[key]) for x in got if x.get(key)]


def _breach(run, v: dict) -> list[Test]:
    """Width and time of the breach, each from the lowest to the highest formula, in both floods at once."""
    width, hours = ({}, {}), ({}, {})
    told: dict[str, dict[str, tuple[float, float]]] = {"width": {}, "time": {}}
    for sid in FLOODS:
        w, t = _formulas(run, sid, "bavg_ft"), _formulas(run, sid, "tf_hr")
        if f"{sid}_bottom_width_ft" not in v or not w or not t:
            continue
        height = run.project.dam.crest - float(run.record.get(f"breach.{sid}.failure_pool_elev_ft") - run.record.get(f"breach.{sid}.hw_ft"))
        slopes = float(v[f"{sid}_side_slope"]) * height  # the average width is half the height above the bottom
        if max(w) > LEAST_SPREAD * min(w):
            told["width"][sid] = min(w), max(w)
            for x, at in zip(width, (min(w), max(w))):
                x[f"{sid}_bottom_width_ft"] = round(max(at - slopes, 0.0), 1)
        if max(t) > LEAST_SPREAD * min(t):
            told["time"][sid] = min(t), max(t)
            for x, at in zip(hours, (min(t), max(t))):
                x[f"{sid}_formation_hr"] = round(max(at, 0.02), 3)
    words = lambda rows, i, unit: " and ".join(dict.fromkeys(f"{r[i]:.3g}" for r in rows.values())) + unit  # noqa: E731
    basis = "lowest and highest of the breach formulas (FEMA P-946, section 9.6)"
    return [Test(k, name, words(told[k], 0, unit), words(told[k], 1, unit), basis, x, by_flood={sid: (f"{a:.3g}{unit}", f"{b:.3g}{unit}") for sid, (a, b) in told[k].items()})
            for k, name, unit, x in (("width", "Width of the breach", " ft", width), ("time", "Time the breach takes to form", " hours", hours)) if told[k]]


def volumes(run) -> Optional[tuple[float, float]]:
    """The volume on record and the one measured in the lidar, both at the top of the dam or both at the normal pool, as shares of the one in the model. None where only one of them is known."""
    from ..research import reservoir

    ev, used, d = run.evidence(), run.reservoir(), run.project.dam
    if reservoir.of(ev, d, reservoir.offset(run)) is None:  # research measured nothing in the lidar
        return None
    normal, top = reservoir.volumes(ev, d, reservoir.offset(run))
    record = reservoir.on_record(d, run.project.input_sources)
    for seen, said, level in ((top, record.max_storage_acft, d.crest), (normal, record.normal_storage_acft, d.normal_pool_elev_ft)):
        if seen and said and level is not None and (mine := float(used.elev_storage(level))) > 0:
            return min(float(seen) / mine, float(said) / mine, 1.0), max(float(seen) / mine, float(said) / mine, 1.0)
    return None


def tests(run) -> list[Test]:
    """What is tried at this dam. The variables are those of the project's own list, in 1D."""
    v = RS.ras(run).values()
    n = {k: float(x) for k, x in v.items() if k in ("manning_n", "channel_n") or (k.startswith("n_") and k != "n_by")}
    times = lambda f: {k: round(x * f, 4) for k, x in n.items()}  # noqa: E731
    out = [Test("roughness", "Roughness of the whole valley", f"{ROUGHNESS:.0%} smoother", f"{ROUGHNESS:.0%} rougher", "HEC's dam break guidance", (times(1 - ROUGHNESS), times(1 + ROUGHNESS)),
                theirs=(1 - ROUGHNESS, 1 + ROUGHNESS)), *_breach(run, v)]
    spread = volumes(run)
    if spread and spread[1] > LEAST_SPREAD * spread[0]:
        out.append(Test("volume", "Volume of the reservoir", f"{spread[0]:.0%} of the model's", f"{spread[1]:.0%} of the model's", "the record against the lidar (OpenEAP's choice)", ({}, {}), spread))
    if v.get("outlet") == "slope":
        s = float(v["outlet_slope"])
        out.append(Test("end_slope", "Slope at the model's lower end", f"{s / 2:.2g}", f"{s * 2:.2g}", "half and double (OpenEAP's choice)", ({"outlet_slope": s / 2}, {"outlet_slope": s * 2})))
    return out


def as_it_is(t: Test, i: int) -> bool:
    """Whether one end of a test is the model as it stands: OpenEAP takes one of the two volumes for it, the one on record or the lidar's. HEC-RAS gives the same levels again, to the hundredth of a foot."""
    return not t.changes[i] and abs(t.volume[i] - 1.0) < 0.005 and t.theirs[i] == 1.0


def how_many(todo: list[Test]) -> int:
    """How many times HEC-RAS computes the floods."""
    return 1 + sum(not as_it_is(t, i) for t in todo for i in (0, 1))


def _copy(run, to: Path, changes: dict, volume: float, method: str = "1d", theirs: float = 1.0):
    """The project with other values, in a folder of its own, with the flows of HEC-HMS, the ground that OpenEAP already has, and FEMA's model or the user's own where the project stands on one."""
    from ..pipeline import Run
    from . import session

    src, at = Path(run.outdir), folder(run)
    shutil.rmtree(to / "hec" / "hms", ignore_errors=True)
    shutil.copytree(src / "hec" / "hms", to / "hec" / "hms")
    ras = to / "hec" / "ras"
    ras.mkdir(parents=True, exist_ok=True)
    for f in ("roads.json", "land_cover.json"):
        if (at / f).exists():
            shutil.copy2(at / f, ras / f)
    for d in ("ground", their_model.FOLDER):  # what a run has found out about FEMA's bridges holds for the runs after it as well
        if (at / d).is_dir() and not (ras / d).exists():
            shutil.copytree(at / d, ras / d)
    m = run.project.models
    r = Run(run.project.model_copy(update={"models": m.model_copy(update={"ras": {**m.ras, "method": method, **changes}})}), to, offline=run.offline)
    if why := session.prepare(r):
        raise HecError(why)
    r.cache[ras_model.VOLUME], r.cache[ras_model.ROUGHER] = volume, theirs
    return r


def read(out: Path) -> dict[str, dict[str, dict]]:
    """{flood: {place: {"mile", "level" or "depth", "arrival"}}} of one run: the cross sections by their level, the places of the EAP by the depth of the water there."""
    got: dict[str, dict[str, dict]] = {}
    number = lambda x: float(x) if x not in ("", None) else None  # noqa: E731
    for name, place, wet, what in (("profiles.csv", "xs", "peak_wse_ft", "section"), ("structures.csv", "structure", "max_depth_ft", "place")):
        if not (out / name).exists():
            continue
        with open(out / name, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["scenario"] in FLOODS and row[place] != "Dam":
                    got.setdefault(row["scenario"], {})[f"{what}: {row[place]}"] = {"mile": number(row["river_mile"]), "ft": number(row[wet]), "hr": number(row["arrival_hr"])}
    return got


def compare(base: dict, done: dict[str, tuple[dict, dict]]) -> dict:
    """For every flood: which input moves the water most, and the range at every place with the input behind it. done: {key of a test: (low run, high run)}, read as `base`."""
    out = {}
    for flood, places in base.items():
        moves, rows = {k: [] for k in done}, []
        for place, b in places.items():
            by = {}
            for k, pair in done.items():
                at = [x.get(flood, {}).get(place) for x in pair]
                if any(x is None or x["ft"] is None for x in at) or b["ft"] is None:
                    continue
                by[k] = {"ft": [x["ft"] for x in at], "hr": [x["hr"] for x in at]}
            if not by:
                continue
            swing = {k: max(*x["ft"], b["ft"]) - min(*x["ft"], b["ft"]) for k, x in by.items()}
            if place.startswith("section"):
                for k, s in swing.items():
                    moves[k].append(s)
            most, levels = max(swing, key=swing.get), [b["ft"], *(y for x in by.values() for y in x["ft"])]
            hours = [y for y in (b["hr"], *(y for x in by.values() for y in x["hr"])) if y is not None]
            rows.append({"place": place, "mile": b["mile"], "ft": b["ft"], "low_ft": min(levels), "high_ft": max(levels), "most": most if swing[most] >= 0.05 else None,
                         "hr": b["hr"], "first_hr": min(hours, default=None), "last_hr": max(hours, default=None)})
        rank = sorted(({"key": k, "middle_ft": round(median(x), 2), "most_ft": round(max(x), 2)} for k, x in moves.items() if x), key=lambda r: (-r["middle_ft"], -r["most_ft"]))
        out[flood] = {"rank": rank, "places": sorted(rows, key=lambda r: r["mile"] if r["mile"] is not None else 1e9)}
    return out


@awake()
def check(run, prog, say: Callable[[str], None] = lambda s: None, only: tuple[str, ...] = (), http=None, method: str = "1d") -> dict:
    """All of it. method: "2d" to see whether both name the same inputs. A run that HEC-RAS does not get through leaves its input out, and the answer says so."""
    todo = [t for t in tests(run) if not only or t.key in only]
    home, many = folder(run) / (WORK if method == "1d" else f"{WORK}_{method}"), how_many(todo)
    failed, got, looks = {}, {}, None
    shutil.rmtree(home / "run" / "hec" / "ras" / their_model.FOLDER, ignore_errors=True)  # of the last tests
    runs = [("base", None, 0, f"the values of your project, in {method.upper()}"), *((f"{t.key}_{end}", t, i, f"{t.name}, {end} value ({w})") for t in todo for i, (end, w) in enumerate((("low", t.low), ("high", t.high))) if not as_it_is(t, i))]
    runs.sort(key=lambda x: x[0] != "roughness_high")  # the highest water first: the others get its cross sections, or a part of what they differ by would come from that
    for n, (name, t, i, words) in enumerate(runs, 1):
        if t is not None and t.key in failed:
            continue
        say(f"Run {n} of {many}: {words}")
        try:
            r = _copy(run, home / "run", t.changes[i] if t else {}, t.volume[i] if t else 1.0, method, t.theirs[i] if t else 1.0)
            if looks is not None:
                r.cache[ras_model.LOOKS] = looks
            ras_model.run_model(r, say, prog, http)
        except HecError as e:
            if t is None:
                raise
            failed[t.key] = str(e)[:400]
            say(f"{t.name}: left out, because HEC-RAS did not get through. {str(e)[:200]}")
            continue
        looks, got[name] = looks or r.cache.get(ras_model.LOOKED), read(ras_model.results(r))
        write_text(home / f"{name}.json", json.dumps(got[name], indent=1))
    base, done = got["base"], {t.key: tuple(got.get(f"{t.key}_{end}", got["base"]) for end in ("low", "high")) for t in todo if t.key not in failed}
    out = {"mark": mark(run), "tests": [{k: x for k, x in asdict(t).items() if k != "changes"} for t in todo], "floods": compare(base, done), "failed": failed, "own_method": str(RS.ras(run).values()["method"])}
    write_text((folder(run) if method == "1d" else home) / DONE, json.dumps(out, indent=1))
    return out


def mark(run) -> str:
    """Changes with the variables of the model, FEMA's model in it, the flows of HEC-HMS and the volume of the reservoir."""
    flows = Path(run.outdir) / "hec" / "hms" / "results.json"
    x = [RS.ras(run).values(), their_model.mark(run), volumes(run), hashlib.sha256(flows.read_bytes()).hexdigest() if flows.exists() else ""]
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:16]


def done(run) -> Optional[dict]:
    """The last input tests of this project, "old": True where the model has changed since. None: never made."""
    try:
        d = json.loads((folder(run) / DONE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return {**d, "old": d.get("mark") != mark(run)}


def values(test: dict, flood: str) -> tuple[str, str]:
    """The low and the high value of a test in one flood, in words."""
    return tuple((test.get("by_flood") or {}).get(flood) or (test["low"], test["high"]))


def in_words(d: dict) -> str:
    """What the user reads: the ranking of every flood, then the places with the widest range."""
    name, lines = {t["key"]: t for t in d["tests"]}, []
    for flood, x in d["floods"].items():
        lines.append(f"{FLOODS[flood].capitalize()}: how far each input moves the highest water")
        for i, r in enumerate(x["rank"], 1):
            t = name[r["key"]]
            lines.append(f"  {i}. {t['name']} ({' to '.join(values(t, flood))}): {r['middle_ft']:.1f} ft at the middle cross section, {r['most_ft']:.1f} ft at most")
        for p in [p for p in x["places"] if p["place"].startswith("place") and p["high_ft"] > 0]:
            hours = p["first_hr"], p["last_hr"]
            when = "" if hours[0] is None else f", the water arrives after {60 * hours[0]:.0f} to {60 * hours[1]:.0f} minutes" if hours[1] < 1.0 else f", the water arrives after {hours[0]:.1f} to {hours[1]:.1f} hours"
            why = f" (most by: {name[p['most']]['name'].lower()})" if p["most"] else ""
            lines.append(f"  {p['place'].partition(': ')[2]}: {p['low_ft']:.1f} to {p['high_ft']:.1f} ft deep{when}{why}")
    for k, why in d["failed"].items():
        lines.append(f"Not tested, because HEC-RAS did not get through: {name[k]['name'].lower()}. {why}")
    lines.append("One input was changed at a time. Two that go the same way together move the water further. Your own values and results stay as they are.")
    if d["own_method"] == "2d":
        lines.append("These runs are in 1D and your model is 2D: take the ranking and the size of the changes from here, and the levels from your own model.")
    return "\n".join(lines)
