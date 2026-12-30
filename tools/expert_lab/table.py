"""Turn the lab's runs into one table: the signs of every run (also as one sees them who knows nothing about the dam), the mistake in it, how much that changed the answer against its sound twin, and what the checks say.

    python table.py                      write <lab>/table.npz from every finished run in <lab>/runs (RUNS=<another folder there>)
    python table.py show <sign> [...]    how the signs of unaltered runs and of each mistake spread

WORKERS=2 reads two dams at a time.
"""

from __future__ import annotations

import json
import math
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

LAB = Path(os.environ.get("OPENEAP_LAB", "/home/user/lab"))
RUNS = LAB / os.environ.get("RUNS", "runs")
TABLE = LAB / f"{RUNS.name.replace('runs', 'table')}.npz"
warnings.filterwarnings("ignore")


def river_of(d: dict) -> list:
    """The stream map's line below the dam with its miles, along which OpenEAP counts. New runs bring it in known.json; for older ones it comes from the dam's project."""
    if d.get("river"):
        return d["river"]
    from openeap.expert import context
    from openeap.hec.ras_scene import Reach
    from openeap.pipeline import Run
    from openeap.project import Project

    home = next((h for h in (LAB / part / "worlds7" / d["dam"] for part in ("", "freshlab", "freshlab2")) if (h / "project.yaml").exists()), None)
    if home is None:
        return []
    run = Run(Project.load(home / "project.yaml"), home / "out", offline=True)
    return context._river(run, Reach.of(run), d["values"])


def known_of(folder: Path) -> dict[str, dict]:
    """{flood: what is known} for one dam and kind of model."""
    from openeap.expert.context import FLOODS, known

    d = json.loads((folder / "known.json").read_text())
    if d["hms"] and not d["hms"].get("begins"):
        d["hms"]["begins"] = "2030-01-01T00:00:00"  # every storm of the lab. The first runs did not write it down, and a run that begins late showed only by the list then
    river = river_of(d)
    out = {f: known(f, d["project"], d["record"], float(d["datum"]), d["storage"], d["hms"], d["values"], d["suggested"], d["sections"], d["side_streams"], d["crossings"], d["mean_flow"], foot_ft=d.get("foot_ft"), river=river) for f in FLOODS}
    for k in out.values() if d.get("fema") else ():  # as in context.from_run
        k["fema"] = d["fema"]
    return out


TRICKLE = 0.02  # of the flood's peak. Below a closed road there may be nothing left but the river's own water, and half of that is no mistake


def effect(a, b) -> float:
    """The largest change of an answer that a plan rests on: peak at the dam, peak and depth on the way down, time until the sunny-day flood comes. As a share, 1 = doubled or halved."""
    out = []
    ratio = lambda x, y: abs(math.log(max(x, 1e-6) / max(y, 1e-6))) / math.log(2) if x == x and y == y and (x > 0 or y > 0) else math.nan  # noqa: E731
    qa, qb = (np.asarray(c.series.get("dam_flow", []), float) for c in (a, b))
    if len(qa) and len(qb):
        out.append(ratio(float(np.nanmax(qa)), float(np.nanmax(qb))))

    def both(key: str, where: str):
        """The values of both runs at the same nineteen places down the valley, and the places."""
        x, y = (np.asarray(c.along.get(key, []), float) for c in (a, b))
        s, t = (np.asarray(c.s if where == "s" else c.along.get(where, []), float) for c in (a, b))
        if len(x) < 3 or len(y) < 3 or len(s) != len(x) or len(t) != len(y):
            return None
        z = np.linspace(0.05, 0.95, 19) * min(s[-1], t[-1])
        return np.interp(z, s, x), np.interp(z, t, y), z, t

    if (got := both("path_top", "path_s")) is not None:
        x, y, z, t = got
        bed = np.interp(z, t, np.asarray(b.along["path_bed"], float))
        out.append(float(np.nanpercentile(np.abs(x - y) / np.maximum(y - bed, 1.0), 90)))
    if (got := both("q_peak", "s")) is not None:
        x, y = got[:2]
        there = np.maximum(x, y) > TRICKLE * max(np.nanmax(x), np.nanmax(y))
        out.append(float(np.nanpercentile([ratio(p, q) for p, q in zip(x[there], y[there])], 90)) if there.sum() > 3 else math.nan)
        if b.known.get("flood") == "sunny_day" and (got := both("t_peak", "s")) is not None:  # a storm has a peak of its own, and which of the two is the higher one can turn on a trifle
            x, y = (np.maximum(v[there], 0.1) for v in got[:2])
            seen = 2.0 * max(float(np.median(np.diff(c.t))) for c in (a, b))  # no run tells the hour of its peak better than its outputs stand apart
            out.append(float(np.nanpercentile([ratio(p, q) if abs(p - q) > seen else 0.0 for p, q in zip(x, y)], 90)) if there.sum() > 3 else math.nan)
    out = [x for x in out if x == x]
    return max(out) if out else math.nan


def one(folder: Path) -> list[dict]:
    """Every run of one dam and kind."""
    from openeap.expert import checks
    from openeap.expert.case import Case
    from openeap.expert.signs import signs

    if not (folder / "known.json").exists():
        return []
    k, out, sound = known_of(folder), [], {}
    for f in sorted((f for f in folder.glob("*.npz") if not f.name.endswith(".tmp.npz") and f.with_suffix(".json").exists()), key=lambda f: f.name.count(".")):  # the sound twins first
        n = json.loads(f.with_suffix(".json").read_text())
        c = Case.load(f)
        c.gaps = []
        c.known = k[n["flood"]]
        if (n.get("varied") or {}).get("progression") == "sine" and c.dam.get("set") and "progress" not in c.dam["set"]:  # runs from before the plan reader kept it
            c.dam["set"]["progress"] = [[q, 0.5 * (1 - float(np.cos(np.pi * q)))] for q in np.linspace(0, 1, 21)]
        s = signs(c)
        c.known, place = {}, c.known
        blind = signs(c)
        c.known = place
        found = [{"id": x.id, "severity": x.severity, "sure": x.confidence, "says": x.says} for x in checks.examine(c, s)]
        key = (n["flood"], n["variant"])
        if not n["fault"]:
            sound[key] = (c, sorted({x["id"] for x in found}))
        twin = sound.get(key) if n["fault"] else None
        out.append({"dam": n["dam"], "kind": n["kind"], "case": n["case"], "flood": n["flood"], "variant": n["variant"], "fault": n["fault"] or "", "did": n.get("did") or {}, "varied": n.get("varied") or {}, "ok": bool(n.get("ok")),
                    "signs": s, "blind": blind, "found": found, "trickle": bool(checks.no_flood(checks.Exam(c, s))), "gaps": c.gaps, "effect": effect(c, twin[0]) if twin else math.nan, "twin": twin[1] if twin else []})
    return out


def rows(workers: int = 1) -> list[dict]:
    folders = sorted(p for p in RUNS.iterdir() if (p / "known.json").exists())
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            return [r for q in ex.map(one, folders, chunksize=4) for r in q]
    return [r for p in folders for r in one(p)]


def show(names: list[str], R: list[dict]) -> None:
    kinds = sorted({(r["kind"], r["fault"]) for r in R})
    for name in names:
        print(name)
        for kind in ("2d", "1d"):
            for fault in sorted({f for k, f in kinds if k == kind}):
                v = np.array([r["signs"].get(name, np.nan) for r in R if r["kind"] == kind and r["fault"] == fault], float)
                v = v[np.isfinite(v)]
                if len(v):
                    print(f"  {kind} {fault or 'SOUND':18s} n {len(v):4d}  " + "  ".join(f"{q:8.3g}" for q in np.percentile(v, (0, 5, 25, 50, 75, 95, 100))))


if __name__ == "__main__":
    R = rows(int(os.environ.get("WORKERS", "1")))
    if len(sys.argv) > 1 and sys.argv[1] == "show":
        show(sys.argv[2:], R)
    else:
        names = sorted({k for r in R for k in r["signs"]})
        X, B = (np.array([[r[w].get(k, np.nan) for k in names] for r in R], "float32") for w in ("signs", "blind"))
        np.savez_compressed(TABLE, names=np.array(names), X=X, blind=B, rows=np.array(json.dumps([{k: v for k, v in r.items() if k not in ("signs", "blind")} for r in R])))
        gaps = {}
        for r in R:
            for g in r["gaps"]:
                gaps[g] = gaps.get(g, 0) + 1
        print(len(R), "runs,", len(names), "signs;", sum(1 for r in R if not r["fault"]), "sound;", gaps)
