"""The list of all the lab's river stretches: what FEMA has there, how close OpenEAP's model comes, and what that makes it.

    python stretches.py      writes SHARED/stretches.csv out of the results of run.py (own lidar model: "b", on FEMA's model: "th")"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter

import county as C
import numpy as np
import run as R
import study as St
from openeap.hec.fema_check import place
from openeap.hec.ras_scene import projection

MATCH_FT, FIRST_MI, FT_PER_MI = 0.5, 6.0, 5280.0
ENOUGH = 3  # sections: one or two say little about a stretch


def published(nid: str, where: str) -> list[float]:
    """At what miles below the dam FEMA prints a level of the 100-year flood."""
    line = R.flowline(R.project(nid))
    x, y = line[0][:2]
    epsg = (32600 if y > 0 else 32700) + int((x + 180) // 6) + 1
    if not (R.HOME / "fis" / where).exists():
        C.fetch(R.HOME / "fis", where)
    to = projection(epsg)
    at = place(St.study(line, R.HOME / "fis" / where), np.column_stack(to.transform(*np.array([p[:2] for p in line], float).T)), epsg)
    unit = 1.0 if "foot" in to.target_crs.axis_info[0].unit_name else 3.28084
    return [q.s * unit / FT_PER_MI for q in at if q.s * unit / FT_PER_MI <= FIRST_MI]


def score(nid: str, name: str, way: str = "1d") -> tuple[int, int, float | None, str]:
    """(sections within the limit, sections that count, the worst, why it did not run)"""
    f = R.SHARED / "results" / name / f"{nid}_{way}.json"
    if not f.exists():
        return 0, 0, None, "not run"
    d = json.loads(f.read_text())
    if d.get("error"):
        return 0, 0, None, d["error"][:160]
    v = [x["diff_ft"] for x in d["table"] if x["counts"]]
    return sum(abs(x) <= MATCH_FT for x in v), len(v), max(v, key=abs, default=None), ""


def main() -> None:
    rows = []
    for dam in csv.DictReader((R.SHARED / "dams.csv").open()):
        if dam["set_aside"] == "yes":
            continue
        nid = dam["nid_id"]
        row = {"nid_id": nid, "state": dam["state"], "fema_levels": "", "first_mile": "", "fema_models": 0}
        try:
            at = published(nid, dam["county_map"])
            row |= {"fema_levels": len(at), "first_mile": round(min(at), 2) if at else ""}
        except Exception as e:  # noqa: BLE001 (one dam must not end the list)
            row["fema_levels"] = f"{type(e).__name__}: {str(e)[:80]}"
        m = R.SHARED / "models" / nid / "models.json"
        row["fema_models"] = len(R.their_models(nid)) if m.exists() else 0
        for name, title in (("b", "own"), ("th", "on_fema")):
            good, many, worst, why = score(nid, name)
            row |= {f"{title}_within": good, f"{title}_sections": many, f"{title}_worst_ft": "" if worst is None else round(worst, 2), f"{title}_note": why}
        passed = [t for t in ("own", "on_fema") if 0 < row[f"{t}_sections"] == row[f"{t}_within"]]
        few = passed and max(row[f"{t}_sections"] for t in passed) < ENOUGH
        row["result"] = ("within 0.5 ft in 1D, but at one or two sections only" if few else "within 0.5 ft in 1D" if passed else "misses" if row["own_sections"] or row["on_fema_sections"] else
                         "no FEMA level on this stretch" if not row["fema_levels"] else "FEMA's levels there, not compared yet")
        rows.append(row)
        print(*row.values(), sep=" | ", flush=True)
    with (R.SHARED / "stretches.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(Counter(r["result"] for r in rows), file=sys.stderr)


if __name__ == "__main__":
    main()
