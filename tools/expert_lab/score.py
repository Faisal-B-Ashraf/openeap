"""How well the rules do on the lab's runs: which planted mistakes they name, and what they say about sound runs.

    python score.py              the table: named, noticed or missed for each mistake, and the false alarms on sound runs
    python score.py list [id]    run by run, for one mistake or one finding

A mistake counts as named when a finding says what was done, as noticed when some finding asks about the run that its sound twin does not get. effect: how much the mistake changed the
answer against the sound twin; one that changed next to nothing need not be found.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from table import rows  # noqa: E402

# mistakes that the checks know by another name
ALSO = {"storm_other": {"inflow_units", "inflow_routed", "inflow_other"}, "inflow_interval": {"inflow_other", "inflow_routed", "inflow_units"}, "spillway_low": {"spillway_missing", "crest_low"},
        "no_warmup": {"start_jump"}, "double_soon": {"breach_uneven"}, "road_table_low": {"road_table_short", "road_table_step"}, "tables_low": {"sections_narrow"},
        "n_slip": {"n_low", "n_high"}, "n_low": {"n_slip"}, "n_high": {"n_slip"}, "outlet_flat": {"outlet_steep"}, "crest_high": {"datum_shift"}, "crest_low": {"datum_shift"},
        "storage_units": {"storage_off"}, "storage_lidar": {"storage_off"}, "storage_datum": {"storage_off"}, "inflow_routed": {"inflow_other"}, "breach_shallow": {"ground_high"}}
SMALL = 0.05  # an effect on the answer below this share is none
BY_CHOICE = {"flood_stopped"}  # right at a sound run too: it asks about the user's own choice, to take a road as closed, and not about a mistake


def verdict(r: dict) -> str:
    asks = {x["id"] for x in r["found"] if x["severity"] != "note"}
    if asks & ({r["fault"]} | ALSO.get(r["fault"], set())):
        return "named"
    if {x["id"] for x in r["found"]} & {r["fault"]}:
        return "as a note"
    return "noticed" if asks - set(r["twin"]) else "missed"


def main() -> None:
    R = rows(int(os.environ.get("WORKERS", "1")))
    bad, good = [r for r in R if r["fault"]], [r for r in R if not r["fault"]]
    if len(sys.argv) > 1 and sys.argv[1] == "list":
        for r in R:
            if len(sys.argv) < 3 or sys.argv[2] == r["fault"] or sys.argv[2] in {x["id"] for x in r["found"]} and not r["fault"]:
                print(r["dam"], r["kind"], r["case"], f"| {verdict(r)}, effect {r['effect']:.2f}, did {r['did']}" if r["fault"] else "| sound", "|", "; ".join(f"{x['severity']} {x['id']}: {x['says'][:170]}" for x in r["found"]))
        return
    print(f"{len(bad)} runs with a mistake, {len(good)} sound ones, {len({r['dam'] for r in R})} dams")
    for kind in ("2d", "1d"):
        print(f"\n{kind}: mistake, runs, named, noticed, missed (of these with an effect of {SMALL:.0%} or more), median effect")
        for f in sorted({r["fault"] for r in bad if r["kind"] == kind}):
            q = [r for r in bad if r["fault"] == f and r["kind"] == kind]
            v = [verdict(r) for r in q]
            big = sum(1 for r, x in zip(q, v) if x == "missed" and not r["effect"] < SMALL)
            print(f"  {f:18s} {len(q):3d}  {v.count('named') + v.count('as a note'):3d} {v.count('noticed'):3d} {v.count('missed'):3d} ({big})  {np.nanmedian([r['effect'] for r in q]):.2f}   " +
                  ", ".join(sorted({x["id"] for r, w in zip(q, v) if w == "noticed" for x in r["found"] if x["severity"] != "note" and x["id"] not in r["twin"]})))
        q = [r for r in good if r["kind"] == kind]
        count: dict[tuple[str, str], int] = {}
        for r in q:
            for key in {(x["id"], x["severity"]) for x in r["found"]}:
                count[key] = count.get(key, 0) + 1
        asks = [{x["id"] for x in r["found"] if x["severity"] != "note"} for r in q]
        print(f"  sound: {len(q)} runs, {sum(not a - BY_CHOICE for a in asks)} without a question, {sum(bool(a & BY_CHOICE) for a in asks)} where a closed road stops the flood (a choice, not a mistake); " + ", ".join(f"{i} {s} {n}" for (i, s), n in sorted(count.items(), key=lambda t: -t[1])))
    gaps: dict[str, int] = {}
    for r in R:
        for g in r["gaps"]:
            gaps[g] = gaps.get(g, 0) + 1
    print("\nchecks that broke:", gaps or "none")


if __name__ == "__main__":
    main()
