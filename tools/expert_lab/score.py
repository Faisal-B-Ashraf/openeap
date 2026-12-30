"""How well the rules do on the lab's runs: which planted mistakes they name, and what they say about unaltered runs.

    python score.py              the table: named, noticed or missed for each mistake, and the false alarms on unaltered runs
    python score.py list [id]    run by run, for one mistake or one finding
    python score.py together [all] [without <dam,dam>]   the checks, the trained part and both as in OpenEAP, at the dams set aside before the training (or at all of them)

A mistake counts as named when a finding says what was done, as noticed when some finding asks about the run that its sound twin does not get and that is not about a choice. effect: how much the mistake changed the
answer against the sound twin; one that changed next to nothing need not be found.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from table import rows  # noqa: E402

from openeap.expert.trained import CHOICES  # noqa: E402

# mistakes that the checks know by another name
ALSO = {"storm_other": {"inflow_units", "inflow_routed", "inflow_other"}, "inflow_interval": {"inflow_other", "inflow_routed", "inflow_units"}, "spillway_low": {"spillway_missing", "crest_low"},
        "no_warmup": {"start_jump"}, "double_soon": {"breach_uneven"}, "road_table_low": {"road_table_short", "road_table_step"}, "tables_low": {"sections_narrow"},
        "n_slip": {"n_low", "n_high"}, "n_low": {"n_slip"}, "n_high": {"n_slip"}, "outlet_flat": {"outlet_steep"}, "crest_high": {"datum_shift"}, "crest_low": {"datum_shift"},
        "storage_units": {"storage_off"}, "storage_lidar": {"storage_off"}, "storage_datum": {"storage_off"}, "inflow_routed": {"inflow_other"}, "breach_shallow": {"ground_high"},
        "start_late": {"starts_late"}, "length_slip": {"lengths_wrong"}, "sections_swapped": {"section_spike"}, "crest_notch": {"crest_low"}}
SMALL = 0.05  # an effect on the answer below this share is none


def verdict(r: dict) -> str:
    asks = {x["id"] for x in r["found"] if x["severity"] != "note"}
    if asks & ({r["fault"]} | ALSO.get(r["fault"], set())):
        return "named"
    if {x["id"] for x in r["found"]} & {r["fault"]}:
        return "as a note"
    return "noticed" if asks - set(r["twin"]) - CHOICES else "missed"


def together(R: list[dict], which: str = "set_aside", without: set = frozenset()) -> None:
    """Mistakes without an effect and unaltered runs on which the lab saved time do not count, as in the training. A question about a choice is none about a mistake."""
    from faults import FAULTS
    from openeap.expert import trained
    from openeap.expert.finding import Finding
    from train import RAS, lab_limit

    for kind in ("1d", "2d"):
        m = trained.model(kind)
        Q = [r for r in R if r["kind"] == kind and r.get("ok") and r["dam"] not in without and (which == "all" or r["dam"] in m.about["set_aside"]) and (r["effect"] >= SMALL if r["fault"] else not lab_limit(r))]
        count, named, first, missed, hints, new = {"sound": [0, 0, 0, 0], "wrong": [0, 0, 0, 0]}, 0, 0, {}, {"sound": 0, "wrong": 0}, [0, 0, 0, 0]
        for r in Q:
            checks = [Finding(x["id"], x["severity"], x["says"], confidence=x["sure"]) for x in r["found"]]
            asks = lambda found: any(f.severity != "note" and f.id not in CHOICES for f in found)  # noqa: E731
            x = m.vector(r["signs"])
            joined = checks if r.get("trickle") else trained.join(kind, r["signs"], list(checks))  # as doctor.seen: where the failure lets out next to nothing, the trained part isn't asked
            trees, by_checks, both = not r.get("trickle") and bool(m.score(x) > m.limits(x)[0]), asks(checks), asks(joined)
            hints["wrong" if r["fault"] else "sound"] += any(f.source == "model" and f.severity == "note" for f in joined)
            row = count["wrong" if r["fault"] else "sound"]
            for i, v in enumerate((True, by_checks, trees, both)):
                row[i] += v
                new[i] += v and bool(r["fault"]) and r["fault"] not in FAULTS  # a kind of the extra exam, which the trees have not learned
            if r["fault"]:
                named += verdict(r) in ("named", "as a note")
                first += trees and m.pages[int(np.argmax(m.which(x)))] in {RAS.get(r["fault"], r["fault"])} | ALSO.get(r["fault"], set())
                if not both:
                    missed[r["fault"]] = missed.get(r["fault"], 0) + 1
        print(f"{kind}: {len({r['dam'] for r in Q})} dams, {count['sound'][0]} unaltered runs, {count['wrong'][0]} with a mistake that changes the flood by {SMALL:.0%} or more")
        for k, (n, *rest) in count.items():
            print(f"  asked about of the {k} ones: " + ", ".join(f"{who} {v} ({v / max(n, 1):.1%})" for who, v in zip(("the checks", "the trained part", "both"), rest)) + f"; the trained part gives a hint at {hints[k]} more")
        print(f"  the right cause named by the checks {named / max(count['wrong'][0], 1):.1%}, first of the trained part's guesses where it asks {first / max(count['wrong'][2], 1):.1%}; missed by both: {missed}")
        if new[0]:
            print(f"  of the wrong ones {new[0]} have a mistake of the extra exam's kinds: the checks ask about {new[1]}, the trained part about {new[2]}, both about {new[3]}")


def main() -> None:
    R = rows(int(os.environ.get("WORKERS", "1")))
    if len(sys.argv) > 1 and sys.argv[1] == "together":
        at = sys.argv.index("without") if "without" in sys.argv else None
        return together(R, "all" if "all" in sys.argv[2:3] else "set_aside", set(sys.argv[at + 1].split(",")) if at else frozenset())
    bad, good = [r for r in R if r["fault"]], [r for r in R if not r["fault"]]
    if len(sys.argv) > 1 and sys.argv[1] == "list":
        for r in R:
            if len(sys.argv) < 3 or sys.argv[2] == r["fault"] or sys.argv[2] in {x["id"] for x in r["found"]} and not r["fault"]:
                print(r["dam"], r["kind"], r["case"], f"| {verdict(r)}, effect {r['effect']:.2f}, did {r['did']}" if r["fault"] else "| sound", "|", "; ".join(f"{x['severity']} {x['id']}: {x['says'][:170]}" for x in r["found"]))
        return
    print(f"{len(bad)} runs with a mistake, {len(good)} unaltered ones, {len({r['dam'] for r in R})} dams")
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
        print(f"  sound: {len(q)} runs, {sum(not a - CHOICES for a in asks)} without a question, {sum(bool(a & CHOICES) for a in asks)} asked about a choice, not a mistake (a closed road that stops the flood, a drowned breach); " + ", ".join(f"{i} {s} {n}" for (i, s), n in sorted(count.items(), key=lambda t: -t[1])))
    gaps: dict[str, int] = {}
    for r in R:
        for g in r["gaps"]:
            gaps[g] = gaps.get(g, 0) + 1
    print("\nchecks that broke:", gaps or "none")


if __name__ == "__main__":
    main()
