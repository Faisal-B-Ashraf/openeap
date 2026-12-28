"""The exam on mistakes of kinds that nobody had thought of when the checks were written (late_faults.py), at dams that were set aside before the training.

    python late.py list <1d|2d> [<mistakes a dam>]              which mistakes each dam gets
    python late.py run <1d|2d> <worker> [<mistakes a dam>]      computes them, each dam's unaltered models first; several workers can share the work
    RUNS=late_runs python score.py together all                 what the checks, the trained part and both of them ask about

The models are made by the OpenEAP that this file belongs to, not by the older one of the training runs.
"""

from __future__ import annotations

import fcntl
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["LAB_LATE"] = "1"
import faults  # noqa: E402
import lab  # noqa: E402
import late_faults  # noqa: E402

OUT = lab.LAB / "late_runs"
DAMS = [x for x in (Path(__file__).parent / "held_out.txt").read_text().split() if not x.startswith("#")]


def plan(kind: str, many: int = 2) -> dict[str, list[str]]:
    """{dam: its cases}. The mistakes go round, so that every one comes up equally often, and the flood is drawn from those in which the mistake can show."""
    names = [k for k in late_faults.LATE if kind in faults.FAULTS[k].kinds]
    dams = [str(d) for d in np.random.default_rng(26).permutation(DAMS)]
    out = {}
    for i, dam in enumerate(dams):
        mine = [names[(i * many + j) % len(names)] for j in range(many)]
        out[dam] = [f"{np.random.default_rng(lab.seed('late', dam, k)).choice(faults.FAULTS[k].runs)}.0.{k}" for k in mine]
    return out


def run(kind: str, worker: str, many: int) -> None:
    lab.RUNS, lab.BENCH = OUT, lab.JOBS / "late_bench"
    for dam, cases in plan(kind, many).items():
        folder = OUT / f"{dam}_{kind}"
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "claim", "w") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                continue
            todo = [c for c in dict.fromkeys([*(c.rsplit(".", 1)[0] for c in cases), *cases]) if not (folder / f"{c}.json").exists()]
            if not todo or (folder / "not_built.json").exists():
                continue
            say = lambda s: print(time.strftime("%H:%M:%S"), worker, dam, kind, str(s)[:300], flush=True)  # noqa: E731
            try:
                bench = lab.Bench(dam, kind, worker, say)
            except Exception as e:  # noqa: BLE001  (one dam that can't be built must not end the night)
                say(f"NOT BUILT {type(e).__name__}: {e}")
                (folder / "not_built.json").write_text(json.dumps({"dam": dam, "kind": kind, "error": f"{type(e).__name__}: {e}"[:1500]}))
                continue
            for c in todo:
                r = bench.case(c, keep=True)
                say(f"{c} {'ok' if r.get('ok') else 'skipped' if r.get('skipped') else str(r.get('lab_error') or r.get('error'))[:200]}")
            bench.pack_away()


if __name__ == "__main__":
    what, kind, *rest = sys.argv[1:]
    if what == "list":
        print(json.dumps(plan(kind, int(rest[0]) if rest else 2), indent=1))
    else:
        run(kind, rest[0], int(rest[1]) if len(rest) > 1 else 2)
