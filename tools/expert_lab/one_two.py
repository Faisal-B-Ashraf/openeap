"""The 1D and the 2D model of the same dam, held against each other: python tools/expert_lab/one_two.py <folder of runs> [dam ...]

Both are OpenEAP's own models without a planted mistake. Places are matched by the miles along the stream map, which both count from the dam. The levels of the two can only be compared where
the ground is the same, so each row also says how far apart the beds are. A star behind the dam: the two take the roughness from different sources, so they are not the same valley. Places that the flood
does not reach in either model are left out: below a closed road that holds all of it, 1D shows the river's own flow and 2D dry ground, and that is no difference between two floods."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import kept
import lab
import table
from openeap.expert import checks, context
from openeap.hec import ras_settings
from openeap.hec.ras_scene import Reach

FLOODS = ("sunny_day", "sdf", "sdf_no_breach")
FROM_MI = 0.5  # nearer to the dam the two differ by nature: the jump of the water at the foot of the dam is no 1D flow
GONE = 0.1  # the flood has not come to a place that sees less than this share of its largest flow at the dam


def river(folder: Path, dam: str) -> list[list[float]]:
    """The stream map's line with its miles: from the record of the 1D run, whose reach is the longer one, or measured again from the model's folder where an older record lacks it."""
    if known := (table.known_of(folder / f"{dam}_1d").get("sdf", {}).get("reach") or {}).get("river"):
        return known
    r = lab.stages(lab.BENCH / f"{dam}_1d")
    r.offline = True
    return context._river(r, Reach.of(r), ras_settings.ras(r).values())


def along(folder: Path, sid: str, line: list) -> dict[str, np.ndarray]:
    """What one run shows, by the miles on the stream map."""
    c = kept.again(folder / "kept" / f"{sid}.0.zip")
    c.known = table.known_of(folder)[sid]
    c.known["reach"]["river"] = line
    e = checks.Exam(c)
    mile = np.array([e.mile(s) for s in c.s])
    keep = np.r_[True, np.diff(np.maximum.accumulate(mile)) > 1e-6]
    out = {"mile": mile[keep], **{k: np.asarray(c.along[k], float)[keep] for k in ("q_peak", "top", "bed", "t_peak")}, "dam": float(np.nanmax(c.series["dam_flow"]))}
    if sid != "sunny_day":  # the two begin at hours of their own in the same storm: 1D fills the valley first, 2D may begin later
        out["t_peak"] += float(setting(folder, "sdf_start_hr") or 0.0)
    return out


def setting(folder: Path, key: str):
    return json.loads((folder / "known.json").read_text())["values"].get(key)


def compare(one: dict, two: dict) -> np.ndarray:
    """Rows of [mile, flow in 2D, 1D over 2D in %, 1D level minus 2D level, bed minus bed, minutes that the peak of the 1D run comes later]."""
    at = one["mile"][(one["mile"] >= max(FROM_MI, two["mile"][0])) & (one["mile"] <= min(one["mile"][-1], two["mile"][-1]))]
    f = lambda q, k: np.interp(at, q["mile"], q[k])  # noqa: E731
    at = at[(f(one, "q_peak") >= GONE * one["dam"]) | (f(two, "q_peak") >= GONE * two["dam"])]
    return np.column_stack([at, f(two, "q_peak"), 100 * (f(one, "q_peak") / np.maximum(f(two, "q_peak"), 1.0) - 1), f(one, "top") - f(two, "top"), f(one, "bed") - f(two, "bed"), 60 * (f(one, "t_peak") - f(two, "t_peak"))])


def main(folder: Path, dams: list[str]) -> None:
    dams = dams or sorted({p.name[:-3] for p in folder.glob("*_1d")} & {p.name[:-3] for p in folder.glob("*_2d")})
    print("dam      flood          places  to mile | flow, 1D against 2D: median, 10% and 90% | level, ft: median, 10% and 90% | peak later, min")
    for dam in dams:
        line = river(folder, dam)
        star = "" if setting(folder / f"{dam}_1d", "n_by") == setting(folder / f"{dam}_2d", "n_by") else "*"
        for sid in FLOODS:
            if not all((folder / f"{dam}_{k}" / "kept" / f"{sid}.0.zip").exists() for k in ("1d", "2d")):
                continue
            r = compare(*(along(folder / f"{dam}_{k}", sid, line) for k in ("1d", "2d")))
            if len(r) < 3:
                print(f"{dam + star:8s} {sid:14s} {len(r):5d}  the flood ends above in both", flush=True)
                continue
            q, h = (np.percentile(r[:, k], [50, 10, 90]) for k in (2, 3))
            print(f"{dam + star:8s} {sid:14s} {len(r):5d}  {r[-1, 0]:7.2f} | {q[0]:7.1f}% {q[1]:7.1f}% {q[2]:7.1f}% | {h[0]:6.1f} {h[1]:6.1f} {h[2]:6.1f} | {np.median(r[:, 5]):6.0f}", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
