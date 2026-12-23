"""The steps of a HEC-HMS and HEC-RAS run, and how long each takes, for progress.py.

The base times were measured on Lake Needwood (14 miles of valley) with HEC-RAS 6.2 on a computer with 8 processor
cores, December 2026. Another computer is faster or slower; OpenEAP measures that while it runs.
"""

from __future__ import annotations

import copy
from typing import Optional

from ..progress import Step, about, total

HMS_S = 8.0
OPEN_S = {"look": 58.0, "2d": 15.0, "1d": 85.0}  # HEC-RAS starts, works out its tables and writes its files, whatever the length of the run
PER_MILLION_S = {"look": 0.75, "sunny_day": 0.22, "sdf_no_breach": 2.9, "sdf": 3.5}  # 2D, per million cells times intervals: dry cells cost little
PER_MILLION_1D_S = 21.0  # cross sections times intervals, wet or dry
LAY_S = 22.0  # laying out the cross sections
LIDAR_S = 12.0  # per million grid points downloaded
NOTE = ("You can go on working on this computer meanwhile, and close this page: the run goes on. Keep the computer switched on and awake. "
        "HEC-RAS has a window of its own on the taskbar while it computes; leave it open.")


def compute_s(method: str, what: str, size: float, hours: float, step_s: float) -> float:
    """Seconds HEC-RAS needs for `hours` of flood. what: the scenario, or "look"; size: cells, or cross sections in 1D."""
    return OPEN_S["look" if method == "2d" and what == "look" else method] + (PER_MILLION_1D_S if method == "1d" else PER_MILLION_S[what]) * size * hours * 3600 / step_s / 1e6


def plan_s(b, pl, look: bool = False) -> float:
    """The same for a plan as it is written."""
    step = 60.0 if pl.interval == "1MIN" else float(pl.interval.removesuffix("SEC"))
    if pl.one:
        return compute_s("1d", pl.sid, len(b.scene.sections), pl.hours, step) + 5.0 * pl.one.warmup_hr
    return compute_s("2d", "look" if look else pl.sid, len(b.scene.cells), pl.hours, step)


def hms_steps() -> list[Step]:
    return [Step("hms", "HEC-HMS: the storm, the flow into the reservoir and over the dam", HMS_S, "hms")]


def ras_steps(run, sheet) -> list[Step]:
    """What run_model in ras_model.py goes through, with sizes from the variable list."""
    from .ras_model import RUNS, wanted
    from .ras_settings import mesh_sqft
    from .ras_scene import LOOK_CELLS, ROOM_FT, Reach, folder, openings

    v, reach = sheet.values(), Reach.of(run)
    how, miles = str(v["method"]), float(v["length_mi"])
    area = mesh_sqft(reach, float(v["margin_ft"]), miles)
    have = any((folder(run) / "ground").glob("lidar_*.tif")) or str(v["terrain_file"]).strip().lower() != "none"
    points = (area + 2 * ROOM_FT * miles * 5280.0) / float(v["terrain_ft"]) ** 2 / 1e6
    out = [Step("ground", "Ground of the valley: " + ("already downloaded" if have else "lidar download") + ", and the terrain for HEC-RAS", 35.0 if have else 45.0 + LIDAR_S * points,
                "" if have else "web")]
    hours = {"sunny_day": float(v["sunny_day_hours"])}
    size = area / float(v["cell_ft"]) ** 2 if how == "2d" else miles * 5280.0 / float(v["xs_spacing_ft"]) + (1.3 * len(openings(reach)) if v["banks"] == "open" else 0)
    step = float(v["step_s"])
    if how == "2d":
        small = min(size / 2, LOOK_CELLS)
        out += [Step("look", "First look with large cells: how far the flood spreads", compute_s("2d", "look", small, float(v["sdf_hours"]), 2 * step), "2d"),
                Step("mesh", "The mesh over that ground, and the roughness of every cell from the land cover", 55.0, "2d")]
    else:
        out += [Step("look", "Quick first looks: how high the flood rises, so that the cross sections are long enough", 2 * (LAY_S + compute_s("1d", "look", size, float(v["sdf_hours"]), 3 * step)), "1d")]
    order = sorted(wanted(run), key=lambda k: k != "sunny_day")
    out += [Step(k, f"HEC-RAS run {i} of {len(order)}: {RUNS[k].lower()}", compute_s(how, k, size, hours.get(k, float(v["sdf_hours"])), step), how) for i, k in enumerate(order, 1)]
    return out + [Step("results", "Flood limits, depths and arrival times from the results", 15.0 if how == "2d" else 80.0, "read")]


def steps(run, what: str) -> list[Step]:
    """what: hms, ras or all. Raises HecError where the HEC-RAS list cannot be made yet."""
    from .ras_settings import ras

    out = hms_steps() if what in ("hms", "all") else []
    return out + (ras_steps(run, ras(run)) if what in ("ras", "all") else [])


def _with(run, program: str, changes: dict):
    """The run with some model variables set differently, for its size only."""
    p = copy.copy(run)
    p.project = run.project.model_copy(deep=True)
    own = getattr(p.project.models, program)
    for k, x in changes.items():
        own.pop(k, None) if x is None else own.update({k: x})
    return p


def ahead(run, what: str, changes: Optional[dict] = None) -> dict:
    """What is said before the run: {"total": "about 35 to 50 minutes", "steps": [(what, how long)], "note"}. changes: variables of the list `what`
    that the user has just set."""
    from ..progress import paces

    known, s = paces(), steps(_with(run, what, changes) if changes else run, what)
    sure = all(x.pace in known for x in s if x.pace in ("hms", "1d", "2d"))
    return {"total": total(s, known), "steps": [(x.label, about(x.base_s * known.get(x.pace, 1.0))) for x in s],
            "note": NOTE + ("" if sure else " The times are estimates from the size of the model; they get closer once OpenEAP has run on this computer.")}


def of_methods(run) -> dict[str, str]:
    """{"1d": "about 8 to 20 minutes", "2d": ...} for the question which of the two to build."""
    from .ras_settings import MODELS, ras

    out = {}
    for m in MODELS:
        p = _with(run, "ras", {"method": m})
        out[m] = total(ras_steps(p, ras(p)))
    return out


__all__ = ["ahead", "compute_s", "hms_steps", "of_methods", "plan_s", "ras_steps", "steps"]
