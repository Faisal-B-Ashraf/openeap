"""The steps of a HEC-HMS and HEC-RAS run, and how long each takes, for progress.py.

The base times were measured on Lake Needwood (14 miles of valley) with HEC-RAS 6.2 on a computer with 8 processor
cores, December 2026. Another computer is faster or slower; OpenEAP measures that while it runs.
"""

from __future__ import annotations

import copy
from typing import Optional

from ..progress import Step, about, total

HMS_S = 8.0
OPEN_S = {"look": 58.0, "2d": 15.0, "1d": 45.0}  # HEC-RAS starts, works out its tables and writes its files, whatever the length of the run
ROAD_S, LOOK_ROAD_S = 22.0, 8.0  # 1D: its table for one road, worked out again for every new geometry, and the smaller one of a first look
PER_MILLION_S = {"look": 0.75, "sunny_look": 0.4, "sunny_day": 0.22, "sunny_own": 1.4, "sdf_no_breach": 2.9, "sdf": 3.5}  # 2D, per million cells times intervals: dry cells cost little
PER_MILLION_1D_S = 21.0  # cross sections times intervals, wet or dry
LAY_S = 10.0  # laying out the cross sections
LIDAR_S = 12.0  # per million grid points downloaded
FURTHER, BANKS = "further", "banks"  # what comes before the programs where the river has to be looked at further down
NOTE = ("You can go on working on this computer meanwhile, and close this page: the run goes on. OpenEAP keeps the computer from falling asleep. Leave it switched on, and a laptop open and "
        "plugged in: on battery Windows slows programs whose windows are not in front, and goes to sleep all the same. "
        "HEC-RAS has a window of its own on the taskbar while it computes; leave it open.")
AGAIN = ("HEC-RAS can work out a wrong table for one of FEMA's bridges. OpenEAP then mends the table and runs that flood again. In our trials that was needed from never to 21 times in one run, "
         "so it can take several times as long as the size of the model says")  # 1D on FEMA's sections: road_tables.py, their_model.py


def compute_s(method: str, what: str, size: float, hours: float, step_s: float) -> float:
    """Seconds HEC-RAS needs for `hours` of flood. what: the scenario, or "look"; size: cells, or cross sections in 1D."""
    return OPEN_S["look" if method == "2d" and what == "look" else method] + (PER_MILLION_1D_S if method == "1d" else PER_MILLION_S[what]) * size * hours * 3600 / step_s / 1e6


def plan_s(b, pl, look: str = "", fresh: bool = False) -> float:
    """The same for a plan as it is written. look: "look" or "sunny_look" for a quick run, on large cells in 2D. fresh: HEC-RAS has not worked out the tables of this geometry yet (1D)."""
    step = 60.0 if pl.interval == "1MIN" else float(pl.interval.removesuffix("SEC"))
    if pl.one:
        return compute_s("1d", pl.sid, len(b.scene.sections), pl.hours + pl.one.warmup_hr, step) + (sum(not k.inline for k in b.scene.nodes) * (LOOK_ROAD_S if look else ROAD_S) if fresh else 0.0)
    return compute_s("2d", look or ("sunny_own" if pl.geometry == 2 else pl.sid), len(b.of(pl.sid).scene.cells), pl.hours, step)


def hms_steps() -> list[Step]:
    return [Step("hms", "HEC-HMS: the storm, the flow into the reservoir and over the dam", HMS_S, "hms")]


def _ground(run, v: dict, miles: float, area: float) -> tuple[bool, float]:
    """(whether the lidar of the valley is here, seconds to get it)"""
    from .ras_scene import ROOM_FT, folder

    have = any((folder(run) / "ground").glob("lidar_*.tif")) or str(v["terrain_file"]).strip().lower() != "none"
    points = (area + 2 * ROOM_FT * miles * 5280.0) / float(v["terrain_ft"]) ** 2 / 1e6
    return have, 35.0 if have else 45.0 + LIDAR_S * points


def _sections(at: list[dict], miles: float, v: dict) -> float:
    """About how many cross sections a 1D model gets. They stand closer where the bed falls steeply."""
    most, least, n, s = float(v["xs_spacing_ft"]), min(float(v["xs_closest_ft"]), float(v["xs_spacing_ft"])), 0.0, 0.0
    for a, b in zip(at[:-1], at[1:]):
        long = min(b["station_ft"], miles * 5280.0) - a["station_ft"]
        if long > 0 and "ground_ft" in a:
            slope = max((a["ground_ft"] - b["ground_ft"]) / (b["station_ft"] - a["station_ft"]), 1e-5)
            n, s = n + long / min(max(0.15 * a["depth_ft"] / slope, least), most), s + long
    return n + max(miles * 5280.0 - s, 0.0) / most


def road_steps(run) -> list[Step]:
    """What measuring the banks across the valley goes through."""
    from .ras_scene import Reach
    from .ras_settings import mesh_sqft, ras

    v = ras(run).values()
    miles = float(v["length_mi"])
    have, s = _ground(run, v, miles, mesh_sqft(Reach.of(run), float(v["margin_ft"]), miles))
    return [Step("ground", "The banks across the valley, measured in the lidar" + ("" if have else ", which is downloaded first"), 10.0 if have else s, "" if have else "web")]


def ras_steps(run, sheet) -> list[Step]:
    """What run_model in ras_model.py goes through, with sizes from the variable list, and before it the search for FEMA's model of the river."""
    from . import fema_model, roads
    from .ras_model import RUNS, wanted
    from .ras_settings import OWN_MESH, finer_step, mesh_sqft, sunny_mesh
    from .ras_scene import LOOK_CELLS, NO_FETCH, Reach

    v, reach = sheet.values(), Reach.of(run)
    how, miles = str(v["method"]), float(v["length_mi"])
    area = mesh_sqft(reach, float(v["margin_ft"]), miles)
    have, fetch_s = _ground(run, v, miles, area)
    banks = roads.measured(run, reach, v, NO_FETCH) or []
    out = [Step(fema_model.STEP, "Looking for FEMA's own HEC-RAS model of this river, and FEMA's 100-year flow through what is found", fema_model.TAKES_S)] if fema_model.due(run) else []
    out += [Step("ground", "Ground of the valley: " + ("already downloaded" if have else "lidar download") + ", and the terrain for HEC-RAS", fetch_s, "" if have else "web")]
    settle = float(v.get("warmup_hr") or 0.0)
    hours = {"sunny_day": float(v["sunny_day_hours"]) + settle}
    size = area / float(v["cell_ft"]) ** 2 if how == "2d" else _sections(reach.sections, miles, v) + (1.3 * len(banks) if v["banks"] == "open" else 0)
    step = float(v["step_s"])
    cases = roads.cases(v, banks)
    order = sorted(wanted(run), key=lambda k: k != "sunny_day")
    finds = how == "2d" and "sunny_day" in order and float(v.get("sunny_day_cell_ft") or 0.0) <= OWN_MESH * float(v["cell_ft"])
    fine, cells = sunny_mesh(v, area) if finds else (0.0, 0.0)  # the sunny-day flood may get a finer mesh of its own

    def takes(k: str) -> float:
        t = hours.get(k, float(v["sdf_hours"]) + settle)  # hours of flood
        return compute_s("2d", "sunny_own", cells, t, finer_step(step, fine / float(v["cell_ft"]))) if fine and k == "sunny_day" else compute_s(how, k, size, t, step)

    for n, case in enumerate(cases):
        part, said = f" {case}" if n else "", f", roads {case}" if case else ""  # Progress.part
        tables = sum(w.how != "open" for w in roads.decide(sheet, run, reach, banks, case)) if how == "1d" else 0
        if n:
            out.append(Step("ground" + part, f"The terrain with the roads {case}", 35.0))
        if how == "2d":
            small = min(size / 2, LOOK_CELLS)
            out += [Step("look" + part, f"First look with large cells: how far the flood spreads{said}", compute_s("2d", "look", small, float(v["sdf_hours"]), 2 * step), "2d"),
                    *([Step("sunny_look" + part, f"First look at the sunny-day flood, for a finer mesh of its own{said}", compute_s("2d", "sunny_look", small, hours["sunny_day"], 2 * step), "2d")]
                      if finds else []),
                    Step("mesh" + part, "The mesh over that ground, and the roughness of every cell from the land cover", 80.0 if fine else 55.0, "2d")]
        else:
            out += [Step("look" + part, f"Quick first looks: how high the flood rises, so that the cross sections are long enough{said}",
                         2 * (LAY_S + compute_s("1d", "look", size, float(v["sdf_hours"]), 3 * step) + tables * LOOK_ROAD_S), "1d")]
        out += [Step(k + part, f"HEC-RAS run {i} of {len(order) * len(cases)}: {RUNS[k].lower()}{said}", takes(k) + (tables * ROAD_S if k == order[0] else 0.0), how)
                for i, k in enumerate(order, 1 + n * len(order))]
        out.append(Step("results" + part, "Flood limits, depths and arrival times from the results", 15.0 if how == "2d" else 100.0, "read"))
    return out


def steps(run, what: str) -> list[Step]:
    """what: hms, ras or all. Raises HecError where the HEC-RAS list cannot be made yet."""
    from .ras_settings import ras

    out = hms_steps() if what in ("hms", "all") else []
    return out + (ras_steps(run, ras(run)) if what in ("ras", "all") else [])


def further(run, what: str, to_mi: float) -> list[Step]:
    """The same for a model that goes further down than anybody has looked: the look-up comes first. How large the model gets is known only then, so until then its parts grow with its length."""
    from ..guide import lookup
    from .ras_scene import Reach

    out, more = steps(_with(run, "ras", {"length_mi": None}), what), to_mi / Reach.of(run).length_mi
    for x in out:
        x.base_s *= more if x.pace in ("1d", "2d", "web") else 1.0
    each = run.project.models.ras.get("roads") == "each"
    return [Step(FURTHER, "Looking further down the river", sum(x.base_s for x in lookup.ahead()), "lookup"), *([Step(BANKS, "The banks across the valley, measured in the lidar", 60.0 * more, "web")] if each else []), *out]


def _with(run, program: str, changes: dict):
    """The run with some model variables set differently, for its size only."""
    p = copy.copy(run)
    p.project = run.project.model_copy(deep=True)
    own = getattr(p.project.models, program)
    for k, x in changes.items():
        own.pop(k, None) if x is None else own.update({k: x})
    return p


def ahead(run, what: str, changes: Optional[dict] = None, to_mile: Optional[float] = None) -> dict:
    """What is said before the run: {"total": "about 35 to 50 minutes", "steps": [(what, how long)], "note"}. changes: variables of the list `what`
    that the user has just set. to_mile: for a model that goes down to this mile, further than anybody has looked."""
    from ..progress import paces
    from .ras_settings import ras
    from .their_model import mark

    p = _with(run, what, changes) if changes else run
    again = what in ("ras", "all") and mark(p) and ras(p).values()["method"] == "1d"
    known, s = paces(), further(run, what, to_mile) if to_mile else steps(p, what)
    sure = all(x.pace in known for x in s if x.pace in ("hms", "1d", "2d"))
    return {"total": total(s, known), "steps": [(x.label, about(x.base_s * known.get(x.pace, 1.0))) for x in s],
            "note": NOTE + (f" FEMA's HEC-RAS model of the river is part of this model. {AGAIN}." if again else "") + ("" if sure else " The times are estimates from the size of the model; they get closer once OpenEAP has run on this computer.")}


def of_methods(run) -> dict[str, str]:
    """{"1d": "about 8 to 20 minutes", "2d": ...} for the question which of the two to build."""
    from .ras_settings import MODELS, ras

    out = {}
    for m in MODELS:
        p = _with(run, "ras", {"method": m})
        out[m] = total(ras_steps(p, ras(p)))
    return out


def of_roads(run) -> dict[str, str]:
    """{"both": "about 40 minutes", ...}: one model, or one of the blocked and one of the open roads."""
    from .ras_settings import ras

    out = {}
    for m in ("blocked", "both"):
        p = _with(run, "ras", {"roads": m})
        out[m] = total(ras_steps(p, ras(p)))
    return {**dict.fromkeys(("bridges", "open", "each"), out["blocked"]), **out}


__all__ = ["BANKS", "FURTHER", "ahead", "compute_s", "further", "hms_steps", "of_methods", "of_roads", "plan_s", "ras_steps", "road_steps", "steps"]
