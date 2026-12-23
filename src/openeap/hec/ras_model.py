"""Build the HEC-RAS model of the project, run it, and put its results where the EAP reads them.

The flows come from the HEC-HMS run (hms_model.py). Every other number is on the HEC-RAS list (ras_settings.py). The runs:

  sdf_no_breach   the design flood with the dam intact: the reference for arrival times and for the breach's own effect
  sdf             the same flood, the dam failing at the highest pool
  sunny_day       the dam failing on a clear day from normal pool
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import hms_model, ras_cover, ras_files, ras_read, ras_run
from . import ras_settings as RS
from .hms_model import HecError
from .programs import Program, find_ras
from .ras_files import Breach, Plan
from .ras_scene import Built, build, folder, outline

RUNS = {"sdf_no_breach": "Design flood, dam intact", "sdf": "Design flood breach", "sunny_day": "Sunny-day breach"}
PLAN_TIMEOUT_S = 6 * 3600
LONGEST_DRY_HR = 72.0  # a sunny-day run that OpenEAP lengthens by itself stops here


def results(run) -> Path:
    return folder(run) / "results"


def wanted(run) -> list[str]:
    """The runs this EAP needs, dam intact first."""
    from ..pipeline import required_scenarios

    need = required_scenarios(run.project)
    return [k for k in RUNS if k == "sdf_no_breach" or (k in need and run.record.get(f"breach.{k}.selected_method"))]


def inputs(run, sheet=None) -> dict:
    """Everything that decides the results, for telling whether they are still current."""
    s = sheet or RS.ras(run)
    d = run.project.dam
    hms, _ = hms_model.current(run)
    return {"variables": {k: v for k, v in s.values().items()}, "runs": wanted(run),
            "hms": hms.meta.get("fingerprint") if hms is not None else None,
            "dam": [d.crest, d.crest_length_ft, d.height_ft, [[o.crest_elev_ft, o.length_ft, o.coefficient] for o in d.outlets]],
            "places": [[x.name, x.latitude, x.longitude] for x in run.project.downstream]}


def fingerprint(x: dict) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:16]


def current(run) -> tuple[Optional[dict], str]:
    """(what was run, "") when the results match today's inputs, (None, "") when there are none, (None, why) when they are old."""
    f = folder(run) / "openeap_run.json"
    if not f.exists() or not (results(run) / "profiles.csv").exists():
        return None, ""
    try:
        meta = json.loads(f.read_text())
        now = fingerprint(inputs(run))
    except (OSError, ValueError, HecError) as e:
        return None, f"The HEC-RAS results cannot be matched to the inputs ({e}). Run HEC-RAS again."
    if meta.get("fingerprint") != now:
        return None, "The inputs changed since HEC-RAS ran, so its results are out of date. Run HEC-RAS again."
    return meta, ""


# ------------------------------------------------------------------ plans


def _interval(seconds: float) -> str:
    return "1MIN" if seconds == 60 else f"{seconds:g}SEC"


def _minutes(m: int) -> str:
    return f"{m}MIN"


def _slice(t: np.ndarray, q: np.ndarray, start: float, hours: float, dt: int) -> np.ndarray:
    """q from `start` for `hours`, at dt minutes, holding the last value past its end."""
    x = start + np.arange(int(np.ceil(hours * 60 / dt)) + 1) * dt / 60.0
    return np.interp(x, t, q)


def breach_of(sid: str, v: dict, d, b: Built, wants: float) -> tuple[Breach, list[str]]:
    """The breach of one run, moved along the dam and up from the streambed where the ground asks for it."""
    notes = []
    off = b.datum
    bed = d.streambed_elev_ft + off
    if bed < b.low_ground + 0.1:
        notes.append(f"The breach stops at {b.low_ground + 0.1 - off:.1f} ft, the lowest ground or water the lidar shows at the foot of the dam "
                     f"(the streambed is {d.streambed_elev_ft:g} ft).")
        bed = b.low_ground + 0.1
    w, z = float(v[f"{sid}_bottom_width_ft"]), float(v[f"{sid}_side_slope"])
    half = w / 2 + z * (d.crest + off - bed)
    lo, hi = b.dam_from + half, b.dam_to - half
    c = float(np.clip(b.breach_sta, lo, hi)) if lo <= hi else (b.dam_from + b.dam_to) / 2
    if lo > hi:
        notes.append(f"The {RS.WORDS[sid].lower()} is wider at the top ({2 * half:.0f} ft) than the dam is long ({b.dam_to - b.dam_from:.0f} ft).")
    pool = float(v[f"{sid}_trigger_ft"])
    pipe = v[f"{sid}_mode"] == "piping"
    return Breach(round(c, 1), round(w, 1), round(bed, 2), z, z, pipe, round(float(v[f"{sid}_formation_hr"]), 3), float(v[f"{sid}_weir_coef"]),
                  round(wants + off, 2), float(v["piping_coef"]), round((bed + pool + off) / 2, 2), v["progression"]), notes


def make_plans(run, v: dict, b: Built, hms) -> tuple[list[Plan], list[str]]:
    from .settings import hms as hms_list

    d, off = run.project.dam, b.datum
    t0 = hms_model._start(hms_list(run))
    dt = int(round((hms.t_hr[1] - hms.t_hr[0]) * 60))
    first, n_sdf, n_dry = float(v["sdf_start_hr"]), float(v["sdf_hours"]), float(v["sunny_day_hours"])
    if first >= hms.t_hr[-1]:
        raise HecError("The design flood runs start after the HEC-HMS run ends. Lower the start on the HEC-RAS list.")
    common = {"interval": _interval(float(v["step_s"])), "mapping_interval": _minutes(int(v["mapping_min"])), "equation": int(v["equation"]),
              "courant": (float(v["courant_max"]), float(v["courant_min"])) if v["adjust_step"] else None, "theta": float(v["theta"]),
              "ws_tol": float(v["ws_tol_ft"]), "volume_tol": float(v["volume_tol_ft"]), "max_iterations": int(v["max_iterations"]),
              "eddy_viscosity": float(v["eddy"]) or None, "cores": int(v["cores"]), "submergence_exponent": float(v["submergence_exponent"]),
              "link_iterations": int(v["link_iterations"]), "link_flow_tol_pct": float(v["link_flow_tol_pct"])}
    storm, dry = {}, {}
    for i in b.scene.inflows:
        q, base = np.zeros(int(np.ceil(n_sdf * 60 / dt)) + 1), 0.0
        for t in i.streams:
            mean = float(t.get("mean_flow_cfs") or 0.0)
            h = hms.side.get(str(t.get("comid")))
            q += _slice(hms.t_hr[:len(h)], h, first, n_sdf, dt) if h is not None else mean
            base += mean
        storm[i.name], dry[i.name] = (dt, q), (60, np.full(int(np.ceil(n_dry)) + 1, base))
    inflow = (dt, _slice(hms.t_hr, hms.inflow, first, n_sdf, dt))
    pool0 = float(np.interp(first, hms.t_hr, hms.elev))
    out, notes = [], []
    for sid in wanted(run):
        br = None
        if sid != "sdf_no_breach":
            br, said = breach_of(sid, v, d, b, float(v[f"{sid}_trigger_ft"]))
            notes += said
        if sid == "sunny_day":
            p0 = max(float(run.record.get("breach.sunny_day.failure_pool_elev_ft")), float(v["sunny_day_trigger_ft"]))
            out.append(Plan(sid, RUNS[sid], t0, n_dry, round(p0 + off, 2), (60, np.full(int(np.ceil(n_dry)) + 1, float(v["sunny_inflow_cfs"]))), dry, br,
                            **common))
        else:
            out.append(Plan(sid, RUNS[sid], t0 + timedelta(hours=first), n_sdf, round(pool0 + off, 2), inflow, storm, br, **common))
    return out, list(dict.fromkeys(notes))


# ------------------------------------------------------------------ writing and running


def write_model(run, say: Callable[[str], None] = lambda s: None, version: str = "6.20", http=None, look: bool = False, wet=None):
    """Write the whole HEC-RAS project. Returns (built scene, plans, .prj file, notes). look, wet: see ras_scene.build."""
    from pyproj import CRS

    hms, why = hms_model.current(run)
    if hms is None:
        raise HecError((why or "HEC-HMS has not run yet.") + " HEC-RAS takes its flows from it, so run HEC-HMS first.")
    sheet = RS.ras(run)
    v = sheet.values()
    try:
        b = build(run, sheet, http, say, look, wet)
    except ValueError as e:
        raise HecError(f"The HEC-RAS geometry could not be made: {e}") from None
    plans, notes = make_plans(run, v, b, hms)
    out = folder(run) / "model"
    prj = ras_files.write(b.scene, plans, out, version, cover=b.cover is not None)
    if b.cover is not None:
        ras_cover.write_layer(out / ras_cover.FOLDER, b.cover.codes, b.cover.x0, b.cover.y1, b.cover.step, b.epsg, b.cover.table)
    (out / "Terrain").mkdir(exist_ok=True)
    (out / "Terrain" / "Projection.prj").write_text(CRS.from_epsg(b.epsg).to_wkt("WKT1_ESRI"))
    if wet is None:  # the first look already has the same ground
        b.ground.save(out / "Terrain" / "ground_ft.tif")
    (folder(run) / "layout.geojson").write_text(json.dumps(outline(b)))
    return b, plans, prj, b.notes + notes


def run_model(run, say: Callable[[str], None] = lambda s: None, prog: Optional[Program] = None, http=None, timeout_s: float = PLAN_TIMEOUT_S) -> dict:
    """Write the model, compute every run in HEC-RAS and write the results. Raises HecError with the reason when it cannot."""
    prog = prog or find_ras()
    if not prog.usable:
        raise HecError(prog.message())
    sheet = RS.ras(run)
    fp, v = fingerprint(inputs(run, sheet)), sheet.values()
    say(f"Values from the list: cells {v['cell_ft']:g} ft, Manning's n {v['manning_n']:g}, interval {v['step_s']:g} s, "
        f"{v['length_mi']:g} miles of river")
    b, plans, prj, _ = write_model(run, say, ras_run.version_text(prog), http, look=True)
    ras_run.make_terrain(prog, prj.parent / "Terrain" / "ground_ft.tif", prj.parent / "Terrain" / "Projection.prj",
                         prj.parent / "Terrain" / "Terrain.hdf", say)
    wet = _first_look(plans, b, v, prj, prog, timeout_s, say)
    b, plans, prj, notes = write_model(run, say, ras_run.version_text(prog), http, wet=wet)
    notes += _land_cover(b, plans, prj, prog, timeout_s, say)
    wide: list[str] = []

    done: dict[str, ras_read.Plan] = {}
    for k, (i, pl) in enumerate(sorted(enumerate(plans, 1), key=lambda x: x[1].sid != "sunny_day"), 1):  # the quickest first
        if pl.sid == "sdf" and "sdf_no_breach" in done:
            notes += _reach_trigger(pl, done["sdf_no_breach"], b, prj, i, prog)
        say(f"Running HEC-RAS {prog.version}, {k} of {len(plans)}: {pl.title.lower()} ({pl.hours:g} hours of flood)")
        r = ras_read.read(ras_run.compute(prog, prj, i, timeout_s, say), pl.sid)
        while pl.sid == "sunny_day" and ras_read.still_rising(r) and not sheet.var("sunny_day_hours").changed and pl.hours < LONGEST_DRY_HR:
            _longer(pl, min(2 * pl.hours, LONGEST_DRY_HR), b, prj, i, prog)
            say(f"The flood was still moving down the valley when the run ended. Running it again for {pl.hours:g} hours")
            r = ras_read.read(ras_run.compute(prog, prj, i, timeout_s, say), pl.sid)
            notes = [n for n in notes if "The sunny-day run was made" not in n] + [f"The sunny-day run was made {pl.hours:g} hours long, so that the flood gets through."]
        if pl.breach is not None and r.breach_hr is None:
            raise HecError(f"The dam did not breach in the {pl.title.lower()} run: the pool reached {r.pool.max() - b.datum:.2f} ft and the breach starts at "
                           f"{pl.breach.trigger_elev - b.datum:.2f} ft. Lower that number on the HEC-RAS list.")
        say(f"{pl.title}: peak flow at the dam {r.dam_flow.max():,.0f} cfs, highest pool {r.pool.max() - b.datum:.2f} ft")
        if ras_read.smooth_fall(r, b.scene.elev_volume, pl.pool_inflow):
            notes.append(f"{pl.title}: after the peak the water stands almost level on both sides of the breach, and the flow HEC-RAS writes for it jumps from step to "
                         "step. The hydrograph at the dam therefore follows the falling pool from there on. The water in the valley is not changed.")
        done[pl.sid] = r
        n = ras_read.still_rising(r)
        if n and pl.sid != "sdf_no_breach":
            wide.append(f"The {pl.title.lower()} was still rising in {n} cells when its run ended, so the highest water there may be missing. Make that run "
                        "longer on the HEC-RAS list.")
        if pl.sid != "sunny_day" and r.outlet_flow.max() < 0.01 * r.dam_flow.max():
            wide.append(f"Almost no water left the model at its downstream end in the {pl.title.lower()} run, so the depths near the end are too high or the run "
                        "is too short. Look at the downstream end on the map before using the results.")
        n = len(ras_read.touches_edge(r, b.scene))
        if n > 3:
            wide.append(f"The {pl.title.lower()} touches the edge of the mesh in {n} cells, so its limit is cut off there. Give it more room on the HEC-RAS list.")
    done = {k: done[k] for k in RUNS if k in done}
    say("Reading the results: flood limits, depths and arrival times")
    summary = ras_read.write_results(done, b, run, results(run), f"HEC-RAS {prog.version}", notes + wide,
                                     {pl.sid: _volume(pl) for pl in plans})
    meta = {"fingerprint": fp, "version": prog.version, "cells": len(b.scene.cells), "notes": notes + wide, "summary": summary,
            "project": str(prj)}
    (folder(run) / "openeap_run.json").write_text(json.dumps(meta, indent=1))
    return meta


def _land_cover(b: Built, plans: list[Plan], prj: Path, prog: Program, timeout_s: float, say) -> list[str]:
    """Have HEC-RAS work out Manning's n of every cell face from the land cover. HEC-RAS writes its own geometry file (.g01.hdf) when it first
    computes a plan, and only that file can point to a land cover layer, so a plan of a few minutes goes first."""
    if b.cover is None:
        return []
    say("HEC-RAS is working out Manning's n for every cell face from the land cover and the stream channel")
    text = prj.with_suffix(".p01").read_bytes()
    short = replace(plans[0], hours=2 * int(plans[0].mapping_interval.removesuffix("MIN")) / 60)
    prj.with_suffix(".p01").write_bytes(ras_files.plan(short, 1, ras_run.version_text(prog)).replace("\n", "\r\n").encode("ascii", "replace"))
    try:
        ras_run.compute(prog, prj, 1, timeout_s, say)
        g = prj.with_suffix(".g01.hdf")
        ras_cover.associate(g, prj.parent / ras_cover.FOLDER / f"{ras_cover.LAYER}.hdf")
        said = ras_run.property_tables(prog, g)
        n = ras_cover.used(g, ras_files.AREA)
    finally:
        prj.with_suffix(".p01").write_bytes(text)
    if n is None or n[1] == n[2] == n[0]:
        raise HecError("HEC-RAS did not take Manning's n from the land cover layer. Choose one value for the whole valley on the HEC-RAS list to go on "
                       f"without it. {said[-300:]}")
    say(f"Manning's n over the cell faces: {n[0]:.3f} to {n[2]:.3f}, half of them under {n[1]:.3f}")
    return []


def _volume(pl: Plan) -> float:
    """What flows into the reservoir while the plan runs, ac-ft."""
    dt, q = pl.pool_inflow
    q = np.asarray(q, float)[:int(np.ceil(pl.hours * 60 / dt)) + 1]
    return float(np.trapezoid(q) * dt * 60 / 43560)


def _first_look(plans: list[Plan], b: Built, v: dict, prj: Path, prog: Program, timeout_s: float, say):
    """The ground the largest flood covers, from a quick run on a wide mesh of large cells."""
    i, pl = next(((i, p) for i, p in enumerate(plans, 1) if p.sid == "sdf"), (len(plans), plans[-1]))
    longer = [x for x in RS.SECONDS if x <= float(v["step_s"]) * b.scene.cell_ft / float(v["cell_ft"])]  # larger cells allow longer steps
    quick = replace(pl, interval=_interval(max(longer)))
    if pl.breach is not None:  # certain to fail, also when the pool comes up a little lower than in HEC-HMS
        quick.breach = replace(pl.breach, trigger_elev=round(pl.breach.trigger_elev - 1.0, 2))
    say(f"A first look at how far the flood spreads ({pl.title.lower()}, cells of {b.scene.cell_ft:g} ft)")
    prj.with_suffix(f".p{i:02d}").write_bytes(ras_files.plan(quick, i, ras_run.version_text(prog)).replace("\n", "\r\n").encode("ascii", "replace"))
    r = ras_read.read(ras_run.compute(prog, prj, i, timeout_s, say), pl.sid)
    return ras_read.wet_ground(r, b.scene)


def _longer(pl: Plan, hours: float, b: Built, prj: Path, number: int, prog: Program) -> None:
    """The same plan for more hours, its inflows held at their last value."""
    def hold(x: tuple[int, np.ndarray]) -> tuple[int, np.ndarray]:
        n = int(np.ceil(hours * 60 / x[0])) + 1
        return x[0], np.pad(x[1], (0, max(n - len(x[1]), 0)), mode="edge")

    pl.hours, pl.pool_inflow = hours, hold(pl.pool_inflow)
    pl.side_inflows = {k: hold(q) for k, q in pl.side_inflows.items()}
    v = ras_run.version_text(prog)
    for ext, text in (("u", ras_files.flow(b.scene, pl, v)), ("p", ras_files.plan(pl, number, v))):
        prj.with_suffix(f".{ext}{number:02d}").write_bytes(text.replace("\n", "\r\n").encode("ascii", "replace"))


def _reach_trigger(pl: Plan, intact: ras_read.Plan, b: Built, prj: Path, number: int, prog: Program) -> list[str]:
    """HEC-RAS's own highest pool can fall a little short of HEC-HMS's; the breach must still start there."""
    top = float(intact.pool.max())
    if pl.breach is None or pl.breach.trigger_elev <= top - 0.02:
        return []
    old, pl.breach.trigger_elev = pl.breach.trigger_elev, round(top - 0.05, 2)
    v = ras_run.version_text(prog)
    prj.with_suffix(f".p{number:02d}").write_bytes(ras_files.plan(pl, number, v).replace("\n", "\r\n").encode("ascii", "replace"))
    return [f"The pool in HEC-RAS peaks at {top - b.datum:.2f} ft, so the breach starts at {pl.breach.trigger_elev - b.datum:.2f} ft instead of "
            f"{old - b.datum:.2f} ft." + ("" if old - top < 0.5 else " That is well under the HEC-HMS pool: compare the spillway and the inflow in the two "
                                          "models before using the results.")]
