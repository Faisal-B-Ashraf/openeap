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

from . import hms_model, ras_files, ras_read, ras_run
from . import ras_settings as RS
from .hms_model import HecError
from .programs import Program, find_ras
from .ras_files import Breach, Plan
from .ras_scene import Built, build, folder, outline

RUNS = {"sdf_no_breach": "Design flood, dam intact", "sdf": "Design flood breach", "sunny_day": "Sunny-day breach"}
PLAN_TIMEOUT_S = 6 * 3600
GROW_FT = (1000.0, 1500.0)  # how far the mesh grows around the cells where the first look finds the flood at its edge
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
              "eddy_viscosity": float(v["eddy"]) or None, "cores": int(v["cores"])}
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


def write_model(run, say: Callable[[str], None] = lambda s: None, version: str = "6.20", http=None, more=()):
    """Write the whole HEC-RAS project. Returns (built scene, plans, .prj file, notes). `more`: where the mesh reaches further (ras_scene.build)."""
    from pyproj import CRS

    hms, why = hms_model.current(run)
    if hms is None:
        raise HecError((why or "HEC-HMS has not run yet.") + " HEC-RAS takes its flows from it, so run HEC-HMS first.")
    sheet = RS.ras(run)
    v = sheet.values()
    try:
        b = build(run, sheet, http, say, more)
    except ValueError as e:
        raise HecError(f"The HEC-RAS geometry could not be made: {e}") from None
    plans, notes = make_plans(run, v, b, hms)
    out = folder(run) / "model"
    prj = ras_files.write(b.scene, plans, out, version)
    (out / "Terrain").mkdir(exist_ok=True)
    (out / "Terrain" / "Projection.prj").write_text(CRS.from_epsg(b.epsg).to_wkt("WKT1_ESRI"))
    if not len(more):  # the terrain already reaches past the first mesh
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
    b, plans, prj, notes = write_model(run, say, ras_run.version_text(prog), http)
    ras_run.make_terrain(prog, prj.parent / "Terrain" / "ground_ft.tif", prj.parent / "Terrain" / "Projection.prj",
                         prj.parent / "Terrain" / "Terrain.hdf", say)
    more: list[tuple[float, float, float]] = []
    for reach_ft in GROW_FT:
        at = _first_look(plans, b, prj, prog, timeout_s, say)
        if len(at) <= 3:
            break
        more += [(float(x), float(y), max(reach_ft, 6 * b.scene.cell_ft)) for x, y in at]
        say(f"The flood reaches the edge of the mesh in {len(at)} cells, mostly where side valleys fill. Making the mesh larger there")
        b, plans, prj, notes = write_model(run, say, ras_run.version_text(prog), http, more)
    wide = [f"The first mesh was too narrow for the flood in places, so OpenEAP made it larger there ({len(b.scene.cells):,} cells in all)."] if more else []

    done: dict[str, ras_read.Plan] = {}
    for k, (i, pl) in enumerate(sorted(enumerate(plans, 1), key=lambda x: x[1].sid != "sunny_day"), 1):  # the quickest first
        if pl.sid == "sdf" and "sdf_no_breach" in done:
            notes += _reach_trigger(pl, done["sdf_no_breach"], b, prj, i, prog)
        say(f"Running HEC-RAS {prog.version}, {k} of {len(plans)}: {pl.title.lower()} ({pl.hours:g} hours of flood)")
        r = ras_read.read(ras_run.compute(prog, prj, i, timeout_s, say), pl.sid)
        while pl.sid == "sunny_day" and ras_read.still_rising(r) > 3 and not sheet.var("sunny_day_hours").changed and pl.hours < LONGEST_DRY_HR:
            _longer(pl, min(2 * pl.hours, LONGEST_DRY_HR), b, prj, i, prog)
            say(f"The flood was still moving down the valley when the run ended. Running it again for {pl.hours:g} hours")
            r = ras_read.read(ras_run.compute(prog, prj, i, timeout_s, say), pl.sid)
            notes = [n for n in notes if "The sunny-day run was made" not in n] + [f"The sunny-day run was made {pl.hours:g} hours long, so that the flood gets through."]
        if pl.breach is not None and r.breach_hr is None:
            raise HecError(f"The dam did not breach in the {pl.title.lower()} run: the pool reached {r.pool.max() - b.datum:.2f} ft and the breach starts at "
                           f"{pl.breach.trigger_elev - b.datum:.2f} ft. Lower that number on the HEC-RAS list.")
        say(f"{pl.title}: peak flow at the dam {r.dam_flow.max():,.0f} cfs, highest pool {r.pool.max() - b.datum:.2f} ft")
        done[pl.sid] = r
        n = ras_read.still_rising(r)
        if n > 3 and pl.sid != "sdf_no_breach":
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
    summary = ras_read.write_results(done, b, run, results(run), f"HEC-RAS {prog.version}", notes + wide)
    meta = {"fingerprint": fp, "version": prog.version, "cells": len(b.scene.cells), "notes": notes + wide, "summary": summary,
            "project": str(prj)}
    (folder(run) / "openeap_run.json").write_text(json.dumps(meta, indent=1))
    return meta


def _first_look(plans: list[Plan], b: Built, prj: Path, prog: Program, timeout_s: float, say) -> np.ndarray:
    """Where the largest flood stands against the edge of the mesh, from a quick run with the diffusion wave equations."""
    i, pl = next(((i, p) for i, p in enumerate(plans, 1) if p.sid == "sdf"), (len(plans), plans[-1]))
    quick = replace(pl, equation=0, interval="15SEC", courant=(3.0, 1.0), eddy_viscosity=None)
    if pl.breach is not None:  # certain to fail, also when the pool comes up a little lower than in HEC-HMS
        quick.breach = replace(pl.breach, trigger_elev=round(pl.breach.trigger_elev - 1.0, 2))
    say(f"A quick first look at how far the flood spreads ({pl.title.lower()}, simpler equations)")
    v, f = ras_run.version_text(prog), prj.with_suffix(f".p{i:02d}")
    f.write_bytes(ras_files.plan(quick, i, v).replace("\n", "\r\n").encode("ascii", "replace"))
    try:
        r = ras_read.read(ras_run.compute(prog, prj, i, min(timeout_s, 3600.0), say), pl.sid)
    except HecError as e:  # the real runs will show whether anything is wrong with the model
        say(f"The first look did not finish, so the mesh stays as it is. {e}")
        return np.empty((0, 2))
    finally:
        f.write_bytes(ras_files.plan(pl, i, v).replace("\n", "\r\n").encode("ascii", "replace"))
    return r.mesh.centers[ras_read.touches_edge(r, b.scene)]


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
