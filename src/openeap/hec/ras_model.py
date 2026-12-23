"""Build the HEC-RAS model of the project, run it, and put its results where the EAP reads them.

The flows come from the HEC-HMS run (hms_model.py). Every other number is on the HEC-RAS list (ras_settings.py). The runs:

  sdf_no_breach   the design flood with the dam intact: the reference for arrival times and for the breach's own effect
  sdf             the same flood, the dam failing at the highest pool
  sunny_day       the dam failing on a clear day from normal pool

The user picks 2D (ras_scene.py) or 1D (ras1d.py); the runs, the flows and the breach are the same in both.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .. import progress
from . import hms_model, ras1d, ras1d_run, ras_cover, ras_files, ras_read, ras_run, timing
from . import ras_settings as RS
from .hms_model import HecError
from .programs import Program, find_ras
from .ras_files import Breach, OneD, Plan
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
    one = v["method"] == "1d"
    first, n_sdf, n_dry = float(v["sdf_start_hr"]), float(v["sdf_hours"]), float(v["sunny_day_hours"])
    if first >= hms.t_hr[-1]:
        raise HecError("The design flood runs start after the HEC-HMS run ends. Lower the start on the HEC-RAS list.")
    common = {"interval": _interval(float(v["step_s"])), "mapping_interval": _minutes(int(v["mapping_min"])), "theta": float(v["theta"]), "cores": int(v["cores"]),
              "submergence_exponent": float(v["submergence_exponent"])}
    if one:
        common["one"] = OneD((ras1d.RIVER, ras1d.REACH, b.scene.dam_rs), str(v["solver"]), bool(v.get("mixed", True)), float(v.get("froude_limit", 1.0)),
                             int(v.get("froude_power", 4)), float(v["ws_tol_ft"]), int(v["max_iterations"]))
    else:
        common.update(equation=int(v["equation"]), courant=(float(v["courant_max"]), float(v["courant_min"])) if v["adjust_step"] else None,
                      ws_tol=float(v["ws_tol_ft"]), volume_tol=float(v["volume_tol_ft"]), max_iterations=int(v["max_iterations"]),
                      eddy_viscosity=float(v["eddy"]) or None, link_iterations=int(v["link_iterations"]), link_flow_tol_pct=float(v["link_flow_tol_pct"]))
    always = b.scene.pilot_cfs if one else 0.0  # the dam always lets this through, so the reservoir gets it too and does not run down
    storm, dry = {}, {}
    for i in b.scene.inflows:
        q, base = np.zeros(int(np.ceil(n_sdf * 60 / dt)) + 1), 0.0
        for t in i.streams:
            mean = float(t.get("mean_flow_cfs") or 0.0)
            h = hms.side.get(str(t.get("comid")))
            q += _slice(hms.t_hr[:len(h)], h, first, n_sdf, dt) if h is not None else mean
            base += mean
        storm[i.name], dry[i.name] = (dt, q), (60, np.full(int(np.ceil(n_dry)) + 1, base))
    inflow = (dt, _slice(hms.t_hr, hms.inflow, first, n_sdf, dt) + always)
    pool0 = float(np.interp(first, hms.t_hr, hms.elev))
    out, notes = [], []
    for sid in wanted(run):
        br = None
        if sid != "sdf_no_breach":
            br, said = breach_of(sid, v, d, b, float(v[f"{sid}_trigger_ft"]))
            notes += said
        if sid == "sunny_day":
            p0 = max(float(run.record.get("breach.sunny_day.failure_pool_elev_ft")), float(v["sunny_day_trigger_ft"]))
            out.append(Plan(sid, RUNS[sid], t0, n_dry, round(p0 + off, 2), (60, np.full(int(np.ceil(n_dry)) + 1, float(v["sunny_inflow_cfs"]) + always)), dry, br,
                            start_flow_cfs=float(v["sunny_inflow_cfs"]), **common))
            if one:  # not in the storm: its first flows held for hours would fill the reservoir before the start
                out[-1].one = replace(common["one"], warmup_hr=float(v["warmup_hr"]))
        else:
            out.append(Plan(sid, RUNS[sid], t0 + timedelta(hours=first), n_sdf, round(pool0 + off, 2), inflow, storm, br,
                            start_flow_cfs=float(np.interp(first, hms.t_hr, hms.outflow)), **common))
    return out, list(dict.fromkeys(notes))


# ------------------------------------------------------------------ writing and running


def model_folder(run, method: str) -> Path:
    """Each kind of model keeps its own HEC-RAS project, so that trying one does not lose the other."""
    return folder(run) / ("model_1d" if method == "1d" else "model")


def write_model(run, say: Callable[[str], None] = lambda s: None, version: str = "6.20", http=None, look: bool = False, wet=None, water=None, more: float = 1.0):
    """Write the whole HEC-RAS project. Returns (built scene, plans, .prj file, notes). look, wet: see ras_scene.build; water, more: see ras1d.build."""
    from pyproj import CRS

    hms, why = hms_model.current(run)
    if hms is None:
        raise HecError((why or "HEC-HMS has not run yet.") + " HEC-RAS takes its flows from it, so run HEC-HMS first.")
    sheet = RS.ras(run)
    v = sheet.values()
    try:
        b = ras1d.build(run, sheet, http, say, water, more) if v["method"] == "1d" else build(run, sheet, http, say, look, wet)
    except ValueError as e:
        raise HecError(f"The HEC-RAS geometry could not be made: {e}") from None
    plans, notes = make_plans(run, v, b, hms)
    out = model_folder(run, v["method"])
    mapped = b.cover is not None and v["method"] == "2d"  # a cross section carries its own n
    prj = ras_files.write(b.scene, plans, out, version, cover=mapped)
    if mapped:
        ras_cover.write_layer(out / ras_cover.FOLDER, b.cover.codes, b.cover.x0, b.cover.y1, b.cover.step, b.epsg, b.cover.table)
    (out / "Terrain").mkdir(exist_ok=True)
    (out / "Terrain" / "Projection.prj").write_text(CRS.from_epsg(b.epsg).to_wkt("WKT1_ESRI"))
    if water is None:  # 1D: the first look already has the same ground
        b.ground.save(out / "Terrain" / "ground_ft.tif")
    (folder(run) / "layout.geojson").write_text(json.dumps(outline(b)))
    return b, plans, prj, b.notes + notes


def run_model(run, say: Callable[[str], None] = lambda s: None, prog: Optional[Program] = None, http=None, timeout_s: float = PLAN_TIMEOUT_S) -> dict:
    """Write the model, compute every run in HEC-RAS and write the results. Raises HecError with the reason when it cannot."""
    prog = prog or find_ras()
    if not prog.usable:
        raise HecError(prog.message())
    sheet = RS.ras(run)
    if sheet.open:
        raise HecError(sheet.unanswered())
    fp, v = fingerprint(inputs(run, sheet)), sheet.values()
    b, plans, done, notes, wide, prj = (_run_1d if v["method"] == "1d" else _run_2d)(run, sheet, v, prog, http, timeout_s, say)
    if v["method"] == "2d":
        progress.of(say).start("results")
    say("Reading the results: flood limits, depths and arrival times")
    how = {"places_of": ras1d_run.Places1D, "method": "1d"} if v["method"] == "1d" else {}
    summary = ras_read.write_results(done, b, run, results(run), f"HEC-RAS {prog.version}", notes + wide, {pl.sid: _volume(pl) for pl in plans}, **how)
    meta = {"fingerprint": fp, "version": prog.version, "method": v["method"], "notes": notes + wide, "summary": summary, "project": str(prj)}
    meta["sections" if v["method"] == "1d" else "cells"] = len(b.scene.cells)
    (folder(run) / "openeap_run.json").write_text(json.dumps(meta, indent=1))
    return meta


def _run_2d(run, sheet, v: dict, prog: Program, http, timeout_s: float, say):
    say(f"Values from the list: cells {v['cell_ft']:g} ft, Manning's n {v['manning_n']:g}, interval {v['step_s']:g} s, "
        f"{v['length_mi']:g} miles of river")
    version, p = ras_run.version_text(prog), progress.of(say)
    p.start("ground")
    b, plans, prj, _ = write_model(run, say, version, http, look=True)
    _terrain(prog, prj, say)
    wet, seen = _first_look(plans, b, v, prj, prog, timeout_s, say), b.ground.z
    p.start("mesh")
    b, plans, prj, notes = write_model(run, say, version, http, wet=wet)
    if not np.array_equal(b.ground.z, seen, equal_nan=True):  # the cuts below the breach and on the side streams' ways follow the mesh
        _terrain(prog, prj, say)
    for pl in plans:
        p.size(pl.sid, timing.plan_s(b, pl))
    notes += _land_cover(b, plans, prj, prog, timeout_s, say)
    done, wide = _compute(sheet, plans, b, prj, prog, notes, lambda i, pl: ras_read.read(ras_run.compute(prog, prj, i, timeout_s, say), pl.sid), say)
    for pl in plans:
        n = len(ras_read.touches_edge(done[pl.sid], b.scene))
        if n > 3:
            wide.append(f"The {pl.title.lower()} touches the edge of the mesh in {n} cells, so its limit is cut off there. Give it more room on the HEC-RAS list.")
    return b, plans, done, notes, wide, prj


def _run_1d(run, sheet, v: dict, prog: Program, http, timeout_s: float, say):
    say(f"Values from the list: 1D, cross sections every {v['xs_spacing_ft']:g} ft, interval {v['step_s']:g} s, {v['length_mi']:g} miles of river")
    tries, water = ras1d_run.attempts(v, sheet), None
    first, version, p = tries[0], ras_run.version_text(prog), progress.of(say)
    p.start("ground")
    for more in ras1d_run.FURTHER:  # quick looks at the largest flood, until the cross sections are long enough for it
        b, plans, prj, notes = write_model(run, say, version, http, water=water, more=more)
        i, quick, longest = _largest(plans, v, 3.0)
        p.start("look", timing.plan_s(b, quick) * (2 if water is None else 1))  # the first one seldom does
        say(f"A first look at how high the flood rises ({quick.title.lower()})")
        ways = list(dict.fromkeys([(first[0], longest), *tries]))
        r = ras1d_run.compute(prog, prj, i, quick, b, ways, timeout_s, say, look=True)
        tries = [x for x in ways if x in tries] or tries  # what was not stable here is not tried again
        over, water = ras1d_run.over_the_ends(r, b.scene), (np.array([x.s for x in b.scene.valley]), r.top)
        if not over:
            break
        say(f"The water rises above the ends of {len(over)} cross sections. Making them longer")
    b, plans, prj, notes = write_model(run, say, version, http, water=water, more=more)  # as high as that water, with the side valleys it backs into
    for pl in plans:
        p.size(pl.sid, timing.plan_s(b, pl))
    done, wide = _compute(sheet, plans, b, prj, prog, notes, lambda i, pl: ras1d_run.compute(prog, prj, i, pl, b, tries, timeout_s, say), say)
    if tries[0] != first:
        notes.append(f"HEC-RAS was not stable with {ras1d_run.words(first)}, so the runs use {ras1d_run.words(tries[0])}.")
    for pl in plans:
        over = ras1d_run.over_the_ends(done[pl.sid], b.scene)
        if over:
            miles = sorted({round(b.scene.valley[i].s / 5280, 1) for i in over})
            wide.append(f"The {pl.title.lower()} rises above the ends of {len(over)} cross sections (river mile {', '.join(f'{m:g}' for m in miles[:8])}{' and others' if len(miles) > 8 else ''}). "
                        "HEC-RAS holds it there with a wall, so the water in the model is too deep and too narrow. The flood leaves the valley at such places: use 2D for this dam.")
    p.start("results")
    if (prog.folder / "RasProcess.exe").exists():
        try:
            _terrain(prog, prj, say)  # only for looking at the results in RAS Mapper
        except HecError as e:
            notes.append(f"RAS Mapper has no terrain to show the results on: {e}")
    return b, plans, done, notes, wide, prj


def _terrain(prog: Program, prj: Path, say) -> None:
    t = prj.parent / "Terrain"
    ras_run.make_terrain(prog, t / "ground_ft.tif", t / "Projection.prj", t / "Terrain.hdf", say)


def _compute(sheet, plans: list[Plan], b: Built, prj: Path, prog: Program, notes: list[str], go: Callable, say) -> tuple[dict, list[str]]:
    """Every plan, the quickest first. go(number, plan) computes one and reads it. Adds to `notes`; returns the results and what to look at."""
    wide: list[str] = []
    done: dict[str, ras_read.Plan] = {}
    for k, (i, pl) in enumerate(sorted(enumerate(plans, 1), key=lambda x: x[1].sid != "sunny_day"), 1):
        if pl.sid == "sdf" and "sdf_no_breach" in done:
            notes += _reach_trigger(pl, done["sdf_no_breach"], b, prj, i, prog)
        progress.of(say).start(pl.sid, timing.plan_s(b, pl))
        say(f"Running HEC-RAS {prog.version}, {k} of {len(plans)}: {pl.title.lower()} ({pl.hours:g} hours of flood)")
        r = go(i, pl)
        while pl.sid == "sunny_day" and ras_read.still_rising(r) and not sheet.var("sunny_day_hours").changed and pl.hours < LONGEST_DRY_HR:
            _longer(pl, min(2 * pl.hours, LONGEST_DRY_HR), b, prj, i, prog)
            progress.of(say).start(pl.sid, timing.plan_s(b, pl))
            say(f"The flood was still moving down the valley when the run ended. Running it again for {pl.hours:g} hours")
            r = go(i, pl)
            notes[:] = [n for n in notes if "The sunny-day run was made" not in n] + [f"The sunny-day run was made {pl.hours:g} hours long, so that the flood gets through."]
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
            wide.append(f"The {pl.title.lower()} was still rising in {n} {'cross sections' if pl.one else 'cells'} when its run ended, so the highest water there may be missing. "
                        "Make that run longer on the HEC-RAS list.")
        if pl.sid != "sunny_day" and r.outlet_flow.max() < 0.01 * r.dam_flow.max():
            wide.append(f"Almost no water left the model at its downstream end in the {pl.title.lower()} run, so the depths near the end are too high or the run "
                        "is too short. Look at the downstream end on the map before using the results.")
    return {k: done[k] for k in RUNS if k in done}, wide


def _land_cover(b: Built, plans: list[Plan], prj: Path, prog: Program, timeout_s: float, say) -> list[str]:
    """Have HEC-RAS work out Manning's n of every cell face from the land cover. HEC-RAS writes its own geometry file (.g01.hdf) when it first
    computes a plan, and only that file can point to a land cover layer, so a plan of a few minutes goes first."""
    if b.cover is None:
        return []
    say("HEC-RAS is working out Manning's n for every cell face from the land cover and the stream channel")
    text = prj.with_suffix(".p01").read_bytes()
    short = replace(plans[0], hours=2 * int(plans[0].mapping_interval.removesuffix("MIN")) / 60)
    ras_files.write_plan(b.scene, short, 1, prj, ras_run.version_text(prog))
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


def _largest(plans: list[Plan], v: dict, longer: float) -> tuple[int, Plan, float]:
    """(number, plan, interval in seconds) of a quick run of the largest flood, with an interval up to `longer` times the one on the list."""
    i, pl = next(((i, p) for i, p in enumerate(plans, 1) if p.sid == "sdf"), (len(plans), plans[-1]))
    step = float(max(x for x in RS.SECONDS if x <= float(v["step_s"]) * max(longer, 1.0)))
    quick = replace(pl, interval=_interval(step))
    if pl.breach is not None:  # certain to fail, also when the pool comes up a little lower than in HEC-HMS
        quick.breach = replace(pl.breach, trigger_elev=round(pl.breach.trigger_elev - 1.0, 2))
    return i, quick, step


def _first_look(plans: list[Plan], b: Built, v: dict, prj: Path, prog: Program, timeout_s: float, say):
    """The ground the largest flood covers, from a quick run on a wide mesh of large cells."""
    i, quick, _ = _largest(plans, v, b.scene.cell_ft / float(v["cell_ft"]))  # larger cells allow longer steps
    progress.of(say).start("look", timing.plan_s(b, quick, look=True))
    say(f"A first look at how far the flood spreads ({quick.title.lower()}, cells of {b.scene.cell_ft:g} ft)")
    ras_files.write_plan(b.scene, quick, i, prj, ras_run.version_text(prog))
    r = ras_read.read(ras_run.compute(prog, prj, i, timeout_s, say), quick.sid)
    wet, more = ras_read.wet_ground(r, b.scene), ras_read.backwater(r, b.scene, b.ground)
    return wet if more is None else wet.union(more)


def _longer(pl: Plan, hours: float, b: Built, prj: Path, number: int, prog: Program) -> None:
    """The same plan for more hours, its inflows held at their last value."""
    def hold(x: tuple[int, np.ndarray]) -> tuple[int, np.ndarray]:
        n = int(np.ceil(hours * 60 / x[0])) + 1
        return x[0], np.pad(x[1], (0, max(n - len(x[1]), 0)), mode="edge")

    pl.hours, pl.pool_inflow = hours, hold(pl.pool_inflow)
    pl.side_inflows = {k: hold(q) for k, q in pl.side_inflows.items()}
    ras_files.write_plan(b.scene, pl, number, prj, ras_run.version_text(prog), flows=True)


def _reach_trigger(pl: Plan, intact: ras_read.Plan, b: Built, prj: Path, number: int, prog: Program) -> list[str]:
    """HEC-RAS's own highest pool can fall a little short of HEC-HMS's; the breach must still start there."""
    top = float(intact.pool.max())
    if pl.breach is None or pl.breach.trigger_elev <= top - 0.02:
        return []
    old, pl.breach.trigger_elev = pl.breach.trigger_elev, round(top - 0.05, 2)
    ras_files.write_plan(b.scene, pl, number, prj, ras_run.version_text(prog))
    return [f"The pool in HEC-RAS peaks at {top - b.datum:.2f} ft, so the breach starts at {pl.breach.trigger_elev - b.datum:.2f} ft instead of "
            f"{old - b.datum:.2f} ft." + ("" if old - top < 0.5 else " That is well under the HEC-HMS pool: compare the spillway and the inflow in the two "
                                          "models before using the results.")]
