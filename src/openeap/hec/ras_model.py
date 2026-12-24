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
from contextlib import contextmanager
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import shapely
from shapely.geometry import LineString

from .. import progress
from . import hms_model, large_river, place, ras1d, ras1d_run, ras_cover, ras_files, ras_read, ras_run, ras_scene, road_results, road_tables, roads, timing
from . import ras_settings as RS
from .hms_model import HecError
from .programs import Program, find_ras
from .ras_files import SA_TOL_FT, Breach, OneD, Plan
from .ras_scene import Built, FirstLook, Reach, build, folder, outline

RUNS = {"sdf_no_breach": "Design flood, dam intact", "sdf": "Design flood breach", "sunny_day": "Sunny-day breach"}
LONGER = {"sdf_no_breach": "The design flood run with the dam intact", "sdf": "The design flood breach run", "sunny_day": "The sunny-day run"}
PLAN_TIMEOUT_S = 6 * 3600
LONGEST_HR = 72.0  # a run that OpenEAP lengthens by itself stops here
LOOK_LOW_FT = 2.0  # the large cells of a first look let the water run off too easily: a narrow flood stands up to so much higher in small ones
AT_EDGE = 3  # in so many cells the flood may stand against the edge of its mesh: single low spots
MORE_ROOM = 2  # so many times a mesh is made wider because of it
LOOK_SETTLES_HR = 1.0  # the river settles no longer than this before a first look, which is after the highest water only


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
        meta = json.loads(f.read_text(encoding="utf-8"))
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


def _mean_flows(scene, hours: float) -> dict[str, tuple[int, np.ndarray]]:
    """What the side streams bring on a day without a storm."""
    return {i.name: (60, np.full(int(np.ceil(hours)) + 1, sum(large_river.own_flow(t) for t in i.streams))) for i in scene.inflows}


def breach_of(sid: str, v: dict, d, b: Built, wants: float, bottom: float) -> tuple[Breach, list[str]]:
    """The breach of one run, moved along the dam and up from its bottom on the list (project datum) where the ground asks for it."""
    notes = []
    off = b.datum
    bed = bottom + off
    if bed < b.low_ground + 0.09:
        notes.append(f"The breach stops at {b.low_ground + 0.1 - off:.1f} ft, the lowest ground or water the lidar shows at the foot of the dam "
                     f"({'the streambed is' if bottom == d.streambed_elev_ft else 'its bottom on the list is'} {bottom:g} ft).")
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
    dry_b = b.of("sunny_day")
    common = {"interval": _interval(float(v["step_s"])), "mapping_interval": _minutes(int(v["mapping_min"])), "hydrograph_s": float(v["hydrograph_s"]), "theta": float(v["theta"]), "cores": int(v["cores"]),
              "submergence_exponent": float(v["submergence_exponent"])}
    if one:
        common["one"] = OneD((ras1d.RIVER, ras1d.REACH, b.scene.dam_rs), str(v["solver"]), bool(v.get("mixed", True)), float(v.get("froude_limit", 1.0)),
                             int(v.get("froude_power", 4)), float(v["ws_tol_ft"]), int(v["max_iterations"]), float(v["warmup_hr"]),
                             int(v.get("friction", 1)), float(v.get("structure_factor", 3.0)))
    else:
        common.update(equation=int(v["equation"]), courant=(float(v["courant_max"]), float(v["courant_min"])) if v["adjust_step"] else None,
                      double_after=int(v.get("double_after", 5)),
                      ws_tol=float(v["ws_tol_ft"]), volume_tol=float(v["volume_tol_ft"]), max_iterations=int(v["max_iterations"]), sa_tol=float(v.get("sa_tol_ft", SA_TOL_FT)),
                      eddy_viscosity=float(v["eddy"]) or None, link_iterations=int(v["link_iterations"]), link_flow_tol_pct=float(v["link_flow_tol_pct"]))
    always = b.scene.pilot_cfs if one else 0.0  # the dam always lets this through, so the reservoir gets it too and does not run down
    storm, all_ = {}, max(n_sdf, min(float(hms.t_hr[-1]) - first, LONGEST_HR))  # the flows go on past the end of the runs, which may have to last longer
    for i in b.scene.inflows:
        q = np.zeros(int(np.ceil(all_ * 60 / dt)) + 1)
        for t in i.streams:
            h = hms.side.get(str(t.get("comid")))
            q += _slice(hms.t_hr[:len(h)], h, first, all_, dt) if h is not None else large_river.own_flow(t)
        storm[i.name] = (dt, q)
    dry = _mean_flows(dry_b.scene, n_dry)
    inflow = (dt, _slice(hms.t_hr, hms.inflow, first, all_, dt) + always)
    pool0 = float(np.interp(first, hms.t_hr, hms.elev))
    let_go = float(np.interp(first, hms.t_hr, hms.outflow))
    if one:  # the river settles at the first flows before the clock starts: with what the dam lets go coming in, the reservoir keeps its level meanwhile
        inflow[1][0] = let_go + always
    out, notes = [], []
    for sid in wanted(run):
        br = None
        if sid != "sdf_no_breach":
            br, said = breach_of(sid, v, d, b.of(sid), float(v[f"{sid}_trigger_ft"]), run.project.breach_bottom)
            notes += said
        if sid == "sunny_day":
            p0 = max(float(run.record.get("breach.sunny_day.failure_pool_elev_ft")), float(v["sunny_day_trigger_ft"]))
            out.append(Plan(sid, RUNS[sid], t0, n_dry, round(p0 + off, 2), (60, np.full(int(np.ceil(n_dry)) + 1, float(v["sunny_inflow_cfs"]) + always)), dry, br,
                            start_flow_cfs=float(v["sunny_inflow_cfs"]), **common))
            if dry_b is not b:  # smaller cells ask for shorter steps
                out[-1].geometry, out[-1].interval = 2, _interval(RS.finer_step(float(v["step_s"]), dry_b.scene.cell_ft / b.scene.cell_ft))
        else:
            out.append(Plan(sid, RUNS[sid], t0 + timedelta(hours=first), n_sdf, round(pool0 + off, 2), inflow, storm, br,
                            start_flow_cfs=let_go, **common))
    return out, list(dict.fromkeys(notes))


# ------------------------------------------------------------------ writing and running


def model_folder(run, method: str, case: str = "") -> Path:
    """Each kind of model keeps its own HEC-RAS project, so that trying one does not lose the other. case: open, for the second one where the roads are run both ways."""
    return place.plain(folder(run) / (("model_1d" if method == "1d" else "model") + ("_open" if case == "open" else "")))


def write_model(run, say: Callable[[str], None] = lambda s: None, version: str = "6.20", http=None, look: bool = False, seen: Optional[FirstLook] = None, water=None, more: float = 1.0,
                case: str = "", sunny: Optional[tuple] = None):
    """Write the whole HEC-RAS project. Returns (built scene, plans, .prj file, notes). look, seen, case, sunny: see ras_scene.build; water, more: see ras1d.build."""
    from pyproj import CRS

    hms, why = hms_model.current(run)
    if hms is None:
        raise HecError((why or "HEC-HMS has not run yet.") + " HEC-RAS takes its flows from it, so run HEC-HMS first.")
    sheet = RS.ras(run)
    v = sheet.values()
    try:
        b = ras1d.build(run, sheet, http, say, water, more, case) if v["method"] == "1d" else build(run, sheet, http, say, look, seen, case, sunny)
    except ValueError as e:
        raise HecError(f"The HEC-RAS geometry could not be made: {e}") from None
    plans, notes = make_plans(run, v, b, hms)
    if v["method"] == "1d":
        road_tables.size(b.scene, plans)
    out = model_folder(run, v["method"], case)
    mapped = b.cover is not None and v["method"] == "2d"  # a cross section carries its own n
    prj = ras_files.write(b.scene, plans, out, version, cover=mapped, second=b.sunny.scene if b.sunny is not None else None)
    if mapped:
        c = b.cover
        codes, table = ras_cover.below_dam(c.codes, c.x0, c.y1, c.step, c.table, b.river, float(v["toe_ft"]), float(v["near_dam_n"]), float(v["near_dam_ft"]))
        ras_cover.write_layer(out / ras_cover.FOLDER, codes, c.x0, c.y1, c.step, b.epsg, table)
    (out / "Terrain").mkdir(exist_ok=True)
    (out / "Terrain" / "Projection.prj").write_text(CRS.from_epsg(b.epsg).to_wkt("WKT1_ESRI"))
    if water is None or not water.beyond.is_empty:  # 1D: the first look mostly has the same ground
        b.ground.save(out / "Terrain" / "ground_ft.tif")
    (folder(run) / "layout.geojson").write_text(json.dumps(outline(b)))
    return b, plans, prj, b.notes + (b.sunny.notes if b.sunny is not None else []) + notes


def run_model(run, say: Callable[[str], None] = lambda s: None, prog: Optional[Program] = None, http=None, timeout_s: float = PLAN_TIMEOUT_S) -> dict:
    """Write the model, compute every run in HEC-RAS and write the results. Raises HecError with the reason when it cannot."""
    prog = prog or find_ras()
    if not prog.usable:
        raise HecError(prog.message())
    sheet = RS.ras(run)
    if sheet.open:
        raise HecError(sheet.unanswered())
    p, out = progress.of(say), results(run)
    p.start("ground")
    rows = roads.measured(run, Reach.of(run), sheet.values(), http, say) or []
    sheet = RS.ras(run)  # with the roads that were found
    if sheet.open:
        raise HecError(sheet.unanswered())
    fp, v = fingerprint(inputs(run, sheet)), sheet.values()
    cases = roads.cases(v, rows)
    notes, look, models, summary = [], [], {}, {}
    for n, case in enumerate(cases):
        p.part = f" {case}" if n else ""
        if case:
            say(f"The model with the roads {case}, {n + 1} of {len(cases)}")
        b, plans, done, said, wide, prj = (_run_1d if v["method"] == "1d" else _run_2d)(run, sheet, v, prog, http, timeout_s, say, case)
        if v["method"] == "2d":
            p.start("results")
        say("Reading the results: flood limits, depths and arrival times")
        how = {"places_of": ras1d_run.Places1D, "method": "1d"} if v["method"] == "1d" else {}
        summary = ras_read.write_results(done, b, run, out / case if case else out, f"HEC-RAS {prog.version}", said + wide, {pl.sid: _volume(pl) for pl in plans}, **how)
        notes += [f"Roads {case}: {x}" if case else x for x in said + wide]
        look += notes[len(notes) - len(wide):]
        models[case] = str(prj)
    if len(cases) > 1:
        say("Joining the two: the worse of both at every place")
        summary = road_results.join(out, cases)
    p.part = ""
    meta = {"fingerprint": fp, "version": prog.version, "method": v["method"], "notes": notes, "look": look, "summary": summary, "project": models[cases[0]], **({"models": models} if len(cases) > 1 else {})}
    meta["sections" if v["method"] == "1d" else "cells"] = len(b.scene.cells)
    if b.sunny is not None:
        meta["sunny_day_cells"] = len(b.sunny.scene.cells)
    if b.foot_ft == b.foot_ft:
        meta["foot_ft"] = round(b.foot_ft, 2)  # NAVD88
    (folder(run) / "openeap_run.json").write_text(json.dumps(meta, indent=1))
    return meta


def _run_2d(run, sheet, v: dict, prog: Program, http, timeout_s: float, say, case: str = ""):
    say(f"Values from the list: cells {v['cell_ft']:g} ft, Manning's n {v['manning_n']:g}, interval {v['step_s']:g} s, "
        f"{v['length_mi']:g} miles of river")
    version, p = ras_run.version_text(prog), progress.of(say)
    p.start("ground")
    b, plans, prj, _ = write_model(run, say, version, http, look=True, case=case)
    _terrain(prog, prj, say)
    seen, ground = _first_look(plans, b, v, prj, prog, timeout_s, say), b.ground.z
    own, hours = _sunny_look(sheet, plans, b, v, prj, prog, timeout_s, say)
    p.start("mesh")
    b, plans, prj, notes = write_model(run, say, version, http, seen=seen, case=case, sunny=own)
    if hours:
        i, pl = next((i, x) for i, x in enumerate(plans, 1) if x.sid == "sunny_day")
        _longer(pl, hours, b, prj, i, prog)
        notes.append(_made_longer("sunny_day", hours))
    if not np.array_equal(b.ground.z, ground, equal_nan=True):  # the cuts below the breach and on the side streams' ways follow the mesh
        _terrain(prog, prj, say)
    for pl in plans:
        p.size(pl.sid, timing.plan_s(b, pl))
    notes += _land_cover(b, plans, prj, prog, timeout_s, say)

    def one(i: int, pl: Plan) -> ras_read.Plan:
        nonlocal own
        r = ras_read.read(ras_run.compute(prog, prj, i, timeout_s, say), pl.sid)
        for _ in range(MORE_ROOM):
            if pl.geometry != 2 or len(ras_read.short_of_room(r, b.sunny.scene, b.sunny.ground)) <= AT_EDGE:
                break
            own = _more_room(run, b, i, pl, r, own, prj, prog, timeout_s, say)
            notes.extend(x for x in b.sunny.notes if x not in notes)
            p.start(pl.sid, timing.plan_s(b, pl))
            r = ras_read.read(ras_run.compute(prog, prj, i, timeout_s, say), pl.sid)
        return r

    done, wide = _compute(sheet, plans, b, prj, prog, notes, one, say)
    for _ in range(MORE_ROOM):
        at = {pl.sid: len(ras_read.short_of_room(done[pl.sid], b.scene, b.ground)) for pl in plans if pl.geometry == 1}
        sid = max(at, key=at.get)
        if at[sid] <= AT_EDGE:
            break
        say(f"The {RUNS[sid].lower()} reaches the edge of the mesh. Following the water further, and running the floods of this mesh again")
        p.again("mesh")
        last, hours = b, {pl.sid: pl.hours for pl in plans}
        said = [x for x in notes if "sunny-day" in x.lower()]
        b, plans, prj, notes = write_model(run, say, version, http, seen=stood(done[sid], b), case=case, sunny=own)
        notes += [x for x in said if x not in notes]
        for i, pl in enumerate(plans, 1):
            if pl.hours < hours[pl.sid]:
                _longer(pl, hours[pl.sid], b, prj, i, prog)
        kept = {"sunny_day": done["sunny_day"]} if b.sunny and same_mesh(last.sunny, b.sunny, in_water(done["sunny_day"])) else {}  # the sunny-day flood on a mesh of its own, which mostly stays as it was
        for g in (1,) if kept else (1, 2):
            prj.with_suffix(f".g{g:02d}.hdf").unlink(missing_ok=True)
        if not np.array_equal(b.ground.z, last.ground.z, equal_nan=True):
            _terrain(prog, prj, say)
        notes += _land_cover(b, [pl for pl in plans if pl.sid not in kept], prj, prog, timeout_s, say)
        done, wide = _compute(sheet, plans, b, prj, prog, notes, one, say, kept)
    wide += _second_ways(b, done)
    for pl in plans:
        n = len(ras_read.short_of_room(done[pl.sid], b.of(pl.sid).scene, b.of(pl.sid).ground))
        if n > AT_EDGE:
            wide.append(f"The {pl.title.lower()} touches the edge of the mesh in {n} cells, so its limit is cut off there. Give it more room on the HEC-RAS list.")
    return b, plans, done, notes, wide, prj


def _run_1d(run, sheet, v: dict, prog: Program, http, timeout_s: float, say, case: str = ""):
    say(f"Values from the list: 1D, cross sections every {v['xs_spacing_ft']:g} ft, interval {v['step_s']:g} s, {v['length_mi']:g} miles of river")
    allowed, water = ras1d_run.attempts(v, sheet), None
    tries, first, version, p = allowed, allowed[0], ras_run.version_text(prog), progress.of(say)
    p.start("ground")
    for more in ras1d_run.FURTHER:  # quick looks at the largest flood, until the cross sections are long enough for it
        b, plans, prj, notes = write_model(run, say, version, http, water=water, more=more, case=case)
        i, quick, longest = _largest(plans, v, 3.0)
        p.start("look", timing.plan_s(b, quick) * (2 if water is None else 1))  # the first one seldom does
        say(f"A first look at how high the flood rises ({quick.title.lower()})")
        ways = list(dict.fromkeys([(first[0], longest), *tries]))
        r = ras1d_run.compute(prog, prj, i, quick, b, ways, timeout_s, say, look=True)
        tries = ras1d_run.after_look(allowed, ways, (first[0], longest))
        over, water = ras1d_run.over_the_ends(r, b.scene), ras1d.Water.of(b, r.top)
        if not over:
            break
        say(f"The water rises above the ends of {len(over)} cross sections. Making them longer")
    b, plans, prj, notes = write_model(run, say, version, http, water=water, more=more, case=case)  # as high as that water, with the side valleys it backs into
    for pl in plans:
        p.size(pl.sid, timing.plan_s(b, pl))
    mine = sheet.var("warmup_hr").changed

    def one(i: int, pl: Plan) -> ras_read.Plan:
        r = ras1d_run.compute(prog, prj, i, pl, b, tries, timeout_s, say, longer=not mine and pl.one.warmup_hr == float(v["warmup_hr"]))
        for x in plans:  # a pond that needs longer to settle needs it before every flood
            x.one = replace(x.one, warmup_hr=max(x.one.warmup_hr, pl.one.warmup_hr))
        return r

    done, wide = _compute(sheet, plans, b, prj, prog, notes, one, say)
    if plans[0].one.warmup_hr > float(v["warmup_hr"]):
        notes.append(f"The river needed more than {v['warmup_hr']:g} hours to settle at its first flows, so it had {plans[0].one.warmup_hr:g}. A pond below the dam does that.")
    if tries[0] != first:
        notes.append(f"HEC-RAS was not stable with {ras1d_run.words(first)}, so the runs use {ras1d_run.words(tries[0])}.")
    over = {pl.title.lower(): x for pl in plans if (x := ras1d_run.over_the_ends(done[pl.sid], b.scene))}
    if over:
        miles = sorted({round(b.scene.valley[i].s / 5280, 1) for x in over.values() for i in x})
        wide.append(f"The water rises above the ends of cross sections: {', '.join(f'{len(x)} in the run {name!r}' for name, x in over.items())} (river mile {', '.join(f'{m:g}' for m in miles[:8])}"
                    f"{' and others' if len(miles) > 8 else ''}). HEC-RAS holds it there with a wall, so the water in the model is too deep and too narrow. The flood leaves the valley at such places: use 2D for this dam.")
    for pl in plans:
        for name, level, step in done[pl.sid].wrong_tables:
            wide.append(f"In the {pl.title.lower()} run HEC-RAS's table for {name} still holds the water above the road at {level:.1f} ft from {step.lo:,.0f} to {step.hi:,.0f} cfs, about {step.over_ft:.1f} ft too "
                        f"high, after {road_tables.TRIES} more runs with other points in that table. The depths behind the road are too large by as much. Look at them, or use 2D for this dam.")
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


@contextmanager
def _named(sid: str, prj: Path, number: int):
    """An error on the way out gets the name of its run, for the troubleshooter."""
    try:
        yield
    except HecError as e:
        e.flood, e.results, e.program = e.flood or sid, e.results or str(prj.with_suffix(f".p{number:02d}.hdf")), e.program or "ras"
        raise


def _compute(sheet, plans: list[Plan], b: Built, prj: Path, prog: Program, notes: list[str], run_one: Callable, say, kept: Optional[dict] = None) -> tuple[dict, list[str]]:
    """Every plan, the quickest first. run_one(number, plan) computes one and reads it. Adds to `notes`; returns the results and what to look at. kept: results that still hold."""
    def go(i: int, pl: Plan) -> ras_read.Plan:
        with _named(pl.sid, prj, i):
            return run_one(i, pl)

    wide: list[str] = []
    done: dict[str, ras_read.Plan] = {}
    for k, (i, pl) in enumerate(sorted(enumerate(plans, 1), key=lambda x: x[1].sid != "sunny_day"), 1):
        if pl.sid == "sdf" and "sdf_no_breach" in done:
            notes += _reach_trigger(pl, done["sdf_no_breach"], b, prj, i, prog)
        r = (kept or {}).get(pl.sid)
        if r is not None:
            done[pl.sid] = r
            wide += _to_look_at(pl, r)
            continue
        progress.of(say).start(pl.sid, timing.plan_s(b, pl))
        say(f"Running HEC-RAS {prog.version}, {k} of {len(plans)}: {pl.title.lower()} ({pl.hours:g} hours of flood)")
        r = go(i, pl)
        while not sheet.var("sunny_day_hours" if pl.sid == "sunny_day" else "sdf_hours").changed and goes_on(pl, r):
            _longer(pl, min(2 * pl.hours, LONGEST_HR), b, prj, i, prog)
            progress.of(say).start(pl.sid, timing.plan_s(b, pl))
            say(f"The flood was still moving down the valley when the run ended. Running it again for {pl.hours:g} hours")
            r = go(i, pl)
            notes[:] = [n for n in notes if not n.startswith(f"{LONGER[pl.sid]} was made")] + [_made_longer(pl.sid, pl.hours)]
        if pl.breach is not None and r.breach_hr is None:
            with _named(pl.sid, prj, i):
                raise HecError(f"The dam did not breach in the {pl.title.lower()} run: the pool reached {r.pool.max() - b.datum:.2f} ft and the breach starts at "
                               f"{pl.breach.trigger_elev - b.datum:.2f} ft. Lower that number on the HEC-RAS list.")
        say(f"{pl.title}: peak flow at the dam {r.dam_flow.max():,.0f} cfs, highest pool {r.pool.max() - b.datum:.2f} ft")
        r.made_early_pct = ras_read.made_early(r, b.scene.elev_volume, pl.pool_inflow)
        jumps = ras_read.follow_the_pool(r, b.scene.elev_volume, pl.pool_inflow) if pl.one is None else 0.0  # a 1D model solves the dam together with the sections beside it
        if jumps:
            notes.append(f"{pl.title}: where the water stands almost level on both sides of the dam, the flow HEC-RAS writes for it jumps from step to step and is up to {100 * jumps:.0f}% of the peak away from "
                         "what the reservoir lost. The hydrograph at the dam therefore follows the pool from there on. The water in the valley is not changed.")
        done[pl.sid] = r
        wide += _to_look_at(pl, r)
    return {k: done[k] for k in RUNS if k in done}, wide


def _to_look_at(pl: Plan, r: ras_read.Plan) -> list[str]:
    out, n = [], ras_read.still_rising(r, river=_always(pl))
    if n and pl.sid != "sdf_no_breach":
        out.append(f"The {pl.title.lower()} was still rising in {n} {'cross sections' if pl.one else 'cells'} when its run ended, so the highest water there may be missing. "
                   "Make that run longer on the HEC-RAS list.")
    if pl.sid != "sunny_day" and r.outlet_flow.max() < 0.01 * r.dam_flow.max():
        out.append(f"Almost no water left the model at its downstream end in the {pl.title.lower()} run, so the depths near the end are too high or the run "
                   "is too short. Look at the downstream end on the map before using the results.")
    return out


def stood(r: ras_read.Plan, b: Built) -> FirstLook:
    """What a finished run shows whose flood stood against the edge of the mesh, for a wider one."""
    e = ras_read.touches_edge(r, b.scene, inflows=False)
    return FirstLook(ras_read.wet_ground(r, b.scene, b.river), shapely.Polygon(b.scene.perimeter), r.mesh.centers[e], r.top[e], b.scene.cell_ft, bed=r.mesh.low[e])


def same_mesh(a: Optional[Built], b: Optional[Built], wet: np.ndarray) -> bool:
    """Whether what was computed on the one holds for the other: the same cells and the same dam, whose spillway can change ends with the mesh, and the same ground in and beside the cells that
    came under water (wet: their centers)."""
    from scipy.spatial import cKDTree

    if a is None or b is None or not all(np.array_equal(getattr(a.scene, k), getattr(b.scene, k)) for k in ("cells", "perimeter", "dam_line", "dam_profile")):
        return False
    x0, y0, x1, y1 = shapely.Polygon(a.scene.perimeter).bounds
    X, Y = np.meshgrid(np.arange(x0, x1, a.ground.step), np.arange(y0, y1, a.ground.step))
    xy = np.column_stack([X.ravel(), Y.ravel()])
    xy = xy[np.isfinite(cKDTree(wet).query(xy, distance_upper_bound=a.scene.cell_ft)[0])] if len(wet) else xy[:0]
    return np.allclose(a.ground.at(xy), b.ground.at(xy), atol=0.01, equal_nan=True)


def in_water(r: ras_read.Plan) -> np.ndarray:
    """The centers of the cells that a flood reached."""
    return r.mesh.centers[r.mesh.real & (r.top > r.mesh.low + 0.1)]


def _second_ways(b: Built, done: dict[str, ras_read.Plan]) -> list[str]:
    """What leaves the model beside the river's own way out."""
    from pyproj import Transformer

    out = []
    for o in b.scene.more_out:
        q = {sid: (float(np.trapezoid(r.more_out[o.name], r.t_hr) / max(np.trapezoid(r.outlet_flow, r.t_hr), 1.0)), float(r.more_out[o.name].max())) for sid, r in done.items() if o.name in r.more_out}
        sid = max(q, key=q.get, default=None)
        if sid is None or q[sid][0] < 0.01:
            continue
        lon, lat = Transformer.from_crs(b.epsg, 4326, always_xy=True).transform(*o.line[len(o.line) // 2])
        out.append(f"In the {RUNS[sid].lower()} run {100 * q[sid][0]:.0f}% of the water, up to {q[sid][1]:,.0f} cfs, leaves the river's valley by a second way, at {lat:.4f}, {lon:.4f}. The model and the "
                   "map end there, but the flood goes on. See on the map where it runs and who lives there: the plan has to cover them too.")
    return out


def _land_cover(b: Built, plans: list[Plan], prj: Path, prog: Program, timeout_s: float, say) -> list[str]:
    """Have HEC-RAS work out Manning's n of every cell face from the land cover, in each geometry. HEC-RAS writes its own geometry file (.g01.hdf) when it first
    computes a plan, and only that file can point to a land cover layer, so a plan of a few minutes goes first."""
    if b.cover is None:
        return []
    for geometry in sorted({pl.geometry for pl in plans}):
        i, pl = next((i, pl) for i, pl in enumerate(plans, 1) if pl.geometry == geometry)
        _faces_n(b, i, pl, prj, prog, timeout_s, say)
    return []


def _faces_n(b: Built, i: int, pl: Plan, prj: Path, prog: Program, timeout_s: float, say) -> None:
    say(f"HEC-RAS is working out Manning's n for every cell face{' of the mesh for the sunny-day flood' if pl.geometry == 2 else ''} from the land cover and the stream channel")
    f = prj.with_suffix(f".p{i:02d}")
    text = f.read_bytes()
    short = replace(pl, hours=2 * int(pl.mapping_interval.removesuffix("MIN")) / 60)
    ras_files.write_plan(b.of(pl.sid).scene, short, i, prj, ras_run.version_text(prog))
    try:
        ras_run.compute(prog, prj, i, timeout_s, say)
        g = prj.with_suffix(f".g{pl.geometry:02d}.hdf")
        ras_cover.associate(g, prj.parent / ras_cover.FOLDER / f"{ras_cover.LAYER}.hdf")
        said = ras_run.property_tables(prog, g)
        n = ras_cover.used(g, ras_files.AREA)
    finally:
        f.write_bytes(text)
    if n is None or n[1] == n[2] == n[0]:
        raise HecError("HEC-RAS did not take Manning's n from the land cover layer. Choose one value for the whole valley on the HEC-RAS list to go on "
                       f"without it. {said[-300:]}")
    say(f"Manning's n over the cell faces: {n[0]:.3f} to {n[2]:.3f}, half of them under {n[1]:.3f}")


def _volume(pl: Plan) -> float:
    """What flows into the reservoir while the plan runs, ac-ft."""
    dt, q = pl.pool_inflow
    q = np.asarray(q, float)[:int(np.ceil(pl.hours * 60 / dt)) + 1]
    return float(np.trapezoid(q) * dt * 60 / 43560)


def _largest(plans: list[Plan], v: dict, longer: float) -> tuple[int, Plan, float]:
    """(number, plan, interval in seconds) of a quick run of the largest flood, with an interval up to `longer` times the one on the list."""
    i, pl = next(((i, p) for i, p in enumerate(plans, 1) if p.sid == "sdf"), (len(plans), plans[-1]))
    step = float(max([x for x in RS.STEPS if x <= float(v["step_s"]) * max(longer, 1.0)], default=v["step_s"]))
    quick = replace(pl, interval=_interval(step), tables=False)
    if pl.one is not None:
        quick.one = replace(pl.one, warmup_hr=min(pl.one.warmup_hr, LOOK_SETTLES_HR))
    if pl.breach is not None:  # certain to fail, also when the pool comes up a little lower than in HEC-HMS
        quick.breach = replace(pl.breach, trigger_elev=round(pl.breach.trigger_elev - 1.0, 2))
    return i, quick, step


def _first_look(plans: list[Plan], b: Built, v: dict, prj: Path, prog: Program, timeout_s: float, say) -> FirstLook:
    """The ground the largest flood covers, from a quick run on a wide mesh of large cells."""
    i, quick, _ = _largest(plans, v, b.scene.cell_ft / float(v["cell_ft"]))  # larger cells allow longer steps
    progress.of(say).start("look", timing.plan_s(b, quick, "look"))
    say(f"A first look at how far the flood spreads ({quick.title.lower()}, cells of {b.scene.cell_ft:g} ft)")
    ras_files.write_plan(b.scene, quick, i, prj, ras_run.version_text(prog))
    with _named("look", prj, i):
        r = ras_read.read(ras_run.compute(prog, prj, i, timeout_s, say), quick.sid)
    e = ras_read.touches_edge(r, b.scene, inflows=False)
    low = ras_read.flood_ground(r, b.scene, b.ground, LOOK_LOW_FT)
    return FirstLook(ras_read.wet_ground(r, b.scene, b.river), shapely.Polygon(b.scene.perimeter), r.mesh.centers[e], r.top[e], b.scene.cell_ft, low or shapely.Polygon())


def _sunny_look(sheet, plans: list[Plan], b: Built, v: dict, prj: Path, prog: Program, timeout_s: float, say) -> tuple[Optional[tuple], float]:
    """((the ground of the sunny-day flood, the size of the cells of its own mesh, the room beside it), how many hours it needs where the list has too few), from a quick run on the
    mesh of the first look. None where it has no mesh of its own."""
    i, pl = next(((i, x) for i, x in enumerate(plans, 1) if x.sid == "sunny_day"), (0, None))
    cell, own = float(v["cell_ft"]), float(v.get("sunny_day_cell_ft") or 0.0)
    if pl is None or own > RS.OWN_MESH * cell:
        return None, 0.0
    quick = replace(pl, interval=_interval(RS.finer_step(float(v["step_s"]), b.scene.cell_ft / cell)), side_inflows={k: (dt, 0.0 * q) for k, (dt, q) in pl.side_inflows.items()})
    progress.of(say).start("sunny_look", timing.plan_s(b, quick, "sunny_look"))
    say(f"A first look at the sunny-day flood, for a finer mesh of its own (cells of {b.scene.cell_ft:g} ft)")
    while True:
        ras_files.write_plan(b.scene, quick, i, prj, ras_run.version_text(prog), flows=True)
        with _named("look", prj, i):
            r = ras_read.read(ras_run.compute(prog, prj, i, timeout_s, say), quick.sid)
        if not ras_read.still_rising(r, river=_always(quick)) or sheet.var("sunny_day_hours").changed or quick.hours >= LONGEST_HR:
            break
        lengthen(quick, min(2 * quick.hours, LONGEST_HR))
        say(f"The flood was still moving down the valley when the run ended. Looking again for {quick.hours:g} hours")
    area = ras_read.flood_ground(r, b.scene, b.ground, 0.0)
    if area is None:
        return None, 0.0
    under = ras_read.flood_ground(r, b.scene, b.ground, LOOK_LOW_FT)
    far = max(LineString(b.river).intersection(area.buffer(b.scene.cell_ft)).length, b.scene.cell_ft)
    wide = area.area / far
    size = own or RS.sunny_cell(v, wide, far, quick.hours, under.area / far)
    longer = quick.hours if quick.hours > pl.hours else 0.0
    if size > RS.OWN_MESH * cell:
        return None, longer
    say(f"The sunny-day flood is about {wide:,.0f} ft wide, so its own mesh has cells of {size:g} ft")
    return (under, size, RS.sunny_room(size, wide)), longer


def _more_room(run, b: Built, i: int, pl: Plan, r: ras_read.Plan, own: tuple, prj: Path, prog: Program, timeout_s: float, say) -> tuple:
    """The sunny-day flood's own mesh again, wider where the water stands against its edge. Returns what it was made from, for the next time."""
    say("The sunny-day flood reaches the edge of its mesh. Making the mesh wider")
    area, cell, room = own = wider_own(r, b.sunny, own)
    before = b.ground.z.copy()
    b.sunny = ras_scene.own_mesh(run, b, area, cell, room, say)
    pl.side_inflows = _mean_flows(b.sunny.scene, pl.hours)
    version = ras_run.version_text(prog)
    ras_files.put(prj.with_suffix(".g02"), ras_files.geometry(b.sunny.scene, version, b.cover is not None))
    ras_files.write_plan(b.sunny.scene, pl, i, prj, version, flows=True)
    if not np.array_equal(b.ground.z, before, equal_nan=True):
        b.ground.save(prj.parent / "Terrain" / "ground_ft.tif")
        _terrain(prog, prj, say)
    prj.with_suffix(".g02.hdf").unlink(missing_ok=True)
    if b.cover is not None:
        _faces_n(b, i, pl, prj, prog, timeout_s, say)
    return own


def wider_own(r: ras_read.Plan, sunny: Built, own: tuple) -> tuple:
    """(ground, size of the cells, room beside it) of the sunny-day flood's own mesh, with the ground beside the edge that the water stands against."""
    area, cell, room = own
    more = ras_read.backwater(r, sunny.scene, sunny.ground)
    beside = shapely.unary_union(shapely.points(r.mesh.centers[ras_read.touches_edge(r, sunny.scene)]).tolist()).buffer(max(2 * room, 6 * cell))
    return shapely.unary_union([area, beside, *([more] if more is not None else [])]), cell, room


def _made_longer(sid: str, hours: float) -> str:
    return f"{LONGER[sid]} was made {hours:g} hours long, so that the flood gets through."


def goes_on(pl: Plan, r: ras_read.Plan) -> bool:
    """Whether the flood had not got through yet when the run ended, so that OpenEAP runs it again for longer. The design flood only in 1D, where that takes minutes: the checks ask about it in 2D."""
    return pl.hours < LONGEST_HR and bool(ras_read.still_rising(r, river=_always(pl)) if pl.sid == "sunny_day" else pl.one is not None and ras_read.near_its_peak(r))


def _always(pl: Plan) -> float:
    """The cfs that come into the model all the time, flood or not."""
    return sum(max(float(np.min(q)), 0.0) for _, q in (pl.pool_inflow, *pl.side_inflows.values()))


def lengthen(pl: Plan, hours: float) -> None:
    """The same plan for more hours, its inflows held at their last value where they end."""
    def hold(x: tuple[int, np.ndarray]) -> tuple[int, np.ndarray]:
        n = int(np.ceil(hours * 60 / x[0])) + 1
        return x[0], np.pad(x[1], (0, max(n - len(x[1]), 0)), mode="edge")

    pl.hours, pl.pool_inflow = hours, hold(pl.pool_inflow)
    pl.side_inflows = {k: hold(q) for k, q in pl.side_inflows.items()}


def _longer(pl: Plan, hours: float, b: Built, prj: Path, number: int, prog: Program) -> None:
    lengthen(pl, hours)
    ras_files.write_plan(b.of(pl.sid).scene, pl, number, prj, ras_run.version_text(prog), flows=True)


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
