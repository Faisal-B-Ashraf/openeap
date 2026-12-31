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
import math
import re
from contextlib import contextmanager
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Collection, Optional, Sequence

import numpy as np
import shapely
from shapely.geometry import LineString

from .. import progress
from ..computer import awake
from ..plain import take_away, write_text
from . import by_hand, dams_above, falls, hidden_bed, hms_model, kept_runs, kept_tables, large_river, other_dams, own_ground, place, ras1d, ras1d_run, ras_cover, ras_files, ras_read, ras_run, ras_scene, road_results, road_tables, roads, survey, their_friction, their_model, timing
from . import ras_settings as RS
from .hms_model import HecError
from .programs import Program, find_ras
from .ras_files import SA_TOL_FT, Breach, OneD, Plan
from .ras_scene import Built, FirstLook, Highest, NoFurtherGround, Reach, build, folder, outline

RUNS = {"sdf_no_breach": "Design flood, dam intact", "sdf": "Design flood breach", "sunny_day": "Sunny-day breach"}
LONGER = {"sdf_no_breach": "The design flood run with the dam intact", "sdf": "The design flood breach run", "sunny_day": "The sunny-day run"}
PLAN_TIMEOUT_S = 6 * 3600
LONGEST_HR = 72.0  # a run that OpenEAP lengthens by itself stops here
SLOWER = 1.25  # how much longer a flood may take in the real runs than in the first look, which has larger cells and one roughness for the whole valley
LOOK_LOW_FT = 2.0  # the large cells of a first look let the water run off too easily: a narrow flood stands up to so much higher in small ones
AT_EDGE = 3  # in so many cells the flood may stand against the edge of its mesh: single low spots
MORE_ROOM = 2  # so many times a mesh is made wider because of it
SELDOM = {"hydrograph_s": 300.0, "mapping_interval": "10MIN"}  # how often a first look in 2D writes its flows and its water. It is after the highest water, which HEC-RAS keeps at every step
VOLUME, ROUGHER = "volume_times", "roughness_times"  # Run.cache: the reservoir's volume times this, and the roughness of FEMA's sections, for the input tests (input_tests.py)
LOOKED, LOOKS = "looked_1d", "looks_1d"  # run.cache: what the quick looks found, and those of another run to take instead, so that both have the same cross sections (input_tests)
BUILT = 3  # one more in every version that builds the HEC-RAS model, or reads its results, in another way than the one before: results made the old way are out of date then, whatever the inputs say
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
    return {"built": BUILT, "variables": {k: v for k, v in s.values().items()}, "runs": wanted(run),
            "hms": hms.meta.get("fingerprint") if hms is not None else None, **({"terrain": own} if (own := own_ground.mark(run, s.values())) else {}), **({"survey": given} if (given := survey.mark(run, s.values())) else {}), **({"fema_model": theirs} if (theirs := their_model.mark(run)) else {}),
            "dam": [d.crest, d.crest_length_ft, d.height_ft, [[o.crest_elev_ft, o.length_ft, o.coefficient] for o in d.outlets]],
            "places": [[x.name, x.latitude, x.longitude] for x in run.project.downstream]}


def fingerprint(x: dict) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:16]


def last(run) -> dict:
    """What is written down about the run whose results are on disk. Empty where there are none."""
    try:
        return json.loads((folder(run) / "openeap_run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def version_of(run) -> str:
    """The run that the results on disk come from, and what somebody changed in its model by hand. An approval of the model holds for this and no other."""
    meta = last(run)
    changes = (meta.get("by_hand") or {}).get("changes")
    return meta.get("fingerprint", "") + (" " + fingerprint({"changes": changes, "summary": meta.get("summary")}) if changes else "")


def built(run) -> Optional[int]:
    """Which way of building the model made the results on disk (BUILT). None: an OpenEAP before that was counted, or no results."""
    return last(run).get("built")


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
    if meta.get("built") != BUILT:
        return None, ("An older OpenEAP made these HEC-RAS results. This one builds the model better, so they are out of date. It takes the finished floods whose model comes out as it was, and computes only the others. "
                      "Run HEC-RAS again.")
    if meta.get("fingerprint") != now:
        return None, "The inputs changed since HEC-RAS ran, so its results are out of date. Run HEC-RAS again."
    # somebody may have moved, renamed or copied the folder since, or opened it on another computer: the models are where the folder is now
    here = {case: str(model_folder(run, meta["method"], case) / re.split(r"[\\/]", was)[-1]) for case, was in (meta.get("models") or {"": meta["project"]}).items()}
    return {**meta, "project": next(iter(here.values())), **({"models": here} if "models" in meta else {})}, ""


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


def one_d(v: dict, dam_rs: str) -> OneD:
    """How HEC-RAS computes a 1D model, from the values of the HEC-RAS list."""
    return OneD((ras1d.RIVER, ras1d.REACH, dam_rs), str(v["solver"]), bool(v.get("mixed", True)), float(v.get("froude_limit", 1.0)), int(v.get("froude_power", 4)), float(v["ws_tol_ft"]), int(v["max_iterations"]),
                float(v["warmup_hr"]), int(v.get("friction", 1)), float(v.get("structure_factor", 3.0)))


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
        common["one"] = one_d(v, b.scene.dam_rs)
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
    fails = dams_above.fails_at(hms.elev, float(v["sdf_trigger_ft"]))
    calm = max(int((hms.t_hr[fails] - first) * 60 / dt), 0) + 1  # the steps of the design flood before the dam fails

    def brings(mile: float) -> float:
        """The largest flow that the design storm brings to a river mile before the dam fails."""
        above = [i for i in b.scene.inflows if all(float(t.get("river_mile") or 0.0) <= mile for t in i.streams)]
        return float(sum((storm[i.name][1][:calm] for i in above), _slice(hms.t_hr, hms.outflow, first, all_, dt)[:calm]).max()) + always

    river = lambda mile: float(v["sunny_inflow_cfs"]) + always + sum(float(dry[i.name][1][0]) for i in dry_b.scene.inflows if all(float(t.get("river_mile") or 0.0) <= mile for t in i.streams))  # noqa: E731
    others = {sid: other_dams.breaches(b.of(sid).scene, sid, off, v["progression"], q, (ras1d.RIVER, ras1d.REACH) if one else None) for sid, q in (("sunny_day", river), ("sdf", brings))}
    if one:  # the river settles at the first flows before the clock starts: with what the dam lets go coming in, the reservoir keeps its level meanwhile
        inflow[1][0] = let_go + always
        for i in b.scene.inflows:  # the side streams start as on a day without a storm. Hours at the storm's own flow would fill the ponds above closed roads before it has brought that water
            storm[i.name][1][0] = min(storm[i.name][1][0], sum(large_river.own_flow(t) for t in i.streams))
    out, notes = [], []
    calm_pool = RS.calm_pool(run, v)
    above, wave = dams_above.waves(run, v), dams_above.sunny(run, v, calm_pool, n_dry)
    if above:
        notes += dams_above.said(above, wave, v, d.name)
    late = wave.fails(v) if wave is not None else None  # a dam above fills the reservoir first
    for sid in wanted(run):
        br = None
        if sid != "sdf_no_breach":
            falls = {"sunny_day_trigger_ft": late[0], **({"sunny_day_mode": "overtopping"} if wave.tops_hr is not None else {})} if sid == "sunny_day" and late is not None else {}
            br, said = breach_of(sid, {**v, **falls}, d, b.of(sid), float({**v, **falls}[f"{sid}_trigger_ft"]), run.project.breach_bottom)
            notes += said
        if sid == "sunny_day":
            long = n_dry + (late[1] if late is not None else 0.0)
            into = (60, np.full(int(np.ceil(long)) + 1, float(v["sunny_inflow_cfs"]) + always)) if wave is None else (dams_above.STEP_MIN, wave.flow(long) + always)
            into[1][0] = RS.runs_off(run, v) + always  # what the dam lets out at that level. The river's own flow on top of it lifted a small lake in New York by 1.8 ft while the river below settled for 12 hours: half as much water again
            out.append(Plan(sid, RUNS[sid], t0, long, round(calm_pool + off, 2), into, _mean_flows(dry_b.scene, long) if long > n_dry else dry, br,
                            start_flow_cfs=float(v["sunny_inflow_cfs"]), **common))
            if dry_b is not b:  # smaller cells ask for shorter steps
                out[-1].geometry, out[-1].interval = 2, _interval(RS.finer_step(float(v["step_s"]), dry_b.scene.cell_ft / b.scene.cell_ft))
        else:
            into = inflow
            if above and sid == "sdf":
                into = (dt, dams_above.with_storm(above, np.arange(len(inflow[1])) * dt / 60.0, inflow[1], max(float(hms.t_hr[fails]) - first, 0.0)))
            out.append(Plan(sid, RUNS[sid], t0 + timedelta(hours=first), n_sdf, round(pool0 + off, 2), into, storm, br,
                            start_flow_cfs=let_go, **common))
    for pl in out:
        pl.others = others.get(pl.sid, [])
        sc = b.of(pl.sid).scene
        if not one and sc.fills:
            pl.warmup_hr, more = other_dams.before(sc, max(all_, pl.hours))
            pl.side_inflows = {**pl.side_inflows, **more}
    if "sdf" in wanted(run):
        notes += other_dams.early(b.ways, "sdf", d.name)
    return out, list(dict.fromkeys(notes))


# ------------------------------------------------------------------ writing and running


def _largest_flow(run, v: dict, b: Built, hms) -> Callable[[float], float]:
    """The largest flow that the plans can bring to each distance down the river of the 1D model b."""
    plans, at = make_plans(run, v, b, hms)[0], b.scene.valley
    q = road_tables.most(b.scene, plans, [SimpleNamespace(up=x) for x in at])
    return lambda s: float(np.interp(s, [x.s for x in at], q))


def model_folder(run, method: str, case: str = "") -> Path:
    """Each kind of model keeps its own HEC-RAS project, so that trying one does not lose the other. case: open, for the second one where the roads are run both ways."""
    return place.plain(folder(run) / (("model_1d" if method == "1d" else "model") + ("_open" if case == "open" else "")))


def _models(run) -> list[Path]:
    return [model_folder(run, method, case) for method in ("1d", "2d") for case in ("", "open")]


def keeps_floods(run) -> bool:
    """Whether HEC-RAS has finished floods of this project that the next run may take."""
    return any(kept_runs.some(f) for f in _models(run))


def forget_floods(run) -> None:
    """Have HEC-RAS compute every flood of this project again, also those it has finished with the same model."""
    for f in _models(run):
        kept_runs.forget(f)


def write_model(run, say: Callable[[str], None] = lambda s: None, version: str = "6.20", http=None, look: bool = False, seen: Optional[FirstLook] = None, water=None, more: float = 1.0,
                case: str = "", sunny: Optional[tuple] = None, swung: Sequence[tuple[float, float]] = (), calm: Sequence[tuple[float, float]] = (), weirs: Collection[str] = ()):
    """Write the whole HEC-RAS project. Returns (built scene, plans, .prj file, notes). look, seen, case, sunny: see ras_scene.build; water, more, swung, calm, weirs: see ras1d.build.
    look in 1D: smaller tables for the roads (road_files.LOOK_TABLE)."""
    hms, why = hms_model.current(run)
    if hms is None:
        raise HecError((why or "HEC-HMS has not run yet.") + " HEC-RAS takes its flows from it, so run HEC-HMS first.")
    sheet = RS.ras(run)
    v = sheet.values()
    try:
        b = ras1d.build(run, sheet, http, say, water, more, case, swung, calm, weirs) if v["method"] == "1d" else build(run, sheet, http, say, look, seen, case, sunny)
        if v["method"] == "1d":
            their_model.into(run, b, water, weirs, lambda: _largest_flow(run, v, b, hms), calm)
            hidden_bed.into(run, b, v)
            their_friction.rougher(b.scene.valley, float(run.cache.get(ROUGHER) or 1.0))
            their_model.near_the_dam(run, b, v)
    except ValueError as e:
        raise HecError(f"The HEC-RAS geometry could not be made: {e}") from None
    if (times := float(run.cache.get(VOLUME) or 1.0)) != 1.0:
        b.scene.elev_volume = [(e, round(x * times, 3)) for e, x in b.scene.elev_volume]
    plans, notes = make_plans(run, v, b, hms)
    if v["method"] == "1d":
        road_tables.size(b.scene, plans)
        their_model.size(b.scene, plans, water)
    out = model_folder(run, v["method"], case)
    if (theirs := by_hand.aside(out)) is not None:
        say(f"Somebody changed the HEC-RAS model since OpenEAP's last run. That model is kept in the folder {theirs.name}, and OpenEAP writes its own anew")
    prj = files(b, plans, v, out, version, look)
    write_text(folder(run) / "layout.geojson", json.dumps(outline(b)))
    return b, plans, prj, b.notes + (b.sunny.notes if b.sunny is not None else []) + notes


def files(b: Built, plans: list[Plan], v: dict, out: Path, version: str, look: bool = False) -> Path:
    """The HEC-RAS project with its land cover and its ground. Returns the .prj file."""
    from pyproj import CRS

    mapped = b.cover is not None and v["method"] == "2d"  # a cross section carries its own n
    prj = ras_files.write(b.scene, plans, out, version, cover=mapped, second=b.sunny.scene if b.sunny is not None else None, look=look)
    if mapped:
        c = b.cover
        codes, table = ras_cover.below_dam(c.codes, c.x0, c.y1, c.step, c.table, b.river, float(v["toe_ft"]), float(v["near_dam_n"]), float(v["near_dam_ft"]))
        ras_cover.write_layer(out / ras_cover.FOLDER, codes, c.x0, c.y1, c.step, b.epsg, table)
    (out / "Terrain").mkdir(exist_ok=True)
    (out / "Terrain" / "Projection.prj").write_text(CRS.from_epsg(b.epsg).to_wkt("WKT1_ESRI"))
    b.ground.save(out / "Terrain" / "ground_ft.tif")  # after each look, in 1D too: the banks of the closed roads stand in it, and they go by the look's water
    return prj


@awake()
def run_model(run, say: Callable[[str], None] = lambda s: None, prog: Optional[Program] = None, http=None, timeout_s: float = PLAN_TIMEOUT_S) -> dict:
    """Write the model, compute every run in HEC-RAS and write the results. Raises HecError with the reason when it cannot."""
    from . import fema_model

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
    told, models, summary, made = {}, {}, {}, []
    for n, case in enumerate(cases):
        p.part = f" {case}" if n else ""
        if case:
            say(f"The model with the roads {case}, {n + 1} of {len(cases)}")
        b, plans, done, said, wide, prj = (_run_1d if v["method"] == "1d" else _run_2d)(run, sheet, v, prog, http, timeout_s, say, case)
        if v["method"] == "2d":
            p.start("results")
        say("Reading the results: flood limits, depths and arrival times")
        how = {"places_of": ras1d_run.Places1D, "method": "1d"} if v["method"] == "1d" else {}
        summary = ras_read.write_results(done, b, run, out / case if case else out, f"HEC-RAS {prog.version}", said + wide, {pl.sid: volume(pl) for pl in plans}, **how,
                                         computed={pl.sid: {"step_s": ras_files.seconds_of(pl.interval), **({"solver": pl.one.solver} if v["method"] == "1d" else {})} for pl in plans})
        told[case], models[case] = (said, wide), str(prj)
        made.append((prj, b, plans))
    if len(cases) > 1:
        say("Joining the two: the worse of both at every place")
        summary = road_results.join(out, cases)
    p.part = ""
    notes, look = (list(dict.fromkeys(x if all(x in t[k] for t in told.values()) else f"Roads {case}: {x}" for case, t in told.items() for x in t[k])) for k in (0, 1))  # what holds both ways stands once
    notes = [*fema_model.noted(run), *notes, *look]
    meta = {"fingerprint": fp, "built": BUILT, "version": prog.version, "method": v["method"], "notes": notes, "look": look, "summary": summary, "project": models[cases[0]], **({"models": models} if len(cases) > 1 else {})}
    meta["sections" if v["method"] == "1d" else "cells"] = len(b.scene.cells)
    if b.sunny is not None:
        meta["sunny_day_cells"] = len(b.sunny.scene.cells)
    if v["method"] == "1d" and (theirs := {case: at for case, (_, x, _) in zip(cases, made) if (at := [round(k.up.s / ras1d.FT_PER_MI, 2) for k in their_model.bridges(x.scene)])}):
        meta["fema_bridges"] = theirs  # by the model: where a road is blocked, its bank stands in place of the bridge
    if v["method"] == "1d" and (there := their_model.stretch(b.scene)):
        meta["fema_miles"] = [round(x, 2) for x in there]  # from where to where the model has the sections of FEMA's own. Above and below stand OpenEAP's
        meta["fema_sections"] = their_model.as_given(b.scene)
    if b.foot_ft == b.foot_ft:
        meta["foot_ft"] = round(b.foot_ft, 2)  # NAVD88
    for x in made:
        by_hand.keep(*x)
    write_text(folder(run) / "openeap_run.json", json.dumps(meta, indent=1))
    return meta


def _flood(prog: Program, prj: Path, i: int, sid: str, timeout_s: float, say) -> ras_read.Plan:
    return kept_runs.flood(prog, prj, i, timeout_s, say, lambda f: ras_read.read(f, sid))[0]


def _run_2d(run, sheet, v: dict, prog: Program, http, timeout_s: float, say, case: str = ""):
    say(f"Values from the list: cells {v['cell_ft']:g} ft, Manning's n {v['manning_n']:g}, interval {v['step_s']:g} s, "
        f"{v['length_mi']:g} miles of river")
    version, p = ras_run.version_text(prog), progress.of(say)
    p.start("ground")
    b, plans, prj, _ = write_model(run, say, version, http, look=True, case=case)
    _terrain(prog, prj, say)
    (seen, storm), ground = _first_look(sheet, plans, b, v, prj, prog, timeout_s, say), b.ground.z
    own, dry = _sunny_look(sheet, plans, b, v, prj, prog, timeout_s, say)
    p.start("mesh")
    b, plans, prj, notes = write_model(run, say, version, http, seen=seen, case=case, sunny=own)
    for i, pl in enumerate(plans, 1):
        if hours := dry if pl.sid == "sunny_day" else storm:
            _longer(pl, hours, b, prj, i, prog, notes)
    if not np.array_equal(b.ground.z, ground, equal_nan=True):  # the cuts below the breach and on the side streams' ways follow the mesh
        _terrain(prog, prj, say)
    for pl in plans:
        p.size(pl.sid, timing.plan_s(b, pl))
    notes += _land_cover(b, plans, prj, prog, timeout_s, say)

    def one(i: int, pl: Plan) -> ras_read.Plan:
        nonlocal own
        r = _flood(prog, prj, i, pl.sid, timeout_s, say)
        for _ in range(MORE_ROOM):
            if pl.geometry != 2 or len(ras_read.short_of_room(r, b.sunny.scene, b.sunny.ground)) <= AT_EDGE:
                break
            own = _more_room(run, b, i, pl, r, own, prj, prog, timeout_s, say)
            notes.extend(x for x in b.sunny.notes if x not in notes)
            p.start(pl.sid, timing.plan_s(b, pl))
            r = _flood(prog, prj, i, pl.sid, timeout_s, say)
        return r

    done, wide = _compute(sheet, plans, b, prj, prog, notes, one, say)
    for _ in range(MORE_ROOM):
        at = {pl.sid: len(ras_read.short_of_room(done[pl.sid], b.scene, b.ground)) for pl in plans if pl.geometry == 1}
        sid = max(at, key=at.get)
        if at[sid] <= AT_EDGE:
            break
        say(f"The {RUNS[sid].lower()} reaches the edge of the mesh. Following the water further, and running the floods of this mesh again")
        p.again("mesh")
        last, hours, seen = b, {pl.sid: pl.hours for pl in plans}, stood(_together([done[pl.sid] for pl in plans if pl.geometry == 1]), b, seen.beyond)
        said = [x for x in notes if "sunny-day" in x.lower()]
        try:
            b, plans, prj, notes = write_model(run, say, version, http, seen=seen, case=case, sunny=own)
        except NoFurtherGround as e:  # nothing is written yet: the finished floods stay
            notes.append(f"The {RUNS[sid].lower()} runs on past the end of the terrain, {e} Run HEC-RAS again later: it goes on from the floods that are finished.")
            say(notes[-1])
            break
        notes += [x for x in said if x not in notes]
        for i, pl in enumerate(plans, 1):
            if pl.hours < hours[pl.sid]:
                _longer(pl, hours[pl.sid], b, prj, i, prog)
        kept = {"sunny_day": done["sunny_day"]} if b.sunny and same_mesh(last.sunny, b.sunny, in_water(done["sunny_day"])) else {}  # the sunny-day flood on a mesh of its own, which mostly stays as it was
        for g in (1,) if kept else (1, 2):
            take_away(prj.with_suffix(f".g{g:02d}.hdf"))
        if not np.array_equal(b.ground.z, last.ground.z, equal_nan=True):
            _terrain(prog, prj, say)
        notes += _land_cover(b, [pl for pl in plans if pl.sid not in kept], prj, prog, timeout_s, say)
        done = kept  # the floods of the smaller mesh take up to a gigabyte
        done, wide = _compute(sheet, plans, b, prj, prog, notes, one, say, kept)
    wide += _second_ways(b, done) + _cut_off(b, plans, done)
    return b, plans, done, notes, wide, prj


def _cut_off(b: Built, plans: list[Plan], done: dict[str, ras_read.Plan]) -> list[str]:
    n = {pl.title.lower(): len(ras_read.short_of_room(done[pl.sid], b.of(pl.sid).scene, b.of(pl.sid).ground)) for pl in plans}
    return [f"The {title} touches the edge of the mesh in {k} cells, so its limit is cut off there. Give it more room on the HEC-RAS list." for title, k in n.items() if k > AT_EDGE]


def look_at(b: Built, plans: list[Plan], done: dict[str, ras_read.Plan]) -> list[str]:
    """What to look at in runs that OpenEAP did not start itself (ras_taken)."""
    return [x for pl in plans for x in _to_look_at(pl, done[pl.sid])] + (_second_ways(b, done) + _cut_off(b, plans, done) if plans[0].one is None else [])


def _looks_1d(run, sheet, v: dict, prog: Program, http, timeout_s: float, say, case: str = ""):
    """Quick looks at the largest flood, until the cross sections are long enough for it. Returns (the water of the last look, how much further than the list says a section may go for high
    ground, the ways of computing for the real runs, best first, how many hours the storm runs need where the list has too few)."""
    if (given := run.cache.get(LOOKS)) is not None:
        return given
    allowed, water = ras1d_run.attempts(v, sheet), None
    tries, first = allowed, allowed[0]
    for n, more in enumerate(ras1d_run.FURTHER, 1):
        b, plans, prj, _ = write_model(run, say, ras_run.version_text(prog), http, look=True, water=water, more=more, case=case)
        i, quick, longest = _largest(plans, v, 3.0)
        progress.of(say).start("look", timing.plan_s(b, quick, "look", fresh=not kept_tables.have(prj)) * (2 if water is None else 1))  # the first one seldom does
        say(f"A first look at how high the flood rises ({quick.title.lower()})")
        ways = list(dict.fromkeys([(first[0], longest), *tries]))
        r = ras1d_run.compute(prog, prj, i, quick, b, ways, timeout_s, say, look=True)
        tries = ras1d_run.after_look(allowed, ways, (first[0], longest))
        over, water = ras1d_run.over_the_ends(r, b.scene), ras1d.Water.of(b, r, water)
        if not over:
            break
        say(f"The water rises above the ends of {len(over)} cross section{'s' if len(over) > 1 else ''}. Making {'them' if len(over) > 1 else 'it'} longer")
        if n > 1 and len(over) <= ras1d_run.FEW * len(b.scene.valley):
            more = ras1d_run.FURTHER[min(n, len(ras1d_run.FURTHER) - 1)]
            break
    run.cache[LOOKED] = found = water, more, tries, min(2 * quick.hours, LONGEST_HR) if not sheet.var("sdf_hours").changed and goes_on(quick, r) else 0.0
    return found


def _run_1d(run, sheet, v: dict, prog: Program, http, timeout_s: float, say, case: str = ""):
    """The 1D model and its floods. Where HEC-RAS stays unstable with every solver and step, once more without ground that begins to carry flow all at once, the usual reason. Then with the open roads as cross
    sections: a flood that is a little too low above a road is better than none."""
    ways = [("", "", "", "")]
    for way, why, now, note in ways:
        for k in (ras1d.CALM, ras1d.ALONG):
            run.cache[k] = k == way
        if way:
            say(f"{why}. {now}")
            progress.of(say).again("ground")
        try:
            b, plans, done, notes, wide, prj = _floods_1d(run, sheet, v, prog, http, timeout_s, say, case)
        except HecError as e:
            if "unstable" not in str(e).lower():
                raise
            if not way:
                stays, many, weirs = "HEC-RAS stayed unstable with every solver and time step", run.cache.get(ras1d.SWITCHES), run.cache.get(ras1d.OPEN_WEIRS)
                if many:
                    ways.append((ras1d.CALM, f"{stays}. At {many} cross section{'s' if many > 1 else ''} ground beside the stream holds still water until the flood stands over its rim, and then carries flow with all of its "
                                 "depth at once", "Computing it once more with flow only above the rim there",
                                 "So only the water above the rim flows there in this model. The flood can stand a little higher at such places than it would."))
                if weirs and not sheet.var("through_roads").changed:
                    ways.append((ras1d.ALONG, f"{stays}. {'An open road stands' if weirs == 1 else f'{weirs} open roads stand'} in the model as a weir with the shape of its opening",
                                 "Computing it once more with a cross section along the top of the road", "So this model has a cross section along the top of the road. That lets too much water through a narrow opening: "
                                 "above the road the flood can stand higher than here, and below it be smaller. Compare it with a run in 2D."))
            if way == ways[-1][0]:
                raise HecError(f"{str(e).rstrip('. ')}. No way of computing this valley in 1D came out stable. Choose 2D on the HEC-RAS list: it has no cross sections that this can happen at.") from e
        else:
            if way:
                notes.append(f"{why}. {note}")
            their_model.keep_calm(run, b.scene)
            return b, plans, done, notes, wide, prj


def _floods_1d(run, sheet, v: dict, prog: Program, http, timeout_s: float, say, case: str = ""):
    say(f"Values from the list: 1D, cross sections every {v['xs_spacing_ft']:g} ft, interval {v['step_s']:g} s, {v['length_mi']:g} miles of river")
    version, p = ras_run.version_text(prog), progress.of(say)
    p.start("ground")
    water, more, tries, storm = _looks_1d(run, sheet, v, prog, http, timeout_s, say, case)
    mine, swung, calm, settles, ways = sheet.var("warmup_hr").changed, [], [], float(v["warmup_hr"]), list(tries)
    further = []  # what went wrong with the cross sections further apart
    closest = 0.0 if any(sheet.var(k).changed for k in ("xs_spacing_ft", "xs_closest_ft")) else float(v["xs_closest_ft"])
    took: dict[str, float] = {}  # the hours that each flood needed before the cross sections moved closer together
    weirs: dict[str, str] = {}  # key and name of the blocked roads that stand in the model as weirs across the river
    decks_only = False  # HEC-RAS did not get through with them
    made: dict[str, dict] = {}  # by flood: how the tables of the roads were made in its run

    def one(i: int, pl: Plan) -> ras_read.Plan:
        r = ras1d_run.compute(prog, prj, i, pl, b, tries, timeout_s, say, longer=not mine and pl.one.warmup_hr == float(v["warmup_hr"]), closest_ft=closest if len(swung) < ras1d_run.CLOSER else 0.0,
                              still=True, weirs=not decks_only)
        if weirs and (why := [x for k, x in ras1d_run.errors(r, b.scene) if k > 1.0]):
            raise HecError(f"it finished with {' and '.join(why)}")
        for x in plans:  # a pond that needs longer to settle needs it before every flood
            x.one = replace(x.one, warmup_hr=max(x.one.warmup_hr, pl.one.warmup_hr))
        made[pl.sid] = road_tables.as_made(b.scene)
        return r

    def to_compare(done: dict) -> None:
        """The two design floods are held against each other, so both run on the same tables."""
        i, pl = next(((i, x) for i, x in enumerate(plans, 1) if x.sid == "sdf_no_breach" and "sdf" in done), (0, None))
        if pl is None or not (other := [now[0] for rs, now in made["sdf"].items() if made[pl.sid].get(rs) != now]):
            return
        p.start(pl.sid, timing.plan_s(b, pl))
        say(f"The {next(x.title for x in plans if x.sid == 'sdf').lower()} needed another of HEC-RAS's tables for {_listed(other)} than the {pl.title.lower()} before it. Running that one once more with the same table"
            f"{'s' if other[1:] else ''}, so that the two can be compared")
        if (r := ras1d_run.on_the_same_tables(prog, prj, i, pl, b, tries, timeout_s, say)) is not None:
            r.made_early_pct = ras_read.made_early(r, b.scene.elev_volume, pl.pool_inflow)
            done[pl.sid] = r
        else:
            notes.append(f"HEC-RAS's tables for {_listed(other)} are not the same in the {pl.title.lower()} run and in the run with the failure. What the failure adds to the flood can be wrong right above such a place.")

    b = None
    while True:
        had = b.scene.falls if b is not None else {}  # the weirs at steep falls that the floods of the model before this one had got, see falls.py
        b, plans, prj, notes = write_model(run, say, version, http, water=water, more=more, case=case, swung=swung, calm=calm, weirs=weirs)  # as high as that water, with the side valleys it backs into
        there = {b.scene.valley[i].rs for i in falls.steep(b.scene)}
        for i, pl in enumerate(plans, 1):
            if again := {rs: w for rs, w in had.get(pl.sid, {}).items() if rs in there}:
                falls.give(b.scene, pl, i, again, prj, version)
            pl.one = replace(pl.one, warmup_hr=max(pl.one.warmup_hr, settles))
            needs = max(took.get(pl.sid, 0.0), storm if pl.sid != "sunny_day" else 0.0)
            if needs > pl.hours:
                _longer(pl, needs, b, prj, i, prog, notes)
            p.size(pl.sid, timing.plan_s(b, pl, fresh=pl is _in_order(plans)[0][1] and not kept_tables.have(prj)))
        try:
            done, wide = _compute(sheet, plans, b, prj, prog, notes, one, say)
            to_compare(done)
            break
        except ras1d_run.Held as e:
            settles, took = plans[0].one.warmup_hr, {pl.sid: pl.hours for pl in plans}
            weirs |= {k.way.road.key: k.way.road.name for k, _ in e.roads}
            tries[:] = [x for x in tries if x[0] == tries[0][0]]  # no other solver only to keep the weirs
            k, high = max(e.roads, key=lambda x: x[1])
            say(f"HEC-RAS holds the water above {k.way.road.name} {high:.1f} ft higher than its own table for that road asks for. Putting the road into the model as a weir across the river and running the floods again")
            p.again("ground")
        except HecError as e:
            if not weirs:
                raise
            say(f"HEC-RAS does not get through with {_listed(list(weirs.values()))} as a weir across the river ({str(e)[:200]}). Going back to a closed bridge there")
            weirs, decks_only, tries[:] = {}, True, ways
            p.again("ground")
        except ras1d_run.Swings as e:
            settles, took = plans[0].one.warmup_hr, {pl.sid: pl.hours for pl in plans}
            if e.rims:
                calm = [(-math.inf, math.inf)] if calm else e.rims  # where another place begins to swing then, all of the valley at once
                say(f"The flow swung between cross sections ({e}). Ground beside the stream begins and stops carrying it there, each time with all of its depth. Letting only the water above the rim of that ground flow "
                    "and running the floods again")
            if e.where:
                swung.append(e.where)
                further.append("HEC-RAS made or lost water between them" if e.water else "the flow of a small flood swung between them")
                say((f"HEC-RAS made or lost water between two cross sections ({e})" if e.water else f"The flow swung between cross sections ({e})")
                    + ". Putting them closer together there and running the floods again")
            else:
                tries[:] = [x for x in ways if not weirs or x[0] == tries[0][0]]  # a shorter interval did not help either
            p.again("ground")
        finally:
            their_model.keep_alone(run, b.scene)
    if swung:
        places = " and ".join(f"{lo / 5280:.1f} to {hi / 5280:.1f}" for lo, hi in swung)
        notes.append(f"The cross sections {places} miles below the dam stand at most {v['xs_closest_ft']:g} ft apart where the bends allow it. Further apart, {' and '.join(dict.fromkeys(further))}.")
    if calm:
        places = "In the whole valley" if math.isinf(calm[0][0]) else " and ".join(f"{max(lo, 0.0) / 5280:.1f} to {hi / 5280:.1f}" for lo, hi in calm) + " miles below the dam"
        notes.append(f"{places} ground beside the stream holds still water until the flood stands over its rim. HEC-RAS then lets it carry flow with all of its depth at once, and the flow jumped up and down there. "
                     "So only the water above the rim flows at such places in this model. The flood can stand a little higher there than it would.")
    if weirs:
        notes.append(f"{_listed(list(weirs.values()))}: this model has a weir across the river there (an inline structure with the road's crest) and no closed bridge. The stream falls steeply under the road, and above a "
                     "bridge HEC-RAS held more water than its own table for the road asks for. The river's own flow gets past the weir by a rating curve.")
    notes += falls.told(b.scene, plans) + their_model.told(b.scene) + road_tables.told(b.scene, b.datum)
    if plans[0].one.warmup_hr > float(v["warmup_hr"]):
        notes.append(f"The river needed more than {v['warmup_hr']:g} hours to settle at its first flows, so it had {plans[0].one.warmup_hr:g}. A pond below the dam does that.")
    if tries[0] != (first := ras1d_run.attempts(v, sheet)[0]):
        notes.append(f"HEC-RAS was not stable with {ras1d_run.words(first)}, so the runs use {ras1d_run.words(tries[0])}.")
    over = {pl.title.lower(): x for pl in plans if (x := ras1d_run.over_the_ends(done[pl.sid], b.scene))}
    if over:
        miles = sorted({round(b.scene.valley[i].s / 5280, 1) for x in over.values() for i in x})
        wide.append(f"The water rises above the ends of cross sections: {', '.join(f'{len(x)} in the run {name!r}' for name, x in over.items())} (river mile {', '.join(f'{m:g}' for m in miles[:8])}"
                    f"{' and others' if len(miles) > 8 else ''}). HEC-RAS holds it there with a wall, so the water in the model is too deep and too narrow. The flood leaves the valley at such places: use 2D for this dam.")
    for pl in plans:
        for name, level, step in done[pl.sid].wrong_tables:
            if step.shut is not None:
                wide.append(f"In the {pl.title.lower()} run HEC-RAS lets hardly any water over {name}, however high the flood stands above it. With the water as high as in this run its table for that road holds {step.shut[0]:,.0f} cfs, also after new "
                            f"runs with other points in it, and by the weir formula the road's crest lets {step.shut[1]:,.0f} cfs over. So the water above that road stands far too high, and the places below it get hardly any of the flood. Do not go by this "
                            "run, neither above that road nor below it. Use 2D for this dam.")
                continue
            if step.ends:
                wide.append(f"In the {pl.title.lower()} run HEC-RAS's table for {name} ends at {step.lo:,.0f} cfs, and {step.hi:,.0f} cfs came to it, also after new runs with other points in that table. Past its end HEC-RAS guesses how high the "
                            "water stands above the road. Do not go by the depths there, or use 2D for this dam.")
                continue
            if step.steady is not None:
                wide.append(f"In the {pl.title.lower()} run HEC-RAS's table for {name} still has FEMA's 100-year flow of {step.lo:,.0f} cfs about {step.over_ft:.1f} ft {'higher' if step.level > step.steady else 'lower'} above it "
                            "than HEC-RAS's steady flow in FEMA's own model, also with its other ways of computing a bridge. A flood of that size can be off by as much there. Look at the depths above it, or use 2D for this dam.")
                continue
            wide.append(f"In the {pl.title.lower()} run HEC-RAS's table for {name} still holds the water above the road at {level:.1f} ft from {step.lo:,.0f} to {step.hi:,.0f} cfs, about {step.over_ft:.1f} ft too "
                        "high, also after new runs with other points in that table. "
                        + (f"This flood brings up to {step.comes:,.0f} cfs there, right below that. HEC-RAS draws straight up to the wrong level before it, and what is held back there keeps the flow from growing past it. " if step.comes is not None and step.comes <= step.lo else "")
                        + (f"The depths behind the road are too large by up to {step.high_ft:.1f} ft. Look at them, or use 2D for this dam." if step.comes is None or step.at_peak(step.comes) else
                           f"This flood grows past that, to {step.comes:,.0f} cfs, so its highest water there is right, but until then it stands too high."))
        for name, high in done[pl.sid].held_up:
            wide.append(f"In the {pl.title.lower()} run HEC-RAS holds the water above {name} about {high:.1f} ft higher than its own table for that road asks for, and it did not get through with the road as a weir across "
                        "the river. The depths behind the road are too large by about as much, and the flood below it can be too small. Look at them, or use 2D for this dam.")
        if left := done[pl.sid].held_falls:
            worst = max(left, key=lambda q: q.high_ft)
            wide.append(f"In the {pl.title.lower()} run HEC-RAS holds the water above {'a steep fall' if len(left) == 1 else f'{len(left)} steep falls'} of the ground too high, about {worst.high_ft:.1f} ft "
                        f"{worst.s / ras1d.FT_PER_MI:.1f} miles below the dam, where the stream falls {worst.drop_ft:.0f} ft"
                        + (", also with the weir there. " if worst.rs in b.scene.falls.get(pl.sid, {}) else ". The flood covers a good part of that fall, so a weir there would be wrong, too. " if worst.covered >= falls.FREE
                           else ". No weir helps there: HEC-RAS breaks off with a low one, or another structure or a side stream is too close. ")
                        + "The depths right above it are too large by about as much. Look at them, or use 2D for this dam.")
    if low := list(dict.fromkeys(ras1d_run.unseen_ponds(done.values(), b.scene))):
        wide.append(f"HEC-RAS {prog.version} does not write how high the water stands right above a road in 1D. Where the stream falls {ras1d.FALLS_FT:g} ft or more under a road, its level there can be feet too low, so that a "
                    f"flooded road looks dry: {_listed(low)}. Go by the level at the next place up the river, or compute it with HEC-RAS 6.6 or newer.")
    if any(r.uncounted for r in done.values()):
        wide.append(f"OpenEAP does not find all of HEC-RAS {prog.version}'s own tables of the river in its result files. So the volume errors here are those of HEC-RAS's account, which can name some percent where no water is lost, and what "
                    "OpenEAP checks with these tables (friction, narrow cross sections, water made between two of them) says less than usual. It knows the files of HEC-RAS 6.2, 6.6 and 7.0.1. Compute these floods with one of them.")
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


def _listed(names: list[str]) -> str:
    return " and ".join([", ".join(names[:-1]), names[-1]] if names[1:] else names)


def _in_order(plans: list[Plan]) -> list[tuple[int, Plan]]:
    """(number, plan), the quickest first."""
    return sorted(enumerate(plans, 1), key=lambda x: x[1].sid != "sunny_day")


def _compute(sheet, plans: list[Plan], b: Built, prj: Path, prog: Program, notes: list[str], run_one: Callable, say, kept: Optional[dict] = None) -> tuple[dict, list[str]]:
    """Every plan, the quickest first. run_one(number, plan) computes one and reads it. Adds to `notes`; returns the results and what to look at. kept: results that still hold."""
    def go(i: int, pl: Plan) -> ras_read.Plan:
        with _named(pl.sid, prj, i):
            return run_one(i, pl)

    wide: list[str] = []
    done: dict[str, ras_read.Plan] = {}
    for k, (i, pl) in enumerate(_in_order(plans), 1):
        if pl.sid == "sdf" and "sdf_no_breach" in done:
            notes += _reach_trigger(pl, done["sdf_no_breach"], b, prj, i, prog)
            hours = next(x.hours for x in plans if x.sid == "sdf_no_breach")
            if pl.hours < hours:  # that run had to be made longer, and this one is the same storm
                _longer(pl, hours, b, prj, i, prog, notes)
        r = (kept or {}).get(pl.sid)
        if r is not None:
            done[pl.sid] = r
            wide += _to_look_at(pl, r)
            continue
        progress.of(say).start(pl.sid, timing.plan_s(b, pl, fresh=k == 1 and pl.one is not None and not kept_tables.have(prj)))
        say(f"Running HEC-RAS {prog.version}, {k} of {len(plans)}: {pl.title.lower()} ({pl.hours:g} hours of flood)")
        r = go(i, pl)
        while not sheet.var("sunny_day_hours" if pl.sid == "sunny_day" else "sdf_hours").changed and goes_on(pl, r):
            _longer(pl, min(2 * pl.hours, LONGEST_HR), b, prj, i, prog, notes)
            progress.of(say).start(pl.sid, timing.plan_s(b, pl))
            say(f"The flood was still moving down the valley when the run ended. Running it again for {pl.hours:g} hours")
            r = go(i, pl)
        if pl.breach is not None and r.breach_hr is None:
            with _named(pl.sid, prj, i):
                raise HecError(f"The dam did not breach in the {pl.title.lower()} run: {_at_dam(r)} reached {r.highest - b.datum:.2f} ft and the breach starts at "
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
    out, n = [], ras_read.still_rising(r, river=_always(pl), few=3 if pl.one is None else 0)
    if n and pl.sid != "sdf_no_breach":
        out.append(f"The {pl.title.lower()} was still rising in {n} {'cross sections' if pl.one else 'cells'} when its run ended, so the highest water there may be missing. "
                   "Make that run longer on the HEC-RAS list.")
    if pl.sid != "sunny_day" and r.outlet_flow.max() < 0.01 * r.dam_flow.max():
        out.append(f"Almost no water left the model at its downstream end in the {pl.title.lower()} run, so the depths near the end are too high or the run "
                   "is too short. Look at the downstream end on the map before using the results.")
    return out


def _together(floods: list[ras_read.Plan]) -> ras_read.Plan:
    """The floods of one mesh as one, with the highest water of any of them in each cell. The flood that stands against the edge need not be the one that covers the most ground: at a dam in California the design flood ran out over
    the spillway into the next valley while the dam stood, and the mesh drawn around that flood alone had no room for the breach."""
    return replace(max(floods, key=lambda r: float(np.nanmax(r.dam_flow))), top=np.fmax.reduce([r.top for r in floods]))


def stood(r: ras_read.Plan, b: Built, had: shapely.Polygon = shapely.Polygon()) -> FirstLook:
    """What a finished run shows whose flood stood against the edge of the mesh, for a wider one. had: see FirstLook."""
    e = ras_read.touches_edge(r, b.scene, inflows=False)
    wet = ras_read.wet_ground(r, b.scene, b.river, own=ras_read.own_floods(r, b.scene))
    return FirstLook(wet, ras_read.taken(b.scene), r.mesh.centers[e], r.top[e], b.scene.cell_ft, bed=r.mesh.low[e], high=Highest.of(r, b), had=had)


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
    """What leaves the model beside the river's own way out, into another valley. In the sea or the lake at the river's end the flood is over."""
    from pyproj import Transformer

    out = []
    for o in (x for x in b.scene.more_out if x.level is None):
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
    short = replace(pl, hours=2 * ras_files.minutes(pl.mapping_interval) / 60)
    kept_runs.away(prj, i)  # its results take the place of a flood that may have cost an hour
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


def volume(pl: Plan) -> float:
    """What flows into the reservoir while the plan runs, ac-ft."""
    dt, q = pl.pool_inflow
    q = np.asarray(q, float)[:int(np.ceil(pl.hours * 60 / dt)) + 1]
    return float(np.trapezoid(q) * dt * 60 / 43560)


def _largest(plans: list[Plan], v: dict, longer: float) -> tuple[int, Plan, float]:
    """(number, plan, interval in seconds) of a quick run of the largest flood, with an interval up to `longer` times the one on the list."""
    i, pl = next(((i, p) for i, p in enumerate(plans, 1) if p.sid == "sdf"), (len(plans), plans[-1]))
    step = float(max([x for x in RS.STEPS if x <= float(v["step_s"]) * max(longer, 1.0)], default=v["step_s"]))
    quick = replace(pl, interval=_interval(step), tables=False)
    if pl.one is None:
        quick = replace(quick, **SELDOM)
    else:
        quick.one = replace(pl.one, warmup_hr=min(pl.one.warmup_hr, LOOK_SETTLES_HR))
    if pl.breach is not None:  # certain to fail, also when the pool comes up a little lower than in HEC-HMS
        quick.breach = replace(pl.breach, trigger_elev=round(pl.breach.trigger_elev - 1.0, 2))
    return i, quick, step


def _until_through(sheet, key: str, step: str, i: int, quick: Plan, b: Built, prj: Path, prog: Program, timeout_s: float, say) -> ras_read.Plan:
    """A quick run, again for twice as long while its flood is still moving when it ends, unless the user has set the length."""
    while True:
        progress.of(say).start(step, timing.plan_s(b, quick, step))
        ras_files.write_plan(b.scene, quick, i, prj, ras_run.version_text(prog), flows=True)
        with _named("look", prj, i):
            r = _flood(prog, prj, i, quick.sid, timeout_s, say)
        if not ras_read.still_rising(r, river=_always(quick)) or sheet.var(key).changed or quick.hours >= LONGEST_HR:
            return r
        lengthen(quick, min(2 * quick.hours, LONGEST_HR))
        say(f"The flood was still moving down the valley when the run ended. Looking again for {quick.hours:g} hours")


def _first_look(sheet, plans: list[Plan], b: Built, v: dict, prj: Path, prog: Program, timeout_s: float, say) -> tuple[FirstLook, float]:
    """(the ground the largest flood covers, how many hours the storm runs need where the list has too few), from a quick run on a wide mesh of large cells."""
    i, quick, _ = _largest(plans, v, b.scene.cell_ft / float(v["cell_ft"]))  # larger cells allow longer steps
    listed = quick.hours
    say(f"A first look at how far the flood spreads ({quick.title.lower()}, cells of {b.scene.cell_ft:g} ft)")
    r = _until_through(sheet, "sdf_hours", "look", i, quick, b, prj, prog, timeout_s, say)
    needs = 0.0 if sheet.var("sdf_hours").changed else min(float(np.ceil(SLOWER * ras_read.through_hr(r, river=_always(quick)))) + 1.0, LONGEST_HR)
    e, own = ras_read.touches_edge(r, b.scene, inflows=False), ras_read.own_floods(r, b.scene)
    low = ras_read.flood_ground(r, b.scene, b.ground, LOOK_LOW_FT, own=own)
    return FirstLook(ras_read.wet_ground(r, b.scene, b.river, own=own), ras_read.taken(b.scene), r.mesh.centers[e], r.top[e], b.scene.cell_ft, low or shapely.Polygon(),
                     high=Highest.of(r, b)), needs if needs > listed else 0.0


def _sunny_look(sheet, plans: list[Plan], b: Built, v: dict, prj: Path, prog: Program, timeout_s: float, say) -> tuple[Optional[tuple], float]:
    """((the ground of the sunny-day flood, the size of the cells of its own mesh, the room beside it, its highest water), how many hours it needs where the list has too few), from a quick run on the
    mesh of the first look. None where it has no mesh of its own."""
    i, pl = next(((i, x) for i, x in enumerate(plans, 1) if x.sid == "sunny_day"), (0, None))
    cell, own = float(v["cell_ft"]), float(v.get("sunny_day_cell_ft") or 0.0)
    if pl is None or own > RS.OWN_MESH * cell:
        return None, 0.0
    quick = replace(pl, interval=_interval(RS.finer_step(float(v["step_s"]), b.scene.cell_ft / cell)), side_inflows={k: (dt, 0.0 * q) for k, (dt, q) in pl.side_inflows.items()}, **SELDOM)
    say(f"A first look at the sunny-day flood, for a finer mesh of its own (cells of {b.scene.cell_ft:g} ft)")
    r = _until_through(sheet, "sunny_day_hours", "sunny_look", i, quick, b, prj, prog, timeout_s, say)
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
    return (under, size, RS.sunny_room(size, wide), Highest.of(r, b)), longer


def _more_room(run, b: Built, i: int, pl: Plan, r: ras_read.Plan, own: tuple, prj: Path, prog: Program, timeout_s: float, say) -> tuple:
    """The sunny-day flood's own mesh again, wider where the water stands against its edge. Returns what it was made from, for the next time."""
    say("The sunny-day flood reaches the edge of its mesh. Making the mesh wider")
    own = wider_own(r, b.sunny, own)
    before = b.ground.z.copy()
    b.sunny = ras_scene.own_mesh(run, b, *own, say)
    pl.side_inflows = _mean_flows(b.sunny.scene, pl.hours)
    version = ras_run.version_text(prog)
    ras_files.put(prj.with_suffix(".g02"), ras_files.geometry(b.sunny.scene, version, b.cover is not None))
    ras_files.write_plan(b.sunny.scene, pl, i, prj, version, flows=True)
    if not np.array_equal(b.ground.z, before, equal_nan=True):
        b.ground.save(prj.parent / "Terrain" / "ground_ft.tif")
        _terrain(prog, prj, say)
    take_away(prj.with_suffix(".g02.hdf"))
    if b.cover is not None:
        _faces_n(b, i, pl, prj, prog, timeout_s, say)
    return own


def wider_own(r: ras_read.Plan, sunny: Built, own: tuple) -> tuple:
    """(ground, size of the cells, room beside it, its highest water) of the sunny-day flood's own mesh, with the ground beside the edge that the water stands against."""
    area, cell, room, high = own
    more = ras_read.backwater(r, sunny.scene, sunny.ground)
    beside = shapely.unary_union(shapely.points(r.mesh.centers[ras_read.touches_edge(r, sunny.scene)]).tolist()).buffer(max(2 * room, 6 * cell))
    return shapely.unary_union([area, beside, *([more] if more is not None else [])]), cell, room, high


def goes_on(pl: Plan, r: ras_read.Plan) -> bool:
    """Whether the flood had not got through yet when the run ended, so that OpenEAP runs it again for longer. The breach in the design flood only in 1D, where that takes minutes: in 2D the first look
    says how long it takes, and the checks ask about the rest. The storm without a failure can take longer than that: at a dam in Iowa it filled the valley behind a closed railroad for 17 hours, the
    breach for 8. In 1D a flood can have two peaks at the lower end: at a dam in South Carolina the side streams' came after 10 hours, and what a closed railroad had held back was still rising
    there after 21."""
    if pl.hours >= LONGEST_HR or (pl.sid == "sdf" and pl.one is None):
        return False
    return bool(ras_read.still_rising(r, river=_always(pl), few=3 if pl.one is None else 0) or (pl.sid != "sunny_day" and pl.one is not None and ras_read.near_its_peak(r)))


def _always(pl: Plan) -> float:
    """The cfs that come into the model all the time, flood or not."""
    return sum(max(float(np.min(q[1:] if len(q) > 1 else q)), 0.0) for _, q in (pl.pool_inflow, *pl.side_inflows.values()))  # the first one is for the hours before the run, while the river settles


def lengthen(pl: Plan, hours: float) -> None:
    """The same plan for more hours, its inflows held at their last value where they end."""
    def hold(x: tuple[int, np.ndarray]) -> tuple[int, np.ndarray]:
        n = int(np.ceil(hours * 60 / x[0])) + 1
        return x[0], np.pad(x[1], (0, max(n - len(x[1]), 0)), mode="edge")

    pl.hours, pl.pool_inflow = hours, hold(pl.pool_inflow)
    pl.side_inflows = {k: hold(q) for k, q in pl.side_inflows.items()}


def _longer(pl: Plan, hours: float, b: Built, prj: Path, number: int, prog: Program, notes: Optional[list[str]] = None) -> None:
    lengthen(pl, hours)
    if notes is not None:
        was = f"{LONGER[pl.sid]} was made "
        notes[:] = [*(n for n in notes if not n.startswith(was)), f"{was}{hours:g} hours long, so that the flood gets through."]
    ras_files.write_plan(b.of(pl.sid).scene, pl, number, prj, ras_run.version_text(prog), flows=True)


def _at_dam(r: ras_read.Plan) -> str:
    return "the pool" if r.at_dam is None else "the water right above the dam"


def _reach_trigger(pl: Plan, intact: ras_read.Plan, b: Built, prj: Path, number: int, prog: Program) -> list[str]:
    """HEC-RAS's own highest pool can fall a little short of HEC-HMS's; the breach must still start there. In 1D HEC-RAS holds the water right above the dam against that level, which stands a little
    lower than the lake: 0.07 ft at Lake Needwood."""
    top = intact.highest
    if pl.breach is None or pl.breach.trigger_elev <= top - 0.02:
        return []
    old, pl.breach.trigger_elev = pl.breach.trigger_elev, round(top - 0.05, 2)
    ras_files.write_plan(b.scene, pl, number, prj, ras_run.version_text(prog))
    return [f"{_at_dam(intact).capitalize()} peaks at {top - b.datum:.2f} ft in HEC-RAS, so the breach starts at {pl.breach.trigger_elev - b.datum:.2f} ft instead of "
            f"{old - b.datum:.2f} ft." + ("" if old - top < 0.5 else " That is well under the HEC-HMS pool: compare the spillway and the inflow in the two "
                                          "models before using the results.")]
