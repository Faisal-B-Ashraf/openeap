"""Mistakes in HEC-HMS models that OpenEAP did not make. HEC's public tutorials and samples are copied, one mistake is put in, HEC-HMS computes the copy, and the checks for models of others look at it.

    python hms_others.py records                 write the tables and the rain that some mistakes need (once)
    python hms_others.py run [part of a name]    compute what is not there yet, one at a time
    python hms_others.py score [-v]              what is noticed, and what is asked at unaltered models
    python hms_others.py words                   what HEC-HMS says where it stops, beside what OpenEAP makes of it

The models: Bald Eagle Creek and Sayers Dam in Pennsylvania (HEC's PMF tutorial, runs PMF_IDFStage and 2004) and Castro Valley in California (HEC-HMS's own sample).
With OPENEAP_HMS_MODELS=models.json, {"name": ["model.hms", "run"]}, the same mistakes go into other models, as far as they fit, and the results into the folder hms_others_<name of the json>.
"""
from __future__ import annotations

import json
import os
import pickle
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Optional

LAB = Path(os.environ.get("OPENEAP_LAB", "/home/user/lab"))
OUT = LAB / "hms_others"
FROM = LAB / "jobs/dss/m"
DAM = FROM / "route_pmf_final/Route_PMF_Final_v412/Route_PMF_Final/Route_PMF/Route_PMF.hms"
MODELS = {"dam": (DAM, "PMF_IDFStage"), "event": (DAM, "2004 calibration event"), "castro": (FROM / "hms_samples/castro/castro.hms", "Current")}
if OTHER := os.environ.get("OPENEAP_HMS_MODELS"):
    MODELS = {k: (Path(f), r) for k, (f, r) in json.loads(Path(OTHER).read_text()).items()}
    OUT = LAB / f"hms_others_{Path(OTHER).stem}"
RECORDS = "openeap_records.dss"

Texts = dict[str, str]
Change = Callable[[Texts, Any], None]
MISTAKES: dict[str, tuple[tuple[str, ...], tuple[str, ...], str, Change]] = {}  # name: (models, findings that name it, what was done, the change)
RAIN_STEP: dict[str, str] = {}  # the E part of each gage's record


def mistake(name: str, models: str, finds: str, says: str) -> Callable[[Change], Change]:
    def keep(f: Change) -> Change:
        MISTAKES[name] = (tuple(models.split()), tuple(finds.split()), says, f)
        return f
    return keep


def put(p: Texts, file: str, head: str, key: str, value: Any) -> None:
    """Set a line of the block that begins with `head` ("Subbasin: Spring Creek"; "Subbasin: *" is every one). `value` is the new text, a function of the old number, or None to take the line out."""
    out, inside, n = [], False, 0
    for ln in p[file].split("\n"):
        s = ln.strip()
        if not ln.startswith(" ") and ":" in ln:
            inside = s == head or head.endswith("*") and s.startswith(head[:-1])
        k, _, was = s.partition(":")
        if inside and k == key and ln.startswith(" "):
            n += 1
            if value is None:
                continue
            new = f"{value(float(was)):.6g}" if callable(value) else str(value)
            ln = f"     {key}: {new}" + ("\r" if ln.endswith("\r") else "")
        out.append(ln)
    p[file] = "\n".join(out)
    if not n:
        raise KeyError(f"{file}: no '{key}' in '{head}'")


def cut(p: Texts, file: str, head: str, first: str, last: str, new: str = "") -> None:
    """Replace a stretch inside one block, from the line that begins with `first` to the one that begins with `last`."""
    a = p[file].index("\n" + head) + 1
    b = p[file].index("\nEnd:", a)
    block = re.sub(rf"(?ms)^     {re.escape(first)}.*?^     {re.escape(last)}[^\n]*\n", new, p[file][a:b], count=1)
    if block == p[file][a:b]:
        raise KeyError(f"{file}: no '{first}' in '{head}'")
    p[file] = p[file][:a] + block + p[file][b:]


def biggest(m: Any) -> str:
    dam = next((e.name for e in m.of("Reservoir")), "")
    return max((e for e in m.of("Subbasin") if not dam or e in m.above(dam)), key=lambda e: e.num("Area")).name


def times(k: float) -> Callable[[float], float]:
    return lambda x: x * k


# ------------------------------------------------------------------ the rain and the window
def _key(text: str, gage: str, *names_: str) -> str:
    a = text.index(f"\nGage: {gage}")
    block = text[a:text.index("\nEnd:", a)]
    return next(n for n in names_ if re.search(rf"(?m)^\s+{n}:", block))


def _rain(p: Texts, m: Any, how: str, only: str = "") -> None:
    """The gages of one or of all watersheds read their rain from the lab's records."""
    for g in {g for e, gs in m.rain_gages.items() if only in ("", e) for g in gs if g in m.gages}:
        put(p, "gage", f"Gage: {g}", _key(p["gage"], g, "Filename", "DSS File Name"), RECORDS)
        put(p, "gage", f"Gage: {g}", _key(p["gage"], g, "Pathname", "DSS Pathname"), f"//{g} {how}/PRECIP-INC//{RAIN_STEP[g]}/LAB/")


@mistake("rain_mm", "dam castro", "hms_too_much_rain hms_peak_odd hms_table_top hms_reach_top", "the rain's millimeters are taken for inches")
def _(p, m):
    _rain(p, m, "mm")
    if "Total Precipitation:" in p["met"]:
        put(p, "met", "Gage: *", "Total Precipitation", times(25.4))


@mistake("rain_tenth", "dam", "hms_little_rain hms_no_flood", "the rain is ten times too small")
def _(p, m):
    _rain(p, m, "tenth")


@mistake("rain_running", "dam castro", "hms_too_much_rain hms_peak_odd hms_rain_running", "the running total of the rain is taken for the rain of each interval")
def _(p, m):
    _rain(p, m, "running")


@mistake("rain_none", "dam castro", "hms_dry", "one watershed gets a rain gage that holds no rain")
def _(p, m):
    _rain(p, m, "zero", biggest(m))


def _window(p: Texts, m: Any, begin: Optional[float] = None, end: Optional[float] = None) -> None:
    from datetime import timedelta
    for word, h in (("Start", begin), ("End", end)):
        if h is not None:
            t = m.begin + timedelta(minutes=round(h * 60 / m.dt_min) * m.dt_min)
            put(p, "control", "Control: *", f"{word} Date", f"{t.day} {t:%B} {t.year}")
            put(p, "control", "Control: *", f"{word} Time", f"{t:%H:%M}")


@mistake("window_short", "dam castro", "hms_run_short hms_storm_cut hms_window", "the run ends at the peak of the flood")
def _(p, m):
    _window(p, m, end=m.sound["peak_hr"])


@mistake("window_late", "dam castro", "hms_storm_cut hms_little_rain hms_no_flood", "the run begins in the middle of the storm")
def _(p, m):
    _window(p, m, begin=m.sound["half_rain_hr"])


@mistake("step_long", "dam event castro", "hms_step_rough hms_window", "the time interval is far longer than the watersheds allow")
def _(p, m):
    put(p, "control", "Control: *", "Time Interval", "60" if m.dt_min <= 5 else "360")


# ------------------------------------------------------------------ the watersheds
@mistake("area_acres", "dam castro", "hms_peak_odd hms_area hms_lag_odd hms_table_top hms_reach_top hms_area_drawn", "one watershed's area is typed in acres")
def _(p, m):
    put(p, "basin", f"Subbasin: {biggest(m)}", "Area", times(640))


@mistake("area_all_acres", "castro", "hms_peak_odd hms_area hms_lag_odd hms_table_top hms_reach_top hms_area_drawn", "all areas are typed in acres")
def _(p, m):
    put(p, "basin", "Subbasin: *", "Area", times(640))


@mistake("area_digit", "dam", "hms_area hms_area_drawn", "one watershed's area lost its last digit")
def _(p, m):
    put(p, "basin", f"Subbasin: {biggest(m)}", "Area", times(0.1))


@mistake("loss_mm", "dam event", "hms_loss_rate_odd hms_little_runoff", "the constant loss rates are typed in mm/hr")
def _(p, m):
    put(p, "basin", "Subbasin: *", "Constant Loss Rate", times(25.4))


@mistake("loss_point", "dam event", "hms_loss_rate_odd hms_little_runoff hms_dry", "one watershed's constant loss rate has its decimal point in the wrong place")
def _(p, m):
    put(p, "basin", f"Subbasin: {biggest(m)}", "Constant Loss Rate", times(100))


@mistake("loss_first_mm", "dam event", "hms_little_runoff hms_dry hms_loss_rate_odd hms_invalid", "the initial losses are typed in mm")
def _(p, m):
    put(p, "basin", "Subbasin: *", "Initial Loss", times(25.4))


@mistake("loss_none", "dam event", "hms_no_losses", "no loss method is chosen")
def _(p, m):
    for e in m.of("Subbasin"):
        cut(p, "basin", f"Subbasin: {e.name}", "LossRate:", "Constant Loss Rate:", "     LossRate: None\n     Percent Impervious Area: 0\n")


@mistake("loss_paved", "dam castro", "hms_no_losses", "all of the ground is entered as impervious")
def _(p, m):
    put(p, "basin", "Subbasin: *", "Percent Impervious Area", "100")


@mistake("tc_minutes", "dam event", "hms_lag_odd hms_peaking_odd", "one time of concentration is typed in minutes")
def _(p, m):
    put(p, "basin", f"Subbasin: {biggest(m)}", "Time of Concentration", times(60))


@mistake("tc_small", "dam event", "hms_lag_odd hms_step_rough hms_peaking_odd", "one watershed's Clark numbers are typed in days")
def _(p, m):
    put(p, "basin", f"Subbasin: {biggest(m)}", "Time of Concentration", times(1 / 24))
    put(p, "basin", f"Subbasin: {biggest(m)}", "Storage Coefficient", times(1 / 24))


@mistake("r_small", "dam event", "hms_peaking_odd hms_step_rough", "one storage coefficient has its decimal point in the wrong place")
def _(p, m):
    put(p, "basin", f"Subbasin: {biggest(m)}", "Storage Coefficient", times(0.01))


@mistake("r_minutes", "dam event", "hms_peaking_odd hms_lag_odd hms_invalid", "the storage coefficients are typed in minutes")
def _(p, m):
    put(p, "basin", "Subbasin: *", "Storage Coefficient", times(60))


@mistake("tp_minutes", "castro", "hms_lag_odd", "the Snyder lags are typed in minutes")
def _(p, m):
    put(p, "basin", "Subbasin: *", "Snyder Tp", times(60))


@mistake("cp_640", "castro", "hms_peaking_odd hms_invalid", "640 Cp, as some tables give it, is typed for Cp")
def _(p, m):
    put(p, "basin", "Subbasin: *", "Snyder Cp", times(640))


@mistake("base_big", "dam event", "hms_base_flow", "the first base flow is typed for the whole watershed and not for a square mile")
def _(p, m):
    for e in m.of("Subbasin"):
        put(p, "basin", f"Subbasin: {e.name}", "Initial Flow/Area Ratio", times(e.num("Area")))


@mistake("loose_watershed", "dam event castro", "hms_loose_end", "the largest watershed is not joined to anything")
def _(p, m):
    put(p, "basin", f"Subbasin: {biggest(m)}", "Downstream", None)


# ------------------------------------------------------------------ the reaches
def _reaches(m: Any) -> list[str]:
    return [e.name for e in m.of("Reach") if e.block.get("Route") == "Muskingum"]


def _table(p: Texts, elements: list, key: str, how: str) -> None:
    for name in {e.block.get(key) for e in elements} - {""}:
        kind = re.search(r"/([^/]*)///TABLE/", p["pdata"][p["pdata"].index(f"\nTable: {name}"):])[1]
        put(p, "pdata", f"Table: {name}", "Use External DSS File", "YES")
        put(p, "pdata", f"Table: {name}", "DSS File", RECORDS)
        put(p, "pdata", f"Table: {name}", "Pathname", f"//{name} {how}/{kind}///TABLE/")


@mistake("loose_reach", "dam event castro", "hms_loose_end", "a reach ends nowhere")
def _(p, m):
    put(p, "basin", f"Reach: {_reaches(m)[0]}", "Downstream", None)


@mistake("k_minutes", "dam event castro", "hms_reach_odd hms_invalid hms_reach_swallows", "Muskingum's K is typed in minutes")
def _(p, m):
    for r in _reaches(m):
        put(p, "basin", f"Reach: {r}", "Muskingum K", times(60))


@mistake("k_point", "dam event", "hms_reach_odd", "one K has its decimal point in the wrong place")
def _(p, m):
    put(p, "basin", f"Reach: {_reaches(m)[0]}", "Muskingum K", times(10))


@mistake("steps_one", "dam event", "hms_reach_odd", "every reach has a single subreach")
def _(p, m):
    for r in _reaches(m):
        put(p, "basin", f"Reach: {r}", "Muskingum Steps", "1")


@mistake("steps_many", "dam event castro", "hms_reach_odd", "every reach has a hundred subreaches")
def _(p, m):
    for r in _reaches(m):
        put(p, "basin", f"Reach: {r}", "Muskingum Steps", "100")


@mistake("puls_short", "castro", "hms_reach_table hms_reach_top", "the table of a reach ends below the flood")
def _(p, m):
    _table(p, m.of("Reach"), "Storage Outflow Table Name", "short")


@mistake("puls_cubic", "castro", "hms_reach_odd hms_reach_table hms_reach_swallows", "the table of a reach has cubic feet for acre-feet")
def _(p, m):
    _table(p, m.of("Reach"), "Storage Outflow Table Name", "cubic")


# ------------------------------------------------------------------ the dam
@mistake("weir_metric", "dam", "hms_weir_coef", "the coefficient of the dam's top is the metric one")
def _(p, m):
    put(p, "basin", "Reservoir: Sayers Dam", "Overflow Coefficient", "1.45")


@mistake("weir_point", "dam", "hms_weir_coef", "the coefficient of the dam's top has its decimal point in the wrong place")
def _(p, m):
    put(p, "basin", "Reservoir: Sayers Dam", "Overflow Coefficient", "26")


@mistake("spill_over_top", "dam", "hms_spill_over_top hms_overtopped hms_spill_off_table", "the spillway's crest is above the top of the dam")
def _(p, m):
    put(p, "basin", "Reservoir: Sayers Dam", "Spillway Crest Elevation", "687")


@mistake("spill_meters", "dam", "hms_start_high hms_spillway_level hms_spill_off_table", "the spillway's crest is typed in meters")
def _(p, m):
    put(p, "basin", "Reservoir: Sayers Dam", "Spillway Crest Elevation", f"{657 * 0.3048:.2f}")


@mistake("spill_short", "dam", "hms_overtopped hms_table_top", "the spillway is a tenth as long")
def _(p, m):
    put(p, "basin", "Reservoir: Sayers Dam", "Spillway Crest Length", "60")


@mistake("spill_none", "dam", "hms_overtopped hms_table_top", "the spillway is missing")
def _(p, m):
    cut(p, "basin", "Reservoir: Sayers Dam", "Spillway:", "End Spillway:")


@mistake("no_way_out", "dam", "hms_no_way_out hms_no_top hms_table_end hms_no_outlet", "the spillway and the top of the dam are missing")
def _(p, m):
    cut(p, "basin", "Reservoir: Sayers Dam", "Spillway:", "End Spillway:")
    cut(p, "basin", "Reservoir: Sayers Dam", "Dam Top:", "End Dam Top:")


@mistake("start_high", "dam", "hms_start_high", "the run begins with a reservoir that already spills")
def _(p, m):
    put(p, "basin", "Reservoir: Sayers Dam", "Initial Elevation", "672")


@mistake("start_meters", "dam", "hms_start_low hms_table_end hms_table_bottom", "the first level is typed in meters")
def _(p, m):
    put(p, "basin", "Reservoir: Sayers Dam", "Initial Elevation", f"{658.1 * 0.3048:.2f}")


@mistake("store_short", "dam", "hms_table_end hms_table_top hms_spill_off_table hms_tables_apart", "the storage table ends below the flood")
def _(p, m):
    _table(p, m.of("Reservoir"), "Elevation-Storage Table", "short")


@mistake("store_cubic", "dam", "hms_table_storage hms_storage_odd hms_start_top hms_tables_apart", "the storage is in cubic feet, and HEC-HMS takes it for acre-feet")
def _(p, m):
    _table(p, m.of("Reservoir"), "Elevation-Storage Table", "cubic")


@mistake("store_thousand", "dam", "hms_table_storage hms_storage_odd hms_tables_apart hms_start_top", "the storage is in thousands of acre-feet, and HEC-HMS takes it for acre-feet")
def _(p, m):
    _table(p, m.of("Reservoir"), "Elevation-Storage Table", "thousand")


# ------------------------------------------------------------------ mistakes at which HEC-HMS stops, to learn its words
def _first(m: Any, kind: str, key: str) -> str:
    return next(e.name for e in m.of(kind) if e.block.get(key))


def _line(kind: str, key: str, value: Any) -> Change:
    """One line of the first element that has it."""
    return lambda p, m: put(p, "basin", f"{kind}: {_first(m, kind, key)}", key, value)


def _storm(value: Optional[str]) -> Change:
    return lambda p, m: put(p, "met", f"Subbasin: {biggest(m)}", "Gage", value)


def _no_storm(p: Texts, m: Any) -> None:
    """The watershed was added after the storm was set up."""
    a = p["met"].index(f"\nSubbasin: {biggest(m)}")
    p["met"] = p["met"][:a] + p["met"][p["met"].index("\nEnd:", a) + 5:]


def _circle(p: Texts, m: Any) -> None:
    e = next(e for e in m.of("Reach") if e.down)
    put(p, "basin", f"{m.elements[e.down].kind}: {e.down}", "Downstream", e.name)


LOUD: dict[str, tuple[str, str, Change]] = {  # name: (models, findings that name it, the change)
    "area_empty": ("castro dam", "hms_area_invalid", _line("Subbasin", "Area", None)),
    "area_zero": ("castro", "hms_area_invalid", _line("Subbasin", "Area", "0")),
    "down_unknown": ("castro", "hms_loose_end hms_link", _line("Subbasin", "Downstream", "Nowhere")),
    "down_circle": ("castro dam", "hms_loop", _circle),
    "loss_empty": ("castro dam", "hms_not_set", _line("Subbasin", "Constant Loss Rate", None)),
    "loss_minus": ("castro", "hms_invalid", _line("Subbasin", "Constant Loss Rate", "-0.1")),
    "loss_first_empty": ("castro", "hms_not_set", _line("Subbasin", "Initial Loss", None)),
    "loss_method_none": ("dam", "hms_no_losses hms_unknown_word", _line("Subbasin", "LossRate", "None")),
    "paved_120": ("castro", "hms_impervious_invalid", _line("Subbasin", "Percent Impervious Area", "120")),
    "tp_empty": ("castro", "hms_not_set", _line("Subbasin", "Snyder Tp", None)),
    "tp_zero": ("castro", "hms_invalid", _line("Subbasin", "Snyder Tp", "0")),
    "cp_empty": ("castro", "hms_not_set", _line("Subbasin", "Snyder Cp", None)),
    "cp_two": ("castro", "hms_invalid", _line("Subbasin", "Snyder Cp", "2")),
    "tc_empty": ("dam", "hms_not_set", _line("Subbasin", "Time of Concentration", None)),
    "tc_zero": ("dam", "hms_invalid", _line("Subbasin", "Time of Concentration", "0")),
    "r_empty": ("dam", "hms_not_set", _line("Subbasin", "Storage Coefficient", None)),
    "r_zero": ("dam", "hms_invalid", _line("Subbasin", "Storage Coefficient", "0")),
    "base_factor_empty": ("dam", "hms_not_set", _line("Subbasin", "Recession Factor", None)),
    "base_factor_two": ("dam", "hms_invalid", _line("Subbasin", "Recession Factor", "2")),
    "base_start_empty": ("dam", "hms_not_set", _line("Subbasin", "Initial Flow/Area Ratio", None)),
    "base_ratio_empty": ("dam", "hms_not_set", _line("Subbasin", "Threshold Flow to Peak Ratio", None)),
    "k_empty": ("castro", "hms_not_set", _line("Reach", "Muskingum K", None)),
    "k_zero": ("castro", "hms_invalid", _line("Reach", "Muskingum K", "0")),
    "x_empty": ("castro", "hms_not_set", _line("Reach", "Muskingum x", None)),
    "x_big": ("castro", "hms_invalid", _line("Reach", "Muskingum x", "0.7")),
    "steps_empty": ("castro", "hms_not_set", _line("Reach", "Muskingum Steps", None)),
    "steps_zero": ("castro", "hms_invalid", _line("Reach", "Muskingum Steps", "0")),
    "steps_1000": ("castro", "hms_invalid", _line("Reach", "Muskingum Steps", "1000")),
    "puls_empty": ("castro", "hms_table_gone", _line("Reach", "Storage Outflow Table Name", None)),
    "puls_unknown": ("castro", "hms_table_gone", _line("Reach", "Storage Outflow Table Name", "Table 9")),
    "pool_table_empty": ("dam", "hms_table_gone", _line("Reservoir", "Elevation-Storage Table", None)),
    "pool_table_unknown": ("dam", "hms_table_gone", _line("Reservoir", "Elevation-Storage Table", "Old table")),
    "pool_table_flat": ("dam", "hms_table_falls", lambda p, m: _table(p, m.of("Reservoir"), "Elevation-Storage Table", "flat")),
    "pool_start_empty": ("dam", "hms_no_start", _line("Reservoir", "Initial Elevation", None)),
    "pool_start_high": ("dam", "hms_start_top", _line("Reservoir", "Initial Elevation", "900")),
    "spill_length_empty": ("dam", "hms_not_set", _line("Reservoir", "Spillway Crest Length", None)),
    "spill_crest_empty": ("dam", "hms_not_set", _line("Reservoir", "Spillway Crest Elevation", None)),
    "spill_head_empty": ("dam", "hms_not_set", _line("Reservoir", "Spillway Design Head", None)),
    "top_length_empty": ("dam", "hms_not_set", _line("Reservoir", "Top Length", None)),
    "top_level_empty": ("dam", "hms_not_set", _line("Reservoir", "Top Elevation", None)),
    "top_coef_empty": ("dam", "hms_not_set", _line("Reservoir", "Overflow Coefficient", None)),
    "top_coef_zero": ("dam", "hms_weir_coef", _line("Reservoir", "Overflow Coefficient", "0")),
    "gage_empty": ("dam castro", "hms_no_rain", _storm(None)),
    "gage_unknown": ("dam castro", "hms_no_rain", _storm("Old gage")),
    "storm_without_it": ("dam castro", "hms_no_rain", _no_storm),
    "gage_file_gone": ("dam", "hms_no_rain hms_dry", lambda p, m: put(p, "gage", "Gage: PMP *", _key(p["gage"], "PMP Spring Creek", "Filename", "DSS File Name"), "moved.dss")),
    "gage_record_gone": ("dam", "hms_no_rain hms_dry", lambda p, m: put(p, "gage", "Gage: PMP *", _key(p["gage"], "PMP Spring Creek", "Pathname", "DSS Pathname"), "//OLD/PRECIP-INC//15MIN/OLD/")),
    "window_beside": ("dam castro", "hms_dry hms_rain_gaps hms_no_flood", lambda p, m: _window(p, m, begin=24 * 400, end=24 * 407)),
    "window_backwards": ("dam", "hms_window", lambda p, m: _window(p, m, end=-24.0)),
    "window_empty": ("castro", "hms_window", lambda p, m: _window(p, m, end=0.0)),
    "step_7": ("dam", "hms_window", lambda p, m: put(p, "control", "Control: *", "Time Interval", "7")),
    "step_empty": ("dam", "hms_window", lambda p, m: put(p, "control", "Control: *", "Time Interval", "0")),
}


# ------------------------------------------------------------------ unaltered models that another careful engineer could have made
def careful(p: Texts, m: Any, rng: random.Random) -> list[str]:
    """Every number moved by as much as two engineers may differ, inside HEC's own rules for the time step and the subreaches."""
    moved = lambda k: 2 ** rng.uniform(-k, k)  # noqa: E731
    quick = min(next(x for x in (e.num("Time of Concentration"), e.num("Snyder Tp") * 1.4, e.num("Lag") / 60 / 0.6) if x > 0) for e in m.of("Subbasin"))
    for e in m.of("Subbasin"):
        for key, k in (("Time of Concentration", 0.5), ("Storage Coefficient", 0.5), ("Constant Loss Rate", 0.8), ("Initial Loss", 0.8), ("Initial Flow/Area Ratio", 0.8), ("Snyder Tp", 0.5), ("Lag", 0.5)):
            if e.num(key) > 0:
                put(p, "basin", f"Subbasin: {e.name}", key, times(moved(k)))
        if e.num("Snyder Cp") > 0:
            put(p, "basin", f"Subbasin: {e.name}", "Snyder Cp", f"{rng.uniform(0.42, 0.78):.2f}")
    dt = rng.choice([x for x in (1, 2, 3, 5, 10, 15, 20, 30, 60) if quick * 60 / 40 <= x <= quick * 60 * 0.75 / 7] or [m.dt_min])
    put(p, "control", "Control: *", "Time Interval", str(dt))
    for name in _reaches(m):
        K = m.elements[name].num("Muskingum K") * moved(0.5)
        put(p, "basin", f"Reach: {name}", "Muskingum K", f"{K:.3f}")
        put(p, "basin", f"Reach: {name}", "Muskingum x", f"{rng.uniform(0.1, 0.35):.2f}")
        put(p, "basin", f"Reach: {name}", "Muskingum Steps", str(max(1, round(K * 60 / dt))))
    for e in m.of("Reservoir"):
        if e.block.get("Overflow Coefficient"):
            put(p, "basin", f"Reservoir: {e.name}", "Overflow Coefficient", f"{rng.uniform(2.6, 3.1):.2f}")
            put(p, "basin", f"Reservoir: {e.name}", "Spillway Crest Length", times(moved(0.2)))
            put(p, "basin", f"Reservoir: {e.name}", "Initial Elevation", f"{rng.uniform(630, 658):.1f}")
    return [f"{dt} min"]


# ------------------------------------------------------------------ the runs
def texts(m: Any, r: Any) -> tuple[Texts, dict[str, Path]]:
    """The project's files by kind. The run's own basin, storm and window."""
    from openeap.hec import hms_read as R
    here = m.file.parent
    find = lambda end, head: next(f for f in sorted(here.glob(f"*{end}")) if re.search(rf"(?m)^{re.escape(head)}\s*$", R.read_text(f)))  # noqa: E731
    files = {"basin": find(".basin", f"Basin: {r.get('Basin')}"), "control": find(".control", f"Control: {r.get('Control')}"), "met": find(".met", f"Meteorology: {r.get('Precip')}"),
             **{k: next(iter(here.glob(f"*.{k}")), here / f"none.{k}") for k in ("gage", "pdata")}}
    return {k: f.read_bytes().decode("latin-1") if f.exists() else "" for k, f in files.items()}, files


def names(part: str = "") -> list[str]:
    out = [f"{m}.sound" for m in MODELS] + [f"{m}.{x}" for x, (ms, *_) in MISTAKES.items() for m in (MODELS if OTHER else ms)]
    out += [f"{m}.careful{i}" for m, n in (((m, 6) for m in MODELS) if OTHER else (("dam", 12), ("event", 5), ("castro", 8))) for i in range(n)]
    out += [f"{m}.loud.{x}" for x, (ms, *_) in LOUD.items() for m in (MODELS if OTHER else ms.split())]
    return [n for n in out if part in n]


def one(name: str) -> dict:
    """Make the copy, let HEC-HMS compute it, keep the results."""
    from openeap.hec import hms_read as R
    from openeap.hec.hms_model import HecError

    model, case = name.split(".", 1)
    file, run_ = MODELS[model]
    m = R.read(file, run_)
    RAIN_STEP.update(json.loads((OUT / "steps.json").read_text()))
    sound = OUT / "ran" / f"{model}.sound.pkl"
    m.sound = pickle.loads(sound.read_bytes())["about"] if sound.exists() else {}
    p, files = texts(m, next(b for b in R.blocks(R.read_text(next(file.parent.glob("*.run")))) if b.name == m.run))
    was, did = dict(p), []
    if case.startswith("careful"):
        did = careful(p, m, random.Random(name))
    elif case.startswith("loud."):
        LOUD[case[5:]][2](p, m)
    elif case != "sound":
        MISTAKES[case][3](p, m)
    work = OUT / "work" / name
    shutil.rmtree(work, ignore_errors=True)
    try:
        there = R.copy(m, work)
        for k, f in files.items():
            if p[k] != was[k]:
                (work / f.name).write_bytes(p[k].encode("latin-1"))
        if RECORDS in p["gage"] + p["pdata"]:
            shutil.copy2(OUT / RECORDS, work / RECORDS)
        try:
            r = R.compute(R.read(there, run_))
            return {"ran": r, "did": did, "about": about(r)}
        except (HecError, ValueError) as e:
            return {"ran": None, "stopped": getattr(e, "ran", None), "did": did, "error": str(e)}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def about(r: Any) -> dict[str, Any]:
    """What a mistake moves: the largest flows, and where the storm and the flood stand in time."""
    import numpy as np
    m = r.model
    dam = next((e.name for e in m.of("Reservoir")), "")
    ends = [e.name for e in m.elements.values() if e.kind != "Subbasin" and r.get(e.name, "FLOW") is not None] or [e.name for e in m.of("Subbasin")]
    last = dam or max(ends, key=lambda n: np.nanmax(r.get(n, "FLOW")))
    into = r.get(last, "FLOW-COMBINE") if r.get(last, "FLOW-COMBINE") is not None else r.get(last, "FLOW")
    out = {"in_cfs": float(np.nanmax(into)), "out_cfs": float(np.nanmax(r.get(last, "FLOW"))), "peak_hr": float(r.t[int(np.nanargmax(into))]), "place": last}
    if dam and r.get(dam, "ELEVATION") is not None:
        out["pool_ft"] = float(np.nanmax(r.get(dam, "ELEVATION")))
    big = biggest(m)
    kept_, off = r.get(big, "PRECIP-LOSS"), r.get(big, "PRECIP-EXCESS")
    if kept_ is not None and off is not None:
        fall = np.nancumsum(np.nan_to_num(kept_) + np.nan_to_num(off))
        out["half_rain_hr"] = float(r.t[int(np.searchsorted(fall, fall[-1] / 2))])
    return out


def run(part: str = "") -> None:
    import time
    (OUT / "ran").mkdir(parents=True, exist_ok=True)
    for name in names(part):
        f = OUT / "ran" / f"{name}.pkl"
        if f.exists():
            continue
        t = time.time()
        try:
            got = one(name)
        except (IndexError, KeyError, StopIteration, ValueError) as e:  # the model has nothing that this mistake could change
            print(f"{name:26s} NOT MADE: {type(e).__name__}: {e}", flush=True)
            continue
        f.write_bytes(pickle.dumps(got))
        print(f"{name:26s} {time.time() - t:4.0f} s  {'computed' if got['ran'] else 'STOPPED: ' + got['error'][:150]}", flush=True)


# ------------------------------------------------------------------ the records that a few mistakes need
RECORDS_SCRIPT = '''
import json
from hec.heclib.dss import HecDss
from hec.io import PairedDataContainer
spec = json.load(open(SPEC_FILE))
steps = {}
to = HecDss.open(spec["to"])
for g in spec["gages"]:
    dss = HecDss.open(g["file"])
    a = g["path"].split("/")
    t = dss.get("/".join(a[:4] + [""] + a[5:]), True)
    steps[g["name"]] = a[5]
    was = list(t.values)
    for how in ("mm", "tenth", "running", "zero"):
        total, new = 0.0, []
        for x in was:
            x = max(x, 0.0)
            total += x
            new.append({"mm": x * 25.4, "tenth": x * 0.1, "running": total, "zero": 0.0}[how])
        t.values = new
        t.fullName = "//%s %s/PRECIP-INC//%s/LAB/" % (g["name"], how, a[5])
        t.watershed, t.location, t.parameter, t.version = "", g["name"] + " " + how, "PRECIP-INC", "LAB"
        to.put(t)
    dss.done()
for g in spec["tables"]:
    dss = HecDss.open(g["file"])
    p = dss.get(g["path"])
    a = g["path"].split("/")
    x, y = list(p.xOrdinates), list(p.yOrdinates[0])
    reach = "STORAGE-FLOW" in a[3].upper()
    n = max(3, len(x) // 3) if reach else max(3, len([v for v in x if v < 668.0]))
    for how, k in (("short", 1.0), ("cubic", 43560.0), ("thousand", 0.001), ("flat", 1.0)):
        q = PairedDataContainer()
        X = [v * k for v in x] if reach else x
        Y = y if reach else [v * k for v in y]
        if how == "short":
            X, Y = X[:n], Y[:n]
        if how == "flat":
            Y = Y[:-1] + [Y[-2]]
        q.numberCurves, q.numberOrdinates = 1, len(X)
        q.xOrdinates, q.yOrdinates = X, [Y]
        q.xunits, q.yunits, q.xtype, q.ytype, q.xparameter, q.yparameter = p.xunits, p.yunits, p.xtype, p.ytype, p.xparameter, p.yparameter
        q.fullName = "//%s %s/%s///TABLE/" % (g["name"], how, a[3])
        q.location = g["name"] + " " + how
        to.put(q)
    dss.done()
to.done()
json.dump(steps, open(spec["steps"], "w"))
'''


def records() -> None:
    from openeap.hec import hms_model
    from openeap.hec import hms_read as R
    from openeap.hec.programs import find_hms

    OUT.mkdir(parents=True, exist_ok=True)
    spec: dict[str, Any] = {"to": str(OUT / RECORDS), "steps": str(OUT / "steps.json"), "gages": [], "tables": []}
    for file, run_ in MODELS.values():
        m = R.read(file, run_)
        for g in sorted({g for gs in m.rain_gages.values() for g in gs if g in m.gages}):
            f, path = R._record(m.gages[g])
            spec["gages"].append({"name": g, "file": str(file.parent / f), "path": path})
        for n in sorted({e.block.get(k) for e in m.elements.values() for k in ("Elevation-Storage Table", "Storage Outflow Table Name")} - {""}):
            f, path = R._record(m.tables[n])
            spec["tables"].append({"name": n, "file": str(file.parent / f), "path": path})
    (OUT / "spec.json").write_text(json.dumps(spec))
    (OUT / "records.py").write_text(f"SPEC_FILE = {json.dumps(str(OUT / 'spec.json'))}\n{RECORDS_SCRIPT}")
    cmd, env = hms_model.command(find_hms(), OUT / "records.py")
    env.pop("LD_LIBRARY_PATH", None)
    q = subprocess.run(cmd, env=env, cwd=OUT, capture_output=True, text=True, errors="replace", timeout=300)
    print((q.stdout + q.stderr)[-1500:])


# ------------------------------------------------------------------ the count
def kept(name: str) -> dict:
    got = pickle.loads((OUT / "ran" / f"{name}.pkl").read_bytes())
    for r in (got["ran"], got.get("stopped")):
        if r is not None:
            r.__dict__.setdefault("shapes", {})
    return got


def score(loud: bool = False) -> None:
    """What the checks say, without knowing anything about the dam, as for somebody who has no project in OpenEAP."""
    from openeap.expert import basin, others
    from openeap.expert.finding import in_order

    keep = lambda name: OUT / "ran" / f"{name}.pkl"  # noqa: E731
    look = lambda r: [x for x in in_order(basin.look(r)) if x.severity != "note"]  # noqa: E731
    first = {m: kept(f"{m}.sound") for m in MODELS if keep(f"{m}.sound").exists()}
    sound, always = {m: x["about"] for m, x in first.items()}, {m: {f.id for f in look(x["ran"])} for m, x in first.items()}  # Castro as HEC has it is asked about twice, and rightly
    n = {"wrong": 0, "noticed": 0, "right": 0, "stopped": 0, "explained": 0, "little": 0, "sound": 0, "asked": 0}
    for name in names():
        if not keep(name).exists():
            continue
        got, (model, case) = kept(name), name.split(".", 1)
        if got["ran"] is None:
            n["stopped"] += 1
            ids = [x.id for x in others.why(got["stopped"], got["error"]) if x.severity != "note"] if got.get("stopped") else ["said by the reader"]  # which names the empty field itself
            right = ["said by the reader", *(LOUD[case[5:]][1].split() if case.startswith("loud.") else MISTAKES[case][1])]
            n["explained"] += ids[0] in right
            print(f"{name:26s} HEC-HMS stops: {'explained' if ids[0] in right else 'NAMED OTHERWISE':16s} {re.sub('.*It says: ', '', got['error'])[:80]:80s} {' '.join(ids)}")
            continue
        found = [x for x in look(got["ran"]) if x.id not in always[model] or case == "sound"]
        a, b, ids = got["about"], sound[model], [x.id for x in found]
        moved = max((a[k] / b[k] - 1 for k in ("in_cfs", "out_cfs")), key=abs)
        if case == "sound" or case.startswith("careful"):
            n["sound"] += 1
            n["asked"] += bool(ids)
            verdict = "ASKS AT A SOUND MODEL" if ids else "quiet"
        elif case.startswith("loud."):
            verdict = "HEC-HMS goes on, " + ("asked about" if ids else "NOT NOTICED" if abs(moved) > 0.08 else "changes little")
        elif abs(moved) < 0.08 and not ids:
            n["little"] += 1
            verdict = "changes little"
        else:
            n["wrong"] += 1
            n["noticed"] += bool(ids)
            hit = bool(ids) and ids[0] in MISTAKES[case][1]
            n["right"] += hit
            verdict = ("right" if hit else "named otherwise") if ids else "NOT NOTICED"
        print(f"{name:26s} {a['in_cfs']:9,.0f} in {a['out_cfs']:9,.0f} out {a.get('pool_ft', 0):6.1f} ft {moved:+7.0%}  {verdict:22s} {' '.join(ids)}")
        if loud:
            for x in found:
                print(f"      {x.confidence:.2f} {x.says[:260]}")
    print(n)


def words() -> None:
    from openeap.expert import messages

    for name in names():
        f = OUT / "ran" / f"{name}.pkl"
        got = kept(name) if f.exists() else {"ran": True}
        if got["ran"] is None:
            said = got["stopped"].said if got.get("stopped") else got["error"]
            print(f"{name:32s} {' '.join(x.id for x in messages.explain(said, 'hms'))[:60]:60s} {said[:330]!r}")


if __name__ == "__main__":
    what, *more = sys.argv[1:] or ["score"]
    {"words": words, "records": records, "run": lambda: run(*more), "score": lambda: score("-v" in more)}[what]()
