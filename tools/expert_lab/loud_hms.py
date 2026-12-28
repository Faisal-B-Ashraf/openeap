"""Break a sound HEC-HMS model in many ways and keep word for word what HEC-HMS says, with what each break does to the peak and the pool.

    OPENEAP_HMS=<HEC-HMS folder> python loud_hms.py <openeap_inputs.json of an unaltered run> <work folder> <out folder> [case ...]
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path

from openeap.hec import hms_model
from openeap.hec.programs import find_hms

CASES: dict[str, tuple] = {}


def plan_case(f):  # changes the numbers that go into the model
    CASES[f.__name__] = ("plan", f)
    return f


def text_case(f):  # changes the written files
    CASES[f.__name__] = ("text", f)
    return f


def sub(folder: Path, name: str, pattern: str, new: str, count: int = 1) -> None:
    p = folder / name
    s, n = re.subn(pattern, new, p.read_text(), count=count, flags=re.M)
    if not n:
        raise ValueError(f"nothing to change in {name}: {pattern}")
    p.write_text(s)


def spec(folder: Path, change) -> None:
    p = folder / "openeap_spec.json"
    d = json.loads(p.read_text())
    change(d)
    p.write_text(json.dumps(d))


BASIN, CONTROL, MET, GAGE, PDATA = "Design_flood.basin", "Design_flood.control", "Design_storm.met", "openeap.gage", "openeap.pdata"


@plan_case
def sound(p): pass
@plan_case
def cn_over_100(p): p["subbasins"][0]["cn"] = 120.0
@plan_case
def cn_zero(p): p["subbasins"][0]["cn"] = 0.001
@plan_case
def cn_fraction(p): p["subbasins"][0]["cn"] = p["subbasins"][0]["cn"] / 100
@plan_case
def area_zero(p): p["subbasins"][0]["area"] = 0.0
@plan_case
def area_acres(p): p["subbasins"][0]["area"] *= 640
@plan_case
def area_negative(p): p["subbasins"][0]["area"] *= -1
@plan_case
def lag_zero(p): p["subbasins"][0]["lag_hr"] = 0.0
@plan_case
def lag_minutes_as_hours(p): p["subbasins"][0]["lag_hr"] /= 60
@plan_case
def lag_hours_as_minutes(p): p["subbasins"][0]["lag_hr"] *= 60
@plan_case
def lag_negative(p): p["subbasins"][0]["lag_hr"] *= -1
@plan_case
def impervious_over_100(p): p["subbasins"][0]["impervious"] = 140.0
@plan_case
def ratio_35(p): p["subbasins"][0]["ratio"] = 35.3
@plan_case
def ratio_zero(p): p["subbasins"][0]["ratio"] = 0.0001
@plan_case
def pool_below_curve(p): p["reservoir"]["start_elev"] = p["reservoir"]["elev"][0] - 50
@plan_case
def pool_above_curve(p): p["reservoir"]["start_elev"] = p["reservoir"]["elev"][-1] + 20
@plan_case
def pool_empty(p): p["reservoir"]["start_elev"] = p["reservoir"]["elev"][0]
@plan_case
def baseflow_huge(p): p["subbasins"][0]["baseflow"] = 5000.0


@plan_case
def curve_goes_down(p):
    s = p["reservoir"]["storage"]
    k = len(s) // 2
    s[k] = s[k - 2]


@plan_case
def outflow_goes_down(p):
    q = p["reservoir"]["outflow"]
    q[-2] = 0.2 * q[-3]


@plan_case
def outflow_not_from_zero(p):
    q = p["reservoir"]["outflow"]
    p["reservoir"]["outflow"] = [x + 50.0 for x in q]


@plan_case
def curve_ends_low(p):
    R = p["reservoir"]
    k = max(sum(e <= R["start_elev"] + 1 for e in R["elev"]), 3)
    for c in ("elev", "storage", "outflow"):
        R[c] = R[c][:k]


@plan_case
def curve_one_point(p):
    for c in ("elev", "storage", "outflow"):
        p["reservoir"][c] = p["reservoir"][c][:1]


@plan_case
def names_alike(p):
    if len(p["subbasins"]) > 1:
        p["subbasins"][1]["name"] = p["subbasins"][0]["name"]


@plan_case
def name_long(p): p["reservoir"]["name"] = "Reservoir behind the old upper dam of Example Creek near Town"
@plan_case
def name_signs(p): p["reservoir"]["name"] = "Dam: No. 5 / Creek"
@plan_case
def rain_zero(p): p["subbasins"][0]["rain"] = [0.0] * len(p["subbasins"][0]["rain"])
@plan_case
def rain_millimetres(p): p["subbasins"][0]["rain"] = [x * 25.4 for x in p["subbasins"][0]["rain"]]
@plan_case
def rain_total_each_step(p):
    t, out = 0.0, []
    for x in p["subbasins"][0]["rain"]:
        t += x
        out.append(t)
    p["subbasins"][0]["rain"] = out
@plan_case
def window_short(p): p["duration_hr"] = round(p["duration_hr"] * 0.3)
@plan_case
def step_long(p):
    k = 60 // p["dt_min"]
    p["dt_min"] = 60
    for e in p["subbasins"]:
        r = e["rain"] + [0.0] * (-len(e["rain"]) % k)
        e["rain"] = [sum(r[i:i + k]) for i in range(0, len(r), k)]


@text_case
def area_missing(f): sub(f, BASIN, r"^     Area: .*\n", "")
@text_case
def cn_missing(f): sub(f, BASIN, r"^     Curve Number: .*\n", "")
@text_case
def lag_missing(f): sub(f, BASIN, r"^     Lag: .*\n", "")
@text_case
def loss_none(f): sub(f, BASIN, r"^     LossRate: SCS\n(     Percent.*\n)     Curve.*\n     Initial Abs.*\n", "     LossRate: None\n")
@text_case
def transform_none(f): sub(f, BASIN, r"^     Transform: SCS\n     Lag: .*\n     Unitgraph.*\n", "     Transform: None\n")
@text_case
def loss_unknown(f): sub(f, BASIN, r"^     LossRate: SCS", "     LossRate: Horton")
@text_case
def abstraction_huge(f): sub(f, BASIN, r"^     Initial Abstraction: .*$", "     Initial Abstraction: 99")
@text_case
def downstream_missing(f): sub(f, BASIN, r"^     Downstream: .*\n", "")
@text_case
def downstream_unknown(f): sub(f, BASIN, r"^     Downstream: .*$", "     Downstream: Nowhere")
@text_case
def loop(f):
    s = (f / BASIN).read_text()
    a = re.search(r"^Subbasin: (.*)$", s, re.M)[1]
    sub(f, BASIN, r"^(Reservoir: .*\n(?:.*\n)*?     Canvas Y: 0\.0\n)", rf"\1     Downstream: {a}\n")
@text_case
def metric_basin(f): sub(f, BASIN, r"Unit System: English", "Unit System: Metric")
@text_case
def metric_met(f): sub(f, MET, r"Unit System: English", "Unit System: Metric")
@text_case
def table_missing(f): sub(f, BASIN, r"^     Storage-Outflow Table: .*$", "     Storage-Outflow Table: Not there")
@text_case
def table_unset(f): sub(f, BASIN, r"^     Elevation-Storage Table: .*\n", "")
@text_case
def pool_missing(f): sub(f, BASIN, r"^     Initial Elevation: .*\n", "")
@text_case
def route_none(f): sub(f, BASIN, r"^     Route: Modified Puls\n(?:     .*\n)+", "     Route: None\n")
@text_case
def gage_unknown(f): sub(f, MET, r"^     Gage: Rain 1$", "     Gage: Rain 99")
@text_case
def gage_unset(f): sub(f, MET, r"^     Gage: Rain 1\n", "")
@text_case
def met_other_basin(f): sub(f, MET, r"^     Use Basin Model: .*\n", "")
@text_case
def rain_path_wrong(f): sub(f, GAGE, r"^     Pathname: //RAIN 1/", "     Pathname: //SNOW 1/")
@text_case
def rain_file_wrong(f): sub(f, GAGE, r"^     Filename: .*\.dss$", "     Filename: other.dss")
@text_case
def rain_ends_early(f): spec(f, lambda d: d["rain"][0].update(values=d["rain"][0]["values"][: len(d["rain"][0]["values"]) // 4]))
@text_case
def rain_missing_value(f): spec(f, lambda d: d["rain"][0]["values"].__setitem__(slice(20, 26), [-901.0] * 6))
@text_case
def curve_not_in_dss(f): spec(f, lambda d: d["curves"].pop(1))
@text_case
def dates_backwards(f): sub(f, CONTROL, r"^     End Date: .*$", "     End Date: 1 January 1990")
@text_case
def end_missing(f): sub(f, CONTROL, r"^     End Date: .*\n     End Time: .*\n", "")
@text_case
def interval_odd(f): sub(f, CONTROL, r"^     Time Interval: .*$", "     Time Interval: 7")
@text_case
def interval_missing(f): sub(f, CONTROL, r"^     Time Interval: .*\n", "")
@text_case
def window_before_rain(f): sub(f, CONTROL, r"^     Start Date: .*$", "     Start Date: 1 January 2020")
@text_case
def basin_file_missing(f): (f / BASIN).unlink()
@text_case
def met_file_missing(f): (f / MET).unlink()
@text_case
def control_file_missing(f): (f / CONTROL).unlink()
@text_case
def newer_version(f): sub(f, "Design_flood.hms" if (f / "Design_flood.hms").exists() else next(f.glob("*.hms")).name, r"^     Version: .*$", "     Version: 9.9")
@text_case
def run_unknown(f): spec(f, lambda d: d["runs"][0].update(name="Another run"))
@text_case
def read_only(f):
    for p in f.glob("*.dss"):
        p.chmod(0o444)


def go(name: str, plan: dict, work: Path, prog) -> dict:
    kind, change = CASES[name]
    p, out = deepcopy(plan), work / name
    shutil.rmtree(out, ignore_errors=True)
    note = {"case": name}
    t0 = time.time()
    try:
        if kind == "plan":
            change(p)
        hms_model.write_project(p, out, "4.13")
        if kind == "text":
            change(out)
        cmd, env = hms_model.command(prog, (out / "openeap_script.py").resolve())
        r = subprocess.run(cmd, env=env, cwd=out, capture_output=True, text=True, errors="replace", timeout=180)
        console = (r.stdout or "") + "\n" + (r.stderr or "")
        rep = hms_model._json(out / "script_report.json") or {}
        logs = "\n".join(q.read_text(errors="replace") for q in sorted(out.glob("*.log")))
        lines = list(dict.fromkeys(x.strip() for x in (logs + "\n" + console).splitlines() if re.match(r"\s*(ERROR|WARNING|NOTE)\b", x)))
        note.update(ok=rep.get("runs", {}).get(hms_model.RUN) == "ok" and (out / "results.json").exists(), report=rep, says=lines[:40], console=console[-1500:])
        if (out / "results.json").exists():
            d = json.loads((out / "results.json").read_text())
            note["peaks"] = {k: round(max(x for x in v["values"] if x is not None), 2) for k, v in d.items() if k in ("inflow", "outflow", "elev", "storage")}
    except subprocess.TimeoutExpired:
        note["ok"], note["says"] = False, ["(no end within 180 s)"]
    except Exception as e:  # noqa: BLE001 - the next case still runs
        note["lab_error"] = f"{type(e).__name__}: {e}"
    note["s"] = round(time.time() - t0, 1)
    shutil.rmtree(out, ignore_errors=True)
    return note


if __name__ == "__main__":
    plan, work, to = json.loads(Path(sys.argv[1]).read_text())["plan"], Path(sys.argv[2]), Path(sys.argv[3])
    work.mkdir(parents=True, exist_ok=True)
    to.mkdir(parents=True, exist_ok=True)
    prog = find_hms()
    for name in sys.argv[4:] or CASES:
        n = go(name, plan, work, prog)
        (to / f"hms_{name}.json").write_text(json.dumps(n, indent=1))
        print(f"{name}: {'ok' if n.get('ok') else 'failed'} {n['s']} s {n.get('peaks') or ''} | {n.get('lab_error') or ' | '.join(x for x in n.get('says', []) if not x.startswith('NOTE 1'))[:300]}", flush=True)
