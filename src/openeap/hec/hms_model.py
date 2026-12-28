"""Build the HEC-HMS model, run HEC-HMS, and read its results back.

The model holds the dam's watershed, the reservoir, and the side streams below the dam, each side stream with its own
share of the design storm. Its numbers are the HEC-HMS variable list (settings.py). HEC-HMS computes it without its
window (its own script interface), and the flows it gives go into the HEC-RAS model (ras_model.py) and replace OpenEAP's
screening routing in the hydrology stage, which stays as a check.

The model is a normal HEC-HMS project in out/hec/hms: open the .hms file in HEC-HMS to look at it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .. import progress
from ..computer import run as run_program
from ..computer import who_has
from ..plain import outside, take_away, write_text
from . import place
from . import settings as ST
from .programs import Program, find_hms, version_key

NAME = "openeap"
RUN = "Design flood"
WATERSHED = "Dam watershed"
TIMEOUT_S = 900
MONTHS = "January February March April May June July August September October November December".split()


class HecError(RuntimeError):
    """A HEC program could not run or did not finish; the message says why, in words for the engineer. words: all that the program itself said."""

    def __init__(self, message: str, words: str = "", program: str = ""):
        super().__init__(message)
        self.words, self.program = words, program
        self.flood, self.results = "", ""  # which run it was, and the file HEC-RAS was writing


def held(e: PermissionError, program: str) -> HecError:
    """Another program has a file of the model open."""
    by = who_has(e.filename) if e.filename else []
    return HecError(outside(e, f"{'HEC-HMS' if program == 'hms' else 'HEC-RAS or RAS Mapper'} with this model"),
                    f"held open: {e.filename}" + (f"\nheld by: {' and '.join(by)}" if by else ""), program)


@dataclass
class HmsResults:
    t_hr: np.ndarray
    inflow: np.ndarray
    outflow: np.ndarray
    elev: np.ndarray
    storage_acft: np.ndarray
    side: dict[str, np.ndarray] = field(default_factory=dict)  # by side stream comid
    meta: dict = field(default_factory=dict)


def folder(run) -> Path:
    return place.plain(run.outdir / "hec" / "hms")


NAME_MAX = 28  # HEC-HMS cuts longer element names, and then its results cannot be found by name


def _safe(name: str, used: set[str], end: str = "") -> str:
    """An element name HEC-HMS and DSS accept, unique in the model. `end` is kept whole when the name is too long."""
    s = re.sub(r"[^A-Za-z0-9 .()\-]+", " ", name)
    s = (re.sub(r"\s+", " ", s).strip()[:NAME_MAX - len(end)].strip() + end) or "Element"
    base, i = s, 2
    while s.upper() in used:
        s, i = f"{base[:NAME_MAX - 3].strip()} {i}", i + 1
    used.add(s.upper())
    return s


def _date(t: datetime) -> str:
    return f"{t.day} {MONTHS[t.month - 1]} {t.year}"


def _start(sheet: ST.Sheet) -> datetime:
    raw = str(sheet.get("start_date"))
    for f in ("%d %B %Y", "%d %b %Y", "%Y-%m-%d", "%d%b%Y", "%m/%d/%Y"):
        try:
            return datetime.strptime(raw, f)
        except ValueError:
            continue
    raise HecError(f"The start date '{raw}' is not a date. Write it like 01 January 2030.")


def _interval(minutes: int) -> str:
    return "1Hour" if minutes == 60 else f"{minutes}Minute"


def plan(run, sheet: Optional[ST.Sheet] = None) -> dict:
    """Everything that goes into the HMS model, as plain numbers. The fingerprint of this tells whether results are current."""
    from ..hydrology import design_storm, sdf_requirement

    s = sheet or ST.hms(run)
    p, d = run.project, run.project.dam
    h = p.hydrology
    if h.pmp_24hr_in is None and run.record.get("pmp.p24_in"):
        h = h.model_copy(update={"pmp_24hr_in": run.record.get("pmp.p24_in")})
    dt = int(round(float(s.get("hydrology.timestep_min"))))
    storm, beside = design_storm(h, run.ddf(), sdf_requirement(d.hazard_class, h.hazard_profile, d), dt / 60.0)
    ratio = float(s.get("hydrology.flow_ratio"))
    beside = beside if h.sdf_peak_cfs else ratio  # the study's peak is that of the dam's watershed, so the side streams keep the rule's ratio
    used: set[str] = set()
    v = s.values()
    base = {"loss": v["loss_method"], "transform": v["transform_method"], "ratio": ratio}
    if base["loss"] == "scs":
        base.update(cn=v["hydrology.curve_number"], ia_ratio=v["hydrology.initial_abstraction_ratio"])
    elif base["loss"] == "initial_constant":
        base.update(initial=v["initial_loss_in"], constant=v["constant_rate_inhr"])
    else:
        base.update(initial=v["ga_initial_content"], saturated=v["ga_saturated_content"], suction=v["ga_suction_in"],
                    conductivity=v["ga_conductivity_inhr"])
    if base["transform"] == "scs":
        base.update(lag_hr=v["hydrology.lag_hr"], prf=int(v["hydrology.peak_rate_factor"]))
    elif base["transform"] == "clark":
        base.update(tc_hr=v["clark_tc_hr"], r_hr=v["clark_r_hr"])
    else:
        base.update(tp_hr=v["snyder_tp_hr"], cp=v["snyder_cp"])
    subs = [{"key": "dam", "name": _safe(WATERSHED, used), "about": f"Watershed above {d.name}", "area": d.drainage_area_sqmi,
             "impervious": v["hydrology.impervious_pct"], "baseflow": v["hydrology.baseflow_cfs"], "downstream": True,
             "rain": [round(float(x), 6) for x in storm.incr_in], **base}]
    res_name = _safe(d.name, used)
    for r in run.record.get("side_streams") or []:
        if not r.get("peak_cfs"):
            continue
        k = f"side_{r['comid']}"
        f = float(r.get("storm_factor") or 1.0)
        # side streams keep the curve number and the lag, whatever method the dam's watershed uses
        subs.append({"key": str(r["comid"]), "name": _safe(r["name"], used, f" RM {r['river_mile']:g}"),
                     "about": f"{r['name']}, joins the river {r['river_mile']:g} miles below the dam", "area": r["drainage_area_sqmi"],
                     "impervious": 0.0, "baseflow": 0.0, "downstream": False, "ratio": beside, "loss": "scs", "transform": "scs",
                     "cn": v[f"{k}_cn"], "ia_ratio": 0.2, "lag_hr": v[f"{k}_lag_hr"], "prf": 484,
                     "rain": [round(float(x) * f, 6) for x in storm.incr_in]})
    res = run.reservoir()
    start_pool = d.normal_pool_elev_ft if h.starting_pool == "normal" else min(o.crest_elev_ft for o in d.outlets)
    elev, stor, out = _curves(res, d, float(v["table_step_ft"]), float(start_pool), (run.record.get("sdf.screening") or {}).get("peak_pool_elev_ft"))
    t0 = _start(s)
    return {"dam": d.name, "storm": storm.label, "dt_min": dt, "start": t0.strftime("%Y-%m-%d"), "duration_hr": float(v["duration_hr"]),
            "subbasins": subs, "reservoir": {"name": res_name, "start_elev": round(float(start_pool), 3), "elev": elev, "storage": stor,
                                             "outflow": out}}


def _curves(res, d, step: float, start_pool: float, peak: Optional[float]) -> tuple[list[float], list[float], list[float]]:
    """Elevation, storage and outflow, with a row at every crest where the outflow changes slope."""
    top = max(d.crest + 15.0, float(peak or 0) + 10.0)
    e = set(np.round(np.arange(d.streambed_elev_ft, top + step, step), 3)) | {round(o.crest_elev_ft, 3) for o in d.outlets}
    e |= {round(d.crest, 3), round(start_pool, 3)}
    for c in [o.crest_elev_ft for o in d.outlets] + [d.crest]:  # the outflow curves most just above a crest
        e |= {round(c + x, 3) for x in (0.1, 0.25, 0.5, 0.75, 1.0)}
    rows, last = [], None
    for x in sorted(e):
        st = float(res.elev_storage(float(x)))
        if last is not None and st <= last[1] + 1e-4:
            continue
        # HEC-HMS wants an outflow that rises with storage: a trace below the lowest crest keeps it so
        q = max(float(res.outflow(float(x))), (last[2] + 1e-3) if last else 0.0)
        last = (float(x), round(st, 4), round(q, 3))
        rows.append(last)
    return [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows]


def fingerprint(plan_: dict) -> str:
    return hashlib.sha256(json.dumps(plan_, sort_keys=True).encode()).hexdigest()[:16]


# ------------------------------------------------------------------ project files


def write_project(plan_: dict, out: Path, version: str = "4.13") -> Path:
    """The HEC-HMS project files. Returns the .hms file."""
    out.mkdir(parents=True, exist_ok=True)
    for f in out.iterdir():  # results of an earlier run would be appended to
        if f.is_file():
            take_away(f)
    t0 = datetime.strptime(plan_["start"], "%Y-%m-%d")
    t1 = t0 + timedelta(hours=plan_["duration_hr"])
    now = datetime.now()
    stamp = f"     Last Modified Date: {_date(now)}\n     Last Modified Time: {now:%H:%M:%S}\n"
    v, sep = version, "\\"
    dt, n = plan_["dt_min"], int(round(plan_["duration_hr"] * 60 / plan_["dt_min"]))
    ratio = any(abs(b["ratio"] - 1.0) > 1e-9 for b in plan_["subbasins"])
    about = f"OpenEAP model of {_ascii(plan_['dam'])}"

    (out / f"{NAME}.hms").write_text(
        f"Project: {NAME}\n     Description: {about}\n     Version: {v}\n     Filepath Separator: {sep}\n     DSS File Name: {NAME}.dss\n"
        f"     Time Zone ID: America/New_York\nEnd:\n\n"
        f"Precipitation: Design storm\n     Filename: Design_storm.met\n     Description: {_ascii(plan_['storm'])}\n{stamp}End:\n\n"
        f"Basin: {RUN}\n     Filename: Design_flood.basin\n     Description: {about}\n{stamp}End:\n\n"
        f"Control: {RUN}\n     FileName: Design_flood.control\n     Description: {plan_['duration_hr']:g} hours at {dt} minutes\nEnd:\n")

    b = [f"Basin: {RUN}\n     Description: {about}\n{stamp}     Version: {v}\n     Filepath Separator: {sep}\n     Unit System: English\n"
         f"     Missing Flow To Zero: No\n     Enable Flow Ratio: {'Yes' if ratio else 'No'}\n     Compute Local Flow At Junctions: No\n"
         f"     Unregulated Output Required: No\n\n     Enable Sediment Routing: No\n\n     Enable Quality Routing: No\nEnd:\n"]
    R = plan_["reservoir"]
    for i, e in enumerate(plan_["subbasins"]):
        x, y = (0.0, 2000.0) if e["downstream"] else (1500.0, 1500.0 - 900.0 * i)
        b.append(f"Subbasin: {e['name']}\n     Description: {_ascii(e['about'])}\n{stamp}     Canvas X: {x}\n     Canvas Y: {y}\n"
                 f"     Area: {e['area']:g}\n" + (f"     Downstream: {R['name']}\n" if e["downstream"] else "")
                 + (f"     Flow Ratio: {e['ratio']:.7g}\n" if ratio else "")
                 + "\n     Discretization: None\n\n     Canopy: None\n     Allow Simultaneous Precip Et: No\n     Plant Uptake Method: None\n\n"
                 "     Surface: None\n\n" + _loss(e) + "\n" + _transform(e) + "\n" + _baseflow(e) + "End:\n")
    b.append(f"Reservoir: {R['name']}\n{stamp}     Canvas X: 0.0\n     Canvas Y: 0.0\n\n     Route: Modified Puls\n"
             f"     Routing Curve: Elevation-Storage-Outflow\n     Initial Elevation: {R['start_elev']:g}\n"
             "     Storage-Outflow Table: Storage Outflow\n     Elevation-Storage Table: Elevation Storage\n"
             "     Primary Table: Storage-Outflow\nEnd:\n")
    b.append("Basin Schematic Properties:\n     Last View N: 5000.0\n     Last View S: -5000.0\n     Last View W: -5000.0\n"
             "     Last View E: 5000.0\nEnd:\n")
    (out / "Design_flood.basin").write_text("\n".join(b))

    none = "".join(f"     {k} Method: None\n" for k in ("Air Temperature", "Atmospheric Pressure", "Dew Point", "Wind Speed",
                                                       "Shortwave Radiation", "Longwave Radiation", "Snowmelt"))
    (out / "Design_storm.met").write_text(
        f"Meteorology: Design storm\n     Description: {_ascii(plan_['storm'])}\n{stamp}     Version: {v}\n     Unit System: English\n"
        f"     Set Missing Data to Default: Yes\n     Precipitation Method: Specified Average\n{none}"
        f"     Evapotranspiration Method: No Evapotranspiration\n     Use Basin Model: {RUN}\nEnd:\n\n"
        f"Precip Method Parameters: Specified Average\n{stamp}     Allow Depth Override: No\nEnd:\n\n"
        + "\n".join(f"Subbasin: {e['name']}\n     Gage: Rain {i}\nEnd:\n" for i, e in enumerate(plan_["subbasins"], 1)))

    (out / "Design_flood.control").write_text(
        f"Control: {RUN}\n{stamp}     Version: {v}\n     Time Zone ID: America/New_York\n     Time Zone GMT Offset: -18000000\n"
        f"     Start Date: {_date(t0)}\n     Start Time: 00:00\n     End Date: {_date(t1)}\n     End Time: {t1:%H:%M}\n"
        f"     Time Interval: {dt}\nEnd:\n")

    gages = [f"Gage Manager: {NAME}\n     Gage Manager: {NAME}\n     Version: {v}\n     Filepath Separator: {sep}\nEnd:\n"]
    for i, e in enumerate(plan_["subbasins"], 1):
        gages.append(f"Gage: Rain {i}\n     Gage: Rain {i}\n     Gage Type: Precipitation\n     Description: {_ascii(e['name'])}\n{stamp}"
                     f"     Reference Height Units: Feet\n     Reference Height: 32.808\n     Data Source Type: External DSS\n"
                     f"     Filename: {NAME}.dss\n     Pathname: {_rain_path(i, dt)}\n     Variant: Variant-1\n"
                     f"       Start Time: {_date(t0)}, 00:00\n       End Time: {_date(t1)}, {t1:%H:%M}\n     End Variant: Variant-1\nEnd:\n")
    (out / f"{NAME}.gage").write_text("\n".join(gages))

    tables = [("Elevation Storage", "Elevation-Storage", "FT", "ACRE-FT", "ELEVATION-STORAGE"),
              ("Storage Outflow", "Storage-Outflow", "ACRE-FT", "CFS", "STORAGE-FLOW")]
    (out / f"{NAME}.pdata").write_text(
        f"Paired Data Manager: {NAME}\n     Version: {v}\n     Filepath Separator: {sep}\nEnd:\n\n"
        + "\n".join(f"Table: {nm}\n     Table Type: {kind}\n{stamp}     X-Units: {xu}\n     Y-Units: {yu}\n     Use External DSS File: NO\n"
                    f"     DSS File: {NAME}.dss\n     Pathname: //{nm}/{c}///TABLE/\n     Interpolation: Linear Interpolation\nEnd:\n"
                    for nm, kind, xu, yu, c in tables))

    (out / f"{NAME}.run").write_text(
        f"Run: {RUN}\n     Default Description: Yes\n     Log File: Design_flood.log\n     DSS File: Design_flood.dss\n"
        f"     Is Save Spatial Results: No\n{stamp}     Basin: {RUN}\n     Precip: Design storm\n     Control: {RUN}\n"
        "     Save State Type: None\n     Time-Series Output: Save All\nEnd:\n")

    pad = [0.0] * n
    cols = [{"key": "inflow", "element": R["name"], "parameter": "FLOW-COMBINE"}, {"key": "outflow", "element": R["name"], "parameter": "FLOW"},
            {"key": "elev", "element": R["name"], "parameter": "ELEVATION"}, {"key": "storage", "element": R["name"], "parameter": "STORAGE"}]
    cols += [{"key": f"side:{e['key']}", "element": e["name"], "parameter": "FLOW"} for e in plan_["subbasins"] if not e["downstream"]]
    spec = {"folder": str(out.resolve()), "name": NAME, "dss": f"{NAME}.dss", "dt_min": dt, "dss_interval": _interval(dt),
            "start_date": t0.strftime("%d%b%Y"), "start_time": "0000", "report": "script_report.json",
            "rain": [{"path": _rain_path(i, dt), "values": (e["rain"] + pad)[:n]} for i, e in enumerate(plan_["subbasins"], 1)],
            "curves": [{"path": "//Elevation Storage/ELEVATION-STORAGE///TABLE/", "x": R["elev"], "y": R["storage"], "units": ["FT", "ACRE-FT"],
                        "names": ["ELEVATION", "STORAGE"]},
                       {"path": "//Storage Outflow/STORAGE-FLOW///TABLE/", "x": R["storage"], "y": R["outflow"], "units": ["ACRE-FT", "CFS"],
                        "names": ["STORAGE", "FLOW"]}],
            "runs": [{"name": RUN, "dss": "Design_flood.dss", "out": "results.json", "columns": cols}]}
    (out / "openeap_spec.json").write_text(json.dumps(spec))
    body = (Path(__file__).with_name("hms_script.py")).read_text(encoding="utf-8")
    # the path as an escaped literal, so any folder name works in Jython
    (out / "openeap_script.py").write_text(f"SPEC_FILE = u{json.dumps(str((out / 'openeap_spec.json').resolve()))}\n{body}")
    return out / f"{NAME}.hms"


def _ascii(s: str) -> str:
    return re.sub(r"[^\x20-\x7e]", " ", str(s))[:200]


def _rain_path(i: int, dt: int) -> str:
    return f"//RAIN {i}/PRECIP-INC//{_interval(dt)}/OPENEAP/"


def _loss(e: dict) -> str:
    imp = f"     Percent Impervious Area: {e['impervious']:g}\n"
    if e["loss"] == "scs":
        ia = e["ia_ratio"] * (1000.0 / e["cn"] - 10.0)
        return f"     LossRate: SCS\n{imp}     Curve Number: {e['cn']:g}\n     Initial Abstraction: {ia:.4f}\n"
    if e["loss"] == "initial_constant":
        return f"     LossRate: Initial+Constant\n{imp}     Initial Loss: {e['initial']:g}\n     Constant Loss Rate: {e['constant']:g}\n"
    return (f"     LossRate: Green and Ampt\n{imp}     Initial Content: {e['initial']:g}\n     Saturated Content: {e['saturated']:g}\n"
            f"     Wetting Front Suction: {e['suction']:g}\n     Hydraulic Conductivity: {e['conductivity']:g}\n")


def _transform(e: dict) -> str:
    if e["transform"] == "scs":
        kind = {484: "STANDARD", 284: "DELMARVA"}.get(e["prf"], f"PRF{e['prf']}")
        return f"     Transform: SCS\n     Lag: {e['lag_hr'] * 60:.2f}\n     Unitgraph Type: {kind}\n"
    if e["transform"] == "clark":
        return (f"     Transform: Clark\n     Clark Method: Specified\n     Time of Concentration: {e['tc_hr']:g}\n"
                f"     Storage Coefficient: {e['r_hr']:g}\n     Time Area Method: Default\n")
    return f"     Transform: Snyder\n     Snyder Method: Standard\n     Snyder Tp: {e['tp_hr']:g}\n     Snyder Cp: {e['cp']:g}\n"


def _baseflow(e: dict) -> str:
    if not e["baseflow"]:
        return "     Baseflow: None\n"
    return "     Baseflow: Monthly Constant\n" + f"     Monthly rate: {e['baseflow']:g}\n" * 12


# ------------------------------------------------------------------ running


def command(prog: Program, script: Path) -> tuple[list[str], dict]:
    """The Java call the HEC-HMS launcher makes, so that nothing depends on a console window or on a display."""
    root, win = prog.folder, sys.platform == "win32"
    java = root / "jre" / "bin" / ("java.exe" if win else "java")
    if not java.exists():
        raise HecError(f"HEC-HMS {prog.version} in {root} has no Java runtime. Install it again from {prog.url}")
    b = root / "bin"
    libs = [str(x) for x in (b, b / "gdal", b / "hdf", b / "javaHeclib") if x.exists() or x == b]
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join(libs + [str(b / "taudem"), env.get("PATH", "")])
    env["HMS_ROOT"] = str(root)
    env["GDAL_DATA"] = str(next((x for x in (b / "gdal" / "gdal-data", b / "gdal" / "bin" / "gdal-data") if x.exists()), b / "gdal"))
    env["PROJ_LIB"] = str(next((x for x in (b / "gdal" / "projlib", b / "gdal" / "proj", b / "gdal" / "bin" / "proj9" / "share") if x.exists()),
                               b / "gdal"))
    jars = os.pathsep.join(str(root / x) for x in ("*", "lib/*", "lib/hec/*"))
    return [str(java), "-Xms64M", "-Xmx2G", "-Djava.awt.headless=true", f"-Djava.library.path={os.pathsep.join(libs)}", "-classpath", jars,
            "hms.Hms", "-s", str(script)], env


def run_model(run, say: Callable[[str], None] = lambda s: None, prog: Optional[Program] = None, timeout_s: int = TIMEOUT_S) -> HmsResults:
    """Write the model, compute it in HEC-HMS and read the results. Raises HecError with the reason when it cannot."""
    prog = prog or find_hms()
    if not prog.usable:
        raise HecError(prog.message())
    pl = plan(run)
    from . import by_hand

    out = folder(run)
    if (theirs := by_hand.aside(out)) is not None:
        say(f"Somebody changed the HEC-HMS model since OpenEAP's last run. That model is kept in the folder {theirs.name}, and OpenEAP writes its own anew")
    write_project(pl, out, ".".join(map(str, version_key(prog.version)[:2])) or "4.13")
    progress.of(say).start("hms")
    say(f"Running HEC-HMS {prog.version}: {len(pl['subbasins'])} watershed{'s' if len(pl['subbasins']) > 1 else ''} and the reservoir")
    cmd, env = command(prog, (out / "openeap_script.py").resolve())
    flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
    try:
        r = run_program(cmd, timeout_s, env=env, cwd=str(out), **flags)
    except subprocess.TimeoutExpired:
        raise HecError(f"HEC-HMS did not finish in {timeout_s / 60:.0f} minutes and was stopped.") from None
    except OSError as e:
        raise HecError(f"HEC-HMS could not start: {e}") from None
    write_text(out / "hec_hms_console.txt", (r.stdout or "") + "\n" + (r.stderr or ""))
    rep = _json(out / "script_report.json") or {}
    write_text(out / "openeap_inputs.json", json.dumps({"fingerprint": fingerprint(pl), "version": prog.version, "plan": pl}, indent=1))
    if rep.get("runs", {}).get(RUN) != "ok" or not (out / "results.json").exists():
        raise HecError("HEC-HMS did not compute the model. " + _why(out, rep, r.stdout or ""), words(out), "hms")
    res = load(out)
    by_hand.keep(out / f"{NAME}.hms")
    say(f"HEC-HMS: peak inflow {res.inflow.max():,.0f} cfs, peak outflow {res.outflow.max():,.0f} cfs, peak pool {res.elev.max():.2f} ft")
    return res


def _json(p: Path) -> Optional[dict]:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _logs(out: Path) -> str:
    return "".join((out / f).read_text(errors="replace") + "\n" for f in ("Design_flood.log", f"{NAME}.log") if (out / f).exists())


def words(out: Path) -> str:
    """Everything HEC-HMS said about its last run: its logs, and what it told OpenEAP's script."""
    rep = _json(out / "script_report.json") or {}
    said = [str(rep["error"])] if rep.get("error") else []
    said += [str(v) for v in rep.get("runs", {}).values() if v != "ok"]
    console = out / "hec_hms_console.txt"
    lines = [ln.strip() for ln in console.read_text(encoding="utf-8", errors="replace").splitlines() if re.match(r"\s*(ERROR|WARNING) \d", ln)] if console.exists() else []
    return "\n".join(dict.fromkeys(ln for ln in (_logs(out) + "\n".join(lines + said)).splitlines() if ln.strip()))


def _why(out: Path, rep: dict, console: str) -> str:
    """The error lines HEC-HMS wrote, else the end of what it printed."""
    text = _logs(out)
    lines = list(dict.fromkeys(ln.strip() for ln in (text + console).splitlines() if ln.strip().startswith("ERROR")))
    if lines:
        return "It says: " + " ".join(lines[:4])
    err = rep.get("error") or rep.get("runs", {}).get(RUN) or console
    tail = [ln for ln in str(err).strip().splitlines() if ln.strip()]
    return ("It says: " + tail[-1].strip()[:300] if tail else "It gave no reason") + f" (full text in {out / 'hec_hms_console.txt'})"


def load(out: Path) -> HmsResults:
    d, inp = _json(out / "results.json"), _json(out / "openeap_inputs.json") or {}
    if not d:
        raise HecError(f"No HEC-HMS results in {out}")
    a = {k: np.array(v["values"], float) for k, v in d.items()}
    t = np.array(d["outflow"]["hr"], float)
    n = min(len(x) for x in a.values())
    return HmsResults(t[:n], a["inflow"][:n], a["outflow"][:n], a["elev"][:n], a["storage"][:n],
                      {k.split(":", 1)[1]: v[:n] for k, v in a.items() if k.startswith("side:")}, inp)


def current(run) -> tuple[Optional[HmsResults], str]:
    """(results, "") when HEC-HMS has run with today's inputs, (None, "") when it has not run, (None, why) when it is out of date."""
    out = folder(run)
    if not (out / "results.json").exists():
        return None, ""
    try:
        res = load(out)
        pl = plan(run)
    except Exception as e:  # noqa: BLE001 (an unreadable result is the same as none)
        return None, f"The HEC-HMS results cannot be read ({e}). Run HEC-HMS again."
    if res.meta.get("fingerprint") != fingerprint(pl):
        return None, "The inputs changed since HEC-HMS ran, so its results are out of date. Run HEC-HMS again."
    return res, ""
