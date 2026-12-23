"""Run HEC-RAS without its window: build the terrain, compute a plan, and say plainly what went wrong if it stops.

Windows only. Two of HEC-RAS's own programs do the work: RasProcess.exe turns the ground elevations (GeoTIFF) into a
RAS Mapper terrain, and Ras.exe -c computes a plan, building the 2D mesh on the way.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Optional

from ..progress import Progress
from .hms_model import HecError
from .programs import Program

TERRAIN_TIMEOUT_S = 1800
LOOK_EVERY_S = 5.0
OPENING_S = 30.0  # its windows appear in this time
SHOW_MINIMIZED = 7  # SW_SHOWMINNOACTIVE
MESSAGE_BOX = "#32770"
TIMES = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/Time"
QUIET = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}


def _env(root: Path) -> dict:
    """HEC-RAS brings its own GDAL; one from another program (QGIS, ArcGIS, Python) would break it."""
    env = {k: v for k, v in os.environ.items()
           if k.upper() not in ("GDAL_DATA", "GDAL_DRIVER_PATH", "GDAL_SKIP", "PROJ_DATA", "PROJ_LIB", "PROJ_NETWORK")}
    gdal = root / "GDAL"
    own = [str(root)] + [str(p) for p in (gdal / "bin64", gdal) if p.is_dir()]
    data = gdal / "common" / "data"
    if data.is_dir():
        env.update(GDAL_DATA=str(data), PROJ_DATA=str(data), PROJ_LIB=str(data))
    rest = [p for p in env.get("PATH", "").split(os.pathsep) if p and "gdal" not in p.lower() and "qgis" not in p.lower()]
    env["PATH"] = os.pathsep.join(own + rest)
    return env


def _wmic(folder: Path) -> Optional[Path]:
    """HEC-RAS 6.0 to 6.3 asks Windows about the processor with `wmic`, which Windows 11 no longer has, and stops without an
    answer. Where it is missing, a small stand-in that gives the same five answers goes on the path of the HEC-RAS started
    here, and nowhere else. Returns its folder, or None when Windows still has wmic."""
    if sys.platform != "win32" or shutil.which("wmic"):
        return None
    logical = os.cpu_count() or 1
    says = {"NumberOfCores": max(logical // 2, 1), "NumberOfLogicalProcessors": logical, "SocketDesignation": "CPU0", "DeviceID": "CPU0",
            "Name": os.environ.get("PROCESSOR_IDENTIFIER", "CPU")}
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                            "Get-CimInstance Win32_Processor | Select-Object -First 1 " + ",".join(says) + " | ConvertTo-Json"],
                           capture_output=True, text=True, timeout=60, **QUIET)
        got = json.loads(r.stdout)
        says.update({k: got[k] for k in says if got.get(k)})
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass  # the guesses above do: HEC-RAS only sets its number of threads from them
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "wmic.cmd").write_text(wmic_script(says), encoding="ascii", errors="replace")
    return folder


def wmic_script(says: dict) -> str:
    rows = ["@echo off", "rem Written by OpenEAP for HEC-RAS 6.0 to 6.3, which needs wmic; Windows 11 no longer has it."]
    for k, v in says.items():
        text = re.sub(r"[^A-Za-z0-9 .,@()_-]", " ", str(v)).strip()
        rows.append(f'if /I "%~3"=="{k}" (echo {k.replace(")", "^)")}& echo {text.replace("(", "^(").replace(")", "^)")})')
    return "\r\n".join(rows + ["exit /b 0", ""])


def make_terrain(prog: Program, tif: Path, prj: Path, out: Path, say: Callable[[str], None] = lambda s: None) -> Path:
    """The RAS Mapper terrain (Terrain.hdf) from ground elevations in feet."""
    exe = prog.folder / "RasProcess.exe"
    if not exe.exists():
        raise HecError(f"RasProcess.exe is missing from {prog.folder}. Install HEC-RAS again from {prog.url}")
    out.parent.mkdir(parents=True, exist_ok=True)
    for old in out.parent.glob(out.stem + ".*"):
        old.unlink()
    say("Building the HEC-RAS terrain from the ground elevations")
    cmd = [str(exe), "CreateTerrain", "units=Feet", "stitch=true", f"prj={prj.resolve()}", f"out={out.resolve()}", str(tif.resolve())]
    try:
        r = subprocess.run(cmd, cwd=str(prog.folder), env=_env(prog.folder), capture_output=True, text=True, errors="replace",
                           timeout=TERRAIN_TIMEOUT_S, **QUIET)
    except subprocess.TimeoutExpired:
        raise HecError(f"HEC-RAS did not finish the terrain in {TERRAIN_TIMEOUT_S // 60} minutes.") from None
    (out.parent / "terrain_console.txt").write_text(f"{' '.join(cmd)}\n{r.stdout}\n{r.stderr}", encoding="utf-8")
    if not out.exists() or out.stat().st_size < 5000:
        raise HecError(f"HEC-RAS could not build the terrain: {_last(r.stdout + chr(10) + r.stderr)}")
    return out


def property_tables(prog: Program, geometry: Path) -> str:
    """Have HEC-RAS work out the cell and face tables of a geometry file again, after its land cover changed. Returns what it said."""
    from xml.sax.saxutils import escape

    order = geometry.with_name("property_tables.xml")  # this command takes its input from a file only
    order.write_text(f'<Command Type="ComputePropertyTables">\n  <Geometry>{escape(str(geometry.resolve()))}</Geometry>\n</Command>\n', encoding="utf-8")
    try:
        r = subprocess.run([str(prog.folder / "RasProcess.exe"), f"-CommandFile={order.resolve()}"], cwd=str(prog.folder), env=_env(prog.folder),
                           capture_output=True, text=True, errors="replace", timeout=TERRAIN_TIMEOUT_S, **QUIET)
    except subprocess.TimeoutExpired:
        raise HecError(f"HEC-RAS did not finish the tables of the mesh in {TERRAIN_TIMEOUT_S // 60} minutes.") from None
    finally:
        order.unlink(missing_ok=True)
    return "\n".join(ln for ln in f"{r.stdout}\n{r.stderr}".splitlines() if ln.strip() and not ln.startswith("PROGRESS="))


def _last(text: str) -> str:
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    return " ".join(lines[-3:])[:400] or "it gave no reason"


def compute(prog: Program, prj: Path, number: int, timeout_s: float, say: Callable[[str], None] = lambda s: None) -> Path:
    """Compute one plan. Returns its result file (.p##.hdf); raises HecError with HEC-RAS's own words when it fails."""
    if sys.platform != "win32":
        raise HecError(prog.message())
    plan = prj.with_suffix(f".p{number:02d}")
    hdf = plan.with_name(plan.name + ".hdf")
    msgs = plan.with_name(plan.name + ".computeMsgs.txt")
    for old in (hdf, msgs, prj.with_suffix(f".bco{number:02d}"), plan.with_name(plan.name + ".tmp.hdf"), plan.with_name(plan.name + ".data_errors.txt")):
        if old.exists():
            old.unlink()
    env = _env(prog.folder)
    stand_in = _wmic(prj.parent / "wmic")
    if stand_in:
        env["PATH"] = str(stand_in.resolve()) + os.pathsep + env["PATH"]
    t0 = time.time()
    p = subprocess.Popen(_order(prog.folder / "Ras.exe", prj.resolve(), plan.resolve()), cwd=str(prj.parent), env=env)
    told, shown = t0, say if isinstance(say, Progress) else None
    hours, looked, done = plan_hours(plan), t0, None
    while p.poll() is None:
        now = time.time()
        time.sleep(0.2 if now - t0 < OPENING_S else 1.0)
        _minimize(p.pid)
        if now - t0 > timeout_s:
            _stop(p)
            raise HecError(f"HEC-RAS did not finish the plan in {timeout_s / 60:.0f} minutes and was stopped. Larger cells or a longer "
                           f"computation interval make it faster. {messages(prj, number)}")
        if shown is not None:
            if now - looked > LOOK_EVERY_S and (done or 0.0) < 0.95:  # not at the end, when HEC-RAS renames the file
                looked, done = now, how_far(plan.with_name(plan.name + ".tmp.hdf"), hours)
            shown.at(done)
        elif now - told > 60:
            told = now
            say(f"HEC-RAS is still computing, {(now - t0) / 60:.0f} minutes so far")
    why = verdict(hdf)
    if why:
        raise HecError(f"HEC-RAS did not finish the plan: {why} {messages(prj, number)}")
    return hdf


def _minimize(pid: int) -> None:
    """Put the windows of the HEC-RAS that was started here on the taskbar. It opens them in front, where they would catch what the user types into
    another program. A message box stays, because someone has to answer it."""
    import ctypes
    from ctypes import wintypes

    user = ctypes.windll.user32
    kind = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def each(window, _):
        owner, name = wintypes.DWORD(), ctypes.create_unicode_buffer(64)
        user.GetWindowThreadProcessId(window, ctypes.byref(owner))
        if owner.value == pid and user.IsWindowVisible(window) and not user.IsIconic(window):
            user.GetClassNameW(window, name, 64)
            if name.value != MESSAGE_BOX:
                user.ShowWindowAsync(window, SHOW_MINIMIZED)
        return True

    user.EnumWindows(kind(each), 0)


def plan_hours(plan: Path) -> float:
    """Hours of flood in a plan file."""
    m = re.search(r"^Simulation Date=(\w+),(\d{4}),(\w+),(\d{4})", plan.read_text(errors="replace"), re.M)
    if not m:
        return 0.0
    a, b = (datetime.strptime(m[i], "%d%b%Y") + timedelta(hours=int(m[i + 1][:2]), minutes=int(m[i + 1][2:])) for i in (1, 3))
    return (b - a).total_seconds() / 3600


def _order(exe: Path, prj: Path, plan: Path) -> str:
    """The command line as one text. HEC-RAS wants quotes around every path; Python leaves them out where a path has no space, and HEC-RAS then only
    shows its help window."""
    return f'"{exe}" -c "{prj}" "{plan}"'


def how_far(hdf: Path, hours: float) -> Optional[float]:
    """The share of its hours that HEC-RAS has computed, from the result file it is writing; None while that says nothing. A plan needs HDF Flush=1 for it."""
    import h5py

    try:
        with h5py.File(hdf, "r", locking=False) as f:
            t = f[TIMES]
            return min(float(t[-1] - t[0]) * 24 / hours, 1.0) if hours > 0 and len(t) > 1 else None
    except (OSError, KeyError, ValueError, RuntimeError):
        return None


def _stop(p: subprocess.Popen) -> None:
    """Stop the HEC-RAS that was started here, with the solver under it, and no other."""
    subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True, **QUIET)


def verdict(hdf: Path) -> str:
    """'' when the plan finished, else what the result file says."""
    if not hdf.exists():
        return "it wrote no results."
    import h5py

    try:
        with h5py.File(hdf, "r") as f:
            s = f.get("Results/Unsteady/Summary")
            if s is None:
                return "the result file holds no unsteady results."
            sol = s.attrs.get("Solution", b"")
            sol = sol.decode() if isinstance(sol, bytes) else str(sol)
            return "" if "success" in sol.lower() else f"{sol or 'the solution did not finish'}."
    except OSError as e:
        return f"the result file cannot be read ({e})."


def messages(prj: Path, number: int) -> str:
    """The error lines of the run, from HEC-RAS's message files."""
    text = ""
    refused = prj.with_suffix(f".p{number:02d}.data_errors.txt")  # what HEC-RAS found wrong with the data before computing anything
    if refused.exists():
        return "It refused the data: " + " | ".join(x.strip(" -") for x in refused.read_text(errors="replace").splitlines() if x.strip(" -"))[:600]
    for f in (prj.with_suffix(f".p{number:02d}.computeMsgs.txt"), prj.with_suffix(f".bco{number:02d}"), prj.with_suffix(f".p{number:02d}.comp_msgs.txt")):
        if f.exists():
            text += f.read_text(errors="replace") + "\n"
    if not text:
        text = _hdf_messages(prj.with_suffix(f".p{number:02d}.hdf"))
    table = re.compile(r"(percent|volume|wsel|flow|accounting|minimum|maximum)\s+error|error\s+(percent|in|\()|\berror\b[\s\d.%-]*$", re.I)  # the headings of its error tables
    bad = [ln.strip() for ln in text.splitlines() if re.search(r"error|unstable|abort|fail|not found|invalid", ln, re.I) and not table.search(ln.strip())]
    return "It says: " + " | ".join(dict.fromkeys(bad))[:600] if bad else (f"Last lines: {_last(text)}" if text.strip() else "")


def _hdf_messages(hdf: Path) -> str:
    if not hdf.exists():
        return ""
    import h5py

    try:
        with h5py.File(hdf, "r") as f:
            d = f.get("Results/Summary/Compute Messages (text)")
            if d is None:
                return ""
            v = d[()]
            v = v[0] if getattr(v, "shape", ()) else v
            return v.decode(errors="replace") if isinstance(v, bytes) else str(v)
    except OSError:
        return ""


def version_text(prog: Optional[Program]) -> str:
    """The version as the text files carry it: 6.2 -> 6.20, 6.6 -> 6.60, 7.0.2 -> 7.02."""
    v = re.findall(r"\d+", (prog.version if prog else "") or "6.2")
    return f"{v[0]}.{(''.join(v[1:]) + '0')[:2]}"
