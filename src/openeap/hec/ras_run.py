"""Run HEC-RAS without its window: build the terrain, compute a plan, and say plainly what went wrong if it stops.

Windows only. Two of HEC-RAS's own programs do the work: RasProcess.exe turns the ground elevations (GeoTIFF) into a
RAS Mapper terrain, and Ras.exe -c computes a plan, building the 2D mesh on the way.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Optional

from ..computer import ends_with_us
from ..computer import run as run_program
from ..plain import take_away
from ..progress import Progress, spent
from . import dialogs
from .hms_model import HecError, held
from .programs import Program, fast_cores

TERRAIN_TIMEOUT_S = 1800
LOOK_EVERY_S = 5.0
OPENING_S = 30.0  # its windows appear in this time
STILL_S = 1800.0  # no step forward in this time: it is stuck, not slow
CLOSES_S = 900.0  # its results are complete, nothing was added to them in this time, and it is still open
DAY_S = 24 * 3600.0  # a flood that moves on and will be through within a day goes on past the usual limit
SHOW_MINIMIZED, SHOW = 7, 9  # SW_SHOWMINNOACTIVE, SW_RESTORE
MESSAGE_BOX = "#32770"
OWN_TABLES = ".PostProcessError.txt"  # HEC-RAS writes it beside the plan when it could not make the tables for its own windows
WINDOWS = ".windows.txt"  # what its message windows said, beside the plan
MAX_PATH = 250  # characters; Windows' limit is 259, and HEC-RAS makes files with longer names than those that are there
TIMES = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/Time"
QUIET = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}


STEADY_LEVELS = "Results/Steady/Output/Output Blocks/Base Output/Steady Profiles/Cross Sections/Water Surface"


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
    """HEC-RAS 6.0 to 6.6 asks Windows about the processor with `wmic`, which Windows 11 no longer has, and stops without an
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
    rows = ["@echo off", "rem Written by OpenEAP for HEC-RAS 6.0 to 6.6, which needs wmic; Windows 11 no longer has it."]
    for k, v in says.items():
        text = re.sub(r"[^A-Za-z0-9 .,@()_-]", " ", str(v)).strip()
        rows.append(f'if /I "%~3"=="{k}" (echo {k.replace(")", "^)")}& echo {text.replace("(", "^(").replace(")", "^)")})')
    return "\r\n".join(rows + ["exit /b 0", ""])


def _decimal_sign() -> str:
    """The decimal sign in Windows' regional settings. HEC-RAS reads its own files with it: with a comma, 914.4 ft becomes 9,144 ft without a warning."""
    if sys.platform != "win32":
        return "."
    import ctypes

    b = ctypes.create_unicode_buffer(8)
    ctypes.windll.kernel32.GetLocaleInfoW(0x0400, 0x000E, b, 8)  # LOCALE_USER_DEFAULT, LOCALE_SDECIMAL
    return b.value or "."


def _numbers_read_right() -> None:
    if (d := _decimal_sign()) != ".":
        raise HecError(f"This computer's region settings use “{d}” as the decimal sign. HEC-RAS then misreads every number (914.4 becomes 9144) and says nothing. In Windows' Settings, "
                       "Time & language, Region, Additional settings, set the decimal symbol to a point and the digit grouping symbol to a comma, and run it again.", f"decimal sign: {d}", "ras")


def higher_by(tif: Path, made: Path, points: int = 400) -> float:
    """How far the terrain that HEC-RAS made stands above the ground it was made from, ft. HEC lists it as a known problem of version 6.4 that a new terrain can come out 1.0 too high."""
    import numpy as np
    import rasterio

    with rasterio.open(tif) as a, rasterio.open(made) as b:
        rng = np.random.default_rng(1)
        at = [a.xy(int(r), int(c)) for r, c in zip(rng.integers(0, a.height, points), rng.integers(0, a.width, points))]
        have, got = (np.array([v[0] for v in f.sample(at, masked=True)], dtype=object) for f in (a, b))
        up = [float(y) - float(x) for x, y in zip(have, got) if x is not np.ma.masked and y is not np.ma.masked and np.isfinite(float(x)) and np.isfinite(float(y)) and abs(float(y)) < 1e5]
    return float(np.median(up)) if len(up) >= 20 else 0.0


def make_terrain(prog: Program, tif: Path, prj: Path, out: Path, say: Callable[[str], None] = lambda s: None) -> Path:
    """The RAS Mapper terrain (Terrain.hdf) from ground elevations in feet, at the height of that ground."""
    _create_terrain(prog, tif, prj, out, say)
    made = out.with_name(f"{out.stem}.{tif.stem}.tif")
    if not made.exists() or abs(up := higher_by(tif, made)) < 0.05:
        return out
    say(f"HEC-RAS {prog.version} made the terrain {up:+.2f} ft off the ground it was given. Making it again with that taken off")
    lower = _shifted(tif, -up)
    try:
        _create_terrain(prog, lower, prj, out, lambda s: None)
        left = higher_by(tif, out.with_name(f"{out.stem}.{lower.stem}.tif"))
    finally:
        lower.unlink(missing_ok=True)
    if abs(left) >= 0.05:
        raise HecError(f"HEC-RAS {prog.version} makes its terrain {left:+.2f} ft off the ground it is given, so every depth would be wrong. HEC lists this as a known problem of version 6.4. "
                       f"Install a newer version from {prog.url}", f"terrain off by {left:+.3f} ft", "ras")
    return out


def _shifted(tif: Path, by: float) -> Path:
    """The same ground, `by` feet higher, beside it."""
    import numpy as np
    import rasterio

    out = tif.with_name(tif.stem + "_moved.tif")
    with rasterio.open(tif) as f:
        z, kind = f.read(1), f.profile
        gone = np.isnan(z) if f.nodata is None or np.isnan(f.nodata) else z == f.nodata
    with rasterio.open(out, "w", **kind) as f:
        f.write(np.where(gone, z, z + by).astype(kind["dtype"]), 1)
    return out


def _create_terrain(prog: Program, tif: Path, prj: Path, out: Path, say: Callable[[str], None]) -> Path:
    _numbers_read_right()
    exe = prog.folder / "RasProcess.exe"
    if not exe.exists():
        raise HecError(f"RasProcess.exe is missing from {prog.folder}. Install HEC-RAS again from {prog.url}")
    out.parent.mkdir(parents=True, exist_ok=True)
    for old in out.parent.glob(out.stem + ".*"):
        take_away(old)
    say("Building the HEC-RAS terrain from the ground elevations")
    cmd = [str(exe), "CreateTerrain", "units=Feet", "stitch=true", f"prj={prj.resolve()}", f"out={out.resolve()}", str(tif.resolve())]
    try:
        r = run_program(cmd, TERRAIN_TIMEOUT_S, cwd=str(prog.folder), env=_env(prog.folder), **QUIET)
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
        r = run_program([str(prog.folder / "RasProcess.exe"), f"-CommandFile={order.resolve()}"], TERRAIN_TIMEOUT_S, cwd=str(prog.folder), env=_env(prog.folder), **QUIET)
    except subprocess.TimeoutExpired:
        raise HecError(f"HEC-RAS did not finish the tables of the mesh in {TERRAIN_TIMEOUT_S // 60} minutes.") from None
    finally:
        order.unlink(missing_ok=True)
    return "\n".join(ln for ln in f"{r.stdout}\n{r.stderr}".splitlines() if ln.strip() and not ln.startswith("PROGRESS="))


def _last(text: str) -> str:
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    return " ".join(lines[-3:])[:400] or "it gave no reason"


def made(prj: Path, number: int) -> list[Path]:
    """What HEC-RAS writes about a plan: the results first, then what it said."""
    plan = prj.with_suffix(f".p{number:02d}")
    return [*(plan.with_name(plan.name + x) for x in (".hdf", ".computeMsgs.txt", ".data_errors.txt", OWN_TABLES, WINDOWS)), prj.with_suffix(f".bco{number:02d}")]


def too_long(took_s: float, timeout_s: float, done: Optional[float], read_s: float) -> str:
    """Why a flood is stopped after this time, or '' if it may go on. done: the share of it that HEC-RAS had computed when its result file was last read, after read_s, if that is known. A small computer, or one with other work beside
    it, can need more than the usual limit for a flood that moves on all the time. At a dam in Georgia such a flood was thrown away after six hours."""
    whole = read_s / done if done else math.inf  # at the pace it has had so far
    if took_s <= timeout_s or whole <= DAY_S and took_s <= 1.25 * whole + STILL_S:  # near the end the file is not read any more
        return ""
    return f"HEC-RAS did not finish the plan in {took_s / 60:.0f} minutes and was stopped." \
        + (f" It had computed {100 * done:.0f}% of the flood, and at that pace all of it would take {whole / 3600:,.0f} hours." if done else "")


def left_open(hdf: Path, now: float, for_s: float) -> bool:
    """HEC-RAS wrote the last of its results so long ago, and it has not closed. At a dam in South Carolina it stood like that until its time was up, and a finished run was thrown away."""
    try:
        return now - hdf.stat().st_mtime > for_s and not verdict(hdf)
    except OSError:  # not there yet
        return False


def compute(prog: Program, prj: Path, number: int, timeout_s: float, say: Callable[[str], None] = lambda s: None) -> Path:
    """Compute one plan. Returns its result file (.p##.hdf); raises HecError with HEC-RAS's own words when it fails."""
    if sys.platform != "win32":
        raise HecError(prog.message())
    plan = prj.with_suffix(f".p{number:02d}")
    hdf = plan.with_name(plan.name + ".hdf")
    _numbers_read_right()
    _fits(prj.parent)
    _line_ends(prj)
    try:
        for old in (*made(prj, number), plan.with_name(plan.name + ".tmp.hdf")):
            take_away(old)
    except PermissionError as e:
        raise held(e, "ras") from None
    env = _env(prog.folder)
    stand_in = _wmic(prj.parent / "wmic")
    if stand_in:
        env["PATH"] = str(stand_in.resolve()) + os.pathsep + env["PATH"]
    t0 = time.time()
    p = subprocess.Popen(_order(prog.folder / "Ras.exe", prj.resolve(), plan.resolve()), cwd=str(prj.parent), env=env)
    ends_with_us(p)
    _to_fast_cores(p, plan.read_text(errors="replace"))
    told, shown = t0, say if isinstance(say, Progress) else None
    tells = "HDF Flush=1" in plan.read_text(errors="replace")  # else its results come in lumps, and nothing new does not mean that it is stuck
    hours, looked, done, moved, asked = plan_hours(plan), t0, None, t0, _Windows(p.pid, plan.with_name(plan.name + WINDOWS))
    read, goes_on, at_end = t0, False, t0
    try:
        while p.poll() is None:
            now = time.time()
            time.sleep(0.2 if now - t0 < OPENING_S else 1.0)
            if asked.terms(say):  # the user is reading
                t0 += time.time() - now
                continue
            _minimize(p.pid)
            stop, late = asked.stopped(), too_long(now - t0, timeout_s, done, read - t0)
            if stop or late or now - at_end > 60:
                at_end = now
                if left_open(hdf, now, 0.0 if stop or late else CLOSES_S):
                    _stop(p)
                    say("HEC-RAS had computed all of it but did not close. OpenEAP closed it and keeps the results")
                    break
            if stop:
                _stop(p)
                raise HecError(f"HEC-RAS stopped and shows a message: {' '.join(stop.split())[:600]}", words(prj, number), "ras")
            if late:
                _stop(p)
                raise HecError(f"{late} Larger cells or a longer computation interval make it faster. {messages(prj, number)}", f"{late}\n{words(prj, number)}", "ras")
            if now - looked > LOOK_EVERY_S and (done or 0.0) < 0.95:  # not at the end, when HEC-RAS renames the file
                looked, before = now, done
                if (share := how_far(plan.with_name(plan.name + ".tmp.hdf"), hours)) is not None:  # HEC-RAS may be writing it just now
                    done, read = share, now
                moved = now if done != before or done is not None and done >= 0.95 else moved
            if now - t0 > timeout_s and not goes_on:
                goes_on = True
                say(f"HEC-RAS has computed this flood for {spent(now - t0)} and is at {100 * done:.0f}%. It moves on, so OpenEAP lets it go on. At this pace it needs {spent((now - t0) * (1 / done - 1))} more")
            if tells and now - moved > STILL_S + (0.25 * (read - t0) / done if (done or 0.0) >= 0.95 else 0.0):  # the last part of a long flood takes its time, and its file is not read any more then
                _stop(p)
                where = "at the very start" if done is None else f"at {100 * done:.0f}% of the run"
                raise HecError(f"HEC-RAS has stood still {where} for {(now - moved) / 60:.0f} minutes and was stopped. {messages(prj, number)}", f"stands still: {where}\n{words(prj, number)}", "ras")
            if shown is not None:
                shown.at(done)
            elif now - told > 60:
                told = now
                say(f"HEC-RAS is still computing, {spent(now - t0)} so far")
    except BaseException:  # also Ctrl+C
        if p.poll() is None:
            _stop(p)
        raise
    why = verdict(hdf)
    if why and asked.ever and not hdf.exists():
        raise HecError("HEC-RAS did not run, because its terms of use were not accepted. Open HEC-RAS once from the Start menu, read them and answer there, then run this again.",
                       "terms of use not accepted", "ras")
    if why:
        raise HecError(f"HEC-RAS did not finish the plan: {why} {messages(prj, number)}", words(prj, number), "ras")
    return hdf


def _to_fast_cores(p: subprocess.Popen, plan: str) -> None:
    """Keep HEC-RAS on the processor's fast cores, unless the plan asks for more than there are. The programs that it starts to compute with are bound by the same. HEC-RAS 6.7 does this by itself."""
    fast, bits = fast_cores()
    asks = re.findall(r"(?m)^UNET D[12] Cores= *(\d+)", plan)  # of a 2D plan the second one counts
    if bits and asks and 0 < int(asks[-1]) <= fast:
        import ctypes

        ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(int(p._handle)), ctypes.c_size_t(bits))


def _line_ends(prj: Path) -> None:
    """HEC-RAS reads its text files only with Windows' line ends; with others it hangs without a word. Some editors and Git change them; this puts them back."""
    for f in prj.parent.glob(prj.stem + ".*"):
        if re.fullmatch(r"\.(prj|rasmap|[pgufq]\d\d)", f.suffix) and b"\n" in (was := f.read_bytes()) and (now := re.sub(rb"\r*\n", b"\r\n", was)) != was:
            f.write_bytes(now)


def _fits(folder: Path) -> None:
    """Parts of HEC-RAS cannot open a file whose whole path is longer than Windows' old limit, and then say something misleading, such as that the
    terrain does not cover the model."""
    from . import kept_runs, kept_tables

    longest = max((str(f.resolve()) for d in folder.iterdir() if d.name not in (kept_runs.FOLDER, kept_tables.FOLDER) for f in (d, *d.rglob("*"))), key=len, default="")
    if len(longest) > MAX_PATH:
        raise HecError(f"The model's folder has too long a path for HEC-RAS: {len(longest)} characters for {Path(longest).name}, {MAX_PATH} at most. Move the project to a "
                       "shorter place, such as C:\\Dams\\Name, and run it again.", f"path too long: {len(longest)}", "ras")


class _Windows:
    """The message windows of the HEC-RAS that was started here. Nobody sees them, so OpenEAP reads them; those that keep HEC-RAS waiting end the run."""

    EVERY_S, STAYS_S = 2.0, 3.0

    def __init__(self, pid: int, notes: Path):
        self.pid, self.notes, self.looked, self.open, self.said, self.asks, self.ever = pid, notes, 0.0, {}, set(), False, False

    def _look(self) -> list[dict]:
        now = time.time()
        if now - self.looked < self.EVERY_S:
            return []
        self.looked = now
        found = dialogs.boxes(self.pid)
        for b in found:
            if b["kind"] != dialogs.TERMS and (w := dialogs.words(b)) not in self.said:
                self.said.add(w)
                with self.notes.open("a", encoding="utf-8") as f:
                    f.write(w + "\n\n")
        self.asks = any(b["kind"] == dialogs.TERMS for b in found)
        stops = {dialogs.words(b) for b in found if b["kind"] in dialogs.STOPS}
        self.open = {w: self.open.get(w, now) for w in stops}
        return found

    def terms(self, say: Callable[[str], None]) -> bool:
        """HEC-RAS asks for its terms of use, which only the user can accept. It does so once, the first time it is ever started."""
        before = self.asks
        self._look()
        if self.asks and not before:
            self.ever = True
            _show(self.pid)
            say("HEC-RAS asks you to accept its terms of use, because it was never opened on this computer. Read them in its window and answer there. OpenEAP waits")
        return self.asks

    def stopped(self) -> str:
        """The words of a window that has kept HEC-RAS waiting for a while."""
        return next((w for w, since in self.open.items() if time.time() - since > self.STAYS_S), "")


def _show(pid: int) -> None:
    _windows(pid, lambda user, window, kind: user.ShowWindowAsync(window, SHOW) if user.IsIconic(window) else None)


def _minimize(pid: int) -> None:
    """Put the windows of the HEC-RAS that was started here on the taskbar. It opens them in front, where they would catch what the user types into
    another program. A message box stays, because someone has to answer it."""
    _windows(pid, lambda user, window, kind: user.ShowWindowAsync(window, SHOW_MINIMIZED) if kind != MESSAGE_BOX and not user.IsIconic(window) else None)


def _windows(pid: int, do: Callable) -> None:
    """do(user32, window, its class) for every visible window of the process."""
    import ctypes
    from ctypes import wintypes

    user = ctypes.windll.user32
    kind = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def each(window, _):
        owner, name = wintypes.DWORD(), ctypes.create_unicode_buffer(64)
        user.GetWindowThreadProcessId(window, ctypes.byref(owner))
        if owner.value == pid and user.IsWindowVisible(window):
            user.GetClassNameW(window, name, 64)
            do(user, window, name.value)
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
        with h5py.File(hdf, "r", locking=False) as f:  # HEC-RAS may still hold it
            s = f.get("Results/Unsteady/Summary")
            if (still := f.get("Results/Steady/Summary")) is not None and s is None:  # a steady plan (fema_check)
                s = still
            if s is None:  # a version could write the levels of a steady plan and no summary
                return "" if STEADY_LEVELS in f else "the result file holds no unsteady results."
            sol = s.attrs.get("Solution", b"")
            sol = sol.decode() if isinstance(sol, bytes) else str(sol)
            return "" if "success" in sol.lower() else f"{sol or 'the solution did not finish'}."
    except OSError as e:
        return f"the result file cannot be read ({e})."


def words(prj: Path, number: int) -> str:
    """Everything HEC-RAS said about the last run of a plan: its message windows, what it found wrong with the data, its computation messages and log."""
    plan = prj.with_suffix(f".p{number:02d}")
    said = [f.read_text(encoding=e, errors="replace") for x, e in ((WINDOWS, "utf-8"), (".data_errors.txt", "cp1252"), (".computeMsgs.txt", "cp1252"), (".comp_msgs.txt", "cp1252"), (OWN_TABLES, "cp1252"))
            if (f := plan.with_name(plan.name + x)).exists()]
    if plan.with_name(plan.name + ".data_errors.txt").exists():
        said.insert(0, "HEC-RAS refused the data:")
    hdf = plan.with_name(plan.name + ".hdf")
    said.append(_hdf_messages(hdf))
    if why := verdict(hdf):
        said.append(why)
    return "\n".join(x.replace("\r\n", "\n") for x in said if x.strip())


def messages(prj: Path, number: int) -> str:
    """The error lines of the run, from HEC-RAS's message files."""
    text = ""
    refused = prj.with_suffix(f".p{number:02d}.data_errors.txt")  # what HEC-RAS found wrong with the data before computing anything
    if refused.exists():
        return "It refused the data: " + " | ".join(x.strip(" -") for x in refused.read_text(errors="replace").splitlines() if x.strip(" -"))[:600]
    for f in (prj.with_suffix(f".p{number:02d}.computeMsgs.txt"), prj.with_suffix(f".bco{number:02d}"), prj.with_suffix(f".p{number:02d}.comp_msgs.txt")):
        if f.exists():
            text += f.read_text(errors="replace") + "\n"
    text += _hdf_messages(prj.with_suffix(f".p{number:02d}.hdf")).replace("\r\n", "\n")  # why it refused a road or bridge in the 2D area stands only here
    table = re.compile(r"(percent|volume|wsel|flow|accounting|minimum|maximum)\s+error|error\s+(percent|in|\()|\berror\b[\s\d.%-]*$", re.I)  # the headings of its error tables
    text = re.sub(r"(ERROR with Connection\(s\)|An error occurred while reading 2D bridge)\s+(\S[^\n]*)\s+(\S[^\n]*)", lambda m: " ".join(x.strip() for x in m.groups()), text)
    text = re.sub(r"(For the SA Connection)\s+(\S[^\n]*?)\s*\n\s*(between[^\n]*)\n([^\n]*error with the model data[^\n]*\n(?:[^\n]*\S[^\n]*\n){1,4})", lambda m: " ".join(" ".join(m.groups()).split()) + "\n", text)
    bad = [ln.strip() for ln in text.splitlines() if re.search(r"error|unstable|abort|fail|not found|invalid", ln, re.I) and not table.search(ln.strip())]
    bad = [x for x in bad if not re.match(r"HDF5-DIAG|HDF_ERROR|#\d+:|major:|minor:", x)] or bad  # what the file library says after it, about a geometry that was never written
    bad = [x for x in bad if "edge lines have self intersections" not in x] or bad  # about its map of the cross sections alone, and it stood in front of what stopped the run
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
