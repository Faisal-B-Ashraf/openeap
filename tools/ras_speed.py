"""How long HEC-RAS needs for one plan on this computer, as the plan is and with settings that do not change the flood.

    python tools/ras_speed.py <folder of a HEC-RAS model> [--plan 1] [--hours 1] [--only "4 cores" ...]

The model is copied to a folder of its own first, so nothing in the project changes. Every run computes only the first hours of the plan. What it prints is meant for
hec/timing.py and for the number of processor cores that OpenEAP suggests.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import h5py
import numpy as np

from openeap.hec import dialogs, ras_run
from openeap.hec.programs import fast_cores, find_ras

RESULTS = re.compile(r"\.(p\d\d\.(tmp\.)?hdf|dss|best|b\d\d|bco\d\d|ic\.o\d\d|x\d\d|c\d\d)$|computeMsgs|_errors\.txt$", re.I)  # what HEC-RAS writes again by itself
WAYS = {  # lines of the plan file
    "as it is": {},
    "1 core": {"UNET D2 Cores": " 1 "},
    "2 cores": {"UNET D2 Cores": " 2 "},
    "4 cores": {"UNET D2 Cores": " 4 "},
    "6 cores": {"UNET D2 Cores": " 6 "},
    "all cores": {"UNET D2 Cores": " 0 "},
    "no flush": {"HDF Flush": "0"},
    "fewer outputs": {"Output Interval": "5MIN", "Instantaneous Interval": "10MIN", "Mapping Interval": "10MIN"},  # HEC-RAS refuses hydrographs farther apart than its own tables
    "4 cores, no flush": {"UNET D2 Cores": " 4 ", "HDF Flush": "0"},
    "4 cores, fast ones only": {"UNET D2 Cores": " 4 "},
    "4 cores, full speed": {"UNET D2 Cores": " 4 "},
    "1 core, a fast one": {"UNET D2 Cores": " 1 "},
}


def processor() -> str:
    """The processor's name, its cores and what Windows makes of them."""
    said = f"{platform.processor()}, {os.cpu_count()} logical processors"
    if sys.platform == "win32":
        ask = "Get-CimInstance Win32_Processor | ForEach-Object { \"$($_.Name), $($_.NumberOfCores) cores, $($_.NumberOfLogicalProcessors) logical processors\" }"
        try:
            said = subprocess.run(["powershell", "-NoProfile", "-Command", ask], capture_output=True, text=True, timeout=60).stdout.strip() or said
        except (OSError, subprocess.SubprocessError):
            pass
    return said


def plugged_in() -> str:
    """On battery Windows slows programs whose windows are not in front."""
    told = (ctypes.c_ubyte * 12)()
    return {0: "on battery", 1: "plugged in"}.get(told[0], "") if sys.platform == "win32" and ctypes.windll.kernel32.GetSystemPowerStatus(told) else ""


def bind(bits: int) -> None:
    """Keep this program, and every one that it starts, on some of the logical processors."""
    if sys.platform == "win32" and bits:
        ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t(bits))


def full_speed(over: threading.Event) -> None:
    """Ask Windows not to slow the programs that this one starts, as it does with those whose windows are not in front, on battery most of all."""
    if sys.platform != "win32":
        return
    kernel, state, asked = ctypes.WinDLL("kernel32"), (ctypes.c_ulong * 3)(1, 1, 0), set()  # PROCESS_POWER_THROTTLING_STATE: version 1, about the execution speed, no slowing
    kernel.OpenProcess.restype = ctypes.c_void_p
    while not over.wait(0.3):
        for pid in dialogs._family(os.getpid()) - asked:
            asked.add(pid)
            if h := ctypes.c_void_p(kernel.OpenProcess(0x0200, False, pid)):  # PROCESS_SET_INFORMATION
                kernel.SetProcessInformation(h, 4, ctypes.byref(state), ctypes.sizeof(state))  # 4: ProcessPowerThrottling
                kernel.CloseHandle(h)


def plan_text(text: str, hours: float, lines: dict[str, str]) -> str:
    """The plan file for the first hours only, with some lines changed."""
    a, b, c, d = re.search(r"(?m)^Simulation Date=(\w+),(\w+),(\w+),(\w+)", text).groups()
    begin, end = (datetime.strptime(f"{x} {y}", "%d%b%Y %H%M") for x, y in ((a, b), (c, d)))
    end = min(end, begin + timedelta(hours=hours))
    text = re.sub(r"(?m)^Simulation Date=.*?(\r?)$", lambda m: f"Simulation Date={a},{b},{end:%d%b%Y},{end:%H%M}".upper().replace("SIMULATION DATE", "Simulation Date") + m[1], text)
    for k, x in lines.items():
        text, n = re.subn(rf"(?m)^{re.escape(k)}=.*?(\r?)$", lambda m: f"{k}={x}{m[1]}", text)
        if not n:
            raise SystemExit(f"The plan has no line {k}=")
    return text


def read(hdf: Path) -> tuple[str, str, np.ndarray]:
    """(the time HEC-RAS names for the flood itself, steps and iterations, the highest water by cell or cross section)"""
    with h5py.File(hdf, "r") as f:
        t = f["Results/Summary/Compute Messages (text)"][()]
        t = t[0] if isinstance(t, np.ndarray) else t
        m = re.search(r"Unsteady Flow Computations\s+([\d:<]+)", t.decode(errors="replace") if isinstance(t, bytes) else str(t))
        out = f["Results/Unsteady/Output/Output Blocks"]
        steps = out.get("Computation Block/2D Global/2D Iterations")
        areas = out["Base Output/Summary Output"].get("2D Flow Areas")
        top = np.concatenate([areas[a]["Maximum Water Surface"][0] for a in areas]) if areas is not None else out["Base Output/Unsteady Time Series/Cross Sections/Water Surface"][()].max(axis=0)
        often = f"{len(steps)} steps of {steps[:, 0].mean():.1f} inner and {steps[:, 1].mean():.1f} outer iterations" if steps is not None else ""
        return m[1] if m else "?", often, top


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ask.add_argument("model", type=Path)
    ask.add_argument("--plan", type=int, default=1)
    ask.add_argument("--hours", type=float, default=1.0)
    ask.add_argument("--only", nargs="*", choices=list(WAYS), default=list(WAYS))
    told = ask.parse_args()
    prog, (fast, bits), every = find_ras(), fast_cores(), (1 << (os.cpu_count() or 1)) - 1
    ras_run._to_fast_cores = lambda *_: None  # here the way chooses the cores, and not OpenEAP
    print(f"{processor()}, {fast} fast ones ({bits:b}), {plugged_in()}\nHEC-RAS {prog.version}, {told.model.name}, plan {told.plan}, {told.hours:g} hours of flood", flush=True)
    with tempfile.TemporaryDirectory(prefix="openeap-speed-", ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp) / "model"
        shutil.copytree(told.model, folder, ignore=lambda at, names: [n for n in names if RESULTS.search(n) or n == "ground_ft.tif"])
        prj = next(p for p in folder.glob("*.prj") if p.read_text(errors="replace").startswith("Proj Title"))
        plan = prj.with_suffix(f".p{told.plan:02d}")
        was, first = plan.read_bytes().decode("cp1252"), None
        for way in told.only:
            plan.write_bytes(plan_text(was, told.hours, WAYS[way]).encode("cp1252"))
            bind(bits if "fast" in way else every)
            over = threading.Event()
            if "full speed" in way:
                threading.Thread(target=full_speed, args=(over,), daemon=True).start()
            t = time.time()
            try:
                named, steps, top = read(ras_run.compute(prog, prj, told.plan, 3 * 3600.0))
            except Exception as e:  # noqa: BLE001 (the next one may still run)
                print(f"{way:23s} {type(e).__name__}: {e}", flush=True)
                continue
            finally:
                over.set()
            wall, first = time.time() - t, top if first is None else first
            print(f"{way:23s} {wall:6.0f} s, the flood itself {named} by HEC-RAS, {steps}, {len(top):,} cells or cross sections, water within {np.nanmax(np.abs(top - first)):.3f} ft of the first run", flush=True)


if __name__ == "__main__":
    main()
