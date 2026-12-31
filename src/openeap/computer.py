"""What OpenEAP asks of the computer it runs on: to stay awake, when it was started, whether a program of a while ago still runs, that HEC-RAS ends with OpenEAP, who has a file open, and how much room its disks have.

Windows 11 puts a computer that nobody touches to sleep after 5 to 15 minutes, also when it is plugged in (Power settings in Windows 11, support.microsoft.com), and programs stand still until
somebody comes back. A flood in HEC-RAS takes longer than that. A program at work may ask Windows to wait: plugged in it waits as long as it is asked to, on battery five minutes at most (Prepare
software for modern standby, learn.microsoft.com). A closed lid and the power button still put it to sleep, and the screen may turn off.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

CONTINUOUS, SYSTEM = 0x80000000, 0x00000001  # ES_CONTINUOUS and ES_SYSTEM_REQUIRED of SetThreadExecutionState
MAY_ASK, RUNS = 0x1000, 259  # PROCESS_QUERY_LIMITED_INFORMATION and STILL_ACTIVE
TO_1970 = 11644473600  # Windows counts from 1601
ENDS_WITH_JOB, LIMITS = 0x2000, 9  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE and JobObjectExtendedLimitInformation
MORE_DATA = 234  # ERROR_MORE_DATA
FULL_MB = 200.0  # with less free room than that a run is likely to stop at a file that it can't write to the end

_job: list[int] = []  # what is started here belongs to it, and Windows closes it with OpenEAP


def _windows() -> Any:
    import ctypes

    k = ctypes.WinDLL("kernel32")
    k.SetThreadExecutionState.argtypes, k.SetThreadExecutionState.restype = [ctypes.c_uint], ctypes.c_uint
    k.GetTickCount64.restype = ctypes.c_ulonglong
    k.OpenProcess.argtypes, k.OpenProcess.restype = [ctypes.c_uint, ctypes.c_int, ctypes.c_uint], ctypes.c_void_p
    k.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    k.GetProcessTimes.argtypes = [ctypes.c_void_p] * 5
    k.CloseHandle.argtypes = [ctypes.c_void_p]
    k.CreateJobObjectW.argtypes, k.CreateJobObjectW.restype = [ctypes.c_void_p, ctypes.c_wchar_p], ctypes.c_void_p
    k.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint]
    k.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    return k


@contextmanager
def awake() -> Iterator[None]:
    """In here Windows does not go to sleep by itself. It ends with the block, or with the program. As a decorator: while the function works."""
    if sys.platform != "win32":
        yield
        return
    ask = _windows().SetThreadExecutionState
    before = ask(CONTINUOUS | SYSTEM)  # what was asked for until now; 0 where Windows refuses
    try:
        yield
    finally:
        ask(before or CONTINUOUS)


def started() -> float:
    """When the computer was started, as time.time() counts. 0 where nothing tells it."""
    if sys.platform == "win32":
        return time.time() - _windows().GetTickCount64() / 1000
    try:
        return time.time() - float(Path("/proc/uptime").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return 0.0


def born(pid: int) -> float:
    """When the program with this number was started, 0 if there is none. After a restart of the computer another program can have the number of an old one."""
    if sys.platform != "win32":
        try:
            r = subprocess.run(["ps", "-o", "stat=,etime=", "-p", str(pid)], capture_output=True, text=True).stdout.split()  # etime: 2-03:04:05, 03:04:05 or 04:05
            days, _, clock = r[1].rpartition("-")
            took = sum(int(x) * 60 ** k for k, x in enumerate(reversed(clock.split(":")))) + 86400 * int(days or 0)
            return 0.0 if r[0].startswith("Z") else time.time() - took
        except (OSError, ValueError, IndexError):
            return 0.0
    import ctypes

    k = _windows()
    h = k.OpenProcess(MAY_ASK, 0, pid)
    if not h:
        return 0.0
    try:
        code, times = ctypes.c_uint(), [ctypes.c_ulonglong() for _ in range(4)]
        ok = k.GetExitCodeProcess(h, ctypes.byref(code)) and code.value == RUNS and k.GetProcessTimes(h, *map(ctypes.byref, times))
        return times[0].value / 1e7 - TO_1970 if ok else 0.0
    finally:
        k.CloseHandle(h)


def ends_with_us(p: subprocess.Popen) -> None:
    """A program started here, and all that it starts, ends when OpenEAP ends, however that comes: its window closed, the run stopped, Python gone. Else HEC-RAS goes on computing for nobody, for an
    hour perhaps, and holds the model's files, and the next start cannot write them (Job Objects, learn.microsoft.com)."""
    if sys.platform != "win32":
        return
    import ctypes

    k = _windows()
    if not _job:
        limits = (ctypes.c_ulonglong * 18)()  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION: two times, then the flags
        limits[2] = ENDS_WITH_JOB
        job = k.CreateJobObjectW(None, None)
        if not job or not k.SetInformationJobObject(job, LIMITS, limits, ctypes.sizeof(limits)):
            return
        _job.append(job)
    k.AssignProcessToJobObject(_job[0], int(p._handle))


def run(cmd: list[str], timeout: Optional[float] = None, **how: Any) -> subprocess.CompletedProcess:
    """subprocess.run for a program that ends with OpenEAP, with what it prints as text."""
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace", **how) as p:
        ends_with_us(p)
        try:
            out, err = p.communicate(timeout=timeout)
        except BaseException:  # too late, or Ctrl+C
            p.kill()
            raise
    return subprocess.CompletedProcess(cmd, p.returncode, out or "", err or "")


def who_has(path: Path) -> list[str]:
    """The programs that have a file open, as Windows names them ("Microsoft Word"), without OpenEAP itself. Empty where nobody has it open or nothing tells (Restart Manager, learn.microsoft.com)."""
    if sys.platform != "win32":
        return []
    import ctypes
    from ctypes import wintypes

    class Program(ctypes.Structure):  # RM_PROCESS_INFO
        _fields_ = [("pid", wintypes.DWORD), ("born", wintypes.DWORD * 2), ("name", wintypes.WCHAR * 256), ("service", wintypes.WCHAR * 64), ("kind", ctypes.c_int), ("status", wintypes.DWORD),
                    ("session", wintypes.DWORD), ("restarts", wintypes.BOOL)]

    try:
        rm, at = ctypes.WinDLL("rstrtmgr"), wintypes.DWORD()
        if rm.RmStartSession(ctypes.byref(at), 0, ctypes.create_unicode_buffer(33)):
            return []
        try:
            file, need, have, why, found = (wintypes.LPCWSTR * 1)(str(path)), wintypes.UINT(), wintypes.UINT(20), wintypes.DWORD(), (Program * 20)()
            if rm.RmRegisterResources(at, 1, file, 0, None, 0, None) or rm.RmGetList(at, ctypes.byref(need), ctypes.byref(have), found, ctypes.byref(why)) not in (0, MORE_DATA):
                return []
            return sorted({x.name for x in found[:min(have.value, 20)] if x.name and x.pid != os.getpid()})
        finally:
            rm.RmEndSession(at)
    except (OSError, AttributeError, ValueError):
        return []


def room(*places: str | Path) -> tuple[float, Path]:
    """The free room, in MB, on the fullest of the disks that these places are on, and the place there. One that does not exist counts by the folder that it would be in. The folder for passing files belongs to them always."""
    least = math.inf, Path.cwd()
    for x in (*places, Path.cwd(), tempfile.gettempdir()):
        try:
            p = Path(x).absolute()
            at = next(q for q in (p, *p.parents) if q.exists())
            free = shutil.disk_usage(at).free / 1e6
        except (OSError, ValueError, StopIteration):  # no path at all, or a disk that is gone
            continue
        if free < least[0]:
            least = free, at
    return least


def full(*places: str | Path) -> str:
    """Said where one of these disks has hardly any room left, else nothing."""
    mb, at = room(*places)
    return f"The disk with {at} is full: {max(mb, 0.0):,.0f} MB of it are free." if mb < FULL_MB else ""


__all__ = ["awake", "born", "ends_with_us", "full", "room", "run", "started", "who_has"]
