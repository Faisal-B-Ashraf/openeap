"""Find HEC-HMS and HEC-RAS on this computer.

OpenEAP runs both programs itself, so both must be installed. They are free, from the USACE Hydrologic Engineering
Center. This module finds them (an environment variable, the usual install folders, then the Windows registry), says
which versions there are, and gives the official download page when one is missing.
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable, Optional

HMS_URL = "https://www.hec.usace.army.mil/software/hec-hms/downloads.aspx"
RAS_URL = "https://www.hec.usace.army.mil/software/hec-ras/download.aspx"
MIN_HMS = (4, 4)  # first version with the script interface OpenEAP uses
MIN_RAS = (6, 0)  # first version that runs a plan from the command line
JUMPS_1D = (6, 7)  # HEC-RAS 7 and the test versions that it grew out of, 6.7 Beta (HEC's release notes of 7.0): in 1D they can lose a dam failure once the lake has run empty, see suited


@dataclass
class Program:
    name: str  # HEC-HMS / HEC-RAS
    url: str
    env: str  # environment variable that points at another install folder
    minimum: tuple[int, ...]
    folder: Optional[Path] = None
    version: str = ""
    others: list[str] = field(default_factory=list)  # other versions found
    places: dict[str, Path] = field(default_factory=dict)  # each version that was found and its folder
    windows_only: bool = False

    @property
    def found(self) -> bool:
        return self.folder is not None

    @property
    def usable(self) -> bool:
        return self.found and (not self.version or version_key(self.version) >= self.minimum)

    def message(self) -> str:
        least = ".".join(map(str, self.minimum))
        if self.usable:
            calm = suited(self, "1d").version
            more = f" (also installed: {', '.join(self.others)}{f'. OpenEAP takes {calm} for 1D' if calm != self.version else ''})" if self.others else ""
            return f"{self.name} {self.version} found in {self.folder}{more}."
        if self.found:
            return f"{self.name} {self.version} is too old for OpenEAP to run: it needs {least} or later. Get it from {self.url}"
        if self.windows_only and sys.platform != "win32":
            return f"{self.name} runs on Windows only. Run OpenEAP on a Windows computer with it installed ({self.url})."
        ras = self.name == "HEC-RAS"
        not_this = ", but not HEC-RAS 2025, which is another program" if ras else ""
        return (f"{self.name} is not installed on this computer. OpenEAP runs it for you, so install it first (free, {least} or "
                f"later{not_this}): {self.url}.{' For a 1D model take 6.6, among the older versions there, and not 7.' if ras else ''} If it is in an unusual folder, set {self.env} to that folder.")


def fast_cores() -> tuple[int, int]:
    """(how many of the processor's cores are fast ones, a bit for each logical processor that belongs to them), as Windows tells it. The second is 0 when all cores are alike, both where nothing is known.

    Many processors have slow cores beside the fast ones. HEC-RAS splits every step of a 2D run evenly among all cores and waits for the last one. HEC-RAS 6.7 keeps to the fast ones by itself, and HEC
    says of the older ones that Windows may place them on slow cores, where they never should run (User's Manual 7.0, Parallelization CPU Affinity)."""
    if sys.platform != "win32":
        return 0, 0
    import ctypes

    ask, size = ctypes.windll.kernel32.GetLogicalProcessorInformationEx, ctypes.c_ulong(0)
    ask(0, None, ctypes.byref(size))  # 0: one record for each core. The first call tells how long they are
    told = ctypes.create_string_buffer(max(size.value, 1))
    return _fastest(told.raw[: size.value]) if ask(0, told, ctypes.byref(size)) else (0, 0)


def _fastest(told: bytes) -> tuple[int, int]:
    """Reads SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX: what a record is about (4 bytes), its length (4), flags (1), the core's class (1), 20 not used, number of groups (2), then the core's logical processors
    (8, a bit for each) and their group (2)."""
    number = lambda at, n: int.from_bytes(told[at:at + n], "little")  # noqa: E731
    cores, at = [], 0
    while at + 42 <= len(told) and number(at + 4, 4):
        cores.append((told[at + 9], number(at + 32, 8), number(at + 40, 2)))
        at += number(at + 4, 4)
    fast = [c for c in cores if c[0] == max(cores)[0]]
    alike = len(fast) == len(cores) or any(group for _, _, group in cores)
    return len(fast), 0 if alike else sum(bits for _, bits, _ in fast)


def version_key(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v)[:3])


def _pick(p: Program, folders: Iterable[Path], exe: tuple[str, ...]) -> Program:
    found: dict[str, Path] = {}
    for f in folders:
        try:
            if any((f / e).exists() for e in exe):
                m = re.search(r"\d+(?:\.\d+)+", f.name) or re.search(r"\d+(?:\.\d+)+", str(f))
                found.setdefault(m.group(0) if m else "", f)
        except OSError:
            continue
    if found:
        best = max(found, key=version_key)
        p.folder, p.version = found[best], best
        p.others = sorted((v for v in found if v and v != best), key=version_key, reverse=True)
        p.places = {v: f for v, f in found.items() if v}
    return p


def suited(p: Program, method: str) -> Program:
    """The version for this model, where more than one is installed: the newest, but for a 1D model with HEC-RAS the newest before 7 and its test versions 6.7.

    HEC-RAS 7.0.1 lets the flow at a breach jump from step to step once the lake has run empty and the water below the dam stands almost as high as in it. In OpenEAP's trials (December 2026) that broke
    off floods which 6.6 went through with the same files. In 2D both gave the same in the valley of the self-test."""
    if method != "1d" or p.name != "HEC-RAS" or version_key(p.version) < JUMPS_1D:
        return p
    before = [v for v in p.others if v in p.places and MIN_RAS <= version_key(v) < JUMPS_1D]
    if not before:
        return p
    best = max(before, key=version_key)
    return replace(p, folder=p.places[best], version=best, others=[p.version, *(v for v in p.others if v != best)])


def _program_files() -> list[Path]:
    out = []
    for k in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"):
        v = os.environ.get(k)
        if v and Path(v) not in out:
            out.append(Path(v))
    return out


def _children(folder: Path) -> list[Path]:
    try:
        return [x for x in folder.iterdir() if x.is_dir()]
    except OSError:
        return []


def _registry(word: str) -> list[Path]:
    """Install folders in the Windows list of installed programs whose name holds `word`."""
    if sys.platform != "win32":
        return []
    import winreg

    out = []
    base = r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"
    for root, view in ((winreg.HKEY_LOCAL_MACHINE, winreg.KEY_WOW64_64KEY), (winreg.HKEY_LOCAL_MACHINE, winreg.KEY_WOW64_32KEY),
                       (winreg.HKEY_CURRENT_USER, 0)):
        try:
            with winreg.OpenKey(root, base, 0, winreg.KEY_READ | view) as k:
                for i in range(winreg.QueryInfoKey(k)[0]):
                    try:
                        with winreg.OpenKey(k, winreg.EnumKey(k, i)) as s:
                            if word in str(winreg.QueryValueEx(s, "DisplayName")[0]).upper():
                                loc = str(winreg.QueryValueEx(s, "InstallLocation")[0]).strip('" ')
                                if loc:
                                    out.append(Path(loc))
                    except OSError:
                        continue
        except OSError:
            continue
    return out


def find_hms() -> Program:
    p = Program("HEC-HMS", HMS_URL, "OPENEAP_HMS", MIN_HMS)
    exe = ("HEC-HMS.exe", "HEC-HMS.cmd", "hec-hms.sh")
    own = os.environ.get(p.env)
    if own:
        return _pick(p, [Path(own)], exe)
    folders = [c for b in _program_files() for c in _children(b / "HEC" / "HEC-HMS")] + _registry("HEC-HMS")
    if sys.platform != "win32":
        folders += [c for b in (Path.home(), Path("/opt"), Path("/usr/local")) for c in _children(b) if "HEC-HMS" in c.name.upper()]
    return _pick(p, folders, exe)


def find_ras() -> Program:
    p = Program("HEC-RAS", RAS_URL, "OPENEAP_RAS", MIN_RAS, windows_only=True)
    own = os.environ.get(p.env)
    if own:
        return _pick(p, [Path(own)], ("Ras.exe",))
    return _pick(p, [c for b in _program_files() for c in _children(b / "HEC" / "HEC-RAS")] + _registry("HEC-RAS"), ("Ras.exe",))


def find_all() -> list[Program]:
    return [find_hms(), find_ras()]
