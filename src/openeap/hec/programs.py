"""Find HEC-HMS and HEC-RAS on this computer.

OpenEAP runs both programs itself, so both must be installed. They are free, from the USACE Hydrologic Engineering
Center. This module finds them (an environment variable, the usual install folders, then the Windows registry), says
which versions there are, and gives the official download page when one is missing.
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

HMS_URL = "https://www.hec.usace.army.mil/software/hec-hms/downloads.aspx"
RAS_URL = "https://www.hec.usace.army.mil/software/hec-ras/download.aspx"
MIN_HMS = (4, 4)  # first version with the script interface OpenEAP uses
MIN_RAS = (6, 0)  # first version that runs a plan from the command line


@dataclass
class Program:
    name: str  # HEC-HMS / HEC-RAS
    url: str
    env: str  # environment variable that points at another install folder
    minimum: tuple[int, ...]
    folder: Optional[Path] = None
    version: str = ""
    others: list[str] = field(default_factory=list)  # other versions found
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
            more = f" (also installed: {', '.join(self.others)})" if self.others else ""
            return f"{self.name} {self.version} found in {self.folder}{more}."
        if self.found:
            return f"{self.name} {self.version} is too old for OpenEAP to run: it needs {least} or later. Get it from {self.url}"
        if self.windows_only and sys.platform != "win32":
            return f"{self.name} runs on Windows only. Run OpenEAP on a Windows computer with it installed ({self.url})."
        return (f"{self.name} is not installed on this computer. OpenEAP runs it for you, so install it first (free, {least} or "
                f"later): {self.url}. If it is in an unusual folder, set {self.env} to that folder.")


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
    return p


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
