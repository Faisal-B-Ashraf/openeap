"""HEC-RAS's tables of a 1D model, kept from one run to the next.

Before a flood HEC-RAS works out how much water every road lets past. That takes 22 seconds for a closed road on an ordinary
computer, so minutes in a valley with many of them. HEC-RAS knows a geometry by the time of its file, and a model that OpenEAP
writes again gets a new time, also where only the computation interval or a flow is another one. So the geometry of a run that
went through is kept, and put back when the same one comes again.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
from pathlib import Path

FOLDER, KEEP = "tables", 10  # beside the model; so many geometries, those of the first looks among them


def files(prj: Path, number: int) -> list[Path]:
    """number: of the geometry. A flood can have its own one, see falls.py."""
    return [prj.with_suffix(f".g{number:02d}{x}") for x in ("", ".hdf")]


def mark(prj: Path, number: int = 1) -> str:
    """The same for every file with the same geometry and version of HEC-RAS, whenever it was written."""
    return hashlib.sha256(re.sub(rb"(?m)^\w+ Last Edited Time=[^\n]*\n", b"", files(prj, number)[0].read_bytes())).hexdigest()[:16]


def _place(prj: Path, number: int) -> list[Path]:
    at = prj.parent / FOLDER / mark(prj, number)
    return [at / f.name for f in files(prj, number)]


def have(prj: Path, number: int = 1) -> bool:
    """Whether HEC-RAS will find its tables for the geometry that is written there."""
    try:
        return all(f.exists() for f in _place(prj, number))
    except OSError:
        return False


def take(prj: Path, number: int = 1) -> bool:
    """Put the tables of an earlier run with the same geometry beside the model, with the times that HEC-RAS knows them by."""
    try:
        if not have(prj, number):
            return False
        kept, here = _place(prj, number), files(prj, number)
        if not here[1].exists() or abs(here[0].stat().st_mtime - kept[0].stat().st_mtime) > 1.0:
            for a, b in zip(kept[::-1], here[::-1]):
                shutil.copy2(a, b)
        os.utime(kept[0].parent)
        return True
    except OSError:  # HEC-RAS then works them out again
        return False


def keep(prj: Path, number: int = 1) -> None:
    """After a run that went through: its geometry for the next one."""
    try:
        if have(prj, number):
            return
        at = _place(prj, number)[0].parent
        new = at.with_name("new")
        shutil.rmtree(new, ignore_errors=True)
        new.mkdir(parents=True)
        for x in files(prj, number):
            shutil.copy2(x, new)
        shutil.rmtree(at, ignore_errors=True)
        new.rename(at)
        for old in sorted((d for d in at.parent.iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime)[:-KEEP]:
            shutil.rmtree(old, ignore_errors=True)
    except OSError:  # no room, or a file that another program has open: the next run takes longer, and nothing else
        pass
