"""Floods that HEC-RAS has finished, kept for the next run.

A flood in 2D can take HEC-RAS an hour, and a computer restarts for its updates when nobody looks. OpenEAP writes the whole model again at every run, the same to the last digit where nothing has
changed. So what HEC-RAS made of a flood is kept under the content of everything it was given for it. When the same comes again, it is taken and not computed: after a run that was cut off, and
after a change that only touches another flood. With one other digit in the files, or another version of HEC-RAS, the flood is computed. Results that can't be read are never kept.

Another version of OpenEAP that writes the same files takes the floods of the one before: HEC-RAS makes the same of them, whoever wrote them. Up to 0.14.1 OpenEAP counted its own version in, so after every
update all floods were computed again.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from .. import progress
from ..plain import read_kept, take_away, write_text
from . import ras_cover, ras_files, ras_run

FOLDER, HERE = "finished", "here.json"  # beside the model; here.json: which floods the results in the model's own folder are
KEEP, MOST_GB, ROOM_GB = 16, 4.0, 3.0  # so many floods, the first looks among them, so much of the disk, and none where less than that is free
WAY = 1  # one more when OpenEAP has HEC-RAS compute the same files in another way and the floods of the old way should not be taken any more
COUNTED_IN = ("0.14.1", "0.14.0", "0.13.0")  # these versions of OpenEAP kept their floods under their own number
GB = 1024 ** 3
WRITTEN = re.compile(rb"(?m)^(?:\w+ Last Edited |Storage Area 2D PointsPerimeter)Time=[^\n]*\n")  # the lines of a geometry file that say when it was written


def _given(prj: Path, number: int) -> Iterator[bytes]:
    """All that HEC-RAS reads for a plan and OpenEAP wrote, without the times of writing it."""
    plan, by_cover = prj.with_suffix(f".p{number:02d}").read_bytes(), False
    yield plan
    for file in re.findall(rb"(?m)^(?:Geom|Flow) File=(\w+)", plan):
        text = prj.with_suffix(f".{file.decode()}").read_bytes()
        yield WRITTEN.sub(b"", text)
        by_cover = by_cover or ras_files.BY_COVER.encode() in text
    yield b"\n".join(re.findall(rb"(?m)^(?:English|SI) Units|^Default Exp/Contr=[^\r\n]*", prj.read_bytes()))  # HEC-RAS writes other lines of this file itself
    for f in (prj.parent / "Terrain" / "ground_ft.tif", prj.parent / "Terrain" / "Projection.prj"):
        yield _digest(f) if f.exists() else b"-"
    if by_cover:  # a first look goes without, and finds the layer of the last run beside it
        yield from ras_cover.content(prj.parent / ras_cover.FOLDER)


def _digest(file: Path) -> bytes:
    """The terrain can take hundreds of megabytes."""
    h = hashlib.sha256()
    with open(file, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.digest()


def _marks(prog, prj: Path, number: int) -> list[str]:
    """The mark of a plan, and after it those under which the versions COUNTED_IN kept the same files."""
    given = list(_given(prj, number))

    def of(who: str) -> str:
        h = hashlib.sha256(f"{who}, HEC-RAS {prog.version}, plan {number}".encode())
        for x in given:
            h.update(len(x).to_bytes(8, "little"))
            h.update(x)
        return h.hexdigest()[:24]

    return [of(f"way {WAY}"), *(of(f"OpenEAP {v}") for v in COUNTED_IN)]


def mark(prog, prj: Path, number: int) -> str:
    """The same for every plan that HEC-RAS would compute the same."""
    return _marks(prog, prj, number)[0]


# ------------------------------------------------------------------ the results in the model's own folder


def _results(prj: Path, number: int) -> Path:
    return prj.with_suffix(f".p{number:02d}.hdf")


def _file(hdf: Path) -> list[int]:
    s = hdf.stat()
    return [s.st_size, s.st_mtime_ns]


def _here(prj: Path, number: int) -> str:
    """The mark of the flood whose results stand beside the plan. Empty where they are not known, such as after somebody computed the plan in HEC-RAS itself."""
    said = read_kept(prj.parent / FOLDER / HERE, {}).get(f"p{number:02d}")
    try:
        return said[0] if said and said[1:3] == _file(_results(prj, number)) else ""
    except OSError:
        return ""


def looked_at(hdf: Path) -> Optional[datetime]:
    """When OpenEAP last found that these results belong to the model beside them, by the computer's clock. None where it does not know them."""
    m = re.fullmatch(r"(.+)\.p(\d\d)\.hdf", hdf.name)
    said = read_kept(hdf.parent / FOLDER / HERE, {}).get(f"p{m.group(2)}") if m else None
    return datetime.fromtimestamp(said[3]) if said and len(said) > 3 and hdf.exists() and said[1:3] == _file(hdf) else None


def still(prj: Path, since: float) -> None:
    """OpenEAP has written the geometry again between two of its floods, with other points in HEC-RAS's tables for the roads and nothing else new. The floods that belonged to it since it was
    written before (since, seconds) still do."""
    for hdf in sorted(prj.parent.glob(f"{prj.stem}.p[0-9][0-9].hdf")):
        number, when = int(hdf.stem[-2:]), looked_at(hdf)
        if when is not None and when.timestamp() >= since - 1.0:
            _note(prj, number, _here(prj, number))


def back(prog, prj: Path, number: int, hdf: Path) -> None:
    """The results of an earlier run come back beside the plan, for which everything is written again as HEC-RAS had it then: with what it said about that run where it is kept, else the results alone (hdf, a copy of them)."""
    m = ""
    with suppress(OSError):
        m = mark(prog, prj, number)
    if m and _back(prj, number, m):
        return
    away(prj, number)
    for f in ras_run.made(prj, number):  # of a run after it
        take_away(f)
    shutil.copy2(hdf, _results(prj, number))
    with suppress(OSError):
        _note(prj, number, m)


def again(prj: Path, number: int, hdf: Path, m: str) -> None:
    """The results of the run before this one stay, because HEC-RAS did not get through with other tables for the roads. hdf: a copy of them, m: what they were known as (_here)."""
    if m and _back(prj, number, m):
        return
    for f in ras_run.made(prj, number):
        take_away(f)
    shutil.copy2(hdf, _results(prj, number))
    with suppress(OSError):
        _note(prj, number, m)


def _note(prj: Path, number: int, m: str) -> None:
    """Remember what the results beside the plan are, and when that was found. m empty: nobody knows."""
    f = prj.parent / FOLDER / HERE
    f.parent.mkdir(exist_ok=True)
    write_text(f, json.dumps({**read_kept(f, {}), f"p{number:02d}": [m, *_file(_results(prj, number)), round(time.time(), 1)] if m else []}))


# ------------------------------------------------------------------ the kept ones


def _size(folder: Path) -> int:
    return sum(f.stat().st_size for f in folder.iterdir())


def _tidy(folder: Path) -> None:
    """The oldest go first when there are too many, or when they take room that is needed."""
    kept = sorted((d for d in folder.iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime)
    sizes = {d: _size(d) for d in kept}
    while kept and (len(kept) > KEEP or sum(sizes.values()) > MOST_GB * GB or shutil.disk_usage(folder).free < ROOM_GB * GB):
        d = kept.pop(0)
        sizes.pop(d)
        shutil.rmtree(d, ignore_errors=True)


def away(prj: Path, number: int) -> None:
    """Before other results take their place: keep those that stand beside the plan, if it is known what they are."""
    m = _here(prj, number)
    if not m:
        return
    try:
        at = prj.parent / FOLDER / m
        shutil.rmtree(at, ignore_errors=True)
        at.mkdir()
        for f in ras_run.made(prj, number)[::-1]:  # the results last: a folder that holds them is whole
            if f.exists():
                f.replace(at / f.name)
        _tidy(at.parent)
    except OSError:  # a file that another program has open, or no room: the next run takes longer, and nothing else
        pass


def _back(prj: Path, number: int, m: str) -> bool:
    """Put a kept flood beside its plan."""
    at = prj.parent / FOLDER / m
    if not (at / _results(prj, number).name).exists():
        return False
    away(prj, number)
    try:
        for f in ras_run.made(prj, number):
            take_away(f)
            if (at / f.name).exists():
                (at / f.name).replace(f)
        shutil.rmtree(at, ignore_errors=True)
        _note(prj, number, m)
        return True
    except OSError:  # HEC-RAS then computes it, or says which program has the file open
        return False


def some(model: Path) -> bool:
    """Whether finished floods of the model in this folder are known."""
    return (Path(model) / FOLDER / HERE).exists()


def forget(model: Path) -> None:
    """From now on every flood of the model in this folder is computed again."""
    shutil.rmtree(Path(model) / FOLDER, ignore_errors=True)


def flood(prog, prj: Path, number: int, timeout_s: float, say: Callable[[str], None], read: Callable[[Path], Any]) -> tuple[Any, bool]:
    """(what `read` makes of the plan's result file, whether HEC-RAS computed it now): ras_run.compute, or what it made of the same files before."""
    hdf = _results(prj, number)
    try:
        m, *older = _marks(prog, prj, number)
    except OSError:  # HEC-RAS says what is missing
        return read(ras_run.compute(prog, prj, number, timeout_s, say)), True
    if any(x == _here(prj, number) or _back(prj, number, x) for x in (m, *older)):
        try:
            r = read(hdf)
        except Exception:  # noqa: BLE001 - whatever has happened to the file since, HEC-RAS makes it anew
            _note(prj, number, "")
        else:
            progress.of(say).there()
            with suppress(OSError):
                _note(prj, number, m)
            say(f"HEC-RAS finished this flood {progress.when(hdf.stat().st_mtime)}, and nothing in its model has changed since. OpenEAP takes those results")
            return r, False
    away(prj, number)
    r = read(ras_run.compute(prog, prj, number, timeout_s, say))
    with suppress(OSError):
        _note(prj, number, m)
    return r, True


__all__ = ["again", "away", "back", "flood", "forget", "mark", "some", "still"]
