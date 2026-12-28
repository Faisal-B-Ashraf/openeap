"""Files as plain as they can be: whole or not there at all, UTF-8 on every computer, and no numbers of numpy's own kind.

A computer that is switched off, a window that is closed or a disk that is full can stop OpenEAP in the middle of a file. Then half a project would be left, or half a download that the next run
trips over. So a file is written beside its place and moved there when it is complete.

Windows writes and reads text in the alphabet it is set to unless it is told otherwise. The runs started from the web page work in UTF-8, so a dam called "Río Grande" was written by one half of
OpenEAP and could not be read by the other. And a single number of numpy's own kind, left over from a calculation, stops PyYAML with an error, and JSON writes some of them as words.
"""

from __future__ import annotations

import csv
import errno
import io
import json
import locale
import math
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence, Union

import numpy as np
import yaml

from .computer import who_has


def read_text(path: Union[str, Path]) -> str:
    """The text of a file that a user, another program or an older OpenEAP may have written: UTF-8, else the alphabet this computer is set to."""
    b = Path(path).read_bytes()
    for kind in ("utf-8-sig", locale.getpreferredencoding(False), "cp1252"):
        try:
            return b.decode(kind).replace("\r\n", "\n")
        except (UnicodeDecodeError, LookupError):
            continue
    return b.decode("utf-8", errors="replace").replace("\r\n", "\n")


def whole(path: Union[str, Path], write: Callable[[Path], Any]) -> None:
    """Let write(file) make a file beside this one, and put it in its place when it is complete. Until then the old one stands."""
    path = Path(path)
    path = path.resolve() if path.is_symlink() else path
    part = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.part")
    try:
        try:
            write(part)
        except FileNotFoundError:  # Windows: a path that is just short enough without the longer name
            write(path)
            return
        with open(part, "rb+") as f:
            os.fsync(f.fileno())  # on the disk before the old one goes
        for wait in (0.05, 0.2, 0.5, 1.0, 0.0):
            try:
                os.replace(part, path)
                return
            except PermissionError:  # Windows: another program reads the old one just now, OneDrive or a virus scanner
                time.sleep(wait)
        write(path)
    finally:
        part.unlink(missing_ok=True)


def in_place_of(new: Path, old: Path) -> None:
    """Put a folder that is complete in the place of an older one. Until then the older one stands, and it stays, with an OSError, where a program has it open."""
    def rename(a: Path, b: Path) -> None:
        for wait in (0.05, 0.2, 0.5, 1.0, 0.0):
            try:
                a.rename(b)
                return
            except PermissionError:
                if not wait:
                    raise
                time.sleep(wait)

    gone = old.with_name(f"{old.name}.old")
    shutil.rmtree(gone, ignore_errors=True)
    if old.exists():
        rename(old, gone)
    try:
        rename(new, old)
    except OSError:
        if gone.exists():
            rename(gone, old)
        raise
    shutil.rmtree(gone, ignore_errors=True)


def take_away(path: Union[str, Path]) -> None:
    """Take a file away if it is there. OneDrive, a virus scanner or a program that has just ended can hold it for a moment."""
    for wait in (0.05, 0.2, 0.5, 1.0, 0.0):
        try:
            Path(path).unlink(missing_ok=True)
            return
        except PermissionError:
            if not wait:
                raise
            time.sleep(wait)


def write_text(path: Union[str, Path], text: str) -> None:
    whole(path, lambda f: f.write_text(text, encoding="utf-8"))


def write_bytes(path: Union[str, Path], data: bytes) -> None:
    whole(path, lambda f: f.write_bytes(data))


def read_kept(path: Union[str, Path], none: Any = None) -> Any:
    """JSON that OpenEAP keeps to save a download or a calculation. none: what comes back when there is no such file, or only a part of one that an older OpenEAP was stopped in."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return none


class Twice(yaml.YAMLError):
    """A name stands twice in one block of a YAML file. PyYAML takes the last one without a word, and everything under the first one is lost."""

    def __init__(self, name: str, first: int, last: int):
        super().__init__(f"{name} stands twice, in line {first} and in line {last}")
        self.name, self.first, self.last = name, first, last


class _Once(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        seen: dict[str, int] = {}
        for k, _ in node.value:
            if isinstance(k, yaml.ScalarNode) and k.tag != "tag:yaml.org,2002:merge":
                if k.value in seen:
                    raise Twice(k.value, seen[k.value], k.start_mark.line + 1)
                seen[k.value] = k.start_mark.line + 1
        return super().construct_mapping(node, deep)

    def as_meant(self, node):
        """YAML takes 1:30 for ninety, in the numbers of Babylon, and 0450 for 296, a number to the base of eight. Whoever types them means neither, so they stay what was typed."""
        if ":" in node.value or re.fullmatch(r"[-+]?0[0-9_]+", node.value):
            return node.value
        return self.construct_yaml_int(node) if node.tag.endswith(":int") else self.construct_yaml_float(node)


for _kind in ("int", "float"):
    _Once.add_constructor(f"tag:yaml.org,2002:{_kind}", _Once.as_meant)
_Once.add_constructor("tag:yaml.org,2002:timestamp", _Once.construct_yaml_str)  # a day is a text in all files of OpenEAP


def read_yaml(path: Union[str, Path]) -> Any:
    return yaml.load(read_text(path), Loader=_Once)


OPENED_BY = {".docx": "Word", ".csv": "Excel", ".xlsx": "Excel", ".pdf": "a PDF reader", ".hdf": "HEC-RAS or RAS Mapper with this model"}
LONGEST_PATH = 259  # letters, on Windows


def outside(e: BaseException, program: str = "") -> str | None:
    """What stands in the way on this computer, in words: a file that another program has open, a full disk, a path that is too long, too little memory. None for everything else.
    program: who has the file open most likely, where its ending does not say so."""
    if isinstance(e, MemoryError):
        return "OpenEAP needs more memory than this computer has free. Close other programs, or choose a shorter reach or larger cells, and run again."
    if not isinstance(e, OSError):
        return None
    path = Path(os.fsdecode(e.filename)) if isinstance(e.filename, (str, bytes, os.PathLike)) else None
    name = path.name if path else "a file"
    if isinstance(e, PermissionError):
        if path and (has := who_has(path)):
            return f"{' and '.join(has)} {'has' if len(has) == 1 else 'have'} {name} open. Close it there and run again."
        by = OPENED_BY.get(path.suffix.lower() if path else "", program)
        return f"Another program has {name} open{f', probably {by}' if by else ''}. Close it and run again." + (f" If none has it open, OpenEAP may not write in the folder {path.parent}." if path else "")
    if e.errno in (errno.ENOSPC, errno.EDQUOT) or "No space left on device" in str(e):
        return f"The disk is full{f', so {name} could not be written' if path else ''}. Make room on it and run again."
    if e.errno == errno.ENAMETOOLONG or getattr(e, "winerror", None) == 206 or (os.name == "nt" and path and isinstance(e, FileNotFoundError) and len(str(path)) > LONGEST_PATH):
        return f"The path of {name} is too long for this computer. Move the project to a folder with a short path, such as C:\\OpenEAP, and run again."
    return None


class Said(ValueError):
    """What is wrong and what to do, in words for the person at the screen. The commands show this text alone, without the lines of Python it came from."""


class Unreadable(Said):
    """A file that a person typed in can't be used. The text says where the mistake is and what to do."""


YAML_SAYS = (  # what the reader of the file says, and what was typed
    ("'\\t'", "There is a tab in it. Put spaces there."),
    ("mapping values are not allowed", "It begins further right than the lines it belongs to."),
    ("expected <block end>", "It begins further left or further right than the lines it belongs to."),
    ("could not find expected ':'", "A name there has no colon after it."),
    ("unexpected end of stream", "A quote is opened there and never closed."),
    ("cannot start any token", "A text that begins with a sign like this one needs quotes around it."),
)


def read_typed(path: Union[str, Path]) -> Any:
    """What stands in a YAML file that a person may have changed by hand. Unreadable, with the line and the cure, where it can't be read."""
    path = Path(path)
    try:
        return read_yaml(path)
    except Twice as e:
        raise Unreadable(f"{path.name} has `{e.name}:` twice in the same place, in line {e.first} and in line {e.last}. Only the last one would count, and what stands under the first one would be lost. "
                         "Put everything under one of them. Nothing was changed.") from None
    except yaml.YAMLError as e:
        at = getattr(e, "problem_mark", None) or getattr(e, "context_mark", None)
        lines = read_text(path).splitlines()
        k = min(at.line, len(lines) - 1) if at else 0
        while k > 0 and not lines[k].strip():
            k -= 1
        why = next((says for key, says in YAML_SAYS if key in str(e)), f"The reader of the file says: {getattr(e, 'problem', None) or e}.")
        begun = next((i for i in range(k, -1, -1) if re.match(r"""^\s*(?:-\s+)?(?:[\w.]+:\s+)?(?:'[^']*|"[^"]*)$""", lines[i])), None) if lines else None
        if begun is not None:
            k, why = begun, "The quote that opens there is never closed."
        elif lines and lines[k].count(": ") > 1:
            why = "A text with a colon and a space in it needs quotes around it."
        there = f"The mistake is in line {k + 1}" + ("" if begun is not None else " or just above it") + f": `{lines[k].strip()[:100]}`. " if lines else ""
        raise Unreadable(f"{path.name} can't be read. {there}{why} Open the file in a text editor and mend it there. Nothing was changed.") from None


def read_rows(path: Union[str, Path]) -> list[dict[str, str]]:
    """The rows of a CSV file with a header."""
    return list(csv.DictReader(io.StringIO(read_text(path), newline="")))


def number(typed: Any) -> float:
    """A number that somebody typed. ValueError with the reason in words. 1,250 is twelve hundred and fifty. A comma that can't stand between thousands is a mistake: 0,5 would be read as 5 without a word."""
    t = str(typed).strip().replace("\u2212", "-").replace("\u00a0", "")
    if re.fullmatch(r"[-+]?\d{1,3}(,\d{3})+(\.\d*)?", t):
        t = t.replace(",", "")
    elif re.fullmatch(r"[-+]?\d*,\d+", t):
        raise ValueError(f"'{typed}' is not a number: write {t.replace(',', '.')} with a point")
    try:
        x = float(t)
    except ValueError:
        x = math.nan
    if not math.isfinite(x):
        raise ValueError(f"'{typed}' is not a number")
    return x


def in_the_us(lat: float, lon: float) -> bool:
    """Whether dams of the national inventory can stand there: the states, Puerto Rico, Guam and the Northern Marianas, American Samoa, and the Aleutians beyond 180 degrees."""
    return 17 <= lat <= 72 and -180 <= lon <= -64 or 13 <= lat <= 21 and 144 <= lon <= 147 or 51 <= lat <= 54 and 172 <= lon <= 180 or -15 <= lat <= -10 and -173 <= lon <= -168


def slip_of_place(lat: float, lon: float) -> str:
    """What is wrong with a latitude and a longitude that somebody typed, or nothing: the minus is missing, or the two are swapped. A place that is really elsewhere is not judged."""
    if in_the_us(lat, lon):
        return ""
    if in_the_us(lat, -abs(lon)):
        return f"The longitude {lon:g} lies in Asia. In the United States it is negative: {-abs(lon):g}"
    if in_the_us(lon, -abs(lat)):
        return f"Latitude and longitude are swapped: the latitude is {lon:g}, and the longitude {-abs(lat):g}"
    return ""


def figures(v: float, n: int = 3) -> str:
    """A number for a text, with n figures: 8.25, 37.4, 2,110. Python's own way to round like this writes 2.11e+03 from a thousand on."""
    s = f"{v:,.{n}g}"
    return f"{float(s.replace(',', '')):,.0f}" if "e+" in s else s


def in_a_row(words: Sequence[str]) -> str:
    """"a, b and c"."""
    return " and ".join([", ".join(words[:-1]), words[-1]] if len(words) > 1 else words)


def plain(x: Any) -> Any:
    """The same data with Python's own numbers and lists only."""
    if isinstance(x, dict):
        return {plain(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return plain(x.tolist())
    return x.item() if isinstance(x, np.generic) else x


def to_yaml(x: Any, **how: Any) -> str:
    """YAML text of plain data, in the order it stands in."""
    return yaml.safe_dump(plain(x), sort_keys=False, **how)
