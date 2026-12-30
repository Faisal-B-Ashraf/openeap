"""Map sheets that are drawn already. With its satellite picture a sheet takes 10 to 20 seconds to draw, and the page "Run and review" goes through all stages at each visit: four to six minutes for Lake Needwood.
So the sheets stay where nothing that they show has changed, and so does the day on which they were prepared."""
from __future__ import annotations

import dataclasses
import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .. import __version__
from ..plain import write_text


def mark(*shown: Any) -> str:
    """A number that changes with anything the sheets show, and with the code that draws them. "" where something in it can't be told apart from another one: then they are drawn."""
    h = hashlib.sha256(__version__.encode())
    for name in ("sheets.py", "sections.py", "imagery.py"):
        h.update((Path(__file__).parent / name).read_bytes())
    try:
        _feed(h, shown)
    except TypeError:
        return ""
    return h.hexdigest()


def _feed(h, x: Any) -> None:
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        _feed(h, {f.name: getattr(x, f.name) for f in dataclasses.fields(x)})
    elif isinstance(x, dict):  # in their own order, which can be the order of drawing
        h.update(b"{")
        for k, v in x.items():
            _feed(h, k)
            _feed(h, v)
        h.update(b"}")
    elif isinstance(x, (list, tuple)):
        h.update(b"[")
        for v in x:
            _feed(h, v)
        h.update(b"]")
    elif isinstance(x, (set, frozenset)):
        _feed(h, sorted(x, key=repr))
    elif isinstance(x, np.ndarray) and x.dtype != object:
        h.update(f"{x.dtype}{x.shape}".encode())
        h.update(np.ascontiguousarray(x).tobytes())
    elif isinstance(getattr(x, "wkb", None), bytes):
        h.update(x.wkb)
    elif x is None or isinstance(x, (str, int, float, bytes, date, Path, np.generic)):
        h.update(f"{x!r};".encode())
    else:
        raise TypeError(type(x))


def _file(store: Path, name: str) -> list:
    s = (store.parent / name).stat()
    return [name, s.st_size, s.st_mtime_ns]


def look(store: Path, mark: str) -> Optional[dict]:
    """What was written with the last set (see `keep`), when it was drawn from the same things and all of its files are still as they were."""
    try:
        old = json.loads(store.read_text(encoding="utf-8"))
        return old if mark and old["mark"] == mark and old["files"] and all(_file(store, f[0]) == f for f in old["files"]) else None
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None


def keep(store: Path, mark: str, files: list[Path], **more: Any) -> None:
    """Write down from what these files were drawn. Their paths count from the folder of `store`."""
    root = store.parent
    names = [f.relative_to(root).as_posix() if f.is_relative_to(root) else Path("..", f.relative_to(root.parent)).as_posix() for f in files]
    write_text(store, json.dumps({"mark": mark, "files": [_file(store, n) for n in names], **more}))
