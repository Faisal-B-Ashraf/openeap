"""Files as plain as they can be: UTF-8 on every computer, and no numbers of numpy's own kind.

Windows writes and reads text in the alphabet it is set to unless it is told otherwise. The runs started from the web page work in UTF-8, so a dam called "Río Grande" was written by one half of
OpenEAP and could not be read by the other. And a single number of numpy's own kind, left over from a calculation, stops PyYAML with an error, and JSON writes some of them as words.
"""

from __future__ import annotations

import csv
import io
import locale
from pathlib import Path
from typing import Any, Union

import numpy as np
import yaml


def read_text(path: Union[str, Path]) -> str:
    """The text of a file that a user, another program or an older OpenEAP may have written: UTF-8, else the alphabet this computer is set to."""
    b = Path(path).read_bytes()
    for kind in ("utf-8-sig", locale.getpreferredencoding(False), "cp1252"):
        try:
            return b.decode(kind).replace("\r\n", "\n")
        except (UnicodeDecodeError, LookupError):
            continue
    return b.decode("utf-8", errors="replace").replace("\r\n", "\n")


def write_text(path: Union[str, Path], text: str) -> None:
    Path(path).write_text(text, encoding="utf-8")


def read_yaml(path: Union[str, Path]) -> Any:
    return yaml.safe_load(read_text(path))


def read_rows(path: Union[str, Path]) -> list[dict[str, str]]:
    """The rows of a CSV file with a header."""
    return list(csv.DictReader(io.StringIO(read_text(path), newline="")))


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
