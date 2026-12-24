"""A folder that HEC's programs can work in.

Parts of HEC-RAS cannot open a file whose path has a letter outside plain English in it (José, Müller), or whose path is longer than Windows' old limit, and then
say something misleading. The project itself may stay where it is: its HEC models are made in a plain, short folder instead, and a note tells where.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
from pathlib import Path

LONGEST = 180  # characters of the folder's own path; the files in it take up to 60 more, and Windows' limit is 259
NOTE = "WHERE THE MODEL IS.txt"


def plain(folder: Path, windows: bool = sys.platform == "win32") -> Path:
    """The folder itself, or its stand-in when HEC's programs could not work there."""
    whole = str(folder.resolve())
    if not windows or (whole.isascii() and len(whole) <= LONGEST):
        return folder
    base = Path(os.environ.get("OPENEAP_PLAIN") or Path(os.environ.get("PUBLIC") or "C:/Users/Public") / "OpenEAP")
    project = folder.resolve().parents[2] if len(folder.resolve().parents) > 2 else folder
    name = re.sub(r"[^A-Za-z0-9]+", "_", project.parent.name if project.name == "out" else project.name).strip("_")[:30]
    to = base / f"{name or 'project'}_{hashlib.sha256(str(project).encode()).hexdigest()[:6]}" / folder.name
    if to.is_dir() and not (folder / NOTE).exists():  # the model has been made
        folder.mkdir(parents=True, exist_ok=True)
        why = "is too long" if whole.isascii() else "has letters in it that parts of HEC-RAS cannot read"
        (folder / NOTE).write_text(f"The path of this folder {why}, so OpenEAP made the model here:\n\n{to}\n\nOpen it there. The results are in the project as always.\n", encoding="utf-8")
    return to
