"""An error that nothing in OpenEAP expected. The person at the screen gets it in two sentences, and the lines of the program where it happened go into a file for whoever mends it."""

from __future__ import annotations

import os
import platform
import sys
import traceback
from pathlib import Path

from . import __version__
from .computer import full
from .plain import outside, write_text
from .progress import home

ISSUES = "https://github.com/Faisal-B-Ashraf/openeap/issues"


def own(e: Exception, during: str, *places: str | Path) -> str:
    """What to say about it. during: the command or the page. places: the project, where the command does not name it. With OPENEAP_DEBUG set the error is raised as it is.

    What writes maps and tables has words of its own for a disk without room ("Write failed"), and what reads a file that broke off there has others ("Unable to synchronously open object"). So the disk is looked at, too:
    OpenEAP had called both a mistake of its own."""
    if os.environ.get("OPENEAP_DEBUG"):
        raise e
    if says := outside(e):
        return says
    if says := full(*places, *sys.argv[1:], home()):
        return f"{says} A file that broke off there is most likely what OpenEAP stopped at ({type(e).__name__}: {e}). Make room on that disk and run again. If it stops with enough room, too, please open an issue: {ISSUES}"
    f = home() / "error.txt"
    says = f"OpenEAP stopped at a mistake of its own ({type(e).__name__}: {e}). It is not yours."
    lines = "".join(traceback.format_exception(type(e), e, e.__traceback__))
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        write_text(f, f"OpenEAP {__version__}, Python {platform.python_version()}, {platform.system()} {platform.release()}: {during}\n\n{lines}")
    except OSError:
        return f"{says} Please open an issue: {ISSUES}"
    return f"{says} The lines of the program where it happened are in {f}. Look that nothing private stands in them, and send them with an issue: {ISSUES}"
