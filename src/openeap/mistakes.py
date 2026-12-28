"""An error that nothing in OpenEAP expected. The person at the screen gets it in two sentences, and the lines of the program where it happened go into a file for whoever mends it."""

from __future__ import annotations

import os
import platform
import traceback

from . import __version__
from .plain import outside, write_text
from .progress import home

ISSUES = "https://github.com/Faisal-B-Ashraf/openeap/issues"


def own(e: Exception, during: str) -> str:
    """What to say about it. during: the command or the page. With OPENEAP_DEBUG set the error is raised as it is."""
    if os.environ.get("OPENEAP_DEBUG"):
        raise e
    if says := outside(e):
        return says
    f = home() / "error.txt"
    says = f"OpenEAP stopped at a mistake of its own ({type(e).__name__}: {e}). It is not yours."
    lines = "".join(traceback.format_exception(type(e), e, e.__traceback__))
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        write_text(f, f"OpenEAP {__version__}, Python {platform.python_version()}, {platform.system()} {platform.release()}: {during}\n\n{lines}")
    except OSError:
        return f"{says} Please open an issue: {ISSUES}"
    return f"{says} The lines of the program where it happened are in {f}. Look that nothing private stands in them, and send them with an issue: {ISSUES}"
