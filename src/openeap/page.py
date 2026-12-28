"""The web page's own program: whether one runs already on this computer, and opening it in the browser."""

from __future__ import annotations

import json
import os
import socket
import threading
import time
import webbrowser
from pathlib import Path
from typing import Optional

from .computer import born
from .plain import read_kept, write_text
from .progress import home

HERE = Path(__file__).parent


def _note() -> Path:
    return home() / "page.json"


def answers(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1.0)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _newest() -> float:
    """When a file of this copy of OpenEAP was last changed. A page that was started before that still works with the old one."""
    return max(f.stat().st_mtime for f in HERE.rglob("*") if f.suffix in (".py", ".yaml", ".npz", ".j2"))


def starts(port: int) -> None:
    """Remembers the page that is starting, so that a second double click finds it."""
    try:
        _note().parent.mkdir(parents=True, exist_ok=True)
        write_text(_note(), json.dumps({"port": port, "pid": os.getpid(), "started": time.time(), "folder": str(HERE)}))
    except OSError:
        pass  # then a second double click opens a second page


def running() -> Optional[dict]:
    """The page of this copy of OpenEAP that runs already: its port, and whether OpenEAP was updated since it started."""
    last = read_kept(_note(), None)
    try:
        if last["folder"] != str(HERE) or abs(born(int(last["pid"])) - last["started"]) > 60.0 or not answers(int(last["port"])):
            return None
        return {"port": int(last["port"]), "old": _newest() > last["started"]}
    except (KeyError, TypeError, ValueError):
        return None


def show(port: int) -> None:
    webbrowser.open(f"http://localhost:{port}")


def show_when_it_answers(port: int, most_s: float = 120.0) -> threading.Thread:
    """Opens the page as soon as it answers. Streamlit can open it too, but then it also asks for an email address the first time."""
    def wait() -> None:
        end = time.monotonic() + most_s
        while time.monotonic() < end:
            if answers(port):
                return show(port)
            time.sleep(0.3)

    t = threading.Thread(target=wait, daemon=True)
    t.start()
    return t
