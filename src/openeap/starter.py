"""OpenEAP by a double click: what the file "Start OpenEAP.bat" runs. The first time it puts OpenEAP, with the packages it needs, into a place of its own on this computer. After an update it does that again. Then it opens the page.

It runs before anything is installed, so it uses only what comes with Python, and it is started by its path and not as a part of the package."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Iterable, Optional

ROOT = Path(__file__).resolve().parents[2]
OLDEST, NEWEST = (3, 10), (3, 14)  # h5py had no ready-made version for Python 3.15 in December 2026, and pip then tries to build it and fails. "Start OpenEAP.bat" names the same two
PACKAGES = 60  # about as many as pip fetches, so that the bar has a length before pip has found them all
MB, MINUTES = 200, "3 to 10 minutes"
MARK = "openeap_installed.json"

# What pip writes when it can't go on, and what it means
TROUBLE = [
    (r"No space left|not enough space|WinError 112|Errno 28", "The disk is full. OpenEAP and its packages need about 1 GB."),
    (r"CERTIFICATE_VERIFY_FAILED|SSLError|SSLCertVerificationError", "The connection to pypi.org, where the packages come from, was not accepted as safe. That happens in offices that look into encrypted traffic. Ask your IT department to let pypi.org "
                                                                    "and files.pythonhosted.org through, or start OpenEAP once in another network."),
    (r"ProxyError|407 Proxy|Tunnel connection failed", "The proxy of your network refused the connection to pypi.org, where the packages come from. Ask your IT department to let pypi.org and files.pythonhosted.org through."),
    (r"getaddrinfo failed|Name or service not known|Temporary failure in name resolution|NewConnectionError|ConnectTimeout|ReadTimeout|Max retries exceeded|Could not fetch URL|Connection broken|RemoteDisconnected",
     "This computer did not reach pypi.org, where the packages come from. Check the connection to the internet and start this file again."),
    (r"WinError 32|being used by another process", "A file of the old version is still in use. Close every window of OpenEAP and start this file again."),
    (r"Access is denied|Permission denied|WinError 5\b|Errno 13", "Windows did not let OpenEAP write its files. Put the folder of OpenEAP into your own Documents folder and start this file there."),
    (r"No matching distribution found|Failed building wheel|Microsoft Visual C\+\+|metadata-generation-failed", "One of the packages is not made for this version of Python. Install Python 3.14 from https://www.python.org/downloads/windows/ "
                                                                                                                "and start this file again."),
]


class Stop(Exception):
    """OpenEAP can't start, and why, in words."""


def unfit(version=sys.version_info, bits64: bool = sys.maxsize > 2**32) -> str:
    """Why this Python will not do, or nothing."""
    v = tuple(version[:2])
    if not bits64:
        return "This Python is the 32-bit one. OpenEAP needs the 64-bit one."
    if not OLDEST <= v <= NEWEST:
        return f"This is Python {v[0]}.{v[1]}. OpenEAP needs one from {OLDEST[0]}.{OLDEST[1]} to {NEWEST[0]}.{NEWEST[1]}."
    return ""


def home() -> Path:
    """The same place as progress.home(): what belongs to the computer and not to a project."""
    own = os.environ.get("OPENEAP_HOME")
    if own:
        return Path(own)
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "OpenEAP"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "openeap"


def python_of(env: Path) -> Path:
    if sys.platform != "win32":
        return env / "bin" / "python"
    return Path(os.path.realpath(env / "Scripts" / "python.exe"))  # Python from the Microsoft Store writes to AppData in a folder of its own, and other programs find a file there only by its real path


def env_of(root: Path) -> Path:
    """Where the packages go: into the folder's own .venv if somebody made one by hand, else outside the folder, so that OneDrive does not carry 20,000 files to the cloud. Each copy of OpenEAP has its own."""
    if python_of(root / ".venv").is_file():
        return root / ".venv"
    return home() / f"packages-{hashlib.sha1(str(root).lower().encode('utf-8')).hexdigest()[:8]}"


def wants(root: Path) -> str:
    """What the installation depends on. Another folder, another version or other packages need a new one."""
    return hashlib.sha1((str(root).lower() + "\n" + (root / "pyproject.toml").read_text(encoding="utf-8")).encode("utf-8")).hexdigest()


def installed(env: Path, root: Path) -> bool:
    try:
        return python_of(env).is_file() and json.loads((env / MARK).read_text(encoding="utf-8")).get("wants") == wants(root)
    except (OSError, ValueError, AttributeError):
        return False


def bar(share: float, words: str, width: int = 30) -> str:
    n = round(width * min(max(share, 0.0), 1.0))
    return f"\r  [{'#' * n}{'.' * (width - n)}] {words:<44}"


def follow(lines: Iterable[str], there: Callable[[], int], show: Callable[[str], None]) -> list[str]:
    """Turns what pip writes into a bar: the first two thirds while it fetches the packages, the rest while it unpacks them. there: how many packages stand in the environment. Gives back pip's own words."""
    seen, said, had = set(), [], there()
    for line in lines:
        said.append(line.rstrip())
        got = re.match(r"\s*Collecting ([A-Za-z0-9][A-Za-z0-9._-]*)", line)
        if got:
            seen.add(got[1].lower())
            show(bar(0.66 * min(len(seen) / PACKAGES, 1.0), f"fetching {got[1]}"))
        elif line.startswith("Installing collected packages:"):
            many = max(line.count(",") + 1, 1)
            show(bar(0.66, f"unpacking {many} packages"))
            unpacking.update(many=many, had=had)
    return said


unpacking: dict = {}  # how many packages pip is unpacking at the moment. It says nothing while it does that, for minutes on a slow disk


def why(said: Iterable[str]) -> str:
    """The reason in words, from what pip wrote."""
    text = "\n".join(said)
    return next((words for pattern, words in TROUBLE if re.search(pattern, text)), "")


def _packages(env: Path) -> int:
    lib = env / "Lib" if sys.platform == "win32" else env / "lib"
    return sum(1 for _ in lib.glob("site-packages/*.dist-info" if sys.platform == "win32" else "python*/site-packages/*.dist-info"))


def tell(words: str, end: str = "\n") -> None:
    print(words, end=end, flush=True)  # at once: the programs that are started here write into the same window


def install(env: Path, root: Path, say: Callable[[str], None] = tell, show: Optional[Callable[[str], None]] = None) -> None:
    """OpenEAP and its packages into env."""
    import threading

    show = show or (lambda s: tell(s, end=""))
    again = (env / MARK).is_file()
    say("OpenEAP was updated. Its packages are brought up to date, which takes a minute or two." if again else
        f"This is the first start. OpenEAP fetches the packages it needs from pypi.org, about {MB} MB. That takes {MINUTES}, and it happens only once.")
    log = home() / "install.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    if not python_of(env).is_file():
        shutil.rmtree(env, ignore_errors=True)  # what an installation that was cut off left behind
        made = subprocess.run([sys.executable, "-m", "venv", str(env)], capture_output=True, text=True, errors="replace")
        if made.returncode:
            raise Stop(why([made.stdout, made.stderr]) or f"Python could not make a place for the packages: {(made.stderr or made.stdout).strip()[-300:]}")
    keep = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    run = subprocess.Popen([str(python_of(env)), "-m", "pip", "install", "--disable-pip-version-check", "--no-input", "--progress-bar", "off", "-e", f"{root}[ui]"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding="utf-8", errors="replace", env={**keep, "PYTHONIOENCODING": "utf-8"})
    unpacking.clear()

    def watch() -> None:
        while run.poll() is None:
            if unpacking:
                n = min(_packages(env) - unpacking["had"], unpacking["many"])
                show(bar(0.66 + 0.33 * max(n, 0) / unpacking["many"], f"unpacking, {max(n, 0)} of {unpacking['many']}"))
            time.sleep(1.0)

    eye = threading.Thread(target=watch, daemon=True)
    eye.start()
    said = follow(run.stdout, lambda: _packages(env), show)
    code = run.wait()
    eye.join(3.0)
    log.write_text("\n".join(said), encoding="utf-8")
    if code:
        show("\n")
        last = [s for s in said if s.strip()][-3:]
        raise Stop((why(said) or "The packages could not be installed. The last words of the installer:\n    " + "\n    ".join(last)) + f"\nEverything it said is in {log}")
    show(bar(1.0, "done") + "\n")
    (env / MARK).write_text(json.dumps({"wants": wants(root), "folder": str(root), "python": sys.version.split()[0]}), encoding="utf-8")
    sweep(env)


def sweep(env: Path) -> list[str]:
    """Takes away the packages of copies of OpenEAP that are no longer there. Each has about 700 MB."""
    gone = []
    for old in home().glob("packages-*"):
        try:
            folder = json.loads((old / MARK).read_text(encoding="utf-8"))["folder"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if old != env and not Path(folder).exists() and Path(Path(folder).anchor).exists():  # a drive that is not plugged in is no copy that is gone
            shutil.rmtree(old, ignore_errors=True)
            gone.append(folder)
    return gone


def documents() -> Path:
    """The user's Documents folder, also where it was moved to OneDrive."""
    if sys.platform == "win32":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders") as key:
                p = Path(os.path.expandvars(winreg.QueryValueEx(key, "Personal")[0]))
            if p.is_dir():
                return p
        except OSError:
            pass
    return Path.home() / "Documents" if (Path.home() / "Documents").is_dir() else Path.home()


def projects(root: Path) -> Path:
    """Where new dams go: into the folder "projects" beside the program if there is one, else into the user's documents, where a new version of the program does not touch them."""
    if (root / "projects").is_dir():
        return root / "projects"
    p = documents() / "OpenEAP projects"
    p.mkdir(parents=True, exist_ok=True)
    return p


def main(args: Optional[list[str]] = None) -> int:
    """Without words: the page. With words: the same as the command openeap, for example selftest."""
    args = list(sys.argv[1:] if args is None else args)
    try:
        reason = unfit()
        if reason:
            raise Stop(reason)
        env = env_of(ROOT)
        if not installed(env, ROOT):
            install(env, ROOT)
        if args:
            return subprocess.call([str(python_of(env)), "-m", "openeap.cli", *args])
        tell("OpenEAP opens in your browser. Leave this window open while you work, and close it to end OpenEAP.")
        return subprocess.call([str(python_of(env)), "-m", "openeap.cli", "ui", "--open"], cwd=projects(ROOT))
    except Stop as e:
        tell(f"\n{e}")
        return 1
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
