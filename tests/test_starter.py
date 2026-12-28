"""OpenEAP by a double click: "Start OpenEAP.bat", starter.py behind it, and the page that opens in the browser."""

import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
from click.testing import CliRunner

from openeap import cli, page, starter

ROOT = Path(__file__).resolve().parents[1]
BAT = ROOT / "Start OpenEAP.bat"


def test_windows_can_read_the_start_file_and_it_names_the_same_versions_of_python():
    raw = BAT.read_bytes()
    text = raw.decode("ascii")
    assert raw.count(b"\n") == raw.count(b"\r\n") and "*.bat -text" in (ROOT / ".gitattributes").read_text()  # with Unix line ends Windows loses its labels
    low, high = starter.OLDEST, starter.NEWEST
    assert f'requires-python = ">={low[0]}.{low[1]},<{high[0]}.{high[1] + 1}"' in (ROOT / "pyproject.toml").read_text()
    assert f"{low}<=sys.version_info[:2]<={high}".replace(" ", "") in text and f"from {low[0]}.{low[1]} to {high[0]}.{high[1]}" in text
    assert [tuple(map(int, v.split("."))) for v in re.search(r"for %%V in \(([\d. ]+)\)", text)[1].split()] == [(3, k) for k in range(high[1], low[1] - 1, -1)]
    assert f"Python.Python.{high[0]}.{high[1]} " in text and f"Python{high[0]}{high[1]}\\python.exe" in text
    labels = set(re.findall(r"^:(\w+)", text, re.M))
    assert set(re.findall(r"goto (\w+)|call :(\w+)", text) and [a or b for a, b in re.findall(r"goto (\w+)|call :(\w+)", text)]) <= labels
    assert (ROOT / "src" / "openeap" / "starter.py").is_file() and 'src\\openeap\\starter.py' in text


def test_the_starter_needs_nothing_but_python(tmp_path):
    """It runs before anything is installed, by its path."""
    code = "import runpy, sys; m = runpy.run_path(sys.argv[1]); print(sorted(k.split('.')[0] for k in sys.modules if 'site-packages' in str(getattr(sys.modules[k], '__file__', '')))); print(m['unfit']())"
    r = subprocess.run([sys.executable, "-I", "-S", "-c", code, str(ROOT / "src/openeap/starter.py")], capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0 and r.stdout.split("\n")[0] == "[]", r.stderr


@pytest.mark.parametrize("version, bits64, words", [((3, 9), True, "This is Python 3.9."), ((3, 15), True, "from 3.10 to 3.14"), ((3, 12), False, "64-bit"), ((3, 14), True, ""), ((3, 10), True, "")])
def test_a_python_that_will_not_do_is_named(version, bits64, words):
    said = starter.unfit(version, bits64)
    assert (words in said) if words else said == ""


def copy(tmp_path, name="OpenEAP", version="1.0"):
    root = tmp_path / name
    (root / "src" / "openeap").mkdir(parents=True)
    (root / "pyproject.toml").write_text(f'[project]\nname = "openeap"\nversion = "{version}"\n')
    return root


def finished(env, root):
    starter.python_of(env).parent.mkdir(parents=True, exist_ok=True)
    starter.python_of(env).write_text("")
    (env / starter.MARK).write_text(json.dumps({"wants": starter.wants(root), "folder": str(root)}))


def test_the_packages_are_fetched_once_and_again_after_an_update(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENEAP_HOME", str(tmp_path / "home"))
    a, b = copy(tmp_path), copy(tmp_path, "OpenEAP 2")
    env = starter.env_of(a)
    assert env.parent == tmp_path / "home" and env != starter.env_of(b)  # two copies of OpenEAP don't share one place
    assert not starter.installed(env, a)
    finished(env, a)
    assert starter.installed(env, a) and not starter.installed(env, b)
    (a / "pyproject.toml").write_text((a / "pyproject.toml").read_text().replace("1.0", "1.1"))
    assert not starter.installed(env, a)
    (env / starter.MARK).write_text("{")  # switched off while it was written
    assert not starter.installed(env, a)
    finished(a / ".venv", a)
    assert starter.env_of(a) == a / ".venv"  # made by hand, as the README says


def test_the_packages_of_a_copy_that_is_gone_are_taken_away(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENEAP_HOME", str(tmp_path / "home"))
    a, b, c = copy(tmp_path), copy(tmp_path, "old"), copy(tmp_path, "other")
    for x in (a, b, c):
        finished(starter.env_of(x), x)
    (tmp_path / "home" / "packages-unknown").mkdir()
    gone = starter.env_of(b)
    __import__("shutil").rmtree(b)
    assert starter.sweep(starter.env_of(a)) == [str(b)] and not gone.exists()
    assert starter.env_of(c).exists() and (tmp_path / "home" / "packages-unknown").exists()


def test_a_bar_shows_how_far_the_installation_is():
    shown = []
    there = iter([4, 4, 4])
    said = starter.follow(["Obtaining file:///x\n", "Collecting numpy>=2.0 (from openeap==1.0)\n", "  Downloading numpy-2.5.5-cp313.whl (12 MB)\n", "Collecting scipy>=1.11\n",
                           "Installing collected packages: numpy, scipy, openeap\n"], lambda: next(there), shown.append)
    assert len(said) == 5 and "fetching numpy" in shown[0] and "fetching scipy" in shown[1] and "unpacking 3 packages" in shown[2]
    assert [s.count("#") for s in shown] == sorted(s.count("#") for s in shown) and all(len(s) == len(shown[0]) for s in shown)  # it only grows, and each line covers the one before
    assert starter.unpacking == {"many": 3, "had": 4}


@pytest.mark.parametrize("said, words", [
    ("WARNING: Retrying (Retry(total=0)) after connection broken by 'NewConnectionError(...: [Errno 11001] getaddrinfo failed')", "Check the connection to the internet"),
    ("SSLError(SSLCertVerificationError(1, '[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: self-signed certificate in certificate chain", "Ask your IT department"),
    ("ERROR: Could not install packages due to an OSError: [Errno 28] No space left on device", "The disk is full"),
    ("ERROR: Could not install packages due to an OSError: [WinError 32] The process cannot access the file because it is being used by another process", "Close every window of OpenEAP"),
    ("ERROR: Could not install packages due to an OSError: [WinError 5] Access is denied: 'C:\\\\Program Files\\\\OpenEAP'", "your own Documents folder"),
    ("ERROR: No matching distribution found for h5py>=3.10", "Install Python 3.14"),
    ("something new", "")])
def test_what_stops_the_installation_is_said_in_words(said, words):
    assert words in starter.why(["Collecting numpy", said]) and bool(words) == bool(starter.why([said]))


def test_an_installation_that_fails_says_why_and_where_the_whole_story_is(tmp_path, monkeypatch, capsys):
    """With pip told to look nowhere."""
    monkeypatch.setenv("OPENEAP_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PIP_NO_INDEX", "1")
    monkeypatch.delenv("PIP_FIND_LINKS", raising=False)
    root = copy(tmp_path)
    env = starter.env_of(root)
    env.mkdir(parents=True)
    (env / "left over").write_text("")
    with pytest.raises(starter.Stop) as e:
        starter.install(env, root)
    log = tmp_path / "home" / "install.log"
    assert str(log) in str(e.value) and "Install Python 3.14" in str(e.value) and "No matching distribution" in log.read_text()
    assert "first start" in capsys.readouterr().out and not starter.installed(env, root) and not (env / "left over").exists()


def test_the_start_passes_words_on_and_opens_the_page_without_any(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OPENEAP_HOME", str(tmp_path / "home"))
    root, calls = copy(tmp_path), []
    monkeypatch.setattr(starter, "ROOT", root)
    monkeypatch.setattr(starter, "documents", lambda: tmp_path)
    monkeypatch.setattr(starter, "install", lambda env, root: calls.append("install") or finished(env, root))
    monkeypatch.setattr(subprocess, "call", lambda a, **k: calls.append((a[1:], k.get("cwd"))) or 0)
    assert starter.main(["selftest"]) == 0 and calls == ["install", (["-m", "openeap.cli", "selftest"], None)]
    calls.clear()
    assert starter.main([]) == 0 and calls == [(["-m", "openeap.cli", "ui", "--open"], tmp_path / "OpenEAP projects")] and "Leave this window open" in capsys.readouterr().out
    (root / "projects").mkdir()
    calls.clear()
    assert starter.main([]) == 0 and calls[0][1] == root / "projects"
    monkeypatch.setattr(starter, "unfit", lambda: "This is Python 3.15.")
    assert starter.main([]) == 1 and "This is Python 3.15." in capsys.readouterr().out


def test_the_page_opens_in_the_browser_and_a_second_double_click_finds_it(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENEAP_HOME", str(tmp_path))
    opened, calls = [], []
    monkeypatch.setattr(page.webbrowser, "open", opened.append)
    monkeypatch.setattr(subprocess, "call", lambda a, **k: calls.append(a) or 0)
    assert page.running() is None
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        wait = page.show_when_it_answers(port)
        time.sleep(0.5)
        assert not opened
        s.listen()
        wait.join(10)
        assert opened == [f"http://localhost:{port}"]
        monkeypatch.setattr(page, "born", lambda pid: time.time() if pid == os.getpid() else 0.0)
        monkeypatch.setattr(page, "_newest", lambda: 0.0)
        page.starts(port)
        assert page.running() == {"port": port, "old": False}
        r = CliRunner().invoke(cli.main, ["ui", "--open"])
        assert r.exit_code == 0 and "runs already in another window" in r.output and len(opened) == 2 and not calls
        monkeypatch.setattr(page, "_newest", lambda: time.time() + 5)
        r = CliRunner().invoke(cli.main, ["ui", "--open"])
        assert r.exit_code == 1 and "from before the update" in r.output and not calls
        monkeypatch.setattr(page, "born", lambda pid: 0.0)  # its window was closed, and another program has the port
        assert page.running() is None
    assert page.running() is None
