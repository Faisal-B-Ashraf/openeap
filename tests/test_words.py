"""What goes wrong at the command line is said in words: no lines of Python for a slip, a service that is down or a mistake of OpenEAP's own."""

import json
from pathlib import Path

import click
import pytest
import requests
import yaml
from click.testing import CliRunner

from openeap import cli, net
from openeap.data import nid
from openeap.guide import terminal
from openeap.guide.other_dam import point_of
from openeap.hec.hms_model import HecError
from openeap.plain import Said, slip_of_place
from openeap.project import Project


class Once(yaml.SafeLoader):
    """YAML takes a key that stands twice in one block without a word, and forgets the first."""
    def construct_mapping(self, node, deep=False):
        keys = [self.construct_object(k, deep=True) for k, _ in node.value]
        assert len(keys) == len(set(keys)), f"twice in line {node.start_mark.line + 1}: {sorted(k for k in keys if keys.count(k) > 1)}"
        return super().construct_mapping(node, deep)


def test_every_file_with_texts_and_numbers_can_be_read():
    files = [f for f in Path(cli.__file__).parent.rglob("*") if f.suffix in (".yaml", ".json")]
    assert len(files) > 20
    for f in files:
        text = f.read_text(encoding="utf-8")
        assert json.loads(text) if f.suffix == ".json" else yaml.load(text, Once), f.name


def failed(code=None, url="https://nid.sec.usace.army.mil/api/dams/XX00001/inventory", kind=requests.HTTPError):
    e = kind("long words of a library", request=requests.Request("GET", url).prepare())
    if code:
        e.response = requests.Response()
        e.response.status_code, e.response.url = code, url
    return e


@pytest.mark.parametrize("error, says", [
    (failed(503), "nid.sec.usace.army.mil is out of order at the moment (error 503)"), (failed(404), "nid.sec.usace.army.mil did not give it (error 404)"),
    (failed(429), "too many requests"), (failed(kind=requests.exceptions.ReadTimeout), "did not answer in time"), (failed(kind=requests.exceptions.ProxyError), "there is no connection to nid.sec"),
    (failed(kind=requests.exceptions.SSLError), "can't check the certificate"), (json.JSONDecodeError("Expecting value", "", 0), "not data"),
    (ValueError("the crest is missing"), "the crest is missing"), (KeyError("features"), "a mistake of OpenEAP's own, not yours (KeyError: 'features')"),
    (HecError("HEC-RAS stopped"), "HEC-RAS stopped"), (OSError(28, "No space left on device"), "The disk is full")])
def test_a_service_that_fails_is_said_in_words(error, says):
    assert says in net.in_words(error) and "long words" not in net.in_words(error)


def test_a_dam_that_the_inventory_does_not_give(monkeypatch, tmp_path):
    def get(url, **kw):
        raise failed(404, url)

    monkeypatch.setattr(net, "get", get)
    with pytest.raises(Said, match=r"no record of ABC: .*error 404.*two letters and five digits, such as MD00046.*by the dam's name at https"):
        nid.fetch_inventory("ABC")
    r = CliRunner().invoke(cli.main, ["setup", str(tmp_path / "p.yaml"), "--nid", "MD99999"])
    assert r.exit_code == 1 and "Error: The National Inventory of Dams gave no record of MD99999" in r.output and "Traceback" not in r.output
    assert not (tmp_path / "p.yaml").exists() and not list((tmp_path / "inputs").glob("*.json"))
    monkeypatch.setattr(net, "get", lambda url, **kw: type("R", (), {"json": lambda self: {}})())
    with pytest.raises(Said, match="its answer is empty"):
        nid.fetch_inventory("MD99999", tmp_path)


def test_a_place_with_a_slip(example, tmp_path):
    for lat, lon, says in ((39.1, 77.1, "negative: -77.1"), (-77.1, 39.1, "swapped: the latitude is 39.1, and the longitude -77.1"), (77.1, 39.1, "swapped")):
        assert says in slip_of_place(lat, lon)
        r = CliRunner().invoke(cli.main, ["setup", str(tmp_path / "p.yaml"), "--name", "X", "--lat", str(lat), "--lon", str(lon)])
        assert r.exit_code == 2 and says in r.output and not (tmp_path / "p.yaml").exists()
    for lat, lon in ((39.1, -77.1), (13.4, 144.7), (52.8, 173.2), (-14.3, -170.7), (18.2, -66.4), (0.0, 0.0), (47.0, 8.0)):  # Guam, Attu, Samoa, Puerto Rico, and places that are no slip
        assert not slip_of_place(lat, lon)
    f = example / "project.yaml"
    f.write_text(f.read_text().replace("longitude: -77", "longitude: 77", 1))
    with pytest.raises(Said, match=r"dam.*The longitude 77\.\d+ lies in Asia. In the United States it is negative: -77"):
        Project.load(f)
    with pytest.raises(ValueError, match="swapped"):
        point_of("-73.98765, 41.61234")


def test_a_number_behind_an_option(tmp_path):
    r = CliRunner().invoke(cli.main, ["setup", str(tmp_path / "p.yaml"), "--name", "X", "--lat", "39,1", "--lon=-77.1"])
    assert r.exit_code == 2 and "write 39.1 with a point" in r.output


def test_the_place_is_asked_again_after_a_slip(tmp_path, monkeypatch):
    typed = iter(["", "Mill Dam", "39,1", "39.1", "77.1", "39.1", "-77.1"])
    monkeypatch.setattr(terminal, "load_catalog", lambda: (_ for _ in ()).throw(click.Abort()))
    with pytest.raises(click.Abort):
        terminal.run_terminal(tmp_path / "p.yaml", research=False, prompt_fn=lambda *a, **k: next(typed))
    assert "longitude: -77.1" in (tmp_path / "p.yaml").read_text() and next(typed, None) is None


@pytest.mark.parametrize("line, pair", [("702.5 1250", [702.5, 1250]), ("702.5, 1,250", [702.5, 1250]), ("702.5,1250", [702.5, 1250]), ("702.5;1250", [702.5, 1250]), ("702.5\t1250", [702.5, 1250]),
                                        ("1,250 4,000", [1250, 4000])])
def test_two_numbers_on_a_line(line, pair):
    assert terminal._pair(line) == pair


def test_a_slip_in_a_table_costs_one_line(capsys):
    typed = iter(["700 0", "1,250", "710 5,0", "710 50", ""])
    req = type("Q", (), {"kind": "table"})
    assert terminal._enter(req, lambda *a, **k: next(typed)) == [[700, 0], [710, 50]]
    said = capsys.readouterr().out
    assert "'1,250' is not two numbers" in said and "write 5.0 with a point" in said


def test_an_error_of_openeap_itself(example, own_home, monkeypatch):
    def broken(*a, **k):
        raise KeyError("crest")

    monkeypatch.delenv("OPENEAP_DEBUG")
    monkeypatch.setattr(cli, "_make_run", broken)
    r = CliRunner().invoke(cli.main, ["run", str(example / "project.yaml")])
    assert r.exit_code == 1 and "a mistake of its own (KeyError: 'crest')" in r.output and "Traceback" not in r.output and "issues" in r.output
    kept = (own_home / "error.txt").read_text()
    assert "openeap run" in kept and "Traceback" in kept and cli.__version__ in kept
    monkeypatch.setattr(cli, "_make_run", lambda *a, **k: (_ for _ in ()).throw(failed(kind=requests.ConnectionError)))
    r = CliRunner().invoke(cli.main, ["run", str(example / "project.yaml")])
    assert "Error: There is no connection to nid.sec.usace.army.mil." in r.output and "--offline" in r.output


def test_an_error_nobody_expected_on_the_page(example, own_home, monkeypatch):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    from openeap.guide import engine

    monkeypatch.delenv("OPENEAP_DEBUG")
    monkeypatch.setenv("OPENEAP_PROJECT", str(example / "project.yaml"))
    monkeypatch.setattr(engine, "assess", lambda *a, **k: {}["crest"])
    at = AppTest.from_file(str(Path(cli.__file__).with_name("webui.py")), default_timeout=60).run()
    assert "a mistake of its own (KeyError: 'crest')" in at.error[-1].value and "error.txt" in at.error[-1].value
    assert "Traceback" in (own_home / "error.txt").read_text()


def test_a_place_without_its_minus_on_the_page(tmp_path, monkeypatch):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("OPENEAP_PROJECT", str(tmp_path / "new" / "project.yaml"))
    at = AppTest.from_file(str(Path(cli.__file__).with_name("webui.py")), default_timeout=60).run()
    next(x for x in at.text_input if x.label == "Dam name").set_value("Mill Dam")
    lat, lon = at.number_input
    lat.set_value(39.1)
    lon.set_value(77.1)
    at.run()
    next(b for b in at.button if b.label == "Start").click().run()
    assert "negative: -77.1" in at.error[-1].value and not (tmp_path / "new" / "project.yaml").exists() and not at.exception


def test_the_page_takes_a_free_port_and_says_what_is_missing(monkeypatch):
    import importlib.util
    import socket
    import subprocess

    calls = []
    monkeypatch.setattr(subprocess, "call", lambda a, **k: calls.append(a) or 0)
    found = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "streamlit" else found(name, *a))
    r = CliRunner().invoke(cli.main, ["ui"])
    assert r.exit_code == 1 and 'pip install -e ".[ui]"' in r.output and "Traceback" not in r.output and not calls
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: object() if name == "streamlit" else found(name, *a))
    with socket.socket() as s:  # another program, or OpenEAP itself, answers there
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        r = CliRunner().invoke(cli.main, ["ui", "--port", str(port)])
    a, = calls
    took = int(a[a.index("--server.port") + 1])
    assert r.exit_code == 0 and port < took < port + 20 and f"answers at port {port} already" in r.output and f"http://localhost:{took}" in r.output
    assert a[a.index("--server.address") + 1] == "localhost"


def test_no_module_sets_one_of_its_names_twice():
    """Two limits of hec/ras_read.py had the same name for a day, and the second one silently took the place of the first."""
    import ast
    import collections

    twice = []
    for p in Path(cli.__file__).parent.rglob("*.py"):
        names = collections.Counter()
        for n in ast.parse(p.read_text(encoding="utf-8")).body:
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                names[n.name] += 1
            elif isinstance(n, (ast.Assign, ast.AnnAssign)):
                names.update(x.id for x in ast.walk(n) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store))
        twice += [f"{p.name}: {k}" for k, many in names.items() if many > 1 and k != "_"]
    assert not twice


def test_links_between_the_documents_lead_somewhere():
    import re

    root = Path(__file__).resolve().parents[1]
    files = [root / "README.md", *sorted((root / "docs").glob("*.md"))]

    def places(text):
        """The names that GitHub gives to the headings, and those that a document gives itself."""
        plain = (re.sub(r"[`*]", "", re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", h)).lower() for h in re.findall(r"(?m)^#{1,6} (.+?)\s*$", text))
        return {re.sub(r"[^\w\- ]", "", h).replace(" ", "-") for h in plain} | set(re.findall(r'<a id="([^"]+)"', text))

    texts, lost, many = {f: re.sub(r"(?s)```.*?```", "", f.read_text(encoding="utf-8")) for f in files}, [], 0
    for f, text in texts.items():
        for link in re.findall(r"\]\(([^)\s]+)\)", text):
            path, _, place = link.partition("#")
            if re.match(r"[a-z]+:", link):
                continue
            to, many = (f.parent / path).resolve() if path else f, many + 1
            if not to.exists() or place and place not in places(texts[to]):
                lost.append(f"{f.name}: {link}")
    assert not lost and many > 50
