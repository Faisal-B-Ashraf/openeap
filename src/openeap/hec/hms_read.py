"""Reads a HEC-HMS project that somebody else made, and lets HEC-HMS compute a copy of it. The files of the project are only read.

    m = read(Path("model.hms"), "PMF")     one run of the project: its watersheds, reaches and reservoirs, its storm and its time window
    r = compute(m)                         HEC-HMS computes a copy in a folder of its own, and every result comes back in English units
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, Iterator, Optional

import numpy as np

from .. import progress
from ..computer import ends_with_us
from ..plain import Said, read_kept, read_text, write_text
from .hms_model import HecError, command
from .programs import Program, find_hms

NAN = math.nan
KINDS = ("Subbasin", "Reach", "Junction", "Reservoir", "Diversion", "Source", "Sink")
FILES = (".hms", ".basin", ".met", ".control", ".run", ".gage", ".pdata", ".grid", ".regn", ".sqlite", ".access", ".dss", ".txt", ".csv", ".state", ".terrain")
DEEP = 4  # so many folders above the project's own a file that is named from there (`..\\rain\\gages.dss`) may lie
FOLDERS = ("data", "datavar", "gis", "basinStates", "basinIntersects", "grids", "regions", "hrapcells")  # what HEC-HMS may need of its project folder. Its maps are only drawn, and so is its terrain in most models (`copy`)
MOST_GB = 4.0
RESULTS = "openeap_results"
TIMEOUT_S = 1800
ENGLISH = {"M": ("FT", 3.280839895), "KM2": ("MI2", 0.386102159), "MM": ("IN", 1 / 25.4), "CMS": ("CFS", 35.3146667), "M3/S": ("CFS", 35.3146667),
           "THOU M3": ("ACRE-FT", 0.810713194), "1000 M3": ("ACRE-FT", 0.810713194), "THOUS M3": ("ACRE-FT", 0.810713194), "M3": ("ACRE-FT", 0.000810713194), "AC-FT": ("ACRE-FT", 1.0)}
# of the values in a basin file, by the words of their names: what turns a metric one into feet, square miles, inches, or cubic feet per second
METRIC = ((r"^area$", 0.386102159), (r"loss rate|percolation|conductivity|^initial loss$|deficit|abstraction|suction", 1 / 25.4), (r"initial (base)?flow$|discharge$", 35.3146667),
          (r"elevation|length|width|head|depth|rise|span|diameter|invert", 3.280839895))


@dataclass
class Block:
    """A piece of a HEC-HMS file, from its first line to `End:`."""
    kind: str
    name: str
    keys: list[tuple[str, str]] = field(default_factory=list)

    def get(self, key: str, other: str = "") -> str:
        return next((v for k, v in self.keys if k.lower() == key.lower()), other)

    def all(self, key: str) -> list[str]:
        return [v for k, v in self.keys if k.lower() == key.lower()]

    def num(self, key: str) -> float:
        return _number(self.get(key))

    def parts(self, *kinds: str) -> list["Block"]:
        """The structures of a reservoir: each stands between `Spillway: Ogee Spillway` and `End Spillway:`."""
        out: list[Block] = []
        now: Optional[Block] = None
        for k, v in self.keys:
            if now is None and k in kinds and any(e == f"End {k}" for e, _ in self.keys):
                now = Block(k, v)
            elif now is not None and k == f"End {now.kind}":
                out, now = out + [now], None
            elif now is not None:
                now.keys.append((k, v))
        return out


def _number(text: str) -> float:
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return NAN


def blocks(text: str) -> list[Block]:
    out: list[Block] = []
    now: Optional[Block] = None
    for line in text.splitlines():
        if not line.strip():
            continue
        k, _, v = line.strip().partition(":")
        if now is None:
            now = Block(k.strip(), v.strip())
        elif k.strip() == "End" and not v.strip():
            out, now = out + [now], None
        else:
            now.keys.append((k.strip(), v.strip()))
    return out


@dataclass
class Element:
    kind: str
    name: str
    down: str  # the element below it, "" where the water leaves the model
    block: Block
    metric: bool = False

    def num(self, key: str, part: Optional[Block] = None) -> float:
        """A value in English units."""
        x = (part or self.block).num(key)
        if self.metric and x == x:
            x *= next((f for words, f in METRIC if re.search(words, key.lower())), 1.0)
        return x


@dataclass
class Model:
    """One run of a HEC-HMS project."""
    file: Path
    title: str
    run: str
    runs: list[str]
    basin: str
    elements: dict[str, Element]
    met: list[Block]
    begin: datetime
    end: datetime
    dt_min: float
    tables: dict[str, Block]
    gages: dict[str, Block]
    dss: str
    metric: bool = False
    last: str = ""  # when HEC-HMS computed this run last

    def of(self, *kinds: str) -> list[Element]:
        return [e for e in self.elements.values() if e.kind in kinds]

    def above(self, name: str) -> list[Element]:
        """Everything whose water comes to this element."""
        return [e for e in self.elements.values() if name.lower() in (x.lower() for x in self.way(e.name))]

    def way(self, name: str) -> list[str]:
        """The elements below this one, down to where the water leaves the model."""
        out: list[str] = []
        now = self.elements.get(name)
        while now is not None and now.down and now.down not in out:
            out.append(now.down)
            now = self.elements.get(now.down)
        return out

    @property
    def storm(self) -> str:
        """How the model makes its rain: 'Specified Average', 'Frequency Based Hypothetical', ..."""
        return next((b.get("Precipitation Method") for b in self.met if b.get("Precipitation Method")), "")

    @property
    def snow(self) -> bool:
        """Whether snow melts in this run: then more water comes to the ground than the rain brings."""
        return any(v.lower() not in ("", "none") for v in [*(b.get("Snowmelt Method") for b in self.met), *(e.block.get("Begin Snow") for e in self.of("Subbasin"))])

    @property
    def rain_gages(self) -> dict[str, list[str]]:
        """{watershed: the gages its rain comes from}"""
        return {b.name: [g for g in b.all("Gage") if g] for b in self.met if b.kind == "Subbasin"}

    @property
    def hours(self) -> float:
        return (self.end - self.begin).total_seconds() / 3600.0


def read(file: Path, run: str = "") -> Model:
    """One run of this project: the one named, else the one that HEC-HMS computed last. Said with the reason when the files don't hold it."""
    file = Path(file)
    top = blocks(read_text(file))
    if not any(b.kind == "Project" for b in top):
        raise Said(f"{file.name} is not a HEC-HMS project. It is the file that ends in .hms in the folder of the project.")
    title = next(b.name for b in top if b.kind == "Project")
    runs = [b for f in sorted(file.parent.glob("*.run")) for b in blocks(read_text(f)) if b.kind == "Run"]
    if not runs:
        raise Said(f"{file.name} has no simulation run yet. Make one in HEC-HMS (Compute, Create Compute, Simulation Run), save the project, and try again.")
    if run:
        one = next((b for b in runs if b.name.lower() == run.strip().lower()), None)
        if one is None:
            raise Said(f"{file.name} has no simulation run '{run}'. It has: {', '.join(b.name for b in runs)}.")
    else:
        one = max(runs, key=_computed)
    parts = {}
    for kind, key in (("Basin", "Basin"), ("Precipitation", "Precip"), ("Control", "Control")):
        want = one.get(key)
        entry = next((b for b in top if b.kind == kind and b.name.lower() == want.lower()), None)
        f = file.parent / entry.get("Filename") if entry is not None and entry.get("Filename") else None
        if f is None or not f.exists():
            what = {"Basin": "basin model", "Precipitation": "meteorologic model", "Control": "control specifications"}[kind]
            raise Said(f"The run '{one.name}' uses the {what} '{want}', and " + (f"its file {f.name} is not in {file.parent}." if f is not None else f"{file.name} does not know it."))
        parts[kind] = blocks(read_text(f))
    control = next(b for b in parts["Control"] if b.kind == "Control")
    basin = parts["Basin"]
    metric = next((b.get("Unit System") for b in basin if b.kind == "Basin"), "English").strip().lower() not in ("english", "us customary", "")
    elements = {b.name: Element(b.kind, b.name, b.get("Downstream"), b, metric) for b in basin if b.kind in KINDS}
    also = lambda end: {b.name: b for f in sorted(file.parent.glob(f"*{end}")) for b in blocks(read_text(f))}  # noqa: E731
    begin, end = _moment(control.get("Start Date"), control.get("Start Time")), _moment(control.get("End Date"), control.get("End Time"))
    if begin is None or end is None or not control.num("Time Interval") > 0:
        raise Said(f"The control specifications '{control.name}' have no start, end or time interval that can be read.")
    return Model(file, title, one.name, [b.name for b in runs], one.get("Basin"), elements, parts["Precipitation"], begin, end, control.num("Time Interval"), also(".pdata"), also(".gage"),
                 one.get("DSS File"), metric, one.get("Last Execution Date"))


def drawn(m: Model) -> dict[str, float]:
    """The square miles of each watershed and the miles of each reach as HEC-HMS has them on its map, from the .sqlite that belongs to the basin model. Empty where they were never drawn."""
    out: dict[str, float] = {}
    for name in {e.block.get("File") for e in m.of("Subbasin", "Reach")}:
        f = m.file.parent / name
        if not name.lower().endswith(".sqlite") or not f.is_file():
            continue
        try:
            with closing(sqlite3.connect(f"{f.resolve().as_uri()}?mode=ro", uri=True)) as db:
                srs = next((str(x) for r in db.execute("SELECT * FROM spatial_ref_sys") for x in r if re.match(r"(PROJCS|GEOGCS)\[", str(x))), "")
                for kind, table in (("Subbasin", "subbasin2d"), ("Reach", "reach2d")):
                    sizes: dict[str, float] = {}
                    for who, shape in db.execute(f"SELECT name, GEOMETRY FROM {table}"):
                        sizes[who] = sizes.get(who, 0.0) + _size(bytes(shape), srs)
                    out.update({n: x for n, x in sizes.items() if x > 0 and n in m.elements and m.elements[n].kind == kind})
        except (sqlite3.Error, struct.error, ValueError, TypeError):  # another version's way of keeping its map
            continue
    return out


def _size(shape: bytes, srs: str) -> float:
    """The square miles of a polygon or the miles of a line, in the OGC's well-known binary form."""
    if not srs or shape[:1] not in (b"\x00", b"\x01"):
        return 0.0
    world, unit = srs.startswith("GEOGCS"), [float(x) for x in re.findall(r'UNIT\["[^"]*",\s*([\d.eE+-]+)', srs)]
    round_ = re.search(r"Mercator_Auxiliary_Sphere|Pseudo-?Mercator|Popular_Visualisation", srs, re.I)

    def flat(p: np.ndarray) -> np.ndarray:
        """Meters on a map that keeps areas, and lengths near where it begins."""
        if not world and not round_:
            return p * unit[-1]
        lon, lat = (np.radians(p[:, 0]), np.radians(p[:, 1])) if world else (p[:, 0] / 6378137.0, 2 * np.arctan(np.exp(p[:, 1] / 6378137.0)) - np.pi / 2)
        return np.column_stack([(lon - lon[0]) * np.cos(lat), lat]) * 6371007.0

    def part(at: int) -> tuple[float, int]:
        end = "<" if shape[at] else ">"
        code, n = struct.unpack_from(end + "II", shape, at + 1)
        code = code % 65536 + 1000 if code >= 1 << 31 else code  # GDAL's older way to say that every point has a height
        kind, wide, at, total = code % 1000, {0: 2, 1: 3, 2: 3}.get(code // 1000, 4), at + 9, 0.0
        if kind == 2:
            p = flat(np.frombuffer(shape, end + "f8", n * wide, at).reshape(n, wide)[:, :2])
            return float(np.hypot(*np.diff(p, axis=0).T).sum()), at + 8 * n * wide
        for i in range(n):
            if kind in (5, 6):
                one, at = part(at)
                total += one
            elif kind == 3:
                many = struct.unpack_from(end + "I", shape, at)[0]
                p = flat(np.frombuffer(shape, end + "f8", many * wide, at + 4).reshape(many, wide)[:, :2])
                at += 4 + 8 * many * wide
                p = p - p[0]
                total += (1 if i == 0 else -1) * abs(float(np.sum(p[:-1, 0] * p[1:, 1] - p[1:, 0] * p[:-1, 1]))) / 2  # the rings after the first are holes
        return total, at

    code = struct.unpack_from("<I" if shape[0] else ">I", shape, 1)[0]
    return part(0)[0] / (1609.344 if code % 65536 % 1000 in (2, 5) else 1609.344**2)


def _computed(b: Block) -> datetime:
    return _moment(b.get("Last Execution Date"), b.get("Last Execution Time")) or datetime.min


def _moment(day: str, time: str) -> Optional[datetime]:
    """HEC-HMS writes `31 December 1998` and `24:00`, which is the midnight that ends the day."""
    hms = [int(x) for x in re.findall(r"\d+", time)][:3] + [0, 0, 0]
    for form in ("%d %B %Y", "%d %b %Y"):
        try:
            return datetime.strptime(day.strip(), form) + timedelta(hours=hms[0], minutes=hms[1], seconds=hms[2])
        except (ValueError, OverflowError):
            continue
    return None


@dataclass
class Ran:
    """What HEC-HMS computed. Everything in feet, inches, cubic feet per second and acre-feet."""
    model: Model
    t: np.ndarray  # hours since the start of the run
    series: dict[tuple[str, str], np.ndarray]  # (element in capitals, FLOW | FLOW-COMBINE | PRECIP-LOSS | PRECIP-EXCESS | ELEVATION | STORAGE | ...)
    graphs: dict[str, np.ndarray]  # the unit hydrograph of each watershed, one value per time step
    tables: dict[str, tuple[np.ndarray, np.ndarray]]
    rain: dict[str, dict[str, float]]  # of each gage: minutes between two values, inches in all of its record and in the run, hours from its first to its last rain, values missing in between
    said: str
    version: str = ""
    shapes: dict[str, float] = field(default_factory=dict)  # square miles of each watershed as HEC-HMS has it on its map

    def get(self, element: str, what: str) -> Optional[np.ndarray]:
        return self.series.get((element.upper(), what))


def seconds(m: Model) -> float:
    """How long HEC-HMS works on the run. 17 elements took it about ten times as long over two years in steps of 5 minutes as in steps of an hour."""
    return 6.0 + 8e-5 * len(m.elements) * max((m.end - m.begin).total_seconds() / 60 / max(m.dt_min, 0.1), 1.0)


def _wait(cmd: list[str], p: progress.Progress, timeout_s: float, **how: Any) -> tuple[str, str]:
    """What the program printed. The progress bar goes on meanwhile."""
    end = time.monotonic() + timeout_s
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace", **how) as q:
        ends_with_us(q)
        while True:
            try:
                out, err = q.communicate(timeout=1.0)
                return out or "", err or ""
            except subprocess.TimeoutExpired:
                if time.monotonic() >= end:
                    q.kill()
                    raise
                p.at()


def compute(m: Model, say: Callable[[str], None] = lambda s: None, prog: Optional[Program] = None, timeout_s: float = TIMEOUT_S) -> Ran:
    """Compute a copy of the project. HecError with HEC-HMS's own words when it can't."""
    prog = prog or find_hms()
    if not prog.usable:
        raise HecError(prog.message())
    work = Path(tempfile.mkdtemp(prefix="openeap-hms-"))
    try:
        file, used = copy(m, work), {g for v in m.rain_gages.values() for g in v}
        _own_results(file.parent, m.run)
        spec = {"name": m.file.stem, "folder": str(file.parent), "run": m.run, "dss": f"{RESULTS}.dss", "begin": [_day(m.begin), m.begin.strftime("%H:%M")], "end": [_day(m.end), m.end.strftime("%H:%M")],
                "tables": {n: _record(b) for n, b in m.tables.items() if _record(b)}, "gages": {n: _record(b) for n, b in m.gages.items() if n in used and b.get("Gage Type") == "Precipitation" and _record(b)},
                "out": str(work / "results.json")}
        write_text(work / "spec.json", json.dumps(spec))
        script = Path(__file__).with_name("hms_script_read.py").read_text(encoding="utf-8")
        write_text(work / "read.py", f"SPEC_FILE = {json.dumps(str(work / 'spec.json'))}\n{script}")
        p, timeout_s = progress.of(say), max(timeout_s, 6 * seconds(m))
        p.start("hms", seconds(m))
        say(f"HEC-HMS {prog.version} computes a copy of the run '{m.run}'. Your files stay as they are")
        cmd, env = command(prog, work / "read.py")
        flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
        try:
            printed = _wait(cmd, p, timeout_s, env=env, cwd=str(work), **flags)
        except subprocess.TimeoutExpired:
            raise HecError(f"HEC-HMS did not finish in {timeout_s / 60:.0f} minutes and was stopped.") from None
        except OSError as e:
            raise HecError(f"HEC-HMS could not start: {e}") from None
        said = _said(file.parent, "\n".join(printed))
        d = read_kept(work / "results.json") or {"error": "HEC-HMS wrote no results."}
        return _results(m, d, said, prog.version)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _own_results(folder: Path, run: str) -> None:
    """The run of the copy writes to files of its own. The project's may hold what an earlier computation left, with another time step or window, or may lie outside of the project's folder."""
    for f in folder.glob("*.run"):
        text, raw, inside = read_text(f).split("\n"), f.read_bytes().decode("latin-1").split("\n"), False  # every byte stays as it is, whatever HEC-HMS wrote it in
        for i, ln in enumerate(text[: len(raw)]):
            inside = ln[4:].strip() == run if ln.startswith("Run:") else inside
            if inside and (what := re.match(r"\s+(DSS|Log) File:", ln)):
                raw[i] = f"{what[0]} {RESULTS}.{what[1].lower()}" + ("\r" if raw[i].endswith("\r") else "")
        f.write_bytes("\n".join(raw).encode("latin-1"))


def _record(b: Block) -> list[str]:
    """[file, path name] of the HEC-DSS record that holds a table or what a gage measured. HEC-HMS 4.13 gave the two lines other names."""
    file, path = (next((v for v in map(b.get, names) if v), "") for names in (("Filename", "DSS File Name", "DSS File"), ("Pathname", "DSS Pathname")))
    return [file, path] if file and path else []


def copy(m: Model, work: Path) -> Path:
    """The files of the project that HEC-HMS needs to compute, in a new folder somewhere under `work`. Nothing is written outside of that, wherever the project's files point."""
    here, to = m.file.parent, Path(work, *"abcdefgh"[:DEEP], "model")
    files = [f for f in sorted(here.iterdir()) if f.is_file() and f.suffix.lower() in FILES]
    folders = FOLDERS + ("terrain",) if any(re.search(r"lapse|2D diffusion", v, re.I) for b in [*m.met, *(e.block for e in m.elements.values())] for _, v in b.keys) else FOLDERS  # large, and needed only where heights count
    files += [f for d in folders if (here / d).is_dir() for f in sorted((here / d).rglob("*")) if f.is_file()]
    for b in [*m.tables.values(), *m.gages.values(), *(e.block for e in m.elements.values())]:  # a file that is named by its way from the project's folder
        for k, v in b.keys:
            f = here / Path(*PureWindowsPath(v).parts) if re.search(r"file", k.lower()) and v and not PureWindowsPath(v).is_absolute() else None
            if f is not None and f not in files and f.is_file():
                files.append(f)
    size = sum(f.stat().st_size for f in files) / 1e9
    if size > MOST_GB:
        raise Said(f"The project holds {size:.0f} GB, more than OpenEAP copies. In HEC-HMS, save it under a new name with File, Save As, and take out what this run doesn't need.")
    for f in files:
        there = Path(os.path.normpath(to / f.relative_to(here))) if f.is_relative_to(here) else None
        if there is not None and there.is_relative_to(work):
            there.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, there)
    return to / m.file.name


def _day(t: datetime) -> str:
    return f"{t.day:02d} {t.strftime('%B')} {t.year}"


def _said(folder: Path, console: str) -> str:
    """HEC-HMS's own errors and warnings, each once."""
    text = "\n".join(read_text(f) for f in sorted(folder.glob("*.log"))) + "\n" + console
    lines = [ln.strip() for ln in text.splitlines() if re.search(r"\b(ERROR|WARNING)\b\s+\d", ln) and not re.search(r"Begin updating|was updated from Version|map file .* is missing", ln)]  # both come from making the copy
    return "\n".join(dict.fromkeys(ln.replace(str(folder), "...") for ln in lines))


def _english(units: str, x: Any) -> np.ndarray:
    a = np.asarray(x, float)
    return a * ENGLISH[units.upper().strip()][1] if units.upper().strip() in ENGLISH else a


class Stopped(HecError):
    """HEC-HMS could not compute the run. `ran` holds its words, the tables and the rain, but no results."""

    def __init__(self, message: str, ran: Ran):
        super().__init__(message)
        self.ran = ran


def _results(m: Model, d: dict, said: str, version: str) -> Ran:
    tables = {n: (_english(x["units"][0], x["x"]), _english(x["units"][1], x["y"])) for n, x in d.get("tables", {}).items()}
    rain = {n: {"step_min": float(x["step_min"]), "total_in": float(_english(x["units"], x["total"])), "in_run_in": float(_english(x["units"], x["within"])), "hours": float(x["hours"]), "gaps": x.get("gaps", 0),
                "beside_in": float(_english(x["units"], x.get("beside", 0.0))), "last_in": float(_english(x["units"], x.get("last", 0.0))), "only_grows": x.get("falls") == 0 and x.get("rises", 0) >= 5} for n, x in d.get("rain", {}).items()}
    if d.get("error"):
        last = [ln for ln in str(d["error"]).strip().splitlines() if ln.strip()]
        raise Stopped(f"HEC-HMS could not compute the run '{m.run}'. " + ("It says: " + " ".join([ln for ln in said.splitlines() if "ERROR" in ln][:4]) if "ERROR" in said else last[-1].strip()[:400] if last else ""),
                      Ran(m, np.zeros(0), {}, {}, tables, rain, said, version, drawn(m)))
    series, graphs, t = {}, {}, np.zeros(0)
    for s in d["series"]:
        y = _english(s["units"], s["values"])
        y[np.abs(y) > 1e30] = NAN  # HEC-DSS writes a very large negative number where nothing is known
        if s["what"] == "FLOW-UNIT GRAPH":
            graphs[s["element"].upper()] = y
            continue
        series[(s["element"].upper(), s["what"])] = y
        t = np.asarray(s["hr"], float) if len(s["hr"]) > len(t) else t
    series = {k: np.concatenate([[0.0], v]) if k[1].startswith("PRECIP") and len(v) == len(t) - 1 else v for k, v in series.items()}  # rain falls between two times: the value stands at the second
    series = {k: v for k, v in series.items() if len(v) == len(t)}
    return Ran(m, t, series, graphs, tables, rain, said, version, drawn(m))


def places(names: list[str], most: int = 4) -> str:
    """Names in a sentence: "A, B, C and 5 more"."""
    if len(names) <= most:
        return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
    return f"{', '.join(names[:most - 1])} and {len(names) - most + 1} more"


def outlets(m: Model) -> Iterator[Element]:
    """Where water leaves the model."""
    for e in m.elements.values():
        if not e.down or e.down not in m.elements:
            yield e
