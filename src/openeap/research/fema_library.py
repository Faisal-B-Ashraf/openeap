"""FEMA's own HEC-RAS models of the river below a dam, out of FEMA's Engineering Library, as far as FEMA lets everybody download them. No key and no sign-in: these are the requests that the library's own
web page makes.

look() asks for the studies of a county, gets the geometry files of their HEC-RAS models and keeps those with cross sections across the river. Which of these is the model behind FEMA's published levels only
a run can tell (hec/fema_model.py)."""

from __future__ import annotations

import html
import io
import re
import tempfile
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Optional, Sequence
from urllib.parse import urljoin

import numpy as np
import requests
from shapely.geometry import LineString

from ..net import session

HOST = "https://hazards.fema.gov"
PAGE = HOST + "/wps/portal/frisel"
FILES = HOST + "/femaportal/wps/PA_MIPSearchEngine/FileDownloadServlet"
HYDRAULIC = "DevHydraulicData"
FIRST_MI, FEWEST = 6.0, 2  # a model that begins further down the river, or has fewer sections across it, is of no use
OTHER = re.compile(r"backup|dummy|points_|spatial|report|wsel|depth|grid|photo|contour|terrain|topo|survey", re.I)  # files of the library that hold no model
BASE = re.compile(r"(?<![A-Z])BLE(?![a-z])|[Bb]ase.?[Ll]evel")  # base level engineering: approximate, gigabytes, and FEMA prints no level from it on a map
GEOMETRY = re.compile(r"\.g\d\d$", re.I)
BESIDE = r"\.(p\d\d|f\d\d|prj)"  # what belongs to a geometry file and has its name: plans, steady flows, the project
SYSTEMS = re.compile(r"NAD83 /|NAD27 /|NAD83\(HARN\) /|NAD83\(2011\) /")
NOT_STATE = re.compile(r"BLM|Conus|Albers|Lambert Conf|Contig|Great Lakes|UTM.*ftUS")
WATER = {"creek", "crk", "ck", "cr", "branch", "br", "run", "river", "riv", "fork", "fk", "brook", "bk", "bayou", "hollow", "ditch", "stream", "drain", "slough", "canal"}
NO_NAME = {"tr", "trib", "tribs", "tributary", "tributaries", "unnamed", "unt", "un", "unk", "unknown", "of", "to", "the", "off", "offstream", "os", "a", "s", "no", "none", "local", "natural", "number", "and"}
NOT_MODELS = re.compile(r"dem|lidar|ortho|image|firm|shape|gis|hydrolog|hms|soil|land.?use|metadata", re.I)  # archives without the river's name that are not opened
STAGES = (0, 1, 2)  # look() first at the files named after the river, then at those with its name somewhere in their path, then at all others
MOST = {0: (40, 8), 1: (40, 8), 2: (150, 12)}  # how many geometry files and archives of a study it downloads in each stage
AT_ONCE, ARCHIVES_AT_ONCE = 40, 2  # the library fails on some large bundles
GIVES_NOTHING = 6  # after so many files of a study one by one without any success the others are not asked for
LARGE_MB = 400.0
FIPS = dict(zip("01 02 04 05 06 08 09 10 11 12 13 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 44 45 46 47 48 49 50 51 53 54 55 56 72".split(),
                "AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY PR".split()))


class LibraryError(ValueError):
    """The library did not answer, or not as its page did when this was written."""


@dataclass
class Study:
    """One delivery of a study. A case number can have several of them."""
    case: str
    name: str
    number: str  # the library's own; empty: only on request
    date: str
    details: str  # the address of its list of files; empty: only on request


@dataclass
class Model:
    """A geometry file with cross sections across the river, and what the library has with it."""
    case: str
    study: str
    date: str
    file: str  # its path in the library, "!" before the path inside an archive
    sections: int
    from_mi: float
    to_mi: float
    geometry: bytes = field(repr=False)
    flows: Optional[bytes] = field(default=None, repr=False)  # the steady flow file with the 100-year flood
    metric: bool = False


@dataclass
class Looked:
    """What a search has found and what it has left out."""
    models: list[Model] = field(default_factory=list)  # the longest first
    studies: list[Study] = field(default_factory=list)
    files: int = 0  # geometry files that were looked at
    left: int = 0  # geometry files and archives that were not: without the river's name in their path, or too many
    lost: int = 0  # files that the library did not give


class Library:
    def __init__(self, say: Callable[[str], None] = lambda s: None):
        self.s, self.say = session(), say
        self.asked: dict[tuple, list[Study]] = {}
        self.lists: dict[str, dict[str, str]] = {}

    def _ask(self, how: str, url: str, tries: int = 4, **more) -> requests.Response:
        for i in range(tries):
            try:
                r = self.s.request(how, url, timeout=150, **more)
                r.raise_for_status()
                return r
            except requests.RequestException as e:
                if i == tries - 1:
                    raise LibraryError(f"FEMA's Engineering Library did not answer ({type(e).__name__}). Try again later.") from None
                time.sleep(2 * 2**i)
        raise AssertionError

    def search(self, state: str, county: str, kind: str = HYDRAULIC) -> list[Study]:
        """state: its two letters; county: five digits. The library gives files only to a session that has searched for them."""
        if (state, county, kind) in self.asked:
            return self.asked[state, county, kind]
        t = self._ask("GET", PAGE).text
        i = t.find('name="advancedSearchForm"')
        f = t[t.rfind("<form", 0, i):t.find("</form>", i)] if i >= 0 else ""
        if not (to := re.search(r'action="([^"]*)"', f)):
            raise LibraryError("The search page of FEMA's Engineering Library looks different now, and OpenEAP can't read it.")
        d = {n: "-1" for n in re.findall(r'<select name="([^"]*)"', f)}
        for m in re.findall(r"<input[^>]*>", f):
            n, v = re.search(r'name="([^"]*)"', m), re.search(r'value="([^"]*)"', m)
            if n and 'type="submit"' not in m:
                d[n[1]] = v[1] if v else ""
        d |= {"advancedSearchDto.stAbbrev": state, "advancedSearchDto.countyFips": county, "advancedSearchDto.productTypeId": kind}
        t = self._ask("POST", HOST + html.unescape(to[1]), files={k: (None, v) for k, v in d.items()}).text
        out = self.asked[state, county, kind] = []
        while True:
            for part in re.split(r'<tr style="height:20px;">', t)[1:]:
                words = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]*>", " ", part)))
                if not (case := re.search(r"FEMA Case Number:\s*(.*?) - ", words)):
                    continue
                number, link = re.search(r"downloadLink\('(\d+)'", part), re.search(r'href="([^"]*resultDetai[^"]*)"', part)
                name, date = re.search(r"Project ID/Name:\s*(.*?)\s*\|", words), re.search(r"Effective Date:\s*([\d/]*)", words)
                out.append(Study(case[1], name[1] if name else "", number[1] if number else "", date[1] if date else "", HOST + html.unescape(link[1]) if link else ""))
            more = re.search(r'href="([^"]*)"[^>]*>\s*(?:<[^>]*>\s*)*(?:Next|&gt;|&rsaquo;)', t)
            if not more or len(out) > 500 or not more[1].startswith("/"):
                return out
            t = self._ask("GET", HOST + html.unescape(more[1])).text

    def files(self, x: Study) -> dict[str, str]:
        """{path: number} of all files of a study."""
        if x.details in self.lists:
            return self.lists[x.details]
        t = self._ask("GET", x.details).text
        got = re.search(r'id="regId"[^>]*value="(\d+)"', t) or re.search(r"registrationId!(\d+)", x.details)
        x.number = x.number or (got[1] if got else "")
        out = self.lists[x.details] = {html.unescape(p): n for n, p in re.findall(r'<input type="checkbox"[^>]*value="(\d+)"[^>]*>\s*&nbsp;\s*</td>\s*<td><label[^>]*>([^<]*)</label>', t)}
        return out

    def download(self, x: Study, numbers: Sequence[str], to: Path, wait_s: float = 300.0) -> list[Path]:
        """to: a folder. The library packs the files first, which can take minutes."""
        t = self._ask("GET", FILES, params={"operation": "generateId", "regId": x.number, "nspcasenum": x.case, "regFileIds": ",".join(numbers)}).text
        if not (found := re.search(r"bundleBeanID\s*=\s*['\"]?([^'\";\s]+)", t)):
            raise LibraryError("FEMA's Engineering Library gave no number for the download.")
        d = self._json("POST", data={"operation": "bundle", "bundleId": found[1]})
        begin = time.time()
        while time.time() - begin < wait_s:
            if d.get("status") == "ERROR":
                raise LibraryError(f"FEMA's Engineering Library says: {d.get('message')}")
            if d.get("status") == "COMPLETED":
                out = []
                for i in range(1, int(d["dto"]["numberOfZipFiles"]) + 1):
                    name = d["dto"]["baseZipFileName"] + (f"_{i}" if i > 1 else "") + ".zip"
                    out.append(self._keep(urljoin(HOST, d["baseZipUrl"] + "/" + name), Path(to) / f"{len(list(Path(to).iterdir()))}.zip"))
                return out
            time.sleep(3)
            d = self._json("GET", params={"operation": "checkStatus", "bundleId": found[1]})
        raise LibraryError("FEMA's Engineering Library took too long to pack the files.")

    def _json(self, how: str, **more) -> dict:
        try:
            return self._ask(how, FILES, **more).json()
        except ValueError as e:
            if isinstance(e, LibraryError):
                raise
            raise LibraryError("FEMA's Engineering Library gave an answer that OpenEAP can't read.") from None

    def _keep(self, url: str, f: Path) -> Path:
        r, size = self._ask("GET", url, stream=True), 0
        try:
            with f.open("wb") as out:
                for part in r.iter_content(1 << 20):
                    size += len(part)
                    if size > LARGE_MB * 1e6:
                        raise LibraryError(f"The files are larger than {LARGE_MB:g} MB.")
                    out.write(part)
        except (LibraryError, requests.RequestException) as e:
            f.unlink(missing_ok=True)
            raise e if isinstance(e, LibraryError) else LibraryError(f"The download from FEMA's Engineering Library broke off ({type(e).__name__}).") from None
        return f

    def bundle(self, x: Study, numbers: Sequence[str], to: Path, size: int = AT_ONCE) -> int:
        """Download these files, fewer at once where the library fails. How many it did not give."""
        lost = 0
        for i in range(0, len(numbers), size):
            part = numbers[i:i + size]
            try:
                self.download(x, part, to)
            except LibraryError:
                lost += len(part) if size == 1 else self.bundle(x, part, to, size // 5 or 1)
                if lost >= GIVES_NOTHING and not any(Path(to).iterdir()):
                    return lost + max(len(numbers) - i - size, 0)
        return lost


def core(name: str) -> str:
    """What is left of a river's name without the words that many of them have, in letters only: Blue Eye Creek Tributary 2 and TR BLUE EYE CR both give blueeye."""
    words = re.sub(r"[^a-z ]", " ", str(name).lower().replace("'s", "s")).split()
    return "".join(w for w in words if w not in WATER and w not in NO_NAME)


def nearness(files: Sequence[str], names: Sequence[str]) -> dict[str, int]:
    """The geometry files and archives among a study's files, and how likely each is of this river: 0 where a folder or the file has just one of its names, 1 where a name stands in the path, 2 where it does not."""
    keys = {k for n in names if len(k := core(n)) >= 4}
    out = {}
    for p in files:
        last = p.split("/")[-1]
        if not (GEOMETRY.search(p) or last.lower().endswith(".zip")) or OTHER.search(last) or BASE.search(p) or "backup" in p.lower():
            continue
        whole, parts = re.sub(r"[^a-z]", "", p.lower()), [core(q) for q in re.sub(r"\.\w+$", "", p).split("/")]
        out[p] = 0 if keys & set(parts) else 1 if any(k in whole for k in keys) else 2
    return out


def geometries(z: zipfile.ZipFile, deep: int = 0) -> Iterator[tuple[str, bytes, dict[str, bytes]]]:
    """(name, content, the plans, flows and project beside it by the end of their names) for each geometry file, also in archives inside the archive."""
    names = z.namelist()
    for n in names:
        if GEOMETRY.search(n) and not n.split("/")[-1].lower().startswith("backup"):
            stem = n[:-4]
            yield n, z.read(n), {m[len(stem) + 1:].lower(): z.read(m) for m in names if re.fullmatch(re.escape(stem) + BESIDE, m, re.I)}
        elif n.lower().endswith(".zip") and deep < 2:
            try:
                yield from ((f"{n}!{a}", b, c) for a, b, c in geometries(zipfile.ZipFile(io.BytesIO(z.read(n))), deep + 1))
            except zipfile.BadZipFile:
                pass


def _opened(folder: Path) -> Iterator[tuple[str, bytes, dict[str, bytes]]]:
    for f in sorted(folder.glob("*.zip")):
        try:
            with zipfile.ZipFile(f) as z:
                yield from geometries(z)
        except zipfile.BadZipFile:
            continue


def text(b: bytes) -> str:
    return b.decode("cp1252", "replace").replace("\r", "")


def cut_lines(b: bytes) -> list[np.ndarray]:
    """The cross sections of a geometry file on the map."""
    from ..hec.their_model import _numbers

    out = []
    for m in re.finditer(r"XS GIS Cut Line=(\d+)\n((?:[ \d.\-]+\n)+)", text(b)):
        v = _numbers(m[2].split("\n"), 16, 2 * int(m[1]))
        if len(v) == 2 * int(m[1]):
            out.append(np.reshape(v, (-1, 2)))
    return out


def flow_file(g: str, beside: dict[str, bytes]) -> Optional[bytes]:
    """The flow file with the 100-year flood that a plan of this geometry (g01) uses, the present plan first."""
    from ..hec.their_model import hundred

    now = re.search(r"Current Plan=(p\d\d)", text(beside.get("prj", b"")))
    plans = sorted((k for k in beside if k[0] == "p" and k != "prj"), key=lambda k: (now is None or k != now[1], k))

    def flood(f: bytes) -> bool:
        m = re.search(r"Profile Names=(.*)", text(f))
        return m is not None and bool(hundred(m[1].split(",")))

    for p in plans:
        t = text(beside[p])
        if f"Geom File={g}" in t and (m := re.search(r"Flow File=(f\d\d)", t)) and m[1] in beside and flood(beside[m[1]]):
            return beside[m[1]]
    return next((b for k, b in sorted(beside.items()) if k[0] == "f" and flood(b)), None)


def miles(line: Sequence) -> float:
    """The length of a line of [lon, lat]."""
    return float(sum(np.hypot((a[0] - b[0]) * np.cos(np.radians(a[1])), a[1] - b[1]) for a, b in zip(line[:-1], line[1:])) * 69.09)


def rivers(line: Sequence) -> list[tuple[int, LineString]]:
    """The river in every coordinate system in use there: a geometry file does not say which one is its own."""
    from pyproj import Transformer
    from pyproj.aoi import AreaOfInterest
    from pyproj.database import query_crs_info
    from pyproj.enums import PJType

    p = np.array([q[:2] for q in line], float)
    x, y = p[len(p) // 2]
    return [(int(c.code), LineString(np.column_stack(Transformer.from_crs(4326, int(c.code), always_xy=True).transform(*p.T))))
            for c in query_crs_info(auth_name="EPSG", pj_types=PJType.PROJECTED_CRS, area_of_interest=AreaOfInterest(x - 0.05, y - 0.05, x + 0.05, y + 0.05))
            if SYSTEMS.search(c.name) and not NOT_STATE.search(c.name)]


def on_river(b: bytes, there: list[tuple[int, LineString]], long_mi: float) -> tuple[int, float, float]:
    """How many sections of a geometry file cross the river (rivers), and from what mile to what mile. long_mi: how long the river's line is."""
    cuts, best = cut_lines(b), (0, 0.0, 0.0)
    for _, line in there if len(cuts) >= FEWEST else ():
        a, c, d, e = line.bounds
        near = [p for p in cuts if p[:, 0].max() > a and p[:, 0].min() < d and p[:, 1].max() > c and p[:, 1].min() < e]
        if len(near) < max(FEWEST, best[0]):
            continue
        at = [line.project(g.centroid, normalized=True) * long_mi for p in near if not (g := LineString(p).intersection(line)).is_empty]
        if len(at) > best[0]:
            best = (len(at), round(float(min(at)), 2), round(float(max(at)), 2))
    return best


def look(line: Sequence, county: str, names: Sequence[str], folder: Path, say: Callable[[str], None] = lambda s: None, stage: int = 0, lib: Optional[Library] = None, first_mi: float = FIRST_MI) -> Looked:
    """The models of the library with cross sections on this river. line: [lon, lat] down the river from the dam; county: five digits; names: what the river is called there.
    folder: for the downloads, which are deleted again. stage: one of STAGES. first_mi: a model has to begin above this mile."""
    lib, out, long_mi, there = lib or Library(say), Looked(), miles(line), rivers(line)
    if county[:2] not in FIPS:
        raise LibraryError(f"No state has the county number {county}.")
    out.studies = lib.search(FIPS[county[:2]], county)
    seen: set[int] = set()
    todo = []
    for x in (x for x in out.studies if x.details):
        files = lib.files(x)
        near = nearness(list(files), names)
        geometry, archives = (sorted((p for p, k in near.items() if k == stage and bool(GEOMETRY.search(p)) == g and (g or stage < 2 or not NOT_MODELS.search(p.split("/")[-1]))), key=lambda p: (len(p), p)) for g in (True, False))
        took = [*geometry[:MOST[stage][0]], *(archives[:MOST[stage][1]] if stage < 2 or len(archives) <= MOST[stage][1] else [])]
        out.left += sum(k >= stage for k in near.values()) - len(took)
        todo.append((x, files, took))
    if many := sum(len(p) for _, _, p in todo):
        say(f"FEMA's Engineering Library: getting {many} {'file' if many == 1 else 'files'}, to see which of them have cross sections on this river")
    for x, files, paths in todo:
        if paths:
            _of_study(lib, x, files, paths, folder, there, long_mi, seen, out, first_mi)
    out.models.sort(key=lambda m: -m.sections)
    return out


def _of_study(lib: Library, x: Study, files: dict[str, str], paths: list[str], folder: Path, there: list, long_mi: float, seen: set[int], out: Looked, first_mi: float) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as a, tempfile.TemporaryDirectory(dir=folder) as b:
        for at_once, some in ((AT_ONCE, [p for p in paths if GEOMETRY.search(p)]), (ARCHIVES_AT_ONCE, [p for p in paths if not GEOMETRY.search(p)])):
            out.lost += lib.bundle(x, [files[p] for p in some], Path(a), at_once)
        alone = []
        for name, content, beside in _opened(Path(a)):
            out.files += 1
            sections, first, last = on_river(content, there, long_mi)
            if sections < FEWEST or first > first_mi or hash(content) in seen:
                continue
            seen.add(hash(content))
            m = Model(x.case, x.name, x.date, name, sections, first, last, content)
            out.models.append(m)
            if beside:
                _with(m, beside)
            else:
                alone.append(m)
        if alone:  # the files that belong to it, now that it is on the river
            stems = {re.sub(GEOMETRY, "", m.file): m for m in alone}
            more = [n for p, n in files.items() if any(re.fullmatch(re.escape(s) + r"(\.g\d\d|" + BESIDE + ")", p, re.I) for s in stems)]
            out.lost += lib.bundle(x, more, Path(b))
            for name, content, beside in _opened(Path(b)):
                if (m := next((m for m in alone if m.file == name and m.geometry == content), None)) is not None:
                    _with(m, beside)


def _with(m: Model, beside: dict[str, bytes]) -> None:
    m.flows = flow_file(m.file[-3:].lower(), beside)
    m.metric = "SI Units" in text(beside.get("prj", b""))
