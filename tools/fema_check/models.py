"""FEMA's own HEC-RAS models for the lab's dams: out of the Engineering Library (library.py), those with cross sections on the river below a dam, each with the steady flow file that has its 100-year flood.

    python models.py <NID> ...

They go to SHARED/models/<NID>/<n>.g01 and .f01, with models.json (case, file, sections on the river, first and last mile). run.py takes them from there."""

from __future__ import annotations

import csv
import io
import json
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import run as R
from library import Library
from shapely.geometry import LineString

FIRST_MI, FEWEST = 6.0, 2  # a model that begins further down, or has fewer sections on the river, is of no use
OTHER = re.compile(r"backup|dummy|points_|spatial|report|wsel|depth|grid|photo", re.I)  # files of the library that hold no model
BASE = re.compile(r"(?<![A-Z])BLE(?![a-z])|[Bb]ase.?[Ll]evel")  # base level engineering: approximate, gigabytes, and FEMA prints no level from it on a map
SYSTEMS = re.compile(r"NAD83 /|NAD27 /|NAD83\(HARN\) /|NAD83\(2011\) /")
NOT_STATE = re.compile(r"BLM|Conus|Albers|Lambert Conf|Contig|Great Lakes|UTM.*ftUS")


def text(b: bytes) -> str:
    return b.decode("cp1252", "replace").replace("\r", "")


def geometries(z: zipfile.ZipFile, deep: int = 0):
    """(name, bytes, the other files of its folder by name) for each geometry file, also in archives inside the archive."""
    names = z.namelist()
    for n in names:
        if re.search(r"\.g\d\d$", n, re.I) and not n.split("/")[-1].lower().startswith("backup"):
            stem = n[:-4]
            yield n, z.read(n), {m[len(stem) + 1:].lower(): z.read(m) for m in names if re.fullmatch(re.escape(stem) + r"\.(p\d\d|f\d\d|prj)", m, re.I)}
        elif n.lower().endswith(".zip") and deep < 2:
            try:
                yield from ((f"{n}!{a}", b, c) for a, b, c in geometries(zipfile.ZipFile(io.BytesIO(z.read(n))), deep + 1))
            except zipfile.BadZipFile:
                pass


def lines(b: bytes) -> list[np.ndarray]:
    from openeap.hec.their_model import _numbers

    out = []
    for m in re.finditer(r"XS GIS Cut Line=(\d+)\n((?:[ \d.\-]+\n)+)", text(b)):
        v = _numbers(m[2].split("\n"), 16, 2 * int(m[1]))
        if len(v) == 2 * int(m[1]):
            out.append(np.reshape(v, (-1, 2)))
    return out


def flow_file(g: str, beside: dict[str, bytes]) -> bytes | None:
    """The flow file with the 100-year flood that a plan of this geometry uses, the present plan first."""
    from openeap.hec.their_model import hundred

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


def rivers(flowline: list) -> list[tuple[int, LineString]]:
    """The river in every coordinate system in use there."""
    from pyproj import Transformer
    from pyproj.aoi import AreaOfInterest
    from pyproj.database import query_crs_info
    from pyproj.enums import PJType

    p = np.array(flowline, float)[:, :2]
    x, y = p[len(p) // 2]
    return [(int(c.code), LineString(np.column_stack(Transformer.from_crs(4326, int(c.code), always_xy=True).transform(*p.T))))
            for c in query_crs_info(auth_name="EPSG", pj_types=PJType.PROJECTED_CRS, area_of_interest=AreaOfInterest(x - 0.05, y - 0.05, x + 0.05, y + 0.05))
            if SYSTEMS.search(c.name) and not NOT_STATE.search(c.name)]


def on_river(b: bytes, there: list[tuple[int, LineString]], miles: float) -> tuple[int, float, float]:
    """How many sections of a geometry file cross the river, and from what mile to what mile."""
    cuts, best = lines(b), (0, 0.0, 0.0)
    for _, line in there if len(cuts) >= FEWEST else ():
        a, c, d, e = line.bounds
        near = [p for p in cuts if p[:, 0].max() > a and p[:, 0].min() < d and p[:, 1].max() > c and p[:, 1].min() < e]
        if len(near) < max(FEWEST, best[0]):
            continue
        at = [line.project(g.centroid, normalized=True) * miles for p in near if not (g := LineString(p).intersection(line)).is_empty]
        if len(at) > best[0]:
            best = (len(at), round(float(min(at)), 2), round(float(max(at)), 2))
    return best


def bundle(lib: Library, x, numbers: list[str], to: Path, size: int = 80) -> int:
    """Download these files. The library fails on some large bundles, so they get smaller. Returns how many files it never gave."""
    lost = 0
    for i in range(0, len(numbers), size):
        part = numbers[i:i + size]
        try:
            lib.download(x, part, to)
        except (ValueError, OSError):
            if size <= 5:
                lost += len(part)
                if lost > 15 and lost == i + len(part):  # nothing at all so far
                    return len(numbers)
            else:
                lost += bundle(lib, x, part, to, max(size // 4, 5))
    return lost


def fetch(nid: str, state: str, where: str) -> list[dict]:
    """Everything the library has for this dam's river."""
    lib, home, found, seen, lost = Library(), R.HOME / "models" / "by", [], set(), 0
    line = R.flowline(R.project(nid))
    miles = LineString(line).length and sum(np.hypot((a[0] - b[0]) * np.cos(np.radians(a[1])), a[1] - b[1]) for a, b in zip(line[:-1], line[1:])) * 69.09
    there, zips = rivers(line), []
    for x in lib.search(state, where[:5]):
        if not x.details:
            continue
        files = {p: n for p, n in lib.files(x).items() if not BASE.search(p)}
        # the plans and flows stand beside the geometry
        folders = {p.rsplit("/", 1)[0] for p in files if re.search(r"\.g\d\d$", p, re.I) and not OTHER.search(p.split("/")[-1])}
        want = [n for p, n in files.items() if (p.lower().endswith(".zip") and not OTHER.search(p)) or (p.rsplit("/", 1)[0] in folders and re.search(r"\.(g\d\d|f\d\d|p\d\d|prj)$", p, re.I))]
        if not want:
            continue
        to = home / f"{x.case}_{x.number}"
        if not (to / "done").exists():
            to.mkdir(parents=True, exist_ok=True)
            gone = bundle(lib, x, want, to)
            (to / "done").write_text(str(gone))
        lost += int((to / "done").read_text() or 0)
        zips += [(x.case, z) for z in sorted(to.glob("*.zip"))]
    out = R.SHARED / "models" / nid
    for case, z in zips:
        for name, b, beside in geometries(zipfile.ZipFile(z)):
            many, a, c = on_river(b, there, miles)
            if many < FEWEST or a > FIRST_MI or hash(b) in seen:
                continue
            seen.add(hash(b))
            f = flow_file(name[-3:].lower(), beside)
            out.mkdir(parents=True, exist_ok=True)
            k = len(found) + 1
            metric = "SI Units" in text(beside.get("prj", b""))
            if metric:
                from openeap.hec.hms_model import HecError
                from openeap.hec.their_model import in_feet

                try:
                    b, f = (x.encode("cp1252", "replace") for x in in_feet(b.decode("cp1252", "replace"), (f or b"").decode("cp1252", "replace")))
                    f = f or None
                except HecError:
                    f = None  # without a flow run.py leaves it alone
            (out / f"{k}.g01").write_bytes(b)
            if f is not None:
                (out / f"{k}.f01").write_bytes(f)
            found.append({"n": k, "case": case, "file": name, "sections": many, "from_mi": a, "to_mi": c, "flow": f is not None, "metric": metric})
    if found or lost:
        out.mkdir(parents=True, exist_ok=True)
        (out / "models.json").write_text(json.dumps({"models": found, "files_the_library_did_not_give": lost}, indent=1))
    return found


def main() -> None:
    dams = {x["nid_id"]: x for x in csv.DictReader((R.SHARED / "dams.csv").open())}
    for nid in sys.argv[1:]:
        t = time.time()
        try:
            got = fetch(nid, dams[nid]["state"], dams[nid]["county_map"])
            print(nid, f"{time.time() - t:.0f} s", [(m["file"].split("/")[-1], m["sections"], m["from_mi"], m["to_mi"], m["flow"]) for m in got], flush=True)
        except Exception as e:  # noqa: BLE001 (one dam must not end the others)
            print(nid, f"{type(e).__name__}: {str(e)[:200]}", flush=True)


if __name__ == "__main__":
    main()
