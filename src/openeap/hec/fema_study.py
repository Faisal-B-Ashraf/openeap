"""FEMA's study of the river below a dam, out of the database of the county's flood map (National Flood Hazard Layer), which FEMA gives away without a key or a sign-in: the lines of the cross sections, their
levels in the 100-year flood, and the area and the velocity of the water there, whose product is FEMA's flow."""

from __future__ import annotations

import io
import re
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Callable, Optional, Sequence

import requests
import shapefile
from shapely.geometry import LineString, Point

from ..net import session
from ..research.sources import feet
from .fema_check import Study, StudySection
from .hms_model import HecError

SEARCH = "https://msc.fema.gov/portal/advanceSearch"
MAPS = "https://hazards.fema.gov/nfhlv2/output/County/"
DATABASE = "nfhl.zip"


class NoLevels(HecError):
    """FEMA has published no levels for this river. Asking again brings nothing new, other than after a service that did not answer."""


def own(maps: list[dict], county: str) -> Optional[dict]:
    """The database of this county itself. FEMA's answer also names counties beside it, and not always after it."""
    return next((x for x in maps if str(x.get("product_FILE_PATH")).startswith(county)), None)


def fetch(county: str, to: Path, say: Callable[[str], None] = lambda s: None, name: str = DATABASE, fips: str = "") -> Path:
    """The database of the flood map in force, into the folder `to` under this name. county: FEMA's id of the map, such as 21047C; fips: the county's five digits, where the map is a town's and has a number of another kind."""
    f = Path(to) / name
    if f.exists():
        return f
    say(f"Getting the database of FEMA's flood map {county}")
    web, fips = session(), fips or county[:5]
    form = {"selstate": fips[:2], "selcounty": fips, "selcommunity": county, "searchedCid": county, "method": "search"}
    try:
        x = own((_ask(web, form).get("EFFECTIVE") or {}).get("NFHL_COUNTY_DATA") or [], county)
        if x is None:
            raise NoLevels(f"FEMA has no database of the flood map {county} to download, so there is nothing to compare with.")
        f.parent.mkdir(parents=True, exist_ok=True)
        _download(web, MAPS + x["product_FILE_PATH"], f, say)
    except (requests.RequestException, ValueError) as e:
        raise HecError(f"FEMA's map service did not give the database of the flood map {county} ({type(e).__name__}). Try again later.") from None
    return f


def _ask(web: requests.Session, form: dict, tries: int = 4) -> dict:
    """What FEMA's map service has for a county. It breaks off single requests: one of six on a night in December 2026, and OpenEAP then computed a dam failure in Lexington, Kentucky without FEMA's model of the river."""
    for i in range(tries):
        try:
            r = web.post(SEARCH, data=form, timeout=90)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            if i == tries - 1:
                raise
            time.sleep(2 * 2**i)
    raise AssertionError


def _download(web: requests.Session, url: str, f: Path, say: Callable[[str], None], tries: int = 4) -> None:
    """The server breaks off now and then. The files have up to 200 MB, so the user hears how far it is."""
    part = f.with_name(f.name + ".part")
    for i in range(tries):
        try:
            with web.get(url, timeout=60, stream=True) as r, part.open("wb") as out:
                r.raise_for_status()
                size, got, told = float(r.headers.get("Content-Length") or 0) / 1e6, 0.0, time.time()
                for some in r.iter_content(1 << 20):
                    out.write(some)
                    got += len(some) / 1e6
                    if size and time.time() - told > 10:
                        told = time.time()
                        say(f"FEMA's flood map: {got:.0f} of {size:.0f} MB")
            if got < size - 0.01:
                raise requests.ConnectionError("the download ended too early")
            break
        except requests.RequestException:
            part.unlink(missing_ok=True)
            if i == tries - 1:
                raise
            time.sleep(2 * 2**i)
    part.replace(f)


def table(county: Path, name: str, shapes: bool = False) -> list:
    """Rows of one table of the database as dicts, with their points where asked."""
    out = []
    for f in sorted(county.glob("nfhl*.zip")):  # nfhl.zip is the county's own; others beside it are of counties that the river goes on into
        with zipfile.ZipFile(f) as z:
            base = next((x[:-4] for x in z.namelist() if x.split("/")[-1].upper() == name + ".DBF"), None)
            if base is None:
                continue
            have = {k: io.BytesIO(z.read(x)) for x in z.namelist() for k in ("dbf", "shp", "shx") if x.lower() == f"{base}.{k}".lower()}
            r = shapefile.Reader(encodingErrors="replace", **(have if shapes else {"dbf": have["dbf"]}))
            names = [q[0] for q in r.fields[1:]]
            out += [(dict(zip(names, x.record)), x.shape.points) for x in r.iterShapeRecords()] if shapes else [dict(zip(names, x)) for x in r.iterRecords()]
    return out


def hundred_year(event) -> bool:
    """Whether a row of FEMA's tables is of the 1% flood as it is now. Some counties also have the one with future land use, and the upper and lower bounds of the 1% flood ("1 Percent Plus Chance", "1 Percent Minus Chance")."""
    return re.sub(r"[^a-z0-9+.]+", " ", str(event).lower()).strip() in ("1 percent chance", "1 percent annual chance", "1 percent annual chance flood")


def study(line: list, county: Path, printed: Sequence[dict] = ()) -> Study:
    """line: [lon, lat] down the river from the dam. county: the folder with the database (nfhl.zip). printed: rows of the tables in FEMA's report, where somebody read them (tools/fema_check/study.py)."""
    river = LineString([p[:2] for p in line])
    found, others = [], Counter()
    for a, pts in table(county, "S_XS", shapes=True):
        level = a.get("WSEL_REG")
        if level is None or level <= -8000 or len(pts) < 2:
            continue
        x = LineString([p[:2] for p in pts])
        if not x.intersects(river):
            continue
        if not on_navd88(a.get("V_DATUM")):
            others[str(a["V_DATUM"]).strip()] += 1
            continue
        at = river.project(Point(x.intersection(river).centroid))
        found.append((at, a, pts))
    found = _once(sorted(found, key=lambda q: q[0]))
    rows, several = printed, len(list(county.glob("nfhl*.zip"))) > 1
    key = lambda r, k="XS_LN_ID": (r.get("DFIRM_ID") if several else None, r.get(k))  # noqa: E731 (two counties can use the same numbers)
    each: dict = {}  # what the database itself says of a section in the 1% flood. Some counties give one number to sections of two streams: the row with the section's own level is its
    own_level = {key(a): feet(a, "WSEL_REG") for _, a, _ in found}
    off = lambda r, k: abs((feet(r, "WSEL") if r.get("WSEL") else -9999) - own_level.get(k, 0.0))  # noqa: E731
    for r in table(county, "L_XS_ELEV"):
        if hundred_year(r.get("EVENT_TYP")) and str(r.get("AREA_UNIT")).lower() != "square meters":
            k = key(r)
            if k not in each or off(r, k) <= off(each[k], k):
                each[k] = r
    out, matched = [], 0
    for at, a, pts in found:
        name, level, stn = str(a.get("XS_LTR") or "").strip(), round(feet(a, "WSEL_REG"), 2), a.get("STREAM_STN")
        q: dict = {}
        like = [r for r in rows if r["xs"] == name and abs(r["level"] - level) <= 0.11 and (stn is None or stn <= 0 or abs(r["at"] - stn) <= max(0.02 * stn, 60.0) or abs(r["at"] * 5280 - stn) <= max(0.02 * stn, 60.0))] if name else []
        if like:
            best = next((r for r in like if "flow" in r), like[0])
            q, matched = {k: best[k] for k in ("flow", "area", "velocity") if k in best}, matched + 1
        own = each.get(key(a)) or {}
        if "flow" not in q and (own.get("XS_AREA") or 0) > 1 and (own.get("VELOCITY") or 0) >= 0.05:
            q = {"area": own["XS_AREA"], "velocity": own["VELOCITY"]}
        bed = a.get("STRMBED_EL")
        out.append(StudySection(name or f"{stn:g}", level, line=[list(p[:2]) for p in pts], station=stn, bed=round(feet(a, "STRMBED_EL"), 2) if bed is not None and bed > -8000 else None, stream=str(a.get("WTR_NM") or ""), **q))
    printed_on_the_map = {str(a.get("WTR_NM") or "") for _, a, _ in found if "MAPPED" in (t := str(a.get("XS_LN_TYP")).upper()) and not t.endswith("NOT MAPPED")}
    for x, (_, a, _) in zip(out, found):  # at 30 dams this told zone A from zone AE without a mistake (December 2026)
        x.approximate = bool(a.get("XS_LN_TYP")) and x.stream not in printed_on_the_map
    streams = Counter(x.stream for x in out)
    datum = Counter(str(a.get("V_DATUM")) for _, a, _ in found)
    n = [{k: r.get(k) for k in ("WTR_NM", "CHANNEL_N", "OVERBANK_N", "LANDCOVER")} for r in table(county, "L_MANNINGSN") if any(s.lower() in str(r.get("WTR_NM")).lower() for s in streams)]
    cfs, sqmi = (lambda r: r["DISCH"] * (35.3147 if str(r.get("DISCH_UNIT")).upper() == "CMS" else 1.0)), (lambda r: max(r["DRAIN_AREA"] or 0.0, 0.0) * (0.386102 if "Kilom" in str(r.get("AREA_UNIT")) else 1.0))
    nodes = [{"place": r.get("NODE_DESC"), "sqmi": round(sqmi(r), 3), "cfs": round(cfs(r), 1), "at": (t := where.get(key(r, "NODE_ID"), ({}, None)))[1], "stream": t[0].get("WTR_NM")} for where in
             [{key(a, "NODE_ID"): (a, p[0] if p else None) for a, p in table(county, "S_NODES", shapes=True)}] for r in table(county, "L_SUMMARY_DISCHARGES")
             if (r.get("DISCH") or 0) > 0 and hundred_year(r.get("EVENT_TYP")) and where.get(key(r, "NODE_ID"), ({}, None))[0].get("WTR_NM") in streams]
    maps = [str(a.get("DFIRM_ID") or "") for _, a, _ in found]
    return Study(", ".join(streams), "FEMA " + (", ".join(dict.fromkeys(maps)) if all(maps) and maps else county.name), out, datum=",".join(datum) if found else ",".join(others), roughness=n, nodes=nodes)


def on_navd88(datum) -> bool:
    """Whether FEMA's levels stand on NAVD 88, as the lidar and OpenEAP's models do. In December 2026 the maps of about 80 counties and towns, among them Fairfax in Virginia and Hennepin in Minnesota, still had cross sections
    on NGVD 29, which lies up to 1.5 ft beside it in the East and the Middle West and 2 to 5 ft in the West. FEMA's model gives FEMA's levels there, too, and it would stand that far too high or too low in the valley.
    NP: not populated."""
    return str(datum or "").strip().upper().replace(" ", "") in ("", "NONE", "NP", "NAVD88", "NAVD1988", "NGVD88")


def _once(found: list[tuple]) -> list[tuple]:
    """Where the river is the line between two counties, the maps of both can have the same cross section. It counts once."""
    out: list[tuple] = []
    for q in found:
        same = (p for p in reversed(out) if abs(p[0] - q[0]) < 0.0005 and p[1].get("DFIRM_ID") != q[1].get("DFIRM_ID") and abs(feet(p[1], "WSEL_REG") - feet(q[1], "WSEL_REG")) <= 0.11)  # 0.0005 degrees: 150 ft
        if next(same, None) is None:
            out.append(q)
    return out
