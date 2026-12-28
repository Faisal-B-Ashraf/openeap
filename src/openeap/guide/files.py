"""Read the files an engineer already has and turn them into project inputs.

Every reader returns the value, plain-language notes on how it was read (columns, units,
conversions, anything computed), and problems that stop it from being used.
"""

from __future__ import annotations

import csv
import io
import math
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from ..plain import number

FILE_KINDS = {
    "stage_storage": "Stage-storage or stage-area table (CSV or Excel): elevation plus storage and/or surface area",
    "outlets": "Spillway table (CSV or Excel): name, crest elevation, length, weir coefficient, and for a pipe or gates the flow at the top of the dam in place of the length",
    "downstream": "Downstream locations (CSV or Excel): name, type, latitude, longitude, river mile",
    "contacts": "Notification contacts (CSV or Excel): role, organization, name, phone, levels, notifies",
    "atlas14": "NOAA Atlas 14 precipitation-depth CSV from PFDS",
    "ras_results": "HEC-RAS results exported in the OpenEAP format, zipped (see docs/ras_results_format.md)",
    "parcels": "County tax parcels: a zipped shapefile (with its .prj), a GeoPackage or GeoJSON",
    "document": "A report, drawing index or letter (PDF, Word or text) to read values from",
}

ACFT_PER_M3 = 1 / 1233.48184
FT_PER_M = 1 / 0.3048


@dataclass
class FileResult:
    kind: str
    value: Any = None
    notes: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    saved_as: Optional[str] = None

    @property
    def ok(self) -> bool:
        return not self.problems and self.value is not None


# =============================================================================
# Tables
# =============================================================================


def read_rows(data: bytes, filename: str) -> list[dict[str, str]]:
    ext = Path(filename).suffix.lower()
    if ext in (".xlsx", ".xlsm"):
        try:
            import openpyxl
        except ImportError as e:  # pragma: no cover
            raise ValueError("Reading Excel needs openpyxl (pip install openpyxl), or save the sheet as CSV.") from e
        ws = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True).worksheets[0]
        grid = [["" if c is None else str(c) for c in row] for row in ws.iter_rows(values_only=True)]
    else:
        text = data.decode("utf-8-sig", errors="replace")
        try:
            dialect = csv.Sniffer().sniff(text[:4096], delimiters=",\t;")
        except csv.Error:
            dialect = csv.excel
        grid = list(csv.reader(io.StringIO(text), dialect))
    grid = [r for r in grid if any(str(c).strip() for c in r)]
    if not grid:
        return []
    # header = first row with at least two non-numeric cells
    h = 0
    for i, r in enumerate(grid[:20]):
        if sum(1 for c in r if str(c).strip() and not _isnum(c)) >= 2:
            h = i
            break
    head = [str(c).strip() for c in grid[h]]
    return [{head[j]: str(r[j]).strip() for j in range(min(len(head), len(r))) if head[j]} for r in grid[h + 1:]]


def _isnum(s: Any) -> bool:
    try:
        float(str(s).replace(",", ""))
        return True
    except ValueError:
        return False


def _num(s: Any) -> Optional[float]:
    try:
        return number(s)
    except ValueError:
        return None


def _key(h: str) -> str:
    return re.sub(r"[^a-z0-9]", "", h.lower())


def _find(headers: list[str], *tokens: str, exclude: tuple[str, ...] = ()) -> Optional[str]:
    for t in tokens:
        for h in headers:
            k = _key(h)
            if t in k and not any(x in k for x in exclude):
                return h
    return None


def _elev_factor(header: str) -> tuple[float, str]:
    h = header.lower()
    if re.search(r"\(m\)|\bm\b|meter|metre", h) and "ft" not in h:
        return FT_PER_M, "meters, converted to ft"
    return 1.0, "ft"


def _storage_factor(header: str) -> tuple[float, str]:
    h = header.lower().replace(" ", "")
    if any(x in h for x in ("m3", "m^3", "cubicm", "m³")):
        return ACFT_PER_M3, "cubic meters, converted to acre-ft"
    if any(x in h for x in ("ft3", "cuft", "cf)", "cubicf")):
        return 1 / 43560.0, "cubic ft, converted to acre-ft"
    if any(x in h for x in ("mg)", "milliongal")):
        return 3.06889, "million gallons, converted to acre-ft"
    return 1.0, "acre-ft"


def _area_factor(header: str) -> tuple[float, str]:
    words = re.sub(r"[^a-z]", " ", header.lower()).split()
    h = header.lower().replace(" ", "")
    if "ha" in words or "hectare" in h:
        return 2.4710538, "hectares, converted to acres"
    if any(x in h for x in ("m2", "m^2", "sqm", "m²")):
        return 1 / 4046.8564, "square meters, converted to acres"
    if any(x in h for x in ("ft2", "sqft", "ft^2")):
        return 1 / 43560.0, "square ft, converted to acres"
    return 1.0, "acres"


def parse_stage_storage(rows: list[dict[str, str]], dam: Optional[dict] = None) -> FileResult:
    """Elevation-storage table, or elevation-area (storage computed by the conic method)."""
    res = FileResult("stage_storage")
    if not rows:
        res.problems.append("The file has no data rows.")
        return res
    hs = list(rows[0].keys())
    he = _find(hs, "elev", "stage", "wse", "wsel", "gage", "pool")
    hsto = _find(hs, "stor", "vol", "capac")
    har = _find(hs, "area", exclude=("drain",))
    if not he or not (hsto or har):
        res.problems.append(f"Could not find an elevation column and a storage or area column in: {', '.join(hs)}.")
        return res
    fe, ue = _elev_factor(he)
    pts = []
    for r in rows:
        e = _num(r.get(he))
        s = _num(r.get(hsto)) if hsto else None
        a = _num(r.get(har)) if har else None
        if e is not None and (s is not None or a is not None):
            pts.append((e * fe, s, a))
    pts.sort()
    odd = [r[h] for r in rows for h in (he, hsto, har) if h and _num(r.get(h)) is None and re.fullmatch(r"[-+\s\d.,']*\d[-+\s\d.,']*", r.get(h, ""))]
    if odd:
        res.problems.append((f"{len(odd)} numbers in the table can't be read, the first one is '{odd[0]}'" if len(odd) > 1 else f"A number in the table can't be read: '{odd[0]}'") + ". Write numbers with a decimal point (0.5 or 1,250.5).")
    if len(pts) < 3:
        res.problems.append("Fewer than 3 usable rows.")
        return res
    res.notes.append(f"Read {len(pts)} rows: elevation from '{he}' ({ue})")
    if hsto and all(p[1] is not None for p in pts):
        fs, us = _storage_factor(hsto)
        table = [[round(e, 3), round(s * fs, 3)] for e, s, _ in pts]
        res.notes.append(f"storage from '{hsto}' ({us})")
    else:
        fa, ua = _area_factor(har)
        res.notes.append(f"surface area from '{har}' ({ua}); storage computed with the conic method "
                         "dV = dh/3 (A1 + A2 + sqrt(A1 A2)), starting at 0 at the lowest elevation")
        table, vol = [[round(pts[0][0], 3), 0.0]], 0.0
        for (e1, _, a1), (e2, _, a2) in zip(pts, pts[1:]):
            a1, a2 = a1 * fa, a2 * fa
            vol += (e2 - e1) / 3 * (a1 + a2 + math.sqrt(max(a1 * a2, 0)))
            table.append([round(e2, 3), round(vol, 3)])
    st = [s for _, s in table]
    if any(b <= a for a, b in zip(st, st[1:])):
        res.problems.append("Storage must increase with elevation; check the column order and units.")
    res.value = table
    if dam:
        _check_against_dam(res, table, dam)
    return res


def _check_against_dam(res: FileResult, table: list[list[float]], dam: dict) -> None:
    import numpy as np

    e = np.array([p[0] for p in table])
    s = np.array([p[1] for p in table])
    bed = dam.get("streambed_elev_ft", 0.0) or 0.0
    top = dam.get("crest_elev_ft") or (bed + dam["height_ft"] if dam.get("height_ft") else None)
    if top is not None and e[-1] < top - 0.5:
        res.notes.append(f"The table stops at {e[-1]:g} ft, below the top of dam ({top:g} ft); OpenEAP extends it with the last slope.")
    if top is not None and e[0] > top:
        res.problems.append(f"Every elevation is above the top of dam ({top:g} ft); the table may be on another datum (NAVD88?).")
    for key, label in (("normal_storage_acft", "normal storage"), ("max_storage_acft", "storage at top of dam")):
        v = dam.get(key)
        if v and len(e) > 1 and s[0] <= v <= s[-1]:
            res.notes.append(f"NID {label} {v:,.0f} acre-ft falls at elevation {float(np.interp(v, s, e)):,.1f} ft on this table.")


def _rows_to(rows, spec: dict[str, tuple], required: tuple[str, ...]) -> tuple[list[dict], list[str], dict[str, str]]:
    hs = list(rows[0].keys()) if rows else []
    cols = {name: _find(hs, *toks, exclude=excl) for name, (toks, excl) in spec.items()}
    missing = [c for c in required if not cols.get(c)]
    out = []
    for r in rows:
        item = {name: r.get(h, "").strip() for name, h in cols.items() if h and r.get(h, "").strip()}
        if item:
            out.append(item)
    return out, missing, {k: v for k, v in cols.items() if v}


def parse_outlets(rows) -> FileResult:
    res = FileResult("outlets")
    items, missing, cols = _rows_to(rows, {
        "name": (("name", "spillway", "outlet", "structure"), ("crest", "elev", "length", "width")),
        "crest_elev_ft": (("crest", "elev", "invert", "sill"), ()),
        "length_ft": (("length", "width", "lengthft"), ()),
        "coefficient": (("coef", "cw", "cd"), ()),
        "flow_at_top_cfs": (("flow", "discharge", "capacity"), ()),
    }, ("crest_elev_ft",))
    if not missing and not {"length_ft", "flow_at_top_cfs"} & set(cols):
        missing = ["length_ft"]
    if missing:
        res.problems.append(f"Missing column(s): {', '.join(missing)}.")
        return res
    out = []
    for i, it in enumerate(items):
        c, L, q = _num(it.get("crest_elev_ft")), _num(it.get("length_ft")), _num(it.get("flow_at_top_cfs"))
        if c is None or L is None and not q:
            continue
        coef = _num(it.get("coefficient"))
        out.append({"name": it.get("name") or f"Spillway {i + 1}", "crest_elev_ft": c, **({"length_ft": L} if L is not None else {}),
                    "coefficient": coef if coef else 3.0, **({"flow_at_top_cfs": q} if L is None else {}), "source": "file"})
        if L is None:
            res.notes.append(f"{out[-1]['name']}: no length, so its {q:,.0f} cfs are taken as the flow with the water at the top of the dam.")
        if not coef:
            res.notes.append(f"{out[-1]['name']}: no weir coefficient given; using C = 3.0 (broad-crested, English units).")
    res.value = out or None
    res.notes.insert(0, f"Read {len(out)} spillway(s) using columns {cols}.")
    return res


def parse_downstream(rows) -> FileResult:
    res = FileResult("downstream")
    items, missing, cols = _rows_to(rows, {
        "name": (("name", "location", "description", "structure"), ("lat", "lon")),
        "kind": (("type", "kind", "category", "use"), ()),
        "latitude": (("lat", "ycoord", "northing"), ()),
        "longitude": (("lon", "lng", "long", "xcoord", "easting"), ()),
        "river_mile": (("rivermile", "rm", "station", "distance"), ()),
    }, ("name", "latitude", "longitude"))
    if missing:
        res.problems.append(f"Missing column(s): {', '.join(missing)}.")
        return res
    out = []
    for it in items:
        lat, lon = _num(it.get("latitude")), _num(it.get("longitude"))
        if lat is None or lon is None or not it.get("name"):
            continue
        if lon > 0 and -15 <= lat <= 72:
            res.notes.append(f"{it['name']}: longitude {lon} made negative (western hemisphere).")
            lon = -lon
        d = {"name": it["name"], "kind": it.get("kind") or "structure", "latitude": lat, "longitude": lon}
        rm = _num(it.get("river_mile"))
        if rm is not None:
            d["river_mile"] = rm
        out.append(d)
    res.value = out or None
    res.notes.insert(0, f"Read {len(out)} location(s) using columns {cols}.")
    return res


def parse_contacts(rows) -> FileResult:
    res = FileResult("contacts")
    items, missing, cols = _rows_to(rows, {
        "role": (("role", "position", "title"), ()),
        "organization": (("org", "agency", "company", "department"), ()),
        "name": (("name", "contact", "person"), ("org", "agency")),
        "phone": (("phone", "primary", "tel", "number"), ("alt", "second", "other")),
        "alt_phone": (("alt", "second", "otherphone", "cell", "mobile"), ()),
        "levels": (("level", "condition"), ()),
        "notifies": (("notif", "calls", "contacts"), ()),
    }, ("role", "organization"))
    if missing:
        res.problems.append(f"Missing column(s): {', '.join(missing)}.")
        return res
    out, seen = [], set()
    for it in items:
        if not it.get("role") or it["role"] in seen:
            continue
        seen.add(it["role"])
        lv = [int(x) for x in re.findall(r"[123]", it.get("levels", ""))] or [1, 2, 3]
        c = {"role": it["role"], "organization": it.get("organization") or it["role"], "levels": sorted(set(lv)),
             "notifies": [x.strip() for x in re.split(r"[;,|]", it.get("notifies", "")) if x.strip()]}
        for k in ("name", "phone", "alt_phone"):
            if it.get(k):
                c[k] = it[k]
        out.append(c)
    res.value = out or None
    res.notes.insert(0, f"Read {len(out)} contact(s) using columns {cols}.")
    return res


# =============================================================================
# Files saved into the project folder
# =============================================================================


def save_atlas14(data: bytes, filename: str, root: Path, dam: Optional[dict] = None) -> FileResult:
    from ..data import atlas14

    res = FileResult("atlas14")
    try:
        ddf = atlas14.parse_csv(data.decode("utf-8-sig", errors="replace"))
        d24 = ddf.depth(100, 24)
    except Exception as e:
        res.problems.append(f"Not a NOAA Atlas 14 precipitation-depth CSV ({type(e).__name__}: {e}).")
        return res
    lat, lon, area = ((dam or {}).get(k) for k in ("latitude", "longitude", "drainage_area_sqmi"))
    if off := ddf.elsewhere(lat, lon, area):
        res.problems.append(f"This table is for a point {off:,.0f} miles from the dam, at {ddf.place[0]:g}, {ddf.place[1]:g}. Enter {lat:g} and {lon:g} as the place on NOAA's page ({atlas14.PAGE}) and save the table again.")
        return res
    dest = root / "inputs" / Path(filename).name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    res.value = res.saved_as = str(dest.relative_to(root)).replace("\\", "/")
    res.notes.append(f"NOAA Atlas 14 table read: 100-yr 24-hr depth {d24:.2f} in. Saved as {res.saved_as}.")
    return res


def save_ras_results(data: bytes, filename: str, root: Path) -> FileResult:
    from ..hec.ras import load_results

    res = FileResult("ras_results")
    dest = root / "ras_results"
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        res.problems.append("Upload the HEC-RAS export folder as a .zip file.")
        return res
    names = [n for n in zf.namelist() if not n.endswith("/")]
    bad = [n for n in names if n.startswith(("/", "\\")) or ".." in Path(n).parts]
    if bad:
        res.problems.append("The zip contains unsafe paths; re-zip the results folder.")
        return res
    prefix = _common_dir(names)
    dest.mkdir(parents=True, exist_ok=True)
    for n in names:
        rel = n[len(prefix):] if prefix else n
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(zf.read(n))
    try:
        rr = load_results(dest)
    except Exception as e:
        res.problems.append(f"The files do not match the OpenEAP results format ({type(e).__name__}: {e}).")
        return res
    res.value = res.saved_as = "ras_results"
    res.notes.append(f"HEC-RAS results read: scenarios {', '.join(rr.scenarios) or 'none'}. "
                     "Saved in ras_results/.")
    return res


def _common_dir(names: list[str]) -> str:
    parts = [n.split("/") for n in names]
    if parts and all(len(p) > 1 for p in parts) and len({p[0] for p in parts}) == 1:
        return parts[0][0] + "/"
    return ""


# =============================================================================
# Documents
# =============================================================================


def extract_text(data: bytes, filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as e:
            raise ValueError("Reading PDFs needs pypdf: pip install 'openeap[ui]' (or pip install pypdf).") from e
        pages = PdfReader(io.BytesIO(data)).pages
        return "\n\n".join(f"[page {i + 1}]\n{p.extract_text() or ''}" for i, p in enumerate(pages))
    if ext == ".docx":
        import docx

        d = docx.Document(io.BytesIO(data))
        parts = [p.text for p in d.paragraphs]
        for t in d.tables:
            for row in t.rows:
                parts.append(" | ".join(c.text for c in row.cells))
        return "\n".join(parts)
    return data.decode("utf-8-sig", errors="replace")


TABLE_PARSERS = {"stage_storage": parse_stage_storage, "outlets": parse_outlets, "downstream": parse_downstream,
                 "contacts": parse_contacts}


def save_parcels(data: bytes, filename: str, root: Path, dam: Optional[dict] = None) -> FileResult:
    """Keep the county's parcel file in inputs/ and check that it reads (coordinate system included)."""
    from ..eap import gisfiles

    res = FileResult("parcels")
    name = Path(filename).name
    if Path(name).suffix.lower() not in (".zip", ".gpkg", ".geojson", ".json"):
        res.problems.append("Upload a zipped shapefile (.zip with the .shp, .dbf, .shx and .prj), a GeoPackage (.gpkg) or GeoJSON.")
        return res
    dest = root / "inputs" / f"parcels_{name}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    try:
        bbox = None
        if dam and dam.get("longitude") is not None:
            lon, lat = float(dam["longitude"]), float(dam["latitude"])
            bbox = (lon - 0.4, lat - 0.4, lon + 0.4, lat + 0.4)
        fc = gisfiles.read(dest, bbox)
    except Exception as e:  # noqa: BLE001
        dest.unlink(missing_ok=True)
        res.problems.append(f"Could not read it: {e}")
        return res
    n = len(fc["features"])
    if not n:
        res.problems.append("The file reads, but none of its parcels are within about 25 miles of the dam. Is it the right county?")
        dest.unlink(missing_ok=True)
        return res
    res.value = res.saved_as = dest.relative_to(root).as_posix()
    res.notes.append(f"{n:,} parcels near the dam (coordinates converted to WGS84). Saved as {res.value}.")
    return res


def read_file(kind: str, data: bytes, filename: str, root: Path, dam: Optional[dict] = None) -> FileResult:
    if kind == "atlas14":
        return save_atlas14(data, filename, root, dam)
    if kind == "ras_results":
        return save_ras_results(data, filename, root)
    if kind == "parcels":
        return save_parcels(data, filename, root, dam)
    if kind in TABLE_PARSERS:
        try:
            rows = read_rows(data, filename)
        except Exception as e:
            r = FileResult(kind)
            r.problems.append(str(e))
            return r
        return parse_stage_storage(rows, dam) if kind == "stage_storage" else TABLE_PARSERS[kind](rows)
    raise ValueError(f"unknown file kind {kind}")
