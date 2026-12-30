"""The other dams on the river, with their National Inventory of Dams records, for the cascade screen (cascade.py).

Downstream: the dams USGS NLDI finds on the flow path, and NID dams that sit on it. Upstream: the dams NLDI finds on
the mainstem, and NID dams inside the watershed. Each is matched to its NID record by name and place."""

from __future__ import annotations

import math
import re
from typing import Any, Callable, Optional

from .. import cascade as C
from ..data import nid as nid_api
from ..plain import Said
from . import sources as S
from .downstream import over_mainstem

NEAR_FT = 300.0  # an NID point this close to the flow path is on it ...
RIVER_FT = 1000.0  # ... or this close, when the NID names the same river and the point drains straight to the flow path
SAME_RESERVOIR_MI = (1.5, 5.0)  # a dam with this dam's NID storage is on the same reservoir: any dam, one named a dike
_DIKE = re.compile(r"\b(dike|dyke|auxiliary|aux|saddle|wing|levee|embankment|spillway)\b", re.I)
MAX_RECORDS = 15  # full NID records fetched each way, largest storage first


def _miles(lon0, lat0, lon1, lat1) -> float:
    return math.hypot((lon1 - lon0) * math.cos(math.radians(lat0)), lat1 - lat0) * 69.0


def _xy(rec: dict) -> Optional[tuple[float, float]]:
    try:
        return float(rec["longitude"]), float(rec["latitude"])
    except (KeyError, TypeError, ValueError):
        return None


def _base(nid_id: Any) -> str:
    """The dam an NID ID belongs to: saddle dams and dikes carry the main dam's ID with a suffix (MD00046S001). Virginia's IDs have a digit more than the others: VA059001 and VA059002 are two dams. South Carolina's begin with SCD."""
    i = str(nid_id or "").strip().upper()
    main = re.match(r"[A-Z]{2,3}\d+", i)
    return main.group() if main else i


def _storage(rec: dict) -> float:
    try:
        return float(rec.get("nidStorage") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _companion(rec: dict, others: list[tuple[float, float, list[float]]]) -> bool:
    """True for a dike or auxiliary dam that holds the same reservoir as one of the others ((lon, lat, its storages)):
    the NID gives every structure of a reservoir the reservoir's storage."""
    v, p = _storage(rec), _xy(rec)
    within = SAME_RESERVOIR_MI[bool(_DIKE.search(str(rec.get("name") or "")))]
    return bool(v >= C.MIN_STORAGE_ACFT and p and any(
        _miles(x, y, *p) <= within and any(abs(v - s) <= 0.005 * s for s in stores if s) for x, y, stores in others))


def _summary(rec: Optional[dict], name: Optional[str], lon: float, lat: float) -> dict[str, Any]:
    """A row from the short NID record of the area query (height and storage only), or from the place alone."""
    rec = rec or {}
    f = nid_api.to_dam_fields(rec) if rec else {}
    return {"key": C.key_for(f.get("nid_id"), f.get("name") or name), "nid_id": f.get("nid_id"), "name": f.get("name") or name,
            "longitude": f.get("longitude", lon), "latitude": f.get("latitude", lat), "river": f.get("river"),
            "height_ft": f.get("height_ft"), "max_storage_acft": f.get("max_storage_acft"), "no_record": not rec}


def _fill(rows: list[dict]) -> list[dict]:
    """The full NID record of each sizeable dam; the small ones keep their short row."""
    big = sorted((r for r in rows if r["nid_id"] and C.sizeable(r)), key=lambda r: -C.storage(r))[:MAX_RECORDS]
    for r in big:
        try:
            full = C.from_nid(nid_api.fetch_inventory(r["nid_id"]))
        except Said:  # its short row has the height and the storage too
            continue
        r.update({k: v for k, v in full.items() if v is not None and k != "key"})
    return rows


def find(dam, line: list, downstream: list[dict], upstream: list[dict], basin: Optional[dict], reach_mi: float,
         river_names: list[str], on_path: Optional[Callable[[float, float], bool]] = None) -> tuple[list[dict], list[dict]]:
    """(dams below, dams above) as rows for the cascade screen. downstream and upstream are the NLDI dams
    ({name, longitude, latitude, river_mile?}). on_path(lon, lat): whether the NHDPlus catchment at a point belongs to
    the flow path; a dam just up a tributary's mouth is near the river and may carry its name, but is not on it."""
    lon, lat = dam.longitude, dam.latitude
    near = nid_api.query_nearby(lat, lon, reach_mi)
    held: list[tuple[float, float, list[float]]] = [(lon, lat, [float(v) for v in (
        dam.max_storage_acft, dam.normal_storage_acft, *(_storage(r) for r in near if r.get("nidId") == dam.nid_id)) if v])]
    taken = {_base(dam.nid_id)} if dam.nid_id else set()

    def is_self(x, y) -> bool:
        return _miles(lon, lat, x, y) < 0.08

    def along(x, y) -> tuple[float, float]:
        return S.miles_below(line, lon, lat, x, y)

    names = [n for n in [dam.river, *river_names] if n]
    below: list[dict] = []
    for d in downstream:
        if d.get("longitude") is None:
            continue
        if len(line) >= 2 and along(d["longitude"], d["latitude"])[0] <= 0.02:  # on the same reach of the map as this dam, but above it
            upstream = [*upstream, d]
            continue
        rec = nid_api.match(d.get("name"), d["latitude"], d["longitude"], near)
        if rec is not None and _base(rec.get("nidId")) in taken:
            continue
        row = _summary(rec, d.get("name"), d["longitude"], d["latitude"])
        # The NLDI puts a dam on the nearest reach. A pond of 91 acre-feet on Double Branch stood for it on the Saluda River, which drains 2,516 square miles
        row["side_stream"] = bool(river_names and row.get("river") and over_mainstem(row["river"], names) is False)
        row["river_mile"] = d["river_mile"] if d.get("river_mile") is not None else round(along(d["longitude"], d["latitude"])[0], 2) if len(line) >= 2 else None  # None: the river's way is not known
        below.append(row)
        taken.add(_base(row["nid_id"]))
        held.append((row["longitude"], row["latitude"], [_storage(rec or {})]))
    for rec in near if len(line) >= 2 else []:  # NID dams on the flow path that NLDI does not list
        p = _xy(rec)
        if p is None or _base(rec.get("nidId")) in taken or is_self(*p) or _companion(rec, held):
            continue
        rm, off = along(*p)
        on_river = over_mainstem(rec.get("riverName") or "", names)
        if 0.05 < rm < reach_mi and on_river is not False and (
                off <= NEAR_FT or (on_river and off <= RIVER_FT and (on_path is None or on_path(*p)))):
            below.append({**_summary(rec, None, *p), "river_mile": round(rm, 2)})
            taken.add(_base(rec.get("nidId")))
            held.append((*p, [_storage(rec)]))

    above: list[dict] = []
    for d in upstream:
        if d.get("longitude") is None:
            continue
        x, y = d["longitude"], d["latitude"]
        rm, off = along(x, y) if len(line) >= 2 else (0.0, 0.0)
        if rm > 0.02 and off <= RIVER_FT:  # on the same reach, below this dam
            continue
        around = near if _miles(lon, lat, x, y) < reach_mi - 1 else nid_api.query_nearby(y, x, 1.5)
        rec = nid_api.match(d.get("name"), y, x, around)
        if rec is not None and (_base(rec.get("nidId")) in taken or _companion(rec, held)):
            continue
        row = _summary(rec, d.get("name"), x, y)
        held.append((x, y, [_storage(rec or {})]))
        above.append({**row, "distance_mi": round(_miles(lon, lat, x, y), 1)})
        taken.add(_base(row["nid_id"]))
    if basin:
        from shapely.geometry import Point, shape

        shed = shape(basin)
        for rec in near:  # dams on the reservoir's other tributaries
            p = _xy(rec)
            if p and _base(rec.get("nidId")) not in taken and not is_self(*p) and not _companion(rec, held) and shed.contains(Point(p)):
                above.append({**_summary(rec, None, *p), "distance_mi": round(_miles(lon, lat, *p), 1)})
                taken.add(_base(rec.get("nidId")))
                held.append((*p, [_storage(rec)]))
    return _fill(sorted(below, key=lambda r: math.inf if r["river_mile"] is None else r["river_mile"])), _fill(sorted(above, key=lambda r: r["distance_mi"]))
