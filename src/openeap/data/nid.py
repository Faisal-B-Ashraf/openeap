"""USACE National Inventory of Dams (NID) API client.

Endpoints (public, no key):
  https://nid.sec.usace.army.mil/api/dams/{NID_ID}/inventory
  https://nid.sec.usace.army.mil/api/query?nr={lon},{lat},{radius_mi}&addProps=...
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from .. import net

BASE = "https://nid.sec.usace.army.mil/api"
TIMEOUT = 30

# NID code tables, from the NID's own domain endpoints (checked 2026-12-21):
#   https://nid.sec.usace.army.mil/api/domains/d_hazard_pot, d_dam_type, d_core_type,
#   d_foundation_type, d_spillway_type, d_purpose
# `fetch_domain` reads them live; these copies keep OpenEAP working offline.
DOMAINS_URL = f"{BASE}/domains"
HAZARD_CODES = {1: "Undetermined", 2: "Low", 3: "Significant", 4: "High"}
DAM_TYPES = {1: "Arch", 2: "Multi-Arch", 3: "Stone", 4: "Roller-Compacted Concrete", 5: "Rockfill", 6: "Buttress",
             7: "Masonry", 8: "Earth", 9: "Gravity", 10: "Timber Crib", 11: "Concrete", 12: "Other"}
CORE_TYPES = {1: "Bituminous Concrete", 2: "Concrete", 3: "Earth", 4: "Metal", 5: "Plastic", 6: "Unlisted/Unknown"}
FOUNDATION_TYPES = {1: "Rock", 2: "Rock and Soil", 3: "Soil", 4: "Unlisted/Unknown"}
SPILLWAY_TYPES = {1: "Controlled", 2: "None", 3: "Uncontrolled"}
PURPOSES = {1: "Tailings", 2: "Irrigation", 3: "Navigation", 4: "Fish and Wildlife Pond", 5: "Recreation", 6: "Hydroelectric",
            7: "Debris Control", 8: "Water Supply", 9: "Flood Risk Reduction",
            10: "Fire Protection, Stock, Or Small Fish Pond", 11: "Grade Stabilization", 12: "Other"}
# NID dam type -> OpenEAP dam_type (breach equations apply to earthen and rockfill embankments)
OPENEAP_DAM_TYPE = {"Earth": "earthen", "Rockfill": "rockfill", "Gravity": "concrete_gravity",
                    "Roller-Compacted Concrete": "concrete_gravity", "Arch": "concrete_arch", "Multi-Arch": "concrete_arch"}


def fetch_domain(name: str) -> dict[int, str]:
    """A live NID code table, e.g. fetch_domain('d_dam_type') -> {8: 'Earth', ...}."""
    r = net.get(f"{DOMAINS_URL}/{name}", timeout=TIMEOUT)
    return {int(v["id"]): v["value"] for v in r.json()["values"]}


def _decode(inv: dict[str, Any], key: str, table: dict[int, str]) -> list[str]:
    raw = inv.get(key)
    if raw in (None, ""):
        return []
    out = []
    for part in str(raw).replace(",", ";").split(";"):
        try:
            out.append(table[int(float(part))])
        except (ValueError, KeyError):
            continue
    return out


def describe(inv: dict[str, Any]) -> dict[str, str]:
    """NID coded fields in words: dam type(s), core, foundation, spillway type, purposes."""
    out = {}
    for label, keys, table in (("dam type", ("primaryDamTypeId", "damTypeIds"), DAM_TYPES),
                               ("core", ("coreTypeIds",), CORE_TYPES),
                               ("foundation", ("foundationTypeIds",), FOUNDATION_TYPES),
                               ("spillway type", ("spillwayTypeId",), SPILLWAY_TYPES),
                               ("purposes", ("primaryPurposeId", "purposeIds"), PURPOSES)):
        vals: list[str] = []
        for k in keys:
            for v in _decode(inv, k, table):
                if v not in vals:
                    vals.append(v)
        if vals:
            out[label] = "; ".join(vals)
    return out


def fetch_inventory(nid_id: str, cache_dir: Optional[Path] = None) -> dict[str, Any]:
    if cache_dir:
        cached = Path(cache_dir) / f"nid_{nid_id}.json"
        if cached.exists():
            return json.loads(cached.read_text(encoding="utf-8"))
    r = net.get(f"{BASE}/dams/{nid_id}/inventory", timeout=TIMEOUT)
    data = r.json()
    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        (Path(cache_dir) / f"nid_{nid_id}.json").write_text(json.dumps(data, indent=2))
    return data


def query_nearby(lat: float, lon: float, radius_mi: float = 10.0) -> list[dict[str, Any]]:
    props = "nidId,name,damHeight,nidStorage,riverName,county,state,latitude,longitude"
    r = net.get(f"{BASE}/query", params={"nr": f"{lon},{lat},{radius_mi}", "addProps": props}, timeout=TIMEOUT)
    return r.json()


def match(name: Optional[str], lat: float, lon: float, near: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """The NID record (from query_nearby) of a dam known by name and place: the same name within a mile, else the
    closest record within 800 ft. Names agree when one's words contain the other's ('Lower Dam', 'LOWER POND DAM')."""
    import math

    def words(t: Any) -> set[str]:
        drop = {"dam", "the", "no", "number", "lake", "pond", "reservoir"}
        w = {x for x in "".join(c if c.isalnum() else " " for c in str(t or "").lower()).split()}
        return (w - drop) or w

    best = None
    for r in near:
        try:
            x, y = float(r["longitude"]), float(r["latitude"])
        except (KeyError, TypeError, ValueError):
            continue
        ft = math.hypot((x - lon) * 364_000.0 * math.cos(math.radians(lat)), (y - lat) * 364_000.0)
        a, b = words(name), words(r.get("name"))
        same = bool(a and b) and (a <= b or b <= a)
        if ft <= (5280.0 if same else 800.0) and (best is None or (not same, ft) < best[0]):
            best = ((not same, ft), r)
    return best[1] if best else None


def _num(d: dict[str, Any], *keys: str) -> Optional[float]:
    for k in keys:
        v = d.get(k)
        if v not in (None, "", 0, "0"):
            try:
                return float(v)
            except (TypeError, ValueError):
                continue
    return None


def to_dam_fields(inv: dict[str, Any]) -> dict[str, Any]:
    """Map an NID inventory record to OpenEAP `Dam` fields. Missing values are left out
    so the intake gate can flag them instead of silently defaulting."""
    hz = inv.get("hazardId") or inv.get("publicHazardId")
    try:
        hz = HAZARD_CODES.get(int(hz), "Undetermined")
    except (TypeError, ValueError):
        hz = "Undetermined"
    out: dict[str, Any] = {
        "nid_id": inv.get("nidId") or inv.get("federalId"),
        "name": inv.get("name"),
        "latitude": _num(inv, "latitude"),
        "longitude": _num(inv, "longitude"),
        "state": inv.get("state"),
        "county": inv.get("county"),
        "river": inv.get("riverName"),
        "owner": inv.get("ownerNames"),
        "year_completed": inv.get("yearCompleted"),
        "hazard_class": hz,
        "height_ft": _num(inv, "damHeight", "nidHeight", "hydraulicHeight", "structuralHeight"),
        "crest_length_ft": _num(inv, "damLength"),
        "normal_storage_acft": _num(inv, "normalStorage"),
        "max_storage_acft": _num(inv, "maxStorage", "nidStorage"),
        "surface_area_acres": _num(inv, "surfaceArea"),
        "drainage_area_sqmi": _num(inv, "drainageArea"),
        "nid_max_discharge_cfs": _num(inv, "maxDischarge"),
        "_spillway_width_ft": _num(inv, "spillwayWidth"),
    }
    primary = _decode(inv, "primaryDamTypeId", DAM_TYPES) or _decode(inv, "damTypeIds", DAM_TYPES)
    if primary:
        out["dam_type"] = OPENEAP_DAM_TYPE.get(primary[0], "other")
    return {k: v for k, v in out.items() if v is not None}
