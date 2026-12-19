"""USACE National Inventory of Dams (NID) API client.

Endpoints (public, no key):
  https://nid.sec.usace.army.mil/api/dams/{NID_ID}/inventory
  https://nid.sec.usace.army.mil/api/query?nr={lon},{lat},{radius_mi}&addProps=...
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import requests

BASE = "https://nid.sec.usace.army.mil/api"
TIMEOUT = 30

# NID hazardId / publicHazardId codes. Order follows the NID web map legend
# (Undetermined, Low, Significant, High). Confirm against the NID data dictionary;
# the hazard class is always a PE sign-off item in OpenEAP regardless.
HAZARD_CODES = {1: "Undetermined", 2: "Low", 3: "Significant", 4: "High"}


def fetch_inventory(nid_id: str, cache_dir: Optional[Path] = None) -> dict[str, Any]:
    if cache_dir:
        cached = Path(cache_dir) / f"nid_{nid_id}.json"
        if cached.exists():
            return json.loads(cached.read_text())
    r = requests.get(f"{BASE}/dams/{nid_id}/inventory", timeout=TIMEOUT)
    r.raise_for_status()
    data = r.json()
    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        (Path(cache_dir) / f"nid_{nid_id}.json").write_text(json.dumps(data, indent=2))
    return data


def query_nearby(lat: float, lon: float, radius_mi: float = 10.0) -> list[dict[str, Any]]:
    props = "nidId,name,damHeight,nidStorage,riverName,county,state,latitude,longitude"
    r = requests.get(f"{BASE}/query", params={"nr": f"{lon},{lat},{radius_mi}", "addProps": props}, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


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
    return {k: v for k, v in out.items() if v is not None}
