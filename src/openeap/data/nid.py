"""USACE National Inventory of Dams (NID) API client.

Endpoints (public, no key):
  https://nid.sec.usace.army.mil/api/dams/{NID_ID}/inventory
  https://nid.sec.usace.army.mil/api/query?nr={lon},{lat},{radius_mi}&addProps=...
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

import requests

from .. import net
from ..plain import Said, read_kept, write_text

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
# NID dam type -> OpenEAP dam_type (breach.RIGID: how each kind that is no embankment fails)
OPENEAP_DAM_TYPE = {"Earth": "earthen", "Rockfill": "rockfill", "Gravity": "concrete_gravity", "Concrete": "concrete_gravity",
                    "Roller-Compacted Concrete": "concrete_gravity", "Arch": "concrete_arch", "Multi-Arch": "concrete_arch",
                    "Masonry": "masonry", "Stone": "masonry", "Buttress": "buttress", "Timber Crib": "timber_crib"}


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


ID = r"[A-Z]{2,3}\d{5,6}(?:S\d{3})?"  # two letters and five digits, six in Virginia (VA059001), three letters in South Carolina (SCD00549), and an ending for a saddle dam or a dike of the same reservoir


def _no_record(nid_id: str, why: str, answered: bool = True) -> str:
    looks = "" if re.fullmatch(ID, nid_id) else " An ID is two letters and five digits, such as MD00046, with six digits in Virginia (VA059001) and three letters in South Carolina (SCD00549)."
    if re.fullmatch(r"SC\d{5}", nid_id):
        looks = " South Carolina's dams have new IDs with a third letter, such as SCD00549, and other digits than before."
    return f"The National Inventory of Dams gave no record of {nid_id}: {why}.{looks}" + (" You find it by the dam's name at https://nid.sec.usace.army.mil." if answered else "")


def fetch_inventory(nid_id: str, cache_dir: Optional[Path] = None) -> dict[str, Any]:
    if cache_dir:
        kept = read_kept(Path(cache_dir) / f"nid_{nid_id}.json")
        if kept is not None:
            return kept
    try:
        data = net.get(f"{BASE}/dams/{nid_id}/inventory", timeout=TIMEOUT).json()
    except requests.RequestException as e:
        raise Said(_no_record(nid_id, net.in_words(e), e.response is not None)) from e
    if not isinstance(data, dict) or not data:
        raise Said(_no_record(nid_id, "its answer is empty"))
    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        write_text(Path(cache_dir) / f"nid_{nid_id}.json", json.dumps(data, indent=2))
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


_TRIB = r"(?:TR|TRIB|TRIBS|TRIBUTARY|TRIBUTARIES|UNT)"
_WHOLE = {"CR": "Creek", "CRK": "Creek", "CK": "Creek", "RIV": "River", "R": "River", "LK": "Lake"}  # the last word of a stream's name. BR is a branch in the south and a brook in the north
_BESIDE = "(reservoir beside the stream)"
_SIDES = {"N": "North", "S": "South", "E": "East", "W": "West", "M": "Middle", "MID": "Middle"}


def stream_name(text: Any) -> Optional[str]:
    """The stream a dam stands on, in words. For three of five dams the inventory writes a code: TR-BURDINE CREEK, SPRING CREEK-TR or TRIB TO ... for a tributary without a name of its own, -OS or OFFSTREAM for a reservoir
    beside the stream, and UNKNOWN or NONE for no name. None where it names nothing."""
    t = " ".join(str(text or "").replace("_", " ").split())
    beside = rf"\bOFF[ -]?STREAM\b|[- ]O\.?S\.?$|{re.escape(_BESIDE)}$"
    off, t = bool(re.search(beside, t, re.I)), re.sub(beside, " ", t, flags=re.I)
    before = rf"^\W*(?:AN? )?(?:UN-?NAMED )?{_TRIB}\b(?:[-., ]*(?:TO|OF|OFF|IN)\b)?"
    after = rf"[-, (]+(?:UN-?NAMED )?{_TRIB}\b\.?(?: (?:TO|OF))?\W*$"
    small = bool(re.search(f"{before}|{after}", t, re.I))
    t = re.sub(after, "", re.sub(before, "", t, flags=re.I), flags=re.I).strip(" -,.;/()")
    if re.fullmatch(r"(?:UN-?NAMED|UNKNOWN|UNK|NONE|N/?A|NOT (?:APPLICABLE|AVAILABLE|KNOWN)|NO NAME|0)?(?: (?:STREAM|CREEK|BROOK|DRAW))?|(?:THE )?STREAM", t, re.I):
        return "Unnamed tributary" if small else None
    words = t.split()
    if t.upper() == t or t.lower() == t:
        words = [re.sub(r"^Mc(\w)", lambda m: "Mc" + m[1].upper(), "-".join(p.capitalize() for p in w.split("-"))) if w.lower() not in ("of", "the", "and", "at") else w.lower() for w in words]
    words = ["Fork" if w.strip(".").upper() in ("FK", "FRK") else w for w in words]
    if len(words) > 1:
        words[-1] = _WHOLE.get(words[-1].strip(".").upper(), words[-1])
        words[0] = _SIDES.get(words[0].strip(".").upper(), words[0])
    name = " ".join(words)
    return f"Tributary of {name}" if small else f"{name} {_BESIDE}" if off else name


_NO_NAME = re.compile(r"(?i)\W*(none|n\W?a|unknown|unnamed|no\W?name)?(\s+dam)?\W*$|\w*noname\b")  # what stands in the inventory where a dam has no name, such as "KSNONAME 1695"


def dam_name(inv: dict[str, Any]) -> Optional[str]:
    """The dam's name. One dam in twenty has none in the inventory, and nine in ten of those have another name there."""
    names = [str(x).strip() for x in (inv.get("name"), *re.split(r"[;|]", str(inv.get("otherNames") or ""))) if x]
    return next((x for x in names if not _NO_NAME.match(x)), None)


_SAYS_IT = re.compile(r"\b(dams?|dikes?|dykes?|levees?|weirs?|embankments?|impoundments?|basins?|reservoirs?|res|lakes?|ponds?|lagoons?|structures?|sites?|frs|fwrs|grs|no|number)\b|#|\d", re.I)


def the_dam(name: Optional[str]) -> Optional[str]:
    """The name as a plan can use it. 17 of 100 names in the inventory say neither dam nor lake: "the failure of Fish Creek" reads as if the creek failed."""
    return name if not name or _SAYS_IT.search(name) else f"{name} {'DAM' if name.isupper() else 'Dam'}"


def owners(names: Optional[str]) -> list[str]:
    """The owners of a dam, each once. The inventory has them in one field, with ";" between them: several at 9 of 229 dams, and one of these had the same one twice, once in capitals."""
    out: dict[str, str] = {}
    for x in re.split(r"[;|]", names or ""):
        x = " ".join(x.split())
        if x and out.get(x.casefold(), "A").isupper():
            out[x.casefold()] = x
    return list(out.values())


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
        "name": dam_name(inv),
        "latitude": _num(inv, "latitude"),
        "longitude": _num(inv, "longitude"),
        "state": inv.get("state"),
        "county": inv.get("county"),
        "river": stream_name(inv.get("riverName")),
        "owner": "; ".join(owners(inv.get("ownerNames"))) or None,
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
