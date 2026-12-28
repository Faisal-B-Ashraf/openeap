"""Another dam on the stream that the research did not find, or whose record lacks a number: the engineer enters it here.
From then on it is like the dams that OpenEAP finds by itself (cascade.py): it is screened and asked about, and it is in the
HEC-RAS model, on the maps and in the EAP."""

from __future__ import annotations

import re
from typing import Any, Callable, Optional

from .. import cascade as C
from ..data import nid
from ..plain import Said, slip_of_place
from ..research import sources as S
from ..research.dams import NEAR_FT, RIVER_FT, _miles
from .engine import Draft, _CascadeView, today

NID_ID = re.compile(nid.ID, re.I)
TYPES = ("Earth", "Rockfill", "Concrete", "Gravity", "Roller-compacted concrete", "Buttress", "Arch", "Masonry", "Stone", "Timber crib")
NUMBERS = {  # field: (what it is, units, largest that can be right)
    "height_ft": ("Height, from the streambed to the top of the dam", "ft", 1100.0),
    "max_storage_acft": ("Water behind it with the pool at the top of the dam", "acre-feet", 5e7),
    "surface_area_acres": ("Surface of its pond", "acres", 1e6),
    "normal_storage_acft": ("Water behind it on a normal day", "acre-feet", 5e7),
    "crest_length_ft": ("Length along its top", "ft", 60_000.0),
    "max_discharge_cfs": ("What its spillway passes with the pool at the top of the dam", "cfs", 5e6),
}
NEEDED = ("height_ft", "max_storage_acft")  # without these its breach can't be computed
SAME_MI = 0.1  # two dams closer together than this are one


def listed(draft: Draft) -> list[dict]:
    """The other dams known so far, found or entered, from the nearest below to the farthest above."""
    return C.rows(_CascadeView(draft), draft.evidence())


def on_record(nid_id: str, fetch: Optional[Callable[[str], dict]] = None) -> dict[str, Any]:
    """What the National Inventory of Dams says about a dam, as the fields of a cascade dam."""
    try:
        inv = (fetch or nid.fetch_inventory)(nid_id.upper())
        row = C.from_nid(inv)
    except Exception as e:  # noqa: BLE001 - no such dam, or no way to the inventory
        says = str(e) if isinstance(e, Said) else f"The National Inventory of Dams gave no record of {nid_id.upper()} ({type(e).__name__}: {e})."
        raise ValueError(f"{says} Or enter the dam's name, place, height and storage.") from e
    return {k: row[k] for k in C.FIELDS if row.get(k) is not None}


def point_of(text: str) -> tuple[float, float]:
    """(latitude, longitude) from what somebody copied out of a map: '41.61234, -73.98765'."""
    got = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text or "")]
    if len(got) == 2 and "swapped" in (says := slip_of_place(*got)):
        raise ValueError(f"{says}.")
    if len(got) != 2 or not (17.0 <= got[0] <= 72.0 and 64.0 <= abs(got[1]) <= 180.0):
        raise ValueError("Enter the place as latitude, longitude in decimal degrees, for example 41.61234, -73.98765.")
    return got[0], -abs(got[1])  # the inventory's dams lie west of Greenwich, and the minus is often left out


def place(draft: Draft, position: str, miles: Optional[float] = None, point: Optional[tuple[float, float]] = None) -> dict[str, float]:
    """Where the dam is, as fields of a cascade dam. A point (latitude, longitude) goes before the miles. Raises ValueError with what is wrong."""
    ev = draft.evidence()
    line = ev.first("watershed.downstream_flowline") if ev is not None else None
    if not line:
        raise ValueError("Look up official sources first. OpenEAP then knows the stream below your dam, and finds most other dams by itself.")
    if point is None and not miles:
        raise ValueError("Say where the dam is: its miles from your dam along the stream, or its latitude and longitude.")
    here = float(draft.get("dam.longitude")), float(draft.get("dam.latitude"))
    if point is not None:
        lat, lon = point
        mile, off = S.miles_below(line, *here, lon, lat)
        at = {"latitude": round(lat, 6), "longitude": round(lon, 6)}
        if position == "upstream":
            if mile > SAME_MI and off <= NEAR_FT:
                raise ValueError(f"That point is on the stream below your dam, at mile {mile:.1f}. Choose \"below\", or check the point.")
            return {**at, "distance_mi": round(_miles(*here, lon, lat), 1)}
        if off > RIVER_FT:
            raise ValueError(f"That point is {off:,.0f} ft from the stream that the flood follows. The flood doesn't come through a dam on a side stream. Check the point, or enter the miles along the stream.")
        if mile <= 0.02:
            raise ValueError("That point is not below your dam. Choose \"above\", or check the point.")
        return {**at, "river_mile": round(mile, 2)}
    if miles <= 0:
        raise ValueError("The miles from your dam have to be more than 0.")
    if position == "upstream":
        return {"distance_mi": round(miles, 2)}
    known = S.length_below(line, *here)
    if miles > known:
        raise ValueError(f"OpenEAP knows the stream for {known:.1f} miles below your dam. Nothing further down is in the model.")
    return {"river_mile": round(miles, 2)}


def _numbers(values: dict[str, Any]) -> dict[str, Any]:
    """The numbers that were given, checked one by one and against each other."""
    out: dict[str, Any] = {}
    for k, (label, units, most) in NUMBERS.items():
        v = values.get(k)
        if v in (None, ""):
            continue
        v = float(v)
        if v <= 0 and k in ("height_ft", "max_storage_acft", "surface_area_acres", "crest_length_ft") or v < 0 or v > most:
            raise ValueError(f"{label}: {v:,g} {units} can't be right.")
        out[k] = v
    if out.get("normal_storage_acft", 0.0) > out.get("max_storage_acft", float("inf")):
        raise ValueError("The water behind the dam on a normal day can't be more than with the pool at the top of the dam.")
    if values.get("dam_type"):
        out["dam_type"] = str(values["dam_type"])
    return out


def _rough_storage(row: dict[str, Any]) -> bool:
    """Where nobody knows the water behind the dam, a rough number from the surface of its pond. cascade.describe says so wherever the dam is described."""
    if row.get("max_storage_acft") or row.get("normal_storage_acft") or not (row.get("height_ft") and row.get("surface_area_acres")):
        return False
    row["max_storage_acft"] = round(C.pond_acft(row["height_ft"], row["surface_area_acres"]), 1)
    return True


def enter(draft: Draft, name: str, position: str, values: dict[str, Any], miles: Optional[float] = None, point: Optional[tuple[float, float]] = None,
          fetch: Optional[Callable[[str], dict]] = None) -> str:
    """Record a dam that is not on the list and return its key. name: its name, or its ID in the National Inventory of Dams, which then
    fills in what is not given. The caller saves the draft."""
    name = " ".join((name or "").split())
    if not name:
        raise ValueError("Enter the dam's name, or its ID in the National Inventory of Dams.")
    if position not in ("downstream", "upstream"):
        raise ValueError("Say whether the dam is above or below yours.")
    nid_id = name.upper() if NID_ID.fullmatch(name) else None
    if nid_id and nid_id == draft.get("dam.nid_id"):
        raise ValueError(f"{nid_id} is your own dam.")
    now = listed(draft)
    key = nid_id or C.key_for(None, name)
    old = next((r for r in now if key == r["key"] or not nid_id and name.lower() == str(r.get("name") or "").lower()), None)
    if old is not None:
        raise ValueError(f"{C.title(old)} is on the list already. Choose it there to change its numbers.")
    row = {**(on_record(nid_id, fetch) if nid_id else {"name": name}), "position": position, **_numbers(values)}
    if point is None and not miles and row.get("latitude") is not None and row.get("longitude") is not None:
        point = (float(row["latitude"]), float(row["longitude"]))
    row = {**{k: v for k, v in row.items() if k not in ("latitude", "longitude")}, **place(draft, position, miles, point)}
    _rough_storage(row)
    missing = [NUMBERS[k][0].lower() + (", or the surface of its pond for a rough number" if k == "max_storage_acft" else "") for k in NEEDED if not row.get(k)]
    if missing:
        raise ValueError(f"Still needed for {row.get('name') or name}: " + " and ".join(missing) + ".")
    twin = next((r for r in now if position == "downstream" == r["position"] and r.get("river_mile") is not None and abs(r["river_mile"] - row["river_mile"]) < SAME_MI), None)
    if twin is not None:
        raise ValueError(f"{C.title(twin)} is on the list at mile {twin['river_mile']:g}, nearly the same place. If that is the dam you mean, choose it on the list to change its numbers.")
    draft.data.setdefault("cascade_dams", {})[key] = row
    draft.sources[f"cascade_dams.{key}"] = (f"nid: National Inventory of Dams {nid_id}, {nid.BASE}/dams/{nid_id}/inventory, and the user" if nid_id else "user: entered in guided setup") + f" ({today()})"
    return key


def change(draft: Draft, key: str, values: dict[str, Any], miles: Optional[float] = None, point: Optional[tuple[float, float]] = None) -> list[str]:
    """Other numbers for a dam on the list. Returns what changed. The caller saves the draft."""
    row = next((r for r in listed(draft) if r["key"] == key), None)
    if row is None:
        raise ValueError("That dam is not on the list any more.")
    new = _numbers(values)
    whole = {**row, **new}
    if _rough_storage(whole):
        new["max_storage_acft"] = whole["max_storage_acft"]
    if point is not None or miles:
        was = row.get("river_mile") if row["position"] == "downstream" else row.get("distance_mi")
        if point is not None or was is None or abs(float(miles) - float(was)) > 0.005:
            new.update(place(draft, row["position"], miles, point))
    said = {k: v for k, v in new.items() if v != row.get(k)}
    if not said:
        return []
    c = draft.data.setdefault("cascade_dams", {}).setdefault(key, {})
    c.setdefault("name", row.get("name") or key)
    if "latitude" not in said and ("river_mile" in said or "distance_mi" in said):  # the old point is no longer where the dam is
        c.pop("latitude", None)
        c.pop("longitude", None)
    c.update(said)
    draft.sources[f"cascade_dams.{key}"] = f"user: numbers entered in guided setup ({today()})"
    words = {**{k: v[0].lower() for k, v in NUMBERS.items()}, "dam_type": "type", "river_mile": "miles along the stream", "distance_mi": "miles from your dam", "latitude": "place", "longitude": None}
    return [f"{words[k]}: {v:,g}" if isinstance(v, float) and k != "latitude" else words[k] if k == "latitude" else f"{words[k]}: {v}" for k, v in said.items() if words[k]]


def take_out(draft: Draft, key: str) -> None:
    """Take a dam that was entered by hand off the list. The caller saves the draft."""
    row = next((r for r in listed(draft) if r["key"] == key), None)
    if row is None or not row.get("by_hand"):
        raise ValueError("Only a dam that was entered by hand can be taken off the list.")
    (draft.data.get("cascade_dams") or {}).pop(key, None)
    for p in (f"cascade_dams.{key}", f"cascade_dams.{key}.include"):
        draft.sources.pop(p, None)
