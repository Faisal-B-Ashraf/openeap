"""Build a starter project file from a public NID record."""

from __future__ import annotations

import re
from typing import Any, Optional

from .data.nid import describe, to_dam_fields


def _normal_pool(dam: dict) -> Optional[float]:
    """The normal pool that the storages in the NID point to, in feet above the streambed."""
    from .hydrology import Reservoir
    from .project import Dam

    try:
        r = Reservoir(Dam(**dam))
    except (ValueError, TypeError, ZeroDivisionError, OverflowError):
        return None
    pool = r.dam.normal_pool_elev_ft
    return pool if pool is not None and not r.normal_pool_assumed and pool < 0.93 * dam["height_ft"] else None  # normal and largest storage (nearly) alike say nothing about the pool


AT_POOL = "it is taken as {} ft long with its crest at the normal pool ({} ft)"  # the numbers tell whether somebody has changed them since
_AT_POOL = re.compile(re.escape(AT_POOL).replace(r"\{\}", r"(-?[\d.]+)"))
_PASSES = re.compile(r"back-calculated from NID maxDischarge \(([\d,]+) cfs\) at top of dam, C = ([\d.]+)")


def nid_spillway(dam: dict, width: Optional[float], weir_c: float = 3.0) -> Optional[dict]:
    """A free weir that passes the NID's largest discharge with the water at the top of the dam; None when the NID has no discharge.

    The crest follows from the NID's width where that width can be right. One in three records gives the width of a small riser beside the
    discharge of the whole dam: a weir that narrow would have to start far below the pool, or below the streambed. Then, and when there is
    no width at all, the crest stands at the normal pool and the length follows."""
    q, h = dam.get("nid_max_discharge_cfs"), dam.get("height_ft")
    if not q or not h:
        return None
    head = (q / (weir_c * width)) ** (2.0 / 3.0) if width else None
    pool = _normal_pool(dam)
    source, crest, long = f"back-calculated from NID maxDischarge ({q:,.0f} cfs) at top of dam, C = {weir_c}", None, width
    if head is not None:
        crest = round(h - head, 2)
        if crest < max((pool or 0.0) - 0.15 * h, 0.05 * h):
            source += f"; the NID's width of {width:g} ft would need {head:,.0f} ft of water over the spillway to pass that, so "
            crest = None
    else:
        source += "; the NID gives no spillway width, so "
    if crest is None:
        crest = round(min(max(pool or 0.8 * h, 0.3 * h), 0.95 * h), 2)
        long = round(q / (weir_c * (h - crest) ** 1.5), 1)
        source += AT_POOL.format(long, crest)
    return {"name": "Spillway", "crest_elev_ft": crest, "length_ft": long, "coefficient": weir_c, "source": source}


def spillway_follows_pool(dam: dict) -> str:
    """Once the normal pool is known, a spillway that was set at the normal pool moves with it and still passes the same flow at the top of
    the dam. So does one whose crest follows from the width on record and stands below the pool: an open spillway holds no water back above
    its crest, so another one, wider and higher, passes the flow on record. A spillway whose crest or length somebody has entered stays.
    Returns what changed, or an empty text."""
    pool, bed = dam.get("normal_pool_elev_ft"), dam.get("streambed_elev_ft") or 0.0
    top = dam.get("crest_elev_ft") if dam.get("crest_elev_ft") is not None else bed + (dam.get("height_ft") or 0.0)
    if pool is None or not bed < pool < top:
        return ""
    for o in dam.get("outlets") or []:
        source, old, long = str(o.get("source")), o.get("crest_elev_ft"), o.get("length_ft")
        at, passes = _AT_POOL.search(source), _PASSES.match(source)
        if not old or not long or old >= top:
            continue
        if at:
            if (long, old) != (float(at[1]), float(at[2])) or abs(pool - old) < 0.05:
                continue
        elif not passes or pool < old + max(0.5, 0.02 * (top - bed)) or abs(float(passes[2]) * long * (top - old) ** 1.5 / float(passes[1].replace(",", "")) - 1) > 0.02:
            continue
        new = round(long * ((top - old) / (top - pool)) ** 1.5, 1)
        if new > max(long, dam.get("crest_length_ft") or 0.0):
            continue  # the dam has no room for it: volumes.look asks which of the two levels is right
        o["length_ft"], o["crest_elev_ft"] = new, round(float(pool), 2)
        says = AT_POOL.format(new, o["crest_elev_ft"])
        o["source"] = source.replace(at[0], says) if at else source.replace(passes[0], f"{passes[0]}; the NID's width of {long:g} ft would put the crest {pool - old:.1f} ft below the normal pool, so {says}")
        return f"Spillway: crest moved from {old:g} to {pool:g} ft with the normal pool, length {o['length_ft']:g} ft"
    return ""


def project_from_nid(inv: dict[str, Any], weir_c: float = 3.0) -> tuple[dict, list[str]]:
    """Return (project dict, assumptions). Anything not in the NID record is flagged as an assumption."""
    f = to_dam_fields(inv)
    notes: list[str] = []
    words = describe(inv)
    if words:
        notes.append("NID: " + ", ".join(f"{k} {v}" for k, v in words.items()) + ".")
    sw = f.pop("_spillway_width_ft", None)
    dam: dict[str, Any] = {k: v for k, v in f.items()}
    dam.setdefault("normal_storage_acft", 0.0)
    for req in ("height_ft", "crest_length_ft", "max_storage_acft", "surface_area_acres", "drainage_area_sqmi"):
        if req not in dam:
            notes.append(f"NID has no value for {req}; enter it before running.")
    dam["streambed_elev_ft"] = 0.0
    notes.append("Elevations use a local datum with streambed = 0 ft; convert to NAVD88 before final mapping.")
    o = nid_spillway(dam, sw, weir_c)
    if o:
        if words.get("spillway type"):
            o["source"] += f"; NID spillway type {words['spillway type'].lower()}"
        dam["outlets"] = [o]
        notes.append(f"Spillway crest {o['crest_elev_ft']} ft"
                     + (f" and length {o['length_ft']:g} ft" if _AT_POOL.search(o["source"]) else "")
                     + " back-calculated so the spillway passes the NID max discharge at the dam crest."
                     + (" Enter the spillway's real crest and length." if _AT_POOL.search(o["source"]) else ""))
        if words.get("spillway type") == "Controlled":
            notes.append("NID lists a controlled (gated) spillway; a free weir rating does not apply. Enter the gate rating.")
    proj = {
        "project": {"name": f"{dam.get('name', 'Dam')} EAP", "prepared_by": "TBD", "notes": notes},
        "dam": dam,
        "hydrology": {"hazard_profile": "fema_p94", "curve_number": 75, "lag_hr": None, "pmp_24hr_in": None},
        "downstream": [],
        "contacts": [],
    }
    return proj, notes
