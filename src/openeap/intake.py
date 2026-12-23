"""Build a starter project file from a public NID record."""

from __future__ import annotations

from typing import Any, Optional

from .data.nid import describe, to_dam_fields


def _normal_pool(dam: dict) -> Optional[float]:
    """The normal pool that the storages in the NID point to, in feet above the streambed."""
    from .hydrology import Reservoir
    from .project import Dam

    try:
        pool = Reservoir(Dam(**dam)).dam.normal_pool_elev_ft
    except (ValueError, TypeError, ZeroDivisionError, OverflowError):
        return None
    return pool if pool is not None and pool < 0.93 * dam["height_ft"] else None  # normal and largest storage alike say nothing about the pool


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
    q, h = dam.get("nid_max_discharge_cfs"), dam.get("height_ft")
    if sw and q and h:
        head = (q / (weir_c * sw)) ** (2.0 / 3.0)
        crest, long = round(h - head, 2), sw
        pool = _normal_pool(dam)
        # One in three NID records gives the width of a small riser beside the discharge of the whole dam: a weir that narrow would have
        # to start far below the pool, or below the streambed, to pass it.
        narrow = crest < max((pool or 0.0) - 0.15 * h, 0.05 * h)
        if narrow:
            crest = round(min(max(pool or 0.0, 0.3 * h), 0.95 * h), 2)
            long = round(q / (weir_c * (h - crest) ** 1.5), 1)
        dam["outlets"] = [{
            "name": "Spillway",
            "crest_elev_ft": crest,
            "length_ft": long,
            "coefficient": weir_c,
            "source": f"back-calculated from NID maxDischarge ({q:,.0f} cfs) at top of dam, C = {weir_c}"
                      + (f"; the NID's width of {sw:g} ft would need {head:,.0f} ft of water over the spillway to pass that, so its crest is set at the "
                         f"normal pool and the length worked out" if narrow else "")
                      + (f"; NID spillway type {words['spillway type'].lower()}" if words.get("spillway type") else ""),
        }]
        notes.append(f"Spillway crest {crest} ft and length {long:g} ft back-calculated so the spillway passes the NID max discharge at the dam crest "
                     f"(the NID's width of {sw:g} ft cannot). Enter the spillway's real crest and length." if narrow else
                     f"Spillway crest {crest} ft back-calculated so the spillway passes the NID max discharge at the dam crest.")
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
