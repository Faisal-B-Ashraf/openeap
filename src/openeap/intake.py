"""Build a starter project file from a public NID record."""

from __future__ import annotations

from typing import Any

from .data.nid import describe, to_dam_fields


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
        crest = round(h - head, 2)
        dam["outlets"] = [{
            "name": "Spillway",
            "crest_elev_ft": crest,
            "length_ft": sw,
            "coefficient": weir_c,
            "source": f"back-calculated from NID maxDischarge ({q:,.0f} cfs) at top of dam, C = {weir_c}"
                      + (f"; NID spillway type {words['spillway type'].lower()}" if words.get("spillway type") else ""),
        }]
        notes.append(f"Spillway crest {crest} ft back-calculated so the spillway passes the NID max discharge at the dam crest.")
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
