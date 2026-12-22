"""Cascade (domino) failure: other dams on the river that the breach flood could take with it, or that could take
this dam with them.

Research finds the dams up- and downstream (USGS NLDI, the National Inventory of Dams) and this module screens each
one with NID numbers only:

* Sizeable: at least 25 ft high or 50 ac-ft of storage, the lower bounds of the USACE "small" size class
  (33 CFR 222.6, Appendix D, Table 1). Smaller dams are listed and left alone.
* A dam downstream may be overtopped when the breach volume its spillway cannot pass is more than the room left in
  its reservoir. For a triangular flood of peak Qb and volume V through a spillway that passes Q, that volume is
  V (1 - Q / Qb). On the flood day the storm already uses part of the spillway and, in proportion, of the room.
* It matters when its own breach would add 10% or more to the flood there, on a fair-weather day or on the flood day
  (OpenEAP's threshold, not a regulation).
* A dam upstream matters when its reservoir adds 10% or more to the water this dam would release.

A dam that passes the screen is put to the engineer as one yes or no question. The answer is theirs: OpenEAP never
adds a cascade failure by itself. A yes puts the dam's failure in the HEC-RAS plans (triggered when the water
reaches its crest, so HEC-RAS confirms or refutes the overtopping), in the screening corridor and on the maps.

References
  FERC Engineering Guidelines, Chapter 2, Sections 2-3.1.4 and 2-4.1.5: consider domino-like failure of downstream
      dams, and route the failure wave to see whether any of them would breach. Appendix II-A, Table 1 (p. 2-A-8):
      breach width, side slope and time for concrete, masonry and timber dams.
  FERC Engineering Guidelines, Chapter 6, Section 6-3.2.2 H: domino effect decided case by case; when the failure
      would cause downstream dams to fail, the routing includes those failures; coordinate with their owners.
  FEMA P-946 (2013), Sections 4.5 and 5.1: a release from an upstream dam may overtop and fail a downstream dam, and
      its hazard class is then at least as high as the downstream dam's.
  NYSDEC TOGS 3.1.5, Section IV.D.8: hazard class reflects domino-like failures of downstream dams.
  Washington Dept. of Ecology, Dam Safety Guidelines, Technical Note 1 (Pub. 92-55E, 2007), Section 5.3: sum the
      peaks of the dams that fail; the volume behind a dam includes what upstream failures release into it.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from . import breach as br

MIN_HEIGHT_FT = 25.0
MIN_STORAGE_ACFT = 50.0
MIN_EFFECT = 0.10
SIZE_REF = "33 CFR 222.6, Appendix D, Table 1"
REF = ("FERC Engineering Guidelines Ch. 2, Sections 2-3.1.4 and 2-4.1.5, and Ch. 6, Section 6-3.2.2 H; "
       "FEMA P-946 (2013), Sections 4.5 and 5.1")
FERC_BREACH = "FERC Engineering Guidelines Ch. 2, Appendix II-A, Table 1 (p. 2-A-8)"
EMBANKMENT = ("earth", "rockfill")
FIELDS = ("name", "position", "river_mile", "latitude", "longitude", "dam_type", "height_ft", "crest_length_ft",
          "normal_storage_acft", "max_storage_acft", "surface_area_acres", "max_discharge_cfs", "breach_width_ft",
          "breach_time_hr")


# ------------------------------------------------------------------ one dam's record

def key_for(nid_id: Optional[str], name: Optional[str]) -> str:
    return nid_id or re.sub(r"[^a-z0-9]+", "_", (name or "dam").lower()).strip("_") or "dam"


def from_nid(inv: dict[str, Any]) -> dict[str, Any]:
    """A dam's row from its NID inventory record."""
    from .data import nid

    f = nid.to_dam_fields(inv)
    words = nid.describe(inv).get("dam type", "")
    return {"key": key_for(f.get("nid_id"), f.get("name")), "nid_id": f.get("nid_id"), "name": f.get("name"),
            "latitude": f.get("latitude"), "longitude": f.get("longitude"), "river": f.get("river"),
            "owner": f.get("owner"), "year_completed": f.get("year_completed"), "hazard_class": f.get("hazard_class"),
            "dam_type": words.split(";")[0].strip() or None, "height_ft": f.get("height_ft"),
            "crest_length_ft": f.get("crest_length_ft"), "normal_storage_acft": f.get("normal_storage_acft"),
            "max_storage_acft": f.get("max_storage_acft"), "surface_area_acres": f.get("surface_area_acres"),
            "max_discharge_cfs": f.get("nid_max_discharge_cfs")}


def storage(row: dict) -> float:
    """Storage at the top of the dam (ac-ft); the normal storage where that is all the record gives."""
    return float(max(row.get("max_storage_acft") or 0.0, row.get("normal_storage_acft") or 0.0))


def room(row: dict) -> float:
    """Storage between normal pool and the top of the dam; none when the record lacks either."""
    if not (row.get("max_storage_acft") and row.get("normal_storage_acft") is not None):
        return 0.0
    return max(float(row["max_storage_acft"]) - float(row["normal_storage_acft"]), 0.0)


def sizeable(row: dict) -> bool:
    return (row.get("height_ft") or 0.0) >= MIN_HEIGHT_FT or storage(row) >= MIN_STORAGE_ACFT


def usable(row: dict) -> bool:
    """Whether the record is enough to breach the dam: a height and a storage."""
    return bool(row.get("height_ft")) and storage(row) > 0


def is_embankment(row: dict) -> bool:
    """Earth and rockfill; also when the record gives no type, or one with no breach guidance."""
    t = (row.get("dam_type") or "").lower()
    return t in EMBANKMENT or _rigid(t) is None


def _rigid(t: str) -> Optional[str]:
    if t in ("arch", "multi-arch"):
        return "arch"
    if t in ("gravity", "roller-compacted concrete", "concrete", "masonry", "stone", "buttress"):
        return "gravity"
    return "crib" if t == "timber crib" else None


# ------------------------------------------------------------------ its breach

def geometry(row: dict) -> br.BreachEstimate:
    """The breach of another dam, with the engineer's width and time laid over the estimate."""
    e = _estimate(row)
    w, t = row.get("breach_width_ft"), row.get("breach_time_hr")
    if w:
        e.bavg_ft, e.z = float(w), min(e.z, round(float(w) / float(row["height_ft"]), 2))
    if t:
        e.tf_hr = float(t)
    if w or t:
        e.notes = " and ".join(["width"] * bool(w) + ["time"] * bool(t)) + " entered by the engineer"
    return e


def _estimate(row: dict) -> br.BreachEstimate:
    """Overtopped with its pool at the crest: Froehlich (2008) for an embankment, the FERC table for concrete,
    masonry and timber (the wide, fast end of each range)."""
    h, vol = float(row["height_ft"]), storage(row)
    crest = float(row.get("crest_length_ft") or 0.0)
    kind = None if is_embankment(row) else _rigid(row["dam_type"].lower())
    if kind is None:
        e = br.froehlich_2008(br.BreachInputs("overtopping", h, h, vol, crest or 5 * h))
        why = [] if row.get("dam_type") else ["NID gives no dam type: taken as an embankment"]
        if crest and e.bavg_ft > crest:
            e.bavg_ft = crest
            why.append("width held to the crest length")
        if e.bavg_ft < h * e.z:  # a V-shaped breach: no flatter than the width allows
            e.z = round(e.bavg_ft / h, 2)
            why.append("side slopes steepened so that the bottom width is not negative")
        e.notes = "; ".join(why)
        return e
    w = crest or 5 * h
    width, tf, what = {"arch": (w, 0.1, "arch dam: the whole crest, in 0.1 hour"),
                       "gravity": (0.5 * w, 0.1, "gravity, masonry or buttress dam: half the crest length (the usual "
                                                 "upper bound), in 0.1 hour"),
                       "crib": (min(4 * h, w), 0.1, "timber crib dam: four times the height, in 0.1 hour")}[kind]
    e = br.BreachEstimate("ferc_table", width, 0.0, tf, FERC_BREACH,
                          what + ("" if crest else "; NID gives no crest length, taken as 5 times the height"))
    e._hb = h
    return e


def simulate(row: dict) -> br.BreachHydrograph:
    """The breach outflow of another dam (OpenEAP's DAMBRK weir with level-pool drawdown), elevations from its bed."""
    from .hydrology import Reservoir
    from .project import Dam

    h, vol = float(row["height_ft"]), storage(row)
    d = Dam(name=row.get("name") or "dam", latitude=0.0, longitude=0.0, hazard_class="Undetermined", height_ft=h,
            crest_length_ft=float(row.get("crest_length_ft") or 5 * h), max_storage_acft=vol,
            normal_storage_acft=min(float(row.get("normal_storage_acft") or 0.0), vol),
            surface_area_acres=float(row.get("surface_area_acres") or 0.001), drainage_area_sqmi=1.0)
    return br.simulate_breach(geometry(row), Reservoir(d), h, 0.0, h)


def breach_peaks(row: dict) -> dict[str, float]:
    """Its breach peak(s) for the screening corridor: the regressions for an embankment, as for this dam; the
    simulated breach for a concrete, masonry or timber dam (the regressions are from embankments)."""
    from .research.downstream import screening_peaks

    if row.get("breach_width_ft") or row.get("breach_time_hr"):
        return {"engineer": float(simulate(row).peak_cfs)}
    if is_embankment(row):
        return {k: v for k, (v, _) in screening_peaks(float(row["height_ft"]), storage(row)).items()}
    return {"ferc_table_weir": float(simulate(row).peak_cfs)}


def breach_peak(row: dict) -> float:
    return max(breach_peaks(row).values())


# ------------------------------------------------------------------ the screen

def held_back(volume_acft: float, qb: float, passes: float) -> float:
    """The part of a triangular flood (peak qb, volume) above what the spillway passes: what must be stored."""
    return volume_acft * (1.0 - passes / qb) if qb > passes > 0 else (volume_acft if qb > 0 >= passes else 0.0)


def screen_downstream(row: dict, qb: float, storm: float, volume_acft: float, end_mi: Optional[float] = None) -> dict:
    """The row with the verdict: qb is the breach flood reaching the dam, storm the design flood already in the
    river there, volume_acft what the breach releases. end_mi: where the screening corridor ends; the flood at a dam
    past it is not known, so nothing is asked about it."""
    r = {**row, "position": "downstream", "arriving_cfs": round(qb), "storm_cfs": round(storm),
         "volume_acft": round(volume_acft), "sizeable": sizeable(row)}
    if not r["sizeable"] or not usable(row):
        return {**r, "ask": False, "overtops": None}
    if end_mi is not None and float(row.get("river_mile") or 0.0) > end_mi + 0.25:
        return {**r, "ask": False, "overtops": None, "past_end_mi": end_mi}
    cap, free = float(row.get("max_discharge_cfs") or 0.0), room(row)
    left = max(cap - storm, 0.0)
    free_flood = free * (left / cap if cap else 0.0)
    fair, flood = held_back(volume_acft, qb, cap), held_back(volume_acft, qb, left)
    own = breach_peak(row)
    dry, wet = bool(fair > free), bool(flood > free_flood or storm > cap)
    r.update(breach_peak_cfs=round(own), effect_fair_pct=round(100 * own / qb) if qb else None,
             effect_pct=round(100 * own / (qb + storm)) if qb + storm else None, room_acft=round(free),
             to_store_acft=round(fair), overtops_fair=dry, overtops=wet)
    r["ask"] = bool((dry and own >= MIN_EFFECT * qb) or (wet and own >= MIN_EFFECT * (qb + storm)))
    return r


def screen_upstream(row: dict, dam) -> dict:
    """The row with the verdict for a dam upstream: its whole breach peak is taken to reach this dam (no valley
    storage in between), and its reservoir adds to the volume this dam's breach releases."""
    from .research.downstream import screening_peaks

    r = {**row, "position": "upstream", "sizeable": sizeable(row)}
    vol = float(dam.max_storage_acft or dam.normal_storage_acft or 0.0)
    if not r["sizeable"] or not usable(row) or not (dam.height_ft and vol):
        return {**r, "ask": False, "overtops": None}
    own, add = breach_peak(row), storage(row)
    cap = float(dam.nid_max_discharge_cfs or 0.0)
    free = max(vol - float(dam.normal_storage_acft or vol), 0.0)
    # Froehlich (1995a): the regression whose peak grows with the volume (USBR 1982 uses the height alone)
    base, more = (screening_peaks(float(dam.height_ft), v)["froehlich_1995a"][0] for v in (vol, vol + add))
    fair = held_back(add, own, cap)
    r.update(arriving_cfs=round(own), volume_acft=round(add), breach_peak_cfs=round(own), room_acft=round(free),
             to_store_acft=round(fair), effect_pct=round(100 * add / vol), peak_up_pct=round(100 * (more / base - 1)),
             overtops_fair=bool(fair > free), overtops=bool(fair > free))
    r["ask"] = bool(add >= MIN_EFFECT * vol)
    return r


# ------------------------------------------------------------------ the project's list

def rows(project, ev) -> list[dict]:
    """Every other dam research screened, with the engineer's decisions and values laid over it, then the dams the
    engineer entered. `include` is True, False or None (not decided); `state` is one of small, holds, ask, fails,
    no_data."""
    said = dict(getattr(project, "cascade_dams", None) or {})
    out = []
    for fact in ("watershed.cascade_downstream", "watershed.cascade_upstream"):
        for r in (ev.first(fact) if ev is not None else None) or []:
            out.append(overlay(r, said.pop(r["key"], None)))
    for key, c in said.items():  # not found by research
        c = c if isinstance(c, dict) else c.model_dump()
        if c.get("height_ft"):
            r = {"key": key, "nid_id": key if re.fullmatch(r"[A-Z]{2}\d{5}.*", key) else None, "by_hand": True,
                 "position": "downstream", "ask": True, "sizeable": True, "name": key}
            out.append(overlay(r, c))
    return sorted(out, key=lambda r: (r["position"] != "downstream", r.get("river_mile") or r.get("distance_mi") or 0))


def overlay(row: dict, said) -> dict:
    """A row with the engineer's decision and values laid over it, and its state."""
    r = dict(row)
    c = {} if said is None else said if isinstance(said, dict) else said.model_dump()
    for k in FIELDS:
        if c.get(k) is not None and c[k] != r.get(k):
            r[k] = c[k]
            r["edited"] = True
    r["include"], r["note"] = c.get("include"), c.get("note")
    if r["include"] is not None:
        r["state"] = "fails" if r["include"] else "holds"
    else:
        r["state"] = ("no_data" if r.get("no_record") or (r.get("sizeable") and not usable(r)) else "ask" if r.get("ask")
                      else "holds" if r.get("sizeable") else "small")
    return r


def failing(project, ev, position: Optional[str] = None) -> list[dict]:
    """The dams the engineer said fail too, and that can be breached from their record."""
    return [r for r in rows(project, ev) if r["include"] and usable(r) and (position is None or r["position"] == position)]


def stale(project, ev) -> bool:
    """Whether the screening corridor was computed with other cascade decisions than the project has now."""
    fl = ev.first("downstream.screening_flood") if ev is not None else None
    if not fl:
        return False
    return (sorted((c["key"], c["volume_acft"]) for c in fl.get("cascade") or [])
            != sorted((r["key"], round(storage(r))) for r in failing(project, ev)))


# ------------------------------------------------------------------ in words

def where(r: dict) -> str:
    if r["position"] == "upstream":
        return f"about {r['distance_mi']:g} miles upstream" if r.get("distance_mi") else "upstream"
    return f"{r['river_mile']:g} miles below the dam" if r.get("river_mile") is not None else "downstream"


def title(r: dict) -> str:
    return (r.get("name") or r["key"]) + (f" (NID {r['nid_id']})" if r.get("nid_id") else "")


def describe(r: dict) -> str:
    bits = [str(r["dam_type"]).lower() + " dam" if r.get("dam_type") else "dam (type not in the NID)"]
    if r.get("height_ft"):
        bits.append(f"{r['height_ft']:g} ft high")
    if storage(r):
        bits.append(f"{storage(r):,.0f} ac-ft at the top of dam")
    if r.get("hazard_class"):
        bits.append(f"{r['hazard_class']} hazard")
    return ", ".join(bits)


def sentence(r: dict) -> str:
    """'Lower Dam is an earth dam, 30 ft high, ..., 2.1 miles below the dam'."""
    d = describe(r)
    return f"{r.get('name') or r['key']} is {'an' if d[0] in 'aeiou' else 'a'} {d}, {where(r)}"


def finding(r: dict, dam_name: str = "this dam") -> str:
    """Why the dam is asked about, or why it is not."""
    if r.get("no_record") and not r.get("height_ft"):
        return "USGS lists it on the river but no NID record matches it, so it could not be screened"
    if not r.get("sizeable"):
        return f"below the size OpenEAP asks about ({MIN_HEIGHT_FT:g} ft or {MIN_STORAGE_ACFT:g} ac-ft; {SIZE_REF})"
    if not usable(r):
        return "the NID gives no height or no storage, so it could not be screened"
    if r.get("by_hand"):
        return "entered by the engineer"
    cap = r.get("max_discharge_cfs") if r["position"] == "downstream" else None
    if r["position"] == "upstream":
        s = (f"If it fails, up to {r['volume_acft']:,} ac-ft arrives at up to {r['arriving_cfs']:,} cfs. {dam_name} has "
             f"{r['room_acft']:,} ac-ft of room between normal pool and the top of dam, so it "
             + ("would likely be overtopped even from normal pool" if r["overtops"] else
                "would likely hold from normal pool, but its pool is higher on the flood day"))
        return s + (f". That is {r['effect_pct']}% on top of the water {dam_name} releases alone, and about "
                    f"{r['peak_up_pct']}% on its breach peak (Froehlich 1995a)"
                    + ("" if r["ask"] else ", too little to change the maps"))
    if r.get("past_end_mi") is not None:
        return (f"it is past the end of the screening corridor (mile {r['past_end_mi']:g}), where about "
                f"{r['arriving_cfs']:,} cfs of the breach flood is left, so it was not screened")
    s = f"The breach flood reaches it at about {r['arriving_cfs']:,} cfs"
    if r["storm_cfs"]:
        s += f", on top of {r['storm_cfs']:,} cfs already in the river on the flood day"
    s += (f". Its spillway passes {cap:,.0f} cfs" if cap else ". The NID gives no spillway capacity, so none is counted")
    s += f" and it has {r['room_acft']:,} ac-ft of room above normal pool, so it "
    if not r["overtops"]:
        return s + "should pass the flood without being overtopped"
    s += "would likely be overtopped" + (", on a fair-weather day too" if r["overtops_fair"] else " on the flood day")
    s += f". If it fails, it adds up to {r['breach_peak_cfs']:,} cfs"
    if _rigid(str(r.get("dam_type") or "").lower()) == "gravity" and not is_embankment(r) and not r.get("breach_width_ft"):
        s += " (an upper bound: half its crest gone at once)"
    s += ", "
    wet = f"{r['effect_pct']}% of the flood-day flow there"
    if r["overtops_fair"] or not r["storm_cfs"]:
        s += f"{r['effect_fair_pct']}% of the breach flood there" + (f" ({wet})" if r["storm_cfs"] else "")
    else:
        s += wet
    return s + ("" if r["ask"] else ", too little to change the maps")
