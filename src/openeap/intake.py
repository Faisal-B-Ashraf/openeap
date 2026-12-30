"""Build a starter project file from a public NID record."""

from __future__ import annotations

import math
import re
from types import SimpleNamespace
from typing import Any, Optional

from .breach import rigid_kind
from .data.nid import describe, the_dam, to_dam_fields
from .plain import figures
from .spillway import PIPE_FT, Way, usual
from .volumes import GATED, SAME, normal_pool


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


TAKEN = "it is taken as {} ft long with its crest at {} ({} ft)"  # the numbers tell whether somebody has changed them since
AT_POOL, AT_WAY, AT_USUAL = "the normal pool", "the lowest way out of the reservoir in the lidar", "the usual height of such spillways"
_TAKEN = re.compile(rf"it is taken as (-?[\d.]+) ft long with its crest at ({AT_POOL}|{AT_WAY}|{AT_USUAL}) \((-?[\d.]+) ft\)")
_PASSES = re.compile(r"back-calculated from NID maxDischarge \(([\d,]+) cfs\) at top of dam, C = ([\d.]+)")


LEAST_HEAD_FT = 0.5  # nobody builds a spillway for less water below the top of the dam


def _long(ft: float) -> float:
    """The length of a weir, rounded. A weir that stands for a pipe can be a fraction of a foot long."""
    return round(ft, 1 if ft >= 10 else 3)


def nid_spillway(dam: dict, width: Optional[float], weir_c: float = 3.0) -> Optional[dict]:
    """A free weir that passes the NID's largest discharge with the water at the top of the dam; None when the NID has no discharge.

    The crest follows from the NID's width where that width can be right. One in three records gives the width of a small riser beside the
    discharge of the whole dam: a weir that narrow would have to start far below the pool, or below the streambed. Others give the flow of a
    pipe beside the width of the spillway, or a width that was typed twice (138138): the crest would lie a hair below the top of the dam. Then,
    and when there is no width at all, the crest stands at the normal pool and the length follows."""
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
        elif head < LEAST_HEAD_FT and not (rigid_kind(dam.get("dam_type")) and width >= 0.8 * (dam.get("crest_length_ft") or math.inf)):  # a wall that the river runs over all along may stand like that
            source += f"; over the NID's width of {width:,.0f} ft that would be {12 * head:.2g} in of water, so the width and the flow don't belong together and "
            crest = None
    else:
        source += "; the NID gives no spillway width, so "
    if crest is None:
        crest = round(min(max(pool or 0.8 * h, 0.3 * h), 0.95 * h), 2)
        long = _long(q / (weir_c * (h - crest) ** 1.5))
        source += TAKEN.format(long, AT_POOL, crest)
    return {"name": "Spillway", "crest_elev_ft": crest, "length_ft": long, "coefficient": weir_c, "source": source}


def by_the_record(source: Any) -> bool:
    """Whether a spillway's length was worked out from the largest discharge on record, by the text of its source."""
    return bool(_PASSES.match(str(source)))


def place_spillway(dam: dict, way: Optional[Way] = None) -> str:
    """Put a spillway whose crest no record gives where it belongs, and let it still pass the flow on record with the water at the top of the dam: at the lowest way out of the reservoir that the lidar
    shows, where that channel is about as wide as the flow needs, else where the spillways of embankments usually stand. A pipe, a spillway with gates and a wall that the river runs over stand at the
    normal pool, and so does the spillway of a dam whose record does not tell the reservoir at normal pool from the full one. A spillway whose crest follows from the width on record stays there unless it stands below the normal pool: an
    open spillway holds no water back above its crest, so another one, wider and higher, passes the flow. One whose crest or length somebody has entered stays.
    Returns what changed, or an empty text."""
    given, bed = dam.get("normal_pool_elev_ft"), dam.get("streambed_elev_ft") or 0.0
    pool = given if given is not None else _pool_taken(dam)
    top = dam.get("crest_elev_ft") if dam.get("crest_elev_ft") is not None else bed + (dam.get("height_ft") or 0.0)
    if pool is not None and not bed < pool < top:
        return ""
    for o in dam.get("outlets") or []:
        source, old, long = str(o.get("source")), o.get("crest_elev_ft"), o.get("length_ft")
        at, passes = _TAKEN.search(source), _PASSES.match(source)
        if not old or not long or old >= top:
            continue
        if at:
            if not where(o):
                continue
        elif given is None and not GATED.search(source) or not passes or pool is None or pool < old + max(0.5, 0.02 * (top - bed)) or abs(float(passes[2]) * long * (top - old) ** 1.5 / float(passes[1].replace(",", "")) - 1) > 0.02:
            continue
        flow = float(passes[1].replace(",", "")) / float(passes[2]) if passes else long * (top - old) ** 1.5  # over the weir's coefficient
        longer = lambda crest: _long(flow / (top - crest) ** 1.5)  # noqa: E731
        room = max(long, dam.get("crest_length_ft") or 0.0)
        found = way is not None and passes and way.goes_with(float(passes[1].replace(",", ""))) and longer(way.crest_ft) <= room and (pool is None or way.crest_ft > pool - 0.05)
        new, there = (way.crest_ft, AT_WAY) if found else (pool, AT_POOL)
        if not found and pool is not None and passes and not GATED.search(source) and _apart(dam):
            high = usual(pool, bed, top, flow, dam.get("crest_length_ft") or 0.0)
            new, there = (high, AT_USUAL) if high > pool + 0.05 and longer(high) >= PIPE_FT else (new, there)
        if new is None or abs(new - old) < 0.05 and at and at[2] == there or longer(new) > room:
            continue  # where the dam has no room for it, volumes.look asks which of the two levels is right
        o["length_ft"], o["crest_elev_ft"] = longer(new), round(float(new), 2)
        says = TAKEN.format(o["length_ft"], there, o["crest_elev_ft"])
        o["source"] = source.replace(at[0], says) if at else source.replace(passes[0], f"{passes[0]}; the NID's width of {long:g} ft would put the crest {pool - old:.1f} ft below the normal pool, so {says}")
        return f"Spillway: crest moved from {old:g} to {o['crest_elev_ft']:g} ft ({there}), length {figures(o['length_ft'])} ft"
    return ""


def where(o) -> str:
    """Where OpenEAP has put this spillway of a project by itself: AT_POOL, AT_WAY or AT_USUAL. Empty when its crest is on record or somebody has changed its numbers."""
    of = o.get if isinstance(o, dict) else lambda k: getattr(o, k, None)
    at = _TAKEN.search(str(of("source")))
    return at[2] if at and (of("length_ft"), of("crest_elev_ft")) == (float(at[1]), float(at[3])) else ""


def worked_out(o, top: float) -> tuple[str, float]:
    """Which numbers of a spillway no record gives, so that OpenEAP has worked them out ("crest and length", "crest" or nothing), and the flow on record that they go with."""
    passes = _PASSES.match(str(o.source))
    if not passes:
        return "", 0.0
    flow = float(passes[1].replace(",", ""))
    if _TAKEN.search(o.source):
        return "crest and length" if where(o) else "", flow
    return "crest" if abs(float(passes[2]) * o.length_ft * max(top - o.crest_elev_ft, 0.0) ** 1.5 / flow - 1) <= 0.02 else "", flow


def _apart(dam: dict) -> bool:
    """An embankment whose record tells the reservoir at normal pool from the full one."""
    return not rigid_kind(dam.get("dam_type")) and (dam.get("max_storage_acft") or 0) > SAME * (dam.get("normal_storage_acft") or 0) > 0


def _pool_taken(dam: dict) -> Optional[float]:
    """The level of the normal pool that the calculation takes as long as nobody has given one. A spillway that OpenEAP itself has put at the pool or above it has no say in that."""
    known = [o for o in dam.get("outlets") or [] if where(o) not in (AT_POOL, AT_USUAL)]
    return normal_pool(SimpleNamespace(**{**dam, "outlets": known})) if dam.get("height_ft") else None


def spillway_source(data: dict) -> None:
    """Let a project's list of sources say about a back-calculated spillway what stands beside its numbers: they move with the normal pool."""
    sources, out = data.get("input_sources") or {}, (data.get("dam") or {}).get("outlets") or []
    if out and str(sources.get("dam.outlets")).startswith("default: back-calculated"):
        sources["dam.outlets"] = f"default: {out[0].get('source')} (screening only)"


LACKS = {"height_ft": "the dam's height", "crest_length_ft": "the dam's length", "normal_storage_acft": "the storage at normal pool", "max_storage_acft": "the storage at the top of the dam",
         "surface_area_acres": "the lake's area", "drainage_area_sqmi": "the drainage area"}


def project_from_nid(inv: dict[str, Any], weir_c: float = 3.0) -> tuple[dict, list[str]]:
    """Return (project dict, assumptions). Anything not in the NID record is flagged as an assumption."""
    f = to_dam_fields(inv)
    notes: list[str] = []
    words = describe(inv)
    if words:
        notes.append("NID: " + ", ".join(f"{k} {v}" for k, v in words.items()) + ".")
    sw = f.pop("_spillway_width_ft", None)
    dam: dict[str, Any] = {k: the_dam(v) if k == "name" else v for k, v in f.items()}
    if lacks := [says for k, says in LACKS.items() if k not in dam]:
        notes.append(f"The national inventory has no value for {', '.join(lacks[:-1])}{' and ' if lacks[1:] else ''}{lacks[-1]}.")
    dam["streambed_elev_ft"] = 0.0
    notes.append("Elevations use a local datum with the streambed at 0 ft; convert to NAVD88 before final mapping.")
    o = nid_spillway(dam, sw, weir_c)
    if o:
        if words.get("spillway type"):
            o["source"] += f"; NID spillway type {words['spillway type'].lower()}"
        dam["outlets"] = [o]
        place_spillway(dam)
        both = _TAKEN.search(o["source"])  # no numbers here: the spillway moves when the normal pool or the way out is found
        notes.append(f"The spillway's crest {'and length are' if both else 'is'} back-calculated so that it passes the NID max discharge with the water at the top of the dam."
                     + (" Enter the spillway's real crest and length." if both else ""))
        if words.get("spillway type") == "Controlled":
            notes.append("NID lists a spillway with gates. OpenEAP takes it for an open one with its crest at the normal pool, or higher, that lets out the largest discharge on record with the water at the top of the dam: "
                         "gates that hold the pool and stand wide open in the largest flood. Where a gate can stick, enter less.")
    proj = {
        "project": {"name": f"{dam.get('name') or dam.get('nid_id') or 'Dam'} EAP", "prepared_by": "TBD", "notes": notes},
        "dam": dam,
        "hydrology": {"hazard_profile": "fema_p94", "curve_number": 75, "lag_hr": None, "pmp_24hr_in": None},
        "downstream": [],
        "contacts": [],
    }
    return proj, notes
