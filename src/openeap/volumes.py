"""The reservoir's volumes and its spillway on the dam's record, held against its levels and its area.

A record can hold numbers that cannot all be true. Three of them change the flood without a word: a normal pool that was read from the lidar on a day when the
reservoir stood low, one number given for the storage at normal pool and at the top of the dam, and a normal pool above the crest of an open spillway. The first
two make the breach flood too small. With the third the reservoir runs off through the spillway as soon as a model starts.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Optional

USUAL = 3.0  # storage grows with about the third power of the water's depth at the dam: the middle of 242 dams in 27 states, nine in ten between 1.4 and 6.5
SAME = 1.02


@dataclass(frozen=True)
class Doubt:
    path: str  # the value that cannot be right
    value: float  # what the other numbers give in its place
    says: str
    basis: str  # where that number comes from
    id: str  # of the gate


def look(dam) -> list[Doubt]:
    """dam: anything with the project's dam fields. A surveyed storage table leaves no doubt about the volumes."""
    get = lambda k: float(getattr(dam, k, None) or 0.0)  # noqa: E731
    height, bed = get("height_ft"), get("streambed_elev_ft")
    crest = getattr(dam, "crest_elev_ft", None)
    full = float(crest) - bed if crest is not None else height
    pool = getattr(dam, "normal_pool_elev_ft", None)
    deep = float(pool) - bed if pool is not None else math.nan
    out = []
    if not getattr(dam, "stage_storage", None):
        volumes = [get(k) for k in ("normal_storage_acft", "max_storage_acft", "surface_area_acres")]
        out = [_pool(bed, full, deep, *volumes), _top(full, stand_in_pool(dam)[0] - bed if pool is None else deep, *volumes)]
    return [d for d in out + [_spillway(bed, full, deep, open_crest(dam))] if d is not None]


def _of(outlet, key: str):
    return outlet.get(key) if isinstance(outlet, dict) else getattr(outlet, key, None)


def open_crest(dam) -> float:
    """The crest of the lowest spillway without gates (nan without one)."""
    gated = re.compile(r"(?<!un)controlled|\bgate[ds]?\b", re.I)
    return min((float(_of(o, "crest_elev_ft")) for o in getattr(dam, "outlets", None) or () if _of(o, "crest_elev_ft") is not None and not gated.search(f"{_of(o, 'name')} {_of(o, 'source')}")), default=math.nan)


def stand_in_pool(dam) -> tuple[float, str]:
    """Where the normal pool is taken to stand when nothing on the record tells its level, and the words for it."""
    low = min((float(_of(o, "crest_elev_ft")) for o in getattr(dam, "outlets", None) or () if _of(o, "crest_elev_ft") is not None), default=None)
    if low is not None:
        return low, "at the lowest spillway crest"
    bed = float(getattr(dam, "streambed_elev_ft", None) or 0.0)
    crest = getattr(dam, "crest_elev_ft", None)
    return bed + 0.8 * (float(crest) - bed if crest is not None else float(getattr(dam, "height_ft", None) or 0.0)), "at 80% of the dam's height"


def _spillway(bed: float, full: float, deep: float, crest: float) -> Optional[Doubt]:
    """The pool against the lowest open spillway."""
    if not (0 < deep and bed + deep > crest + max(1.0, 0.03 * full)):
        return None
    return Doubt("dam.normal_pool_elev_ft", round(crest, 1), f"The normal pool stands at {bed + deep:,.1f} ft and the crest of the spillway at {crest:,.1f} ft. An open spillway lets the {bed + deep - crest:.1f} ft of water between them "
                 "run off, so one of the two levels can't be right. If it is the spillway's, correct it in the question about the spillway.", "the crest of the spillway", "intake.pool_and_spillway")


def _pool(bed: float, full: float, deep: float, normal: float, top: float, acres: float) -> Optional[Doubt]:
    if not (normal > 0 and 0 < deep < full):
        return None
    if acres > 0 and normal / acres > deep:
        says = (f"The {normal:,.0f} acre-feet on record for normal pool would stand {normal / acres:.0f} ft deep on average over the lake's {acres:,.4g} acres. "
                f"With the pool at {bed + deep:,.1f} ft the water is only {deep:.0f} ft deep at the dam, where it is deepest.")
    elif top > SAME * normal and math.log(top / normal) < math.log(full / deep):
        says = (f"The record puts {normal:,.0f} of the {top:,.0f} acre-feet below normal pool. With the pool at {bed + deep:,.1f} ft the lowest {100 * deep / full:.0f}% of the dam's height would hold "
                f"{100 * normal / top:.0f}% of the water: a lake that gets narrower towards its surface.")
    else:
        return None
    level = full * (normal / top) ** (1 / USUAL) if top > SAME * normal else USUAL * normal / acres if acres > 0 else math.nan
    level = min(level, full - max(2.0, 0.06 * full))
    if not level > deep + 1:
        return None
    return Doubt("dam.normal_pool_elev_ft", round(bed + level, 1), says + " The lidar was probably flown on a day when the reservoir stood low.",
                 f"worked out from the volumes on record, with storage growing with the third power of the depth ({level:.1f} ft above the streambed)", "intake.pool_and_volumes")


def _top(full: float, deep: float, normal: float, top: float, acres: float) -> Optional[Doubt]:
    if not (normal > 0 and top > 0 and top <= SAME * normal and acres > 0):
        return None
    if not 1 < full - deep < full:
        return None
    held = normal * (full / deep) ** exponent(deep, normal, acres)
    if held < 1.05 * top:
        return None
    return Doubt("dam.max_storage_acft", float(f"{held:.3g}"), f"The record gives {normal:,.0f} acre-feet for normal pool and {top:,.0f} for the top of the dam, although there are {full - deep:.0f} ft between the two. One of them is the other one's number. "
                 "A flood that overtops the dam finds more water in the reservoir than that.", f"worked out from the {normal:,.0f} acre-feet at normal pool and the lake's {acres:,.4g} acres, which widen with the level",
                 "intake.same_volumes")


def exponent(deep: float, normal: float, acres: float) -> float:
    """b in storage = a depth^b, from the lake's area at normal pool (area = b storage / depth), kept within what real reservoirs have."""
    return min(max(acres * deep / normal, 1.5), 4.0) if acres > 0 and normal > 0 else USUAL
