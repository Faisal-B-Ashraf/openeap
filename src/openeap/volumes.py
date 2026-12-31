"""The reservoir's volumes and its spillway on the dam's record, held against its levels and its area.

A record can hold numbers that cannot all be true. Four of them change the flood without a word: a normal pool that was read from the lidar on a day when the
reservoir stood low, one number given for the storage at normal pool and at the top of the dam, a normal pool above the crest of an open spillway, and more water
above the normal pool than the lake has room for. The first two make the breach flood too small. With the third the reservoir runs off through the spillway as soon
as a model starts. A curve drawn through the fourth opens the reservoir so wide above the dam that it swallows a storm.

The models take every spillway as an open weir. Gates hold the lake above the sill that a drawing gives as their crest, and a pipe that runs full lets out a small part of what a weir as long as its
inlet does. Entered as they are, both make the design flood too low, so they are asked about too.

Where nothing gives the level of the normal pool, `normal_pool` puts it where the volumes on record have it, on the storage table if there is one.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Optional

from .plain import figures, in_a_row
from .project import weir_length

USUAL = 3.0  # storage grows with about the third power of the water's depth at the dam: the middle of 242 dams in 27 states, nine in ten between 1.4 and 6.5
# No shape of reservoir has a higher power than this (U.S. Bureau of Reclamation, Reservoir Sedimentation, 1982, page 22: lakes 3.5 to 4.5, every kind of valley less). Two volumes and two levels on
# record that ask for more can't go together. At 43 dams of that kind the ground above the lake was measured in the lidar: the volume on record for the top of the dam is 31% too large in the middle, and
# what the lake's area gives is 6% off
MOST = 4.5
SAME = 1.02
CLOSE = 1.25  # two volumes within this ratio of each other go together
GATED = re.compile(r"(?<!un)controlled|\bgate[ds]?\b", re.I)  # in a spillway's name or source
PIPED = re.compile(r"\b(pipe|riser|conduit|culvert|drop[- ]inlet|low[- ]level|outlet works|orifice|siphon|penstock|morning[- ]glory|principal)", re.I)  # in its name
SMALL = 0.05  # an outlet that lets out less than this share of all of them makes no difference


@dataclass(frozen=True)
class Doubt:
    path: str  # the value that cannot be right
    value: Any  # what the other numbers give in its place. None where they give nothing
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
        out = [too_low(bed, full, deep, *volumes), _top(full, deep, *volumes) if pool is not None else _one_number(full, stand_in_pool(dam)[0] - bed, *volumes)]
    outlets = getattr(dam, "outlets", None) or ()
    return [d for d in out + [_spillway(bed, full, deep, open_crest(dam)), _gates(bed, full, deep, outlets, float(_of(dam, "crest_length_ft") or 0.0)), _pipe(full, bed + full, outlets)] if d is not None]


def power(deep: float, full: float, normal: float, top: float) -> float:
    """b in storage = a depth^b through the volumes on record at normal pool and at the top of the dam. nan where one number stands for both."""
    return math.log(top / normal) / math.log(full / deep) if 0 < deep < full and top > SAME * normal > 0 else math.nan


def by_volumes(dam) -> float:
    """The level of the normal pool that the two volumes on record point to, with storage growing with the third power of the depth. nan where one number stands for both, or one is missing."""
    get = lambda k: float(getattr(dam, k, None) or 0.0)  # noqa: E731
    normal, top, bed, crest = get("normal_storage_acft"), get("max_storage_acft"), get("streambed_elev_ft"), getattr(dam, "crest_elev_ft", None)
    full = float(crest) - bed if crest is not None else get("height_ft")
    return bed + full * (normal / top) ** (1 / USUAL) if full > 0 and top > SAME * normal > 0 else math.nan


def normal_pool(dam) -> float:
    """The level where the calculation puts the normal pool as long as nobody has given it: hydrology.Reservoir says why."""
    at, low = on_table(dam)[0] if getattr(dam, "stage_storage", None) else by_volumes(dam), open_crest(dam)
    return stand_in_pool(dam)[0] if math.isnan(at) else low if float(getattr(dam, "streambed_elev_ft", None) or 0.0) < low < at else at


def on_table(dam) -> tuple[float, str]:
    """The level of the normal pool on the project's storage table, and in words what puts it there. (nan, "") where the record tells nothing.

    It stands where the table holds the volume on record for it, as long as the record goes with the table at the top of the dam. If not, two things on record still point to it: the share of the water
    that stands below it, and the lake's area. The middle of the two is taken. At 66 dams of that kind whose lake the lidar shows, it comes within 4% of the dam's height at half of them and within 11%
    at nine in ten; by the share alone that is 10% and 17%. One number on record for both volumes tells nothing about the pool, which leaves the area."""
    get = lambda k: float(getattr(dam, k, None) or 0.0)  # noqa: E731
    normal, most, acres, crest = get("normal_storage_acft"), get("max_storage_acft"), get("surface_area_acres"), getattr(dam, "crest_elev_ft", None)
    e, s = zip(*sorted(dam.stage_storage))
    top = float(crest) if crest is not None else get("streambed_elev_ft") + get("height_ft")
    holds, two = _along(top, e, s), most > SAME * normal > 0
    if normal > 0 and normal < holds and (not most or two and 1 / CLOSE <= holds / most <= CLOSE):
        return float(_along(normal, s, e)), f"there the storage table holds the {normal:,.0f} acre-feet on record for it"
    middles, areas = [], []
    for h0, h1, s0, s1 in zip(e, e[1:], s, s[1:]):  # the lake's area between two rows of the table. It can't get smaller with the level
        if h1 > h0 and (not areas or (s1 - s0) / (h1 - h0) > areas[-1]):
            middles.append((h0 + h1) / 2)
            areas.append((s1 - s0) / (h1 - h0))
    found = []
    if two:
        found.append((_along(holds * normal / most, s, e), f"it holds the same share of that as the record has below the normal pool ({normal / most:.0%})"))
    if len(areas) > 1 and areas[0] <= acres <= areas[-1] and _along(acres, areas, middles) < top:
        found.append((_along(acres, areas, middles), f"the lake covers the {figures(acres, 4)} acres on record"))
    if not found:
        return math.nan, ""
    apart = f"the storage table holds {holds:,.0f} acre-feet at the top of the dam where the record has {most:,.0f}, so the record's volumes don't go with it" if two else \
        "the record gives one number for the storage at normal pool and at the top of the dam"
    return float(sum(h for h, _ in found) / len(found)), (f"{apart}, and there {found[0][1]}" if len(found) == 1 else
                                                          f"{apart}. At {found[0][0]:,.1f} ft {found[0][1]}, and at {found[1][0]:,.1f} ft {found[1][1]}. That is the middle of the two")


GUESS = "a rough guess from the"


def guessed(sources: Optional[dict], name: str) -> bool:
    """Whether a volume of the project is OpenEAP's own rough guess (`from_the_other`), which somebody took in the guided setup. Then no record has it, and it can't tell where the normal pool stands either."""
    return f"OpenEAP, {GUESS}" in str((sources or {}).get(f"dam.{name}") or "")


def from_the_other(dam, name: str, pool_ft: Optional[float] = None) -> Optional[tuple[float, str]]:
    """A rough guess at the storage at the top of the dam ("max_storage_acft") from the one at normal pool, or the other way round, where the record gives only one of the two; and in words what it goes by.
    pool_ft: where the normal pool stands when the project doesn't say it."""
    get = lambda k: float(getattr(dam, k, None) or 0.0)  # noqa: E731
    normal, top, acres, bed, crest = get("normal_storage_acft"), get("max_storage_acft"), get("surface_area_acres"), get("streambed_elev_ft"), getattr(dam, "crest_elev_ft", None)
    full = float(crest) - bed if crest is not None else get("height_ft")
    own = getattr(dam, "normal_pool_elev_ft", None)
    level, where = (float(own if own is not None else pool_ft), "") if own is not None or pool_ft is not None else stand_in_pool(dam)
    deep = level - bed
    if not 0 < deep < full:
        return None
    stands = f"the normal pool {deep:.0f} ft above the streambed{f' ({where})' if where else ''} and the top of the dam at {full:.0f} ft"
    if name == "max_storage_acft" and normal > 0:
        by = f"the lake's {figures(acres, 4)} acres, which widen with the level" if acres > 0 else "storage growing with the third power of the depth, as in most reservoirs"
        return normal * (full / deep) ** exponent(deep, normal, acres), f"{GUESS} {normal:,.0f} acre-feet at normal pool, with {stands}, and with {by}"
    if name == "normal_storage_acft" and top > 0:
        return top * (deep / full) ** USUAL, f"{GUESS} {top:,.0f} acre-feet at the top of the dam, with {stands}, and with storage growing with the third power of the depth, as in most reservoirs"
    return None


def _along(x: float, xs, ys) -> float:
    """y at x on straight lines through the points, the last one drawn on."""
    i = next((i for i in range(1, len(xs)) if x <= xs[i]), len(xs) - 1)
    return ys[i - 1] + (ys[i] - ys[i - 1]) * (max(x, xs[0]) - xs[i - 1]) / (xs[i] - xs[i - 1])


def _of(outlet, key: str):
    return outlet.get(key) if isinstance(outlet, dict) else getattr(outlet, key, None)


def gated(outlet) -> bool:
    """Whether a spillway of the project has gates, by its name or its source."""
    return bool(GATED.search(f"{_of(outlet, 'name')} {_of(outlet, 'source')}"))


def lets_out(outlet, level_ft: float, top_ft: float) -> float:
    """The flow of a spillway of the project with the water at this level, cfs. top_ft: the top of the dam, for one whose flow there is given."""
    crest, c, given = float(_of(outlet, "crest_elev_ft") or 0.0), float(_of(outlet, "coefficient") or 3.0), _of(outlet, "flow_at_top_cfs")
    long = weir_length(float(given), c, top_ft - crest) if given else float(_of(outlet, "length_ft") or 0.0)
    return c * long * max(level_ft - crest, 0.0) ** 1.5


def open_crest(dam) -> float:
    """The crest of the lowest spillway without gates (nan without one)."""
    return min((float(_of(o, "crest_elev_ft")) for o in getattr(dam, "outlets", None) or () if _of(o, "crest_elev_ft") is not None and not gated(o)), default=math.nan)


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


def _row(outlet) -> dict:
    keys = ("name", "crest_elev_ft", "length_ft", "coefficient", "flow_at_top_cfs", "source")
    return {k: _of(outlet, k) for k in keys if _of(outlet, k) is not None}


def _gates(bed: float, full: float, deep: float, outlets, long: float) -> Optional[Doubt]:
    """Gates whose crest is given as their sill, below the pool that they hold. long: the dam's length, 0 where it is not known."""
    pool, top = bed + deep, bed + full
    low = [o for o in outlets if gated(o) and _of(o, "crest_elev_ft") is not None and pool > float(_of(o, "crest_elev_ft")) + max(1.0, 0.03 * full)]
    if not (0 < deep < full and low):
        return None
    shut = [o for o in low if PIPED.search(str(_of(o, "name")))]  # a drain or an outlet pipe with a gate
    rows = [_row(o) for o in outlets if o not in shut]
    for row in rows:
        if any(row == _row(o) for o in low):
            c, flow, sill = float(row.get("coefficient") or 3.0), lets_out(row, top, top), float(row["crest_elev_ft"])
            flow = float(f"{min(flow, c * (long or math.inf) * (top - pool) ** 1.5):.4g}")  # a weir longer than the dam has no place in the model of the river
            row.update(crest_elev_ft=round(pool, 2), coefficient=c, length_ft=weir_length(flow, c, top - pool), flow_at_top_cfs=flow, source=f"gates with their sill at {sill:g} ft, which hold the normal pool")
    one, names = len(low) == 1, in_a_row([f"{_of(o, 'name') or 'the spillway'} ({float(_of(o, 'crest_elev_ft')):,.1f} ft)" for o in low])
    basis = [f"{'a weir' if len(low) - len(shut) == 1 else 'weirs'} at the normal pool, with as much flow at the top of the dam as the gates let out when they are wide open, or as a weir as long as the dam does where that is less"] if len(low) > len(shut) else []
    basis += [f"without {in_a_row([str(_of(o, 'name')) for o in shut])}, because nobody should count on the gate of a pipe being open when a flood comes"] if shut else []
    return Doubt("dam.outlets", rows or None, f"The crest of {names} lies below the normal pool ({pool:,.1f} ft), so it is the sill of gates that hold the lake. OpenEAP's models have no gates: with "
                 f"{'that crest' if one else 'those crests'} the lake runs out before the flood comes, and the flood comes out too low.", ", and ".join(basis), "intake.spillway_gates")


def pipe_cfs(wide_ft: float, height_ft: float) -> float:
    """What a concrete pipe through a dam of this height lets out when it runs full with the water at the top: the friction of a pipe as long as the dam is thick there (6 times its height), its inlet and its bend."""
    lost = 2.0 + 185.0 * 0.013**2 / wide_ft ** (4 / 3) * 6.0 * height_ft
    return math.pi / 4 * wide_ft**2 * math.sqrt(64.4 * height_ft / lost)


def _pipe(full: float, top: float, outlets) -> Optional[Doubt]:
    """A pipe that is entered by the length of its inlet."""
    flows = [lets_out(o, top, top) for o in outlets]
    i = next((i for i, o in enumerate(outlets) if PIPED.search(str(_of(o, "name"))) and not gated(o) and not _of(o, "flow_at_top_cfs") and flows[i] > SMALL * sum(flows)), None)
    if i is None:
        return None
    o, others = outlets[i], [_row(x) for k, x in enumerate(outlets) if k != i]
    return Doubt("dam.outlets", others or None, f"By its name, {_of(o, 'name')} may be a pipe. As an open weir {figures(float(_of(o, 'length_ft') or 0.0))} ft long it lets out {figures(flows[i])} cfs with the water at the top of the dam. "
                 f"A pipe that runs full lets out far less, one of 3 ft about {figures(pipe_cfs(3.0, full), 2)} cfs at this dam, and the flood then stands higher. If it is a pipe, type in its flow at the top of the dam in "
                 "place of the length. If it is an open weir, keep it.", "without the pipe. That is on the safe side, because a pipe lets out little and can clog", "intake.spillway_pipe")


def too_low(bed: float, full: float, deep: float, normal: float, top: float, acres: float) -> Optional[Doubt]:
    """A pool that stands lower than the water on record for it can."""
    if not (normal > 0 and 0 < deep < full):
        return None
    if acres > 0 and normal / acres > deep:
        says = (f"The {normal:,.0f} acre-feet on record for normal pool would stand {normal / acres:.0f} ft deep on average over the lake's {figures(acres, 4)} acres. "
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
    return Doubt("dam.normal_pool_elev_ft", round(bed + level, 1), says,
                 f"worked out from the volumes on record, with storage growing with the third power of the depth ({level:.1f} ft above the streambed)", "intake.pool_and_volumes")


def _top(full: float, deep: float, normal: float, top: float, acres: float) -> Optional[Doubt]:
    """More water between the normal pool and the top of the dam than the lake has room for."""
    held = normal * (full / deep) ** exponent(deep, normal, acres) if normal > 0 and 0 < deep < full else math.nan
    if power(deep, full, normal, top) > MOST and top > 1.1 * held:
        lake = f", and the record gives it {figures(acres, 4)}" if acres > 0 else ""
        return Doubt("dam.max_storage_acft", float(f"{held:.3g}"), f"By the record {top - normal:,.0f} of the {top:,.0f} acre-feet stand in the last {full - deep:.1f} ft below the top of the dam. For that the lake would have to "
                     f"cover {(top - normal) / (full - deep):,.0f} acres{lake}. Either that volume belongs to a higher level, or the normal pool stands lower.",
                     f"worked out from the {normal:,.0f} acre-feet at normal pool and " + (f"the lake's {figures(acres, 4)} acres, which widen with the level" if acres > 0 else "the third power of the depth, with which most reservoirs grow"),
                     "intake.top_volume")
    return _one_number(full, deep, normal, top, acres)


def _one_number(full: float, deep: float, normal: float, top: float, acres: float) -> Optional[Doubt]:
    """One number on record for the volume at normal pool and at the top of the dam."""
    if not (normal > 0 and 0 < top <= SAME * normal and acres > 0 and 1 < full - deep < full):
        return None
    held = normal * (full / deep) ** exponent(deep, normal, acres)
    if held < 1.05 * top:
        return None
    return Doubt("dam.max_storage_acft", float(f"{held:.3g}"), f"The record gives {normal:,.0f} acre-feet for normal pool and {top:,.0f} for the top of the dam, although there are {full - deep:.0f} ft between the two. One of them is the other one's number. "
                 "A flood that overtops the dam finds more water in the reservoir than that.", f"worked out from the {normal:,.0f} acre-feet at normal pool and the lake's {figures(acres, 4)} acres, which widen with the level",
                 "intake.same_volumes")


def exponent(deep: float, normal: float, acres: float) -> float:
    """b in storage = a depth^b, from the lake's area at normal pool (area = b storage / depth), kept within what real reservoirs have."""
    return min(max(acres * deep / normal, 1.5), 4.0) if acres > 0 and normal > 0 else USUAL
