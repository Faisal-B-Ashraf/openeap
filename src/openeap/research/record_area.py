"""The drainage area on record, held against the national stream map before anything else is looked up with it.

The storm over the watershed hangs on this one number, and so does the choice between the streams near the dam's point. Two things go wrong with it.

Acres in a column of square miles. The National Inventory of Dams gives square miles, but for most dams of Missouri (about 3,750 of 4,900) and Georgia (2,070 of 2,490) it holds the acres of the state's own list. Missouri's
calls the column "Drainage Area (acres)". The storm's flood is then hundreds of times too large, and nothing looks broken but the numbers. Two things give such a record away: the reservoir could hold only some thousandths of an
inch of the runoff from so much land, and no stream near the dam drains that much. How much it really is, the lidar tells. In other states a few records are in acres, too, but there a low dam on a large river is the more
common reason: the Hudson carries 7,982 square miles by the map where a record says 5,092. So the stream at the dam's point has to fit the acres better there.

A point beside the stream. The inventory's point can lie on the land of a small side stream: where that one comes into the lake right beside the dam, or because the dam is long and the river that it holds back passes half a mile
away. The stream service then answers with the side stream. The dam's own is the one near by that has about the area on record.
"""

from __future__ import annotations

import math
from typing import Any, Optional

from .. import states
from . import own_stream as OS
from . import place as PL
from . import sources as S

ACRES, STREAM = "dam.area_in_acres", "dam.mapped_stream"
FURTHER = "dam.stream_further_off"
PATH = "dam.drainage_area_sqmi"
ACRES_PER_SQMI = 640.0
HOLDS_IN = 0.5  # a reservoir that holds less runoff than this, in inches, stands on a river, or its watershed is on record in acres
ODD_IN = 0.1  # where nobody has looked at the streams yet, such a reservoir is asked about. Outside Missouri and Georgia one earth dam in 50 holds so little, and half of those do stand on a river
FITS = 1.5  # a mapped stream has the area on record up to this ratio
BY_THE_ACRE = ("MO", "GA")  # whose lists the inventory has taken over in acres
LAKE, LAKE_ELSEWHERE = 0.8, 2.0  # the acres have to be at least so many times the lake's own, there and in the other states
RIVER_SQMI, RIVER_FT = 1000.0, 3.0 * 5280.0  # a river so large comes by chance into few circles of this radius, and the point of an old record can lie a mile or two beside its dam
NEAR_FT, MOST_FT, LENGTHS = 1500.0, 12_000.0, 1.5  # the streams so near to the dam's point count, for a long dam so many times its length, and so far at most
BORNE_OUT = 2.0  # the watershed that the search measures bears the acres out up to this ratio
ALONG_IT_FT = 300.0  # the map's line of a small stream lies so near to the lowest ground in the lidar
FAR_APART = 1.5  # times: so far apart, the project's drainage area and the measured one cannot both be the dam's


def in_sqmi(acres: float) -> float:
    return round(acres / ACRES_PER_SQMI, 4)


def number(sqmi: float) -> str:
    """An area with three digits, and a large one to the square mile."""
    return f"{sqmi:,.0f}" if sqmi >= 100 else f"{sqmi:.3g}"


def area(sqmi: float) -> str:
    return f"{number(sqmi)} square mile{'' if number(sqmi) == '1' else 's'}"


def far_ft(length_ft: Optional[float]) -> float:
    """How far from the inventory's point a dam of this length may stand."""
    return min(max(NEAR_FT, LENGTHS * float(length_ft or 0.0)), MOST_FT)


def near(http, lon: float, lat: float, length_ft: Optional[float], far: Optional[float] = None) -> list[dict[str, Any]]:
    """The streams of the national map near a dam's point, the nearest first, and the one whose land holds the point (at), however far away it runs. A side channel holds the whole river's area, so it doesn't count. far: so
    many feet from the point instead of what the dam's length gives. to: the place on the stream that is nearest to the point."""
    from shapely.geometry import LineString, Point
    from shapely.ops import nearest_points

    from . import tributaries as TR

    far, at, here = far or far_ft(length_ft), S.nldi_comid(http, lon, lat)["comid"], Point(0, 0)
    kx, ky = 111_320 * math.cos(math.radians(lat)) / PL.FT, 111_320 / PL.FT
    found = TR.nhd_flowlines(http, box=(lon - far / kx, lat - far / ky, lon + far / kx, lat + far / ky))
    if all(int(TR._props(f)["comid"]) != at for f in found):
        found += TR.nhd_flowlines(http, f"comid IN ({at})")
    rows = []
    for f in found:
        p = TR._props(f)
        sqmi, lines = float(p.get("totdasqkm") or 0.0) * TR.SQKM_TO_SQMI, [ln for ln in TR._lines(f) if len(ln) > 1]
        if sqmi <= 0 or not lines:
            continue
        to = min((nearest_points(LineString([((x - lon) * kx, (y - lat) * ky) for x, y in ln]), here)[0] for ln in lines), key=here.distance)
        off, holds = here.distance(to), int(p["comid"]) == at
        if holds or off <= far and int(p.get("divergence") or 0) != 2:
            rows.append({"comid": int(p["comid"]), "name": TR.name_of(p), "sqmi": round(sqmi, 2), "off_ft": round(off), "at": holds, "to": [round(lon + to.x / kx, 5), round(lat + to.y / ky, 5)]})
    return sorted(rows, key=lambda q: q["off_ft"])


def holds_in(dam, sqmi: float) -> Optional[float]:
    """The runoff from a watershed of this size that the full reservoir holds, in inches."""
    acft = getattr(dam, "max_storage_acft", None)
    return 12.0 * float(acft) / (sqmi * ACRES_PER_SQMI) if acft and sqmi > 0 else None


def may_be_acres(dam, record: float, holds: float = HOLDS_IN) -> bool:
    """Whether a record can be the watershed in acres: as square miles it is too much for such a reservoir, and as acres not too little for the lake itself."""
    depth, tall, lake = holds_in(dam, record), float(getattr(dam, "height_ft", None) or 0.0), float(getattr(dam, "surface_area_acres", None) or 0.0)
    return depth is not None and depth < holds and record >= (LAKE if by_the_acre(dam) else LAKE_ELSEWHERE) * max(lake, float(dam.max_storage_acft) / tall if tall else 0.0)


def by_the_acre(dam) -> bool:
    """Whether most records of the dam's state are in acres."""
    return states.code(getattr(dam, "state", None)) in BY_THE_ACRE


def in_acres(rows: list[dict], dam, record: float) -> bool:
    """Whether the record must be in acres, or the dam's point is wrong: it may be, and no mapped stream near the dam has so many square miles. Outside the two states with acres, the stream at the point has to fit them better."""
    if not may_be_acres(dam, record) or any(OS.apart(q["sqmi"], record) <= math.log(FITS) for q in rows):
        return False
    at = next((q for q in rows if q["at"]), None)
    return by_the_acre(dam) or at is None or OS.apart(at["sqmi"], in_sqmi(record)) < OS.apart(at["sqmi"], record)


def large_river(http, lon: float, lat: float, dam, record: float) -> Optional[dict[str, Any]]:
    """A large river with the area on record a mile or two from the dam's point, which then lies beside the dam. None in the two states with acres, and for smaller areas: such a stream is there by chance too often."""
    return None if record < RIVER_SQMI or by_the_acre(dam) else further(http, lon, lat, record)


def further(http, lon: float, lat: float, record: float) -> Optional[dict[str, Any]]:
    """The next mapped stream within three miles that has the area on record. The points of old records can lie so far beside their dams."""
    return next((q for q in near(http, lon, lat, None, RIVER_FT) if not q["at"] and OS.apart(q["sqmi"], record) <= math.log(OS.LIKE)), None)


def passes(v: Optional[dict[str, Any]]) -> str:
    """What to say about that stream where the research could not follow it, as a sentence with a blank before it. v: the fact."""
    return "" if not v else (f" On the national map {v['name'] or 'a stream without a name'} has about the area on record ({number(v['sqmi'])} sq mi), and passes {v['off_ft']:,} ft from the point, "
                             f"nearest to it at {v['to'][1]:.5f}, {v['to'][0]:.5f}.")


def other_stream(rows: list[dict], record: float) -> Optional[dict[str, Any]]:
    """The mapped stream near the dam's point that has the area on record, where the one whose land holds the point has not. Distance and area count as much as in own_stream.likely: a stream a mile off is none for a small difference."""
    at = next((q for q in rows if q["at"]), None)
    if at is None or OS.apart(at["sqmi"], record) <= math.log(FITS):
        return None
    odd = lambda q: 0.25 * q["off_ft"] / 1000.0 + 0.5 * max(OS.apart(q["sqmi"], record) - math.log(OS.LIKE), 0.0)  # noqa: E731
    best = min(rows, key=odd)
    return None if best["at"] or OS.apart(best["sqmi"], record) > math.log(OS.LIKE) else best


def carries(dr, to, lon: float, lat: float, record: float, way: list) -> bool:
    """Whether the lidar has the area on record on this mapped stream as well: of its streams near the dam's point the one that fits best runs along it, or none fits. A stream in the next valley can have such an area by chance."""
    from shapely.geometry import LineString, Point

    from .overland import _plane

    foot = OS.by_area(dr, _plane(to, [(lon, lat)])[0], record)
    return foot < 0 or LineString(_plane(to, way)).distance(Point(dr.xy([foot])[0])) <= ALONG_IT_FT


def reading(rows: list[dict], dam, record: float) -> dict[str, Any]:
    """The fact dam.area_in_acres. rows: the streams near the dam."""
    largest = max(rows, key=lambda q: q["sqmi"], default=None)
    return {"record": record, "sqmi": in_sqmi(record), "holds_in": holds_in(dam, record), "largest": largest and {k: largest[k] for k in ("name", "sqmi", "off_ft")}, "measured_sqmi": None, "by": None, "fits": False}


def measured(v: dict[str, Any], sqmi: float, by: str, there: bool) -> None:
    """Note what the search measured. by: "the lidar" or "the national map", there: whether the dam stands on that stream for certain."""
    v.update(measured_sqmi=round(sqmi, 3), by=by, fits=bool(there and OS.apart(sqmi, v["sqmi"]) <= math.log(BORNE_OUT)))


def still(v: Optional[dict[str, Any]], sqmi: Optional[float]) -> bool:
    """Whether the project still has the number of acres where square miles belong."""
    return bool(v and sqmi and abs(sqmi / v["record"] - 1.0) < 1e-3)


def said(v: dict[str, Any]) -> str:
    """Why a record is read as acres, and what the search measured."""
    many, few = f"{v['record']:,.10g}", area(v["sqmi"])
    big = v.get("largest")
    why = [f"the full reservoir would hold only {v['holds_in']:.2g} inches of the runoff from {many} square miles"] if v.get("holds_in") else []
    if big and OS.apart(big["sqmi"], v["record"]) > math.log(FITS):
        why.append(f"the largest stream that the national map has near the dam drains {number(big['sqmi'])}")
    elif big:  # it happens to have so many
        why.append(f"the lidar does not show the dam on {big['name'] or 'the mapped stream near by'}, to which {number(big['sqmi'])} square miles drain, but on a small stream beside it")
    text = f"The dam's record gives {many} square miles as the area that drains to it. OpenEAP reads that as {many} acres, which are {few}, because {' and '.join(why)}. "
    if v["fits"]:
        text += f"{area(v['measured_sqmi'])} drain to the dam by {v['by']}, which bears that out. "
    else:
        if got := v["measured_sqmi"]:
            text += (f"About as much drains to a stream near the dam's point by {v['by']} ({area(got)}), but OpenEAP cannot tell for certain whether the dam stands on it. " if OS.apart(got, v["sqmi"]) <= math.log(BORNE_OUT) else
                     f"What OpenEAP measured there does not bear it out: {area(got)} by {v['by']}. ")
        text += "The dam's point can be wrong instead, so look at it on the satellite map. "
    return text + "In the national inventory most records of Missouri and Georgia have acres in this column, and some of other states."
