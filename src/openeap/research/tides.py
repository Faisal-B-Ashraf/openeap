"""How high the water stands where the river below the dam ends: the sea at high tide, from NOAA's tide stations, or one of the Great Lakes. And where a stream comes out into open tidal water far above the sea.

NOAA's Center for Operational Oceanographic Products and Services lists the stations that have tidal datums, and gives each datum in feet above the station's own zero:
  https://api.tidesandcurrents.noaa.gov/mdapi/prod/
Mean higher high water (MHHW) is the average of the higher of each day's two high tides. Where the station is tied to NAVD88, the difference of the two numbers is that level on the datum of the lidar.

The Great Lakes have no tide to speak of. For each of them the Corps of Engineers gives one low and one ordinary high level on the International Great Lakes Datum of 1985. That is the leveling of NAVD88
in other units of height (National Geodetic Survey), and on these shores the two differ by at most a few tenths of a foot.

The tide comes up the Hudson, the Delaware, the Potomac and the James for many miles. On the stream map a creek that runs into one of them ends at the sea, 30 or 100 miles further down. The lidar shows where the creek itself
is over: there the ground beside it lies under high tide, flat and far to all sides.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np

from ..plain import Said
from . import downstream as DS
from . import sources as S

STATIONS = "https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations"
FAR_MI = 60.0  # a station farther away says little about this shore
TRIES = 8  # not every station is tied to NAVD88
FT_PER_M = 3.280839895
LAKES_URL = "https://www.lre.usace.army.mil/Missions/Great-Lakes-Information/Links/Ordinary-High-Water-Mark-and-Low-Water-Datum/"


@dataclass(frozen=True)
class Lake:
    name: str
    box: tuple[float, float, float, float]  # west, south, east and north of it
    low_ft: float  # low water datum
    high_ft: float  # ordinary high water mark


GREAT_LAKES = (  # with their shores in the United States. Lake St. Clair lies inside the box of Lake Erie, so it comes first
    Lake("Lake St. Clair", (-82.96, 42.33, -82.4, 42.72), 572.3, 576.3), Lake("Lake Superior", (-92.35, 46.35, -84.3, 48.3), 601.1, 603.1), Lake("Lake Michigan", (-88.1, 41.55, -84.73, 46.15), 577.5, 581.5),
    Lake("Lake Huron", (-84.75, 42.95, -82.3, 46.3), 577.5, 581.5), Lake("Lake Erie", (-83.6, 41.3, -78.75, 42.95), 569.2, 573.4), Lake("Lake Ontario", (-79.1, 43.1, -75.9, 44.4), 243.3, 247.3))
BEYOND_FT = 3.0  # their monthly levels on record have gone up to 2 ft beyond these marks
AROUND_FT = (150.0, 300.0)  # the mapped line can end on the beach or on a bluff

WIDE_FT = 800.0  # tidal water that reaches so far in every direction is open. Tidal creeks are narrower
ON_MI = 1.5  # and it goes on like that for so long, or to the end of the mapped river. A cove behind the causeway of a railroad does not
UP_MI = 3.0  # looked for from so far above the first piece of the river that the map calls tidal: the piece above that one can end in the middle of the open water
EVERY_MI = 0.25  # its width is measured at places so far apart
FAR_FT = 6400.0  # up to so far to each side
STEP_FT = 40.0  # the grid: fine enough for a causeway
STILL_FT, STILL_PX = 0.1, 9  # the lidar shows water as flat as this over so many of them. A marsh is not


def _day(text: Any) -> str:
    t = str(text or "")
    return f"{t[:4]}-{t[4:6]}-{t[6:8]}" if len(t) == 8 and t.isdigit() else ""


def _levels(d: dict) -> Optional[dict[str, Any]]:
    """What one station's datums say, in feet NAVD88, or None where it is not tied to NAVD88."""
    at = {str(x.get("name")): float(x["value"]) for x in d.get("datums") or [] if x.get("value") is not None}
    if not {"MHHW", "NAVD88"} <= set(at):
        return None
    ft = 1.0 if str(d.get("units") or "feet").lower().startswith(("f", "e")) else FT_PER_M
    over = lambda v: round((float(v) - at["NAVD88"]) * ft, 2)  # noqa: E731
    return {"high_tide_ft": over(at["MHHW"]), "low_tide_ft": over(at["MLLW"]) if "MLLW" in at else None, "highest_ft": over(d["max"]) if d.get("max") is not None else None,
            "highest_on": _day(d.get("maxdate")), "epoch": str(d.get("epoch") or "")}


def by_the_lakes(lon: float, lat: float) -> list[Lake]:
    """Those of the Great Lakes that can lie here."""
    return [k for k in GREAT_LAKES if k.box[0] <= lon <= k.box[2] and k.box[1] <= lat <= k.box[3]]


def great_lake(z: Callable[[list[tuple[float, float]]], list[Optional[float]]], lon: float, lat: float) -> Optional[tuple[Lake, float]]:
    """The one of the Great Lakes that a river runs into here, and the lowest level that the lidar (z) shows around the river's end, which is the lake's water or its shore. None where that is the level of none of
    them, as where a creek ends in a pond or sinks into the ground."""
    kx, ky = 111_320.0 * math.cos(math.radians(lat)) / 0.3048, 111_320.0 / 0.3048  # ft per degree
    seen = [v for v in z([(lon, lat)] + [(lon + r * math.cos(a) / kx, lat + r * math.sin(a) / ky) for r in AROUND_FT for a in (k * math.pi / 4 for k in range(8))]) if v is not None]
    low = min(seen, default=math.nan)
    return next(((k, low) for k in by_the_lakes(lon, lat) if k.low_ft - BEYOND_FT <= low <= k.high_ft + BEYOND_FT), None)


def open_water(http: S.Http, line: list[tuple[float, float]], dam_lon: float, dam_lat: float, end: dict, tide: dict, state: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Where the stream below the dam comes out into open tidal water, by the lidar along its mapped line: {river_mile, at: [lon, lat], widths: [[river mile, ft], ...]}. None where it does not within that line.
    end: what tributaries.river_end gives. tide: what high_tide gives. widths: how far the water reaches across the narrowest way, first at the place where the line is half of WIDE_FT off the shore, past a road or a
    railroad that runs along it, and then at every quarter mile."""
    from pyproj import Transformer
    from scipy.ndimage import binary_dilation, distance_transform_edt, label, maximum_filter, minimum_filter
    from shapely.geometry import box

    from ..hec import ground as G

    fr = DS.Frame(dam_lon, dam_lat)
    xy = fr.xy(line)
    sta = DS._stations(xy)
    dam = float(DS.project(fr.xy([(dam_lon, dam_lat)]), xy, sta)[0][0])
    s = np.arange(dam + max(end["tidal_from_mile"] - UP_MI, DS.FIRST_RM) * DS.FT_PER_MI, sta[-1], STEP_FT)
    if len(s) < WIDE_FT / STEP_FT:
        return None
    lonlat = fr.lonlat(np.column_stack((np.interp(s, sta, xy[:, 0]), np.interp(s, sta, xy[:, 1]))))
    epsg = G.projection(dam_lon, dam_lat, state)[0]
    way = np.column_stack(Transformer.from_crs(4326, epsg, always_xy=True).transform(*lonlat.T))
    gr = G.fetch(box(*(way.min(0) - FAR_FT - STEP_FT), *(way.max(0) + FAR_FT + STEP_FT)), epsg, STEP_FT, http)
    c, r = ((way[:, 0] - gr.x0) / STEP_FT).astype(int), ((gr.y1 - way[:, 1]) / STEP_FT).astype(int)

    high, low = tide["high_tide_ft"], tide.get("low_tide_ft")
    z = np.nan_to_num(gr.z, nan=-1000.0)  # many a lidar map ends at the shore
    still = (maximum_filter(z, STILL_PX) - minimum_filter(z, STILL_PX) <= STILL_FT) & (z <= high + 1.0)  # flown over at any hour of the tide
    water = z <= high - 0.25 * (high - low if low is not None else 3.0)  # halfway from the middle of the tide to its high: marshes stand above that
    water |= binary_dilation(still, np.ones((STILL_PX, STILL_PX))) & (z <= high + 1.0)
    if water.all():
        return None
    piece, _ = label(distance_transform_edt(water) * STEP_FT > WIDE_FT / 2, np.ones((3, 3)))
    on = piece[r, c]
    for k in dict.fromkeys(on[on > 0].tolist()):  # in the order in which the river comes to them
        there = np.flatnonzero(on == k)
        if s[there[-1]] - s[there[0]] < ON_MI * DS.FT_PER_MI and not (end["in_reach"] and s[there[-1]] > sta[-1] - WIDE_FT):
            continue
        joined = (water & (distance_transform_edt(piece != k) * STEP_FT <= WIDE_FT / 2 + STEP_FT))[r, c]
        before = np.flatnonzero(~joined[:there[0]])
        shore = int(before[-1]) + 1 if len(before) else 0
        at = np.arange(there[0], len(s), round(EVERY_MI * DS.FT_PER_MI / STEP_FT))
        mile = lambda i: round((float(s[i]) - dam) / DS.FT_PER_MI, 2)  # noqa: E731
        return {"river_mile": mile(shore), "at": [round(float(v), 6) for v in lonlat[there[0]]], "widths": [[mile(i), round(float(w), -1)] for i, w in zip(at, _across(water, r[at], c[at]))]}
    return None


def whose(got: dict, streams: list[dict]) -> str:
    """The name of the river that this open water belongs to, as the map writes it, or nothing where the stream itself widens. streams: the side streams. A stream runs into a larger river in the middle of it on the
    map, up to some miles past the shore, and other streams that are larger than it can come in on that way."""
    mile, wide = got["river_mile"], got["widths"][0][1]
    rivers = [t for t in streams if t.get("receiving_river") and t.get("river_mile") is not None]
    past = [t for t in rivers if mile - 0.3 <= t["river_mile"] <= mile + (6.0 if wide >= 6000.0 else 3.0)]
    near = [t for t in past if t["river_mile"] <= mile + max(3.0 * wide / DS.FT_PER_MI, 0.5)]
    t = (max(near, key=lambda t: t.get("drainage_area_sqmi") or 0.0) if near else min(past, key=lambda t: t["river_mile"]) if past
         else max((t for t in rivers if t["river_mile"] < mile), key=lambda t: t["river_mile"], default={}))
    return "" if t.get("name") in (None, "Unnamed tributary") else t["name"]


def _across(water: np.ndarray, r: np.ndarray, c: np.ndarray) -> np.ndarray:
    """How far the water around these places reaches across the narrowest way, in ft."""
    a, d = np.arange(8) * math.pi / 8, np.arange(1, int(FAR_FT / STEP_FT) + 1)

    def reach(sign: int) -> np.ndarray:
        wet = water[r[:, None, None] + np.round(sign * np.sin(a)[:, None] * d).astype(int), c[:, None, None] + np.round(sign * np.cos(a)[:, None] * d).astype(int)]
        return np.where(wet.all(axis=2), len(d), np.argmin(wet, axis=2))

    return ((reach(1) + reach(-1) + 1) * STEP_FT).min(axis=1)


def high_tide(http: S.Http, lon: float, lat: float) -> dict[str, Any]:
    """Mean higher high water at the nearest tide station that gives it in NAVD88."""
    def away(s: dict) -> float:
        return S.polyline_length_ft([(lon, lat), (float(s["lng"]), float(s["lat"]))]) / 5280.0

    rows = [s for s in http.get_json(f"{STATIONS}.json", {"type": "datums"}).get("stations") or [] if s.get("lat") is not None and s.get("lng") is not None and not s.get("greatlakes")]
    near = sorted(((away(s), s) for s in rows), key=lambda q: q[0])[:TRIES]
    for miles, s in near:
        if miles > FAR_MI:
            break
        got = _levels(http.get_json(f"{STATIONS}/{s['id']}/datums.json", {"units": "english"}))
        if got is not None:
            return {**got, "station": str(s["id"]), "name": str(s.get("name") or "").strip(), "miles": round(miles, 1), "url": f"https://tidesandcurrents.noaa.gov/datums.html?id={s['id']}"}
    raise Said(f"NOAA has no tide station within {FAR_MI:.0f} miles of the river's end that gives the tide in NAVD88")
