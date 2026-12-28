"""Where the dam stands: its line in the lidar (find_dam.py), kept as the fact `dam.line` for the rest of the research and for the HEC-RAS model.

The point that the National Inventory of Dams gives is often not on the dam. Of 195 dams in 25 states that the lidar shows clearly, one in three has its point more than 150 ft from the
crest, one in five more than 300 ft, and 12 more than 1,000 ft. Everything measured there is then wrong while nothing looks broken.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from . import find_dam
from . import sources as S

FACT = "dam.line"
URL = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer"
OFF_FT = 150.0  # a point nearer to the crest than this is taken as the dam's
SAME_FT = 100.0  # two places closer than this are the same
# A line that is not clear by itself (find_dam.SURE) is still the dam's when it passes through the dam's point, or when the crest found there by a profile across the valley, which knows nothing of the line, stands
# at the same level: so much of its crest, of the drop below it and of the water above it is enough then. At 283 dams 62 lines are not clear, 16 of them pass through the point, and 10 more have that crest
# within 2 ft (or 4% of the dam's height). Beyond 500 ft the two of these that have it lie at another place
AT_THE_POINT, SAME_CREST = (0.5, 0.4, 0.6), (0.4, 0.2, 0.6)
SAME_WITHIN_FT = 500.0
SHARES = ("crest_share", "drop_share", "pool_share")
CELL_FT = 12.0
MOST_PX = 1600
FT = 0.3048
GUESSES_FT = (500.0, 200.0, 1200.0)  # a dam whose length nobody knows is looked for with these, one after the other until it shows clearly. Of 288 dams 243 do, against 222 with the length on record
# So a dam that a line of the length on record does not show clearly is looked for with these, too: its crest bends, a road runs over it, or the record counts something else. That finds 43 of 92 such dams. The dam is the
# one on record when it stands where that line fits best, at the same level or above the same lake, or when its crest is about as long
AS_LONG, ALIKE = 2.0, 0.15  # within so many times; and a guess this close to the length on record would show nothing new
POND = 0.04  # of the lake and the volume on record. At 239 dams that the lidar shows clearly no lake had less than 0.05 of the one on record, and at the one wrong dam that such a line found it was 0.008
SAME_LAKE_FT = 0.3
# The height on record often counts from the foundation. A dam in Kansas has 68 ft there, and the ground right below it lies 32 ft under its crest. Then so much of the height finds the dam, 10 more of the 92. It is the one
# on record when its lake is as large as the one there, within so many times
LOWER, AS_WIDE = 0.6, 2.0
ROOM_FT = 1.5  # where the lake stands nearer to the crest than this, the crest itself hardly shows
AS_CLOSE_FT = 10.0  # the crest is kept with as few points as can follow it this closely
BENDS_FT = 100.0  # a crest that gets farther than this from a straight line is worth a word
AROUND_THE_ENDS_FT = (2000.0, 5000.0, 12_000.0)  # the ground that the walk to the dam's ends goes over: as far as this from its middle, and further for a long dam


def look(http, lon: float, lat: float, length_ft: float, height_ft: float, state: Optional[str] = None, way: Optional[list] = None, near_ft: float = find_dam.NEAR_FT) -> Optional[dict]:
    """The dam near a point, as the lidar shows it; None when there is nothing like a dam. All places are [lon, lat], left and right looking downstream. way: the stream to search, instead of the mapped one, and near_ft:
    how far from the point it may run."""
    from pyproj import Transformer
    from shapely.affinity import translate
    from shapely.geometry import LineString, Point

    from ..hec import ground as G

    way = way or stream(http, lon, lat)
    if len(way) < 2:
        return None
    epsg, _ = G.projection(lon, lat, state)
    to = Transformer.from_crs(4326, epsg, always_xy=True)
    o = np.array(to.transform(lon, lat))
    xy = np.column_stack(to.transform(*np.array(way, float).T)) - o
    near = LineString(xy).intersection(Point(0, 0).buffer(find_dam.AROUND_FT + near_ft))
    if near.is_empty:
        return None
    area = near.buffer(length_ft + 1.3 * (12.0 + 2.6 * height_ft) + 250.0)  # beside the stream, as far as the search looks
    x0, y0, x1, y1 = area.bounds
    gr = G.fetch(translate(area, *o), epsg, max(CELL_FT, max(x1 - x0, y1 - y0) / MOST_PX), http)
    f = find_dam.find(lambda p: gr.between(p + o), xy, length_ft, height_ft, near_ft=near_ft)
    if f is None:
        return None
    return {**told(f, length_ft, o, to, lon, lat), "point": [round(lon, 6), round(lat, 6)], "others": [told(q, length_ft, o, to, lon, lat) for q in f.others[:3]]}


def length(http, v: dict, height_ft: float, state: Optional[str] = None) -> Optional[dict]:
    """How long the dam is by its crest in the lidar. v: the dam as `look` gives it. `length_clear`: the crest shows, and so do both of its ends. `whole`: the line of v made as long as the dam. `path`: the crest itself from
    its left end to its right one, [lon, lat], however it bends. Without a point where it is not clear."""
    from pyproj import Transformer
    from shapely.geometry import LineString, Point

    from ..hec import ground as G

    lon, lat = v["middle"]
    epsg, _ = G.projection(lon, lat, state)
    to = Transformer.from_crs(4326, epsg, always_xy=True)
    o, left, right = (np.array(to.transform(*v[k])) for k in ("middle", "left", "right"))
    x, y = (left - right) / np.hypot(*(left - right))
    f = find_dam.Found(0.0, 0.0, (float(y), float(-x)), v["crest_ft"], 0.0, *(v[k] for k in SHARES), v["drop_ft"], v["water_ft"], height_ft, 0.0)
    for far in AROUND_THE_ENDS_FT:
        gr = G.fetch(Point(*o).buffer(far), epsg, max(CELL_FT, 2 * far / MOST_PX), http)
        got = find_dam.walk(lambda p: gr.between(p + o), f)
        if max(got.left_ft, got.right_ft) + find_dam.GOES_ON_FT["low"] + 4.0 * height_ft + 50.0 <= far:
            break
    else:
        return None  # no dam goes on for so long: a road or a ridge
    if not got.length_ft > 0:
        return None
    room = math.inf if v["water_ft"] is None else got.level_ft - v["water_ft"]
    at = lambda s: [round(float(q), 6) for q in to.transform(*(o + s * np.array([x, y])), direction="INVERSE")]  # noqa: E731
    clear = bool(v["clear"] and room >= ROOM_FT and "unknown" not in got.why)
    path = np.array(LineString(got.path).simplify(AS_CLOSE_FT).coords) + o if clear and len(got.path) > 1 else np.zeros((0, 2))
    return {"length_ft": float(round(got.length_ft, -1)), "length_clear": clear, "ends": list(got.why),
            "whole": {"middle": at((got.left_ft - got.right_ft) / 2), "left": at(got.left_ft), "right": at(-got.right_ft)},
            "path": [[round(float(q), 6) for q in p] for p in np.column_stack(to.transform(*path.T, direction="INVERSE"))]}


def as_it_runs(http, v: dict, length_ft: Optional[float], height_ft: float, state: Optional[str] = None) -> dict:
    """The dam v with the course of its crest (`path`) and its middle on that. `beside_ft`: how far the crest gets from the straight line, which leaves it where the dam bends: at 45 of 272 dams by more than 15% of the
    length. Where the crest or an end of it doesn't show, or where it is not about as long as on record (length_ft), the straight line has to do. And a crest that goes on for longer than that, over a
    spillway or along the hillside, ends where the dam does."""
    from shapely.geometry import LineString, Point
    from shapely.ops import substring

    path = v.get("path") or []
    if not path or off_line_ft(v, *v["middle"]) > OFF_FT:
        own = length(http, v, height_ft, state) if v["clear"] else None
        path = own["path"] if own and (not length_ft or 1 / AS_LONG <= own["length_ft"] / length_ft <= AS_LONG) else []
    out = {k: q for k, q in v.items() if k != "path"}
    if not path:
        return out
    flat, back = _flat(*v["middle"])
    line, straight = LineString(flat(path)), flat([v["left"], v["right"]])
    middle = line.project(Point(0.0, 0.0))
    if length_ft and line.length > length_ft:
        beyond = line.length - middle  # to the right end. A side that is shorter than half of the dam leaves the rest to the other one
        line = substring(line, middle - min(middle, max(length_ft / 2, length_ft - beyond)), middle + min(beyond, max(length_ft / 2, length_ft - middle)))
    s, up, long = beside(straight, *np.array(line.coords).T)
    on = np.abs(s) <= long / 2
    return {**out, "path": [back(p) for p in line.coords], "middle": back(line.interpolate(line.project(Point(0.0, 0.0))).coords[0]), "beside_ft": round(float(np.abs(up[on]).max())) if on.any() else 0}


def crest(v: dict) -> list:
    """The dam's crest from its left end to its right one, [lon, lat]: as it runs, or the straight line where nobody knows better."""
    return v.get("path") or [v["left"], v["right"]]


def beside(line: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Where these places lie by a crest, which can bend: feet along it to the left of its middle, and feet above it (below it: less than 0). And the length of the crest. line: from its left end to its
    right one, in feet on the map. Beyond the ends its first and its last piece go on straight."""
    line = np.asarray(line, float)
    long = np.hypot(*np.diff(line, axis=0).T)
    begins, whole = np.concatenate([[0.0], np.cumsum(long)]), float(long.sum())
    s = up = near = square = None
    for k, (a, b) in enumerate(zip(line[:-1], line[1:])):
        (ex, ey), dx, dy = (b - a) / long[k], x - a[0], y - a[1]
        at, above = dx * ex + dy * ey, dx * ey - dy * ex
        past = np.where(at < 0, at if k > 0 else 0.0, np.where(at > long[k], at - long[k] if k < len(long) - 1 else 0.0, 0.0))  # beyond this piece, beside the next one
        far = np.hypot(past, above)
        here = whole / 2 - begins[k] - at + past, np.where(past == 0, above, np.copysign(far, above)), far, np.abs(above)
        if s is None:
            s, up, near, square = here
            continue
        nearer = (far < near - 1e-6) | (far < near + 1e-6) & (here[3] > square)  # at a corner the piece that sees the place more from the side
        s, up, near, square = (np.where(nearer, new, old) for new, old in zip(here, (s, up, near, square)))
    return s, up, whole


def _flat(lon: float, lat: float):
    """Two functions: places [lon, lat] as feet east and north of this one, and back."""
    k = np.array([111_320 * math.cos(math.radians(lat)), 111_320]) / FT
    return lambda pts: (np.array(pts, float) - (lon, lat)) * k, lambda p: [round(float(q), 6) for q in np.array(p) / k + (lon, lat)]


def told(f: find_dam.Found, length_ft: float, o: np.ndarray, to, lon: float, lat: float) -> dict:
    """A dam that find_dam has found, in longitude and latitude. o: the point that it was looked for around, in the feet that `to` turns them into."""
    ll = lambda p: [round(float(v), 6) for v in to.transform(*(p + o), direction="INVERSE")]  # noqa: E731
    left = np.array([-f.down[1], f.down[0]])
    middle, half = np.array([f.x, f.y]) + f.middle_ft * left, length_ft / 2 * left
    out = {"middle": ll(middle), "left": ll(middle + half), "right": ll(middle - half), "stream": ll(np.array([f.x, f.y])), "crest_ft": round(f.crest_ft, 1),
           "water_ft": None if f.water_ft is None else round(f.water_ft, 1), "drop_ft": round(f.drop_ft, 1), "crest_share": round(f.crest_share, 2), "drop_share": round(f.drop_share, 2),
           "pool_share": round(f.pool_share, 2), "clear": bool(f.clear), "sure": bool(f.sure)}
    return {**out, "off_ft": round(off_line_ft(out, lon, lat))}


def stream(http, lon: float, lat: float, km: float = 8.0, comid: Optional[int] = None) -> list[tuple[float, float]]:
    """The mapped stream through a place (or this one, by its number), from well above it to well below it, in downstream order. One reach of the map can be longer than 3 km by itself, with the place at its end."""
    c = comid or S.nldi_comid(http, lon, lat)["comid"]
    own = lambda f: str(f["properties"].get("nhdplus_comid")) == str(c)  # noqa: E731
    line = S.flowline_coords(sorted(S.nldi_navigate(http, c, "DM", "flowlines", km), key=lambda f: 0 if own(f) else 1))
    if not line:
        return []
    above = [[tuple(p[:2]) for p in part] for f in S.nldi_navigate(http, c, "UM", "flowlines", km) if not own(f)
             for part in ([f["geometry"]["coordinates"]] if f["geometry"]["type"] == "LineString" else f["geometry"]["coordinates"])]
    while above:  # each piece ends where the one below it begins
        j = min(range(len(above)), key=lambda k: math.dist(above[k][-1], line[0]))
        if math.dist(above[j][-1], line[0]) > 0.002:  # about 200 m: not connected
            break
        line = above.pop(j) + line[1:]
    return line


# ------------------------------------------------------------------ reading the fact

def known(ev) -> Optional[dict]:
    """The line that the research keeps."""
    v = ev.first(FACT) if ev is not None else None
    return v if isinstance(v, dict) and v.get("middle") else None


def line_at(ev, lon: float, lat: float) -> Optional[dict]:
    """The line of the dam at this point: only one that the lidar shows clearly, and only when the point lies on it."""
    v = known(ev)
    return v if v is not None and v.get("clear") and off_line_ft(v, lon, lat) <= OFF_FT else None


def same_crest(v: Optional[dict], crest_ft: Optional[float], height_ft: float) -> bool:
    """Does the crest found by a profile across the valley stand at the level of this line?"""
    return v is not None and crest_ft is not None and abs(v["crest_ft"] - crest_ft) <= max(2.0, 0.04 * height_ft)


def same_dam(was: Optional[dict], v: dict, height_ft: float) -> bool:
    """Whether two lines stand on the same dam: at one place, and at the same level or above the same lake. Over its spillway a line of 500 ft finds a dam lower than one along all of its crest."""
    if was is None or min(off_line_ft(was, *v["middle"]), off_line_ft(v, *was["middle"])) > OFF_FT:
        return False
    return same_crest(was, v["crest_ft"], height_ft) or None not in (was["water_ft"], v["water_ft"]) and abs(was["water_ft"] - v["water_ft"]) <= SAME_LAKE_FT


def on_record(v: dict, was: Optional[dict], length_ft: float, height_ft: float, own: Optional[dict]) -> bool:
    """Whether a dam that only a line of another length shows clearly is the one on record. was: the best line of the length on record, own: how long this dam is, from `length`."""
    return same_dam(was, v, height_ft) or own is not None and own["length_clear"] and 1 / AS_LONG <= own["length_ft"] / length_ft <= AS_LONG


def kept(v: dict, was: Optional[dict], length_ft: float, height_ft: float, by_ft: float, own: Optional[dict], lon: float, lat: float) -> dict:
    """The line to go on with, of a dam that a line of another length or a lower height has shown (v, by_ft long). When the best line of the length on record (was) lies along most of the same crest it is that one, and else v,
    made as long as the dam."""
    if same_dam(was, v, height_ft) and min(was["crest_share"], was["pool_share"]) >= find_dam.SURE:
        out = {**was, "clear": True, "sure": True}
    else:
        out = {**v, **({**own["whole"], "path": own["path"]} if own and own["length_clear"] else {}), **({"by_ft": by_ft} if by_ft != length_ft else {})}
    return {**out, "shown_by_ft": by_ft, "off_ft": round(off_line_ft(out, lon, lat))}


def ours(v: dict, lon: float, lat: float, height_ft: float, crest_ft: Optional[float] = None) -> bool:
    """Is this line the dam's own, although it is not clear by itself? crest_ft: the crest that a profile across the valley at the dam's point shows."""
    off = off_line_ft(v, lon, lat)
    enough = lambda least: all(v[k] >= x for k, x in zip(SHARES, least))  # noqa: E731
    return 0.45 <= v["drop_ft"] / height_ft <= 1.6 and (off <= OFF_FT and enough(AT_THE_POINT) or off <= SAME_WITHIN_FT and enough(SAME_CREST) and same_crest(v, crest_ft, height_ft))


def dam_at(ev, lon: float, lat: float, height_ft: float, crest_ft: Optional[float] = None) -> Optional[dict]:
    """The line of the dam at this point for its levels and for the water behind it: a clear one, or one that is the dam's own for another reason. For the place and the direction of the dam take `line_at`."""
    v = known(ev)
    return line_at(ev, lon, lat) or (v if v is not None and height_ft and "crest_share" in v and ours(v, lon, lat, height_ft, crest_ft) else None)


def toward(a, b) -> str:
    """The direction from one [lon, lat] to another in a word."""
    d = math.degrees(math.atan2((b[0] - a[0]) * math.cos(math.radians(a[1])), b[1] - a[1])) % 360
    return ("north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest")[int((d + 22.5) // 45) % 8]


def far_ft(a, b) -> float:
    """Feet between two [lon, lat]."""
    return math.hypot((a[0] - b[0]) * 111_320 * math.cos(math.radians(a[1])), (a[1] - b[1]) * 111_320) / FT


def off_line_ft(v: dict, lon: float, lat: float) -> float:
    """Feet from a point to the crest."""
    from shapely.geometry import LineString, Point

    return LineString(_flat(lon, lat)[0](crest(v))).distance(Point(0.0, 0.0))


def under(v: dict, way: list) -> Optional[list[float]]:
    """The place where a stream passes under this crest, [lon, lat]; None where it doesn't."""
    from shapely.geometry import LineString

    flat, back = _flat(*v["middle"])
    hit = LineString(flat(crest(v))).intersection(LineString(flat(way)))
    return None if hit.is_empty else back(hit.representative_point().coords[0])


def down(v: dict) -> tuple[float, float]:
    """Unit vector (east, north) square to the crest, downstream."""
    x, y = (v["left"][0] - v["right"][0]) * math.cos(math.radians(v["middle"][1])), v["left"][1] - v["right"][1]
    n = math.hypot(x, y) or 1.0
    return y / n, -x / n
