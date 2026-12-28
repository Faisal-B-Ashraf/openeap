"""Where a flood goes when the stream on the national map comes to its end on dry land.

In dry country many a mapped stream stops where it leaves the mountains and sinks into the ground, or at the edge of a city, where it goes into a storm drain. Of 23,000 dams on mapped streams that happens within ten miles
below one in 190, below one in 15 between the Wasatch and the Sierra Nevada, and mostly right above homes, as in Palm Springs, Reno and El Paso. A flood does not stop there.

OpenEAP goes on the way that water would: over the ground in the lidar always to the lowest place that it can reach. So the way runs downhill, and out of every hollow over the lowest place of its rim, until it comes to the
next mapped stream, and from there down that one. A lake or a hollow that takes in the whole flood is the end of the way. Storm drains, walls and underpasses are not in the lidar, so somebody has to look at the way.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from . import sources as S
from . import tides as TD
from . import tributaries as TR

FT_PER_MI = 5280.0
CELL_FT = 100.0
TIMES = 4  # the next stream can end on dry land, too
LEAST_MI = 0.25  # so near to the end of the reach it does not matter
MEETS_FT = 100.0  # the map draws a stream up to so far beside its bed
LOWER_FT = 1.0  # a stream leads on when its end lies at least so much lower than the water stands. One that ends in the same lake does not
STORM_FT = 2.0  # the water of a storm as large as any, over the whole watershed
RISE_FT = 1.0  # a lake takes in the flood when all of that raises it by no more
STILL_FT = 0.1  # the lidar shows a lake as flat as this
BANK_FT = 3.0  # a bank on the way worth telling
GAP_MI = 0.1
LAKE, HOLLOW = "a lake that takes in the whole flood", "low ground without a way out"
MADE = ("canal", "ditch", "aqueduct", "lateral", "flume", "tunnel", "pipeline", "penstock")  # a flood runs over these and not along them


@dataclass
class Way:
    line: list[tuple[float, float]]  # lon, lat: the mapped stream, the way over land, and the next stream
    comids: list[int]  # the pieces of the stream map on it
    last: list[int]  # those of its last stream. Empty where the way ends on land
    stretches: list[dict[str, Any]] = field(default_factory=list)  # from where to where it runs over land, in miles below the dam, and the stream that it comes to. upper: that one's line above the place, from its last confluence on
    holds: Optional[dict[str, Any]] = None  # the lake or the hollow that takes in the whole flood


@dataclass
class Downhill:
    cells: list[int]  # the way, by the number of each cell, row by row
    into: str  # stream, lake, hollow, or edge: where the ground that was looked at ends
    stream: int = 0  # its number
    level: float = math.nan  # how high the whole flood stands in the lake or the hollow
    size: int = 0  # and over how many cells


def water_acft(dam) -> float:
    """All that a flood at this dam can bring: the reservoir's water, and that of a large storm."""
    holds = getattr(dam, "max_storage_acft", None) or getattr(dam, "normal_storage_acft", None)
    return float(holds) + float(getattr(dam, "drainage_area_sqmi", None) or 0.0) * 640.0 * STORM_FT if holds else math.inf


def far(stretches: Optional[list[dict]]) -> list[dict]:
    """Those that are more than a gap between two pieces of the stream map."""
    return [x for x in stretches or [] if x["to_mile"] - x["from_mile"] >= GAP_MI]


def in_words(way: Way) -> str:
    """Where it runs over land, and to what: for the log and for the engineer."""
    said = []
    for x in way.stretches:
        to = {"stream": f"to {x['name'] or 'another mapped stream'} at river mile {x['to_mile']:g}", "lake": "into a lake", "hollow": "into low ground without a way out"}.get(x["into"], f"to river mile {x['to_mile']:g}, where the studied reach ends")
        said.append(f"from river mile {x['from_mile']:g}, where the mapped stream ends, {to}" + (f", over a bank {x['bank_high']:.0f} ft high at mile {x['bank_at_mile']:g}" if x.get("bank_high") else ""))
    return "; then ".join(said)


def follow(http: S.Http, line: list, comids: list[int], dam_lon: float, dam_lat: float, reach_mi: float, acft: float, state: Optional[str] = None) -> Optional[Way]:
    """The way of a flood where the mapped stream below the dam (line, comids) ends on dry land before the reach does. None where it does not. acft: all the water that a flood can bring."""
    from pyproj import Transformer
    from shapely.geometry import LineString, Point

    from ..hec import ground as G

    to = Transformer.from_crs(4326, G.projection(dam_lon, dam_lat, state)[0], always_xy=True)
    at, way, dam = _plane(to, line), Way([], list(comids), list(comids)), Point(_plane(to, [(dam_lon, dam_lat)])[0])
    while way.last and not way.holds and len(way.stretches) < TIMES:
        done = _long(at)
        left = reach_mi * FT_PER_MI - (done - LineString(at).project(dam))
        numbers = _ends_on_land(http, way.last, _lonlat(to, at[-1:])[0]) if left >= LEAST_MI * FT_PER_MI else set()
        if not numbers:
            break
        enough = acft * 43_560.0 / CELL_FT**2
        land = Land(http, to, at[-1], left, set(way.comids), numbers, enough)
        got = downhill(land.z, land.cell(at[-1]), land.near, land.leads_on, enough, land.lake)
        into, whole = got.into, np.vstack([at, land.middles(got.cells[1:])])
        if into in ("lake", "hollow"):
            whole = land.to_the_shore(whole, got.level)
        path = _part(whole, done) if _long(whole) > done else at[-1:]
        if _long(path) > left:
            into, path = "", _part(path, 0.0, left)
        way.last, said = [], {"from_ft": done, "to_ft": done + _long(path), "into": into if into != "edge" else "", "name": "", "comid": None, **_bank(land.gr, path, done)}
        if into in ("lake", "hollow"):
            way.holds = _held(got.level, got.size, acft, into == "lake")
            at = np.vstack([_part(whole, 0.0, done), _simple(path)[1:]])
        else:
            at = np.vstack([at, _simple(path)[1:]])
        if into == "stream":
            q = land.streams[got.stream - 1]
            down, _ = TR.downstream(http, q["comid"], (left - _long(path)) / FT_PER_MI * TR.KM_PER_MI + q["km"])
            on = _plane(to, S.flowline_coords(down) or q["line"])
            met = LineString(on).project(Point(path[-1]))
            at = np.vstack([at, _part(on, met)])
            way.last = [int(f["properties"]["nhdplus_comid"]) for f in down if f["properties"].get("nhdplus_comid")] or [q["comid"]]
            way.comids += way.last
            said.update(name=q["name"], comid=q["comid"], upper=_lonlat(to, _part(on, 0.0, met)).round(6).tolist() if met > MEETS_FT else [])
            if (met := land.lake_on(_part(at, done + _long(path), done + left), enough)) is not None:
                k, x = met
                level, size = float(land.z.flat[k]) + enough / land.lake.flat[k], int(land.lake.flat[k])
                at, way.last, way.holds = land.to_the_shore(_part(at, 0.0, done + _long(path) + x), level), [], _held(level, size, acft, True)
        if len(path) > 1 or not way.holds:
            way.stretches.append(said)
    if not way.stretches and not way.holds:
        return None
    way.line = [tuple(p) for p in _lonlat(to, at).tolist()]
    start = LineString(at).project(dam)
    for x in way.stretches:
        x.update({f"{k}_mile": round((x.pop(f"{k}_ft") - start) / FT_PER_MI, 2) for k in ("from", "to", "bank_at") if f"{k}_ft" in x})
    if way.holds:
        way.holds["river_mile"] = round((_long(at) - start) / FT_PER_MI, 2)
    return way


def _held(level: float, cells: int, acft: float, lake: bool) -> dict[str, Any]:
    """The water that takes in the whole flood: how high it stands then, and over how many acres."""
    return {"level_ft": round(float(level), 1), "acres": round(cells * CELL_FT**2 / 43_560.0), "acft": round(acft), "lake": lake}


def _ends_on_land(http: S.Http, comids: list[int], end) -> set[int]:
    """The numbers (hydroseq) of a stream's pieces where it ends for good, and neither in the sea nor in one of the Great Lakes."""
    rows = [TR._props(f) for f in TR.nhd_flowlines(http, f"comid IN ({TR._in_list(comids)})", geometry=False)]
    lon, lat = map(float, end)
    if not any(int(p.get("terminalfl") or 0) == 1 for p in rows) or any(int(p.get("tidal") or 0) == 1 for p in rows) or TR.at_the_shore(http, rows):
        return set()
    if TD.by_the_lakes(lon, lat) and TD.great_lake(S.dep_sampler(http), lon, lat):
        return set()
    return {int(p["hydroseq"]) for p in rows if p.get("hydroseq") is not None}


class Land:
    """The ground around the place where a mapped stream ends, with the lakes and the other mapped streams on it. enough: the water of the flood, feet times cells."""

    def __init__(self, http: S.Http, to, end: np.ndarray, reach_ft: float, known: set[int], numbers: set[int], enough: float):
        import shapely
        from rasterio import features
        from scipy import ndimage
        from shapely.geometry import LineString, box

        from ..hec import ground as G

        area = box(*(end - reach_ft - 0.3 * FT_PER_MI), *(end + reach_ft + 0.3 * FT_PER_MI))
        self.gr = G.fetch(area, int(to.target_crs.to_epsg()), CELL_FT, http)
        self.z, self.to, self.numbers = self.gr.z, to, numbers
        corners = _lonlat(to, shapely.get_coordinates(area.exterior.segmentize(reach_ft / 4)))
        self.streams = _streams(http, (*corners.min(0), *corners.max(0)), known)
        self.by_number = {q["number"]: q for q in self.streams}
        flat = np.nan_to_num(self.z, nan=1e9)
        lakes, _ = ndimage.label((ndimage.maximum_filter(flat, 3) - ndimage.minimum_filter(flat, 3) <= STILL_FT) & np.isfinite(self.z), np.ones((3, 3)))
        size = np.bincount(lakes.ravel())
        size[0] = 0
        self.lake = size[lakes]
        drawn = []
        for i, q in enumerate(self.streams, 1):
            line = LineString(_plane(to, q["line"]))
            cells = [self.cell(line.interpolate(x).coords[0]) for x in np.arange(0.0, line.length, CELL_FT)] if q["leads"] else []
            if cells and np.mean([k >= 0 and self.lake.flat[k] * RISE_FT >= enough for k in cells]) < 0.25:  # the map draws streams through lakes, too
                drawn.append((line.buffer(MEETS_FT), i))
        self.near = features.rasterize(drawn, self.z.shape, transform=self.gr.transform, all_touched=True, dtype="int32") if drawn else np.zeros(self.z.shape, "int32")

    def cell(self, p) -> int:
        """The number of the cell with this place, or -1."""
        r, c = int((self.gr.y1 - p[1]) // CELL_FT), int((p[0] - self.gr.x0) // CELL_FT)
        return r * self.z.shape[1] + c if 0 <= r < self.z.shape[0] and 0 <= c < self.z.shape[1] else -1

    def middles(self, cells: list[int]) -> np.ndarray:
        r, c = np.divmod(np.asarray(cells, int), self.z.shape[1])
        return np.column_stack((self.gr.x0 + (c + 0.5) * CELL_FT, self.gr.y1 - (r + 0.5) * CELL_FT))

    def leads_on(self, i: int, level: float, reached) -> bool:
        """Whether this stream leads away from here to lower ground: not back into the stream that has ended, and not into the hollow that the water fills."""
        q = self.streams[i - 1]
        while q["into"] in self.by_number:
            q = self.by_number[q["into"]]
        k = self.cell(_plane(self.to, q["line"][-1:])[0])
        return q["into"] not in self.numbers and (k < 0 or k not in reached and not self.z.flat[k] >= level - LOWER_FT)  # no ground at its end: across the border

    def lake_on(self, line: np.ndarray, enough: float) -> Optional[tuple[int, float]]:
        """The first cell on this line that belongs to a lake large enough for the flood, and how far down the line it lies."""
        from shapely.geometry import LineString

        cells = ((self.cell(LineString(line).interpolate(x).coords[0]), float(x)) for x in np.arange(0.0, _long(line), CELL_FT))
        return next(((k, x) for k, x in cells if k >= 0 and self.lake.flat[k] * RISE_FT >= enough), None)

    def to_the_shore(self, line: np.ndarray, level: float) -> np.ndarray:
        """The line down to where the ground on it lies under this level for good."""
        from shapely.geometry import LineString

        s = np.append(np.arange(0.0, (whole := LineString(line)).length, CELL_FT / 2), whole.length)
        dry = np.flatnonzero(~(self.gr.at([whole.interpolate(x).coords[0] for x in s]) < level))
        return _part(line, 0.0, s[min(int(dry[-1]) + 1, len(s) - 1)]) if len(dry) else line


def _streams(http: S.Http, box: tuple, known: set[int]) -> list[dict]:
    """The mapped streams in a box (west, south, east, north), the largest last."""
    rows = [(TR._props(f), [q for ln in TR._lines(f) for q in ln]) for f in TR.nhd_flowlines(http, box=box)]
    if not known & {int(p["comid"]) for p, _ in rows}:
        raise ValueError("the NHDPlus feature service did not return the stream that ends here with those around it")
    made = lambda p: p.get("ftype") in ("CanalDitch", "Pipeline", "Coastline") or any(w in TR.name_of(p).lower() for w in MADE)  # noqa: E731
    out = [{"comid": int(p["comid"]), "number": int(p["hydroseq"]), "into": int(p.get("dnhydroseq") or 0), "name": TR.name_of(p), "km": float(p.get("lengthkm") or 0.0),
            "sqkm": float(p.get("totdasqkm") or 0.0), "line": ln, "leads": int(p["comid"]) not in known and not made(p)} for p, ln in rows if len(ln) > 1 and p.get("hydroseq") is not None]
    return sorted(out, key=lambda q: q["sqkm"])


def downhill(z: np.ndarray, start: int, near: np.ndarray, leads_on: Callable[[int, float, Any], bool], enough: float, lake: np.ndarray) -> Downhill:
    """The way of water over a grid of ground from the cell `start`: always on from the lowest cell that it has reached, so out of a hollow over its lowest rim. It ends at the first stream (near: the number of the one at each
    cell, or 0) that leads on, in a hollow that holds `enough` (feet of water times cells), in a lake that all of it raises by no more than RISE_FT (lake: how many cells the one at each cell has), or at the edge."""
    wide, high = z.shape[1], z.shape[0]
    ground, stream, still = (a.ravel().tolist() for a in (np.nan_to_num(z, nan=-1e9), near, lake))
    before, heap, turn, lowest = {start: -1}, [(ground[start], 0, start)], 0, start
    level, cells, holds, rims = -math.inf, 0, 0.0, []  # rims: the hollows and the slope that the water has left, by the level of their rim, with their cells and what they hold

    def way(k: int) -> list[int]:
        out = [k]
        while (k := before[k]) >= 0:
            out.append(k)
        return out[::-1]

    while heap:
        e, _, k = heapq.heappop(heap)
        if e < level:
            rims.append((level, cells, holds))
            level, cells, holds = e, 0, 0.0
        while rims and rims[-1][0] <= e:  # full up to the hollow before it: the two are one now
            rim, more, held = rims.pop()
            level, cells, holds = rim, cells + more, holds + cells * (rim - level) + held
        holds += cells * (e - level) if cells else 0.0
        level, cells = e, cells + 1
        if e < -1e8:
            return Downhill(way(before[k]) if before[k] >= 0 else [k], "edge")
        lowest = k if e < ground[lowest] else lowest
        if stream[k] and leads_on(stream[k], level, before):
            return Downhill(way(k), "stream", stream=stream[k])
        if still[k] * RISE_FT >= enough:
            return Downhill(way(k), "lake", level=level + enough / still[k], size=still[k])
        if holds >= enough:
            return Downhill(way(lowest), "hollow", level=level, size=cells)
        r, c = divmod(k, wide)
        if r in (0, high - 1) or c in (0, wide - 1):
            return Downhill(way(k), "edge")
        for q in (k - wide - 1, k - wide, k - wide + 1, k - 1, k + 1, k + wide - 1, k + wide, k + wide + 1):
            if q not in before:
                before[q], turn = k, turn + 1
                heapq.heappush(heap, (ground[q], turn, q))
    return Downhill([start], "edge")


def _bank(gr, path: np.ndarray, start: float) -> dict[str, float]:
    """The highest bank that the way over land has to rise over: how high, and where, in feet along the whole line. start: where the way begins on it."""
    if len(path) < 2:
        return {}
    z = gr.at(path)
    s, z = (start + np.r_[0.0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))])[np.isfinite(z)], z[np.isfinite(z)]
    if not len(z):
        return {}
    ahead = np.maximum.accumulate(z[::-1])[::-1]
    i = int(np.argmax(ahead - z))
    return {"bank_high": round(float(ahead[i] - z[i]), 1), "bank_at_ft": float(s[i + int(np.argmax(z[i:] >= ahead[i]))])} if ahead[i] - z[i] >= BANK_FT else {}


def _plane(to, lonlat) -> np.ndarray:
    return np.column_stack(to.transform(*np.asarray(lonlat, float)[:, :2].T))


def _lonlat(to, xy) -> np.ndarray:
    return np.column_stack(to.transform(*np.asarray(xy, float).T, direction="INVERSE"))


def _long(line: np.ndarray) -> float:
    return float(np.hypot(*np.diff(line, axis=0).T).sum()) if len(line) > 1 else 0.0


def _part(line: np.ndarray, a: float, b: float = math.inf) -> np.ndarray:
    """The part of a line from a to b feet along it."""
    from shapely.geometry import LineString
    from shapely.ops import substring

    if len(line) < 2:
        return line
    whole = LineString(line)
    return np.array(substring(whole, a, min(b, whole.length)).coords)


def _simple(path: np.ndarray) -> np.ndarray:
    """Without the steps of the grid."""
    from shapely.geometry import LineString

    return np.array(LineString(path).simplify(CELL_FT).coords) if len(path) > 2 else path
