"""The stream that a dam stands on, and the land that drains to it, out of the lidar.

The national stream map (NHDPlus V2) leaves many a small stream out. Of 1,205 high hazard dams between New York and Virginia, 15% stand more than 1,200 ft from every stream on it, nearly all of them in a small valley
that the lidar shows well. The stream service then answers with the larger stream whose land holds the dam's point: a watershed several times too large, and a flood that begins down there, past the homes right below the
dam. On a mapped stream, too, the service's watershed goes down to the next confluence: at a third of those dams it is more than 1.25 times as large as the one on record.

Here the water runs over the lidar's ground, from every place always on to the lowest that it can reach, and so out of a hollow over the lowest place of its rim. All the ground whose water comes through the dam's lake is
its watershed, and the way down from the dam's foot leads to the next mapped stream.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from . import find_dam
from . import overland as OV
from . import place as PL
from . import sources as S

FACT, LAND = "dam.own_stream", "dam.watershed"
BESIDE = "dam.lidar_drainage_area_sqmi"  # what the lidar has at the dam itself where the map's watershed counts
FT_PER_MI = 5280.0
CELL_FT, MOST = 35.0, 1100  # the national elevation data has a value every 34 ft, and so many cells across take a few seconds
WIDER = (1.0, 1.6, 2.4)  # when the watershed goes on beyond the ground that was looked at
SMALL_SQMI = 0.2  # the ground around a dam is looked at this far when nothing tells how much drains to it
LARGE_SQMI = 15.0  # a larger stream is on the map, and the piece down to its next confluence adds little to its watershed
NEAR_FT, ALONG_FT, STREAMS = 1500.0, 5500.0, 5  # streams so near to the dam's point, so far up and down, and so many at most
SHARE = 0.25  # that drain at least so much of the area on record
LIKE = 1.35  # two areas are about the same up to this ratio
FAR_FT = 500.0  # a dam's point farther than this from the stream that it is said to stand on
OFF_MAP_FT = 0.1 * FT_PER_MI  # so far below the dam its water may come to the mapped stream before the map lacks something
MEETS_FT, PAST_FT = 100.0, 600.0  # the way has come to a mapped stream, and as near as this at least it has to come
HALF = 0.5  # where the dam's water comes to a mapped stream sooner, that one is another stream when less than this part of its watershed is the dam's
INSIDE_FT = 500.0  # the map has the dam's stream when its line runs so far through the dam's watershed, or begins in it
UNDER_FT, LOWER_FT = 210.0, 0.5  # a bank so wide has a culvert, when the ground behind it is lower than the hollow before it
STRAYS = 0.3  # so much of the mapped stream above the dam may lie outside the lidar's watershed
SAME_FT, ALIKE, POOLS = 0.05, 3, 3  # the water of a pool stands as high as this, over so many of the cells right above the dam at least, and it is so many pools at most
UP_MI = 1.0  # so much of the stream above the dam
BY_ITSELF_FT = 0.25 * FT_PER_MI  # a mapped stream that comes so far by itself before the dam's joins it brings water of its own


@dataclass
class Own:
    """A dam's own stream in the lidar."""

    dam: Optional[dict[str, Any]]  # the dam on it, as place.look gives it. None where the lidar shows none, and the area on record says which stream it is
    sqmi: float  # what drains to the dam
    land: dict[str, Any]  # that ground, a polygon in longitude and latitude
    path: list[tuple[float, float]]  # the longest way of water over it down to the dam
    path_ft: float
    line: list[tuple[float, float]]  # the stream, from above the dam down to the next mapped one
    off_map: bool  # the map does not have it
    way_ft: float  # from the dam's foot to the mapped stream
    comid: Optional[int]  # the piece of the map that it comes to there,
    rest: list[tuple[float, float]]  # the mapped line from there on down,
    comids: list[int]  # its pieces, that one first,
    upper: list[tuple[float, float]]  # and that one's own line above the place
    share: float = 0.0  # how much of its length lies above it
    mile: float = 0.0  # where that is, below the dam
    beside: Optional[dict[str, Any]] = None  # what drains to the mapped stream above it: sqmi, land, path_ft. None where it is little, or more than the ground that was looked at
    shore: bool = False  # it comes to no stream of the map, but straight to the sea or to one of the Great Lakes


class Drainage:
    """Where the water on each cell of a piece of ground runs: always on from the lowest ground that it has reached, until the ground ends."""

    def __init__(self, gr):
        self.gr, self.z, self.shape = gr, np.where(np.isfinite(gr.z), gr.z, -np.inf).ravel(), gr.z.shape
        self.into, order = _into(gr.z, round(UNDER_FT / gr.step))
        cells, full, to, order = [1] * len(self.into), self.z.tolist(), self.into.tolist(), order.tolist()
        for k in reversed(order):
            if to[k] >= 0:
                cells[to[k]] += cells[k]
        for k in order:
            if to[k] >= 0 and full[to[k]] > full[k]:
                full[k] = full[to[k]]
        self.cells = np.array(cells)
        self.full = np.array(full)  # how high the water stands on each cell when every hollow is full to its rim: the highest place on the way out
        size = np.argsort(self.cells, kind="stable")
        size = size[self.into[size] >= 0]
        self.main = np.full(len(self.into), -1)
        self.main[self.into[size]] = size  # the last one counts, which is the largest
        (r, c), (r1, c1) = np.divmod(np.arange(len(self.into)), self.shape[1]), np.divmod(np.maximum(self.into, 0), self.shape[1])
        self.ft = np.where(self.into < 0, 0.0, gr.step * np.hypot(r1 - r, c1 - c))  # from each cell to its next
        self.each = gr.step**2 / FT_PER_MI**2

    def sqmi(self, inside: np.ndarray) -> float:
        return float(inside.sum()) * self.each

    def xy(self, cells) -> np.ndarray:
        r, c = np.divmod(np.asarray(cells, int), self.shape[1])
        return np.column_stack((self.gr.x0 + (c + 0.5) * self.gr.step, self.gr.y1 - (r + 0.5) * self.gr.step))

    def cell(self, p) -> np.ndarray:
        """The numbers of the cells with these places, -1 outside."""
        p = np.asarray(p, float).reshape(-1, 2)
        r, c = np.floor((self.gr.y1 - p[:, 1]) / self.gr.step).astype(int), np.floor((p[:, 0] - self.gr.x0) / self.gr.step).astype(int)
        return np.where((r >= 0) & (c >= 0) & (r < self.shape[0]) & (c < self.shape[1]), r * self.shape[1] + c, -1)

    def way(self, cell: int, up: bool = False, most_ft: float = math.inf) -> list[int]:
        """The way of water down from a cell, or up along the largest stream that comes to it."""
        to, out, ft = self.main if up else self.into, [int(cell)], 0.0
        while to[out[-1]] >= 0 and ft < most_ft:
            k = int(to[out[-1]])
            ft += self.ft[k if up else out[-1]]
            out.append(k)
        return out

    def pool(self, cells: np.ndarray) -> np.ndarray:
        """These cells right above a dam, with all of the lake that stands over them or would stand there, full to the lowest place of its rim. A lake can run over at several places."""
        from scipy import ndimage

        level, many = np.unique(self.full[cells].round(1), return_counts=True)
        out = np.zeros(len(self.into), bool)
        out[cells] = True
        for k in np.argsort(-many, kind="stable")[:POOLS]:
            if many[k] < ALIKE:
                break
            stands = np.median(self.full[cells][self.full[cells].round(1) == level[k]])
            part, _ = ndimage.label((np.abs(self.full - stands) <= SAME_FT).reshape(self.shape), np.ones((3, 3)))
            here = np.unique(part.ravel()[cells])
            out |= np.isin(part.ravel(), here[here > 0])
        return np.flatnonzero(out)

    def above(self, cells, among: Optional[np.ndarray] = None) -> tuple[np.ndarray, int]:
        """The cells whose water comes through one of these, as a mask, and the one (among these, where they are given) that has the longest way to them."""
        n = len(self.into)
        to, ft = np.append(np.where(self.into < 0, n, self.into), n), np.append(self.ft, 0.0)
        to[cells], ft[cells] = cells, 0.0
        while not np.array_equal(on := to[to], to):
            ft, to = ft + ft[to], on
        inside = np.zeros(n + 1, bool)
        inside[cells] = True
        inside = inside[to[:-1]]
        return inside.reshape(self.shape), int(np.where(inside if among is None else inside & among.ravel(), ft[:-1], -1.0).argmax())

    def cut(self, inside: np.ndarray) -> bool:
        """Whether a piece of this ground comes to where the ground ends, so that some of it may lie beyond."""
        from scipy import ndimage

        ends = ~np.isfinite(self.gr.z)
        ends[[0, -1]] = ends[:, [0, -1]] = True
        return bool((ndimage.binary_dilation(ends, iterations=2) & inside).any())  # all that is known runs out over the last row, so that one itself is never in it


def _into(z: np.ndarray, under: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(the next cell of each cell on the way of its water, -1 where the ground ends; the cells in an order in which each comes after its next). Water takes the steepest way down, and out of a hollow the one whose highest
    place is the lowest: that is the tree of least weight over the grid, when the step between two cells weighs as much as the higher of the two stands high, and a little less the steeper it is. under: a bank so many cells
    wide lets the water through."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order, minimum_spanning_tree

    dry = np.isfinite(z)
    (h, w), n, low = z.shape, z.size, float(np.nanmin(z))
    f = np.where(dry, z, low).astype(float).ravel() - low + 1.0
    k = np.arange(n, dtype=np.int32).reshape(h, w)
    a, b, weigh = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        p, q = k[:h - dy, max(-dx, 0):w - max(dx, 0)].ravel(), k[dy:, max(dx, 0):w + min(dx, 0)].ravel()
        a, b = [*a, p], [*b, q]
        weigh.append(np.maximum(f[p], f[q]) - 1e-4 * np.abs(f[p] - f[q]) / math.hypot(dx, dy) + (2e-6 if dx and dy else 0.0))  # straight on where the ground is flat
    edge = np.unique(np.r_[k[0], k[-1], k[:, 0], k[:, -1], np.flatnonzero(~dry)])
    p, q = _under(z, under)
    a, b = np.concatenate([*a, edge, p]), np.concatenate([*b, np.full(len(edge), n), q])
    tree = minimum_spanning_tree(coo_matrix((np.concatenate([*weigh, f[edge], f[p]]), (a, b)), (n + 1, n + 1)).tocsr())
    order, into = breadth_first_order(tree, n, directed=False)
    into = into[:n].astype(np.int64)
    into[(into == n) | (into < 0)] = -1
    return into, order[1:]


def _under(z: np.ndarray, most: int) -> tuple[np.ndarray, np.ndarray]:
    """The lidar shows a road's bank, but not the culvert under it. So the water at the bottom of a hollow goes on to the lowest ground within so many cells, when that lies lower. (the cells of such bottoms, the cells that their
    water comes to)"""
    from scipy import ndimage

    f = np.where(np.isfinite(z), z, np.inf)
    bottom = np.flatnonzero(np.isfinite(z) & (f <= ndimage.minimum_filter(f, 3)) & (ndimage.minimum_filter(f, 2 * most + 1) < f - LOWER_FT))
    r, c = np.divmod(bottom, z.shape[1])
    low, to = f.ravel()[bottom] - LOWER_FT, np.full(len(bottom), -1)
    for y, x in ((y, x) for y in range(-most, most + 1) for x in range(-most, most + 1) if y * y + x * x <= most**2):
        there = (r + y >= 0) & (r + y < z.shape[0]) & (c + x >= 0) & (c + x < z.shape[1])
        k = np.where(there, (r + y) * z.shape[1] + c + x, 0)
        lower = there & (f.ravel()[k] < low)
        low, to = np.where(lower, f.ravel()[k], low), np.where(lower, k, to)
    return bottom[to >= 0], to[to >= 0]


# ------------------------------------------------------------------ around a dam

def on_record(project) -> Optional[float]:
    """The area that drains to the dam, by a record or by the engineer. None where the project has only what an earlier search took from the map or from the lidar."""
    src = str((getattr(project, "input_sources", None) or {}).get("dam.drainage_area_sqmi") or "")
    return None if src.startswith("research:") and ("NLDI" in src or "lidar" in src) else getattr(project.dam, "drainage_area_sqmi", None)


def around(http, lon: float, lat: float, sqmi: Optional[float], state: Optional[str] = None, wider: float = 1.0) -> tuple[Drainage, Any]:
    """The ground around a dam, as far as a watershed of this size goes, and what turns longitude and latitude into its feet."""
    from pyproj import Transformer
    from shapely.geometry import box

    from ..hec import ground as G

    epsg, _ = G.projection(lon, lat, state)
    to = Transformer.from_crs(4326, epsg, always_xy=True)
    half = max(1.26 * min(sqmi or 1.0, LARGE_SQMI) ** 0.6 + 0.5, 1.2) * wider * FT_PER_MI  # Hack's law for the length of a stream, 1.4 A^0.6, and nine tenths of it as the crow flies
    x, y = to.transform(lon, lat)
    return Drainage(G.fetch(box(x - half, y - half, x + half, y + half), epsg, max(CELL_FT, 2.0 * half / MOST), http)), to


def streams(dr: Drainage, at: np.ndarray, least_sqmi: float) -> list[list[int]]:
    """The streams that pass near a place, the largest first: the cells of each, from above the place to below it."""
    every = np.arange(len(dr.into))
    near = every[(np.hypot(*(dr.xy(every) - at).T) <= NEAR_FT) & (dr.cells * dr.each >= least_sqmi)]
    out, wide = [], dr.shape[1]
    while len(near) and len(out) < STREAMS:
        first = near[int(dr.cells[near].argmax())]
        line = dr.way(first, up=True, most_ft=ALONG_FT)[::-1] + dr.way(first, most_ft=ALONG_FT)[1:]
        out.append(line)
        r, c = np.divmod(np.array(line), wide)
        taken = np.zeros(dr.shape, bool)
        for i in range(-3, 4):
            for j in range(-3, 4):
                taken[np.clip(r + i, 0, dr.shape[0] - 1), np.clip(c + j, 0, wide - 1)] = True
        near = near[~taken.ravel()[near]]
    return out


def apart(a: float, b: Optional[float]) -> float:
    """How far apart two areas are: 0 for the same, 0.69 for twice as much or half."""
    return abs(math.log(max(a, 1e-4) / b)) if b and b > 0 else 0.0


def likely(v: dict, height_ft: float, off_ft: float, sqmi: float, record_sqmi: Optional[float]) -> float:
    """How likely this dam is the one on record: find_dam's own measure, and the land that drains to it."""
    fall = abs(math.log(max(v["drop_ft"], 1.0) / (0.85 * height_ft)))
    return (min(v["crest_share"], v["drop_share"], v["pool_share"], 0.9) - 0.25 * off_ft / 1000.0 + (0.25 if v["water_ft"] is not None else 0.0) - 0.6 * max(fall - 0.4, 0.0)
            - 0.5 * max(apart(sqmi, record_sqmi) - math.log(LIKE), 0.0))


def at_dam(dr: Drainage, to, v: dict, length_ft: float, height_ft: float) -> tuple[np.ndarray, int]:
    """(the lake above this dam, or the ground right above it where none stands, and the dam's foot), as cells. v: the dam as place.look gives it."""
    q = OV._plane(to, [v["middle"], v["left"], v["right"]])
    left = (q[1] - q[2]) / max(np.hypot(*(q[1] - q[2])), 1e-9)
    down = np.array([left[1], -left[0]])
    toe, t = 12.0 + 2.6 * height_ft, np.linspace(-0.35, 0.35, 41)[:, None] * length_ft * left

    def strip(d) -> np.ndarray:
        k = np.unique(dr.cell((q[0] + t + d[:, None, None] * down).reshape(-1, 2)))
        return k[k >= 0]

    reach = np.linspace(0.0, max(160.0, 3 * dr.gr.step), 9)
    below = strip(toe + reach / 2)
    return dr.pool(strip(-toe - 60.0 - reach)), int(below[np.where(np.isfinite(dr.z[below]), dr.z[below], np.inf).argmin()])


def drains(dr: Drainage, to, v: dict, length_ft: float, height_ft: float) -> float:
    """How many square miles drain to a dam, as place.look gives it."""
    return dr.sqmi(dr.above(at_dam(dr, to, v, length_ft, height_ft)[0])[0])


def find(http, dr: Drainage, to, lon: float, lat: float, length_ft: float, height_ft: float, record_sqmi: Optional[float], state: Optional[str], known: Optional[dict]) -> Optional[dict]:
    """The dam on one of the lidar's streams, when it is more likely the dam on record than the one that the lidar shows on the mapped stream (known). As place.look gives it, None when there is none."""
    at = OV._plane(to, [(lon, lat)])[0]
    best, line = -math.inf, None
    if known:
        sqmi = drains(dr, to, known, length_ft, height_ft)
        if known["sure"] and known["off_ft"] <= PL.OFF_FT and apart(sqmi, record_sqmi) <= math.log(LIKE):
            return None
        best = likely(known, height_ft, known["off_ft"], sqmi, record_sqmi) + 0.1
    for cells in streams(dr, at, SHARE * record_sqmi if record_sqmi else 0.02):
        f = find_dam.find(lambda p: dr.gr.between(p + at), dr.xy(cells) - at, length_ft, height_ft)
        if f is None or not f.clear:
            continue
        way = [tuple(p) for p in OV._lonlat(to, dr.xy(cells)).tolist()]
        v = PL.told(f, length_ft, at, to, lon, lat)
        if (is_ := likely(v, height_ft, v["off_ft"], drains(dr, to, v, length_ft, height_ft), record_sqmi)) > best:
            best, line = is_, way
    seen = PL.look(http, lon, lat, length_ft, height_ft, state, line) if line else None  # on finer ground
    return seen if seen and seen["clear"] else None


def look(http, dr: Drainage, to, lon: float, lat: float, dam: Optional[dict], length_ft: float, height_ft: float, record_sqmi: Optional[float], mapped: list[dict], mapped_sqmi: float, reach_mi: float,
         shore: bool = False) -> Optional[Own]:
    """The stream that the dam stands on and its watershed, as the lidar has them. dam: the dam in the lidar at this point, as place.look gives it. mapped: the pieces of the mapped stream through the land that holds the point, with
    all that drains to its next confluence (mapped_sqmi). None where the lidar shows neither the dam nor which stream has the area on record, and where the watershed goes on beyond the ground that was looked at. shore: the map has no stream there, and mapped is the shore that the land
    drains to."""
    from shapely.geometry import LineString, Point, Polygon

    from . import tributaries as TR

    at = OV._plane(to, [(lon, lat)])[0]
    if dam:
        lake, foot = at_dam(dr, to, dam, length_ft, height_ft)
    else:
        foot = by_area(dr, at, record_sqmi)
        if foot < 0:
            return None
        lake = np.array([foot])
    inside, far = dr.above(lake)
    if dr.cut(inside):
        return None
    sqmi, longest, way = dr.sqmi(inside), dr.way(far), dr.way(foot)
    path = _smooth(dr.xy(longest[:int(np.flatnonzero(np.isin(longest, lake))[-1]) + 1]), dr.gr.step)
    pieces = _chain(mapped)
    whole = LineString(OV._plane(to, [q for i, (_, ln) in enumerate(pieces) for q in (ln[1:] if i else ln)]))
    xy = dr.xy(way)
    off = np.array([whole.distance(Point(p)) for p in xy])
    met = int((off <= MEETS_FT).argmax()) if (off <= MEETS_FT).any() else int(off.argmin()) if off.min() <= PAST_FT else -1
    ft = OV._long(_smooth(xy[:met + 1], dr.gr.step)) if met > 0 else 0.0
    lonlat = lambda p: [tuple(q) for q in OV._lonlat(to, p).round(6).tolist()]  # noqa: E731
    land = _outline(dr, to, inside)
    shed = Polygon(OV._plane(to, land["coordinates"][0]))
    on_it = shed.distance(Point(whole.coords[0])) <= MEETS_FT or whole.intersection(shed).length >= INSIDE_FT
    off_map = shore or not on_it and (met < 0 or ft >= OFF_MAP_FT or sqmi < HALF * mapped_sqmi)
    own = Own(dam, sqmi, land, lonlat(path), OV._long(path), [], off_map, ft, None, [], [], [])
    if not off_map or met < 0:
        return own
    place = Point(xy[met])
    first = min(pieces, key=lambda q: LineString(OV._plane(to, q[1])).distance(place))
    own.comid = first[0]
    above = _smooth(dr.xy(dr.way(lake[dr.cells[lake].argmax()], up=True, most_ft=UP_MI * FT_PER_MI)[::-1]), dr.gr.step)
    own.line = [*lonlat(above), *([tuple(dam["stream"])] if dam else []), *lonlat(_smooth(xy[:met + 1], dr.gr.step))]
    if shore:
        own.shore, own.mile = True, S.length_below(own.line, lon, lat)
        return own
    down = _chain(TR.downstream(http, own.comid, (reach_mi - ft / FT_PER_MI) * 1.609344 + S.polyline_length_ft(first[1]) * 0.3048 / 1000.0)[0]) or pieces[pieces.index(first):]
    own.comids = [c for c, _ in down]
    on = OV._plane(to, [q for i, (_, ln) in enumerate(down) for q in (ln[1:] if i else ln)])
    s = LineString(on).project(place)
    own.rest, own.upper = lonlat(OV._part(on, s)), lonlat(OV._part(on, 0.0, s)) if s > MEETS_FT else []
    own.line += own.rest
    own.share = s / max(OV._long(OV._plane(to, down[0][1])), 1.0)
    own.mile = max(S.miles_below(own.line, lon, lat, *own.rest[0])[0], 0.0)
    if s >= BY_ITSELF_FT:
        own.beside = _by_itself(dr, to, OV._part(on, 0.0, s), way)
    return own


def _by_itself(dr: Drainage, to, line: np.ndarray, way: list[int]) -> Optional[dict[str, Any]]:
    """What drains to a mapped stream above the place where the dam's comes to it. line: the mapped one down to there, way: the cells of the dam's."""
    bed, back = OV._long(line), np.linspace(-150.0, 150.0, 9)
    spots = np.vstack([OV._part(line, bed - ft, bed - ft + 1.0)[:1] for ft in np.arange(200.0, 801.0, 50.0)])
    near = np.unique(dr.cell((spots[:, None, None, :] + np.stack(np.meshgrid(back, back), -1)[None]).reshape(-1, 2)))
    near = near[(near >= 0) & ~np.isin(near, way)]
    if not len(near):
        return None
    down, ours = dr.way(int(near[dr.cells[near].argmax()])), set(way)
    joins = next((i for i, k in enumerate(down) if k in ours), 0)
    if not joins:
        return None
    inside, far = dr.above([down[joins - 1]])
    if dr.cut(inside):
        return None
    longest = dr.way(far)
    return {"sqmi": dr.sqmi(inside), "land": _outline(dr, to, inside), "path_ft": OV._long(_smooth(dr.xy(longest[:longest.index(down[joins - 1]) + 1]), dr.gr.step))}


def closer(own: Own, record_sqmi: Optional[float], mapped_sqmi: float) -> bool:
    """Whether the lidar's watershed tells more about the dam's than the map's, which goes down to the next confluence: it is smaller, and nearer to the one on record. A larger one counts when it is the one on record, and the
    map's is that of a brook beside the dam's stream."""
    if own.sqmi > 0.9 * mapped_sqmi:
        return bool(record_sqmi) and apart(own.sqmi, record_sqmi) <= math.log(LIKE) and mapped_sqmi < HALF * record_sqmi
    return apart(own.sqmi, record_sqmi) < apart(mapped_sqmi, record_sqmi) if record_sqmi else own.dam is not None


def agrees(own: Own, comid: int, above: list[dict], lon: float, lat: float) -> bool:
    """Whether the mapped stream above the dam runs through the lidar's watershed. Where it comes from outside, a road's bank without its culvert, or a lake with two ways out, has led the lidar's water another way than the real
    one takes. comid: the piece of the map that passes the dam's point, above: the stream from there up."""
    from shapely.geometry import LineString, Point, Polygon
    from shapely.ops import substring

    k = math.cos(math.radians(lat))
    flat = lambda line: [((x - lon) * k, y - lat) for x, y in line]  # noqa: E731
    land = Polygon(flat(own.land["coordinates"][0])).buffer(MEETS_FT / 364_567.0)
    lines = [(_id(f), LineString(flat(q))) for f in above if len(q := S.flowline_coords([f])) > 1]
    lines = [substring(ln, 0.0, ln.project(Point(0.0, 0.0))) if c == comid else ln for c, ln in lines]
    return sum(ln.difference(land).length for ln in lines) <= STRAYS * sum(ln.length for ln in lines)


def believed(own: Own, record_sqmi: Optional[float], mapped_sqmi: float) -> bool:
    """Whether the dam stands on this stream and not on the mapped one: about as much land drains to it as the record says. Where the lidar does not show the dam, that says nothing as long as the mapped stream has such an area
    too: at a lake in Tennessee the next valley had it, a quarter of a mile away."""
    if not record_sqmi:
        return own.dam is not None
    mapped = apart(mapped_sqmi, record_sqmi)
    return apart(own.sqmi, record_sqmi) <= mapped + math.log(LIKE) if own.dam else mapped > math.log(LIKE)


def comes_to(into: dict[str, Any], miles: str = "") -> str:
    """What the dam's own stream comes to, and how far below the dam: for a sentence. into: that part of the fact. miles: the number, where it has to look another way."""
    what = "reaches the shore" if into["into"] == "shore" else f"comes to {into['name'] or 'a mapped stream without a name'}"
    return f"{what} {miles or format(into['to_mile'], 'g')} {'miles' if miles else 'mi'} below the dam"


def as_fact(http, own: Own) -> dict[str, Any]:
    """The stream as the research keeps it: its line, with the mapped one that it comes to from there on down."""
    from . import tributaries as TR

    try:
        p = next(TR._props(f) for f in TR.nhd_flowlines(http, f"comid IN ({own.comid})", geometry=False))
    except Exception:  # noqa: BLE001 - the way is the same without the name
        p = {}
    by = own.beside
    return {"line": own.line, "comids": own.comids, "sqmi": round(own.sqmi, 3), "by": "the dam" if own.dam else "the area on record",
            "into": {"from_mile": 0.0, "to_mile": round(own.mile, 2), "into": "shore" if own.shore else "stream", "name": TR.name_of(p), "comid": own.comid, "upper": own.upper, "share": round(min(own.share, 1.0), 2), "sqmi": round(own.sqmi, 3)},
            "beside": by and {"sqmi": round(by["sqmi"], 3), "land": by["land"], "path_ft": round(by["path_ft"]), "mean_flow_cfs": _mean_cfs(p, by["sqmi"])}}


def _mean_cfs(p: dict, sqmi: float) -> Optional[float]:
    """What flows on average from a part of the watershed of a mapped piece (p: its attributes)."""
    from . import tributaries as TR

    mean, sqkm = next((p[k] for k in ("qe_ma", "qa_ma") if p.get(k) not in (None, "", -9998)), None), float(p.get("totdasqkm") or 0.0)
    return round(float(mean) * sqmi / (sqkm * TR.SQKM_TO_SQMI), 1) if mean is not None and sqkm else None


def by_the_map(http, own: dict[str, Any]) -> Optional[dict[str, Any]]:
    """What a mapped stream brings by itself to the place where the dam's own comes to it, where more drains to it than the ground that was looked at. own: the fact. The map has its watershed down to the next confluence, and the
    water above the place is taken to be as large a part of that as its line above it."""
    from . import flow_length as FL
    from . import tributaries as TR

    x = own["into"]
    if S.polyline_length_ft(x["upper"]) < BY_ITSELF_FT:
        return None
    p = next((TR._props(f) for f in TR.nhd_flowlines(http, f"comid IN ({x['comid']})", geometry=False)), {})
    land = S.nldi_basin(http, x["comid"])["features"][0]["geometry"]
    ft = FL.of(http, x["comid"], land)["total_ft"] or 0.0
    sqmi = max(S.geodesic_area_sqmi(land) - x["sqmi"], 0.0) * x["share"]
    return {"sqmi": round(sqmi, 3), "land": land, "path_ft": round(max(ft - S.polyline_length_ft(x["upper"]) * (1.0 / max(x["share"], 0.05) - 1.0), S.polyline_length_ft(x["upper"]))), "mean_flow_cfs": _mean_cfs(p, sqmi)}


def by_area(dr: Drainage, at: np.ndarray, record_sqmi: Optional[float]) -> int:
    """The foot of a dam that the lidar does not show: the cell on the streams near its point that fits best, both by how far away it is and by how much land drains to it (the measure of `likely`). -1 where that is not about as
    much as the record says: a stream further off can have such an area by chance."""
    if not record_sqmi or record_sqmi <= 0:
        return -1
    best, foot = -math.inf, -1
    for cells in streams(dr, at, SHARE * record_sqmi):
        k = np.array(cells)
        ft, wrong = np.hypot(*(dr.xy(k) - at).T), np.maximum(np.abs(np.log(dr.cells[k] * dr.each / record_sqmi)) - math.log(LIKE), 0.0)
        fits = np.where(ft <= NEAR_FT, -0.25 * ft / 1000.0 - 0.5 * wrong, -math.inf)
        i = int(fits.argmax())
        if fits[i] > best:
            best, foot = float(fits[i]), int(k[i]) if wrong[i] <= 0.0 else -1
    return foot


def _id(f: dict) -> int:
    return int(f["properties"].get("nhdplus_comid") or 0)


def _chain(feats: list[dict]) -> list[tuple[int, list[tuple[float, float]]]]:
    """The pieces of a mapped stream in the order in which the water runs through them, the first of the list first."""
    left = [(_id(f), S.flowline_coords([f])) for f in feats]
    left = [q for q in left if len(q[1]) > 1]
    out = left[:1]
    left = left[1:]
    while left:
        j = min(range(len(left)), key=lambda k: math.dist(out[-1][1][-1], left[k][1][0]))
        out.append(left.pop(j))
    return out


def _smooth(path: np.ndarray, step: float) -> np.ndarray:
    """A way from cell to cell without the grid's steps."""
    from shapely.geometry import LineString

    if len(path) < 4:
        return path
    p = np.vstack([np.repeat(path[:1], 2, 0), path, np.repeat(path[-1:], 2, 0)])
    mean = sum(p[i:len(p) - 4 + i] for i in range(5)) / 5
    mean[0], mean[-1] = path[0], path[-1]
    return np.array(LineString(mean).simplify(step / 3).coords)


def _outline(dr: Drainage, to, inside: np.ndarray) -> dict:
    """The edge of a piece of ground, given by its cells."""
    from rasterio import features
    from shapely.geometry import Polygon, shape

    half = dr.gr.step / 2
    parts = [shape(g) for g, _ in features.shapes(inside.astype("uint8"), mask=inside, transform=dr.gr.transform)]
    from shapely.ops import unary_union

    one = unary_union([p.buffer(half, join_style="mitre") for p in parts]).buffer(-half, join_style="mitre")
    one = max(getattr(one, "geoms", [one]), key=lambda p: p.area)
    ring = Polygon(one.exterior).simplify(half).exterior.coords
    return {"type": "Polygon", "coordinates": [OV._lonlat(to, ring).round(6).tolist()]}
