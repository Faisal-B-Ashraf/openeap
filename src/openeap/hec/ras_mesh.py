"""The 2D mesh: cell centers on a regular grid inside the flow area, in pairs along road banks and further apart right below a breach, checked by the rules HEC-RAS applies.

HEC-RAS turns the centers into cells (Voronoi polygons cut at the perimeter) and refuses a mesh where a cell is in two
pieces, holds no center or has more than eight sides. The same construction is made here first and mended, so that the
model computes without anyone repairing a mesh by hand.
"""

from __future__ import annotations

import math
from itertools import product
from typing import NamedTuple, Optional, Sequence

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

from ..shapes import shrunk

MAX_SIDES = 8
SHORT = 0.05  # of a cell: HEC-RAS makes one point of the two ends of a face shorter than this ("Min Face Length Ratio")
# Right below a breach. Sizes are tried around the first one until HEC-RAS can take the cells and they reach as far as they should: a cell reaches about SPAN times its size beyond the breach.
SPAN, SIZES = 1.45, (1.0, 0.94, 1.06, 0.88, 1.13, 0.82, 1.2, 0.76, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2)
AHEAD, ROUND = (0.75, 0.85, 0.65), (1.0, 0.92, 1.08)  # the large centers' distance from the dam, and the room around them, both in sizes
LARGEST, MOST, RING, FINER = 2.4, 6.0, (0.7, 0.78, 0.64), 1.65  # in ordinary cells: the largest among these, and the largest with rings of smaller ones around it. The first ring's spacing in sizes, and the way down
NEAR = 0.05


class Mouth(NamedTuple):
    """Where a breach pours into the mesh: its middle at the foot of the dam, the direction downstream, its width, and how far beyond it the cells that it pours into should reach."""
    at: np.ndarray
    down: np.ndarray
    wide: float
    long: float


def smooth(poly: Polygon, cell: float) -> Polygon:
    """The flow area without notches and spikes narrower than a cell, in few corners."""
    g = shrunk(poly.buffer(1.5 * cell, join_style="round"), 3.0 * cell).buffer(1.5 * cell)
    g = g if not g.is_empty else poly
    g = max(getattr(g, "geoms", [g]), key=lambda p: p.area)
    return Polygon(g.exterior).simplify(0.2 * cell)


def grid(poly: Polygon, cell: float, clear: float = 0.35) -> np.ndarray:
    """Regular centers inside the area, none closer to the edge than `clear` of a cell."""
    x0, y0, x1, y1 = poly.bounds
    xs = np.arange(np.floor(x0 / cell) * cell + cell / 2, x1, cell)
    ys = np.arange(np.floor(y0 / cell) * cell + cell / 2, y1, cell)
    X, Y = np.meshgrid(xs, ys)
    p = np.column_stack((X.ravel(), Y.ravel()))
    inner = shrunk(poly, clear * cell)
    shapely.prepare(inner)
    return p[shapely.contains_xy(inner, p[:, 0], p[:, 1])]


def along(poly: Polygon, pts: np.ndarray, cell: float, banks: list[tuple[np.ndarray, int]], clear: float = 0.35) -> tuple[np.ndarray, list]:
    """The centers with pairs of them along each bank in place of those near it, and the stretches of the banks that now have faces on them."""
    from .banks import pairs

    inner = shrunk(poly, clear * cell)
    new, faces = np.empty((0, 2)), []
    for line, at in banks:
        a, b = pairs(line, at, cell)
        ok = shapely.contains_xy(inner, a[:, 0], a[:, 1]) & shapely.contains_xy(inner, b[:, 0], b[:, 1])
        if len(new):  # another bank close by was there first
            ok &= np.array([min(np.hypot(*(new - p).T).min(), np.hypot(*(new - q).T).min()) >= 0.6 * cell for p, q in zip(a, b)])
        if not ok.any():
            continue
        a, b = a[ok], b[ok]
        new = np.vstack([new, a, b])
        half = np.column_stack([-(a - b)[:, 1], (a - b)[:, 0]]) / 2
        faces += list(shapely.linestrings(np.stack([(a + b) / 2 - half, (a + b) / 2 + half], axis=1)))
    if not faces:
        return pts, []
    far = shapely.distance(shapely.points(pts), shapely.multilinestrings(faces)) >= 1.15 * cell
    return np.vstack([pts[far], new]), faces


def follow(poly: Polygon, pts: np.ndarray, cell: float, streams: Sequence[np.ndarray], taken: list = (), clear: float = 0.35) -> np.ndarray:
    """The centers with three rows of them along each stream in place of those near it: one on the stream's line and one on each side.

    Where a stream about as wide as a cell runs at an angle through a regular grid, its flow turns from face to face and loses height at every turn that the real stream does not have. In rows along it
    the faces stand square to the flow, with the whole channel in each of them. taken: faces along road banks, whose centers stay."""
    inner = shrunk(poly, clear * cell)
    banks = shapely.multilinestrings(taken) if len(taken) else None
    new = np.empty((0, 2))
    for row in (0.0, 1.0, -1.0):  # the middle row of every stream first
        for line in streams:
            way = LineString(line)
            at = np.arange(cell / 2, way.length, cell)
            p = shapely.get_coordinates(shapely.line_interpolate_point(way, at))
            if len(p) < 2:
                continue
            t = shapely.get_coordinates(shapely.line_interpolate_point(way, np.minimum(at + cell / 2, way.length))) - shapely.get_coordinates(shapely.line_interpolate_point(way, at - cell / 2))
            t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
            p = p + row * cell * np.column_stack((-t[:, 1], t[:, 0]))
            ok = shapely.contains_xy(inner, p[:, 0], p[:, 1])
            if banks is not None:
                ok &= shapely.distance(shapely.points(p), banks) >= 1.15 * cell
            for q in p[ok]:  # in a bend the inner row has less room
                if not len(new) or np.hypot(*(new - q).T).min() >= 0.75 * cell:
                    new = np.vstack([new, q])
    if not len(new):
        return pts
    near = shapely.STRtree(shapely.points(new)).query_nearest(shapely.points(pts), return_distance=True, all_matches=False)[1]
    keep = near >= 0.75 * cell
    if banks is not None:
        keep |= shapely.distance(shapely.points(pts), banks) < 0.6 * cell
    return np.round(np.vstack([pts[keep], new]), 2)  # rows beside a regular grid make corners a hair apart, which the geometry library trips over


def cells_of(poly: Polygon, pts: np.ndarray, edge_only: float = 0.0, faces: list = (), mend: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(index of the center, its cell cut at the perimeter). edge_only: only cells whose center is that near the edge or one of the faces.
    mend: cells whose outline touches itself by a hair are put right instead of refused."""
    vor = shapely.get_parts(shapely.voronoi_polygons(shapely.multipoints(pts), extend_to=poly.buffer(10 * np.sqrt(poly.area))))
    tree = shapely.STRtree(vor)
    who, cell = tree.query(shapely.points(pts), predicate="intersects")
    first = np.unique(who, return_index=True)[1]
    order, geoms = who[first], vor[cell[first]]
    if edge_only:
        near = shapely.distance(shapely.points(pts[order]), shapely.union_all([poly.exterior, *faces])) <= edge_only
        order, geoms = order[near], geoms[near]
    return order, shapely.intersection(shapely.make_valid(geoms) if mend else geoms, poly)


def mouth_cells(area: Polygon, cell: float, geoms: np.ndarray, mouth: Mouth) -> list[int]:
    """The cells that a breach pours into: those right at the foot of the dam, over the breach's bottom."""
    left, inside = np.array([-mouth.down[1], mouth.down[0]]), []
    for b in np.linspace(-0.45, 0.45, 9) * mouth.wide:
        p = mouth.at + b * left
        way = shapely.get_coordinates(area.intersection(LineString([p - 2.0 * cell * mouth.down, p + 6.0 * cell * mouth.down])))
        if len(way):
            inside.append(way[np.argmin(way @ mouth.down)] + 0.01 * cell * mouth.down)
    return sorted(set(shapely.STRtree(geoms).query(shapely.points(np.array(inside).reshape(-1, 2)), predicate="intersects")[1].tolist()))


def reach(area: Polygon, cell: float, geoms: np.ndarray, mouth: Mouth) -> float:
    """How far the cells that a breach pours into reach beyond it, downstream and to both sides: half of the edge over which the water leaves them, less the breach's own width."""
    edge = shapely.union_all(geoms[mouth_cells(area, cell, geoms, mouth)]).boundary
    return max((edge.length - edge.intersection(area.exterior.buffer(0.01 * cell)).length - mouth.wide) / 2, 0.0)


def rings(core: Polygon, apart: float, cell: float) -> tuple[np.ndarray, Polygon]:
    """(centers on curves around the large cells below a breach, closer together from one curve to the next until they stand nearly as close as the others, the ground that the others leave to all of them),
    in feet from the foot of the dam and from the breach's middle. Without them a cell more than LARGEST times as large as the others has too many neighbors."""
    new = [np.empty((0, 2))]
    while apart > 1.35 * cell:
        edge = shapely.line_merge(core.exterior.intersection(shapely.box(0.45 * apart, -1e6, 1e6, 1e6)))
        edge = max(getattr(edge, "geoms", [edge]), key=lambda g: g.length)
        ring = shapely.line_interpolate_point(edge, np.linspace(0.0, 1.0, max(round(edge.length / apart), 2) + 1), normalized=True)
        new.append(shapely.get_coordinates(ring))
        core = Polygon(core.union(shapely.multipoints(ring).buffer(0.9 * apart)).exterior)
        apart /= FINER
    return np.vstack(new), core


def widened(area: Polygon, cell: float, pts: np.ndarray, faces: list, mouth: Mouth) -> np.ndarray:
    """The centers with larger cells right below a breach, in place of those that stand there, so that the cells that it pours into reach as far as they should. All are whole and have at most eight sides.

    HEC-RAS takes the water that holds a breach back from the cells that it pours into, and the breach's flow enters them without its speed. In ordinary cells the water piles up there, up to 9 ft above the
    cells around, and too little gets out; in much larger ones the level further down the valley counts, and too much does. HEC's guide ("Modeling Weirs in 2D Areas") advises a cell that reaches further
    into the tailwater. No cell gets smaller than the others, and banks with faces on them keep all their centers."""
    left = np.array([-mouth.down[1], mouth.down[0]])
    a, b = (pts - mouth.at) @ mouth.down, (pts - mouth.at) @ left
    miss = lambda geoms: abs(math.log(max(reach(area, cell, geoms, mouth), 0.05 * cell) / mouth.long))  # noqa: E731
    best, off, tries = pts, miss(cells_of(area, pts[np.hypot(a, b) <= mouth.wide / 2 + 14 * cell])[1]), 0
    on_bank = shapely.distance(shapely.points(pts), shapely.multilinestrings(faces)) < cell if faces else np.zeros(len(pts), bool)
    inside, half, first = shrunk(area, 0.35 * cell), mouth.wide / 2 + 0.1 * cell, min(mouth.long / SPAN, MOST * cell)
    for size, ahead, room, ring in product(dict.fromkeys(float(np.clip(f * first, cell, MOST * cell)) for f in SIZES), AHEAD, ROUND, RING):
        graded = size > LARGEST * cell
        if not graded and ring != RING[0]:
            continue
        if off < NEAR or off < 2 * NEAR and tries > 40 or off < abs(math.log(size / first)) - 0.15:  # near enough, or this size is further off than what is found
            break
        tries += 1
        n = 1 + max(0, math.ceil((half - 0.6 * size) / (0.75 * size)))
        last = 0.75 * size * (n - 1)  # how far to the side the outermost one stands
        mid = np.column_stack([np.full(n, ahead * size), np.linspace(-last, last, n)])
        side = max(half - last, 0.4 * size)  # as far beyond it the breach's bottom goes. A cell beside it at the foot of the dam stands far enough away to leave it that much of the foot
        core = shapely.union_all([(LineString(mid) if n > 1 else Point(mid[0])).buffer(room * size), *(Point(0.0, y).buffer(math.hypot(side, ahead * size)) for y in (-last - side, last + side))])
        more, core = rings(Polygon(core.exterior), ring * size, cell) if graded else (np.empty((0, 2)), Polygon(core.exterior))
        out = shapely.contains_xy(core, a, b)
        mid, more = (mouth.at + q[:, :1] * mouth.down + q[:, 1:] * left for q in (mid, more))
        if (out & on_bank).any() or not shapely.contains_xy(area, mid[:, 0], mid[:, 1]).all():
            continue
        more = more[shapely.contains_xy(inside, more[:, 0], more[:, 1])]
        far = np.hypot(*core.bounds[2:]) + 4 * cell
        new = np.vstack([mid, more, pts[(np.hypot(a, b) <= far + 5 * cell) & ~out]])
        try:
            order, geoms = cells_of(area, new)
        except shapely.errors.GEOSException:  # two of the cells touch in one point, or nearly so
            continue
        here = np.hypot(*(new[order] - mouth.at).T) <= far  # the others lack a neighbor in this part of the mesh
        if any(g.geom_type != "Polygon" or sides(g, area) > MAX_SIDES for g in geoms[here]):
            continue
        if miss(geoms) < off:
            best, off = np.vstack([pts[~out], mid, more]), miss(geoms)
    return best


def build(poly: Polygon, cell: float, banks: list[tuple[np.ndarray, int]] = (), mouth: Optional[Mouth] = None, streams: Sequence[np.ndarray] = ()) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(perimeter corners, cell centers, what is still wrong). The area is smoothed to the cell size first. banks: the crests that faces lie on. mouth: where a breach needs larger cells.
    streams: the lines that rows of cells follow."""
    area = smooth(poly, cell)
    shapely.prepare(area)
    pts = grid(area, cell)
    if len(pts) < 4:
        raise ValueError(f"the flow area is too small for {cell:g} ft cells")
    pts, faces = along(area, pts, cell, banks)
    if len(streams):
        pts = follow(area, pts, cell, streams, faces)
    problems: list[str] = []
    for _ in range(8):
        problems = []
        order, geoms = cells_of(area, pts, 2.0 * cell, [*faces, *(LineString(s).buffer(cell) for s in streams)], bool(len(streams)))
        add, drop = [], []
        for i, g in zip(order, geoms):
            parts = [q for q in getattr(g, "geoms", [g]) if q.geom_type == "Polygon"]
            own = shapely.Point(pts[i])
            for q in parts:
                if not q.intersects(own) and q.area > 1e-6 * cell * cell:
                    add.append(q.representative_point().coords[0])  # a piece cut off from its center gets its own
            if sides(max(parts, key=lambda q: q.intersects(own)), area) > MAX_SIDES:
                drop.append(i)
        if not add and not drop:
            break
        problems = [f"{len(add)} split cells, {len(drop)} cells with too many sides"]
        keep = np.ones(len(pts), bool)
        keep[drop] = False
        pts = np.vstack([pts[keep], np.array(add).reshape(-1, 2)])
    if mouth is not None:
        pts = widened(area, cell, pts, faces, mouth)
    return np.array(area.exterior.coords)[:-1], pts, problems


def way(cells: np.ndarray, cell: float, line: np.ndarray, at: int, room) -> Optional[np.ndarray]:
    """The way along the faces between the cells that follows a line: its face points, from the first to the last one within `room` that lies on the line. It goes past the line's point
    number `at`, and is None where no faces lie on the line there.

    HEC-RAS lays the line of a structure on such a way. Where the line ends between two face points HEC-RAS goes on, along whatever faces come next, as far as the edge of the mesh, and
    then refuses the run ("has an error with the connection", "An error occurred while reading 2D bridge"). A line made of the face points themselves leaves it no choice."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra
    from scipy.spatial import cKDTree

    along = LineString(line)
    close = cells[shapely.distance(shapely.points(cells), along) <= 4.0 * cell]
    if len(close) < 4:
        return None
    p, k = shapely.get_coordinates(shapely.get_parts(shapely.voronoi_polygons(shapely.multipoints(close), only_edges=True)), return_index=True)
    a = np.flatnonzero(k[1:] == k[:-1])
    pairs = cKDTree(p).query_pairs(SHORT * cell, output_type="ndarray")
    n, who = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(p), len(p))), directed=False)
    q = np.column_stack([np.bincount(who, p[:, i], n) for i in (0, 1)]) / np.bincount(who, minlength=n)[:, None]
    off = shapely.distance(shapely.points(q), along) / cell
    fits = (off <= 0.3) & shapely.contains_xy(room, q[:, 0], q[:, 1])
    i, j = who[a], who[a + 1]
    keep = (i != j) & fits[i] & fits[j]
    i, j = i[keep], j[keep]
    middle = shapely.distance(shapely.points((q[i] + q[j]) / 2), along) / cell
    cost = np.hypot(*(q[i] - q[j]).T) * (1.0 + 100.0 * np.maximum(np.maximum(off[i], off[j]), middle) ** 2)
    faces = coo_matrix((cost, (i, j)), shape=(n, n)).tocsr()
    on = np.flatnonzero(fits & (off <= 0.12) & (np.bincount(np.r_[i, j], minlength=n) > 0))
    if not len(on):
        return None
    part = connected_components(faces, directed=False)[1]
    here = float(along.project(Point(line[at])))
    s = shapely.line_locate_point(along, shapely.points(q[on]))
    mine = part[on] == part[on[np.argmin(np.abs(s - here))]]
    on, s = on[mine], s[mine]
    first, last = on[np.argmin(s)], on[np.argmax(s)]
    if not s.min() < here < s.max():
        return None
    before = dijkstra(faces, directed=False, indices=first, return_predecessors=True)[1]
    steps = [last]
    while steps[-1] != first:
        steps.append(before[steps[-1]])
    path = q[np.array(steps[::-1])]
    for _ in range(2):  # no short face at the ends: HEC-RAS may have made one point of its two
        while len(path) > 2 and np.hypot(*(path[1] - path[0])) < 3 * SHORT * cell:
            path = path[1:]
        path = path[::-1]
    return path


def sides(cell: Polygon, area: Polygon) -> int:
    """Faces HEC-RAS gives a cell: one for each neighbour, and one for each stretch of the perimeter."""
    c = np.array(cell.exterior.coords)
    mid = (c[:-1] + c[1:]) / 2
    on_edge = shapely.distance(shapely.points(mid), area.exterior) < 1e-6 * max(1.0, np.ptp(c, axis=0).max())
    if not on_edge.any():
        return len(mid)
    runs = int(np.sum(on_edge & ~np.roll(on_edge, 1))) or 1
    return int((~on_edge).sum()) + runs
