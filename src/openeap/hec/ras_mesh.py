"""The 2D mesh: cell centers on a regular grid inside the flow area and in pairs along road banks, checked by the rules HEC-RAS applies.

HEC-RAS turns the centers into cells (Voronoi polygons cut at the perimeter) and refuses a mesh where a cell is in two
pieces, holds no center or has more than eight sides. The same construction is made here first and mended, so that the
model computes without anyone repairing a mesh by hand.
"""

from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import Polygon

MAX_SIDES = 8


def smooth(poly: Polygon, cell: float) -> Polygon:
    """The flow area without notches and spikes narrower than a cell, in few corners."""
    g = poly.buffer(1.5 * cell, join_style="round").buffer(-3.0 * cell).buffer(1.5 * cell)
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
    inner = poly.buffer(-clear * cell)
    shapely.prepare(inner)
    return p[shapely.contains_xy(inner, p[:, 0], p[:, 1])]


def along(poly: Polygon, pts: np.ndarray, cell: float, banks: list[tuple[np.ndarray, int]], clear: float = 0.35) -> tuple[np.ndarray, list]:
    """The centers with pairs of them along each bank in place of those near it, and the stretches of the banks that now have faces on them."""
    from .banks import pairs

    inner = poly.buffer(-clear * cell)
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


def cells_of(poly: Polygon, pts: np.ndarray, edge_only: float = 0.0, faces: list = ()) -> tuple[np.ndarray, np.ndarray]:
    """(index of the center, its cell cut at the perimeter). edge_only: only cells whose center is that near the edge or one of the faces."""
    vor = shapely.get_parts(shapely.voronoi_polygons(shapely.multipoints(pts), extend_to=poly.buffer(10 * np.sqrt(poly.area))))
    tree = shapely.STRtree(vor)
    who, cell = tree.query(shapely.points(pts), predicate="intersects")
    first = np.unique(who, return_index=True)[1]
    order, geoms = who[first], vor[cell[first]]
    if edge_only:
        near = shapely.distance(shapely.points(pts[order]), shapely.union_all([poly.exterior, *faces])) <= edge_only
        order, geoms = order[near], geoms[near]
    return order, shapely.intersection(geoms, poly)


def build(poly: Polygon, cell: float, banks: list[tuple[np.ndarray, int]] = ()) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(perimeter corners, cell centers, what is still wrong). The area is smoothed to the cell size first. banks: the crests that faces lie on."""
    area = smooth(poly, cell)
    shapely.prepare(area)
    pts = grid(area, cell)
    if len(pts) < 4:
        raise ValueError(f"the flow area is too small for {cell:g} ft cells")
    pts, faces = along(area, pts, cell, banks)
    problems: list[str] = []
    for _ in range(8):
        problems = []
        order, geoms = cells_of(area, pts, 2.0 * cell, faces)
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
    return np.array(area.exterior.coords)[:-1], pts, problems


def sides(cell: Polygon, area: Polygon) -> int:
    """Faces HEC-RAS gives a cell: one for each neighbour, and one for each stretch of the perimeter."""
    c = np.array(cell.exterior.coords)
    mid = (c[:-1] + c[1:]) / 2
    on_edge = shapely.distance(shapely.points(mid), area.exterior) < 1e-6 * max(1.0, np.ptp(c, axis=0).max())
    if not on_edge.any():
        return len(mid)
    runs = int(np.sum(on_edge & ~np.roll(on_edge, 1))) or 1
    return int((~on_edge).sum()) + runs
