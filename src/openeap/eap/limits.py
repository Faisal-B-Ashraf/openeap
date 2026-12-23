"""The flood line on the maps, made clear enough to read at map scale without changing what the model says.

HEC-RAS answers in depths on a grid. Its edge follows every pixel, runs around knolls a few feet wide and up ditches that
print as a smear. `smoothed` takes the pixels out of the line (hec/ras_read.py). `clean_limit` then draws it as one outline
down the valley, and holds to two rules: every building the model reaches or surrounds stays inside, and no other building
comes inside. Each piece it adds or takes away is kept, so that the engineer can lay them over the imagery."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

import numpy as np

SQFT = 43_560.0


@dataclass
class Clean:
    geom: Any  # lon/lat
    notes: list[str]
    changes: list[dict] = field(default_factory=list)  # {"what", "acres" (minus: taken away), "geometry" (lon/lat)}


def _parts(g) -> list:
    import shapely

    return [p for p in shapely.get_parts(shapely.make_valid(g) if not g.is_valid else g) if p.geom_type == "Polygon" and p.area > 0]


def _union(parts: Iterable):
    import shapely

    return shapely.union_all(list(parts))


def _round(g, by: float):
    return g.buffer(by, join_style="round")


def smoothed(geom, pixel_ft: float):
    """The outline of a grid without its steps: corners finer than two pixels are rounded, and no wet strip is lost."""
    r = pixel_ft
    shut = _round(_round(geom, r), -r)
    open_ = _round(_round(shut, -r), r)
    strips = [p for p in _parts(shut.difference(open_)) if p.area > 6 * r * r]  # not the rounded corners
    return _union([open_, *strips]).simplify(r / 3.0).buffer(0)


def clean_limit(geom, line: list, keep: Optional[list] = None, streets: Optional[list] = None, gap_ft: float = 25.0,
                patch_ac: float = 0.25, island_ac: Optional[float] = None, near_ft: float = 150.0, fed: Optional[list] = None) -> Clean:
    """One clear outline of a limit (shapely, lon/lat).

    - Dry islands are filled, up to island_ac (None: all). Whoever is on one is surrounded by water and counted as impacted.
    - Dry gaps under gap_ft are closed, except where that would take in a building the model neither reaches nor surrounds.
    - Wet strips under gap_ft and separate patches under patch_ac are left out, and so are ponds that lie more than near_ft
      from the flow path, except along the flow path, at a building and on a street, and where the river's flood is known to feed them (`fed`).

    line: the flow path; keep: the buildings (shapely, lon/lat); streets: the street centrelines (shapely, lon/lat)."""
    import shapely
    from shapely.geometry import LineString, Polygon

    from ..research.downstream import Frame
    from .impacts import filled

    c = geom.centroid
    fr = Frame(c.x, c.y)
    to_xy = lambda g: shapely.transform(g, lambda a: fr.xy(a))  # noqa: E731
    back = lambda g: shapely.transform(g, lambda a: fr.lonlat(a))  # noqa: E731
    model = _union(_parts(to_xy(geom)))
    if model.is_empty:
        return Clean(geom, [])
    feet = np.array([to_xy(g) for g in keep or []], dtype=object)
    path = LineString(fr.xy(line)) if len(line) >= 2 else None
    fixed = shapely.STRtree([*feet, *(to_xy(g) for g in streets or [])])
    wet = shapely.STRtree(feet)

    def at_something(parts: list) -> np.ndarray:
        """Which pieces touch a building or a street."""
        out = np.zeros(len(parts), bool)
        if parts and len(fixed.geometries):
            out[fixed.query(np.array(parts, dtype=object), predicate="intersects")[0]] = True
        return out

    def on_path(p) -> bool:
        """On the flow path, or a stretch of the stream beside it: the mapped path can be off the bed by some tens of feet."""
        if path is None or p.distance(path) > near_ft:
            return False
        s = [path.project(shapely.Point(q)) for q in np.asarray(p.exterior.coords)[:: max(len(p.exterior.coords) // 50, 1)]]
        return p.intersects(path) or (p.length > 20 * gap_ft and max(s) - min(s) > 0.3 * p.length)

    notes, changes = [], []

    def changed(what: str, parts: list, sign: int) -> float:
        parts = [p for p in parts if p.area > 100.0]  # not the rounded corners
        changes.extend({"what": what, "acres": round(sign * p.area / SQFT, 3), "geometry": back(p)} for p in parts)
        return sum(p.area for p in parts) / SQFT

    parts = _parts(model)
    # the buildings that are in the flood or surrounded by it, before the line is touched
    ring = filled(model)
    reached = np.zeros(len(feet), bool)
    if len(feet):
        reached[wet.query(ring, predicate="intersects")] = True
    dry = shapely.STRtree(feet[~reached])

    holes = [h for p in parts for h in (Polygon(r) for r in p.interiors) if island_ac is None or h.area <= island_ac * SQFT]
    if holes and (ac := changed("dry island filled", [q for h in holes for q in _parts(h.difference(model))], 1)):
        notes.append(f"filled {len(holes)} dry island{'s' if len(holes) > 1 else ''} ({ac:.1f} ac)")
    g = _union([model, *holes])

    r = gap_ft / 2.0
    if r > 0:
        add = [p for p in _parts(_round(_round(g, r), -r).difference(g)) if p.area > 1.0]
        if add and len(dry.geometries):
            bad = np.unique(dry.query(np.array(add, dtype=object), predicate="intersects")[0])
            add = [p for i, p in enumerate(add) if i not in set(bad.tolist())]
        while True:  # closing a gap can shut a ring around dry ground: fill it, unless a building the flood does not surround is there
            whole = _union([g, *add])
            new = [Polygon(q) for p in _parts(whole) for q in p.interiors]
            ends = [_round(h, 0.5) for h in new if len(dry.query(h, predicate="intersects"))]
            left = [p for p in add if not any(p.intersects(e) for e in ends)]
            if len(left) == len(add):
                break
            add = left
        whole = _union([whole, *(h for h in new if island_ac is None or h.area <= island_ac * SQFT)])
        ac = changed("dry gap closed", _parts(whole.difference(g)), 1)
        if ac > 0.05:
            notes.append(f"closed dry gaps under {gap_ft:g} ft (+{ac:.1f} ac)")
        g = whole

    # ponds the river does not feed
    parts = _parts(g)
    far = np.array([path is not None and p.distance(path) > near_ft for p in parts])
    if far.any() and not far.all():  # all of them: a different line, so nothing can be said
        drop = far & ~at_something(parts)
        if fed:  # backwater behind a road, joined to the river through a gap too narrow to draw
            hit = shapely.STRtree(np.array(parts, dtype=object)).query(np.array([to_xy(q).buffer(-1.0) for q in fed], dtype=object), predicate="intersects")[1]
            drop[np.unique(hit)] = False
        if ac := changed("pond off the flow path", [p for p, d in zip(parts, drop) if d], -1):
            notes.append(f"left out ponds away from the flow path that the river does not feed ({ac:.1f} ac)" if fed is not None else
                         f"dropped ponds not connected to the flow path ({ac:.1f} ac)")
        g = _union([p for p, d in zip(parts, drop) if not d])

    if r > 0:
        wide = _parts(_round(_round(g, -r), r))
        thin = _parts(g.difference(_union(wide)))
        stay = at_something(thin) | np.array([on_path(p) for p in thin], bool)
        if thin:  # a strip that joins two wet areas stays, and so does the edge of an island that is not filled
            i, j = shapely.STRtree(wide).query(np.array(thin, dtype=object), predicate="dwithin", distance=0.05)
            stay |= np.bincount(i, minlength=len(thin)) > 1
            rings = _union(Polygon(q).exterior for p in _parts(g) for q in p.interiors)
            stay |= np.array([not rings.is_empty and p.distance(rings) < 0.05 for p in thin])
        gone = [p for p, s in zip(thin, stay) if not s]
        if gone:
            g = g.difference(_union([_round(p, 0.01) for p in gone]))
            ac = changed("wet strip left out", gone, -1)
            if ac > 0.05:
                notes.append(f"left out wet strips under {gap_ft:g} ft wide, none at a building or a street (-{ac:.1f} ac)")
    parts = _parts(g)
    small = np.array([p.area < patch_ac * SQFT and not on_path(p) for p in parts], bool) & ~at_something(parts)
    if small.any() and not small.all():
        ac = changed("small wet patch left out", [p for p, s in zip(parts, small) if s], -1)
        if ac > 0.05:
            notes.append(f"left out separate wet patches under {patch_ac:g} ac, none at a building or a street (-{ac:.1f} ac)")
        parts = [p for p, s in zip(parts, small) if not s]
    out = _union(parts)

    def same(q) -> bool:
        now = np.zeros(len(feet), bool)
        if len(feet):
            now[wet.query(filled(q), predicate="intersects")] = True
        return bool((now == reached).all())

    lighter = _union(_parts(out.simplify(1.0)))
    if same(lighter):
        out = lighter
    elif not same(out):  # never at the price of a building: the model's own line, with its islands filled
        return Clean(back(ring if island_ac is None else _union(_parts(model))),
                     ["the line is the model's own: a cleaner one would have changed which buildings are inside"])
    return Clean(back(out), notes, changes)


__all__ = ["Clean", "clean_limit", "smoothed"]
