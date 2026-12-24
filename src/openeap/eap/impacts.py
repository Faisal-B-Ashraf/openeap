"""Which properties a breach flood reaches, and which it cuts off.

Two questions, asked of every building near the flood, for each breach limit separately:

1. Is it **impacted**? Yes when the building's footprint touches the limit, or stands on dry ground the flood
   surrounds. There is no depth threshold: the limit itself is the ground where the depth is over 0.1 ft.
2. If it stays dry, is its **access cut off**? Yes when no open road comes within 150 ft of it. A road is closed
   where it lies inside the limit, bridges and culverts included (a bridge the engineer has checked can be set
   open). A dry road is open only if it still connects to a road that leaves the mapped area: a dry street whose
   only way out is under water is cut off, and so are the homes on it. The 150 ft is the fire apparatus access
   distance of the International Fire Code, Section 503.1.1. The edge of the flood and the road lines are both
   approximate, so the roads are tested twice: with the flood as drawn, and with its edge pulled back by that
   uncertainty. Road lines that stop a few feet short of another road are tested both ways too, joined and apart.
   A home that loses its way out only on the worse assumption is listed to check by hand, not marked cut off.

The buildings are then grouped by property (the tax parcel they stand on, else the street address), numbered down
the river, and each property gets one outline around its buildings, in one colour for impacted and another for cut
off. A property with any impacted building is impacted, and takes the worst case of its buildings.

Buildings are FEMA USA Structures footprints and roads are Census TIGER/Line, both fetched by research
(research/access.py). Owner names are never kept. Everything here is geometry on a local plane in feet; nothing
is fetched.
"""

from __future__ import annotations

import copy
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from ..research.downstream import FT_PER_MI, Frame, _stations, project as project_to_line
from ..shapes import shrunk

REACH_FT = 150.0  # IFC 503.1.1: a fire apparatus access road within 150 ft of all parts of the building
PAD_FT = 20.0  # the outline stands this far off the buildings, less where a neighbour is closer
GAP_FT = 100.0  # buildings of one property closer than this share one piece of outline
LOT_SETBACK_FT = 5.0  # and the outline stays this far inside the lot line
SNAP_FT = 2.0  # road ends this close are the same junction
EXIT_FT = 50.0  # a road this close to the edge of the mapped area leaves it
DRIVEWAY_FT = 2000.0  # look this far for the road a long driveway leads to
LINE_TOL_FT = 25.0  # how far off a TIGER road line can be: Census metadata reports RMSEs of 4.5 to 7.3 m against GPS
JOIN_FT = 2 * LINE_TOL_FT  # a road that ends this close to another may join it: each line can be off by the tolerance
CHECK_FT = 300.0  # an engineer's check applies to the building or closed road within this distance
FREEWAY, RAMP = "S1100", "S1630"  # TIGER: limited-access highway, ramp
NOT_BREACH = {"sdf_no_breach"}
ROAD_FINDINGS = {"bridge_open", "road_joins", "road_ends"}  # an engineer's check of a road; the others are of a building

STATUS_COLOR = {"impacted": "#ff00e5", "access": "#00e676"}
STATUS_LABEL = {"impacted": "Impacted property", "access": "Dry, but access cut off"}


class _Sets:
    """Disjoint sets over 0..n-1."""

    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, i: int) -> int:
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def join(self, i: int, j: int) -> None:
        a, b = self.find(i), self.find(j)
        if a != b:
            self.p[max(a, b)] = min(a, b)

    def labels(self) -> np.ndarray:
        return np.array([self.find(i) for i in range(len(self.p))], int)


def filled(geom):
    """The limit with its dry islands filled: ground inside it has water all around."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    return unary_union([Polygon(g.exterior) for g in getattr(geom, "geoms", [geom]) if not g.is_empty])


def pulled_back(full, tol_ft: float, river=None):
    """The part of the limit that stays under water if its edge is up to tol_ft too far out. Reaches narrower than
    twice that (a backwater up a side stream) are kept whole, and so is the river line itself, so that a road across
    them stays closed."""
    import shapely

    core = shrunk(full, tol_ft)
    thin = full.difference(core.buffer(tol_ft + 0.5))
    keep = [g for g in shapely.get_parts(thin) if g.area > 4 * tol_ft**2]  # not the clipped corners
    if river is not None:
        keep.append(river.buffer(2.0).intersection(full))
    return shapely.union_all([core, *keep]).buffer(0)


# ------------------------------------------------------------------ roads

@dataclass
class Closure:
    """The road network with one flood on it. Lines are in the local plane."""
    open: np.ndarray  # dry, and still connected to a road that leaves the mapped area
    cut: np.ndarray  # dry, but cut off
    closed: np.ndarray  # under water
    unknown: np.ndarray  # not connected to the network in the data even before the flood
    highways: Any = None  # the ground of the limited-access highways

    def streets(self) -> "Closure":
        """Without the limited-access highways: no driveway opens onto one."""
        import shapely

        if self.highways is None:
            return self
        return Closure(*(v[~shapely.covered_by(v, self.highways)] if len(v) else v
                         for v in (self.open, self.cut, self.closed, self.unknown)))


class RoadNetwork:
    """Public and private roads from TIGER as a graph. Roads meet where their lines meet, except that a
    limited-access highway connects only through its ramps and its ends."""

    def __init__(self, roads: list[dict], area_xy, fr: Frame):
        import shapely
        from shapely.geometry import LineString

        lines, self.names, kinds = [], [], []
        for r in roads:
            xy = fr.xy(r["coords"])
            if len(xy) < 2 or not np.hypot(*np.ptp(xy, axis=0)) > 0:
                continue
            lines.append(LineString(xy))
            self.names.append(r.get("name") or "")
            kinds.append(r.get("mtfcc") or "")
        self.lines = np.array(lines, dtype=object)
        self.area = area_xy
        self._kinds = np.array(kinds, dtype=object)
        free = self.lines[self._kinds == FREEWAY] if len(self.lines) else self.lines
        self._highways = shapely.union_all(free).buffer(1.5) if len(free) else None
        if self._highways is not None:
            shapely.prepare(self._highways)
        self._joins: list = []
        self._build()
        self._joins = self.gaps(SNAP_FT)  # an end that misses the side of another road by a hair
        if self._joins:
            self._build()
        # a street the data leave on its own does join the others somewhere: across its small gaps
        alone = self.edges[~self._known] if len(self.edges) else self.edges
        if len(alone):
            links = [g for g in self.gaps() if shapely.dwithin(alone, shapely.get_point(g, 0), 1.0).any()]
            if links:
                self._joins = [*self._joins, *links]
                self._build()

    def joined(self, links: list) -> "RoadNetwork":
        """The same roads with these gaps closed."""
        if not len(links):
            return self
        out = copy.copy(self)
        out._joins = [*self._joins, *links]
        out._build()
        return out

    def gaps(self, reach: float = JOIN_FT, near=None) -> list:
        """Straight links from each dead end to the other roads within reach. Limited-access highways are left out: a
        street that ends beside one does not join it. near: only dead ends within CHECK_FT of this point."""
        import shapely

        e = self._streets
        if not len(e):
            return []
        ends = np.concatenate([shapely.get_point(e, 0), shapely.get_point(e, -1)])
        own = np.concatenate([np.arange(len(e)), np.arange(len(e))])
        i, _ = shapely.STRtree(ends).query(ends, predicate="dwithin", distance=1e-3)
        dead = np.nonzero(np.bincount(i, minlength=len(ends)) == 1)[0]
        if near is not None and len(dead):
            dead = dead[shapely.distance(ends[dead], near) <= CHECK_FT]
        if not len(dead):
            return []
        i, j = shapely.STRtree(e).query(ends[dead], predicate="dwithin", distance=reach)
        k = own[dead[i]] != j
        links = shapely.shortest_line(ends[dead[i[k]]], e[j[k]])
        return list(links[shapely.length(links) > 0])

    def _build(self) -> None:
        import shapely

        kinds, edges = self._kinds, []
        self._ends = np.array([], dtype=object)
        self._streets = np.array([], dtype=object)  # everything but the limited-access highways, before clipping
        if len(self.lines):
            free = kinds == FREEWAY
            for sel in ([free | (kinds == RAMP)] if free.any() else []) + [~free]:
                if sel.any():  # noded where lines meet
                    street = not (sel & free).any()
                    use = [*self.lines[sel], *(self._joins if street else [])]
                    g = shapely.union_all(np.array(use, dtype=object), grid_size=0.5)
                    parts = [e for e in shapely.get_parts(g) if e.length > 0]
                    edges += parts
                    if street:
                        self._streets = np.array(parts, dtype=object)
            if free.any():
                self._ends = shapely.points(np.vstack([[c[0], c[-1]] for c in
                                                       (np.asarray(x.coords) for x in self.lines[free])]))
        e = np.array(edges, dtype=object)
        if len(e):
            shapely.prepare(self.area)
            e = shapely.get_parts(shapely.intersection(e, self.area))
            e = e[(shapely.get_type_id(e) == 1) & (shapely.length(e) > 0)]
        self.edges = e
        self._known = self._connected(e) if len(e) else np.zeros(0, bool)  # before the flood
        self._tree = shapely.STRtree(self.lines) if len(self.lines) else None

    def _connected(self, pieces: np.ndarray) -> np.ndarray:
        """True for each piece whose connected group leaves the mapped area."""
        import shapely

        n = len(pieces)
        ends = np.concatenate([shapely.get_point(pieces, 0), shapely.get_point(pieces, -1)])
        own = np.concatenate([np.arange(n), np.arange(n)])
        s = _Sets(n)
        i, j = shapely.STRtree(ends).query(ends, predicate="dwithin", distance=SNAP_FT)
        for a, b in zip(own[i[i < j]], own[j[i < j]]):
            s.join(int(a), int(b))
        if len(self._ends):  # where a limited-access highway ends on another road
            i, j = shapely.STRtree(pieces).query(self._ends, predicate="dwithin", distance=SNAP_FT)
            first: dict[int, int] = {}
            for a, b in zip(i, j):
                s.join(first.setdefault(int(a), int(b)), int(b))
        lab = s.labels()
        out = shapely.dwithin(pieces, shapely.boundary(self.area), EXIT_FT)
        return np.isin(lab, np.unique(lab[out]))

    def close(self, flood_xy, open_at: Optional[list] = None) -> Closure:
        """The network with the flood on it; closed stretches near an `open_at` point (a bridge deck the engineer
        found above the water) stay open."""
        import shapely

        none = np.array([], dtype=object)
        if not len(self.edges):
            return Closure(none, none, none, none)
        shapely.prepare(flood_xy)
        hit = shapely.intersects(self.edges, flood_xy)

        def parts(arr, known):
            g, idx = shapely.get_parts(arr, return_index=True)
            ok = (shapely.get_type_id(g) == 1) & (shapely.length(g) > 0.5)
            return g[ok], known[idx[ok]]

        wet, wet_known = parts(shapely.intersection(self.edges[hit], flood_xy), self._known[hit])
        dry, dry_known = parts(shapely.difference(self.edges[hit], flood_xy), self._known[hit])
        pieces = np.concatenate([self.edges[~hit], dry])
        known = np.concatenate([self._known[~hit], dry_known])
        if open_at and len(wet):
            keep = np.zeros(len(wet), bool)
            for p in open_at:
                d = shapely.distance(wet, p)
                if d.min() <= CHECK_FT:
                    keep |= d <= d.min() + 1.0
            pieces = np.concatenate([pieces, wet[keep]])
            known = np.concatenate([known, wet_known[keep]])
            wet = wet[~keep]
        way_out = self._connected(pieces) if len(pieces) else np.zeros(0, bool)
        return Closure(pieces[way_out & known], pieces[~way_out & known], wet, pieces[~known], self._highways)

    def name_at(self, point) -> str:
        """What the street at this point is called."""
        import shapely

        d = shapely.distance(self.lines, point)
        d[self._kinds == FREEWAY] = np.inf
        k = int(np.argmin(d))
        return self.names[k] or ("a ramp" if self._kinds[k] == RAMP else "an unnamed road")

    def name_near(self, geom) -> str:
        """The name of the named road nearest to a geometry."""
        import shapely

        if self._tree is None:
            return ""
        idx = self._tree.query(geom, predicate="dwithin", distance=DRIVEWAY_FT)
        named = [k for k in idx if self.names[k]]
        return self.names[min(named, key=lambda k: shapely.distance(self.lines[k], geom))] if named else ""


def access(buildings: np.ndarray, dry: np.ndarray, net: Closure, flood_xy, high=None) -> tuple[list[str], list[str]]:
    """For each building that is dry: "" (an open road within reach), "under water" or "cut off" (why there is
    none). The second list holds the buildings to check by hand, with the reason: no road at all within reach (a
    long driveway), and the nearest road is closed, or the way to it crosses the flood. high: the roads known to stand
    above the water although the limit is drawn over them."""
    import shapely

    n, net = len(buildings), net.streets()
    out, check = [""] * n, [""] * n
    if not n or not (len(net.open) or len(net.cut) or len(net.closed)):
        return out, check
    trees = {k: (shapely.STRtree(v), v) for k, v in (("open", net.open), ("cut", net.cut), ("closed", net.closed),
                                                     ("unknown", net.unknown)) if len(v)}

    def near(kind, g, d):
        if kind not in trees:
            return np.array([], dtype=object)
        t, v = trees[kind]
        return v[t.query(g, predicate="dwithin", distance=d)]

    def gap(lines, g):
        return float(shapely.distance(lines, g).min()) if len(lines) else math.inf

    for i in np.nonzero(dry)[0]:
        g = buildings[i]
        cand = near("open", g, REACH_FT)
        if len(cand):
            way = shapely.shortest_line(g, cand)
            ok = ~shapely.intersects(way, flood_xy)
            if high is not None:  # from a dry building to a road on high ground
                ok |= shapely.dwithin(shapely.get_point(way, -1), high, 1.0)
            if ok.any():
                continue
        c, w = gap(near("cut", g, REACH_FT), g), gap(near("closed", g, REACH_FT), g)
        if min(c, w) < math.inf:
            out[i] = "under water" if w <= c else "cut off"
        elif len(cand):  # an open road within reach, but the flood lies between
            out[i] = "under water"
        elif not len(near("unknown", g, REACH_FT)):  # a long driveway: which road does it lead to?
            o, c, w = (gap(near(k, g, DRIVEWAY_FT), g) for k in ("open", "cut", "closed"))
            if min(o, c, w) == math.inf:
                continue
            if min(c, w) < o:
                check[i] = "nearest road is " + ("under water" if w <= c else "cut off")
            else:
                roads = near("open", g, DRIVEWAY_FT)
                k = int(np.argmin(shapely.distance(roads, g)))
                if shapely.intersects(shapely.shortest_line(g, roads[k]), flood_xy):
                    check[i] = "the way to the nearest road crosses the flood"
    return out, check


# ------------------------------------------------------------------ properties

_ID_KEY = re.compile(r"PRINT_?KEY|SBL|PARCEL|ACCT|TAX_?ID|TAX_?MAP|\bPIN\b|GPIN|APN", re.I)
_ADDR_KEY = re.compile(r"ADDR|SITUS|LOC_?ST", re.I)


def _prop(props: dict, key: re.Pattern) -> str:
    for k, v in props.items():
        if key.search(k) and v not in (None, "") and str(v).strip():
            return re.sub(r"\s+", " ", str(v)).strip()
    return ""


def _parcel_table(parcels: Optional[dict], fr: Frame) -> tuple[np.ndarray, list[dict]]:
    import shapely
    from shapely.geometry import shape

    geoms, rows = [], []
    for f in (parcels or {}).get("features") or []:
        if not f.get("geometry"):
            continue
        g = shapely.transform(shape(f["geometry"]), lambda a: fr.xy(a))
        if g.geom_type not in ("Polygon", "MultiPolygon") or g.is_empty:
            continue
        geoms.append(g if g.is_valid else shapely.make_valid(g))
        p = f.get("properties") or {}
        rows.append({"parcel": _prop({k: v for k, v in p.items() if not _ADDR_KEY.search(k)}, _ID_KEY),
                     "addr": _prop(p, _ADDR_KEY)})
    return np.array(geoms, dtype=object), rows


def group_by_property(footprints: np.ndarray, attrs: list[dict], parcels: Optional[dict], fr: Frame
                      ) -> tuple[np.ndarray, dict[int, dict]]:
    """(property label of each building, {label: {"parcels", "addr", "lot"}}). A property is the tax parcel the
    building stands on; adjoining parcels with one address are one property. Off any parcel, buildings with the
    same street address within 500 ft of each other are one property, and the rest stand alone."""
    import shapely

    n = len(footprints)
    lots, rows = _parcel_table(parcels, fr)
    s = _Sets(n)
    on = np.full(n, -1)
    if len(lots) and n:
        pts = shapely.point_on_surface(footprints)
        i, j = shapely.STRtree(lots).query(pts, predicate="intersects")
        area = shapely.area(lots)
        for a, b in zip(i, j):  # the smallest lot that holds it (stacked condominium lots, easements)
            if on[a] < 0 or area[b] < area[on[a]]:
                on[a] = b
        by_lot: dict[int, int] = {}
        for k in range(n):
            if on[k] >= 0:
                s.join(k, by_lot.setdefault(int(on[k]), k))
        named: dict[str, list[int]] = {}
        for b in by_lot:
            a = rows[b]["addr"].upper()
            if re.match(r"^\s*\d", a) and not re.match(r"^0+\s", a):  # a real house number
                named.setdefault(a, []).append(b)
        for same in named.values():
            for x in range(len(same)):
                for y in range(x + 1, len(same)):
                    if shapely.dwithin(lots[same[x]], lots[same[y]], 2.0):
                        s.join(by_lot[same[x]], by_lot[same[y]])
    streets: dict[tuple, list[int]] = {}
    for k in range(n):
        a = str(attrs[k].get("addr") or "").strip().upper()
        if on[k] < 0 and re.match(r"^\d", a):
            streets.setdefault((a, str(attrs[k].get("city") or "").upper()), []).append(k)
    for same in streets.values():
        for x in range(len(same)):
            for y in range(x + 1, len(same)):
                if shapely.distance(footprints[same[x]], footprints[same[y]]) <= 500.0:
                    s.join(same[x], same[y])
    lab = s.labels()
    info: dict[int, dict] = {}
    for g in np.unique(lab):
        ks = np.nonzero(lab == g)[0]
        lot_ids = sorted({int(on[k]) for k in ks if on[k] >= 0})
        ids = [rows[b]["parcel"] for b in lot_ids if rows[b]["parcel"]]
        addr = next((rows[b]["addr"] for b in lot_ids if re.search(r"[A-Za-z]", rows[b]["addr"])), "")
        addr = addr or next((str(attrs[k]["addr"]).strip() for k in ks if attrs[k].get("addr")), "")
        info[int(g)] = {"parcels": list(dict.fromkeys(ids)), "addr": addr,
                        "city": next((str(attrs[k]["city"]).strip() for k in ks if attrs[k].get("city")), ""),
                        "lot": shapely.union_all(lots[lot_ids]) if lot_ids else None}
    return lab, info


def outline(own: np.ndarray, hit: np.ndarray, others, lot):
    """One outline around a property's buildings: a piece for each cluster of them that has an affected building
    (`hit`), kept off the neighbours' buildings (`others`, an STRtree or None) and inside the lot line."""
    import shapely

    s = _Sets(len(own))
    for a in range(len(own)):
        for b in range(a + 1, len(own)):
            if shapely.distance(own[a], own[b]) <= GAP_FT:
                s.join(a, b)
    lab = s.labels()
    pieces = []
    for c in np.unique(lab):
        ks = lab == c
        if not hit[ks].any():
            continue
        body = shapely.union_all(own[ks])
        pad = PAD_FT
        if others is not None:
            _, d = others.query_nearest(body, max_distance=2 * PAD_FT + 10, return_distance=True)
            if len(d):
                pad = float(np.clip(d.min() / 2.0 - 1.0, 2.0, PAD_FT))
        g = shrunk(body.buffer(GAP_FT / 2 + pad, join_style="mitre", mitre_limit=1.5), GAP_FT / 2, join_style="mitre")
        if pad < PAD_FT:  # joining the cluster must not reach round a neighbour either
            g = g.intersection(body.buffer(PAD_FT))
        if lot is not None:
            g = shapely.union(shapely.intersection(g, shrunk(lot, LOT_SETBACK_FT)), body.buffer(2.0, join_style="mitre"))
        g = shapely.union_all([p for p in shapely.get_parts(g) if p.intersects(body)])
        pieces.append(g)
    return shapely.simplify(shapely.union_all(pieces), 1.0)


def bridge_decks(feet: np.ndarray, attrs: list[dict], roads: list[dict], river, fr: Frame) -> np.ndarray:
    """Which footprints are the deck of a bridge that the building data took for a house: a road runs along it from end to end, the river passes under it, and
    the data have no address and no people there. Where they do name a use (some call every footprint residential), it must also be long and narrow. True for each."""
    import shapely

    out = np.zeros(len(feet), bool)
    if river is None or not roads or not len(feet):
        return out
    at = np.nonzero(shapely.intersects(feet, river))[0]
    if not len(at):
        return out
    lines = np.array([shapely.LineString(fr.xy(r["coords"])) for r in roads], dtype=object)
    tree = shapely.STRtree(lines)
    for i in at:
        if attrs[i].get("pop") or attrs[i].get("addr"):
            continue  # somebody may live there
        sides = np.hypot(*np.diff(shapely.get_coordinates(shapely.minimum_rotated_rectangle(feet[i])), axis=0).T)
        long_side, named = float(sides.max()), str(attrs[i].get("occ") or "Unclassified") != "Unclassified"
        along = max((lines[k].intersection(feet[i]).length for k in tree.query(feet[i])), default=0.0)
        out[i] = along >= 0.9 * long_side and long_side >= 100.0 and long_side >= 3.0 * sides.min() if named else along >= 0.7 * long_side
    return out


# ------------------------------------------------------------------ all together

@dataclass
class Impacts:
    """What the flood does to the properties around it; geometries as GeoJSON in lon/lat."""
    properties: list[dict] = field(default_factory=list)
    structures: list[dict] = field(default_factory=list)  # impacted or cut-off buildings
    roads_closed: dict[str, dict] = field(default_factory=dict)  # limit id -> MultiLineString under water
    roads_cut: dict[str, dict] = field(default_factory=dict)  # limit id -> dry roads with no way out
    review: list[dict] = field(default_factory=list)  # to check by hand: kind "driveway" or "edge"
    cases: list[str] = field(default_factory=list)
    screening: bool = False
    has_roads: bool = True
    uncovered_ac: float = 0.0  # flooded area outside the area research looked at
    notes: list[str] = field(default_factory=list)
    decks: list[tuple[float, float]] = field(default_factory=list)  # "buildings" left out as bridge decks (lon, lat)

    def count(self, status: str) -> int:
        return sum(1 for p in self.properties if p["status"] == status)

    def n_structures(self, status: str) -> int:
        return sum(1 for b in self.structures if b["status"] == status)

    def people(self) -> int:
        return sum(p["people"] or 0 for p in self.properties if p["status"] == "impacted")

    def summary(self) -> str:
        n, m = self.count("impacted"), self.count("access")
        bits = [f"{n} impacted {'property' if n == 1 else 'properties'} ({self.n_structures('impacted')} buildings"
                + (f", about {self.people():,} people" if self.people() else "") + ")"]
        if self.has_roads:
            bits.append(f"{m} more stay{'s' if m == 1 else ''} dry but lose{'s' if m == 1 else ''} road access "
                        f"({self.n_structures('access')} buildings)")
        return "; ".join(bits)

    def to_check(self, kind: str) -> list[dict]:
        return [r for r in self.review if r["kind"] == kind]


def assess(footprints: list[dict], limits: dict[str, Any], roads: list[dict], area: Optional[dict],
           parcels: Optional[dict], line: list, dam: tuple[float, float], checks: Optional[list[dict]] = None,
           screening: bool = False, zone: Optional[dict] = None, edge_ft: float = 0.0,
           high_roads: Optional[list] = None) -> Impacts:
    """Judge every building against every breach limit.

    footprints: {"geometry" (GeoJSON polygon), "id", "addr", "city", "occ", "pop", "above": True for a building known
    to stand above the water although the limit is drawn over it}; limits: {limit id: shapely
    geometry in lon/lat}; roads: {"name", "mtfcc", "coords"} inside `area` (GeoJSON polygon: where the roads were
    fetched); parcels: FeatureCollection or None; checks: the engineer's field checks (project.yaml,
    mapping.access_checks); zone: where the footprints were fetched; edge_ft: the margin the limits are drawn with past
    the computed edge of the water; high_roads: road lines (lon/lat) known to stand above the water although the limit
    is drawn over them."""
    import shapely
    from shapely.geometry import mapping, shape

    fr = Frame(*dam)
    to_xy = lambda g: shapely.transform(g, lambda a: fr.xy(a))  # noqa: E731
    back = lambda g: json.loads(json.dumps(mapping(shapely.transform(g, lambda a: np.round(fr.lonlat(a), 7)))))  # noqa: E731
    out = Impacts(screening=screening, has_roads=bool(roads and area))
    limits = {k: v for k, v in limits.items() if k not in NOT_BREACH}
    out.cases = list(limits)
    if not limits:
        return out
    feet, attrs = [], []
    for f in footprints:
        g = to_xy(shape(f["geometry"]))
        g = g if g.is_valid else shapely.make_valid(g)
        if g.is_empty or not g.area > 0:
            continue
        feet.append(g)
        attrs.append(f)
    feet = np.array(feet, dtype=object)
    river = shapely.LineString(fr.xy(line)) if len(line) > 1 else None
    deck = bridge_decks(feet, attrs, roads, river, fr)
    if deck.any():
        out.decks = [tuple(np.round(fr.lonlat([shapely.get_coordinates(shapely.centroid(g))[0]])[0], 6).tolist()) for g in feet[deck]]
        feet, attrs = feet[~deck], [a for a, d in zip(attrs, deck) if not d]
    n = len(feet)
    wet = {sid: to_xy(g).buffer(0) for sid, g in limits.items()}
    if zone is not None:
        z = to_xy(shape(zone))
        out.uncovered_ac = round(max(float(w.difference(z).area) for w in wet.values()) / 43_560.0, 1)
    if not n:
        return out
    chk = [(shapely.Point(*fr.xy([(c["longitude"], c["latitude"])])[0]), c["finding"]) for c in checks or []]
    net = RoadNetwork(roads, to_xy(shape(area)), fr) if out.has_roads else None
    above = np.array([bool(f.get("above")) for f in attrs])
    links: list = []  # where the road data stop short of another road
    if net is not None:
        for p, what in chk:  # the engineer's word on a gap
            if what == "road_joins":
                got = net.gaps(CHECK_FT, near=p)
                net = net.joined([min(got, key=p.distance)] if got else [])
        links = net.gaps()
        links = [g for g in links if not any(what == "road_ends" and p.distance(g) <= CHECK_FT for p, what in chk)]
    loose = net.joined(links) if net is not None else None
    high = shapely.union_all([shapely.LineString(fr.xy(c)).buffer(3.0) for c in high_roads]) if high_roads else None
    reached: list[list[str]] = [[] for _ in range(n)]
    ringed: list[list[str]] = [[] for _ in range(n)]
    cut: list[dict[str, str]] = [{} for _ in range(n)]
    check: list[dict[str, tuple[str, str]]] = [{} for _ in range(n)]  # limit id -> (kind, reason)
    for sid, w in wet.items():
        full = filled(w)
        shapely.prepare(full)
        shapely.prepare(w)
        inside = shapely.intersects(feet, full) & ~above
        touch = shapely.intersects(feet, w)
        for i in np.nonzero(inside)[0]:
            reached[i].append(sid)
            if not touch[i]:
                ringed[i].append(sid)
        if net is None:
            continue
        decks = [p for p, what in chk if what == "bridge_open"]
        core = pulled_back(full, edge_ft + LINE_TOL_FT, river)
        shapely.prepare(core)
        cl = net.close(full if high is None else full.difference(high), decks)
        sure = net.close(core if high is None else core.difference(high), decks)
        best = loose.close(core if high is None else core.difference(high), decks) if links else sure
        lost = cl.cut
        for other in (sure, best):  # a road with no way out on every assumption
            if len(lost):
                mid = shapely.line_interpolate_point(lost, 0.5, normalized=True)
                both = (np.unique(shapely.STRtree(other.cut).query(mid, predicate="dwithin", distance=1.0)[0])
                        if len(other.cut) else [])
                lost = lost[np.asarray(both, int)]
        for v, store in ((cl.closed, out.roads_closed), (lost, out.roads_cut)):
            if len(v):
                store[sid] = back(shapely.multilinestrings(v))
        why, look = access(feet, ~inside & ~above, cl, full, high)
        # a building known to be above the water is judged by the water, not by the margin it stands in
        why2, look2 = access(feet, np.array([bool(w) for w in why]) | above, sure, core, high)
        why3, look3 = access(feet, np.array([bool(w) for w in why2]), best, core, high) if links else (why2, look2)
        way = _links_out(links, sure) if links else []
        for i in range(n):
            if above[i]:
                why[i], look[i] = why2[i], look2[i]
            if why[i] and why2[i] and not why3[i] and not look3[i] and way:
                g = min(way, key=lambda q: shapely.distance(q, feet[i]))
                check[i][sid] = ("gap", _gap_words(g, net, fr))
            elif why[i] and (why2[i] or look2[i]):
                cut[i][sid] = why[i]
            elif why[i]:
                check[i][sid] = ("edge", "the road is closed only if the flood reaches its drawn edge")
            elif look[i]:
                check[i][sid] = ("driveway", look[i])
    for p, what in chk:  # the engineer's word on a building stands
        if what in ROAD_FINDINGS:
            continue
        d = shapely.distance(feet, p)
        i = int(np.argmin(d))
        if d[i] <= CHECK_FT:
            check[i] = {}
            cut[i] = {} if what == "not_cut_off" else {s: "checked by the engineer" for s in wet if s not in reached[i]}
    # a building any breach reaches is impacted, never also cut off
    cut = [{} if r else c for r, c in zip(reached, cut)]
    lab, info = group_by_property(feet, attrs, parcels, fr)
    lxy = fr.xy(line)
    sta = _stations(lxy)
    s0 = float(project_to_line(np.zeros((1, 2)), lxy, sta)[0][0])
    pts = np.column_stack([shapely.get_x(shapely.centroid(feet)), shapely.get_y(shapely.centroid(feet))])
    rms = (project_to_line(pts, lxy, sta)[0] - s0) / FT_PER_MI
    hit = np.array([bool(r or c) for r, c in zip(reached, cut)])
    order = [s for s in limits]

    def lonlat(k: int) -> tuple[float, float]:
        q = fr.lonlat([pts[k]])[0]
        return round(float(q[0]), 6), round(float(q[1]), 6)

    rows = []
    for g in np.unique(lab[hit]):
        ks = np.nonzero(lab == g)[0]
        near = shapely.STRtree(feet[lab != g]) if (lab != g).any() else None
        impacted = [k for k in ks if reached[k]]
        lost = [k for k in ks if cut[k]]
        about = impacted or lost
        st = "impacted" if impacted else "access"
        shp = outline(feet[ks], hit[ks], near, info[int(g)]["lot"])
        by = [s for s in order if any(s in (reached[k] if impacted else cut[k]) for k in about)]
        road = net.name_near(feet[about[0]]) if net is not None else ""
        why = sorted({v for k in lost for v in cut[k].values()}) if not impacted else []
        pop = sum(int(attrs[k]["pop"]) for k in about if attrs[k].get("pop") not in (None, ""))
        lead = min(about, key=lambda k: rms[k])
        lon, lat = lonlat(lead)
        rows.append({"status": st, "address": info[int(g)]["addr"], "city": info[int(g)]["city"], "road": road,
                     "parcels": info[int(g)]["parcels"], "buildings": len(ks), "impacted": len(impacted),
                     "cut_off": len(lost), "surrounded": sum(1 for k in impacted if set(ringed[k]) == set(reached[k])),
                     "cases": by, "why": why, "people": pop or None,
                     "use": sorted({str(attrs[k].get("occ") or "Unclassified") for k in about}),
                     "river_mile": round(max(float(rms[lead]), 0.0), 2), "longitude": lon, "latitude": lat,
                     "geometry": back(shp), "_k": [k for k in ks if hit[k]]})
    rows.sort(key=lambda r: (r["river_mile"], r["longitude"]))
    for no, r in enumerate(rows, 1):
        r["no"] = no
        for k in r.pop("_k"):
            lon, lat = lonlat(k)
            out.structures.append({"property": no, "status": "impacted" if reached[k] else "access",
                                   "cases": reached[k] or [s for s in order if s in cut[k]],
                                   "surrounded": bool(reached[k]) and set(ringed[k]) == set(reached[k]),
                                   "why": "; ".join(sorted(set(cut[k].values()))), "id": attrs[k].get("id"),
                                   "occ": attrs[k].get("occ"), "pop": attrs[k].get("pop"), "longitude": lon, "latitude": lat,
                                   "river_mile": round(max(float(rms[k]), 0.0), 2), "geometry": back(feet[k])})
    out.properties = rows
    for k in range(n):
        if check[k] and not reached[k] and not cut[k]:
            lon, lat = lonlat(k)
            out.review.append({"longitude": lon, "latitude": lat, "address": attrs[k].get("addr") or "",
                               "road": net.name_near(feet[k]) if net is not None else "",
                               "kind": next(q for q in ("driveway", "gap", "edge") if any(q == c for c, _ in check[k].values())),
                               "occ": attrs[k].get("occ"), "why": "; ".join(sorted({t for _, t in check[k].values()})),
                               "cases": [s for s in order if s in check[k]],
                               "river_mile": round(max(float(rms[k]), 0.0), 2)})
    out.review.sort(key=lambda r: r["river_mile"])
    return out


def _links_out(links: list, net: Closure) -> list:
    """The links that would join a cut-off road to an open one; all of them when none does it on its own."""
    import shapely

    def meets(roads):
        k = np.zeros(len(links), bool)
        if len(roads):
            k[np.unique(shapely.STRtree(roads).query(np.array(links, dtype=object), predicate="dwithin", distance=1.0)[0])] = True
        return k

    out = meets(net.cut) & meets(net.open)
    return [g for g, ok in zip(links, out if out.any() else meets(net.cut)) if ok]


def _gap_words(link, net: RoadNetwork, fr: Frame) -> str:
    import shapely

    unnamed = ("a ramp", "an unnamed road")
    a, b = sorted((net.name_at(shapely.get_point(link, k)) for k in (0, -1)), key=lambda s: s in unnamed)
    lon, lat = fr.lonlat([link.interpolate(0.5, normalized=True).coords[0]])[0]
    return (f"the road data have a {link.length:.0f} ft gap "
            + (f"in {a}" if a == b and a not in unnamed else f"between {a} and {b}")
            + f" at {lat:.5f}, {lon:.5f}")


def where(p: dict) -> str:
    """A property in words: its address, else the road it is on."""
    if p.get("address") and re.search(r"[A-Za-z]", p["address"]):
        return ", ".join(x for x in (p["address"], p.get("city")) if x)
    if p.get("road"):
        return f"(no address in the data) near {p['road']}"
    return f"(no address in the data) {p['latitude']:.5f}, {p['longitude']:.5f}"
