"""The structures at the roads, as HEC-RAS's text files hold them.

2D: a connection inside the flow area, along the road's crest. HEC-RAS then takes the water over the road with the weir equation, as its manual advises for a road that water falls
over freely (the equations of the 2D area push too much across it there), and sends the rest through the culvert, gate or bridge.
1D: a node between two cross sections at the foot of the bank on both sides."""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np
from shapely.geometry import LineString

from .ras_files import AREA, _name, pairs, table, to_the_end
from .roads import CULVERTS, Way

WEIR = 2.6  # HEC-RAS's coefficient for water over a road
DRAIN = (4.0, 2.0)  # feet, the least leak of a blocked road in 1D: it lets the river's own flow through, or the ground above the road would be full of water when the run starts
EXIT_LOSS = 1.0
GATE_FLOW, GATE_WEIR = 0.6, 3.0  # HEC-RAS's usual coefficients for a sluice gate
BARREL_GAP, GATE_GAP = 2.0, 3.0
CURVE_FT = 10.0  # how wide the outlet with a rating curve is drawn. Its flow comes from the curve alone


def road_width(way: Way) -> float:
    """Of the road itself, feet: as entered for a bridge, on record, or usual."""
    b = way.road.record or {}
    w = way.parts.get("length_ft") if way.parts.get("kind") == "bridge" else b.get("road_width_ft")
    return round(float(np.clip(w or {"railroad": 20.0, "road": 32.0}.get(way.road.kind, 16.0), 10.0, 120.0)), 1)


def barrel_ft(way: Way) -> float:
    """How long a culvert is along the stream; 0 for anything else."""
    return float(way.parts["length_ft"]) if way.how == "structure" and way.parts.get("kind") in CULVERTS else 0.0


def simple(x: np.ndarray, z: np.ndarray, tol: float = 0.1, must: list[float] = ()) -> list[tuple[float, float]]:
    """A profile in as few points as follow it within `tol`; the stations of `must` are among them."""
    q = np.array(LineString(np.column_stack([x, z])).simplify(tol).coords)
    s = np.unique(np.round(np.r_[q[:, 0], [m for m in must if x[0] <= m <= x[-1]]], 1))
    return [(float(a), round(float(np.interp(a, x, z)), 2)) for a in s]


def notched(x: np.ndarray, z: np.ndarray, way: Way, at: float, off: float) -> tuple[np.ndarray, np.ndarray]:
    """The road's profile with the low spot in it, where that is what was entered."""
    if way.parts.get("kind") != "weir":
        return x, z
    a, b, low = at - way.parts["width_ft"] / 2, at + way.parts["width_ft"] / 2, way.parts["bottom_ft"] + off
    s = np.unique(np.r_[x, a - 0.1, a, b, b + 0.1])
    s = s[(s >= x[0]) & (s <= x[-1])]
    y = np.interp(s, x, z)
    return s, np.where((s >= a) & (s <= b), np.minimum(y, low), y)


def barrels(way: Way, at: float) -> list[float]:
    """The stations of the middle of each barrel or gate, side by side around the stream."""
    n, wide = int(way.parts["count"]), float(way.parts["width_ft"]) + (GATE_GAP if way.parts["kind"] == "gate" else BARREL_GAP)
    return [at + (i - (n - 1) / 2) * wide for i in range(n)]


def ends(way: Way, off: float) -> Optional[tuple[float, float]]:
    """Where a culvert, a gate, a low spot or a rating curve begins, above and below the road, on the terrain's datum. None for anything else."""
    p = way.parts if way.how == "structure" else {}
    if p.get("kind") in CULVERTS:
        up = p["bottom_ft"] + off
        return up, up - max(0.1, 0.005 * p["length_ft"])
    if p.get("kind") in ("gate", "weir", "curve"):
        return (p["curve"][0][0] + off if p["kind"] == "curve" else p["bottom_ft"] + off,) * 2
    return None


def culvert(start: str, bottom: str, way: Way, ups: list[float], dns: list[float], up: float, down: float, room: float = 1e9, near: float = 5.0) -> list[str]:
    """The lines of a culvert: HEC-RAS writes the same ones, under other names, for a road in 1D, an inline structure and a 2D connection. up, down: the bottom at both ends.
    room: the length between the cross sections in 1D; a longer culvert goes in shorter, with the roughness that gives it the same friction loss. near: feet from the water above
    the road to the culvert's mouth."""
    p, c = way.parts, CULVERTS[way.parts["kind"]]
    length = min(float(p["length_ft"]), room)
    n = round(float(p.get("n", c["n"])) * math.sqrt(float(p["length_ft"]) / length), 4)
    head = (f"{start}={c['shape']},{p['height_ft']:.4g},{p['width_ft']:.4g},{length:.4g},{n:g},{float(p.get('loss', c['ke'])):g},{EXIT_LOSS:g},{c['chart']},{c['scale']},{up:.2f},{down:.2f}, "
            f"{len(ups)} ,Culvert #1  , 0 ,{near:g}")
    return [head, *table([s for a, b in zip(ups, dns) for s in (a, b)]), f"{bottom}={n:g}"]


def gate_names(way: Way) -> str:
    return "Gate #1     "


def gates(start: str, way: Way, at: float, off: float) -> list[str]:
    """The lines of a group of equal sluice gates."""
    p = way.parts
    s = barrels(way, at)
    opening = [f"{start} Gate Opening=1,Opening #1,0", ""] if start == "Conn" else []
    return [f"{start} Gate Name Wd,H,Inv,GCoef,Exp_T,Exp_O,Exp_H,Type,WCoef,Is_Ogee,SpillHt,DesHd,#Openings",
            f"{gate_names(way)},{p['width_ft']:g},{p['height_ft']:g},{p['bottom_ft'] + off:.2f},{GATE_FLOW:g},0,1,0.5, 0 ,{GATE_WEIR:g}, 0 ,,, {len(s)} ,0,0.8, 0 ,0.65,,0,0,0, 0 ", *table(s), *opening]


def gate_flow(where: str, way: Way, hours: float) -> list[str]:
    """What the unsteady flow file says about the gates: they stand still."""
    n = int(math.ceil(hours)) + 2
    h = min(float(way.parts["gate_ft"]), float(way.parts["height_ft"]))
    return [where, f"Gate Name={gate_names(way)}", "Gate DSS Path=", "Gate Use DSS=False", "Gate Time Interval=1HOUR", "Gate Use Fixed Start Time=False", "Gate Fixed Start Date/Time=,",
            f"Gate Openings= {n} ", *table([h] * n)]


# ------------------------------------------------------------------ 2D


@dataclass
class Link:
    """A road as a connection inside the 2D area."""
    way: Way
    name: str
    line: np.ndarray  # along the crest, left to right looking downstream
    sta: np.ndarray  # the road's profile along the line, on the terrain's datum
    z: np.ndarray
    at: float  # the station of the stream
    low: tuple[float, float]  # the lowest ground above and below it at the stream
    off: float  # the terrain's datum over the project's
    wide_ft: float = 30.0  # of the road
    most: float = 0.0  # no water below the dam stands higher than this: the top of the dam or the highest pool, on the terrain's datum
    above: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))  # a bridge only: the ground (station, level) of the valley above and below the bank, and under the deck
    below: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))


def link_name(n: int, way: Way) -> str:
    """At most 16 letters, none twice. HEC-RAS files its results under this name and refuses one with a slash, as in Co Rte 28/7: a hyphen stands for it, and a space for other signs."""
    plain = "".join(c for c in unicodedata.normalize("NFKD", way.road.name) if not unicodedata.combining(c)).replace("/", "-")
    return " ".join(re.sub(r"[^A-Za-z0-9 .'-]", " ", f"{n} {plain}").split())[:16].strip()


def connection(k: Link) -> list[str]:
    """The lines of a road in the 2D geometry file."""
    if k.way.how == "structure" and k.way.parts["kind"] == "bridge":
        return _bridge_2d(k)
    sta, z = notched(k.sta, k.z, k.way, k.at, k.off)
    more, curve = [], [(0.0, 0.0)][:0]
    if k.way.how == "structure":
        p = k.way.parts
        if p["kind"] in CULVERTS:
            s = barrels(k.way, k.at)
            more = culvert("Connection Culv", "Conn Culv Bottom n", k.way, s, s, *ends(k.way, k.off))
        elif p["kind"] == "gate":
            more = gates("Conn", k.way, k.at, k.off)
        elif p["kind"] == "curve":
            curve = [(a + k.off, q) for a, q in p["curve"]]
    prof = to_the_end(simple(sta, z), k.line)
    return [*_head_2d(k), "Conn Routing Type= 1 ", "Conn Use RC Family=False", "Conn OverFlow Method 2D=False", f"Conn Weir WD={k.wide_ft:g}", f"Conn Weir Coef={WEIR:g}", "Conn Weir Is Ogee= 0 ",
            "Conn Simple Spill Pos Coef=0.05", "Conn Simple Spill Neg Coef=0.05", f"Conn Weir SE= {len(prof)} ", *pairs(prof, 5, 8), *more, f"Conn Outlet Rating Curve= {len(curve)} ,False,{f'{k.at:.1f},{CURVE_FT:g}' if curve else ','}", *pairs(curve, 5, 8), ""]


def _head_2d(k: Link, more: list[str] = ()) -> list[str]:
    m = k.line[len(k.line) // 2]
    return [f"Connection={_name(k.name)},{m[0]:.4f},{m[1]:.4f}", "Connection Desc=", f"Connection Line={len(k.line)}", *pairs(k.line, 2, 16), *more,
            f"Connection Last Edited Time={datetime.now():%b/%d/%Y %H:%M:%S}", "Conn Near Repeats=1", "Conn Protection Radius=-1", f"Connection Up SA={_name(AREA)}", f"Connection Dn SA={_name(AREA)}"]


def _bridge_2d(k: Link) -> list[str]:
    """A bridge with its deck, piers and the four sections HEC-RAS works out its curves from."""
    p, x = k.way.parts, k.sta
    a, b = round(k.at - p["width_ft"] / 2, 1), round(k.at + p["width_ft"] / 2, 1)
    bed = min(k.low)
    chord = bed + float(p["height_ft"])
    up, dn = np.interp(x, *k.above.T), np.interp(x, *k.below.T)
    under = np.where((x >= a) & (x <= b), np.minimum(np.minimum(up, dn), bed + 0.5), np.minimum(up, dn))
    floor = np.minimum(np.minimum(up, dn), under) - 2.0
    s = np.unique(np.r_[x, a, b])

    def section(kind: str, i: int, z: np.ndarray) -> list[str]:
        q = simple(x, z, 0.15, [a, b])
        return [f"Conn BR: {kind} SE={i},{len(q)}", *pairs(q, 5, 8), f"Conn BR: {kind} Bank Stations={i},{a:g},{b:g}", f"Conn BR: {kind} Mann={i},1", "       0     .05"]

    st, hi, lo = deck(s, np.interp(s, x, k.z), np.interp(s, x, floor), a, b, chord)
    top = float(k.z.max())
    n = len(st)
    one = [*table(st), *table(hi), *table(lo)]
    prof = to_the_end(simple(x, under, 0.15), k.line)
    head = _head_2d(k, [f"Connection Centerline Profile={len(prof)}", *pairs(prof, 5, 8)])
    return [*head, "Conn Routing Type= 32 ", "Conn Use RC Family=False", "Conn OverFlow Method 2D=False", f"Conn Weir WD={k.wide_ft:g}", f"Conn Weir Coef={WEIR:g}", "Conn Weir Is Ogee= 0 ",
            "Conn Simple Spill Pos Coef=0.05", "Conn Simple Spill Neg Coef=0.05", f"Conn Weir SE= {len(prof)} ", *pairs(prof, 5, 8),
            "Conn HTab FreeFlow Pts= 100 ", "Conn HTab Sub Flow Curves= 60 ", "Conn HTab Sub Flow Pts= 60 ", f"Conn HTab HWMax={max(top + 10, k.most):.1f}", "", "Conn Outlet Rating Curve= 0 ,False,,",
            "Conn BR: Bridge=-1,0,-1,-1, 0 ", "Conn BR: Deck Dist Width WeirC Skew NumUp NumDn MinLoCord MaxHiCord MaxSubmerge Is_Ogee",
            f"{max(80.0 - k.wide_ft / 2, 5.0):g},{k.wide_ft:g},{WEIR:g},0, {n}, {n}, , , 0.98, 0, 0,0,,", *one, *one, *piers("Conn BR: Pier Skew, UpSta & Num, DnSta & Num=", k.way, a, b, a, b, bed, chord),
            *section("BR", 1, under), *section("BR", 2, under), "Conn BR: BR Coef= 1 , 0 , 0 ,,,0.8,0,,0,", *section("XS", 1, up), *section("XS", 2, dn), ""]


def deck(s: np.ndarray, road: np.ndarray, floor: np.ndarray, a: float, b: float, chord: float) -> tuple[list[float], list[float], list[float]]:
    """(stations, road levels, low chords) of a deck: solid down to below the ground beside the opening, and open under `chord` from a to b."""
    st, hi, lo = [], [], []
    for x, t, g in zip(s, road, floor):
        under = min(chord, t - 0.5)
        if abs(x - a) < 0.05 or abs(x - b) < 0.05:
            first = abs(x - a) < 0.05
            st += [x, x]
            hi += [t, t]
            lo += [g, under] if first else [under, g]
        else:
            st.append(x)
            hi.append(t)
            lo.append(under if a < x < b else g)
    return [round(float(x), 1) for x in st], [round(float(x), 2) for x in hi], [round(float(x), 2) for x in lo]


def piers(start: str, way: Way, a: float, b: float, c: float, d: float, bed: float, chord: float) -> list[str]:
    """Equal spans between the abutments: a and b in the upper section, c and d in the lower one."""
    n = int(way.parts.get("piers") or 0)
    w = float(way.parts.get("pier_ft") or 3.0)
    out = []
    for i in range(1, n + 1):
        u, v = a + (b - a) * i / (n + 1), c + (d - c) * i / (n + 1)
        two = [*table([w, w]), *table([bed - 5.0, chord + 1.0])]
        out += [f"{start}  ,{u:.1f}, 2 ,{v:.1f}, 2 , 0 , 0 , 0 ,,", *two, *two]
    return out


# ------------------------------------------------------------------ 1D


@dataclass
class Node:
    """A road between two cross sections of the 1D model."""
    way: Way
    rs: str
    up: object  # the cross sections (ras1d.Section) above and below it
    down: object
    top_up: tuple[np.ndarray, np.ndarray]  # the road's profile, by the stations of the upper section and by those of the lower one
    top_down: tuple[np.ndarray, np.ndarray]
    off: float
    dist: float  # from the upper section to the bank
    wide_ft: float  # of the road
    room_ft: float  # from there to just before the lower section: what a culvert can take up
    most: float = 0.0  # the largest flow and the highest water that its table has to hold (road_tables.size)
    high: float = 0.0
    stands: float = 0.0  # how deep the river stands above a blocked one before the flood (road_tables.standing)
    leak: tuple[float, float] = DRAIN  # the width and height of the opening left in a blocked one

    @property
    def shut(self) -> bool:
        """Water gets past only over the road."""
        return self.way.parts.get("kind", "wall") in ("wall", "weir")


def node(k: Node) -> list[str]:
    """The lines of a road in the 1D geometry file."""
    p, kind = k.way.parts, k.way.parts.get("kind", "wall")
    if kind in ("gate", "curve"):
        return _inline(k)
    c, d = k.up.mid, k.down.mid
    su, zu = notched(*k.top_up, k.way, c, k.off)
    sd, zd = notched(*k.top_down, k.way, d, k.off)
    pipe = k.way.how == "structure" and kind in CULVERTS
    top = k.high or max(min(k.up.z[0], k.up.z[-1]), float(zu.min()), k.up.low) + 10.0  # a section can end on ground lower than the road, and HEC-RAS stops when this is under the stream
    head = [f"Type RM Length L Ch R = {2 if pipe else 3} ,{_name(k.rs, 8)},,,", f"Node Name={k.way.road.name[:40]}", f"Node Last Edited Time={datetime.now():%b/%d/%Y %H:%M:%S}",
            "Bridge Culvert--1,0,-1,-1, 0 ", "Deck Dist Width WeirC Skew NumUp NumDn MinLoCord MaxHiCord MaxSubmerge Is_Ogee"]
    tail = ["BC Design=,, 0 ,, 0 ,,,,,,", f"BC HTab HWMax={top:.1f}", *([f"BC HTab MaxFlow={k.most:.0f}"] if k.most else []), "BC Use User HTab Curves=0", "BC User HTab FreeFlow(D)= 0 ", ""]
    pro = "WSPro=,,,, 1 ,,,, 0 ,,,, 0 ,,,,-1 ,-1 ,-1 , 0 , 0 , 0 , 0 , 0 "
    if not pipe:  # a culvert as small as the leak of a blocked road gives wrong tables
        wide, tall = (float(p["width_ft"]), float(p["height_ft"])) if kind == "bridge" else k.leak
        half = wide / 2
        bed = max(k.up.bed, k.down.bed)
        chord = bed + tall
        sides = []
        for x, z, m, sec in ((su, zu, c, k.up), (sd, zd, d, k.down)):
            a, b = round(m - half, 1), round(m + half, 1)
            s = np.array([q for q, _ in simple(x, z, 0.1, [a, b])])
            sides.append(deck(s, np.interp(s, x, z), np.full(len(s), sec.low - 5.0), a, b, chord))
        numbers = f"{k.dist:g},{k.wide_ft:g},{WEIR:g},0, {len(sides[0][0])}, {len(sides[1][0])}, , , 0.98, 0, 0,0,,"
        return [*head, numbers, *[row for q in sides for part in q for row in table(part)],
                *piers("Pier Skew, UpSta & Num, DnSta & Num=", k.way, c - half, c + half, d - half, d + half, bed, chord), "BR Coef=-1 , 0 , 0 ,, 0 ,,0.34,0.7,0,,1,", pro, *tail]
    qu, qd = simple(su, zu), simple(sd, zd)
    solid = lambda q: [*table([s for s, _ in q]), *table([z for _, z in q]), *[" " * 8 * min(len(q) - i, 10) for i in range(0, len(q), 10)]]  # noqa: E731 (low chord left out: solid under the road)
    numbers = f"{k.dist:g},{k.wide_ft:g},{WEIR:g},0, {len(qu)}, {len(qd)}, , , 0.98, 0, 0,0,,"
    up, down = k.up.bed + 0.3, k.down.bed + 0.1
    up = max(p["bottom_ft"] + k.off, up)
    barrel = culvert("Multiple Barrel Culv", "Culvert Bottom n", k.way, barrels(k.way, c), barrels(k.way, d), up, max(min(up - 0.1, up - 0.005 * p["length_ft"]), down), k.room_ft, k.dist)
    return [*head, numbers, *solid(qu), *solid(qd), "BR Coef=-1 , 0 , 0 ,, 0 ,,,0.8,-1,,1,", pro, *barrel, *tail]


def _inline(k: Node) -> list[str]:
    """Gates or a rating curve: HEC-RAS has them at an inline structure."""
    p, prof = k.way.parts, simple(*k.top_up)
    out = [f"Type RM Length L Ch R = 5 ,{_name(k.rs, 8)},,,", f"Node Name={k.way.road.name[:40]}", f"Node Last Edited Time={datetime.now():%b/%d/%Y %H:%M:%S}", "IW Pilot Flow=0", f"#Inline Weir SE= {len(prof)} ",
           *pairs(prof, 5, 8), "IW Dist,WD,Coef,Skew,MaxSub,Min_El,Is_Ogee,SpillHt,DesHd", f"{k.dist:g},{k.wide_ft:g},{WEIR:g},0,0.98,, 0 ,,,,,"]
    if p["kind"] == "gate":
        return [*out, *gates("IW", k.way, k.up.mid, k.off), ""]
    curve = [(a + k.off, q) for a, q in p["curve"]]
    return [*out, f"IW Outlet Rating Curve= {len(curve)} ,False", *pairs(curve, 5, 8), ""]


__all__ = ["Link", "Node", "barrel_ft", "connection", "gate_flow", "link_name", "node", "road_width"]
