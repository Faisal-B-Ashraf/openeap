"""The roads on the stretch where the 1D model has the cross sections of FEMA's own model (their_model.py).

FEMA's model has its bridges and culverts open: its flood is one of clear water. The flood of a dam failure brings trees, cars and parts of buildings with it, and they can close an opening. So the answer on the
HEC-RAS list counts there as it does everywhere else. A road that is to be blocked stands as a closed bank, one with an opening of the user's own has that one, and an open one keeps FEMA's bridge. The comparison with
FEMA's levels has all of them as FEMA has them.

Another dam that holds is not put in: FEMA's model has it if it matters there, and in Arkansas it stood 300 ft from the place that the lidar gives it."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Callable, Collection, Optional, Sequence

import numpy as np
import shapely
from shapely.geometry import LineString

from . import other_dams, road_ground, road_tables
from .ras1d import CLEAR_FT, FALLS_FT, HOLDS_FT, OVER_GROUND_FT, Section, _feet, _joins, _lowest_between, _over_ground, _stream_beside, lacking, rest_of_crest, takes_streams
from .ras_scene import FT_PER_MI
from .road_files import RATED, Node, barrels, road_width
from .roads import CULVERTS, KINDS, Way
from .still import MAX_BLOCKS

SAME_ROAD_FT = 200.0  # a road bank of the lidar and a crossing of the study this close along the stream are the same
INLINE = 5
SECOND_FT = 10.0  # so far above a section that is alone between two structures stands its double
JOINS_FT = 1000.0  # a stream may come in this far from its mouth before a section beside a structure stands twice for it
APART_FT = 100.0  # and so far apart the two stand then, see _for_a_stream
LEAST_WIDE_FT = 5.0  # a road between two sections of the study that has no structure there
BEHIND_SHARE, BEHIND_FT = 0.25, 25.0  # the double of the section below a low dam stands this share of the way across the dam behind it, and no closer than this, see close_behind
PIECE_FT = 2.0  # a road is laid in pieces of this length, see _laid
OVER_IT_FT = (3.0, 6.0, 12.0, 24.0)  # the room over a road is compared with the water so high above its lowest place
ITS_ROOM = 0.95  # with this share of the most room that a section can leave it, a road stays where the map has it
BESIDE_FT = 10.0  # so far to each side of an opening the road over it goes along
NEAR_FT = 0.5  # a foot of the road that stands no more than this too high over the section has its room there, see stand


def kind(block: list[str]) -> int:
    """HEC-RAS's number for the kind of a structure."""
    return int(block[0].split("=")[1].split(",")[0])


def deck(block: list[str]) -> Optional[tuple[list[str], tuple[np.ndarray, ...], tuple[np.ndarray, ...]]]:
    """The road over a bridge or culvert in the study's file: its numbers (feet from the section above it, width, weir coefficient, skew, points), and (stations, top, underside) by the section above it and by the one
    below it. nan where the file has no level: there a deck reaches down to the ground."""
    at = next((i for i, y in enumerate(block) if y.startswith("Deck Dist")), None)
    if at is None or at + 1 >= len(block):
        return None
    head, sides, k = [q.strip() for q in block[at + 1].split(",")], [], at + 2
    for many in (int(q or 0) for q in head[4:6]):
        rows, side = -(-many // 10), []
        for _ in range(3):
            t = "".join(y.ljust(80)[:80] for y in block[k:k + rows]).ljust(8 * many)
            side.append(np.array([float(q) if (q := t[8 * i:8 * i + 8].strip()) else np.nan for i in range(many)]))
            k += rows
        sides.append(tuple(side))
    return head, sides[0], sides[1]


def same(at: Sequence[float], there: Sequence[tuple[float, float]], fits: Callable[[int, int], bool] = lambda i, k: True) -> dict[int, int]:
    """Which crossing of the study each road is, the closest two first and each only once. at: where the roads are along the stream; there: the sections above and below each crossing."""
    out: dict[int, int] = {}
    for far, _, i, k in sorted((max(s - a, a - t, 0.0), abs((s + t) / 2 - a), i, k) for i, a in enumerate(at) for k, (s, t) in enumerate(there) if fits(i, k)):
        if far <= SAME_ROAD_FT and i not in out and k not in out.values():
            out[i] = k
    return out


@dataclass
class Here:
    """A road of the list on the stretch that has the study's sections."""
    way: Way
    line: np.ndarray  # its crest, from left to right
    at: int  # the number of its point at the stream
    above: Optional[object] = None  # the study's section above the crossing that is this road (their_model.TheirSection), None where the study has none
    block: Optional[list[str]] = None  # and what the study has there

    @property
    def shut(self) -> bool:
        """Something else is to stand there than what the study has."""
        return self.way.how != "open" and not self.dam

    @property
    def dam(self) -> bool:
        """It is no road but another dam on the stream."""
        return self.way.road.kind == other_dams.KIND


def _between(w: Way, above: float, below: float) -> None:
    """The road stands in the model between these two sections. On the map it can lie up to SAME_ROAD_FT above or below them, and its results were then read at two sections that are both on the same side of it."""
    if not above + 1.0 < w.road.s < below - 1.0:
        w.stands = (above + below) / 2


def matched(here: list[tuple[Way, np.ndarray, int]], take: list[tuple]) -> tuple[list[tuple], list[Here], list[float]]:
    """The study's sections without the bridges that are to be closed or changed, the roads there, and the miles of the crossings that are no road of the list. here: the roads (road_ground.shape); take: as their_model.along
    gives the sections."""
    there = [(n, b) for n, q in enumerate(take[:-1]) if q[3] for b in q[1].after]
    spans = [(take[n][0], take[n + 1][0]) for n, _ in there]
    # a weir is no road, unless the road stands between its two sections, and a dam is no bridge
    of = same([w.road.s for w, *_ in here], spans, lambda i, k: (kind(there[k][1]) == INLINE) if here[i][0].road.kind == other_dams.KIND else kind(there[k][1]) != INLINE or spans[k][0] <= here[i][0].road.s <= spans[k][1])
    take, out = list(take), []
    for i, (w, line, at) in enumerate(here):
        n, block = there[of[i]] if i in of else (None, None)
        if n is not None:
            _between(w, *spans[of[i]])
        out.append(Here(w, line, at, None if n is None else take[n][1], block))
    for i, r in enumerate(out):
        if r.shut and r.block is not None:
            n = there[of[i]][0]
            s, x, p, on = take[n]
            take[n] = (s, replace(x, after=[], closed=True), p, on)
    rest = [k for k, (_, b) in enumerate(there) if k not in of.values() and kind(b) != INLINE]
    return take, out, [round(sum(spans[k]) / 2 / FT_PER_MI, 2) for k in rest]


def _stations(x: Section, p: np.ndarray, far: float = 1e4) -> np.ndarray:
    """The stations of places on a section, also past its ends."""
    q = np.asarray(x.line, float)
    a, b = (e + far * (e - f) / max(np.hypot(*(e - f)), 1e-9) for e, f in ((q[0], q[1]), (q[-1], q[-2])))
    on = shapely.line_locate_point(LineString([a, *q, b]), shapely.points(p)) - far
    return on / max(LineString(q).length, 1e-9) * float(x.sta[-1])


def _wide(w: Way) -> float:
    """From the first to the last opening under a road. 0 where there is none."""
    at = barrels(w, 0.0) if "count" in w.parts else [0.0]
    return at[-1] - at[0] + float(w.parts["width_ft"]) if w.how == "structure" and "width_ft" in w.parts else 0.0


def _there(sta: np.ndarray, z: np.ndarray, x: Section) -> tuple[np.ndarray, np.ndarray]:
    """A road's line by the stations of a section as the map has it. Past the ends of what is known the road goes on level."""
    o, end = np.argsort(sta, kind="stable"), float(x.sta[-1])
    at = np.unique(np.round(np.concatenate([[0.0, end], sta[(sta > 0) & (sta < end)]]), 1))
    return at, np.interp(at, sta[o], z[o])


def _laid(sta: np.ndarray, across: np.ndarray, z: np.ndarray, x: Section, wide: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """A road's line by the stations of a section of the study: as the map has it, where the water finds the road's own room over it so. Else its lowest part stands over the ground that the water in the section gets to first,
    and so on up. sta: where its places lie on the section, also past its ends; across: how far they are from the stream, square to the valley; wide: of an opening at the stream, over which the road stays as it is.

    HEC-RAS lets water over a road only where the road stands over the ground of the section beside it, and over as much of it as lies along the section. Our own sections stand beside a road and square to the valley. The study's
    stand where FEMA needed them, hundreds of feet away where its model does not have the road, and turned as the valley is there. In Kentucky (KY00052) the low part of a road lay beside the channel of a section 570 ft up the valley,
    around a bend, and with half of its length. A quarter of the room over the road was left, and the design flood stood feet too high above it. How long the road is at each height stays the same, and the flow over it depends on nothing else."""
    there, o, end = _there(sta, z, x), np.argsort(across, kind="stable"), float(x.sta[-1])
    s, z, n = across[o], z[o], max(int(end / PIECE_FT), 1)
    step = end / n
    u, v = (np.arange(n) + 0.5) * step, np.arange(s[0] + step / 2, s[-1], step)
    if not len(v):
        return there
    ground, road, half = np.interp(u, x.sta, x.z) + OVER_GROUND_FT, np.interp(v, s, z), wide / 2 + BESIDE_FT if wide else -1.0
    m = min(int(x.mid / step), n - 1)
    comes = np.r_[np.maximum.accumulate(ground[m::-1])[::-1], np.maximum.accumulate(ground[m:])[1:]]  # from which level on
    mine, best = np.abs(u - x.mid) <= half, np.empty(n)
    best[mine] = np.interp(u[mine] - x.mid, s, z)
    order = np.lexsort((np.abs(u - x.mid), comes))
    order, rest = order[~mine[order]], np.sort(road[np.abs(v) > half])
    best[order] = rest[np.minimum(np.arange(len(order)), len(rest) - 1)] if len(rest) else road.max()

    def room(y: np.ndarray) -> float:
        """What gets over it, as a share of what gets over the road by itself."""
        return np.mean([(np.clip(road.min() + h - np.maximum(y, ground), 0.0, None) ** 1.5).sum() / (np.clip(road.min() + h - road, 0.0, None) ** 1.5).sum() for h in OVER_IT_FT])

    now = np.interp(u, *there)
    sticks_out = mine.any() and now[mine].min() < best[mine].min() - 0.5  # the opening would, of the road
    if not sticks_out and ITS_ROOM <= room(now) / max(room(best), 1e-9) <= 1 / ITS_ROOM:
        return there
    return np.r_[0.0, u, end], np.r_[best[0], best, best[-1]]


def _tops(b, r: Here, up: Section, down: Section, channel: np.ndarray) -> Optional[tuple[list[tuple[np.ndarray, np.ndarray]], Optional[np.ndarray]]]:
    """(the road's top by the stations of the section above it and of the one below it; the whole of its crest foot by foot, from low to high, where it need not have room on them). It is the lidar's, as on the list of roads and in a 2D model: a railroad in Arkansas has a second opening beside the stream, which is part of
    its low place there. FEMA's file has the rails over both, 18 ft higher. The road surface of the study's bridge serves where the lidar shows no bank."""
    if len(r.line) > 1:
        x, z = road_ground.profile(b.ground, r.line)
        reach = _feet(b.ground, channel, r.way.road, r.line[r.at], b.datum, max(r.way.stream, 40.0), CLEAR_FT - 50.0, r.line)
        z = road_ground.as_met(b.ground, r.line, x, z, *(_stream_beside(channel, r.line[r.at], r.way.road.angle, sign * reach[sign]) for sign in (-1, 1)))
        p, valley = shapely.get_coordinates(shapely.line_interpolate_point(LineString(r.line), x)), np.array([math.cos(r.way.road.angle), math.sin(r.way.road.angle)])
        across = (p - r.line[r.at]) @ np.array([valley[1], -valley[0]])  # to the right, as the stations run
        z = np.maximum(z, np.nan_to_num(b.ground.at(p - reach[-1] * valley), nan=-1e4) + OVER_GROUND_FT)  # the water has to get over the ground above it, too, where our own section would stand
        o = np.argsort(across, kind="stable")
        return [_over_ground(_laid(_stations(q, p), across, z, q, _wide(r.way)), q) for q in (up, down)], np.sort(np.interp(np.arange(across.min() + 0.5, across.max(), 1.0), across[o], z[o]))
    if r.block is None or (got := deck(r.block)) is None:
        return None
    ok = np.isfinite(got[1][0]) & np.isfinite(got[1][1])
    if ok.sum() < 2:
        return None
    at = got[1][0][ok] - up.theirs.sta[0]
    return [_over_ground(_there(at + m, got[1][1][ok], q), q) for q, m in ((up, 0.0), (down, down.mid - up.mid))], None  # the study's sections stand right beside its own bridge


def stand(b, r: Here, row: list[Section], nodes: list, channel: np.ndarray, weirs: Collection[str] = (), above: Optional[Section] = None, reach: Callable[[float], float] = lambda s: -math.inf) -> Optional[Node]:
    """The road between two of these sections as the list says, or None where they have no room for it or its lowest place holds nothing back. row: the study's sections with our last one above and our first one below them;
    nodes: the roads that stand already; weirs: as in ras1d._nodes; above: the section of the row that the study has right above it, where it has this road, too. reach: up to which level the sections go at a distance down the river, a little over the flood."""
    s = r.way.road.s
    if above is not None:
        n = next(i for i, x in enumerate(row) if x is above)
    else:
        n = next((i for i, (x, y) in enumerate(pairwise(row)) if x.s < s <= y.s), None)
        if n is None or row[n].theirs is not None and row[n].theirs.after or any(k.up is row[n] or row[n].theirs is None and k.down is row[n] or row[n + 1].theirs is None and k.up is row[n + 1] for k in nodes):
            return None
    up, down, parts = row[n], row[n + 1], r.way.parts.get("kind", "wall")
    _between(r.way, up.s, down.s)
    long = float(up.lengths[1])
    if r.block is not None and (head := next(([q.strip() for q in r.block[i + 1].split(",")] for i, y in enumerate(r.block[:-1]) if y.startswith(("Deck Dist", "IW Dist"))), None)) is not None and parts not in CULVERTS:
        dist, wide = float(head[0] or 1.0), float(head[1] or LEAST_WIDE_FT)
    else:
        wide = min(road_width(r.way), long - 3.0)
        if wide < LEAST_WIDE_FT:
            return None
        dist = 1.0 if parts in CULVERTS or r.block is not None else round(float(np.clip((s - up.s) / max(down.s - up.s, 1.0) * long - wide / 2, 1.0, long - wide - 1.0)), 1)
    got = _tops(b, r, up, down, channel)
    if got is None:
        return None
    tops, crest = got
    if crest is not None:
        crest = crest[crest < max(min(up.z[0], up.z[-1]), reach(up.s))]
    brim = min(float(z.min()) for _, z in tops) < max(up.bed, down.bed) + HOLDS_FT
    if brim and (up.bed < down.bed + FALLS_FT or parts not in ("wall", *RATED)):
        return None
    if r.block is None:  # the study's lengths beside the channel can be shorter than the road is wide
        up.lengths = tuple(max(q, round(dist + wide + 1.0, 1)) for q in up.lengths)
    r.way.top = round(float(tops[0][1].min()) - b.datum, 2)
    if up.theirs is None:
        up.ineffective = [(p, q, min(rim, round(_lowest_between(tops[0], p, q), 2))) for p, q, rim in up.ineffective]
    for q, top in zip((up, down), tops):
        if q.theirs is not None and (q is up or not q.theirs.after):
            q.theirs = q.theirs.no_stiller(top)
    k = Node(r.way, "", up, down, *tops, b.datum, dist, wide, max(long - dist - 1.0, 1.0), brim=brim, weir=r.way.road.key in weirs and not brim and parts == "wall")
    if k.weir:
        k.stands = road_tables.outlet(k, 1.0, 1.0)[1][0] - max(up.bed, down.bed)
    fits = lambda x, c: c is not None and (x.theirs is None or len(x.theirs.still()) < MAX_BLOCKS)  # noqa: E731
    # The lowest 35 ft of an underpass in Kentucky (KY00209) stood a few tenths of a foot too high over the section. With a strip for them, too, they counted twice, and 19,700 cfs ran over the road where a 2D model has 13,500
    above = None if crest is None else lacking(crest, up, k.top_up, NEAR_FT)
    if fits(up, above):  # over the strip past that section's end, as below it (road_files.node)
        k.top_up = np.r_[k.top_up[0], up.sta[-1] + 1.0 + above[:, 0]], np.r_[k.top_up[1], above[:, 1]]
    below = None if k.inline else rest_of_crest(k)
    k.rest = (above if fits(up, above) else None, below if fits(down, below) else None)
    return k


def as_theirs(r: Here, off: float, opening: Callable) -> Way:
    """An open road with what the study has there, for the notes and the results: the levels are the project's. opening: their_model.opening."""
    w = r.way
    if r.block is None:
        return replace(w, said="open: FEMA's model has no road bank there", by="", guesses=[], keep=True)
    rows, p = deck(r.block), opening(r.above, r.block)
    top = w.top if rows is None or not np.isfinite(rows[1][1]).any() else round(float(np.nanmin(rows[1][1])) - off, 2)
    if p is None:
        return replace(w, said="open, as in FEMA's model", by="", guesses=[], top=top)
    p = {k: v - off if k in ("bottom_ft", "down_ft", "chord_ft") else [(a, z - off) for a, z in v] if k == "road" else v for k, v in p.items()}
    return replace(w, how="structure", parts=p, said=words(p), by="FEMA's model", guesses=[], top=top)


def words(p: dict) -> str:
    """What the study has under a road."""
    size = f"{p['width_ft']:,.0f} ft wide and {p['height_ft']:,.1f} ft high"
    return f"{p['count']} x {KINDS[p['kind']].lower()}, {size}" if "count" in p else f"bridge, {size} on average"


def two_between(row: list[Section], nodes: list, at: dict[int, np.ndarray]) -> list[Section]:
    """HEC-RAS wants two cross sections between two structures as soon as the flow changes with time, and refuses the data of a model that has one there. FEMA's floods are steady ones, and at 3 of 37 dams its model has a
    bridge and a weir with one section between them. There that section stands twice, and the river is 10 ft longer. row, nodes: as in `stand`; at: where the stream crosses each of the study's sections, by its id."""
    over = {id(k.up) for k in nodes}
    stands = lambda x: id(x) in over or x.theirs is not None and bool(x.theirs.after)  # noqa: E731
    out = row[:1]
    for x, y in zip(row[:-2], row[1:-1]):
        if y.theirs is not None and stands(x) and stands(y) and any(y.lengths):
            out.append(_again(x, y, nodes, at))
        out.append(y)
    return out + row[-1:]


def close_behind(row: list[Section], was: list[tuple], at: dict[int, np.ndarray], shut: Sequence[float] = ()) -> tuple[list[Section], list[tuple]]:
    """The row of sections with a double close behind the first one below each inline weir of the study, and the study's own lengths of all of them (was). at: where the stream crosses each section, by its id; shut: how far down the
    river closed roads of the list stand on the map. One in place of a crossing of the study can lie elsewhere there (matched), and closes its section.

    HEC-RAS's finite volume solver lets the water start from rest below such a weir. What that takes it counts over a quarter of the way across the weir and half of the way to the next section, HEC-RAS 6.2 twice of it (their_friction.py). At
    a low dam in Ohio (OH00515) with 254 ft across it and 807 ft to the next section that was 1.6 ft of height in 6.6 and 2.7 ft in 6.2, where FEMA's flood falls 0.9 ft in all. With 6.2 the river above the dam never came to rest, and only 109 of
    129 sections there had FEMA's level within half a foot. The double takes the long way over with water that flows already. OpenEAP's own sections have had one from the beginning (ras1d.close_behind)."""
    out, old = row[:1], list(was[:1])
    for i, (w, x) in enumerate(pairwise(row), 1):
        out.append(x)
        old.append(was[i])
        if i + 1 == len(row) or x.theirs is None or x.theirs.after or x.theirs.aside or x.theirs.closed or w.theirs is None or w.theirs.closed or not any(kind(k) == INLINE for k in w.theirs.after):
            continue  # a structure along the bank has the study's own list of the sections it passes
        y, long, across = row[i + 1], x.lengths[1], w.lengths[1]
        far = max(BEHIND_SHARE * across, BEHIND_FT)
        if long - far < max(across / 2, far) or any(x.s < s <= y.s for s in shut):
            continue
        part = far / long
        a, b = (at.get(id(q), q.at) for q in (x, y))
        there, first = a + part * (b - a), (part, 1.0 - part)
        mine, study, own = ([tuple(round(share * v, 2) for v in of) for share in first] for of in (x.lengths, was[i], x.theirs.lengths))
        known = None if x.theirs.known is None or y.theirs is None or y.theirs.known is None else tuple(p + part * (q - p) for p, q in zip(x.theirs.known, y.theirs.known))
        q = replace(x.theirs, aside=[], again=True, known=known, line=x.theirs.line + there - a, lengths=own[1])
        z = replace(x, s=x.s + part * (y.s - x.s), line=q.line, lengths=mine[1], crest=None, theirs=q)
        x.lengths, x.theirs = mine[0], replace(x.theirs, lengths=own[0])
        at[id(z)] = there
        out.append(z)
        old[-1:] = study
    return out, old


def _again(x: Section, y: Section, nodes: list, at: dict[int, np.ndarray]) -> Section:
    """The study's section y once more, 10 ft up the river towards x, the section above it."""
    to = at.get(id(x), x.at) - at[id(y)]
    by = to / max(np.hypot(*to), 1e-9) * min(SECOND_FT, np.hypot(*to) / 2)
    q = replace(y.theirs, after=[], aside=[], closed=False, line=y.theirs.line + by, lengths=(SECOND_FT,) * 3)
    z = replace(y, s=y.s - min(SECOND_FT, (y.s - x.s) / 2), line=q.line, lengths=q.lengths, theirs=q)
    at[id(z)] = at[id(y)] + by
    for k in nodes:
        if k.down is y:
            k.down = z
    return z


def _for_a_stream(out: list[Section], near: int, mouth: float, far: float, every: list, nodes: list, at: dict[int, np.ndarray], here: Callable[[float], bool]) -> list[Section]:
    """The study's section beside a structure once more, for the stream that joins at `mouth`: in the stretch on its other side, and the river gets no longer by it. Where that is short, the next stretch without a structure that is no
    further away than `far`, with its section next to the mouth. near: the study's section next to the mouth; here: whether a place lies on the stream's side of every structure.

    Between two sections lies a cell of the solver that a dam failure runs on. Beside a bridge that the flood has drowned a small one never comes to rest, because next to nothing in its level turns the flow through the bridge around.
    In Indiana (IN00578) the two stood 10 ft apart, and that solver had up to 1.8 million cfs there at single moments, where the flood had 18,000. With 100 ft between them it is calm.

    That solver writes down at a section the level of the cell above it. So a section that gets its double above itself loses its level to it. In Tennessee (TN18731) one that stands beside no bridge had it, because the longest stretch
    is there, and FEMA's flood came out 0.8 ft too low at it."""
    taken, found = {id(k.up) for k in every}, []
    for i, (x, y) in enumerate(zip(out[:-1], out[1:])):
        long = x.lengths[1]
        if id(x) in taken or long < 4 * SECOND_FT or not here((x.s + y.s) / 2):
            continue
        of = x if abs(x.s - mouth) <= abs(y.s - mouth) else y
        part = min(APART_FT / long, 0.5)
        part = part if of is x else 1 - part
        s = x.s + part * (y.s - x.s)
        if of.theirs is not None and abs(s - mouth) <= far:
            found.append((long, i, of, part, s))
    if not found:  # alone between two structures
        return out[:near] + [_again(out[near - 1], out[near], nodes, at)] + out[near:]
    _, i, of, part, s = min(found, key=lambda q: (0, abs(q[1] + 0.5 - near)) if q[0] >= 2 * APART_FT else (1, -q[0]))
    x, y = out[i], out[i + 1]
    a, b = (at.get(id(q), q.at) for q in (x, y))
    there = a + part * (b - a)
    split = lambda of, share: tuple(round(share * v, 2) for v in of)  # noqa: E731
    q = replace(of.theirs, after=[], aside=[], closed=False, again=True, line=of.theirs.line + there - at[id(of)], lengths=split((x.theirs or x).lengths, 1 - part))
    z = replace(of, s=s, line=q.line, lengths=split(x.lengths, 1 - part), crest=None, theirs=q)
    x.lengths = split(x.lengths, part)
    if x.theirs is not None:
        x.theirs = replace(x.theirs, lengths=split(x.theirs.lengths, part))
    at[id(z)] = there
    return out[:i + 1] + [z] + out[i + 1:]


def for_the_streams(out: list[Section], nodes: list, mouths: list[float], at: dict[int, np.ndarray], beside: Callable[[list[Section]], list], wide: bool = True) -> list[Section]:
    """HEC-RAS takes no inflow at the sections right beside a structure (ras1d._joins), and a study's sections can stand half a mile apart there. In North Dakota a stream came in that far above its mouth. So the section
    beside the structure stands twice, and the stream comes in there. mouths: how far down the river the streams join it; beside: the study's structures in a row of sections. wide: False for steady flow, which does not mind two
    sections close to each other. 100 ft further on a narrow section holds the water higher there: 0.6 ft below a bridge in Indiana. And that level is the one that the roughness is carried over with (their_friction.py)."""
    for mouth in mouths:
        for _ in range(4):  # two copies above a structure, one below it, one more where the next structure is near
            every = [*nodes, *beside(out)]
            up = [(a.s + b.s) / 2 for k in every for a, b in [(k.up, k.down)]]
            side = lambda s: sum(x < s for x in up)  # noqa: E731, B023
            near = min((i for i in range(1, len(out) - 1) if out[i].theirs is not None and any(out[i].lengths) and side(out[i].s) == side(mouth)), key=lambda i: abs(out[i].s - mouth), default=None)  # noqa: B023
            if near is None or abs(out[_joins(out, every, mouth)].s - mouth) <= (far := max(JOINS_FT, 2 * abs(out[near].s - mouth))) and (not wide or takes_streams(out, every)):  # none left where every section stands beside a structure. Steady flow has no inflows, only flows at sections
                break
            out = _for_a_stream(out, near, mouth, far, every, nodes, at, lambda s: side(s) == side(mouth)) if wide else out[:near] + [_again(out[near - 1], out[near], nodes, at)] + out[near:]  # noqa: B023
    return out


__all__ = ["Here", "SAME_ROAD_FT", "as_theirs", "close_behind", "deck", "for_the_streams", "kind", "matched", "same", "stand", "two_between", "words"]
