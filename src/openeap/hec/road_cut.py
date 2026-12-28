"""Open roads in the terrain: the stream's own way through the road, and through whatever else stands in it close behind."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import shapely
from shapely.geometry import LineString, Point

from .road_ground import STEP, _across

TOP_FT, CLEAR_FT = 12.0, 25.0  # half of a road's top, and past it and the strip that road_ground.raise_to brings up over an opening
REACH_FT, PLAIN_FT = 400.0, 125.0  # so far from a road the stream is followed, and the ground of the valley is looked for that the road's fill stands on
LONG_FT = 2000.0  # and the stream so far, where the fill does not end before. Below an interchange it can run through a pipe for a thousand feet
HOLDS_FT, HOLDS = 3.0, 0.35  # what stands higher than this in the stream's way, and than this part of the road's height, is a bank and no riffle
LIKE_THE_ROAD = 0.6  # a bank of this part of the road's height is its other roadway or a ramp, and is as wide open as the road itself
BESIDE = 0.5  # a bank stands beside the stream if water half as deep as it is high gets on without it
HUMP_FT = 1.5  # so much a stream's bed can seem to rise in the lidar on its way down. More than that in an opening is what the lidar left of a bridge's deck


class Stream:
    """The stream's own way in the lidar, and the lowest ground on it, as both are before a road is opened or closed."""

    def __init__(self, gr, river: np.ndarray):
        from .ras_cover import channel_line

        self.mapped, self.line = LineString(river), LineString(channel_line(gr, river))
        self.s = np.append(np.arange(0.0, self.line.length - 1.0, STEP), self.line.length)
        self.xy = shapely.get_coordinates(shapely.line_interpolate_point(self.line, self.s))
        d = np.gradient(self.xy, axis=0)
        side = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
        beside = max(10.0, gr.step)
        self.z = np.fmin.reduce([gr.at(self.xy + k * side) for k in (-beside, -beside / 2, 0.0, beside / 2, beside)])

    def meets(self, road: np.ndarray, i: int, far: float = np.inf) -> list[float]:
        """Where the stream crosses a road, in feet along the stream, the crossing nearest to the crest's point i first. A line that it does not cross is met beside that point, if it is not `far` away."""
        c = np.asarray(road[i], float)
        hit = shapely.get_coordinates(shapely.intersection(self.line, LineString(road)))
        if not len(hit):
            return [self.line.project(Point(c))] if self.line.distance(Point(c)) < far else []
        return [float(s) for s in shapely.line_locate_point(self.line, shapely.points(hit[np.argsort(np.hypot(*(hit - c).T))]))]


@dataclass
class _Side:
    """The stream on one side of a road, from the road outward."""
    e: np.ndarray  # feet along it
    xy: np.ndarray
    z: np.ndarray
    near: int  # where it is down at its bed first, if only in a hollow before another bank
    foot: int  # where nothing stands in its way any more
    tops: list[tuple[int, int, int]] = field(default_factory=list)  # the banks between the two: the highest place of each, and where it begins and ends
    listed: list[int] = field(default_factory=list)  # where it passes a road that is open, too, in fill that the lidar shows. xy is that road's own point at the stream there

    @property
    def seen(self) -> np.ndarray:
        """Its places that the lidar shows, from the road to the foot. Under a bank its way is a guess, and there the opening goes straight on."""
        low = self.z[:self.foot + 1] <= max(self.z[self.near], self.z[self.foot]) + HOLDS_FT
        low[[k for k in self.listed if k < self.foot]] = True
        return np.flatnonzero(low)


@dataclass
class Through:
    """The stream's way through a road."""
    s0: float  # where the stream meets the road, in feet along it
    c: np.ndarray  # the crest's point at the stream
    side: np.ndarray  # the way the road runs there, and up the valley from it, as vectors one foot long
    up: np.ndarray
    above: _Side
    below: _Side
    closed: list[LineString] = field(default_factory=list)  # banks that stay as they are
    opened: list[LineString] = field(default_factory=list)  # roads with an opening of their own, as wide as their own answer says

    @property
    def beds(self) -> tuple[float, float]:
        return float(self.above.z[self.above.foot]), float(self.below.z[self.below.foot])

    def line(self, own: bool = False) -> np.ndarray:
        """From the stream's bed above the road to its bed below: straight through under the top of the road at c, where road_ground.profile looks; own: where the stream crosses it itself."""
        top = [] if own else [self.c + TOP_FT * self.up, self.c, self.c - TOP_FT * self.up]
        return np.array([*self.above.xy[self.above.seen[::-1]], *top, *self.below.xy[self.below.seen]])

    def beside(self, x: np.ndarray) -> np.ndarray:
        """How far along the road from c the stream passes, x feet up the valley from it."""
        line = self.line()[::-1] - self.c
        return np.interp(x, np.maximum.accumulate(line @ self.up) + 1e-6 * np.arange(len(line)), line @ self.side)

    def told(self, words: str) -> str:
        """These words about the other banks that are open with the road, or nothing."""
        far = [f"{(x.e[k] + 5) // 10 * 10:,.0f} ft {where} it" for x, where in ((self.above, "above"), (self.below, "below")) for k, _, _ in x.tops]
        n = len(far) > 1
        return words.format(**{"is": "are" if n else "is", "bank": "banks" if n else "bank", "where": " and ".join(far)}) if far else ""


def way_through(gr, stream: Stream, line: np.ndarray, i: int, over: float, others: list[tuple[np.ndarray, int, bool]] = ()) -> Optional[Through]:
    """The stream's way through a road. over: the road's level. others: the crests of the other banks that have their own answer, each with the number of its point at the stream and whether it is open.
    The way ends before a closed one, and goes on through an open one where that is open: two roads can share one fill. What else stands in the stream close to the road belongs to it: its other roadway, a
    ramp, the far side of a wide fill. None where there is no lidar beside the road.

    The low ground was once looked for around points of the mapped stream, 40 ft and more from the road, and the opening was cut straight from the one to the other. At a narrow bank both could lie on
    the same side of it, and in a bend that way could miss the bank. Then the river stood behind an open road as behind a dam."""
    way, c = LineString(line), np.asarray(line[i], float)
    (_,), (up,) = _across(way, np.array([way.project(Point(c))]))
    side = np.array([-up[1], up[0]])
    s0, clear = stream.meets(line, i)[0], max(CLEAR_FT, 2.0 * gr.step)
    met = [(s - s0, np.asarray(o[k], float), opened) for o, k, opened in others for s in stream.meets(o, k, 150.0)[:1]]  # a crest runs on into the sides of the valley and can meet the stream there again

    def places(sign: int) -> np.ndarray:
        """The stream's places above the road (-1) or below it (1), clear of its bank, from the road outward."""
        e = sign * (stream.s - s0)
        on = np.flatnonzero((e > 0) & (e <= min([LONG_FT, *(sign * m for m, _, opened in met if sign * m > 0 and not opened)])) & np.isfinite(stream.z))
        on = on[np.argsort(e[on])]
        at = shapely.line_locate_point(way, shapely.points(stream.xy[on]))
        foot, u = _across(way, at) if len(on) else (stream.xy[on], stream.xy[on])
        return on[-sign * turn * ((stream.xy[on] - foot) * u).sum(axis=1) >= clear]

    for turn in (1.0, -1.0):  # a bank that winds along the stream can run the other way where the two meet
        found = [places(sign) for sign in (-1, 1)]
        if all(len(on) for on in found):
            break
    else:
        return None
    up, side = turn * up, turn * side
    down = max(float(stream.z[on].min()) for on in found)  # the stream gets as low as this on both sides
    down += max(HOLDS_FT, HOLDS * (over - down))
    out: list[_Side] = []
    for sign, on in zip((-1, 1), found):  # above the road, then below it
        far, there = sign * (stream.s[on] - s0), stream.z[on] <= down
        end = max(REACH_FT, float(far[np.argmax(there)]) + 100.0)
        if not there[far <= end][-1] and there[far > end].any():  # it would end on a bank
            end = float(far[there & (far > end)][0]) + 100.0
        on = on[far <= end]
        e, here = sign * (stream.s - s0), [(sign * m, p, opened) for m, p, opened in met if sign * m > 0]
        z = stream.z[on]
        low = float(z.min()) + 1.0 if sign < 0 else max(float(z.min()), float(out[0].z[out[0].foot])) + 0.5  # below the road: where the stream is as low as above it
        hold = max(HOLDS_FT, HOLDS * (over - float(z.min())))
        foot = _past_banks(z, int(np.argmax(z <= low)), low, hold, sign)
        ahead = np.lib.stride_tricks.sliding_window_view(np.pad(z, (0, 20), constant_values=np.inf), 21).min(axis=1)  # the next 100 ft
        near = min(int(np.argmax((z <= ahead + 1.0) & (z <= z[foot] + hold))), foot)
        x, to = _Side(e[on], stream.xy[on], z, near, foot), -sign * up
        first = int(np.argmax(z <= z[foot] + BESIDE * (z[:foot + 1].max() - z[foot])))  # land behind a levee can lie some feet lower than the stream
        if z[first:foot + 1].max() > z[first] + hold and _a_levee(gr, stream, way, x, first, foot, to):
            x.near = x.foot = first
        elif z[near:foot + 1].max() <= z[near] + hold:
            x.near = foot  # one bank, however wide
        else:
            high = np.flatnonzero(z[near:foot + 1] > z[foot] + max(LIKE_THE_ROAD * (over - z[foot]), hold)) + near
            for run in np.split(high, np.flatnonzero(np.diff(high) > 1) + 1) if len(high) else []:
                top = run[z[run] >= z[run].max() - 0.5]
                if not any(x.e[run[0]] - CLEAR_FT <= m <= x.e[run[-1]] + CLEAR_FT for m, _, opened in here if opened):  # that one opens itself
                    x.tops.append((int(top[(len(top) - 1) // 2]), int(run[0]), int(run[-1])))
        close = int(np.searchsorted(x.e, PLAIN_FT, "right"))
        if close > x.foot:  # no bank, but a stream's bed does not rise so much either
            k = _past_banks(z, x.foot, low, HUMP_FT, sign, close)
            if k > x.foot and not _a_levee(gr, stream, way, x, x.foot, k, to):
                x.foot = k
        for m, p, opened in here:
            k = int(np.argmin(np.abs(x.e - m)))
            if opened and m < x.e[x.foot] and k not in x.seen:
                x.xy[k] = p
                x.listed.append(k)
        out.append(x)
    return Through(s0, c, side, up, *out, *([LineString(o) for o, _, opened in others if opened == which] for which in (False, True)))


def _past_banks(z: np.ndarray, near: int, low: float, hold: float, sign: int, close: Optional[int] = None) -> int:
    """The first place, from the road outward, beyond which no bank stands in the stream's way that holds the water higher than `hold` feet. z: the stream's levels from the road outward. close: only banks
    among the first so many places count."""
    if sign < 0:  # it comes down to the road: no ground may stand above what the stream has come down to before
        came = np.minimum.accumulate(z[::-1])[::-1]
        shut = np.flatnonzero(z[near:close] > came[near:close] + hold) + near
        return near if not len(shut) else int(shut[-1] + np.argmax(z[shut[-1]:] <= came[shut[-1]] + 1.0))
    end = int(np.flatnonzero(z <= z[near:].min() + 1.0)[-1]) + 1  # another road can stand where the reach ends
    foot, close = near, min(end, close or end)
    while foot < close:
        top = foot + int(np.flatnonzero(z[foot:close] >= z[foot:close].max())[-1])
        if z[top] <= z[foot] + hold:
            break
        foot = top + int(np.argmax(z[top:end] <= max(low, float(z[top:end].min()))))
    return foot


def _a_levee(gr, stream: Stream, way: LineString, x: _Side, near: int, foot: int, to: np.ndarray) -> bool:
    """Whether the bank between two places of the stream's way stands beside the stream and not across it. Where a canal runs between levees with lower land behind them, its way in the lidar can lead over
    one of them. Then water that is half as deep as the bank is high gets on along the canal, out of a window around the place, and the stream on the map stays on this side of the bank. Another roadway
    can have a ditch along it that leads as far, but the stream on the map crosses it. to: the direction to this side of the road."""
    from scipy.ndimage import label

    p, level = x.xy[near], x.z[near] + BESIDE * (x.z[near:foot + 1].max() - x.z[near])
    win, q = _window(gr, p, max(REACH_FT, float(np.hypot(*(x.xy[foot] - p))) + 100.0))
    at = np.clip(shapely.line_locate_point(way, shapely.points(q.reshape(-1, 2))), 1e-6, way.length - 1e-6)
    beside, up = _across(way, at)
    here = (((q.reshape(-1, 2) - beside) * up).sum(axis=1) * np.sign(_across(way, np.array([way.project(Point(p))]))[1][0] @ to) > 0).reshape(win.shape)
    lab = np.pad(label(here & (np.nan_to_num(win, nan=np.inf) <= level), structure=np.ones((3, 3)))[0], 1)

    def there(points: np.ndarray, m: int) -> np.ndarray:
        """The stretches of low ground that these places lie in, or within m cells of them."""
        r, k = np.rint((q[0, 0, 1] - points[:, 1]) / gr.step).astype(int) + 1, np.rint((points[:, 0] - q[0, 0, 0]) / gr.step).astype(int) + 1
        near = [lab[np.clip(r + a, 0, lab.shape[0] - 1), np.clip(k + b, 0, lab.shape[1] - 1)] for a in range(-m, m + 1) for b in range(-m, m + 1)]
        return np.setdiff1d(near, [0])

    m = int(np.ceil(max(10.0, gr.step) / gr.step))  # Stream.z is the lowest ground so far to both sides
    on, edge = there(x.xy[[near]], m), np.concatenate([lab[1], lab[-2], lab[:, 1], lab[:, -2]])
    mapped = shapely.get_coordinates(shapely.segmentize(stream.mapped, gr.step))
    return bool(np.intersect1d(on, edge).size) and not np.intersect1d(there(x.xy[[foot]], m), there(mapped, 0)).size


def open_at(gr, t: Through, line: np.ndarray, wide: float, width: float, over: float) -> None:
    """Open a road at the stream. Over `wide` feet along it its fill goes, down to the ground of the valley on both sides, as under a bridge, and the stream goes through it with its own width, from its
    bed above through the crest's point at the stream (banks.find puts it where the ground is low on both sides) to its bed below. over: the road's level.

    The opening once had the depth of the stream over its whole width, a quarter more room than bridges have that the lidar shows."""
    way = LineString(line)
    _take_out(gr, t, way, t.c, wide, over, tuple(way.distance(Point(x.xy[x.near])) for x in (t.above, t.below)))
    _other_banks(gr, t, wide)
    _cut(gr, t, t.line(), t.beds, min(width, wide))


def keep_open(gr, stream: Stream, t: Through, wide: float, width: float) -> float:
    """An opening that the lidar shows stays as it is. But the stream goes through it, and through what else stands behind it, and its bed rises nowhere on the way. Returns how high the ground stood in
    its way at the road, 0 where it is free."""
    s, (a, b) = stream.s - t.s0, (t.above, t.below)
    on = np.flatnonzero((s >= -a.e[a.foot]) & (s <= b.e[b.foot]) & np.isfinite(stream.z))
    high = stream.z[on] - np.minimum.accumulate(stream.z[on])
    if high.max() > HUMP_FT:
        _other_banks(gr, t, wide)
        _cut(gr, t, t.line(True), np.minimum.accumulate([*a.z[a.seen[::-1]], *b.z[b.seen]]), width)
    own = float(high[(s[on] >= -a.e[a.near]) & (s[on] <= b.e[b.near])].max())
    return own if own > HUMP_FT else 0.0


def past_the_road(gr, t: Through, line: np.ndarray, width: float) -> None:
    """The road itself stays as it is, with a culvert or a bridge in it. But the stream runs on through the banks close behind it."""
    t.closed = [*t.closed, LineString(line)]
    _other_banks(gr, t, width)
    for x in (t.above, t.below):
        k = x.seen[x.seen >= x.near]
        if any(n < x.near for n in x.listed):  # an open road stands in the same fill
            _cut(gr, t, x.xy[np.union1d([0, *x.listed], k)], x.z[[x.foot, x.foot]], width)
        elif x.foot > x.near:
            _cut(gr, t, x.xy[k], x.z[k[[0, -1]]], width)


def _other_banks(gr, t: Through, wide: float) -> None:
    for x in (t.above, t.below):
        for k, begins, ends in x.tops:
            up = float((x.xy[k] - t.c) @ t.up)
            c = t.c + up * t.up + float(t.beside(np.array([up]))[0]) * t.side
            far = float(x.e[ends] - x.e[k]), float(x.e[k] - x.e[begins])  # away from the road and toward it
            _take_out(gr, t, LineString(c + np.outer([-1.0, 1.0], t.side) * (wide / 2 + 150.0)), c, wide, float(x.z[k]), far if x is t.above else far[::-1])


def _ground_beside(gr, way: LineString, c: np.ndarray, to: np.ndarray, side: np.ndarray, half: float, far: float) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """(distances from a bank, distances along it from c, the ground there) on one side of it, as far as the ground does not rise again to another one. A road can bend, and only ground on this side of all
    of it counts. to: the direction to that side. far: how far from the bank the stream is down at its bed. The fill reaches as far. None without lidar."""
    clear = max(CLEAR_FT, 2.0 * gr.step)
    d, t = np.arange(clear, max(PLAIN_FT, clear, far + PLAIN_FT / 2) + 1.0, gr.step), np.arange(-half - PLAIN_FT, half + PLAIN_FT + 1.0, gr.step)
    q = (c + d[:, None, None] * to + t[None, :, None] * side).reshape(-1, 2)
    foot, up = _across(way, shapely.line_locate_point(way, shapely.points(q)))
    off = ((q - foot) * up).sum(axis=1) * np.sign(_across(way, np.array([way.project(Point(c))]))[1][0] @ to)
    z = np.where(off >= clear, np.nan_to_num(gr.at(q), nan=np.inf), np.inf).reshape(len(d), len(t))
    low = z.min(axis=1)
    again = np.flatnonzero(np.isfinite(low) & (low > np.minimum.accumulate(low) + 3.0) & (d >= far))
    n = int(again[0]) if len(again) else len(d)
    return (d[:n], t, z[:n]) if np.isfinite(low[:n]).any() else None


def _take_out(gr, t: Through, way: LineString, c: np.ndarray, wide: float, over: float, far: tuple[float, float] = (0.0, 0.0)) -> None:
    """Take the fill of a bank out of an opening, down to the ground of the valley on both sides of it. way: the bank's line, c: its point in the stream, over: its level, far: as in _ground_beside, for the
    ground above and below it."""
    half, (up, along) = max(wide / 2, gr.step), ((c - t.c) @ t.up, (c - t.c) @ t.side)

    def shift(x: np.ndarray) -> np.ndarray:
        """So far the opening moves along the bank to hold the stream, x feet up the valley from c."""
        far = t.beside(x + up) - along
        return np.sign(far) * np.maximum(np.abs(far) - max(half - gr.step, 0.0), 0.0) * (np.abs(x) > TOP_FT)

    fills, plains = [], []
    for sign, away in zip((1.0, -1.0), far):
        got = _ground_beside(gr, way, c, sign * t.up, t.side, half, away)
        if got is None:
            return
        d, k, z = got
        plain = z.min(axis=0)
        there = np.isfinite(plain) & (np.abs(k - shift(sign * d)[:, None]) <= half)
        down = z <= np.where(np.isfinite(plain), plain + np.maximum(0.25 * (over - np.where(np.isfinite(plain), plain, over)), 1.0), -np.inf)
        gone = (down & there).sum(axis=1) >= 0.9 * np.maximum(there.sum(axis=1), 1)
        fills.append(float(d[np.argmax(gone)]) if gone.any() else float(d[-1]))
        plains.append((k[np.isfinite(plain)], plain[np.isfinite(plain)]))
    a, b = fills
    win, q = _window(gr, c, float(np.hypot(max(a, b), half + np.abs(shift(np.linspace(-b, a, 50))).max())) + 2 * gr.step)
    x, k = (q - c) @ t.up, (q - c) @ t.side
    part = np.clip((x + b) / (a + b), 0.0, 1.0)
    level = np.maximum(part * np.interp(k, *plains[0]) + (1.0 - part) * np.interp(k, *plains[1]), _bed(t.line(), t.beds, q))
    out = (x >= -b) & (x <= a) & (np.abs(k - shift(x)) <= half) & _free(t, shapely.points(q), way) & np.isfinite(win)
    win[out] = np.minimum(win[out], level[out])


def _cut(gr, t: Through, line: np.ndarray, beds: Sequence[float], width: float) -> None:
    """Let the stream through along a line, down to its bed. No ground is raised."""
    if len(line) < 2:
        return
    half, mid = max(width / 2, gr.step), (line.min(axis=0) + line.max(axis=0)) / 2
    win, q = _window(gr, mid, float(np.abs(line - mid).max()) + half + 2 * gr.step)
    way, p = LineString(line), shapely.points(q)
    x = shapely.line_locate_point(way, p)
    on = (shapely.distance(way, p) <= half) & (x > 0) & (x < way.length) & _free(t, p) & np.isfinite(win)  # not past its ends, where another road can stand
    win[on] = np.minimum(win[on], _bed(line, beds, q)[on])


def _free(t: Through, p: np.ndarray, own: Optional[LineString] = None) -> np.ndarray:
    """Which of these points stand on no bank that stays as it is. own: this road's line, for an opening as wide as this road's. Other open roads can be less wide open, but two lines can meet at the stream."""
    out = np.ones(p.shape, bool)
    for o in t.closed:
        out &= shapely.distance(o, p) >= CLEAR_FT
    for o in t.opened if own is not None else ():
        out &= (shapely.distance(o, p) >= CLEAR_FT) | (shapely.distance(own, p) < CLEAR_FT)
    return out


def _bed(line: np.ndarray, beds: Sequence[float], q: np.ndarray) -> np.ndarray:
    """The stream's bed along its way through a road, beside each point. beds: its level at each point of the line, or at both ends."""
    x = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    return np.interp(shapely.line_locate_point(LineString(line), shapely.points(q)), x if len(beds) == len(x) else x[[0, -1]], beds)


def _window(gr, mid: np.ndarray, far: float) -> tuple[np.ndarray, np.ndarray]:
    """The ground within `far` feet of a point, as a part of the grid itself, and where its cells lie."""
    r0, r1 = (int(np.clip((gr.y1 - y) / gr.step, 0, gr.z.shape[0])) for y in (mid[1] + far, mid[1] - far))
    c0, c1 = (int(np.clip((x - gr.x0) / gr.step, 0, gr.z.shape[1])) for x in (mid[0] - far, mid[0] + far))
    win = gr.z[r0:r1 + 1, c0:c1 + 1]
    Y, X = np.mgrid[r0:r0 + win.shape[0], c0:c0 + win.shape[1]]
    return win, np.stack([gr.x0 + (X + 0.5) * gr.step, gr.y1 - (Y + 0.5) * gr.step], axis=-1)
