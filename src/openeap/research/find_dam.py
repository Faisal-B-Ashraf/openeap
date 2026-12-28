"""Find the dam itself in the lidar. The National Inventory of Dams gives a point that can lie hundreds of feet from the dam, on the hillside beside
it or on another stream, and everything that is measured there is then wrong while nothing looks broken.

A dam is a long level crest across the stream where the ground falls away right below it, with water or lower ground on its upstream side. The
search moves such a line along the stream, turns it, and keeps the place where most of that is true.

It goes by the length of the dam on record. Where no record gives one, it finds the dam with a line of another length, and a walk along the crest to both of its ends measures the length.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

AROUND_FT = 3000.0  # how far along the stream from the inventory's point the search goes
NEAR_FT = 1200.0  # and how far from the stream that point may be
LEVEL_FT = 1.5  # a crest is level within this
WATER_FT = 0.15  # lidar terrain shows a lake as exactly level
FLAT_FT = 0.05  # and nothing else is that level, row after row: of the ground above 270 crests a lake took 13% to 90% within this, and the floor of a dry valley at most 9%
LAKE, ROWS, UNDER = 0.12, 5, 0.1  # so much of the ground above the crest lies on the lake's level, in so many rows 20 ft apart, and no more than so much lies lower
SHARP = 0.6  # and so much of the ground within three times that. Of a level field with the lidar's noise on it, a third
KEEP = 14  # so many of the best lines are looked at closely,
APART_FT, EACH = 500.0, 3  # but no more than so many on each stretch of the stream of this length
SURE = 0.6  # a dam that shows clearly has this much of its crest, of the drop below it and of the water or lower ground above it
# The walk to the ends of a dam. At 205 dams with a length on record, found with a line of 500 ft, it comes within a quarter of that length at 80% and within half at 92%. The middle one is 1.00 of it
STEP_FT, BESIDE_FT, SHIFT_FT = 10.0, 36.0, 5.0  # it goes on in such steps, looks for the top of the crest so far to both sides, and moves over to it by so much in a step
HIGHER_FT, LOWER_FT, OVER_LAKE_FT = 3.0, 2.5, 1.0  # the top stays within this of its level in the middle, or is lower and still so far above the lake
WATERLINE_FT = 0.5  # what lies no higher over the lake than this is the lake
FALLS_FT, FALLS = 1.5, 0.06  # and the ground below it lies so much lower, in feet and as a share of the dam's height
GOES_ON_FT = {"low": 300.0, "high": 200.0, "level": 60.0}  # over such a stretch it may be lower (a spillway) or higher (a hump), or the ground beside it as high as its top. After more the dam has ended before it


@dataclass
class Found:
    x: float  # feet east and north of the inventory's point: where the stream passes under the crest
    y: float
    down: tuple[float, float]  # unit vector square to the crest, downstream
    crest_ft: float  # elevation of the crest
    middle_ft: float  # the crest's middle, feet to the left of (x, y) looking downstream
    crest_share: float  # share of its length that lidar shows at that elevation
    drop_share: float  # share of its middle where the ground falls away right below it, by half the dam's height at its foot
    pool_share: float  # share of its middle with water or lower ground above it
    drop_ft: float  # from the crest to the lowest ground at its foot
    water_ft: Optional[float]  # level water above the dam
    height_ft: float  # the dam's height on record
    score: float
    brim: bool = False  # the lidar shows level water right up to the drop, so `crest_ft` is the water and the crest is that or higher
    others: list["Found"] = field(default_factory=list)  # other dams that the lidar shows as clearly on this stream, the likeliest first

    @property
    def away_ft(self) -> float:
        return math.hypot(self.x, self.y)

    @property
    def clear(self) -> bool:
        """There is a bank of the dam's length across the stream here. That can also be a road, or a natural neck between two lakes."""
        return min(self.crest_share, self.drop_share, self.pool_share) >= SURE

    @property
    def sure(self) -> bool:
        """It also holds a lake, and it is about as high as the dam on record."""
        lake = self.water_ft is not None and self.water_ft - (self.crest_ft - self.drop_ft) > 0.15 * self.height_ft
        return self.clear and lake and 0.45 <= self.drop_ft / self.height_ft <= 1.6


def find(z: Callable[[np.ndarray], np.ndarray], stream: np.ndarray, length_ft: float, height_ft: float, step_ft: float = 30.0, near_ft: float = NEAR_FT) -> Optional[Found]:
    """z: ground elevation (ft) at points (n by 2, feet from the inventory's point), NaN where unknown. stream: the stream through the reservoir and
    past the dam, downstream order, same feet. near_ft: how far from the point it may run."""
    p = np.asarray(stream, float)
    p = p[np.r_[True, np.hypot(*np.diff(p, axis=0).T) > 0.01]]
    if len(p) < 2 or not length_ft > 0 or not height_ft > 0:
        return None
    sta = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    at = lambda s: np.column_stack([np.interp(s, sta, p[:, 0]), np.interp(s, sta, p[:, 1])])  # noqa: E731
    fine = np.arange(0.0, sta[-1], 25.0)
    away = np.hypot(*at(fine).T)
    if not len(fine) or away.min() > near_ft:
        return None
    s0 = float(fine[away.argmin()])
    q = _Lines(z, at, float(sta[-1]), float(length_ft), float(height_ft))
    places = np.arange(max(s0 - AROUND_FT, 0.0), min(s0 + AROUND_FT, sta[-1]) + 1.0, step_ft)
    turns, mids = np.arange(-60.0, 61.0, 10.0), np.linspace(-0.4, 0.4, 9)
    rough = np.stack([q.look(places, a, mids, 41)["score"] for a in turns])
    stretch = (places // APART_FT).astype(int)
    looked: dict[int, int] = {}
    lines = []
    while len(lines) < KEEP:
        i, j, k = np.unravel_index(int(rough.argmax()), rough.shape)
        if not np.isfinite(rough[i, j, k]):
            break
        rough[max(i - 1, 0):i + 2, max(j - 2, 0):j + 3, max(k - 1, 0):k + 2] = -np.inf
        looked[stretch[j]] = looked.get(stretch[j], 0) + 1
        if looked[stretch[j]] == EACH:
            rough[:, stretch == stretch[j]] = -np.inf
        near = np.clip(places[j] + np.arange(-step_ft, step_ft + 1.0, step_ft / 4), 0.0, sta[-1])
        lines += [x for x in [q.closely(near, turns[i], mids[k])] if x is not None]
    if not lines:
        return None
    clear = [x for x in lines if min(x[4][n] for n in ("crest", "drop", "pool")) >= SURE]
    if not clear:
        return q.found(max(lines, key=lambda x: x[0]))
    clear.sort(key=lambda x: -x[0])
    dams: list[tuple] = []  # the best line of each dam: there can be more than one on the stream
    for x in clear:
        if all(np.hypot(*(q.middle(x) - q.middle(y))) > APART_FT for y in dams):
            dams.append(x)
    dams.sort(key=q.likely, reverse=True)
    first, *others = (q.found(x) for x in dams)
    first.others = others
    return first


@dataclass
class Crest:
    """A dam's crest from end to end."""
    left_ft: float  # along it, from the middle of the line that the search found
    right_ft: float
    why: tuple[str, str]  # what comes beyond its left and its right end: "low", "high" or "level" ground, or "unknown" where there is no lidar
    path: np.ndarray  # n by 2, feet from the inventory's point, from the left end to the right one
    level_ft: float

    @property
    def length_ft(self) -> float:
        return self.left_ft + self.right_ft


def walk(z: Callable[[np.ndarray], np.ndarray], f: Found) -> Crest:
    """How long a dam is that the search has found, by its crest in the lidar. z: ground elevation as for `find`, as far as the ends."""
    left = np.array([-f.down[1], f.down[0]])
    middle = np.array([f.x, f.y]) + f.middle_ft * left
    down = np.array(f.down)
    tops = [t for t, *_ in (_top(z, middle + s * left, down) for s in np.arange(-150.0, 151.0, STEP_FT)) if t <= f.crest_ft + 8.0]  # NaN is not among them
    level = max(float(np.median(tops)), f.crest_ft) if tops else f.crest_ft
    begin = middle + float(np.nan_to_num(np.clip(_top(z, middle, down)[1], -30.0, 30.0))) * down
    (a, by_a, one), (b, by_b, other) = (_to_the_end(z, f, begin, side * left, side, level) for side in (1.0, -1.0))
    return Crest(a, b, (by_a, by_b), np.array(one[::-1] + other[1:]), level)


def _top(z, at: np.ndarray, down: np.ndarray) -> tuple[float, float, bool]:
    """The highest ground across the crest at a place, how far downstream of it that lies, and whether it is a crest, with nothing higher towards either side."""
    d = np.arange(-BESIDE_FT, BESIDE_FT + 0.1, 6.0)
    v = z(at + d[:, None] * down)
    if not np.isfinite(v).any():
        return math.nan, math.nan, False
    top, near = float(np.nanmax(v)), v[np.abs(d) <= BESIDE_FT / 2]
    return top, float(d[v >= top - 0.4].mean()), bool(np.isfinite(near).any() and top - np.nanmax(near) <= 0.4)


def _to_the_end(z, f: Found, at: np.ndarray, ahead: np.ndarray, side: float, level: float) -> tuple[float, str, list[np.ndarray]]:
    """Along the crest to one end: feet, what comes beyond it, and the way."""
    lowest = level - LOWER_FT if f.water_ft is None else min(max(level - LOWER_FT, f.water_ft + WATERLINE_FT), f.water_ft + OVER_LAKE_FT)
    falls, below = max(FALLS_FT, FALLS * f.height_ft), np.linspace(24.0, 1.4 * (12.0 + 2.6 * f.height_ft) + 20.0, 8)
    way, went, end, off, beyond = [at], 0.0, 0.0, 0.0, ""
    while True:
        down = side * np.array([ahead[1], -ahead[0]])
        q = at + STEP_FT * ahead
        top, aside, crest = _top(z, q, down)
        if math.isnan(top):
            return end, "unknown", way
        went += STEP_FT
        fits = crest and lowest <= top <= level + HIGHER_FT
        shift = float(np.clip(aside, -SHIFT_FT, SHIFT_FT)) if fits else 0.0
        foot = z(q + (shift + below)[:, None] * down)
        if fits and np.isfinite(foot).any() and min(top, level) - np.nanmin(foot) >= falls:
            new = q + shift * down
            ahead = 0.7 * ahead + 0.3 * (new - at) / np.hypot(*(new - at))
            ahead, at, end, off, beyond = ahead / np.hypot(*ahead), new, went, 0.0, ""
            way.append(at)
            continue
        here = "high" if top > level + HIGHER_FT else "low" if top < lowest else "level"
        beyond = beyond if beyond and (beyond == "low" or here == "level") else here
        at, off = q, off + STEP_FT
        if off >= GOES_ON_FT[beyond]:
            return end, beyond, way


class _Lines:
    """Scores lines across the stream as dams."""

    def __init__(self, z, at, end: float, length: float, height: float):
        self.z, self.at, self.end, self.L, self.H, self.toe = z, at, end, length, height, 12.0 + 2.6 * height

    def look(self, places: np.ndarray, turn: float, mids: np.ndarray, points: int) -> dict:
        """The lines at these places along the stream, turned by so many degrees off square, one row per place and one column per middle (in lengths of the dam)."""
        H, toe = self.H, self.toe
        c = self.at(places)
        flow = self.at(np.minimum(places + 250.0, self.end)) - self.at(np.maximum(places - 250.0, 0.0))
        th = np.arctan2(flow[:, 1], flow[:, 0]) + math.radians(turn)
        dn, lf = np.column_stack([np.cos(th), np.sin(th)]), np.column_stack([-np.sin(th), np.cos(th)])
        t = np.linspace(-0.5, 0.5, points)
        every = np.unique(np.round((mids[:, None] + t[None, :]).ravel(), 5))  # the lines at one place share most of their points
        k = np.searchsorted(every, np.round(mids[:, None] + t[None, :], 5))
        line = c[:, None, :] + (every * self.L)[None, :, None] * lf[:, None, :]
        z = lambda d: self.z((line + d * dn[:, None, :]).reshape(-1, 2)).reshape(line.shape[:2])[:, k]  # noqa: E731
        mid = np.abs(t) <= 0.3
        with np.errstate(all="ignore"):
            top = np.stack([z(d) for d in (-10.0, 0.0, 10.0)])
            ridge = np.fmax.reduce(top)
            level = np.nanmedian(ridge[:, :, mid], axis=2)
            off = ridge - level[:, :, None]
            crest = (np.abs(off) < LEVEL_FT).mean(axis=2)
            foot = level[:, :, None] - np.fmin(z(toe), z(1.3 * toe))[:, :, mid]
            step = level[:, :, None] - z(10.0 + 1.3 * H)[:, :, mid]  # right below it too: a line out in the lake has the drop only further down
            drop = ((foot > 0.5 * H) & (step > 0.2 * H)).mean(axis=2)
            back = level[None, :, :, None] - np.stack([z(-d) for d in (toe + 60.0, toe + 160.0)])[:, :, :, mid]
            lower = (back > 1.0).all(axis=0).mean(axis=2)
            shown = np.isfinite(back)
            w = np.nanmedian(np.moveaxis(back, 0, 2).reshape(*level.shape, -1), axis=2)
            still = np.abs(back - w[None, :, :, None]) < WATER_FT
            wet = np.where(shown.sum(axis=(0, 3)) > 8, (still & shown).sum(axis=(0, 3)) / np.maximum(shown.sum(axis=(0, 3)), 1), 0.0)
            brim = np.where(wet > 0.6, (still & (np.abs(back) < 0.5)).all(axis=0).mean(axis=2), 0.0)  # level water right up to the drop: the crest itself does not show
            pool = np.maximum(lower, 0.9 * brim)
            fall = np.nanmax(foot, axis=2)
            weakest = np.minimum(np.minimum(crest, drop), pool)  # a dam has all three; a shore or a road bank has two of them
            score = 0.6 * crest + 0.5 * drop + 0.4 * pool + 0.7 * weakest + 0.15 * wet - 0.12 * np.hypot(*c.T)[:, None] / 1000.0 - 0.002 * abs(turn) - 0.25 * np.abs(mids)[None, :]
        good = (np.isnan(top).mean(axis=(0, 3)) <= 0.2) & (crest >= 0.35) & (drop >= 0.2)
        return {"score": np.where(good & np.isfinite(score), score, -np.inf), "at": c, "down": dn, "mids": mids, "level": level, "crest": crest, "drop": drop, "pool": pool, "fall": fall, "wet": wet,
                "water": np.where(wet > 0.6, level - w, np.nan), "brim": brim > lower}

    def closely(self, places: np.ndarray, turn: float, mid: float) -> Optional[tuple]:
        """(score, place, direction downstream, feet from there to the crest's middle, what was measured) of the best line around a rough one."""
        best = None
        for a in np.arange(turn - 10.0, turn + 10.1, 2.0):
            got = self.look(places, a, np.clip(mid + np.arange(-0.1, 0.11, 0.025), -0.5, 0.5), 61)
            u, m = np.unravel_index(int(got["score"].argmax()), got["score"].shape)
            if np.isfinite(got["score"][u, m]) and (best is None or got["score"][u, m] > best[0]):
                best = (float(got["score"][u, m]), got["at"][u], got["down"][u], float(got["mids"][m]) * self.L, {n: float(got[n][u, m]) for n in ("level", "crest", "drop", "pool", "fall", "water", "brim", "wet")})
        return best

    @staticmethod
    def middle(line: tuple) -> np.ndarray:
        _, c, dn, m, _ = line
        return c + m * np.array([-dn[1], dn[0]])

    def from_point(self, line: tuple) -> float:
        """Feet from the inventory's point to a line."""
        _, c, dn, m, _ = line
        left = np.array([-dn[1], dn[0]])
        return float(np.hypot(*(c + np.clip(-(c @ left), m - self.L / 2, m + self.L / 2) * left)))

    def likely(self, line: tuple) -> float:
        """How likely this dam is the one in the inventory: it shows clearly, it lies near the point, it holds a lake, and the ground falls from it by about the height on record."""
        g = line[4]
        fall = max(g["fall"], 1.0) / (0.85 * self.H)
        return min(g["crest"], g["drop"], g["pool"], 0.9) - 0.25 * self.from_point(line) / 1000.0 + 0.25 * g["wet"] - 0.6 * max(abs(math.log(fall)) - 0.4, 0.0)

    def found(self, line: tuple) -> Found:
        score, c, dn, m, g = line
        c, g = self.on_top(c, dn, m, g)
        water = g["water"] if math.isfinite(g["water"]) else self.lake(c, dn, m, g["level"])
        return Found(float(c[0]), float(c[1]), (float(dn[0]), float(dn[1])), g["level"], m, g["crest"], g["drop"], g["pool"], g["fall"], water, self.H, score, g["brim"] > 0)

    def lake(self, c: np.ndarray, dn: np.ndarray, m: float, level: float) -> Optional[float]:
        """The level of a lake anywhere on the ground above the crest, None without one. `look` asks for water in two rows, and misses a lake whose shore runs across them: at 16 of 270 dams, some of them
        with their point far away in that lake."""
        t, d = np.linspace(-0.3, 0.3, 41) * self.L + m, np.arange(30.0, self.toe + 401.0, 20.0)
        z = self.z((c + t[:, None] * np.array([-dn[1], dn[0]]) - d[:, None, None] * dn).reshape(-1, 2)).reshape(len(d), len(t))
        with np.errstate(invalid="ignore"):
            low = np.sort(z[z < level - 1.0])
            if not len(low):
                return None
            as_high = np.searchsorted(low, low + 2 * FLAT_FT, "right") - np.arange(len(low))
            i = int(as_high.argmax())
            water = float(low[i + (as_high[i] - 1) // 2])
            off, shown = np.abs(z - water), np.isfinite(z).sum()
            flat = off <= FLAT_FT
            found = flat.sum() >= max(LAKE * shown, SHARP * (off <= 3 * FLAT_FT).sum()) and (flat.mean(axis=1) > 0.2).sum() >= ROWS and (z < water - 1.0).sum() <= UNDER * shown
        return water if found else None

    def on_top(self, c: np.ndarray, dn: np.ndarray, m: float, g: dict) -> tuple[np.ndarray, dict]:
        """The line moved to the top of the crest: the search likes the edge right above the drop. Where a lake stands right up to it, that edge is all there is."""
        t = np.linspace(-0.3, 0.3, 25) * self.L + m
        d = np.arange(-60.0, 31.0, 7.5)
        line = c + t[:, None] * np.array([-dn[1], dn[0]])
        with np.errstate(all="ignore"):
            level = np.nanmedian(np.stack([self.z(line + x * dn) for x in d]), axis=1)
        if not np.isfinite(level).any():
            return c, g
        top = float(np.nanmax(level))
        k = int(np.flatnonzero(level >= top - 0.3)[-1])
        return c + d[k] * dn, {**g, "level": max(g["level"], top), "fall": g["fall"] + max(top - g["level"], 0.0)}
