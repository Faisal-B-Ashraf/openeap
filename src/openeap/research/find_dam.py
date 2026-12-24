"""Find the dam itself in the lidar. The National Inventory of Dams gives a point that can lie hundreds of feet from the dam, on the hillside beside
it or on another stream, and everything that is measured there is then wrong while nothing looks broken.

A dam is a long level crest across the stream where the ground falls away right below it, with water or lower ground on its upstream side. The
search moves such a line along the stream, turns it, and keeps the place where most of that is true.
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
KEEP = 14  # so many of the best lines are looked at closely,
APART_FT, EACH = 500.0, 3  # but no more than so many on each stretch of the stream of this length
SURE = 0.6  # a dam that shows clearly has this much of its crest, of the drop below it and of the water or lower ground above it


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


def find(z: Callable[[np.ndarray], np.ndarray], stream: np.ndarray, length_ft: float, height_ft: float, step_ft: float = 30.0) -> Optional[Found]:
    """z: ground elevation (ft) at points (n by 2, feet from the inventory's point), NaN where unknown. stream: the stream through the reservoir and
    past the dam, downstream order, same feet."""
    p = np.asarray(stream, float)
    p = p[np.r_[True, np.hypot(*np.diff(p, axis=0).T) > 0.01]]
    if len(p) < 2 or not length_ft > 0 or not height_ft > 0:
        return None
    sta = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    at = lambda s: np.column_stack([np.interp(s, sta, p[:, 0]), np.interp(s, sta, p[:, 1])])  # noqa: E731
    fine = np.arange(0.0, sta[-1], 25.0)
    away = np.hypot(*at(fine).T)
    if not len(fine) or away.min() > NEAR_FT:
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
        return Found(float(c[0]), float(c[1]), (float(dn[0]), float(dn[1])), g["level"], m, g["crest"], g["drop"], g["pool"], g["fall"], g["water"] if math.isfinite(g["water"]) else None, self.H, score, g["brim"] > 0)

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
