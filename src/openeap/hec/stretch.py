"""The friction of a whole stretch of FEMA's sections at once, for the finite volume solver that a dam failure runs on (their_friction.py).

Section by section, from the lowest one up, each could have the n with which the water above it stands where the study has it. At a narrow place no n does that. Below a dam in Iowa (IA03515) the water speeds up there from 4 to 8.5 ft/s and
slows down again, and the solver holds it 0.9 ft higher above that place. The section got the least n that it may have to make up for it, and the three above it stood 0.6 to 1 ft too low with the most that they may have. So the sections are
weighed together: the friction whose levels miss those of the study by the least sum of squares. On paper that brought 73 more of 4,189 sections at 78 dams within half a foot, and misses of more than 2 ft at 6 dams instead of 10.

The solver has its levels in cells between the sections, and at a section it writes the higher one of the two beside it. So on the way up the river nothing counts from below but the height of the cell above the last section: for each height
there is one best way to it, and the best ways to the heights of the next cell go on from those."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

import numpy as np

TWO_G = 64.4  # ft/s2
STEP, DOWN, UP = 0.025, -3.0, 2.0
E = np.round(np.arange(DOWN, UP + STEP / 2, STEP), 4)  # ft over the study's level at a section: the heights among which the best way is looked for
ZERO = int(np.abs(E).argmin())
PASSES = 3  # how fast the water comes to a section hangs on the level at the one above it, which is known after a pass
CHANGES = 0.001  # square feet that e times as much friction counts for: of two ways that come as close to the study's levels, the one that changes less
LEFT_FT, PAYS_FT = 0.25, 0.1  # water above a road this little too high is left alone, and so is a roughness that would bring it down by less than this. At 28 dams that gave the same sections within half a foot with a change at 14 roads instead of 45


@dataclass
class Road:
    """A structure across the river: the water above it goes by its table.

    But at a bridge or culvert the solver takes the higher one of two levels: the table's, and the one that its equation for an open river gives over the section above the road. That explained the water above 242 of 247 of FEMA's bridges and
    culverts within 0.1 ft, the table alone above 226. Most often it is a road deep under water, whose table has nearly no fall."""
    share: float  # of a level's error below it, what is left of it above by the table
    open: Optional["Open"] = None  # the section above a bridge or culvert, as if there were no road

    def above(self, level: float, cell: float, below: float) -> tuple[float, float]:
        """(how far off the study's level the water above it stands, so many times the friction of the section above it: less than the study's where that brings the water closer to the table's level by enough to pay). level, cell: how far off it
        is below the road, as written there and in the cell between the two sections; below: the study's level there."""
        table = level * self.share
        if self.open is None or (as_is := float(self.open.above(below + cell, 1.0))) <= table:
            return table, 1.0
        to = max(LEFT_FT, table, float(self.open.above(below + cell, self.open.least)))
        return (to, float(np.clip(self.open.needs(to, below + cell), self.open.least, 1.0))) if as_is - to >= PAYS_FT else (as_is, 1.0)


class Open:
    """A section with nothing across the river right below it."""

    def __init__(self, top: float, q: float, area: np.ndarray, volume: np.ndarray, far: np.ndarray, least: float, most: float):
        """top: the study's level there; q: its flow; area, volume: flow area and conveyance (their_friction.parts) of the three parts of the section with the water at top + E; far: how far its friction acts in each part; least, most: so many
        times as large its friction can be."""
        self.top, self.least, self.most, self.area = top, least, most, area
        a = area.sum(axis=1)
        self.way, self.speed = a / (area / np.maximum(far, 1e-9)).sum(axis=1), q / a
        self.friction, self.gets_going = self.way * (q / volume.sum(axis=1)) ** 2, np.zeros(len(E))  # ft

    def after(self, area: np.ndarray, speed: float, lengths: np.ndarray) -> None:
        """The height that the water needs to get faster on the way from the section above, or gains where it slows down. area, speed: there; lengths: the way from there."""
        both = self.area + area
        self.gets_going = self.way * self.speed * (self.speed - speed) * 2 / TWO_G / ((both * lengths).sum(axis=1) / both.sum(axis=1))

    def above(self, below, times: float):
        """How far off the study's level the cell above it stands, over a cell that stands at `below`, with so many times the friction."""
        e = below - self.top
        loses = np.interp(e, E, times * self.friction + self.gets_going)
        return np.where(loses > 0, np.interp(below, np.maximum.accumulate(self.top + E - times * self.friction - self.gets_going), E), e + loses)

    def needs(self, e, below):
        """So many times the friction puts the cell above it at e over the study's level."""
        at = np.maximum(e, below - self.top)  # the level that the section itself has
        return (self.top + e - below - np.interp(at, E, self.gets_going)) / np.interp(at, E, self.friction)


def _next(e) -> np.ndarray:
    return np.clip(np.floor((e - DOWN) / STEP + 0.5), 0, len(E) - 1).astype(int)


def friction(rows: list[Union[Open, Road, None]], top: list[Optional[float]], speeds: list[Optional[tuple[np.ndarray, float]]], lengths: list[np.ndarray]) -> tuple[dict[int, float], list[float]]:
    """(by section: so many times its friction, how far off the study's levels the solver then writes the water). rows: what stands between each section and the next one, from the dam down: the section itself where nothing does (Open), a
    structure (Road), None where the study has nothing to say. top: the study's levels; speeds: (area of its three parts, speed) of the flow at a section; lengths: the way to the next section."""
    order, off, out = list(reversed(range(len(rows)))), [0.0] * (len(rows) + 1), {}
    holds = [isinstance(x, Road) for x in rows]
    for _ in range(PASSES):
        for i, x in enumerate(rows):
            x = x.open if isinstance(x, Road) else x
            if x is not None and i and speeds[i - 1] is not None:
                up, (area, speed) = rows[i - 1], speeds[i - 1]
                if (up := up.open if isinstance(up, Road) else up) is not None:
                    k = _next(off[i - 1])
                    area, speed = up.area[k], up.speed[k]
                x.after(area, speed, lengths[i - 1])
        aims = _best(rows, top, order, holds)
        cell = level = 0.0  # how far off the study's levels the cell above the last section stands, and the water that is written there
        for i in order:
            x = rows[i]
            if isinstance(x, Open):
                below = top[i + 1] + cell
                times = float(x.needs(aims[i], below))
                if i and holds[i - 1] and aims[i] <= below - x.top + STEP and (most := float(x.needs(below - x.top, below))) > 0:  # any friction up to this one leaves the water below a structure at the level of the lower cell
                    times = min(max(times, 1.0), most)
                times = out[i] = float(np.clip(times, x.least, x.most))
                cell = float(x.above(below, times))
                level = max(cell, below - x.top)
            elif x is not None:
                cell, times = x.above(level, cell, top[i + 1])
                level = cell
                out.pop(i, None)
                if times < 1.0:
                    out[i] = times
            else:
                cell = level = 0.0
            off[i] = level
    return out, off


def _best(rows: list, top: list, order: list[int], holds: list[bool]) -> dict[int, float]:
    """The heights of the cells above the sections, over the study's levels, on the best way up the whole stretch."""
    every, least, back = np.arange(len(E)), np.full(len(E), np.inf), []  # least: the smallest sum up to here by the height of the last cell
    least[ZERO] = 0.0
    for i in order:
        x = rows[i]
        if isinstance(x, Open):
            below = top[i + 1] + E
            low, high, same = _next(x.above(below, x.least)), _next(x.above(below, x.most)), _next(below - x.top)
            times = np.clip(x.needs(np.broadcast_to(E[:, None], (len(E), len(E))), below[None]), x.least, x.most)
            sums = least[None] + np.maximum(E[:, None], below[None] - x.top) ** 2 + CHANGES * np.abs(np.log(times))
            can = (every[:, None] >= low[None]) & (every[:, None] <= high[None])
            if i and holds[i - 1]:  # the water that is written below a structure is what its table goes by, and that is the lower cell's where this one stands lower
                can = can & (every[:, None] >= same[None]) | (every[:, None] == same[None]) & (low <= same)[None]
            sums = np.where(can, sums, np.inf)
            way = sums.argmin(axis=1)
            least = sums[every, way]
        elif x is not None:
            to, sums, way = _next(np.array([x.above(e, e, top[i + 1])[0] for e in E])), np.full(len(E), np.inf), np.zeros(len(E), int)
            for j in np.argsort(-least, kind="stable"):  # the best one last
                sums[to[j]], way[to[j]] = least[j], j
            least = sums + E**2
        else:
            way = np.full(len(E), int(least.argmin()))
            least = np.full(len(E), np.inf)
            least[ZERO] = 0.0
        back.append(way)
    j, out = int(least.argmin()), {}
    for i, way in zip(reversed(order), reversed(back)):
        out[i], j = float(E[j]), int(way[j])
    return out


__all__ = ["E", "Open", "Road", "friction"]
