"""A narrow slot in the study's cross sections at steep falls of the riverbed.

HEC-RAS's 1D finite volume solver has the water's level in cells between the cross sections. At a section it takes that of the cell above, with area and conveyance to match. Where the bed falls steeply it takes a lower one. HEC's manuals don't say so,
the rule in `at_section` came out of HEC-RAS 6.6's own results: 1,257 of 1,260 cross sections on 27 rivers of FEMA's stood within 0.02 ft of it, 79 of them at such a fall.

The friction there counts at that lower level. It comes out far too large, and the water ABOVE the fall stands too high. Below a dam in Oklahoma (OK22064) that was up to 1.3 ft with FEMA's 100-year flood in the river, although its roughness had been
carried over to that solver (their_friction.py). Above a fall of 18 ft in Iowa (IA01052) the level went up and down by 5 ft every three hours and never came to rest.

The rule looks only at how deep the water is over the lowest points of three cross sections. So a slot 0.1 ft wide that goes down far enough puts the right level back. It holds and carries next to nothing. It stands beside the channel, because a wet wall
in the channel would slow down all of its water. HEC-RAS has a means of its own to smooth a riverbed, the pilot channel. It takes its area away from the channel above it, and with it the same creek stood 0.4 to 0.6 ft too high."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

SPARE = 1.15  # the water is at least so many times as deep as the rule asks for: another flood doesn't stand at the level of the study's
LEAST_FT = 0.05  # a slot that goes less deep than that isn't worth one


def at_section(upper: float, lower: float, beds: tuple[float, float, float]) -> float:
    """The level that HEC-RAS's finite volume solver takes at a cross section. upper, lower: the levels of the cells above and below it; beds: the lowest point of the section above it, its own and that of the section below it."""
    bed, low = min(beds[:2]), min(beds[1:])
    deep, under, fall = upper - bed, max(lower - bed, 0.0), bed - low
    if deep >= 2 * fall or lower >= upper:
        return max(upper, lower)
    return upper - (deep - under) * (1 - (deep + under) / (2 * fall)) * min(1.0, 2.0 - deep / fall)


def cut(out: list, top: Sequence[Optional[float]]) -> None:
    """Give the study's sections in this row (ras1d.Section) the slots that they need, from the lowest one up: a slot makes the bed of the section above it fall farther. top: how high the study's flood stands at each of them. None right above a
    structure, whose own curves say how high the water stands there."""
    bed = [float((x if x.theirs is None else x.theirs).z.min()) for x in out]
    for i in range(len(out) - 2, 0, -1):
        t = out[i].theirs
        if t is None or top[i] is None or t.after or t.closed:
            continue
        first, below = min(bed[i - 1], bed[i]), min(bed[i], bed[i + 1])
        low = (top[i] + 2 * SPARE * below) / (1 + 2 * SPARE)
        if top[i] - first < 2 * SPARE * (first - below) and bed[i] - low >= LEAST_FT:
            out[i].theirs = t.with_slot(round(low, 2))
            bed[i] = round(low, 2)


def without(ground: np.ndarray) -> np.ndarray:
    """The ground of a cross section out of a HEC-RAS file, rows of (station, elevation), without a slot of ours: it is no ground, and the depth of the water doesn't count from its bottom."""
    s, z = np.asarray(ground, float).T
    if len(s) < 4:
        return ground
    wide, upright = np.diff(s), abs(np.diff(s)) < 2e-3
    i = np.flatnonzero(upright[:-2] & upright[2:] & (wide[1:-1] > 0.05) & (wide[1:-1] < 0.15) & (abs(z[1:-2] - z[2:-1]) < 2e-3) & (z[1:-2] < np.minimum(z[:-3], z[3:]) - 0.02))
    return np.delete(ground, [*(i + 1), *(i + 2)], axis=0) if len(i) else ground


__all__ = ["at_section", "cut", "without"]
