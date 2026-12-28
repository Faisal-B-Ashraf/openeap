"""What HEC-RAS's 1D finite volume solver makes of the friction, held against the table that HEC-RAS shows for every cross section.

The table adds up what the pieces of different roughness carry. HEC-RAS 6.6's finite volume solver gives each side of the valley one hydraulic radius
instead, whatever the pieces: runs whose tables differed by up to 11% came out the same within 0.07 ft (docs/training_record.md). Where the flood spills
onto a wide flat, the few inches of water there slow the whole side. The water then stands higher than the table says, and while it rises the side can even
carry less, so that two levels fit one flow. The finite difference solver uses the table."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

SIDES = ("LOB", "Chan", "ROB")


def carried(t: np.ndarray, cols: list[str], metric: bool = False) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """(levels, what the table says, what the solver has) of one section: its conveyance in each row of its table."""
    if len(t) < 2 or not {"Elevation", *(f"{k} {side}" for k in ("Area", "Conv", "WP", "Mann N") for side in SIDES)} <= set(cols):
        return None
    of = {k: t[:, i] for i, k in enumerate(cols)}
    solver = np.zeros(len(t))
    for side in SIDES:
        area, wetted, n = of[f"Area {side}"], of[f"WP {side}"], of[f"Mann N {side}"]
        g = (area > 0) & (wetted > 0) & (n > 0)
        solver[g] += (1.0 if metric else 1.486) / n[g] * area[g] ** (5 / 3) / wetted[g] ** (2 / 3)
    return of["Elevation"], sum(of[f"Conv {side}"] for side in SIDES), solver


def from_rest(across: float, on: float, v: float, step: float) -> float:
    """The head in feet that the water loses right below a structure because the finite volume solver lets it start from rest there. The solver finds the velocity upstream by going back into the structure, where there is
    none. So it takes the acceleration from the stretch across the structure, and applies it to half of the next stretch too: about 1 + L2 / L1 velocity heads, where one at most is right. With a long time step it goes
    back further than the structure is long, and loses less. In a made-up channel, 200 ft wide with a weir in it, it lost 14 velocity heads with 22 and 322 ft, 7.5 with 44 and 322 ft, 2 with 22 and 44 ft, and none with
    the finite difference solver. across, on: L1 and L2 in feet; v: the velocity at the first section below, in ft/s; step: the computation interval in seconds."""
    if across <= 0 or v <= 0:
        return 0.0
    return min(v / across, 1.0 / step if step > 0 else math.inf) * v * (across + on) / 2 / 32.2


def fold(z: np.ndarray, k: np.ndarray, top: float) -> tuple[float, float]:
    """The widest range of levels up to the highest water between which the section carries less than at the lower end of the range: (from, to), the same twice if there is none.

    A flow that fits there fits at two levels, and a run can jump from one to the other."""
    g = np.flatnonzero(z < top)
    h, q = np.r_[z[g], top], np.r_[k[g], np.interp(top, z, k)]
    best, most = (top, top), np.maximum.accumulate(q)
    for i in np.flatnonzero(q < 0.999 * most):
        j = int(np.argmax(q >= q[i]))  # the first row that carries as much
        low = h[0] if j == 0 else float(np.interp(q[i], q[j - 1:j + 1], h[j - 1:j + 1]))
        if h[i] - low > best[1] - best[0]:
            best = (low, float(h[i]))
    return best


def too_high(tables: list[tuple[np.ndarray, np.ndarray, np.ndarray]], top: np.ndarray, flow: np.ndarray, gap: np.ndarray, across: np.ndarray, normal: bool) -> np.ndarray:
    """How much higher the flood stands at each section than with the friction of HEC-RAS's own tables.

    Worked out from the lower end upward: the fall from one section to the next is the run's own, only its friction is taken from the table instead. top, flow: highest level and peak
    of each section. gap: the distance to the next one. across: whether a road, a weir or a junction lies between. normal: whether the model ends with normal depth."""
    by_table, by_solver = [lambda h, t=t: float(np.interp(h, t[0], t[1])) for t in tables], [float(np.interp(h, t[0], t[2])) for t, h in zip(tables, top)]
    up = np.zeros(len(top))
    z, k = tables[-1][0], np.maximum.accumulate(tables[-1][1]) + 1e-9 * np.arange(len(tables[-1][1]))
    if normal:
        up[-1] = top[-1] - np.interp(by_solver[-1], k, z)
    for i in range(len(top) - 2, -1, -1):
        q = 0.5 * (flow[i] + flow[i + 1])
        rubs = lambda a, b: (q / max(0.5 * (a + b), 1.0)) ** 2 * gap[i]  # noqa: E731
        rest, next_ = top[i] - top[i + 1] - rubs(by_solver[i], by_solver[i + 1]), top[i + 1] - up[i + 1]
        if across[i]:
            up[i] = 0.0 if rest > 1.0 else up[i + 1]  # a road that holds the water back rules the level above it
            continue
        below, low, high = by_table[i + 1](next_), float(tables[i][0][0]), float(top[i]) + 5.0
        for _ in range(24):
            h = 0.5 * (low + high)
            low, high = (h, high) if h < next_ + rest + rubs(by_table[i](h), below) else (low, h)
        up[i] = top[i] - 0.5 * (low + high)
    return up
