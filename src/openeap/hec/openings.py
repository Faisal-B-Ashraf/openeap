"""How much water the opening in a road or railroad bank can pass, held against what HEC-RAS sends through it.

A bank across the valley makes the flood squeeze through a bridge or culvert. However fast the water goes, an opening passes no more than critical flow at the
water level above it: the depth in the opening settles where the area times the velocity that the drop from the pond gives is largest (Chow, Open-Channel
Hydraulics, 1959, section 3-3 and chapter 4). Losses at a real bridge make it less. A 2D mesh whose cells are wider than the opening takes the
whole drop across one row of faces and can send much more through than that. The pond above the bank is then too low on the maps and the flow below it too high."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import LineString, Point

G = 32.174
BESIDE_FT = 200.0  # how far above and below a bank its water levels are read in a 2D model: past its foot, and so near that a steep valley hardly falls on the way


@dataclass
class Bank:
    """A bank across the valley, as a profile along its top with the opening, and the valley just above it."""
    s: float  # distance below the dam where the stream passes it, ft
    sta: np.ndarray
    z: np.ndarray
    sta_above: np.ndarray
    z_above: np.ndarray


def opening_at(sta: np.ndarray, z: np.ndarray, c: float, over: float) -> float:
    """Where the opening in a bank stands, in the section along its top. It can be beside the place where the mapped stream meets the bank (c), because it is cut on the shortest way from the low ground above
    the bank to the low ground below it. At the railroad below Lake Needwood it is 165 ft away: the channel stood on top of the bank there, and the opening passed half of what it can."""
    low = float(z.min())
    if float(np.interp(c, sta, z)) < over - 0.5 * (over - low):
        return c
    down = sta[z <= low + 0.1 * (over - low)]
    return float(down[np.argmin(np.abs(down - c))])


def _even(sta, z, step: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    x = np.arange(sta[0], sta[-1] + step, step)
    ok = np.isfinite(z)
    return x, np.interp(x, np.asarray(sta)[ok], np.asarray(z)[ok])


def area(sta, z, level: float) -> float:
    """Flow area under a level, square feet."""
    x, g = _even(sta, z)
    return float(np.trapezoid(np.clip(level - g, 0.0, None), x))


def can_pass(b: Bank, energy: float, below: float = -np.inf) -> float:
    """The most water, in cfs, that passes the bank without any loss, from the energy level of the pond above and against the water level below."""
    x, g = _even(b.sta, b.z)
    low = max(float(g.min()), below)
    if energy <= low:
        return 0.0
    y = np.linspace(low, energy, 200)
    a = np.trapezoid(np.clip(y[:, None] - g, 0.0, None), x, axis=1)
    return float((a * np.sqrt(2 * G * (energy - y))).max())


def pond_for(b: Bank, q: float, start: float, below: float) -> float:
    """The energy level above the bank at which that much water can pass."""
    lo, hi = start, start + 1.0
    while can_pass(b, hi, below) < q and hi < start + 200.0:
        hi = start + 2 * (hi - start)
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if can_pass(b, mid, below) >= q else (mid, hi)
    return hi


def along(gr, line: np.ndarray, at: int, river: np.ndarray, step: float = 5.0) -> Bank:
    """The profile of a crest line (banks.crest) and of the valley BESIDE_FT up the river from it."""
    way, stream = LineString(line), LineString(river)
    sta = np.arange(0.0, way.length, step)
    p = shapely.get_coordinates(shapely.line_interpolate_point(way, sta))
    s = float(stream.project(Point(line[at])))
    up = shapely.get_coordinates(stream.interpolate(max(s - BESIDE_FT, 0.0)))[0] - shapely.get_coordinates(stream.interpolate(s))[0]
    return Bank(s, sta, gr.at(p), sta, gr.at(p + up))


def held(pl, look, banks: list[Bank], off: float) -> list[dict]:
    """For each bank that holds water back at the time of its largest flow: that flow, the levels on both sides (project elevations), what the opening can pass, and
    how much higher the water above it would stand if it had to pass that flow."""
    out = []
    for b in banks:
        above, below = look.beside(b.s)
        q = look.flow(b.s)
        k = int(np.argmax(q))
        flow, up, dn = float(q[k]), float(pl.wse[k, above]), float(pl.wse[k, below])
        room = area(b.sta_above, b.z_above, up)
        if up - dn < 1.0 or room <= 0 or flow <= 0:
            continue
        head = min((flow / room) ** 2 / (2 * G), up - dn)
        most = can_pass(b, up + head, dn)
        more = pond_for(b, flow, up + head, dn) - up - head if most < flow else 0.0
        out.append({"river_mile": round(b.s / 5280.0, 2), "peak_flow_cfs": round(flow), "level_above_ft": round(up - off, 1), "level_below_ft": round(dn - off, 1),
                    "can_pass_cfs": round(most), "higher_ft": round(more, 1)})
    return out
