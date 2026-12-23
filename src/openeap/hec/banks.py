"""Road and railroad banks across the valley, for the 2D mesh. HEC-RAS reads the ground along the faces between cells: where a cell reaches from one side
of a bank to the other, the faces lie on the slopes of the bank and water runs through it. HEC-RAS modelers draw breaklines along the banks against that.
Here each bank gets pairs of cell centers, one on each side of its crest, so that the faces between them lie on the crest."""

from __future__ import annotations

import math

import numpy as np

SWING_FT = 120.0  # how far the crest may lie off the straight line that fits it best


def crest(gr, p: np.ndarray, ang: float, left_ft: float, right_ft: float, top: float, step: float = 15.0) -> tuple[np.ndarray, int]:
    """(the crest of a bank as a line from left to right, looking downstream; the number of its point at the stream). p, ang: the point at the stream and
    the direction square to the bank. top: the level at which water first runs over it; how much higher than 10 ft over that the ground is does not count."""
    down, left = np.array([math.cos(ang), math.sin(ang)]), np.array([-math.sin(ang), math.cos(ang)])
    n = int(left_ft // step)
    t = np.arange(n, -int(right_ft // step) - 1, -1) * step
    k = np.arange(-SWING_FT, SWING_FT + 1.0, 5.0)
    xy = p + t[:, None, None] * left + k[None, :, None] * down
    z = gr.at(xy.reshape(-1, 2)).reshape(len(t), len(k))
    z = np.where(np.isnan(z), top - 30.0, z)
    pad = np.pad(z, ((0, 0), (1, 1)), mode="edge")
    lack = np.maximum(top + 10.0 - (pad[:, :-2] + pad[:, 1:-1] + pad[:, 2:]) / 3, 0.0)
    lack[np.abs(t) <= 30.0] = 0.0  # the opening
    # the way from left to right that stays the highest, turning little
    far = np.abs(k[:, None] - k[None, :])
    move = np.where(far <= 10.0, 0.1 * far, np.inf)
    cost, back = lack[0], []
    for row in lack[1:]:
        way = cost[:, None] + move
        back.append(way.argmin(axis=0))
        cost = way.min(axis=0) + row
    i = [int(cost.argmin())]
    for b in back[::-1]:
        i.append(int(b[i[-1]]))
    off = k[np.array(i[::-1])]
    off = np.convolve(np.pad(off, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    return p + t[:, None] * left + off[:, None] * down, n


def lines(gr, river: np.ndarray, channel: np.ndarray, secs: list[dict], at: list[float], first: float, end: float) -> list[tuple[np.ndarray, int]]:
    """The crests of the banks that cross the river at the distances `at` below the dam. A road that lies on the valley floor has none."""
    from .ras1d import Valley, road_bank

    v = Valley(river, channel, secs, gr, 0.3, 0.0)
    out, had = [], []
    for s in sorted(at):
        if not first < s < end:
            continue
        got = road_bank(v, s)
        if got is None or any(np.hypot(*(got[0] - q)) < 150.0 for q in had):
            continue
        had.append(got[0])
        wide = [float(np.clip(1.3 * np.interp(s, v.k, v.half[side]) + 200.0, 350.0, 2000.0)) for side in ("left", "right")]  # on into the valley sides
        out.append(crest(gr, got[0], got[1], *wide, got[3]))
    return out


def pairs(line: np.ndarray, at: int, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """(centers on one side, on the other) of the cells along a line: a face of one cell's length lies in the middle of the stream, the others follow it."""
    u = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    m = u[at] + cell * np.arange(-math.floor(max(u[at] - cell / 2, 0.0) / cell), math.floor(max(u[-1] - u[at] - cell / 2, 0.0) / cell) + 1)
    on = lambda x: np.column_stack([np.interp(x, u, line[:, 0]), np.interp(x, u, line[:, 1])])  # noqa: E731
    a, b = on(m - cell / 2), on(m + cell / 2)
    d = (b - a) / np.maximum(np.hypot(*(b - a).T), 1e-9)[:, None]
    mid = (a + b) / 4 + on(m) / 2  # between the chord and the line
    side = np.column_stack([-d[:, 1], d[:, 0]]) * cell / 2
    return mid + side, mid - side
