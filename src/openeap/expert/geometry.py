"""What the ground of a model says by itself: cross sections that have it from another one, a terrain that lies beside the river. Plain numbers in, plain numbers out: case.py takes them from HEC-RAS's results,
checks.py says what they mean."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

SAME_FT = 0.02  # HEC-RAS keeps stations and levels as single precision numbers
MOST = 0.7  # of its points a cross section has from another one: their ends differ also in a copy
PLACES = 800  # points along the river, enough for a long one
ON_IT = 0.8  # of these points have to lie on the mesh, also with the ground moved
BESIDE_FT, LOWER_FT, LEAST_FT = 120.0, 1.0, 0.5  # the ground lies beside the river: that far, by so much lower with the ground moved back, and by so much at least in every third of the way. At 65 dams no unaltered model reaches all three: the nearest one is 100 ft off


def _alike(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two cross sections have the same ground, point by point. One may lie lower than the other, and what lies at its ends may be another matter: they are cut, drawn out or raised one by one."""
    if min(len(a), len(b)) < 4:
        return False
    i, j = int(a[:, 1].argmin()), int(b[:, 1].argmin())
    left, right = min(i, j), min(len(a) - i, len(b) - j)
    off = a[i - left:i + right] - b[j - left:j + right]
    same = (np.abs(off - np.median(off, axis=0)) < SAME_FT).all(axis=1)
    return same.sum() >= max(4, MOST * max(len(a), len(b)))


def copied(ground: Sequence[np.ndarray]) -> Optional[tuple[int, int, float]]:
    """The longest row of cross sections with the same ground: (the first, the last, by how many feet the last lies lower). ground: [(station, level), …] of each. None where no neighbors are alike, and where most
    of them are, as in a channel made up for a test."""
    same = np.array([_alike(a, b) for a, b in zip(ground, ground[1:])], bool)
    if not same.any() or same.mean() > 0.5:
        return None
    best, i = (0, 0), 0
    while i < len(same):
        j = i
        while j < len(same) and same[j]:
            j += 1
        best, i = max(best, (i, j), key=lambda x: x[1] - x[0]), j + 1
    a, b = best
    return a, b, float(ground[a][:, 1].min() - ground[b][:, 1].min())


def beside(at: np.ndarray, low: np.ndarray, river: Sequence, sections: Sequence[dict], most: float = 600.0, step: float = 50.0) -> Optional[dict]:
    """Where the ground of a 2D area lies beside the river, as a terrain does that was put on the wrong map projection. at, low: the middle of each cell and its lowest ground. river: [(x, y, mile), …] and sections: [{"mile",
    "ground_ft"}, …] are the stream as the lidar has it. The ground is moved about until it lies lowest under the river: east_ft, north_ft say where it lies now, high_ft how far it stands above the streambed along the
    river as it is, lower_ft by how much it lies lower with the ground moved back, and least_ft the same in that third of the river where it is least. None where the two hardly meet."""
    from scipy.spatial import cKDTree

    line = np.array([x[:3] for x in river], float).reshape(-1, 3)
    known = [(float(z["mile"]), float(z["ground_ft"])) for z in sections if z.get("ground_ft") is not None and len(line) and line[0, 2] <= z["mile"] <= line[-1, 2]]
    if len(line) < 2 or len(known) < 5 or len(at) < 50:
        return None
    on = lambda mile: np.column_stack([np.interp(mile, line[:, 2], line[:, k]) for k in (0, 1)])  # noqa: E731
    feet = float(np.hypot(*np.diff(line[:, :2], axis=0).T).sum())
    points = min(max(int(feet / step), 2), PLACES)
    way, bed = on(np.linspace(line[0, 2], line[-1, 2], points)), on([m for m, _ in known])
    tree = cKDTree(at)
    side = float(np.median(tree.query(at, k=2)[0][:, 1]))
    way, there = (q[tree.query(q)[0] < 1.5 * side] for q in (way, bed))
    z = np.array([g for _, g in known])[tree.query(bed)[0] < 1.5 * side]
    if len(way) < 20 or len(there) < 5:
        return None
    k = np.arange(-most, most + 1.0, step)
    moves = np.array([(a, b) for a in k for b in k if math.hypot(a, b) <= most])
    far, cell = (q.reshape(len(moves), len(way)) for q in tree.query((way[None] + moves[:, None]).reshape(-1, 2)))
    under = low[cell] - low[tree.query(way)[1]]
    under = under + moves @ (_direction(way) * _fall(low[tree.query(way)[1]], feet / (points - 1))[:, None]).T  # what lies further down the valley is lower anyway
    lies = np.sort(under, axis=1)[:, int(0.05 * len(way)):int(0.95 * len(way)) + 1].mean(axis=1)
    lies[(far < 1.5 * side).mean(axis=1) < ON_IT] = np.inf  # beside a narrow mesh there is nothing to compare with
    k = int(lies.argmin())
    thirds = [float(np.mean(np.clip(x, -15.0, 15.0))) for x in np.array_split(under[k], 3)]
    high = float(np.mean(np.clip(low[tree.query(there)[1]] - z, -5.0, 15.0)))
    return {"east_ft": float(moves[k][0]), "north_ft": float(moves[k][1]), "high_ft": high, "lower_ft": -float(lies[k]), "least_ft": -max(thirds), "cell_ft": side}


def lies_beside(q: Optional[dict]) -> bool:
    """Whether what beside() found is a valley at the wrong place and not a stream that the map draws a little off."""
    return bool(q) and math.hypot(q["east_ft"], q["north_ft"]) > BESIDE_FT and q["lower_ft"] > LOWER_FT and q["least_ft"] > LEAST_FT


def _even(x: np.ndarray, n: int = 11) -> np.ndarray:
    n = min(n, 2 * ((len(x) - 1) // 2) + 1)
    return np.convolve(np.pad(x, n // 2, mode="edge"), np.full(n, 1.0 / n), "valid")


def _direction(way: np.ndarray) -> np.ndarray:
    """Where the river goes at each of these points, as a vector of one foot."""
    d = np.column_stack([np.gradient(_even(way[:, k])) for k in (0, 1)])
    return d / np.maximum(np.hypot(*d.T), 1e-9)[:, None]


def _fall(z: np.ndarray, step: float) -> np.ndarray:
    """How steeply the ground falls along the river at each of these points. Less than 0 up a bank that crosses it: with the way down behind the bank that adds up to nothing."""
    return -np.gradient(_even(z)) / step


__all__ = ["beside", "copied", "lies_beside"]
