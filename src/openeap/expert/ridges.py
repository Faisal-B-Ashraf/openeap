"""Ground in a 1D cross section that the model floods although the stream's water has not got there.

A cross section has one water level over its whole width. So HEC-RAS puts water on every place that lies lower than that level, also behind a levee, a railroad or a hill that stands high and dry
between it and the stream, and lets the flood run there. The water in the valley then stands too low and comes too late. A levee or an ineffective area in the section keeps the water out, or the
section ends on the ridge.

Often the water does get there, around the upper end of the ridge. In HEC's Bald Eagle example a hill 26 ft over the water stands in the middle of the plain, and the flood runs along both of its
sides. That shows from section to section: every water in a section, from one dry place to the next, is held against the waters of the section above that lie opposite to it on the map, and what
the stream's own water feeds that way, step by step down the valley, is no question. What is left has no way in that the model shows."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Optional

import numpy as np

SIDES = {-1: "left", 1: "right"}
SHARE = 0.05  # of what a section carries: less than that behind a ridge is not looked at
IN_A_ROW, LONG_FT = 3, 1000.0  # so many sections, or two that stand for so long a stretch


@dataclass
class Section:
    """A cross section with the highest water in it. blocks: ineffective areas (from, to, level, permanent). levees: (station, level) on the left and on the right."""
    ground: np.ndarray
    banks: tuple[float, float]
    level: float
    n: Optional[np.ndarray] = None
    blocks: list = field(default_factory=list)
    levees: Optional[tuple] = None


@dataclass
class Water:
    """Water in a section, from one dry place to the next. side: 0 the stream's own, else on its left (-1) or right."""
    left: float
    right: float
    strips: np.ndarray
    side: int
    carries: float
    ridge_ft: float = 0.0  # how high the ground between it and the stream stands over the water
    fed: bool = False  # the stream's water gets there from above
    below: bool = False  # it gets there from below


def _slices(g: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
    """The section's points with the places where the water at level h meets the ground."""
    x, z = g[:, 0], g[:, 1]
    i = np.flatnonzero((z[:-1] - h) * (z[1:] - h) < 0)
    at = x[i] + (h - z[i]) / (z[i + 1] - z[i]) * (x[i + 1] - x[i])
    order = np.argsort(np.r_[np.arange(len(x)), i + 0.5], kind="stable")
    return np.r_[x, at][order], np.r_[z, np.full(len(i), h)][order]


def shut(s: Section) -> list[tuple[float, float]]:
    """[(from, to)] where the model itself lets nothing flow at this level: ineffective areas and what lies behind a levee."""
    (left, over_left), (right, over_right) = s.levees or ((np.nan, np.nan), (np.nan, np.nan))
    out = [(float(a), float(b)) for a, b, level, permanent in s.blocks if s.level < level or bool(permanent)]
    if np.isfinite(left) and s.level < over_left:
        out.append((float(min(s.ground[0, 0], left)), float(left)))
    if np.isfinite(right) and s.level < over_right:
        out.append((float(right), float(max(s.ground[-1, 0], right))))
    return out


def _dead(mid: np.ndarray, s: Section) -> np.ndarray:
    return np.any([(mid > a) & (mid < b) for a, b in shut(s)] or [np.zeros(len(mid), bool)], axis=0)


def switches(s: Section) -> list[dict]:
    """The levels at which ground of this section begins to carry flow with all of its depth at once: those of ineffective areas that are not permanent, and the tops of levees. gain: what the section carries then more than just
    below that level, as a share of that."""
    levees = [float(z) for x, z in s.levees or () if np.isfinite(x) and np.isfinite(z)]
    out = []
    for h in sorted({*levees, *(float(b[2]) for b in s.blocks if not b[3] and b[2] < np.inf)}):
        x, z = _slices(s.ground, h)
        carries, wide, deep = _carries(x, z, h, s.n), np.diff(x), np.maximum(h - 0.5 * (z[1:] + z[:-1]), 0.0)
        still, after = (_dead(0.5 * (x[1:] + x[:-1]), replace(s, level=h + d)) for d in (-0.01, 0.01))
        new = still & ~after & (carries > 0)
        if new.any() and carries[~still].sum() > 0:
            out.append({"level_ft": h, "gain": float(carries[~after].sum() / carries[~still].sum() - 1), "wide_ft": float(wide[new].sum()), "deep_ft": float((wide * deep)[new].sum() / wide[new].sum()), "levee": h in levees})
    return out


def _carries(x: np.ndarray, z: np.ndarray, h: float, n: Optional[np.ndarray]) -> np.ndarray:
    """What each strip between two points carries at a slope of 1, by its own depth."""
    d, mid = np.maximum(h - z, 0.0), 0.5 * (x[1:] + x[:-1])  # HEC-RAS writes no number as the roughness of a side that a section does not have
    rough = n[np.clip(np.searchsorted(n[:, 0], mid, side="right") - 1, 0, len(n) - 1), 1] if n is not None and len(n) else np.full(len(mid), np.nan)
    return 1.486 / np.where(rough > 0, rough, 0.05) * (0.5 * (d[1:] + d[:-1])) ** (5 / 3) * np.diff(x)


def kept_still(cuts: list[Section]) -> Optional[dict]:
    """How much of the ground beside the stream's channel the model lets nothing flow over. of: the sections where that ground would carry a fifth of the flood or more; share: the part of it that is kept still, in the
    middle of them; many: how many of them keep still nine tenths or more; at: which ones; carries: what the ground would carry of the flood there, in the middle of them. None with fewer than five such sections."""
    share, carries, at = [], [], []
    for i, s in enumerate(cuts):
        x, z = _slices(s.ground, s.level)
        mid, q = 0.5 * (x[1:] + x[:-1]), _carries(x, z, s.level, s.n)
        beside = (mid < s.banks[0]) | (mid > s.banks[1])
        if q[beside].sum() > 0.2 * q.sum():
            share.append(float(q[beside & _dead(mid, s)].sum() / q[beside].sum()))
            carries.append(float(q[beside].sum() / q.sum()))
            at += [i] if share[-1] > 0.9 else []
    if len(share) < 5:
        return None
    return {"share": float(np.median(share)), "many": len(at), "of": len(share), "carries": float(np.median(carries)), "at": at}


def level_of(s: Section, flow: float, slope: float) -> float:
    """The level at which this section carries so much at this slope of the river: normal depth."""
    low, high = float(s.ground[:, 1].min()), float(s.ground[:, 1].max()) + 100.0
    for _ in range(50):
        h = 0.5 * (low + high)
        x, z = _slices(s.ground, h)
        q = _carries(x, z, h, s.n)[~_dead(0.5 * (x[1:] + x[:-1]), replace(s, level=h))].sum() * slope**0.5
        low, high = (h, high) if q < flow else (low, h)
    return high


class _Cut:
    """A section with its waters."""

    def __init__(self, s: Section):
        self.s, (self.x, self.z) = s, _slices(s.ground, s.level)
        x, z, h = self.x, self.z, s.level
        inside = np.flatnonzero((x >= s.banks[0] - 0.01) & (x <= s.banks[1] + 0.01))
        if not len(inside):  # no point of the ground between the banks: the ends of the strip that they lie in
            k = int(np.clip(np.searchsorted(x, 0.5 * sum(s.banks)), 1, len(x) - 1))
            inside = np.array([k - 1, k])
        deep = int(inside[np.argmin(z[inside])])
        wet = np.flatnonzero((z[1:] < h) | (z[:-1] < h))
        k = np.where(_dead(0.5 * (x[1:] + x[:-1]), s), 0.0, _carries(x, z, h, s.n))
        self.whole, self.waters = float(k.sum()), []
        for strips in np.split(wet, np.flatnonzero(np.diff(wet) > 1) + 1) if len(wet) else ():
            a, b = strips[0], strips[-1] + 1
            side = 1 if a > deep else -1 if b < deep else 0
            top = z[deep:a + 1].max() if side == 1 else z[b:deep + 1].max() if side == -1 else h
            self.waters.append(Water(float(x[a]), float(x[b]), strips, side, float(k[strips].sum()), float(top - h), fed=side == 0, below=side == 0))

    def without(self, side: int) -> Optional[dict]:
        """What no water from above feeds on this side. rise_ft: so much higher the rest would have to stand to carry it too, at most up to the top of the ridge."""
        lost = [w for w in self.waters if w.side == side and not w.fed and w.carries > 0]
        if not lost or not sum(w.carries for w in lost) >= SHARE * self.whole:  # a level or a ground that is no number leaves nothing to say
            return None
        rest, ridge = np.concatenate([w.strips for w in self.waters if w not in lost] or [np.zeros(0, int)]), min(w.ridge_ft for w in lost)
        low, high = self.s.level, self.s.level + ridge
        dead = _dead(0.5 * (self.x[1:] + self.x[:-1]), self.s)[rest]
        for _ in range(20):
            at = 0.5 * (low + high)
            low, high = (at, high) if _carries(self.x, self.z, at, self.s.n)[rest][~dead].sum() < self.whole else (low, at)
        return {"share": sum(w.carries for w in lost) / self.whole, "ridge_ft": ridge, "rise_ft": 0.5 * (low + high) - self.s.level, "below": all(w.below for w in lost)}


def _faces(a: Water, b: Water, i: int, j: int, onto: Callable) -> bool:
    """Whether two waters of neighbouring sections lie opposite each other."""
    lo, hi = sorted(float(q) for q in onto(i, j, np.array([a.left, a.right])))
    return lo < b.right and b.left < hi


def stretch(sections: list[Section], gaps: np.ndarray, onto: Callable[[int, int, np.ndarray], np.ndarray]) -> Optional[dict]:
    """The worst stretch of sections one below the other with such ground on the same side. gaps: feet to the next section. onto(i, j, stations): the stations of section j that lie opposite to these of
    section i. below: the water can come in at the lower end, where it stands still."""
    cuts = [_Cut(s) for s in sections]
    for k in range(1, len(cuts)):
        for w in cuts[k].waters:
            w.fed = w.fed or any(u.fed and _faces(w, u, k, k - 1, onto) for u in cuts[k - 1].waters)
    for k in range(len(cuts) - 2, -1, -1):
        for w in cuts[k].waters:
            w.below = w.below or any(u.below and _faces(w, u, k, k + 1, onto) for u in cuts[k + 1].waters)
    best = None
    for side in SIDES:
        rows, i = [c.without(side) for c in cuts], 0
        while i < len(rows):
            j = i
            while j < len(rows) and rows[j]:
                j += 1
            q, long = rows[i:j], float(np.sum(gaps[i:max(j - 1, i)]))
            if len(q) >= IN_A_ROW or len(q) > 1 and long >= LONG_FT:
                mid = {k: float(np.median([w[k] for w in q])) for k in ("share", "ridge_ft", "rise_ft")}
                if best is None or mid["rise_ft"] * len(q) > best["rise_ft"] * best["many"]:
                    best = {"first": i, "last": j - 1, "many": len(q), "side": SIDES[side], "long_ft": long, **mid, "most": max(w["share"] for w in q), "highest_ft": max(w["ridge_ft"] for w in q),
                            "below": all(w["below"] for w in q)}
            i = max(j, i + 1)
    return best
