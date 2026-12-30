"""FEMA's friction in the solver that a dam failure runs on.

FEMA's levels come out of HEC-RAS's steady flow. A dam failure runs in the 1D finite volume solver, which computes the same flood in another way. HEC says how in its 1D Technical Reference (Numerical Methods, 1D FV), and the rest came out of
HEC-RAS's own results, 454 cross sections on nine of FEMA's rivers with FEMA's flood held in that solver:

- It has the water's level in cells between the cross sections and the speed at them. At a section HEC-RAS writes down the higher of the two levels beside it, nearly always that of the cell above, and takes area and conveyance at it.
  At a steep fall of the riverbed it takes a lower one, see slots.py.
- From the cell above to the cell below the level falls by X (Q² / K² + V (V - V above) / (g L)). X is half of the way above and half of the way below, for the channel and both sides of it the harmonic mean, each part counted by its area. L is the way
  above, the mean of the three by the areas of both sections. K has one hydraulic radius for a whole side of the valley (still.carried).
- An inline weir stands in the middle of the way between its two sections, with a cell of its own right above and right below it. So at the section below it X is a quarter of the way above and half of the way below, and V above is 0: the solver lets
  the water start from rest there, however fast it comes over the weir. Where the next section is far away, that alone holds it feet too high: in Ohio (OH00515) about 3 ft, on a river that falls 1 ft there. HEC-RAS 6.2 counts V² / (g L) twice there
  (its results at both low dams of that river, within 0.02 ft), and 6.3 to 6.5 are not known. So a second section stands close behind the first one (their_roads.close_behind), and what is left between the two versions is 3/8 of V² / g
  at a weir with 100 ft or more across it, and up to 3/4 of it at a shorter one.
- A channel with more than one n gets a single one, Horton's, where one of its sides is steeper than 1:5 (one_n).

At half of 193 sections on five rivers that comes out within 0.004 ft of HEC-RAS's own result, at nine tenths within 0.04 ft. So what the level falls from one section to the next is the friction at the upper one, counted over half of the way ABOVE it
and half of the way below. Steady flow counts it over the way below alone, over the mean of the three lengths by the flow that each carries, and takes the mean conveyance of both sections. Where a study's sections stand unevenly, on a steep creek or
where the channel winds, FEMA's own flood stood up to 1.9 ft away from FEMA's levels in that solver, and below five dams only 65 of 106 sections were within half a foot.

`kept` carries the roughness over: at each section it changes so far that FEMA's flood falls as much to the next section in that solver as in FEMA's own model. That is no tuning to FEMA's published levels: what the flood does in FEMA's own model is what
HEC-RAS's steady flow makes of FEMA's files as they stand. The comparison with FEMA's levels computes that anyway (fema_check.run_1d, their_model.stood). As long as there is none, `own` works it out with the energy equation, and the published levels only say
where it starts, at the lower end and above each structure. Where the bounds of the roughness don't let a section do that, the ones around it make up for it: the whole stretch is weighed at once (stretch.py)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Collection, Optional, Sequence

import numpy as np

from . import slots, still, stretch, their_roads
from .ras1d import Section

TWO_G = 64.4
SAME_FT = 30.0  # a published level this close to a section of the study's file along the river is that section's
MOST_N = 20  # so many changes of Manning's n HEC-RAS takes at a section
STEEP = 5.0  # so many feet along for one up. HEC-RAS's default ("Composite Manning's n for the Main Channel" in its 1D Technical Reference)
BOUNDS = (0.2, 5.0)  # of the friction of a section as a whole, so n between 0.45 and 2.24 times the study's (a single side got up to 4.4 times, for its length counts in another way, too). Beyond them stand single sections close to a fall, a narrow place or another section, and wider bounds brought nothing more


@dataclass
class _Parts:
    """Left of the channel, in it and right of it at one level: the area that carries flow, and what it carries at a slope of 1 as steady flow and as the finite volume solver has it."""
    area: np.ndarray
    steady: np.ndarray
    volume: np.ndarray

    def speed_head(self, q: float) -> tuple[float, float]:
        """(with the uneven speeds of the three parts, with one speed for all of them): the first is steady flow's, the second the finite volume solver's."""
        on, a, k = self.area > 0, float(self.area.sum()), float(self.steady.sum())
        plain = (q / a) ** 2 / TWO_G
        return plain * float((self.steady[on] ** 3 / self.area[on] ** 2).sum()) * a * a / k ** 3, plain


def _apart(sta: np.ndarray) -> np.ndarray:
    """An upright wall has two points at one place: a hair apart both of them count."""
    return sta + 1e-7 * np.arange(len(sta))


def one_n(x) -> bool:
    """Whether HEC-RAS takes one n for the whole channel, although the study has several there: where the ground rises or falls more than 1 foot in 5 from one change of n, or from a bank, to the next. The same in steady flow and in the finite volume
    solver (its own tables for 38 sections of a study in Oklahoma, OK02087)."""
    lo, hi = x.banks
    at = np.array([lo + 1e-4, *(a for a, _ in x.n if lo < a < hi), hi], float)  # right of an upright wall that stands at the left bank
    return len(at) > 2 and bool((np.diff(at) < STEEP * abs(np.diff(np.interp(at, _apart(x.sta), x.z)))).any())


def parts(x, level: float) -> Optional[_Parts]:
    """x: their_model.TheirSection. None: at this level nothing carries flow."""
    sta, ground = x.ground()
    s, sta = [*x.still(), *x.held_off()], _apart(sta)
    at = np.unique(np.clip(np.r_[sta, x.banks, [a for a, _ in x.n], [v for q in s for v in q[:2]]], sta[0], sta[-1]))
    z = np.interp(at, sta, ground)
    edge = np.flatnonzero((z[1:] - level) * (z[:-1] - level) < 0)  # where the water ends on a slope
    at = np.insert(at, edge + 1, at[edge] + (level - z[edge]) / (z[edge + 1] - z[edge]) * (at[edge + 1] - at[edge]))
    z, mid, wide = np.insert(z, edge + 1, level), (at[1:] + at[:-1]) / 2, np.diff(at)
    low, on = (z[1:] + z[:-1]) / 2, np.ones(len(mid), bool)
    for a, b, rim, kind in s:
        here = (mid > a) & (mid < b)
        if kind == "T":  # only the water above the rim flows
            low = np.where(here, np.maximum(low, rim), low)
        elif level <= rim:
            on &= ~here
    deep, wet = np.where(on, np.maximum(level - low, 0.0), 0.0), np.hypot(wide, np.diff(z))
    of_n, part, out = np.maximum(np.searchsorted([a for a, _ in x.n], mid, side="right") - 1, 0), np.searchsorted(x.banks, mid), _Parts(*np.zeros((3, 3)))
    for j in range(3):
        a, p, n = [], [], []
        for i in np.unique(of_n[(part == j) & (deep > 0)]).tolist():
            m = (of_n == i) & (part == j) & (deep > 0)
            a.append(float((deep * wide)[m].sum()))
            p.append(float(wet[m].sum()))
            n.append(x.n[i][1])
        if a:
            a, p, n = np.array(a), np.array(p), np.array(n)
            out.area[j], out.steady[j], out.volume[j] = a.sum(), float((1.486 / n * a ** (5 / 3) / p ** (2 / 3)).sum()), float(still.carried(a, p, n))
            if j == 1 and len(n) > 1 and one_n(x):
                out.steady[j] = out.volume[j] = 1.486 / float((p * n ** 1.5).sum() / p.sum()) ** (2 / 3) * a.sum() ** (5 / 3) / p.sum() ** (2 / 3)
    return out if out.steady.sum() > 0 else None


def fall(a: _Parts, b: _Parts, q: tuple[float, float], lengths: Sequence[float], loss: tuple[float, float] = (0.3, 0.1)) -> float:
    """How far a flood's level falls from one section to the next in steady flow, as HEC-RAS's energy equation has it. q: the flow at both; loss: where the valley widens and where it narrows."""
    carries = q[0] * a.steady / a.steady.sum() + q[1] * b.steady / b.steady.sum()
    way, slope = float((carries * np.asarray(lengths, float)).sum() / carries.sum()), (sum(q) / float(a.steady.sum() + b.steady.sum())) ** 2
    up, down = a.speed_head(q[0])[0], b.speed_head(q[1])[0]
    return way * slope + loss[0 if up > down else 1] * abs(up - down) + down - up


def way(p: _Parts, far: np.ndarray) -> float:
    """The length over which the finite volume solver has the friction of a section. far: that of each part."""
    on = p.area > 0
    return float(p.area.sum() / (p.area[on] / far[on]).sum())


def _stands(x, q: tuple[float, float], below: float, b: _Parts, lengths: Sequence[float], about: float) -> float:
    """The level at a section above which steady flow leads to the level below it, the higher one where there are two. Without any it is the critical one, as HEC-RAS has it. about: a level close to it."""
    def over(w: float) -> tuple[float, float]:
        """(by how much w is too high, the energy above it)"""
        p = parts(x, w)
        return (-1.0, np.inf) if p is None else (w - below - fall(p, b, q, lengths, _losses(x)), w + p.speed_head(q[0])[0])

    step, lo, (off, energy) = 0.5, about, over(about)
    while (up := over(lo + step))[1] < energy and lo < about + 40.0:  # below the critical level: up from there
        lo, (off, energy) = lo + step, up
    if off < 0:
        while off < 0 and lo < about + 80.0:
            lo, off = lo + step, over(lo + step)[0]
        lo -= step
    else:
        while (down := over(lo - step))[0] >= 0 and down[1] <= energy:
            lo, energy = lo - step, down[1]
        if down[1] > energy:  # farther down the flood would need more energy: this is the critical level
            at = np.linspace(lo - step, lo + step, 21)
            return float(at[int(np.argmin([over(w)[1] for w in at]))])
        lo -= step
    hi = lo + step
    for _ in range(12):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if over(mid)[0] < 0 else (lo, mid)
    return hi


def own(theirs: list, was: list[np.ndarray], q: list[float], known: list[Optional[float]], sure: Collection[int] = ()) -> list[Optional[float]]:
    """How high the study's flood stands at each of its sections in its own model, by steady flow from the lowest one up. known: the study's levels, there and above its structures; sure: the sections for which it has published one (the others lie on a line
    between two of those). A structure holds back so much that the next of these above it comes out right."""
    out: list[Optional[float]] = list(known)

    def up(a: int, b: int, more: float) -> None:
        """From section b, whose level stands, up to section a. more: so much more than the levels say does each structure on the way hold back."""
        for i in range(b - 1, a - 1, -1):
            t, low = theirs[i], out[i + 1]
            if known[i] is None or low is None or theirs[i + 1] is None:
                out[i] = known[i]
            elif t.after or t.closed:
                out[i] = low + max(known[i] - known[i + 1] + more, 0.0)
            else:
                p = parts(theirs[i + 1], low)
                out[i] = known[i] if p is None else _stands(t, (q[i], q[i + 1]), low, p, was[i], max(known[i], low))

    at = [i for i, x in enumerate(theirs) if x is not None and known[i] is not None]
    stops = [i for i in at if i in sure or i + 1 not in at]
    for a, b in reversed(list(zip([at[0], *stops] if at else [], stops))):
        up(a, b, more := 0.0)
        holding = sum(bool(theirs[i] is not None and (theirs[i].after or theirs[i].closed)) for i in range(a, b))
        for _ in range(8 if holding and a in sure else 0):
            if abs(off := known[a] - out[a]) < 0.02:
                break
            up(a, b, more := more + off / holding)
    return out


def share(above: float, below: float, ground: float) -> float:
    """How much of a miss of the level below a structure is there above it, too: all of it where the water does not fall there, nothing where it falls by a third of its depth below. The study's levels above and below it, and the ground below it."""
    return max(1.0 - 3.0 * (above - below) / max(below - ground, 1.0), 0.0)


def kept(out: list[Section], was: list[tuple[float, float, float]], level: Callable[[float], Optional[float]], flow: Callable[[Section], Optional[float]] = lambda x: None, published: Sequence[float] = (),
         stood: Callable[[Section], Optional[tuple[float, float]]] = lambda x: None) -> None:
    """The roughness of the study's sections in this row, for the finite volume solver. was: their lengths in the study, before their_model._fit; level: how high the study's flood stands at a distance down the river; flow: how much it is at a section
    None where the study's file does not say, so as much as above it (without any, only the lengths count); published: the distances down the river for which the study has a level itself; stood: (level, flow) at a section in HEC-RAS's steady flow through the study's own
    model. Where that is not known, `own` works it out.

    First each part of the section for itself, left of the channel, in it and right of it: over a way r times as long 1/sqrt(r) times the n has the same loss for the same flow. So a small flood in the channel alone and a dam failure's on the plains
    come out right, too. Then one number for the whole section, for what the solver counts in another way, weighed over the whole stretch at once (stretch.py). Before that a section at a steep fall of the bed gets its slot (slots.py): without
    one no n puts the level above it right."""
    for x in out:
        if x.theirs is not None:
            x.theirs = replace(x.theirs, carried=True)
    theirs = [x.theirs for x in out]
    now = [np.array([v if v > 0 else x.lengths[1] for v in x.lengths], float) for x in out]
    was = [np.array([v if v > 0 else w[1] for v in w], float) for w in was]
    q, last = [], next((v for x in out if (v := flow(x))), None)
    for x in out:
        last = flow(x) or last
        q.append(last)
    has = [i for i, t in enumerate(theirs) if t is not None]
    sure = {i for p in published if has and abs(out[i := min(has, key=lambda i: abs(out[i].s - p))].s - p) < SAME_FT}
    found = [stood(x) if t is not None else None for x, t in zip(out, theirs)]
    if last is not None and any(f is None and t is not None for f, t in zip(found, theirs)):
        top = own(theirs, was, q, [level(x.s) if t is not None else None for x, t in zip(out, theirs)], sure)
        found = [f or (z if z is None else (z, v)) for f, z, v in zip(found, top, q)]
    top, q = [f and f[0] for f in found], [f[1] if f else v for f, v in zip(found, q)]
    slots.cut(out, top)
    theirs = [x.theirs for x in out]
    at = [parts(t, z) if z is not None else None for t, z in zip(theirs, top)]
    weir = [t is not None and any(their_roads.kind(k) == their_roads.INLINE for k in t.after) for t in theirs]
    far = lambda i: now[i] / 2 if not i else now[i - 1] / 4 + now[i] / 2 if weir[i - 1] else (now[i - 1] + now[i]) / 2  # how far the solver counts the friction of a section
    took, rows = {}, [None] * (len(out) - 1)
    for i, (x, t) in enumerate(zip(out[:-1], theirs)):
        if t is None or theirs[i + 1] is None:
            continue
        if t.after or t.closed:  # its own curves say how much height the water loses there: the less, the higher it stands below it, and where it falls far nothing gets past it upstream
            if top[i] is not None and top[i + 1] is not None:
                rows[i] = stretch.Road(share(top[i], top[i + 1], float(theirs[i + 1].z.min())))
                if not weir[i] and not t.closed and at[i] is not None and q[i]:  # a weir has cells of its own right above and right below it
                    rows[i].open = _around(t, np.ones(3), top[i], q[i], far(i))
            continue
        for by in (np.sqrt(np.clip(was[i] / far(i), *BOUNDS)), np.ones(3)):  # as few changes of n as HEC-RAS takes
            new = replace(t, n=times(t.n, t.banks, by), n_by=tuple(by.tolist()), own_n=t.n)
            if len(new.n) <= MOST_N:
                took[i] = new, by
                if at[i] is not None and at[i + 1] is not None and q[i]:
                    rows[i] = _around(new, by, top[i], q[i], far(i))
                break
    so, _ = stretch.friction(rows, top, [(np.zeros(3), 0.0) if w else p and (p.area, v / p.area.sum()) for w, p, v in zip(weir, at, q)], now)
    took.update({i: (replace(theirs[i], own_n=theirs[i].n), np.ones(3)) for i in so if i not in took})  # above a road
    for i, (new, by) in took.items():
        x, t = out[i], theirs[i]
        if i in so:
            by = by * np.sqrt(so[i])
            new = replace(new, n=times(t.n, t.banks, by), n_by=tuple(by.tolist()))
        x.theirs, x.n = new, [(max(a - float(t.sta[0]), 0.0), v) for a, v in new.n]


def _around(x, by: np.ndarray, top: float, q: float, far: np.ndarray) -> stretch.Open:
    """A section with the water a few feet lower and higher than in the study. by: so many times the study's n it has for its lengths alone; far: how far the friction of each of its parts acts."""
    found = [parts(x, max(top + e, float(x.z.min()) + 0.15)) for e in stretch.E[::10]]
    first = next(p for p in found if p is not None)
    area, volume = (np.stack([np.interp(stretch.E, stretch.E[::10], [getattr(p or first, m)[k] for p in found]) for k in range(3)], axis=1) for m in ("area", "volume"))
    mean = float((volume[stretch.ZERO] * by).sum() / volume[stretch.ZERO].sum()) ** 2
    return stretch.Open(top, q, area, volume, far, BOUNDS[0] / mean, BOUNDS[1] / mean)


def _losses(x) -> tuple[float, float]:
    """(where the valley widens, where it narrows): the study's own numbers for the way down from this section."""
    y = next((y for y in x.body if y.startswith("Exp/Cntr=")), "=0.3,0.1").split("=")[1].split(",")
    try:
        return float(y[0]), float(y[1])
    except (ValueError, IndexError):
        return 0.3, 0.1


def times(n: list[tuple[float, float]], banks: tuple[float, float], by: Sequence[float]) -> list[tuple[float, float]]:
    """Manning's n (from station, n) by[0] times as large left of the channel, by[1] times in it and by[2] times right of it."""
    out: list[tuple[float, float]] = []
    for s in sorted({a for a, _ in n} | {b for b in banks if b > n[0][0]}):
        v = next(v for a, v in reversed(n) if a <= s)
        v = round(float(v * by[0 if s < banks[0] else 2 if s >= banks[1] else 1]), 4)
        if not out or v != out[-1][1]:
            out.append((s, v))
    return out


def rougher(sections: Sequence, by: float) -> None:
    """The study's sections of a model with so many times the roughness that they have there. For the input tests (input_tests.py): the list of variables holds only the roughness of our own sections."""
    for x in sections if by != 1.0 else ():
        if (t := x.theirs) is not None:
            x.theirs, x.n = replace(t, n=_all(t.n, by), own_n=t.own_n and _all(t.own_n, by)), _all(x.n, by)


def _all(n: list[tuple[float, float]], by: float) -> list[tuple[float, float]]:
    return [(a, round(v * by, 4)) for a, v in n]


def below_dam(sections: Sequence, times: float, over_ft: float) -> str:
    """HEC's dam break guidance on the study's sections: `times` as much roughness right below the dam and the normal one again over_ft further on, as in our own sections (ras1d.py) and in 2D (ras_cover.below_dam). The study's flood
    has no breach, so the comparison with its levels goes without it. The inside of a bridge keeps the study's. Returns what to say, "" where no section of the study stands so near."""
    most = 1.0
    for x in sections:
        by = 1.0 + (times - 1.0) * max(1.0 - (x.s - sections[0].s) / max(over_ft, 1.0), 0.0)
        if (t := x.theirs) is not None and abs(by - 1.0) > 0.005:
            x.theirs, x.n = replace(t, n=_all(t.n, by), own_n=t.own_n or t.n, breach=round(by, 3)), _all(x.n, by)
            most = by if abs(by - 1.0) > abs(most - 1.0) else most
    return (f"The first cross sections of that model stand within {over_ft:,.0f} ft of the dam. There their roughness is raised to up to {most:.2f} times its normal value, as right below every dam that fails, because HEC's dam break guidance advises it "
            "(\"Manning's n right below the dam\" on the HEC-RAS list). The comparison with FEMA's levels goes without it.") if most != 1.0 else ""


__all__ = ["below_dam", "fall", "kept", "own", "parts", "rougher", "times", "way"]
