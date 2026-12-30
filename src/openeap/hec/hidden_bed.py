"""The bed of the river, which no lidar shows: the pulse comes back from the water. Where nobody has surveyed the channel, OpenEAP can estimate how deep the water was that the lidar saw, and lower the channel by that much.

An estimate: at 73 dams it took the models' lean against FEMA's levels away (0.8 ft too high in the middle before, 0.0 with it and with the sizes of the bridges on record), and the scatter from place to place stayed.
More sections came out too low, 34% by over 1 ft against 19%, and the floods of dam failures fell. So it is a choice on the list and not the rule. A model with it is a
screening model like one without (level.py). FEMA's own model or a survey of the channel takes its place (their_model.py)."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from shapely.geometry import LineString

from . import ras1d, survey
from .ras_scene import FT_PER_MI, Reach, projection

ESTIMATED, LIDAR = "estimated", "lidar"
BED_FT = 1.0  # the study's bed has to lie this much lower than what the lidar shows
HALF_MILE_FT, LEAST_FALL = 2640.0, 1e-4  # over what length the fall of the water counts, and its least value (behind a weir the lidar shows none)
WATER_FT = 1.0  # ground up to this much above the lowest one in the lidar is the stream's water


def lower(x, to: float, least: float = BED_FT) -> bool:
    """The channel of a section from the edges of the lidar's water down to a bed, as a parabola, the usual shape of a natural channel."""
    water = x.bed
    if water - to < least:
        return False
    d, i0, i1 = seen_water(x)
    lo, hi = min(float(d[i0]), x.banks[0]), max(float(d[i1]), x.banks[1])
    u = np.linspace(-1.0, 1.0, 15)
    at = (lo + hi) / 2 + u * (hi - lo) / 2
    cut = to + (np.interp(at, x.sta, x.z).clip(None, water + WATER_FT) - to) * u ** 2
    out = (x.sta < lo) | (x.sta > hi)
    sta, z = np.r_[x.sta[out], at], np.r_[x.z[out], np.minimum(cut, np.interp(at, x.sta, x.z))]
    order = np.argsort(sta, kind="stable")
    x.sta, x.z = ras1d.thin(sta[order], z[order], [lo, hi])
    x.n = ras1d._with_channel(x.n, (round(lo, 1), round(hi, 1)), next(n for k, n in reversed(x.n) if k <= x.mid))
    x.banks = (round(lo, 1), round(hi, 1))
    return True


def seen_water(x) -> tuple[np.ndarray, int, int]:
    """Stations along a section, and which of them are the edges of the water that the lidar saw at the stream."""
    d = np.unique(np.r_[x.sta, np.linspace(x.sta[0], x.sta[-1], 1500)])
    flat = np.interp(d, x.sta, x.z) <= x.bed + WATER_FT
    i = int(np.argmin(np.abs(d - x.mid)))
    if not flat[i]:
        i = int(np.flatnonzero(flat)[np.argmin(np.abs(d[flat] - x.mid))])
    a, b = i, i
    while a > 0 and flat[a - 1]:
        a -= 1
    while b < len(d) - 1 and flat[b + 1]:
        b += 1
    return d, a, b


def under_water(sections: list, usual: Callable[[float], float], n: float, known: Optional[tuple[float, float]] = None) -> int:
    """Lower the channel by the depth of the water that the lidar saw, where no study names the bed: the depth at which the river's average flow, usual(ft below the dam) in cfs, runs in a channel as wide as that water,
    with the fall of the water over a mile and the channel's roughness (Manning). A parabola of this mean depth is half as deep again in its middle. Returns how many sections were lowered."""
    if len(sections) < 3:
        return 0
    s, level = np.array([x.s for x in sections]), np.minimum.accumulate([x.bed for x in sections])
    fall = [max((np.interp(a - HALF_MILE_FT, s, level) - np.interp(a + HALF_MILE_FT, s, level)) / (min(a + HALF_MILE_FT, s[-1]) - max(a - HALF_MILE_FT, s[0])), LEAST_FALL) for a in s]
    depth = []
    for x, f in zip(sections, fall):
        d, i0, i1 = seen_water(x)
        depth.append((usual(x.s) * n / (1.486 * max(float(d[i1] - d[i0]), 3.0) * f ** 0.5)) ** 0.6)
    smooth = [float(np.median(depth[max(i - 2, 0):i + 3])) for i in range(len(depth))]
    return sum(lower(x, x.bed - 1.5 * d, 0.2) for x, d in zip(sections, smooth) if x.theirs is None and not x.bank and not (known and known[0] <= x.s <= known[1]))


STEP_FT, LEAST_HALF_FT, TIMES_THE_WIDTH, STRAIGHT_FT = 150.0, 300.0, 6.0, 200.0  # in 2D: sections of the stream so far apart, so wide to each side, square to the stream's way over this length
ON_A_BANK_FT = 1.0  # a section whose lowest ground stands higher than the bed upstream lies on a road's bank or a dam


def usual_flow(run) -> Callable[[float], float]:
    """The river's average flow in cfs, so many feet below the dam. 0 where the national stream map has none."""
    rc, own = Reach.of(run), run.project.dam.drainage_area_sqmi
    return lambda s: rc.mean_flow * rc.area_at(s / FT_PER_MI) / own if own else 0.0


def into(run, b, v: dict) -> int:
    """Lower the channel of the 1D model b where the list says so. Where a survey shows the bed, nothing changes. Returns at how many sections, and says it."""
    if v.get("river_bed") != ESTIMATED or not Reach.of(run).mean_flow:
        return 0
    known = survey.span(run, v, b.river, projection(b.epsg))
    was = [x.bed for x in b.scene.valley]
    n = under_water(b.scene.valley, usual_flow(run), float(v["channel_n"]), known)
    if n:
        less = sorted(a - x.bed for a, x in zip(was, b.scene.valley) if a - x.bed > 0.01)
        b.notes.append(f"The lidar shows the water of the stream and not its bed. OpenEAP estimated the depth of that water from the river's average flow and lowered the channel at {n} of {len(was)} cross sections, by {less[len(less) // 2]:.1f} ft "
                       f"in the middle and {less[-1]:.1f} ft at most. Nobody measured it: a survey of the channel, or FEMA's own model, is better.")
    return n


def into_ground(run, ground, river: np.ndarray, v: dict, until: Optional[float] = None) -> str:
    """The same in the ground of a 2D model, between the foot of the dam and the place `until` along the river (the first section of FEMA's own model). Returns what to say, "" where nothing was lowered."""
    from .ras_cover import bankfull_width_ft, channel_line
    from .their_model import TheirReach, TheirSection
    from .their_model import into_ground as cut_in

    if v.get("river_bed") != ESTIMATED or not Reach.of(run).mean_flow:
        return ""
    rc, line, xs = Reach.of(run), LineString(channel_line(ground, river)), []
    for s in np.arange(float(v["toe_ft"]), min(line.length, until or np.inf), STEP_FT):
        a, b, p = (np.array(line.interpolate(k).coords[0]) for k in (max(s - STRAIGHT_FT, 0.0), min(s + STRAIGHT_FT, line.length), s))
        if (far := float(np.hypot(*(b - a)))) < 1.0:
            continue
        left, half = np.array([a[1] - b[1], b[0] - a[0]]) / far, max(TIMES_THE_WIDTH * bankfull_width_ft(rc.area_at(s / FT_PER_MI)), LEAST_HALF_FT)
        sta = np.arange(0.0, 2.0 * half + 1.0, ground.step)
        z = ground.at(p + left * (half - sta)[:, None])
        there = np.isfinite(z)
        if not there[np.abs(sta - half) < 2.0 * ground.step].all():
            continue
        a, b = (int(np.flatnonzero(~there[:len(sta) // 2])[-1]) + 1 if not there[:len(sta) // 2].all() else 0), (len(sta) // 2 + int(np.flatnonzero(~there[len(sta) // 2:])[0]) if not there[len(sta) // 2:].all() else len(sta))
        sta, z, ends = sta[a:b], z[a:b], p + left * (half - sta[[a, b - 1]])[:, None]
        near = np.abs(sta - half) <= max(2.0 * ground.step, 10.0)
        mid = float(sta[near][np.argmin(z[near])])
        xs.append(ras1d.Section(float(s), "", ends, mid - sta[0], sta - sta[0], z, (mid - sta[0] - 0.5 * ground.step, mid - sta[0] + 0.5 * ground.step), [(0.0, float(v["channel_n"]))]))
    low = np.minimum.accumulate([x.bed for x in xs]) if xs else []
    xs = [x for x, k in zip(xs, low) if x.bed <= k + ON_A_BANK_FT]
    was = [x.bed for x in xs]
    if not under_water(xs, usual_flow(run), float(v["channel_n"]), survey.span(run, v, river, projection(int(v["epsg"])))):
        return ""
    less = sorted(a - x.bed for a, x in zip(was, xs))
    cut_in(ground, [TheirReach("", "", [TheirSection("", x.line, x.sta, x.z, x.banks, x.n, (0.0, STEP_FT, 0.0), []) for x in xs], np.array(line.coords))])
    return (f"The lidar shows the water of the stream and not its bed. OpenEAP estimated the depth of that water from the river's average flow and lowered the channel in the terrain, by {less[len(less) // 2]:.1f} ft in the middle and {less[-1]:.1f} ft "
            "at most. Nobody measured it: a survey of the channel, or FEMA's own model, is better.")
