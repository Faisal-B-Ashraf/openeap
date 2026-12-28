"""Mistakes of kinds that nobody had thought of while the checks were written: the exam on silent mistakes that no check was made for.

They were chosen on December 26, 2026, after the last check had been written and before HEC-RAS had computed one of them. No check, limit or training had been made with them when the exam was scored on
December 28 (docs/training_record.md). The checks for these kinds came after that, so a second run of this exam only shows whether they work. LAB_LATE=1 adds the mistakes to those of faults.py, and only
late.py asks for them.
"""

from __future__ import annotations

import numpy as np
from faults import BREACHED, STORM, either, fault, no_twins

LATE = ("sections_swapped", "length_slip", "creek_filled", "n_swapped", "plain_ineffective", "sections_copied", "side_at_first", "end_level", "pool_fed", "breach_deep", "crest_notch", "terrain_shifted", "n_default")


def _free(m) -> list:
    """The cross sections that no road, side stream or end of the model needs."""
    names = {i.name for i in m.sc.inflows}
    return [x for x, y in zip(m.sc.valley[2:-2], m.sc.valley[3:]) if not x.bank and not y.bank and x.rs not in names]


GROUND = ("sta", "z", "n", "banks", "ineffective", "mid")


@fault("sections_swapped", "Two cross sections have each other's ground", ("1d",))
def _(m, rng):
    x = _free(m)
    if len(x) < 8:
        return None
    i = int(rng.integers(0, len(x) - 5))
    a, b = x[i], x[min(i + int(rng.integers(4, 13)), len(x) - 1)]
    for k in GROUND:
        p, q = getattr(a, k), getattr(b, k)
        setattr(a, k, q), setattr(b, k, p)
    return {"miles": [round(a.s / 5280, 2), round(b.s / 5280, 2)]}


@fault("length_slip", "One distance between two cross sections with a digit too many", ("1d",))
def _(m, rng):
    x = _free(m)
    if not x:
        return None
    x = either(rng, *x)
    x.lengths = tuple(10 * q for q in x.lengths)
    return {"miles": round(x.s / 5280, 2), "ft": x.lengths[1]}


@fault("creek_filled", "The creek is missing in the cross sections, as in ground taken while the water stood high", ("1d",))
def _(m, rng):
    k, n = float(rng.uniform(0.6, 0.95)), 0
    for x in m.sc.valley:
        here = (x.sta >= x.banks[0]) & (x.sta <= x.banks[1])
        low, rim = float(x.z[here].min(initial=np.inf)), float(np.interp(x.banks, x.sta, x.z).min())
        if here.sum() >= 3 and rim - low > 1:
            x.z, n = np.where(here, np.maximum(x.z, low + k * (rim - low)), x.z), n + 1
    return {"share": k, "sections": n} if n > len(m.sc.valley) / 3 else None


@fault("n_swapped", "Manning's n of the creek and of the flood plain exchanged", ("1d",))
def _(m, rng):
    n = 0
    for x in m.sc.valley:
        creek = [q for a, q in x.n if a <= x.mid][-1]
        beside = [q for a, q in x.n if not x.banks[0] <= a < x.banks[1]]
        plain = float(np.median(beside)) if beside else creek
        n += abs(plain - creek) > 0.01
        x.n = [(a, plain if x.banks[0] <= a < x.banks[1] else creek) for a, _ in x.n]
    return {"sections": n} if n > len(m.sc.valley) / 2 else None


@fault("plain_ineffective", "The whole flood plain marked as ineffective, so that only the creek carries the flood", ("1d",))
def _(m, rng):
    for x in m.sc.valley:
        a, b, top = float(x.sta[0]), float(x.sta[-1]), round(float(x.z.max()) + 1, 2)
        x.ineffective = [(p, q, top) for p, q in ((a, x.banks[0]), (x.banks[1], b)) if q - p > 1]
    return {}


@fault("sections_copied", "A row of cross sections copied from the one above them, at its level", ("1d",))
def _(m, rng):
    x, many = _free(m), int(rng.integers(4, 9))
    if len(x) < many + 6:
        return None
    i = int(rng.integers(1, len(x) - many - 1))
    for y in x[i + 1:i + 1 + many]:
        for k in GROUND:
            v = getattr(x[i], k)
            setattr(y, k, v.copy() if isinstance(v, np.ndarray) else list(v) if isinstance(v, list) else v)
    return {"from_mile": round(x[i].s / 5280, 2), "sections": many}


@fault("side_at_first", "The floods of all side streams enter where the first one does", ("1d",), STORM)
def _(m, rng):
    names = [i.name for i in m.sc.inflows if i.name in m.pl.side_inflows]
    if len(names) < 2 or len({(dt, len(q)) for dt, q in m.pl.side_inflows.values()}) > 1:
        return None
    dt = m.pl.side_inflows[names[0]][0]
    whole = sum(m.pl.side_inflows[k][1] for k in names)
    m.pl.side_inflows = {**m.pl.side_inflows, **{k: (dt, np.full(len(whole), 1.0)) for k in names[1:]}, names[0]: (dt, whole)}
    return {"streams": len(names)}


@fault("end_level", "A fixed water level at the lower end that belongs to another place", ("1d",))
def _(m, rng):
    k = float(rng.uniform(0.5, 1.2))
    m.sc.outlet_level = round(m.sc.sections[-1].bed + k * m.height, 2)
    return {"ft_deep": round(k * m.height, 1)}


@fault("pool_fed", "A constant flow into the reservoir that is not there")
def _(m, rng):
    k = float(rng.uniform(0.1, 0.3))
    dt, q = m.pl.pool_inflow
    m.pl.pool_inflow = (dt, q + k * float(m.v["peak_cfs"]))
    return {"share": k}


@fault("breach_deep", "The breach goes down below the streambed", runs=BREACHED)
def _(m, rng):
    br, k = m.pl.breach, float(rng.uniform(0.15, 0.35))
    br.bottom_elev = round(br.bottom_elev - k * (br.trigger_elev - br.bottom_elev), 2)
    br.piping_elev = round((br.bottom_elev + br.trigger_elev) / 2, 2)
    return {"share": k}


@fault("crest_notch", "One low point typed into the top of the dam")
def _(m, rng):
    s, z = np.array(m.sc.dam_profile, float).T
    d, wide = float(rng.uniform(0.15, 0.4)) * m.height, float(rng.uniform(20, 60))
    at = float(rng.uniform(0.15, 0.85)) * (s[-1] - s[0]) + s[0]
    top = float(np.interp(at, s, z))
    if s[-1] - s[0] < 6 * wide or top < m.crest - 1:
        return None
    keep = np.abs(s - at) > wide / 2 + 1
    row = [(at - wide / 2 - 1, top), (at - wide / 2, top - d), (at + wide / 2, top - d), (at + wide / 2 + 1, top)]
    m.sc.dam_profile = no_twins(sorted([(round(float(a), 1), round(float(b), 2)) for a, b in [*zip(s[keep], z[keep]), *row]]))
    return {"down_ft": d, "wide_ft": wide}


@fault("terrain_shifted", "The ground lies beside the dam and the roads, as with a wrong map projection", ("2d",))
def _(m, rng):
    ft, way = float(rng.uniform(150, 450)), float(rng.uniform(0, 2 * np.pi))
    r, c = (int(round(ft * f(way) / m.b.ground.step)) for f in (np.sin, np.cos))

    def move(z):
        return z[np.clip(np.arange(z.shape[0]) - r, 0, z.shape[0] - 1)][:, np.clip(np.arange(z.shape[1]) - c, 0, z.shape[1] - 1)]
    m.terrain = move
    return {"ft": ft, "degrees": round(float(np.degrees(way)))}


@fault("n_default", "HEC-RAS's own Manning's n of 0.06 everywhere, because the land cover is not tied to the model", ("2d",))
def _(m, rng):
    if m.b.cover is None:
        return None
    m.sc.manning = 0.06
    m.b.cover.table = [(c, name, 0.06) for c, name, _ in m.b.cover.table]
    return {}
