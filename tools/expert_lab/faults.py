"""The mistakes put into unaltered models on purpose, one at a time, and the harmless differences between two careful modelers.

A fault changes the model the way a person or a file mix-up would: a unit, a datum, a decimal, a wrong choice, a mesh that is too small.
Each returns what it did, so that every run carries its own label. How much a fault matters is not decided here: it is measured, against the
same model without it.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from datetime import timedelta
from typing import Callable, Optional

import numpy as np

from openeap.hec.ras_files import no_twins

STEPS = [0.1, 0.2, 0.3, 0.4, 0.5, 1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30, 60, 120, 300, 600]


@dataclass
class Model:
    """One model about to be written: what faults act on."""
    kind: str  # 2d | 1d
    b: object  # ras_scene.Built
    pl: object  # ras_files.Plan
    v: dict  # the variable list's values
    crest: float  # NAVD88 ft
    bed: float
    routed: Optional[Callable] = None  # (minutes, number) -> what HEC-HMS lets out of the dam over the same hours
    rebuild: dict = field(default_factory=dict)  # geometry to build again with these values (cell_ft, narrow, ...)
    terrain: Optional[Callable] = None  # changes the ground grid; the terrain is then made again
    text: Optional[Callable] = None  # changes the written files (their folder)
    pool_at: Optional[Callable] = None  # hours into the run -> the pool that HEC-HMS has then, NAVD88 ft

    @property
    def sc(self):
        return self.b.scene

    @property
    def height(self) -> float:
        return self.crest - self.bed

    @property
    def step(self) -> float:
        s = self.pl.interval
        return 60.0 * float(s[:-3]) if s.endswith("MIN") else float(s[:-3])

    @step.setter
    def step(self, s: float):
        self.pl.interval = f"{s / 60:g}MIN" if s >= 60 else f"{s:g}SEC"


def log_between(rng, a: float, b: float) -> float:
    return float(math.exp(rng.uniform(math.log(a), math.log(b))))


def either(rng, *xs):
    return xs[int(rng.integers(len(xs)))]


# ------------------------------------------------------------------ harmless differences


def vary(m: Model, rng, least: bool = False) -> dict:
    """What two careful modelers would choose differently. least: nothing, the model as OpenEAP suggests it."""
    if least:
        return {}
    did = {}
    k = did["n"] = round(float(rng.uniform(0.85, 1.2)), 3)
    roughen(m, k)
    k = did["slope"] = round(log_between(rng, 0.6, 1.6), 3)
    m.sc.outlet_slope = float(f"{m.sc.outlet_slope * k:.3g}")
    if m.pl.breach:
        br = m.pl.breach
        a, c = did["width"], did["time"] = round(log_between(rng, 0.72, 1.35), 3), round(log_between(rng, 0.7, 1.5), 3)
        br.bottom_width_ft, br.formation_hr = round(br.bottom_width_ft * a, 1), round(br.formation_hr * c, 3)
        br.weir_coef = did["breach_coef"] = round(float(rng.uniform(2.4, 2.8)), 2)
        br.progression = did["progression"] = either(rng, "linear", "linear", "sine")
    if m.kind == "2d":
        m.pl.equation = did["equation"] = either(rng, 1, 1, 2)
        m.pl.mapping_interval = did["output"] = either(rng, "2MIN", "5MIN", "5MIN", "10MIN")
        m.pl.theta = did["theta"] = either(rng, 1.0, 1.0, 0.8)
        m.pl.submergence_exponent = did["submergence"] = either(rng, 3.0, 3.0, 1.0)  # 1 is HEC-RAS's own
    else:
        m.pl.mapping_interval = did["output"] = either(rng, "1MIN", "2MIN", "5MIN")
    m.sc.dam_coef = did["dam_coef"] = round(float(rng.uniform(2.5, 2.8)), 2)
    return did


def roughen(m: Model, k: float, channel: bool = True) -> None:
    if m.kind == "2d":
        m.sc.manning = float(f"{m.sc.manning * k:.4g}")
        if m.b.cover is not None:
            m.b.cover.table = [(c, nm, float(f"{n * k:.4g}")) for c, nm, n in m.b.cover.table]
    else:
        for x in m.sc.sections:
            x.n = [(a, float(f"{n * k:.4g}")) for a, n in x.n]


# ------------------------------------------------------------------ mistakes


@dataclass
class Fault:
    id: str
    says: str  # in plain words
    kinds: tuple[str, ...]
    do: Callable  # (Model, rng) -> what was done, or None when it cannot be done to this model
    runs: tuple[str, ...]


FAULTS: dict[str, Fault] = {}
BREACHED = ("sunny_day", "sdf")
STORM = ("sdf", "sdf_no_breach")


def fault(id_: str, says: str, kinds=("2d", "1d"), runs=(*BREACHED, "sdf_no_breach")):
    def add(f):
        FAULTS[id_] = Fault(id_, says, kinds, f, runs)
        return f
    return add


# roughness

@fault("n_low", "Manning's n far too low for the ground")
def _(m, rng):
    k = log_between(rng, 0.25, 0.6)
    roughen(m, k)
    return {"times": k}


@fault("n_high", "Manning's n far too high for the ground")
def _(m, rng):
    k = log_between(rng, 1.8, 3.5)
    roughen(m, k)
    return {"times": k}


@fault("n_slip", "Manning's n with the decimal point in the wrong place")
def _(m, rng):
    k = either(rng, 0.1, 10.0)
    roughen(m, k)
    return {"times": k}


# mesh and sections

@fault("cells_coarse", "Mesh cells far too large for the valley", ("2d",))
def _(m, rng):
    m.rebuild["cells"] = k = log_between(rng, 2.5, 6.0)
    return {"times": k, "cell_ft": m.sc.cell_ft * k}


@fault("mesh_narrow", "The 2D area ends inside the flood", ("2d",))
def _(m, rng):
    m.rebuild["narrow"] = k = float(rng.uniform(0.25, 0.65))
    return {"share": k}


@fault("sections_narrow", "Cross sections that end inside the flood", ("1d",))
def _(m, rng):
    k = float(rng.uniform(0.25, 0.65))
    for x in m.sc.valley:
        half = k * max(x.sta[-1] - x.sta[0], 1.0) / 2
        a, b = max(x.mid - half, x.sta[0]), min(x.mid + half, x.sta[-1])
        crop(x, a, b)
    return {"share": k}


def crop(x, a: float, b: float) -> None:
    """Cut a cross section to its stations a to b."""
    a, b = float(np.ceil(a)), float(np.floor(b))  # whole feet, so that stations and bank stations are written alike
    keep = (x.sta > a) & (x.sta < b)
    if keep.sum() < 4:
        return
    sta, z = np.r_[a, x.sta[keep], b], np.r_[np.interp([a], x.sta, x.z), x.z[keep], np.interp([b], x.sta, x.z)]
    L = max(np.hypot(*(x.line[-1] - x.line[0])), 1e-9)
    u = (x.line[-1] - x.line[0]) / L
    x.line = np.array([x.line[0] + a * u, x.line[0] + b * u])
    n0 = [q for q in x.n if q[0] <= a]
    x.n = [(0.0, (n0[-1] if n0 else x.n[0])[1])] + [(q - a, n) for q, n in x.n if a < q < b]
    x.banks = (float(np.clip(x.banks[0], a, b) - a), float(np.clip(x.banks[1], a, b) - a))
    if x.banks[1] - x.banks[0] < 1:
        x.banks = (0.0, float(b - a))
    x.ineffective = [(max(p, a) - a, min(q, b) - a, e) for p, q, e in x.ineffective if min(q, b) - max(p, a) > 1]
    x.sta, x.z, x.mid = np.round(sta - a, 1), z, float(np.clip(x.mid, a, b) - a)
    near = [int(np.argmin(np.abs(x.sta - q))) for q in x.banks]
    x.banks = tuple(float(x.sta[i]) for i in near)


@fault("sections_sparse", "Cross sections too far apart", ("1d",))
def _(m, rng):
    k = int(rng.integers(3, 7))
    sc = m.sc
    head, rest = sc.sections[:3], sc.sections[3:]
    if len(rest) < 3 * k:
        return None
    here, beside = {i.name for i in sc.inflows}, {id(x) for n in sc.nodes for x in (n.up, n.down)}  # a road needs its own two sections
    keep = [x for i, x in enumerate(rest[:-1]) if i % k == k - 1 or x.rs in here or id(x) in beside] + rest[-1:]
    kept, out = {id(x) for x in keep}, [head[0], head[1]]
    prev = head[2]
    add = np.array(prev.lengths, float)
    for x in rest:
        if id(x) in kept:
            prev.lengths = tuple(float(q) for q in add)
            out.append(prev)
            prev, add = x, np.array(x.lengths, float)
        else:
            add = add + np.array(x.lengths, float)
    out.append(prev)
    prev.lengths = (0.0, 0.0, 0.0)
    sc.sections = out
    return {"one_in": k}


@fault("section_spike", "The ground of one cross section 10 to 100 ft off", ("1d",))
def _(m, rng):
    """A digit typed wrong in every elevation of the stream there, or a whole section on another datum."""
    free = [x for x, y in zip(m.sc.valley[2:-2], m.sc.valley[3:]) if not x.bank and not y.bank and x.rs not in {i.name for i in m.sc.inflows}]
    if not free:
        return None
    x, whole = either(rng, *free), bool(rng.integers(2))
    off = either(rng, 10.0, 10.0, 20.0, 30.0, 100.0) * either(rng, 1.0, 1.0, -1.0)
    here = np.ones(len(x.z), bool) if whole else (x.sta >= x.banks[0]) & (x.sta <= x.banks[1])
    x.z = np.where(here, x.z + off, x.z)
    if whole:
        x.ineffective = [(a, b, e + off) for a, b, e in x.ineffective]
    return {"ft": off, "whole": whole, "miles": round(x.s / 5280, 2)}


@fault("lengths_wrong", "Reach lengths between cross sections in the wrong units or doubled", ("1d",))
def _(m, rng):
    k = either(rng, 0.3048, 3.2808, 2.0, 0.5)
    for x in m.sc.valley:
        x.lengths = tuple(q * k for q in x.lengths)
    return {"times": k}


@fault("banks_wide", "Bank stations at the ends of the sections, so the channel's n is used on the flood plain", ("1d",))
def _(m, rng):
    n = 0
    for x in m.sc.valley:
        inside = [q[1] for q in x.n if q[0] <= x.mid]
        x.n = [(0.0, inside[-1] if inside else x.n[0][1])]
        x.banks = (float(x.sta[1]), float(x.sta[-2])) if len(x.sta) > 4 else x.banks
        n += 1
    return {"sections": n}


# computation

@fault("step_long", "Computation interval far too long for the cells")
def _(m, rng):
    want = m.step * log_between(rng, 5, 30)
    s = min((x for x in STEPS if x >= 5), key=lambda x: abs(math.log(x / want)))
    if s <= 2 * m.step:
        return None
    m.pl.courant = None
    m.step = s
    if m.kind == "2d" and s > 60:
        m.pl.mapping_interval = "10MIN"
    return {"step_s": s}


@fault("diffusion", "Diffusion wave equations for a sudden flood", ("2d",))
def _(m, rng):
    m.pl.equation = 0
    return {}


@fault("run_short", "The run ends before the flood has passed")
def _(m, rng):
    k = float(rng.uniform(0.12, 0.5))
    before = m.pl.hours
    lead = 0.0
    if m.pl.sid != "sunny_day":  # the breach comes some hours into the storm; the run still gets that far
        lead = max(before - float(m.v["sdf_hours"]) * 0.6, 0.0)
    m.pl.hours = max(math.ceil((lead + k * (before - lead)) * 2) / 2, 0.5)
    return {"hours": m.pl.hours, "of": before} if m.pl.hours < 0.8 * before else None


@fault("start_late", "The run begins in the middle of the storm")
def _(m, rng):
    """What came before is missing in 2D, and a river in 1D starts as if the flows of that moment had lasted for ever."""
    if m.pl.sid == "sunny_day" or m.routed is None or m.pool_at is None:
        return None
    dt, q = m.pl.pool_inflow
    out = np.asarray(m.routed(dt, len(q)), float)
    all_ = out + sum((np.asarray(x[1], float)[:len(q)] for x in m.pl.side_inflows.values()), np.zeros(len(q)))
    n = int(np.argmax(all_ >= float(rng.uniform(0.2, 0.45)) * all_.max()))
    late = n * dt / 60.0
    if late < 1.0 or late > m.pl.hours - 3.0 or all_[:n].sum() < 0.03 * all_.sum():
        return None
    m.pl.start, m.pl.hours, m.pl.pool_start_elev, m.pl.start_flow_cfs = m.pl.start + timedelta(hours=late), m.pl.hours - late, round(float(m.pool_at(late)), 2), float(out[n])
    first = float(out[n] + (m.sc.pilot_cfs if m.kind == "1d" else 0.0)) if m.kind == "1d" else float(q[n])  # the reservoir keeps its level while the river settles
    m.pl.pool_inflow = (dt, np.r_[first, q[n + 1:]])
    m.pl.side_inflows = {k: (d, np.asarray(x)[n:]) for k, (d, x) in m.pl.side_inflows.items()}
    return {"hours": late, "share": float(all_[:n].sum() / all_.sum())}


@fault("output_coarse", "Results written so seldom that the peak falls between them")
def _(m, rng):
    m.pl.mapping_interval = either(rng, "30MIN", "1HOUR", "2HOUR")
    m.pl.hydrograph_s = {"30MIN": 1800.0, "1HOUR": 3600.0, "2HOUR": 7200.0}[m.pl.mapping_interval]
    return {"every": m.pl.mapping_interval}


@fault("reservoir_tolerance", "The reservoir's tolerance at HEC-RAS's default or looser", ("2d",), runs=BREACHED)
def _(m, rng):
    m.pl.sa_tol = either(rng, 0.05, 0.1, 0.02)
    return {"tolerance": m.pl.sa_tol}


@fault("tolerance_loose", "Loose tolerances and few iterations", ("2d",))
def _(m, rng):
    m.pl.ws_tol = m.pl.volume_tol = float(rng.uniform(0.1, 0.5))
    m.pl.max_iterations = int(rng.integers(1, 4))
    m.pl.courant = None
    return {"tolerance": m.pl.ws_tol, "iterations": m.pl.max_iterations}


# the edges

@fault("outlet_steep", "Slope at the downstream end far too steep")
def _(m, rng):
    k = log_between(rng, 8, 40)
    m.sc.outlet_slope = float(f"{min(m.sc.outlet_slope * k, 0.2):.3g}")
    return {"times": k}


@fault("outlet_flat", "Slope at the downstream end far too flat")
def _(m, rng):
    k = log_between(rng, 8, 40)
    m.sc.outlet_slope = float(f"{max(m.sc.outlet_slope / k, 1e-6):.3g}")
    return {"times": 1 / k}


@fault("no_outlet", "No boundary condition where the water should leave the model", ("2d",))
def _(m, rng):
    def drop(job):
        u = job / "openeap.u01"
        u.write_bytes(b"".join(x for x in u.read_bytes().splitlines(keepends=True) if not x.startswith(b"Friction Slope=")))
    m.text = drop
    return {}


# the breach

@fault("breach_narrow", "The breach far too narrow", runs=BREACHED)
def _(m, rng):
    k = log_between(rng, 0.08, 0.4)
    m.pl.breach.bottom_width_ft = round(max(m.pl.breach.bottom_width_ft * k, 1.0), 1)
    m.pl.breach.left_slope = m.pl.breach.right_slope = min(m.pl.breach.left_slope, 0.3)
    return {"times": k}


@fault("breach_no_bottom", "A V without a bottom, while the dam is piping", runs=BREACHED)
def _(m, rng):
    b = m.pl.breach
    deep = m.crest - b.bottom_elev
    if not b.piping or deep <= 0:
        return None
    b.left_slope = b.right_slope = round(b.bottom_width_ft / deep + (b.left_slope + b.right_slope) / 2, 2)
    b.bottom_width_ft = 0.0
    return {"slope": b.left_slope}


@fault("breach_wide", "The breach far too wide", runs=BREACHED)
def _(m, rng):
    k = log_between(rng, 2.2, 5)
    long = m.b.dam_to - m.b.dam_from
    w = min(m.pl.breach.bottom_width_ft * k, 0.95 * long)
    if w < 1.5 * m.pl.breach.bottom_width_ft:
        return None
    k = w / m.pl.breach.bottom_width_ft
    m.pl.breach.bottom_width_ft, m.pl.breach.center_sta = round(w, 1), round((m.b.dam_from + m.b.dam_to) / 2, 1)
    m.pl.breach.left_slope = m.pl.breach.right_slope = 0.1
    return {"times": k}


@fault("breach_slow", "The breach forms far too slowly", runs=BREACHED)
def _(m, rng):
    k = either(rng, *[log_between(rng, 3, 10)] * 3, 60.0)  # 60: minutes typed as hours
    m.pl.breach.formation_hr = round(m.pl.breach.formation_hr * k, 2)
    return {"times": k}


@fault("breach_fast", "The breach forms far too fast", runs=BREACHED)
def _(m, rng):
    k = log_between(rng, 0.03, 0.2)
    m.pl.breach.formation_hr = round(max(m.pl.breach.formation_hr * k, 0.02), 3)
    return {"times": k}


@fault("breach_shallow", "The breach stops well above the streambed", runs=BREACHED)
def _(m, rng):
    br, k = m.pl.breach, float(rng.uniform(0.3, 0.7))
    br.bottom_elev = round(br.bottom_elev + k * (br.trigger_elev - br.bottom_elev), 2)
    br.piping_elev = round((br.bottom_elev + br.trigger_elev) / 2, 2)
    return {"share": k}


@fault("breach_in_ground", "The breach at the wrong place along the dam, where the ground is higher than its bottom", ("2d",), BREACHED)
def _(m, rng):
    """Up on the valley side, as with a station read from the wrong end of the dam."""
    br, b = m.pl.breach, m.b
    half = br.bottom_width_ft / 2 + 0.5 * (br.left_slope + br.right_slope) * (m.crest - br.bottom_elev)
    end = max((b.dam_from + half, b.dam_to - half), key=lambda q: abs(q - br.center_sta))  # HEC-RAS wants all of it on the dam
    if abs(end - br.center_sta) < max(half, 2 * m.sc.cell_ft):
        return None
    was, br.center_sta = br.center_sta, round(br.center_sta + float(rng.uniform(0.6, 1.0)) * (end - br.center_sta), 1)
    return {"ft_along_the_dam": round(br.center_sta - was)}


@fault("breach_never", "The pool never reaches the level that starts the breach", runs=BREACHED)
def _(m, rng):
    m.pl.breach.trigger_elev = round(m.crest + float(rng.uniform(1, 6)), 2)
    return {"above_crest_ft": m.pl.breach.trigger_elev - m.crest}


@fault("breach_early", "The breach starts long before the pool peaks", runs=("sdf",))
def _(m, rng):
    p0, p1 = m.pl.pool_start_elev, m.pl.breach.trigger_elev
    if p1 - p0 < 0.08 * m.height:
        return None
    m.pl.breach.trigger_elev = round(p0 + 0.02 * (p1 - p0) + 0.05, 2)
    return {"below_peak_ft": p1 - m.pl.breach.trigger_elev}


@fault("breach_coef", "Breach weir coefficient out of range", runs=BREACHED)
def _(m, rng):
    m.pl.breach.weir_coef = round(either(rng, float(rng.uniform(0.6, 1.4)), float(rng.uniform(4.2, 6.5))), 2)
    return {"coef": m.pl.breach.weir_coef}


# the reservoir

@fault("pool_low", "The pool starts far too low")
def _(m, rng):
    k = float(rng.uniform(0.2, 0.55))
    down = k * (m.pl.pool_start_elev - m.bed)
    m.pl.pool_start_elev = round(m.pl.pool_start_elev - down, 2)
    if m.pl.sid == "sunny_day":
        m.pl.breach.trigger_elev = round(m.pl.pool_start_elev - 0.1, 2)
        m.pl.breach.piping_elev = round((m.pl.breach.bottom_elev + m.pl.breach.trigger_elev) / 2, 2)
        if m.pl.breach.trigger_elev < m.pl.breach.bottom_elev + 1:
            return None
    return {"down_ft": down}


@fault("pool_high", "The sunny-day pool starts near the top of the dam", runs=("sunny_day",))
def _(m, rng):
    room = m.crest - m.pl.pool_start_elev
    if room < 0.12 * m.height:
        return None
    up = float(rng.uniform(0.7, 0.98)) * room
    m.pl.pool_start_elev = round(m.pl.pool_start_elev + up, 2)
    m.pl.breach.trigger_elev = round(m.pl.pool_start_elev - 0.1, 2)
    return {"up_ft": up}


@fault("storage_units", "The storage curve in the wrong units")
def _(m, rng):
    k = either(rng, 1 / 43.56, 0.3259, 0.5042, 1.9835, 3.0689, 0.1, 10.0, 1.2335, 0.8107)
    m.sc.elev_volume = [(e, round(s * k, 2)) for e, s in m.sc.elev_volume]
    return {"times": k}


@fault("storage_datum", "The storage curve on another datum than the dam")
def _(m, rng):
    d = either(rng, -1, 1) * float(rng.uniform(0.12, 0.45)) * m.height
    m.sc.elev_volume = [(round(e + d, 2), s) for e, s in m.sc.elev_volume]
    if m.pl.pool_start_elev <= m.sc.elev_volume[0][0] + 1:
        return None
    return {"up_ft": d}


@fault("storage_capped", "The storage curve ends below the top of the dam")
def _(m, rng):
    top = m.pl.pool_start_elev + 0.1 * max(m.crest - m.pl.pool_start_elev, 1)
    keep = [q for q in m.sc.elev_volume if q[0] <= top]
    if len(keep) < 3 or len(keep) > len(m.sc.elev_volume) - 2:
        return None
    m.sc.elev_volume = keep
    return {"ends_ft": keep[-1][0], "crest_ft": m.crest}


@fault("storage_lidar", "The storage curve counts only the room above the water that lidar saw")
def _(m, rng):
    seen = float(m.v.get("lidar_pool_ft") or 0.0) or m.bed + float(rng.uniform(0.55, 0.8)) * m.height
    e, s = np.array(m.sc.elev_volume, float).T
    if seen >= m.pl.pool_start_elev or seen <= e[0] + 1:
        seen = m.bed + 0.92 * (m.pl.pool_start_elev - m.bed)
    v = np.maximum(s - np.interp(seen, e, s), 0.0) + 0.01 * np.arange(len(s))  # HEC-RAS wants every volume above the one before
    m.sc.elev_volume = [(float(a), round(float(b), 2)) for a, b in zip(e, v)]
    return {"seen_ft": seen}


# elevations and ground

@fault("datum_shift", "The dam and the terrain on different datums")
def _(m, rng):
    d = either(rng, -1, 1) * float(rng.uniform(0.08, 0.35)) * m.height
    lift(m, d)
    return {"up_ft": d}


def lift(m: Model, d: float) -> None:
    """The dam, the pool and the breach d feet higher than the ground says."""
    m.sc.dam_profile = no_twins([(s, round(z + d, 2)) for s, z in m.sc.dam_profile])
    m.sc.elev_volume = [(round(e + d, 2), v) for e, v in m.sc.elev_volume]
    m.pl.pool_start_elev = round(m.pl.pool_start_elev + d, 2)
    br = m.pl.breach
    if br:
        br.trigger_elev, br.bottom_elev, br.piping_elev = (round(x + d, 2) for x in (br.trigger_elev, br.bottom_elev, br.piping_elev))
        if d < 0:  # HEC-RAS takes no breach below the ground beside the dam
            br.bottom_elev = round(max(br.bottom_elev, m.b.low_ground + 0.1), 2)
            br.piping_elev = round(max(br.piping_elev, br.bottom_elev + 0.5), 2)


@fault("terrain_metres", "Ground elevations in metres in a model in feet")
def _(m, rng):
    if m.kind == "2d":
        m.terrain = lambda z: z * 0.3048
    else:
        for x in m.sc.valley:
            x.z = x.z * 0.3048
            x.ineffective = [(a, b, e * 0.3048) for a, b, e in x.ineffective]
    return {}


@fault("terrain_holes", "Holes or spikes in the terrain where data are missing", ("2d",))
def _(m, rng):
    n, deep, wide = int(rng.integers(4, 14)), float(rng.uniform(15, 60)), float(rng.uniform(60, 260))
    river, g = m.b.river, m.b.ground
    at = river[rng.integers(len(river) // 20 + 1, len(river), n)] + rng.normal(0, 120, (n, 2))
    sign = either(rng, -1.0, -1.0, 1.0)

    def dig(z):
        z = z.copy()
        for x, y in at:
            c, r = int((x - g.x0) / g.step), int((g.y1 - y) / g.step)
            h = max(int(wide / g.step / 2), 1)
            z[max(r - h, 0):r + h, max(c - h, 0):c + h] += sign * deep
        return z
    m.terrain = dig
    return {"places": n, "ft": sign * deep, "wide_ft": wide}


# flows

@fault("inflow_units", "The flood into the reservoir in the wrong units", runs=STORM)
def _(m, rng):
    k = either(rng, 35.3147, 1 / 35.3147, 1 / 35.3147)
    dt, q = m.pl.pool_inflow
    m.pl.pool_inflow = (dt, q * k)
    return {"times": k}


@fault("storm_other", "The flood of another storm: far smaller or far larger than the design flood", runs=STORM)
def _(m, rng):
    k = either(rng, log_between(rng, 0.2, 0.6), log_between(rng, 1.7, 4.0))
    dt, q = m.pl.pool_inflow
    m.pl.pool_inflow = (dt, q * k)
    return {"times": k}


@fault("inflow_interval", "The time step of the flood hydrograph entered wrong, so that the flood is stretched or squeezed", runs=STORM)
def _(m, rng):
    k = either(rng, 1 / 4, 1 / 3, 1 / 2, 2.0, 3.0, 4.0)
    dt, q = m.pl.pool_inflow
    i = np.arange(len(q), dtype=float)
    m.pl.pool_inflow = (dt, np.interp(i / k, i, q))
    return {"times": k}


@fault("inflow_routed", "The flood that leaves the dam in HEC-HMS used as the flood that enters the reservoir", runs=STORM)
def _(m, rng):
    if m.routed is None:
        return None
    dt, q = m.pl.pool_inflow
    out = m.routed(dt, len(q))
    if out.max() > 0.92 * np.max(q):
        return None
    m.pl.pool_inflow = (dt, out)
    return {"times": float(out.max() / np.max(q))}


@fault("side_missing", "The side streams' floods left out", runs=STORM)
def _(m, rng):
    v = sum(float(np.sum(q)) * dt for dt, q in m.pl.side_inflows.values())
    if not v > 0:
        return None
    m.pl.side_inflows = {k: (dt, np.full(len(q), max(float(np.min(q)), 1.0))) for k, (dt, q) in m.pl.side_inflows.items()}
    return {}


@fault("side_double", "The side streams' floods counted more than once", runs=STORM)
def _(m, rng):
    k = float(rng.uniform(2, 5))
    if not m.pl.side_inflows:
        return None
    m.pl.side_inflows = {a: (dt, q * k) for a, (dt, q) in m.pl.side_inflows.items()}
    return {"times": k}


# the dam

@fault("crest_low", "The top of the dam too low in the model")
def _(m, rng):
    d = float(rng.uniform(0.12, 0.4)) * m.height
    m.sc.dam_profile = no_twins([(s, round(max(z - d, min(z, m.pl.pool_start_elev - d / 2)), 2)) for s, z in m.sc.dam_profile])
    return {"down_ft": d}


@fault("crest_high", "The top of the dam too high in the model")
def _(m, rng):
    d = float(rng.uniform(0.08, 0.3)) * m.height
    top = m.crest - 0.02 * m.height
    m.sc.dam_profile = no_twins([(s, round(z + d if z >= top else z, 2)) for s, z in m.sc.dam_profile])
    return {"up_ft": d}


@fault("spillway_missing", "No spillway in the model", runs=STORM)
def _(m, rng):
    if min(z for _, z in m.sc.dam_profile) > m.crest - 1:
        return None
    m.sc.dam_profile = no_twins([(s, round(max(z, m.crest), 2)) for s, z in m.sc.dam_profile])
    return {}


@fault("spillway_low", "The spillway lower than the water it should hold, so that the reservoir runs down by itself")
def _(m, rng):
    low = min(z for _, z in m.sc.dam_profile)
    if low > m.crest - 1:
        return None
    d = low - m.bed
    k = float(rng.uniform(0.15, 0.45))
    m.sc.dam_profile = no_twins([(s, round(z - k * d if z < m.crest - 1 else z, 2)) for s, z in m.sc.dam_profile])
    return {"down_ft": k * d}


@fault("dam_coef", "Weir coefficient of the dam or spillway out of range", runs=STORM)
def _(m, rng):
    m.sc.dam_coef = round(either(rng, float(rng.uniform(0.3, 1.2)), float(rng.uniform(4.5, 8))), 2)
    return {"coef": m.sc.dam_coef}


@fault("pilot_high", "Far too much water in the river to keep the model stable", ("1d",))
def _(m, rng):
    k = float(rng.uniform(0.15, 0.4))
    add = k * float(m.v["peak_cfs"])
    m.sc.pilot_cfs = float(m.sc.pilot_cfs) + add
    dt, q = m.pl.pool_inflow
    m.pl.pool_inflow = (dt, q + add)
    return {"share": k}


@fault("tables_low", "The cross sections' property tables end below the flood", ("1d",))
def _(m, rng):
    deep = max(float(np.median([max(x.z[0], x.z[-1]) - x.z.min() for x in m.sc.valley])), 5.0)
    k = float(rng.uniform(0.15, 0.6))

    def low(job):
        g = job / "openeap.g01"
        g.write_bytes(re.sub(rb"(XS HTab Starting El and Incr=[^,]*),[^,]*,.*", lambda x: x.group(1) + f",{max(k * deep / 20, 0.05):.2f}, 20 ".encode(), g.read_bytes()))
    m.text = low
    return {"share": k, "high_ft": k * deep}


@fault("no_warmup", "A 1D run without time for the river to settle, so that it starts with a flood that is not there", ("1d",))
def _(m, rng):
    if not m.pl.one.warmup_hr:
        return None
    m.pl.one = replace(m.pl.one, warmup_hr=0.0)
    return {}


@fault("double_soon", "The computation interval doubles while the breach still opens", ("2d",), BREACHED)
def _(m, rng):
    if not m.pl.courant:
        return None
    m.pl.double_after = 5  # HEC-RAS's own number
    return {}


@fault("bank_leaks", "Cells that reach across a road bank, so that the flood runs through it", ("2d",))
def _(m, rng):
    if all(w.how == "open" for w in m.b.ways):
        return None
    m.rebuild = {"bank_faces": False}
    return {"banks": len(m.b.ways)}


@fault("road_table_low", "The table of a road under HEC-RAS's 1D model ends below the flood", ("1d",))
def _(m, rng):
    if not m.sc.nodes:
        return None
    over = float(rng.uniform(2.0, 12.0))
    for k in m.sc.nodes:
        k.most, k.high = 0.0, round(max(float(np.min(k.top_up[1])), k.up.low) + over, 1)
    return {"roads": len(m.sc.nodes), "over_ft": over}
