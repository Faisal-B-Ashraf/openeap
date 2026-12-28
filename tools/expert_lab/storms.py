"""The lab for HEC-HMS: the storm model of every dam, sound first and then with one mistake in it.

    python storms.py make [workers]     every dam's runs, computed by the fast copy below   -> <lab>/storms/<dam>.json
    python storms.py check <number> [<part> <parts>]     that many of them once more with HEC-HMS itself      -> <lab>/storms_checked.jsonl
    python storms.py table              one table of signs and labels                        -> <lab>/storms.npz
    python storms.py score              what the rules in openeap.expert.storm say about them
    python storms.py together [all]     the rules, the trained part and both, at the dams set aside (or at all of them)

HEC-HMS needs 5 seconds for a run that numpy does in 5 milliseconds, so the thousands of runs are made with a copy of its methods (curve number or initial and
constant loss, SCS or Clark unit hydrograph, Modified Puls routing), and HEC-HMS checks a sample of them.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
LAB = Path(os.environ.get("OPENEAP_LAB", "/home/user/lab"))
sys.path[:0] = [str(HERE)]
os.environ.setdefault("OPENEAP_HMS", str(LAB / "dl/hms413/x/HEC-HMS-4.13"))
WORLDS, OUT = LAB / "worlds7", LAB / "storms"
# Unaltered runs per dam and the design flood rule behind each: None is the dam's own (the PMF or half of it), a number the storm that comes once in so many years, which dams
# of a lower hazard class have to pass. The first run of each half is as OpenEAP suggests it.
RULES = (None, None, None, None, None, 100, 100, 100, 500, 1000)
VARIANTS = len(RULES)
ACFT = 3600.0 / 43560.0  # cfs over an hour in acre-feet


def seed(*x) -> int:
    return int(hashlib.sha256("/".join(map(str, x)).encode()).hexdigest()[:8], 16)


def log_between(rng, a: float, b: float) -> float:
    return float(math.exp(rng.uniform(math.log(a), math.log(b))))


def either(rng, *xs):
    return xs[int(rng.integers(len(xs)))]


# ------------------------------------------------------------------ HEC-HMS's methods in numpy


class TableEnd(ValueError):
    """The pool leaves the table. HEC-HMS 4.13 stops there with ERROR 41346 (above the last row) or 41348 (below the first), so nobody can miss it."""


def excess(s: dict, rain: np.ndarray, dt: float) -> np.ndarray:
    imp = float(s.get("impervious") or 0.0) / 100.0
    if s["loss"] == "none":
        return rain
    if s["loss"] == "scs":
        keep = 1000.0 / s["cn"] - 10.0
        ia = s["ia_ratio"] * keep
        p = np.cumsum(rain)
        left = np.maximum(p - ia, 0.0)
        q = np.diff(np.concatenate([[0.0], left**2 / np.maximum(left + keep, 1e-12)]))
    elif s["loss"] == "initial_constant":
        p = np.cumsum(rain)
        left = np.diff(np.concatenate([[0.0], np.maximum(p - s["initial"], 0.0)]))
        q = np.maximum(left - s["constant"] * dt, 0.0)
    else:
        raise ValueError(s["loss"])
    return q * (1.0 - imp) + rain * imp


def unit_hydrograph(s: dict, dt: float) -> np.ndarray:
    """cfs per inch of excess, one value per interval."""
    from openeap.hydrology import scs_unit_hydrograph

    area = float(s["area"])
    if s["transform"] == "scs":
        return scs_unit_hydrograph(area, s["lag_hr"], dt, s["prf"]).q_cfs_per_in
    full = area * 5280.0**2 / 12.0 / 3600.0 / dt  # an inch over the watershed within one interval
    if s["transform"] == "none":
        return np.array([full])
    tc, r = s["tc_hr"], s["r_hr"]  # Clark
    n = int(math.ceil((tc + 12.0 * r) / dt)) + 2
    x = np.minimum(np.arange(n + 1) * dt / tc, 1.0)
    part = np.where(x <= 0.5, 1.414 * x**1.5, 1.0 - 1.414 * (1.0 - x) ** 1.5)
    came = np.diff(part) * full
    a = dt / (r + 0.5 * dt)
    out, last = np.zeros(n), 0.0
    for i, q in enumerate(came):
        out[i] = a * q + (1.0 - a) * last
        last = out[i]
    return 0.5 * (out + np.concatenate([[0.0], out[:-1]]))


def runoff(s: dict, dt: float, n: int) -> np.ndarray:
    rain = np.zeros(n)
    r = np.asarray(s["rain"], float)[:n]
    rain[: len(r)] = r
    q = np.convolve(excess(s, rain, dt), unit_hydrograph(s, dt))[:n]
    return (np.concatenate([[0.0], q]) + float(s.get("baseflow") or 0.0)) * float(s.get("ratio") or 1.0)


def quick(plan: dict) -> dict[str, np.ndarray]:
    """The dam's part of the storm model: flow in, flow out, pool and storage at every interval."""
    dt = plan["dt_min"] / 60.0
    n = int(round(plan["duration_hr"] * 60 / plan["dt_min"]))
    q = runoff(plan["subbasins"][0], dt, n)
    R = plan["reservoir"]
    e, s, o = (np.asarray(R[k], float) for k in ("elev", "storage", "outflow"))
    to = dt * ACFT
    level = (2.0 * s / to + o).tolist()  # Modified Puls: 2S/dt + O
    S, O = s.tolist(), o.tolist()
    if not e[0] - 1e-6 <= R["start_elev"] <= e[-1]:
        raise TableEnd("at the start")
    at = float(np.interp(R["start_elev"], e, s))
    out = float(np.interp(at, s, o))
    kept, let = [at], [out]
    top = level[-1]
    flow = q.tolist()
    for i in range(1, n + 1):
        x = flow[i - 1] + flow[i] + 2.0 * at / to - out
        if x > top or x < level[0] - 1e-3:
            raise TableEnd(f"at hour {i * dt:.1f}")
        k = min(max(bisect.bisect_right(level, x) - 1, 0), len(level) - 2)
        w = max((x - level[k]) / (level[k + 1] - level[k]), 0.0)
        at, out = S[k] + w * (S[k + 1] - S[k]), O[k] + w * (O[k + 1] - O[k])
        kept.append(at)
        let.append(out)
    kept_, let_ = np.array(kept), np.array(let)
    return {"t": np.arange(n + 1) * dt, "inflow": q, "outflow": let_, "elev": np.interp(kept_, s, e), "storage": kept_}


# ------------------------------------------------------------------ one dam


@dataclass
class Dam:
    id: str
    plan: dict  # as OpenEAP suggests it
    known: dict  # openeap.expert.storm.known
    height: float
    crest: float
    bed: float
    spillway: float
    pool: float
    crest_ft: float
    soil: str
    rain: object = None  # NOAA Atlas 14's table for the place


def load(key: str) -> Dam:
    import lab

    from openeap.expert import storm
    from openeap.hec import hms_model, settings

    r = lab.stages(WORLDS / key)
    d = r.project.dam
    k, p = storm.known(r), hms_model.plan(r, settings.hms(r))
    sill, pool = min((o.crest_elev_ft for o in d.outlets), default=d.crest), float(d.normal_pool_elev_ft)
    if pool > sill + 0.5:
        raise ValueError(f"the lidar's water stands {pool - sill:.1f} ft above the spillway on record. OpenEAP asks which of the two is right before it makes a model")
    return Dam(key, p, k, d.crest - d.streambed_elev_ft, d.crest, d.streambed_elev_ft, sill, pool, d.crest_length_ft, max((k.get("soils") or {"C": 1}).items(), key=lambda t: t[1])[0], r.ddf())


def rate_of(soil: str) -> tuple[float, float]:
    """The loss rates HEC gives for a soil group, in/hr."""
    return {"A": (0.30, 0.45), "B": (0.15, 0.30), "C": (0.05, 0.15), "D": (0.01, 0.05)}[soil[0]]


def tables(p: dict, change: Callable[[np.ndarray, np.ndarray, np.ndarray], tuple]) -> None:
    """Change the reservoir's table. HEC-HMS refuses one whose columns do not rise, so rows that add nothing are left out, as anybody would after its message."""
    R = p["reservoir"]
    e, s, o = change(*(np.asarray(R[k], float) for k in ("elev", "storage", "outflow")))
    least, rows = 1e-3 + 1e-6 * float(np.max(s)), []
    for z, v, q in zip(e.tolist(), np.maximum(s, 0.0).tolist(), np.maximum(o, 0.0).tolist()):
        if rows and v < rows[-1][1] + least:
            if v <= rows[0][1]:  # still the empty bottom: the table begins at the last such row
                rows = [(z, v, q)]
            continue
        rows.append((z, v, max(q, rows[-1][2] + 1e-3 + 1e-6 * rows[-1][2]) if rows else q))
    R["elev"], R["storage"], R["outflow"] = ([round(x[i], n) for x in rows] for i, n in ((0, 3), (1, 4), (2, 3)))


def spill(e, crest: float, cl: float) -> np.ndarray:
    return cl * np.maximum(np.asarray(e, float) - crest, 0.0) ** 1.5


def burst(rain: np.ndarray, k: float) -> np.ndarray:
    """The same depth, its middle steeper (k > 1) or flatter: what another storm type does."""
    x = np.asarray(rain, float) ** k
    return x * rain.sum() / x.sum()


# ------------------------------------------------------------------ harmless differences


def weather(d: Dam, p: dict, rule: Optional[int], rng) -> tuple[Dam, dict]:
    """Another design flood rule or another storm, as the next state or the next engineer would have it: (the dam with what is known about it then, what was done).
    Without rng the storm that OpenEAP suggests for this rule."""
    from openeap.hydrology import balanced_storm, scs_storm

    s, dt = p["subbasins"][0], p["dt_min"] / 60.0
    if rng is None and rule is None:
        return d, {}
    day = d.rain.depth(rule, 24.0) if rule else float(np.sum(s["rain"]))
    ari = rule or max(d.rain.aris)
    kind = "own" if rng is None else either(rng, "own", "own", "own", "nrcs", "nrcs", "nrcs", "long", *(["short"] if rule else []))
    did = {"rule": rule, "storm": kind}
    hours, k = 24.0, dict(d.known)
    if kind == "nrcs":
        did["type"] = either(rng, "I", "IA", "II", "III")
        rain = scs_storm(day, dt, did["type"]).incr_in
    else:
        hours = did["hours"] = {"own": 24.0, "short": 0.0, "long": 0.0}[kind] or either(rng, *((6.0, 12.0) if kind == "short" else (48.0, 72.0)))
        at = did["peak_at"] = round(float(rng.uniform(0.25, 0.75)), 2) if rng is not None and rng.random() < 0.35 else 0.5
        rain = balanced_storm(d.rain, ari, dt, hours, at).incr_in * (day / d.rain.depth(ari, 24.0))
    k.update(need_in=day, need_hr=24.0)
    if kind == "short" or kind == "long" and rule and rng.random() < 0.5:  # the project says how long the storm lasts, and the table gives its depth
        k.update(need_in=float(np.sum(rain)), need_hr=hours)
    if rule:
        s["ratio"] = did["ratio"] = 1.5 if rng is not None and rule == 100 and rng.random() < 0.2 else 1.0
        k.update(need_ratio=s["ratio"], need=f"{rule}-year, 24-hour storm" if s["ratio"] == 1.0 else f"150% of the {rule}-year flood (24-hour storm)")
    s["rain"] = [round(float(x), 6) for x in rain]
    p["duration_hr"] = max(p["duration_hr"], float(math.ceil(hours + 6 * s["lag_hr"])))
    return replace(d, known=k), did


def vary(d: Dam, p: dict, rng) -> dict:
    """What two careful engineers would choose differently."""
    s, did = p["subbasins"][0], {}
    there = d.known.get("map_sqmi")
    if there and not 1 / 1.25 < there / s["area"] < 1.25 and rng.random() < 0.5:  # the inventory and the river network disagree: OpenEAP asks, and the engineer takes either
        s["area"], did["area_of"] = there, "map"
    a = did["area"] = round(log_between(rng, 0.9, 1.1), 3)
    s["area"] = round(s["area"] * a, 4)
    if rng.random() < 0.7:
        c = did["cn"] = round(float(rng.uniform(-6, 7)), 1)  # another reading of the land cover, or wetter ground before the storm
        s["cn"] = round(float(np.clip(s["cn"] + c, 40, 98)), 1)
        s["ia_ratio"] = did["ia"] = either(rng, 0.2, 0.2, 0.05)
    else:
        lo, hi = rate_of(d.soil)
        s.update(loss="initial_constant", initial=either(rng, 0.0, 0.5, 1.0), constant=round(float(rng.uniform(lo, hi)), 3), impervious=either(rng, 0.0, 0.0, round(float(rng.uniform(1, 15)), 0)))
        did["loss"] = [s["initial"], s["constant"], s["impervious"]]
    k = did["lag"] = round(log_between(rng, 0.65, 1.5), 3)  # lag equations differ by about this much
    s["lag_hr"] = round(s["lag_hr"] * k, 3)
    if rng.random() < 0.25:
        tc = s["lag_hr"] / 0.6
        s.update(transform="clark", tc_hr=round(tc, 3), r_hr=round(tc * float(rng.uniform(0.5, 2.0)), 3))
        did["clark"] = [s["tc_hr"], s["r_hr"]]
    else:
        s["prf"] = did["prf"] = either(rng, 484, 484, 484, 300, 400, 550)
    k = did["rain"] = round(float(rng.uniform(0.9, 1.1)), 3)
    x = did["burst"] = round(float(rng.uniform(0.8, 1.1)), 3)
    s["rain"] = [round(float(v), 6) for v in burst(np.asarray(s["rain"], float), x) * k]
    s["baseflow"] = did["base"] = round(float(d.known.get("mean_cfs") or s["area"]) * either(rng, 0.0, 0.5, 1.0, 3.0), 2)
    k, z = did["storage"], did["coef"] = round(log_between(rng, 0.9, 1.12), 3), round(log_between(rng, 0.85, 1.1), 3)
    flood = float(runoff(s, p["dt_min"] / 60.0, int(round(p["duration_hr"] * 60 / p["dt_min"]))).max())
    full = min(flood, float(np.interp(d.crest, p["reservoir"]["elev"], p["reservoir"]["outflow"])))
    low = did["low_outlet"] = round(float(rng.uniform(0.005, 0.05)), 3) if rng.random() < 0.3 else 0.0  # an open pipe near the bottom, as a share of the flood, or of what passes at the top of the dam where that is less
    first = did["table_from"] = round(float(rng.uniform(0.1, 0.9)), 2) if rng.random() < 0.3 else 0.0  # surveys often begin at the lowest pool, not at the streambed
    R = p["reservoir"]
    if rng.random() < 0.35:  # the pool of another season, or the spillway's crest. Not so far above it that the reservoir runs off before the flood comes
        start = d.spillway if d.spillway < d.crest and rng.random() < 0.4 and abs(d.spillway - d.pool) < 0.1 * d.height else d.pool + float(rng.uniform(-0.04, 0.03)) * d.height
        R["start_elev"] = did["start"] = round(min(start, max(float(np.interp(0.05 * flood, R["outflow"], R["elev"])), d.pool)), 2)

    def other(e, v, o):
        keep = e >= min(d.bed + first * (d.pool - d.bed), R["start_elev"] - 0.5) - 1e-6
        o = o * z + low * full * np.sqrt(np.clip((e - d.bed) / d.height, 0, None))
        return e[keep], (v * k)[keep], o[keep]
    tables(p, other)
    p["duration_hr"] = did["hours"] = max(p["duration_hr"], float(math.ceil(len(s["rain"]) * p["dt_min"] / 60 + 6 * s["lag_hr"]))) + either(rng, 0, 0, 12, 24)
    best = s["lag_hr"] / 6 * 60
    p_dt = max([m for m in (1, 2, 3, 5, 6, 10, 15) if m <= max(best, 1)] or [1])
    if rng.random() < 0.4:
        interval(p, p_dt)
        did["minutes"] = p_dt
    return did


def interval(p: dict, minutes: int) -> None:
    """The same storm at another time interval."""
    old = p["dt_min"]
    if minutes == old:
        return
    for s in p["subbasins"]:
        c = np.concatenate([[0.0], np.cumsum(s["rain"])])
        t = np.arange(len(c)) * old
        n = int(math.ceil(t[-1] / minutes))
        s["rain"] = [round(float(x), 6) for x in np.diff(np.interp(np.arange(n + 1) * minutes, t, c))]
    p["dt_min"] = minutes


# ------------------------------------------------------------------ mistakes

FAULTS: dict[str, tuple[str, Callable]] = {}


def fault(id_: str, says: str):
    def add(f):
        FAULTS[id_] = (says, f)
        return f
    return add


# rain

@fault("rain_small", "A 100-year storm where the dam's hazard asks for a much larger one")
def _(d, p, rng):
    s, r = p["subbasins"][0], d.known.get("rain_100yr_in")
    k = r / sum(s["rain"]) if r else 1.0
    if k * 1.0 > 0.6 * float(s["ratio"]):
        return None
    s["rain"], s["ratio"] = [x * k for x in s["rain"]], 1.0
    return {"times": k}


@fault("rain_units", "The storm's depth in the wrong unit")
def _(d, p, rng):
    k = either(rng, 1 / 25.4, 1 / 2.54, 2.54, 25.4)
    p["subbasins"][0]["rain"] = [x * k for x in p["subbasins"][0]["rain"]]
    return {"times": k}


@fault("rain_flat", "The storm without its burst: the day's rain spread evenly")
def _(d, p, rng):
    r = p["subbasins"][0]["rain"]
    h = either(rng, 3, 6, 24)  # the longest interval the rain was given at
    n = max(int(round(h * 60 / p["dt_min"])), 1)
    p["subbasins"][0]["rain"] = np.repeat([np.mean(r[i:i + n]) for i in range(0, len(r), n)], n)[: len(r)].tolist()
    return {"hours": h}


@fault("rain_cut", "The rain gage's record stops before the storm is over")
def _(d, p, rng):
    r = np.array(p["subbasins"][0]["rain"], float)
    c = np.cumsum(r) / r.sum()
    k = float(rng.uniform(0.25, 0.65))
    r[int(np.searchsorted(c, k)):] = 0.0
    p["subbasins"][0]["rain"] = r.tolist()
    return {"share": k}


# losses

@fault("loss_low", "A curve number or loss rate far too low for the flood: almost no losses")
def _(d, p, rng):
    s = p["subbasins"][0]
    if s["loss"] == "scs":
        if s["cn"] > 84:
            return None
        s["cn"], was = round(float(rng.uniform(max(s["cn"] + 12, 88), 100)), 1), s["cn"]
        return {"cn": s["cn"], "was": was}
    s["initial"], s["constant"] = 0.0, 0.0
    return {"constant": 0.0} if rate_of(d.soil)[0] > 0.04 else None


@fault("loss_high", "A curve number far too low, or a loss rate far too high, for the land")
def _(d, p, rng):
    s = p["subbasins"][0]
    if s["loss"] == "scs":
        k = float(rng.uniform(14, 30))
        s["cn"] = round(max(s["cn"] - k, 25.0), 1)
        return {"less": k}
    k = either(rng, 5.0, 10.0, 25.4)
    s["constant"] = round(s["constant"] * k, 3)
    return {"times": k}


@fault("loss_none", "No loss method")
def _(d, p, rng):
    p["subbasins"][0]["loss"] = "none"
    return {}


@fault("abstraction", "The initial loss in millimeters, or as a depth where a ratio is asked for")
def _(d, p, rng):
    s = p["subbasins"][0]
    if s["loss"] == "scs":
        s["ia_ratio"] = k = float(either(rng, 1.0, 2.0, 5.08))
        return {"ratio": k}
    s["initial"] = k = round(max(s["initial"], 0.3) * 25.4, 1)
    return {"initial": k}


@fault("impervious", "The impervious share the wrong way round")
def _(d, p, rng):
    k = p["subbasins"][0]["impervious"] = round(100.0 - float(rng.uniform(1, 25)), 0)
    return {"pct": k}


# the unit hydrograph

@fault("lag_minutes", "The lag in minutes and hours mixed up")
def _(d, p, rng):
    s, k = p["subbasins"][0], either(rng, 1 / 60, 60.0)
    lag(s, k)
    return {"times": k}


@fault("lag_short", "A lag far too short for the watershed")
def _(d, p, rng):
    k = log_between(rng, 0.15, 0.42)
    lag(p["subbasins"][0], k)
    return {"times": k}


@fault("lag_long", "A lag far too long for the watershed")
def _(d, p, rng):
    k = log_between(rng, 2.4, 7.0)
    lag(p["subbasins"][0], k)
    return {"times": k}


def lag(s: dict, k: float) -> None:
    for x in ("lag_hr", "tc_hr", "r_hr"):
        if s.get(x):
            s[x] = s[x] * k


@fault("prf_odd", "A peak rate factor that does not fit the land")
def _(d, p, rng):
    s = p["subbasins"][0]
    if s["transform"] != "scs" or float(d.known.get("slope_pct") or 0.0) < 3:  # HEC: about 600 for steep land, down to 100 for flat, swampy land
        return None
    s["prf"] = either(rng, 100, 150, 200)
    return {"prf": s["prf"]}


@fault("no_transform", "No unit hydrograph method: every drop is at the dam at once")
def _(d, p, rng):
    p["subbasins"][0]["transform"] = "none"
    return {}


# the watershed

@fault("area_units", "The drainage area in the wrong unit")
def _(d, p, rng):
    k = either(rng, 2.59, 1 / 2.59, 640.0, 1 / 640.0)
    p["subbasins"][0]["area"] *= k
    return {"times": k}


@fault("area_low", "A drainage area far too small: the outline of another stream, or a part of the watershed left out")
def _(d, p, rng):
    k = log_between(rng, 0.2, 0.55)
    p["subbasins"][0]["area"] *= k
    return {"times": k}


@fault("area_high", "A drainage area far too large: the outline of the next stream below, or a watershed counted twice")
def _(d, p, rng):
    k = log_between(rng, 1.8, 5.0)
    p["subbasins"][0]["area"] *= k
    return {"times": k}


@fault("base_flow", "Base flow as large as a flood")
def _(d, p, rng):
    s = p["subbasins"][0]
    top = float(quick(p)["inflow"].max()) / float(s["ratio"] or 1.0)
    k = log_between(rng, 0.12, 1.0)
    s["baseflow"] = round(k * top, 1)
    return {"share": k}


@fault("ratio_off", "The flow ratio left out, or used twice")
def _(d, p, rng):
    s = p["subbasins"][0]
    k = float(s["ratio"])
    s["ratio"] = 1.0 if k < 0.9 and rng.random() < 0.6 else k * k if k < 0.9 else 0.5
    return {"was": k, "ratio": s["ratio"]}


# time

@fault("step_long", "A time interval far too long for the watershed")
def _(d, p, rng):
    m = next((m for m in (10, 15, 20, 30, 60) if m / 60 > 0.45 * p["subbasins"][0]["lag_hr"]), None)
    if m is None or m <= p["dt_min"]:
        return None
    m = max(m, either(rng, 15, 30, 60))
    interval(p, m)
    p["duration_hr"] = float(math.ceil(p["duration_hr"]))
    return {"minutes": m}


@fault("run_short", "The run ends before the flood is over")
def _(d, p, rng):
    r = quick(p)
    k = float(rng.uniform(0.4, 1.25))
    p["duration_hr"] = max(round(k * float(r["t"][int(r["inflow"].argmax())])), 2)
    return {"of_the_peak_time": k}


# the reservoir

@fault("pool_low", "The reservoir starts far below normal pool")
def _(d, p, rng):
    R = p["reservoir"]
    k = either(rng, 0.0, float(rng.uniform(0.05, 0.6)))
    R["start_elev"] = round(float(np.interp(k * np.interp(R["start_elev"], R["elev"], R["storage"]), R["storage"], R["elev"])), 2)
    return {"share": k}


@fault("pool_high", "The reservoir starts far above normal pool")
def _(d, p, rng):
    up = float(rng.uniform(0.7, 1.05)) * (d.crest - d.pool)
    if up < 2:
        return None
    p["reservoir"]["start_elev"] = round(d.pool + up, 2)
    return {"up_ft": up}


@fault("storage_units", "The storage table in the wrong unit")
def _(d, p, rng):
    k = either(rng, 1 / 43.56, 0.3259, 0.5042, 1.9835, 3.0689, 0.1, 10.0)
    tables(p, lambda e, v, o: (e, v * k, o))
    return {"times": k}


@fault("storage_datum", "The storage table on another datum than the dam")
def _(d, p, rng):
    up = either(rng, -1, 1) * float(rng.uniform(0.12, 0.45)) * d.height
    tables(p, lambda e, v, o: (e, np.interp(e - up, e, v, right=v[-1] + max(-up, 0) * (v[-1] - v[-2]) / (e[-1] - e[-2])), o))
    return {"up_ft": up}


@fault("outflow_units", "The outflow in cubic meters per second where cubic feet are asked for")
def _(d, p, rng):
    tables(p, lambda e, v, o: (e, v, o / 35.3147))
    return {}


@fault("spillway_missing", "The outflow table without the spillway: water leaves only over the top of the dam")
def _(d, p, rng):
    if d.crest - d.spillway < 2:
        return None
    tables(p, lambda e, v, o: (e, v, np.where(e <= d.crest, 0.0, o - np.interp(d.crest, e, o))))
    return {}


@fault("spillway_low", "The spillway crest at the wrong level")
def _(d, p, rng):
    up = either(rng, -1, 1) * float(rng.uniform(0.35, 0.9)) * (d.crest - d.spillway)
    if abs(up) < 1.5:
        return None

    def f(e, v, o):
        over = 2.6 * d.crest_ft
        own = np.maximum(o - spill(e, d.crest, over), 0.0)
        return e, v, np.interp(e - up, e, own, left=0.0) + spill(e, d.crest, over)
    tables(p, f)
    return {"up_ft": up}


@fault("spillway_size", "A spillway many times too wide or too narrow")
def _(d, p, rng):
    k = either(rng, log_between(rng, 3.5, 12.0), log_between(rng, 1 / 12.0, 1 / 3.5))
    over = 2.6 * d.crest_ft
    tables(p, lambda e, v, o: (e, v, np.maximum(o - spill(e, d.crest, over), 0.0) * k + spill(e, d.crest, over)))
    return {"times": k}


@fault("crest_off", "The top of the dam at the wrong level")
def _(d, p, rng):
    up = either(rng, -0.6 * (d.crest - d.spillway), float(rng.uniform(0.12, 0.3)) * d.height)
    if abs(up) < 1.5:
        return None
    over = 2.6 * d.crest_ft
    tables(p, lambda e, v, o: (e, v, np.maximum(o - spill(e, d.crest, over), 0.0) + spill(e, d.crest + up, over)))
    return {"up_ft": up}


# ------------------------------------------------------------------ the runs


def results(plan: dict) -> Optional[dict]:
    try:
        return quick(plan)
    except TableEnd:
        return None


def effect(a: dict, b: dict, height: float) -> float:
    """The largest change of what goes on into the breach and HEC-RAS: the peak in, the peak out, the highest pool. 1 = doubled or halved, or the pool off by a quarter of the dam's height."""
    out = [abs(math.log2(max(float(a[k].max()), 1.0) / max(float(b[k].max()), 1.0))) for k in ("inflow", "outflow")]
    return float(max(*out, 4.0 * abs(float(a["elev"].max()) - float(b["elev"].max())) / height))


def make(key: str) -> str:
    from openeap.expert import storm

    f = OUT / f"{key}.json"
    if f.exists():
        return f"{key} is there"
    try:
        d = load(key)
    except Exception as e:  # noqa: BLE001 - the next dam still runs
        return f"{key} FAILED: {type(e).__name__}: {e}"
    rows, twins = [{"known": d.known}], {}

    def add(case, fault_, did, varied, p, r, twin, at):
        rows.append({"dam": key, "case": case, "variant": int(case.split(".")[0]), "fault": fault_, "did": did, "varied": varied, "loud": r is None, "plan": slim(p),
                     "knows": {k: x for k, x in at.known.items() if x != d.known.get(k)},
                     "signs": storm.signs(p, r["t"], r["inflow"], r["outflow"], r["elev"], r["storage"], d.pool, at.known) if r else {},
                     "peaks": [round(float(r[k].max()), 3) for k in ("inflow", "outflow", "elev")] if r else None, "effect": effect(r, twin, d.height) if r and twin else None})

    halves = [[i for i, x in enumerate(RULES) if (x is None) == own] for own in (True, False)]
    for i, rule in enumerate(RULES):
        plain = i in (halves[0][0], halves[1][0])
        rng = np.random.default_rng(seed(key, "storm", i))
        p = deepcopy(d.plan)
        at, did = weather(d, p, rule, None if plain else rng)
        if not plain:
            did.update(vary(at, p, rng))
        r = results(p)
        twins[i] = (p, r, did, at)
        add(f"{i}", "", {}, did, p, r, None, at)
    for name, (_, change) in FAULTS.items():
        for half, those in enumerate(halves):  # every mistake once under each kind of rule
            rng = np.random.default_rng(seed(key, "storm", name, half))
            for i in rng.permutation(those):
                p, twin, varied, at = twins[int(i)]
                if twin is None:
                    continue
                p = deepcopy(p)
                did = change(at, p, rng)
                if did is not None:
                    add(f"{int(i)}.{name}", name, did, varied, p, results(p), twin, at)
                    break
    f.write_text(json.dumps(rows))
    return f"{key}: {len(rows) - 1} runs, {sum(r['loud'] for r in rows[1:])} that HEC-HMS would refuse"


def slim(p: dict) -> dict:
    """What it takes to run it again: the dam's own watershed and the reservoir."""
    q = {k: v for k, v in p.items() if k != "subbasins"}
    s = dict(p["subbasins"][0])
    s["rain"] = [round(float(x), 6) for x in s["rain"]]
    return {**q, "subbasins": [s]}


def dams() -> list[str]:
    return sorted(q.name for q in WORLDS.iterdir() if (q / "project.yaml").exists())


def every() -> list[dict]:
    """All runs, each with what is known about its dam."""
    out = []
    for f in sorted(OUT.glob("*.json")):
        first, *rows = json.loads(f.read_text())
        out += [{**r, "known": {**first["known"], **r.get("knows", {})}} for r in rows]
    return out


def with_hms(r: dict, folder: Path, prog, known: dict) -> dict:
    """One of the runs with HEC-HMS itself."""
    import re
    import subprocess

    from openeap.hec import hms_model

    p = r["plan"]
    s = p["subbasins"][0]
    was = {k: s[k] for k in ("loss", "transform")}
    if s["loss"] == "none":
        s.update(loss="scs")
    if s["transform"] == "none":
        s.update(transform="scs")
    hms_model.write_project(p, folder, "4.13")
    f = folder / "Design_flood.basin"
    text = f.read_text()
    if was["loss"] == "none":
        text = re.sub(r"     LossRate: SCS\n     Percent.*\n     Curve.*\n     Initial Abs.*\n|     LossRate: Initial\+Constant\n(?:     .*\n){3}", "     LossRate: None\n", text)
    if was["transform"] == "none":
        text = re.sub(r"     Transform: SCS\n     Lag: .*\n     Unitgraph.*\n", "     Transform: None\n", text)
    f.write_text(text)
    cmd, env = hms_model.command(prog, (folder / "openeap_script.py").resolve())
    env.pop("LD_LIBRARY_PATH", None)
    q = subprocess.run(cmd, env=env, cwd=folder, capture_output=True, text=True, errors="replace", timeout=180)
    said = [x for x in (q.stdout + q.stderr).splitlines() if x.startswith("ERROR")]
    if (folder / "results.json").exists():
        from openeap.expert import storm

        q = hms_model.load(folder)
        s.update(was)
        return {"ok": True, "peaks": [round(float(x.max()), 3) for x in (q.inflow, q.outflow, q.elev)], "signs": storm.signs(p, q.t_hr, q.inflow, q.outflow, q.elev, q.storage_acft, known=known)}
    return {"ok": False, "says": said[:2]}


def check(n: int, part: int = 0, parts: int = 1) -> None:
    import shutil

    from openeap.hec.programs import find_hms

    to = LAB / "storms_checked.jsonl"
    seen = {tuple(json.loads(x)[k] for k in ("dam", "case")) for x in to.read_text().splitlines()} if to.exists() else set()
    R = [r for r in every() if (r["dam"], r["case"]) not in seen]
    R.sort(key=lambda r: seed("check", r["dam"], r["case"]))
    prog, work = find_hms(), LAB / f"storms_work{part}"
    for r in R[part:n:parts]:
        shutil.rmtree(work, ignore_errors=True)
        try:
            got = with_hms(r, work, prog, r["known"])
        except Exception as e:  # noqa: BLE001
            got = {"ok": False, "says": [f"{type(e).__name__}: {e}"]}
        with to.open("a") as h:
            h.write(json.dumps({"dam": r["dam"], "case": r["case"], "fault": r["fault"], "loud": r["loud"], "effect": r["effect"], "peaks": r["peaks"], "hms": got}) + "\n")


def table() -> None:
    R = [r for r in every() if not r["loud"]]
    names = sorted({k for r in R for k in r["signs"]})
    X = np.array([[r["signs"].get(k, np.nan) for k in names] for r in R], "float32")
    np.savez_compressed(LAB / "storms.npz", names=np.array(names), X=X, rows=np.array(json.dumps([{k: v for k, v in r.items() if k not in ("signs", "plan", "known")} for r in R])))
    print(len(R), "runs,", len(names), "signs;", sum(1 for r in R if not r["fault"]), "sound")


SMALL = 0.08  # an effect below this is none


def score() -> None:
    from openeap.expert import storm

    R = every()
    good, bad = [r for r in R if not r["fault"]], [r for r in R if r["fault"]]
    said = {id(r): [(f.id, f.severity) for f in storm.examine(r["signs"], known=r["known"])] if not r["loud"] else [] for r in R}
    print(f"{len(good)} unaltered runs, {sum(1 for r in good if not r['loud'] and not any(s != 'note' for _, s in said[id(r)]))} without a question, {sum(r['loud'] for r in good)} that HEC-HMS would refuse")
    count: dict[str, int] = {}
    for r in good:
        for i, s in said[id(r)]:
            count[f"{i} {s}"] = count.get(f"{i} {s}", 0) + 1
    print("  " + ", ".join(f"{k} {v}" for k, v in sorted(count.items(), key=lambda t: -t[1])))
    print("mistake, runs, refused by HEC-HMS, without effect; of the others: asked about, not noticed; median effect; what the rules say")
    for f in FAULTS:
        q = [r for r in bad if r["fault"] == f]
        loud, none = [r for r in q if r["loud"]], [r for r in q if not r["loud"] and r["effect"] < SMALL]
        rest = [r for r in q if not r["loud"] and r["effect"] >= SMALL]
        seen = [r for r in rest if any(s != "note" for _, s in said[id(r)])]
        c: dict[str, int] = {}
        for r in seen:
            for i, _ in said[id(r)]:
                c[i] = c.get(i, 0) + 1
        print(f"  {f:17s} {len(q):4d} {len(loud):4d} {len(none):4d}  {len(seen):4d} {len(rest) - len(seen):4d}  {np.median([r['effect'] for r in rest]) if rest else 0:5.2f}  " + ", ".join(f"{k} {v}" for k, v in sorted(c.items(), key=lambda t: -t[1])[:5]))


def together(which: str = "set_aside") -> None:
    """The rules, the trained part and both as in OpenEAP, at the dams that were set aside before the training or at all of this lab. Runs that HEC-HMS refuses and mistakes without effect do not count."""
    from openeap.expert import storm, trained
    from train import HMS

    m = trained.model("hms")
    R = [r for r in every() if not r["loud"] and (not r["fault"] or r["effect"] >= SMALL) and (which == "all" or r["dam"] in m.about["set_aside"])]
    asks = lambda found: any(f.severity != "note" for f in found)  # noqa: E731
    count = {k: [0, 0, 0] for k in ("sound", "wrong")}
    named = first = 0
    missed: dict[str, int] = {}
    for r in R:
        x = np.array([r["signs"].get(n, np.nan) for n in m.names], "float32")
        found = storm.examine(r["signs"], known=r["known"])
        both = trained.join("hms", r["signs"], list(found))
        row = count["wrong" if r["fault"] else "sound"]
        row[0] += asks(found)
        row[1] += bool(m.score(x) > m.about["limits"][0])
        row[2] += asks(both)
        if r["fault"]:
            page = HMS.get(r["fault"], r["fault"])
            named += asks(found) and page in {f.id for f in found}
            first += m.score(x) > m.about["limits"][0] and m.pages[int(np.argmax(m.which(x)))] == page
            if not asks(both):
                missed[r["fault"]] = missed.get(r["fault"], 0) + 1
    n = {"sound": sum(not r["fault"] for r in R), "wrong": sum(bool(r["fault"]) for r in R)}
    print(f"{len({r['dam'] for r in R})} dams, {n['sound']} unaltered runs, {n['wrong']} with a mistake that changes the flood")
    for k, (a, b, c) in count.items():
        print(f"  asked about of the {k} ones: the checks {a / n[k]:.2%}, the trained part {b / n[k]:.2%}, both {c / n[k]:.2%}")
    print(f"  right cause: the checks {named / max(count['wrong'][0], 1):.1%}, the trained part as its first guess {first / max(count['wrong'][1], 1):.1%}; missed by both: {missed}")


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "make":
        OUT.mkdir(exist_ok=True)
        t0 = time.time()
        with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 1) as ex:
            for i, m in enumerate(ex.map(make, dams())):
                if "FAILED" in m or i % 40 == 0:
                    print(f"{time.time() - t0:.0f} s", m, flush=True)
    elif what == "check":
        check(*map(int, sys.argv[2:]))
    elif what == "together":
        together(*sys.argv[2:])
    else:
        {"table": table, "score": score}[what]()
