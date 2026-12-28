"""A finished HEC-HMS run, looked over for the mistakes that HEC-HMS does not report. It computes whatever it is given: a storm that is over after the run
ends, a watershed that loses no water, a reservoir that starts half empty.

    signs(plan, results)     the run in a few numbers without units, the same for a watershed of half a square mile and of a hundred
    look(run)                what is wrong with them, and what the user's own changes do to the flood
"""

from __future__ import annotations

import json
import math
from typing import Any, Iterator, Optional

import numpy as np

from ..plain import figures
from ..research.reservoir import said_by
from . import trained
from .finding import ORDER, Finding

NAN = math.nan
SQFT = 5280.0**2
ACFT = 3600.0 / 43560.0  # cfs over an hour in acre-feet
MANY_STEPS = 150.0  # more time steps on the rise say nothing more: a large river rises for days, and the trained part learned from watersheds of up to 130 square miles


def creager(cfs: float, sqmi: float) -> float:
    """Creager's C of a peak flow: near 100 for the largest floods ever measured in the United States, whatever the size of the watershed."""
    return cfs / (46.0 * sqmi ** (0.894 * sqmi**-0.048)) if cfs > 0 and sqmi > 0 else NAN


def log2(a: float, b: float) -> float:
    """How many times a is doubled (+1) or halved (-1) against b."""
    return math.log2(a / b) if a == a and b == b and a > 0 and b > 0 else NAN


def usual_lag(sqmi: float) -> float:
    """The lag, in hours, of a middling watershed of this size: the NRCS equation at 288 dams in 27 states. Nine in ten lie between half and 2.4 times of it."""
    return 0.74 * sqmi**0.507


def signs(plan: dict, t: np.ndarray, inflow: np.ndarray, outflow: np.ndarray, elev: np.ndarray, storage: np.ndarray, normal_pool: float = NAN, known: Optional[dict] = None) -> dict[str, float]:
    """plan: what hms_model.plan gives. The first watershed is the one above the dam. known: what `known` gives, or nothing for a model from elsewhere."""
    s, r, k = plan["subbasins"][0], plan["reservoir"], known or {}
    o: dict[str, float] = {}
    area, ratio, dt = float(s["area"]), float(s.get("ratio") or 1.0), float(plan["dt_min"]) / 60.0
    fall = np.asarray(s["rain"], float)[: len(t) - 1]
    top, rain = float(inflow.max()), float(fall.sum())
    base = float(s.get("baseflow") or 0.0)
    inch = area * SQFT / 12.0  # cubic feet in an inch over the watershed
    hours = float(np.sum((inflow[1:] + inflow[:-1]) / 2 * np.diff(t)))
    runoff = max(hours * 3600.0 / inch - base * ratio * (t[-1] - t[0]) * 3600.0 / inch, 0.0) / ratio
    lag = _lag(s)
    rise = dt / 2 + lag  # of the unit hydrograph
    o["rain_in"], o["runoff_in"], o["peak_cfs"], o["area_sqmi"], o["lag_hr"] = rain, runoff, top, area, lag
    o["runoff_share"] = runoff / rain if rain > 0 else NAN
    o["points_on_rise"] = min(rise / dt, MANY_STEPS)
    o["base_share"] = base * ratio / top if top > 0 else NAN
    o["base_per_sqmi"] = base / area
    o["end_vs_peak"] = float(inflow[-1]) / top if top > 0 else NAN
    o["peak_place"] = (float(t[int(inflow.argmax())]) - float(t[0])) / max(float(t[-1] - t[0]), 1e-9)
    o["out_place"] = (float(t[int(outflow.argmax())]) - float(t[0])) / max(float(t[-1] - t[0]), 1e-9)
    o["still_rising"] = float(elev[-1] - np.interp(t[-1] - 0.05 * (t[-1] - t[0]), t, elev)) / max(float(elev.max() - elev.min()), 0.05)  # the pool, in the last 20th of the run
    o["creager"] = creager(top, area)
    o["lag_vs_area"] = log2(lag, usual_lag(area))
    # the storm: how much of its heaviest day falls in one hour and in six, and how the watershed's peak fits its volume (484 for a short burst, less for a long storm)
    c = np.concatenate([[0.0], np.cumsum(fall)])

    def most(hours: float) -> float:
        n = min(max(int(round(hours / dt)), 1), len(fall))
        return float((c[n:] - c[:-n]).max()) if n else 0.0
    o["rain_day_in"] = most(24)
    for h in (1, 6):
        o[f"burst_{h}h"] = most(h) / o["rain_day_in"] if rain > 0 else NAN
    o["rain_last"] = float(fall[np.flatnonzero(fall > 0)[-1]] / fall.max()) if rain > 0 else NAN  # its last interval against its heaviest
    o["dry_hours_in_lags"] = float(t[-1] - t[0] - dt * (np.flatnonzero(fall > 0)[-1] + 1)) / lag if rain > 0 and lag > 0 else NAN  # after the last rain
    o["peak_factor"] = (top / ratio - base) * rise / (area * runoff) if runoff > 0 else NAN
    # the reservoir
    o["out_vs_in"] = float(outflow.max()) / top if top > 0 else NAN
    e, v, q = (np.asarray(r[x], float) for x in ("elev", "storage", "outflow"))
    o["pool_to_top_of_table"] = float(e[-1] - elev.max())
    o["rise_ft"] = float(elev.max() - elev[0])
    pool = float(k["pool_ft"]) if k.get("pool_ft") is not None else normal_pool
    full = float(np.interp(pool, e, v)) if pool == pool else NAN
    o["start_share"] = float(storage[0]) / full if full and full > 0 else NAN
    o["start_below_normal_ft"] = float(pool - elev[0])
    o["start_in_cfs"], o["start_out_cfs"] = float(inflow[0]), float(outflow[0])
    o["start_spill"] = max(float(outflow[0] - inflow[0]), 0.0) / top if top > 0 else NAN
    kept = float(storage[-1] - storage[0])
    out = float(np.sum((outflow[1:] + outflow[:-1]) / 2 * np.diff(t)))
    o["water_lost"] = (hours - out) * ACFT - kept
    o["water_lost"] /= max(hours * ACFT, 1e-9)
    o.update(_against(k, s, o, e, v, q, elev))
    o["rain_vs_100yr"] = log2(o["rain_day_in"], float(k["rain_100yr_in"])) if k.get("rain_100yr_in") else NAN
    o["rain_vs_need"] = log2(most(float(k.get("need_hr") or 24)), float(k["need_in"])) if k.get("need_in") else NAN
    return {k: float(v) for k, v in o.items()}


def _lag(s: dict) -> float:
    if s.get("transform") == "none":
        return 0.0
    return float(s.get("lag_hr") or 0.6 * float(s.get("tc_hr") or NAN) or s.get("tp_hr") or NAN) if s.get("transform") != "clark" else 0.6 * float(s["tc_hr"])


def _weirs(k: dict) -> list[tuple[float, float]]:
    """The dam's spillways: (crest, coefficient times length), the lowest first."""
    low, cl = (float(k[x]) if k.get(x) is not None else NAN for x in ("spillway_ft", "spillway_cl"))
    return [(low + up, float(c)) for up, c in k.get("spillways") or [(0.0, cl)]]


def _lets_out(weirs: list[tuple[float, float]], z: float) -> float:
    """What they let out together with the water at a level."""
    return sum(cl * max(z - crest, 0.0) ** 1.5 for crest, cl in weirs)


def _begins(weirs: list[tuple[float, float]], top: float) -> float:
    """The crest of the one weir that would begin to flow as all of these do together: in an outflow table a small spillway at the lake's level hardly shows below a wide one that stands higher."""
    low = weirs[0][0]
    if len(weirs) < 2 or not top > low:
        return low
    z = np.linspace(low, top, 500)
    q = np.array([_lets_out(weirs, x) for x in z])
    at, rise = float(np.interp(max(SHOWS * q[-1], 1.0), q, z)), SHOWS ** (2 / 3)
    return (at - rise * top) / (1 - rise)


SHOWS = 0.02  # of what leaves with the water at the top of the dam: from there on the outflow table counts as letting water out


def _against(k: dict, s: dict, o: dict, e: np.ndarray, v: np.ndarray, q: np.ndarray, elev: np.ndarray) -> dict[str, float]:
    """The model against what is known about the place from elsewhere. Each is NaN where nothing is known."""
    f = lambda x: float(k[x]) if k.get(x) is not None else NAN  # noqa: E731
    out: dict[str, float] = {}
    out["area_vs_map"], out["area_vs_record"] = log2(o["area_sqmi"], f("map_sqmi")), log2(o["area_sqmi"], f("sqmi"))
    out["lag_vs_known"] = log2(o["lag_hr"], f("lag_hr"))
    out["base_vs_mean"] = log2(float(s.get("baseflow") or 0.0), f("mean_cfs"))
    out["ratio_vs_need"] = log2(float(s.get("ratio") or 1.0), f("need_ratio"))
    out["prf"], out["land_slope"], out["impervious"] = float(s["prf"]) if s.get("transform") == "scs" and s.get("prf") else NAN, f("slope_pct"), float(s.get("impervious") or 0.0)
    if s.get("loss") == "scs":
        out["cn_vs_known"], out["ia_in"] = float(s["cn"]) - f("cn"), float(s["ia_ratio"]) * (1000.0 / float(s["cn"]) - 10.0)
    elif s.get("loss") == "initial_constant":
        out["ia_in"], out["rate_vs_soil"] = float(s["initial"]), log2(max(float(s["constant"]), 1e-3), _rate(k.get("soils")))
    if k.get("cn") and o["rain_in"] > 0:  # the runoff that this rain gives from this land, whatever loss method the model has
        keep = 1000.0 / float(k["cn"]) - 10.0
        want = max(o["rain_in"] - 0.2 * keep, 0.0) ** 2 / (o["rain_in"] + 0.8 * keep)
        out["runoff_vs_known"] = o["runoff_share"] - want / o["rain_in"]
        out["loss_vs_known"] = log2(max(o["rain_in"] - o["runoff_in"], 0.05), max(o["rain_in"] - want, 0.05))
    crest, bed, pool, spill, H = f("crest_ft"), f("bed_ft"), f("pool_ft"), f("spillway_ft"), f("crest_ft") - f("bed_ft")
    if H > 0:
        out["pool_over_crest"], out["rise_vs_height"] = float(elev.max() - crest) / H, o["rise_ft"] / H
        out["start_vs_pool"] = float(elev[0] - pool) / H
        out["table_bottom"], out["table_top"] = float(e[0] - bed) / H, float(e[-1] - crest) / H
        # storage: the table against the volumes on record, as a ratio at the same level and as a shift of the level for the same volume
        for at, z, want in (("pool", pool, f("normal_acft")), ("crest", crest, f("max_acft"))):
            if at == "crest" and want <= 1.02 * f("normal_acft") and crest - pool > 0.05 * H:
                continue  # one volume on record for two levels: it can't be the one at the top of the dam
            if z == z and want > 0:
                out[f"storage_at_{at}"] = log2(max(float(np.interp(z, e, v)), 1e-3), want)
                out[f"level_at_{at}"] = float(np.interp(want, v, e) - z) / H if v[0] <= want <= v[-1] else NAN
        a, b = np.interp([pool - 0.5, pool + 0.5], e, v) if pool == pool else (NAN, NAN)
        out["acres_at_pool"] = log2(float(b - a), f("acres")) if b > a else NAN
        # outflow: where it begins, how much passes with the water at the top of the dam, and how much more goes over it
        full = float(np.interp(crest, e, q))
        above = float(np.interp(crest + 0.08 * H, e, q)) if e[-1] >= crest + 0.08 * H else NAN
        i = int(np.argmax(q > max(SHOWS * full, 1.0))) if (q > max(SHOWS * full, 1.0)).any() else len(q) - 1
        weirs = _weirs(k)
        from_ = _begins(weirs, crest)
        out["outflow_begins"] = float(e[i] - from_) / H
        own = lambda z: _lets_out(weirs, z)  # noqa: E731
        out["outflow_halfway"] = log2(max(float(np.interp(from_ + 0.5 * (crest - from_), e, q)), 0.1), max(own(from_ + 0.5 * (crest - from_)), 0.1)) if crest - from_ > 0.5 else NAN
        out["outflow_at_crest"] = log2(max(full, 0.1), max(own(crest), 0.1)) if crest - from_ > 0.5 else NAN
        out["outflow_over_crest"] = log2(max(above, 0.1), own(crest + 0.08 * H) + 2.6 * f("crest_length_ft") * (0.08 * H) ** 1.5)
        out["capacity_vs_record"] = log2(max(full, 0.1), f("max_discharge_cfs"))
        # the level from which the table lets water run over the dam: what is left beside the spillway's flow, read back through the weir equation
        side = own(crest) and 2.0 ** out["outflow_halfway"] if out["outflow_halfway"] == out["outflow_halfway"] else 0.0
        more = np.array([y - side * (own(z) if spill == spill else 0.0) for z, y in zip(e, q)])
        long = 2.6 * f("crest_length_ft")
        seen = more > long * (0.03 * H) ** 1.5
        out["top_in_table"] = (float(np.median(e[seen] - (more[seen] / long) ** (2 / 3))) - crest) / H if seen.any() else NAN
    return out


BESIDE = {"A": 0.075, "B": 0.075, "C": 0.05, "D": 0.025}  # HEC gives a range of loss rates for each soil group: this much to both sides of its middle


def _rate(soils: Optional[dict], of: Optional[dict] = None) -> float:
    """The constant loss rate HEC gives for these soils, in/hr: the middle of its range."""
    from ..hec.settings import CONSTANT_RATE

    rows = {k: float(v) for k, v in (soils or {}).items() if k in CONSTANT_RATE}
    return sum((of or CONSTANT_RATE)[k] * v for k, v in rows.items()) / sum(rows.values()) if sum(rows.values()) else NAN


def known(run) -> dict[str, Any]:
    """What OpenEAP knows about the watershed and the dam apart from the storm model: the river network, the land, the rain tables, the inventory's record, and the values on
    the HEC-HMS list before anybody changed them. Levels on the project's datum."""
    from ..hec import settings
    from ..hydrology import scs_lag_hr, sdf_requirement
    from ..research import reservoir

    d, h, ev = run.project.dam, run.project.hydrology, run.evidence()

    def fact(key: str) -> Any:
        rows = ev.get(key) if ev is not None else []
        return rows[-1].value if rows else None

    own = {v.key: v.suggested for v in settings.hms(run).vars}
    get = lambda key, other=None: own[key] if own.get(key) is not None else other  # noqa: E731
    cn = fact("hydrology.curve_number") or get("hydrology.curve_number", h.curve_number)
    length, slope = fact("hydrology.hydraulic_length_ft") or h.hydraulic_length_ft, fact("hydrology.watershed_slope_pct") or h.watershed_slope_pct
    req, ddf = sdf_requirement(d.hazard_class, h.hazard_profile, d), run.ddf()
    rain = lambda ari, hours=24.0: float(ddf.depth(int(ari), hours)) if ddf is not None else None  # noqa: E731
    often = req.kind == "ari"
    hours = float(h.storm_duration_hr) if often and h.storm_method == "atlas14_balanced" else 24.0  # of the storm whose depth is known
    side = [x for x in fact("downstream.side_streams") or [] if x.get("mean_flow_cfs") and x.get("drainage_area_sqmi")]
    normal, full, whose = reservoir.to_check_with(run)
    sqmi = get("dam.drainage_area_sqmi", d.drainage_area_sqmi)
    crest, spill = float(get("dam.crest_elev_ft", d.crest)), []
    for i, x in enumerate(d.outlets):
        part = lambda k, i=i, x=x: float(get(f"dam.outlets.{i}.{k}", getattr(x, k)))  # noqa: E731
        z = part("crest_elev_ft")
        spill.append((z, part("length_ft") * part("coefficient") if x.flow_at_top_cfs is None else part("flow_at_top_cfs") / (crest - z) ** 1.5 if crest > z else 0.0))
    low = min((z for z, _ in spill), default=None)
    several = {"spillways": [[round(z - low, 3), c] for z, c in sorted(spill)]} if len(spill) > 1 else {}
    return {"sqmi": sqmi, "map_sqmi": fact("dam.drainage_area_sqmi"), "cn": cn, "lag_hr": scs_lag_hr(float(length), float(cn), float(slope)) if length and slope and cn else get("hydrology.lag_hr"),
            "slope_pct": slope, "soils": fact("watershed.soil_group_pct"), "rain_100yr_in": rain(100) or (h.storm_depth_in if often and req.value == 100 else None),
            "need_in": (rain(req.value, hours) or h.storm_depth_in) if often else get("hydrology.pmp_24hr_in", h.pmp_24hr_in), "need_hr": hours, "need_ratio": run.record.get("sdf.study_ratio") if h.sdf_peak_cfs else req.flow_ratio, "need": req.label, "need_by": "the study's peak" if h.sdf_peak_cfs else "the rule", "mean_cfs": sum(x["mean_flow_cfs"] for x in side) / sum(x["drainage_area_sqmi"] for x in side) * float(sqmi) if side and sqmi else None,
            "crest_ft": crest, "bed_ft": d.streambed_elev_ft, "pool_ft": get("dam.normal_pool_elev_ft", d.normal_pool_elev_ft), "spillway_ft": low, **several,
            "spillway_cl": sum(c for _, c in spill) or None, "crest_length_ft": get("dam.crest_length_ft", d.crest_length_ft), "normal_acft": normal,
            "max_acft": full, "acft_by": whose, "acres": reservoir.acres(ev, d, run.project.datum_offset_ft) or d.surface_area_acres or None, "max_discharge_cfs": _discharge(d, spill, crest)}


def _discharge(d, weirs: list[tuple[float, float]], top: float) -> Optional[float]:
    """The largest discharge on record. Where OpenEAP worked one of the spillways out from it, it says nothing of the others, so what they let out comes on top. None where the spillways were entered by somebody and
    don't go with the record: the gate intake.spillway_vs_nid says that, and a model that has them is no worse for it."""
    from ..intake import by_the_record

    q, its = d.nid_max_discharge_cfs, [by_the_record(x.source) for x in d.outlets]
    if not q or not weirs:
        return q
    if any(its):
        return q + _lets_out([w for w, x in zip(weirs, its) if not x], top)
    return q if 0.8 < _lets_out(weirs, top) / q < 1.25 else None


def examine(o: dict[str, float], pmf: Optional[bool] = None, known: Optional[dict] = None) -> list[Finding]:
    """The rules on those numbers. pmf: the storm is a probable maximum one, or a share of it. known: what `known` gives."""
    found: list[Finding] = []
    for f in [*(_against_the_place(o, known) if known else ()), *_rules(o, pmf)]:  # what is known about the place says more than the bare run about the same mistake
        same = next((g for g in found if g.id == f.id), None)
        if same is None:
            found.append(f)
        elif ORDER.index(f.severity) < ORDER.index(same.severity):
            found[found.index(same)] = f
    bad = {f.id: (ORDER.index(f.severity), f.title) for f in found}
    for f in found:  # one mistake often shows in several numbers: what only follows from another finding, at least as bad, becomes a note
        why = next((bad[i] for i in BEHIND.get(f.id, ()) if i in bad and bad[i][0] <= bad[f.id][0]), None)
        if why:
            f.severity = "note"
            f.evidence.append(f"It may only follow from the other finding: {why[1]}.")
    return found


BEHIND = {  # finding: what else explains it
    "hms_peak_odd": ("hms_area_odd", "hms_lag_odd", "hms_no_transform", "hms_storm_depth", "hms_storm_flat", "hms_storm_cut", "hms_losses_high", "hms_run_short"),
    "hms_run_short": ("hms_lag_odd", "hms_base_flow"),
    "hms_storm_cut": ("hms_run_short",),
    "hms_step_rough": ("hms_lag_odd", "hms_no_transform"),
    "hms_little_runoff": ("hms_losses_high", "hms_run_short"),
    "hms_no_losses": ("hms_losses_low",),
    "hms_losses_high": ("hms_run_short", "hms_storm_depth"),
    "hms_storm_depth": ("hms_storm_cut",),
    "hms_ratio_off": ("hms_storm_depth",),
    "hms_base_flow": ("hms_storm_depth", "hms_area_odd", "hms_losses_high"),
    "hms_out_above_in": ("hms_start_high", "hms_step_rough", "hms_storm_depth"),
    "hms_start_low": ("hms_storage_datum",),
}


def _slip(r: float, unit: str, near: float = 0.12) -> str:
    """", which looks like acres", when a ratio is the factor between this unit and one that people mix it up with."""
    from .entries import SLIPS

    name = next((n for n, k in SLIPS.get(unit, ()) if r > 0 and abs(math.log(r / k)) < near and (k > 1.5 or k < 0.67)), "")
    return f" It looks like {name}." if name else ""


def _against_the_place(o: dict[str, float], k: dict) -> Iterator[Finding]:
    """The storm model against the river network, the land, the rain tables and the dam's record. The limits are where unaltered models of 288 dams end."""
    from . import checks
    from .checks import VOLUMES, acft, ft

    times = lambda r: checks.times(math.log(r))  # noqa: E731
    f = lambda x: o.get(x, NAN)  # noqa: E731
    g = lambda x: float(k[x]) if k.get(x) is not None else NAN  # noqa: E731
    say = lambda id, severity, says, sure, signs, has, expected, **more: Finding(id, severity, says, confidence=sure, signs=signs, numbers={"has": has, "expected": expected, **more})  # noqa: E731
    H = g("crest_ft") - g("bed_ft")
    # ---- the watershed
    both = [(abs(x), x, w, n) for x, w, n in ((f("area_vs_map"), g("map_sqmi"), "the river network gives"), (f("area_vs_record"), g("sqmi"), "the project's own is")) if x == x]
    if both and min(both)[0] > 0.45:
        _, x, want, _ = min(both)
        others = " and ".join(f"{n} {figures(w)}" for _, _, w, n in both)
        yield say("hms_area_odd", "wrong" if abs(x) > 1.3 else "check", f"The model's watershed has {figures(f('area_sqmi'), 4)} square miles; {others}.{_slip(2**x, 'sq mi')}", 0.9 if abs(x) > 1.3 else 0.75, ["area_vs_map", "area_vs_record"], f("area_sqmi"), want)
    x = f("lag_vs_known")
    if f("lag_hr") <= 0:
        yield say("hms_no_transform", "wrong", "No unit hydrograph stands between the rain and the dam: every drop is there at once.", 0.95, ["lag_hr"], 0.0, g("lag_hr"))
    elif abs(x) > 1.0:
        yield say("hms_lag_odd", "wrong" if abs(x) > 2.5 else "check", f"The model's lag is {_hours(f('lag_hr'))}, {times(2 ** abs(x))} {'longer' if x > 0 else 'shorter'} than the length and slope of this watershed give "
                  f"({_hours(g('lag_hr'))} by the NRCS lag equation).{_slip(2**x, 'hr') or _slip(2 ** -x, 'hr')}", 0.9 if abs(x) > 2.5 else 0.75, ["lag_vs_known"], f("lag_hr"), g("lag_hr"))
    elif not x == x and abs(f("lag_vs_area")) > 2.6:
        yield say("hms_lag_odd", "check", f"The model's lag is {_hours(f('lag_hr'))}. Watersheds of {figures(f('area_sqmi'))} square miles usually answer in about {_hours(usual_lag(f('area_sqmi')))}.", 0.7, ["lag_vs_area"], f("lag_hr"), usual_lag(f("area_sqmi")))
    if f("prf") <= 200 and f("land_slope") >= 3:
        yield say("hms_prf_odd", "check", f"A peak rate factor of {f('prf'):.0f} belongs to flat, swampy land. The land here has a slope of {f('land_slope'):.0f}%, and HEC gives 484 as the usual value and up to 600 for steep land.", 0.8,
                  ["prf", "land_slope"], f("prf"), 484.0)
    # ---- the storm
    x, need = f("rain_vs_need"), g("need_in")
    if f("rain_last") > 0.3 and f("burst_1h") > 0.12:
        yield say("hms_storm_cut", "wrong", f"The rain stops in the middle of its heaviest part, after {f('rain_in'):.1f} in" + (f" of the {need:.1f} in that the design storm brings." if need == need else "."), 0.85, ["rain_last"], f("rain_last"), 0.05)
    if abs(x) > 0.3:
        has, hr = need * 2**x, g("need_hr") if k.get("need_hr") else 24.0
        yield say("hms_storm_depth", "wrong" if abs(x) > 1.0 else "check", f"{has:.3g} in of rain falls {f'within the heaviest {hr:g} hours of' if f('rain_in') > 1.01 * has else 'in'} the storm. "
                  f"The design flood of this dam ({k.get('need')}) comes from a storm of {need:.1f} in."
                  + (_slip(2**x, "in") or (" The storm is about as large as the 100-year one." if abs(f("rain_vs_100yr")) < 0.3 and x < 0 else "")), 0.9, ["rain_vs_need"], has, need)
    if f("burst_1h") < 0.12:
        yield say("hms_storm_flat", "check", f"The heaviest hour brings only {100 * f('burst_1h'):.0f}% of the storm's rain. In 24-hour design storms it brings 17 to 45%. Rain that is spread evenly gives a peak far too low at a small watershed.", 0.85,
                  ["burst_1h"], f("burst_1h"), 0.3)
    if abs(f("ratio_vs_need")) > 0.08:
        r = g("need_ratio") * 2 ** f("ratio_vs_need")
        yield say("hms_ratio_off", "check", f"The flow ratio is {r:.2g}. The design flood of this dam ({k.get('need')}) asks for {g('need_ratio'):.2g}, so the flood is {times(2 ** f('ratio_vs_need'))} what {k.get('need_by', 'the rule')} asks for.", 0.85, ["ratio_vs_need"], r, g("need_ratio"))
    # ---- what the ground keeps
    kept, want = max(f("rain_in") - f("runoff_in"), 0.0), f("rain_in") * (1.0 - f("runoff_share") + f("runoff_vs_known"))
    land = f"this land (curve number {g('cn'):.0f}) keeps about {want:.1f} in"
    how = [f"The model's curve number is {g('cn') + f('cn_vs_known'):.0f}."] if abs(f("cn_vs_known")) > 9 else []
    how += [f"Its impervious share is {f('impervious'):.0f}%."] if f("impervious") > 30 else []
    how += [f"Its initial loss is {f('ia_in'):.1f} in."] if f("ia_in") > 5 else []
    how += [f"Its constant loss rate is {times(2 ** f('rate_vs_soil'))} what HEC gives for these soils."] if abs(f("rate_vs_soil")) > 1.3 else []
    middle = _rate(k.get("soils"))
    usual = abs(middle * 2 ** f("rate_vs_soil") - middle) <= 1.02 * _rate(k.get("soils"), BESIDE) and f("ia_in") <= 2 and f("impervious") <= 30  # a rate from HEC's table is no mistake, though a curve number keeps less or more
    if f("loss_vs_known") > 0.75 and f("runoff_vs_known") < -0.08:
        yield say("hms_losses_high", "note" if usual else "wrong" if f("runoff_vs_known") < -0.4 else "check", f"Of {f('rain_in'):.1f} in of rain, {kept:.1f} in stays in the ground; {land}. The flood comes out too small. {' '.join(how)}".strip(), 0.8,
                  ["loss_vs_known", "runoff_vs_known"], kept, want, **{"curve number": g("cn")})
    elif f("loss_vs_known") < -1.7 and f("runoff_vs_known") > 0.05 and (how or f("loss_vs_known") < -3):
        yield say("hms_losses_low", "note" if usual else "check", f"Of {f('rain_in'):.1f} in of rain, only {kept:.1f} in stays in the ground; {land}. {' '.join(how)}".strip(), 0.75, ["loss_vs_known", "runoff_vs_known"], kept, want, **{"curve number": g("cn")})
    if not H > 0:
        return
    # ---- the reservoir
    up = f("start_vs_pool") * H
    sill = g("pool_ft") + up - g("spillway_ft")  # how far above the spillway's crest it starts
    if f("start_vs_pool") > 0.06 and up > 1:
        if abs(sill) < max(0.3, 0.01 * H) and f("start_vs_pool") < 0.2:
            yield say("hms_start_high", "note", f"The reservoir starts full to the crest of the spillway, {ft(up)} above normal pool. That is a cautious choice, which some rules ask for.", 0.75, ["start_vs_pool"], up, 0.0)
        else:
            yield say("hms_start_high", "check", f"The reservoir starts {ft(up)} above normal pool. Water that was not there runs off through the spillway first, and the pool gets too high.", 0.75, ["start_vs_pool"], up, 0.0)
    a, b = f("storage_at_pool"), f("storage_at_crest")
    if max(abs(a) if a == a else 0.0, abs(b) if b == b else 0.0) > 0.45:
        r, same = float(np.nanmedian([a, b])) * math.log(2), not abs(a - b) > 0.25
        la, lb = f("level_at_pool"), f("level_at_crest")
        shift = float(np.nanmean([la, lb])) if min(abs(la) if la == la else NAN, abs(lb) if lb == lb else NAN) > 0.04 and abs(la - lb) < 0.03 + 0.2 * abs(la) else NAN
        at, z, rec, x = ("normal pool", g("pool_ft"), g("normal_acft"), a) if a == a and not abs(b) > abs(a) + 0.3 else ("the top of the dam", g("crest_ft"), g("max_acft"), b)
        shown, ref = said_by(k.get("acft_by"))
        says = f"At {at} ({ft(z)}) the model's table holds {acft(rec * 2**x)}; {shown} {acft(rec)}."
        unit = min(VOLUMES, key=lambda u: abs(r - math.log(u)))
        double = abs(abs(r) - math.log(1.9835)) < 0.13  # acre-feet in a cfs-day: too near to 2 to be sure of it
        numbers = (rec * 2**x, rec)
        if same and not double and abs(r - math.log(unit)) < 0.13 and not (shift == shift and abs(math.log(unit)) < 0.8):
            yield say("hms_storage_units", "wrong", f"{says} That is {times(math.exp(r))} {ref}, which looks like {VOLUMES[unit]}.", 0.88, ["storage_at_pool", "storage_at_crest"], *numbers)
        elif shift == shift:
            yield say("hms_storage_datum", "wrong", f"{says} The table fits {ref} when it is moved {ft(abs(shift) * H)} {'up' if shift < 0 else 'down'}, so it seems to be on another vertical datum than the dam.", 0.8,
                      ["level_at_pool", "level_at_crest"], *numbers)
        elif max(abs(q) for q in (a, b) if q == q) > 0.6:
            yield say("hms_storage_off", "check", f"{says} The reservoir's room above normal pool decides how much of the flood it holds back."
                      + (" One conversion between cfs-days and acre-feet too many or too few makes such a difference." if same and double else ""), 0.7, ["storage_at_pool", "storage_at_crest"], *numbers)
    weirs = _weirs(k)
    from_ = _begins(weirs, g("crest_ft"))
    crest_at = min((z for z, _ in weirs), key=lambda z: abs(z - from_))
    room = (g("crest_ft") - from_) / H
    begins, x, full = f("outflow_begins"), f("outflow_halfway"), f("outflow_at_crest")
    if room == room and room * H > 2:
        if begins > max(0.8 * room, 0.05):
            yield say("hms_spillway_missing", "wrong", f"No water leaves through the spillway. In the outflow table it begins at {ft(from_ + begins * H)}, about the top of the dam. The spillway's crest is at {ft(crest_at)}.", 0.85,
                      ["outflow_begins"], from_ + begins * H, crest_at)
        elif begins > 0.02 + max(0.3 * room, 1.5 / H) or begins < -max(0.12, 2.0 / H) and full > 0.5:
            yield say("hms_spillway_level", "check", f"In the outflow table water begins to leave at {ft(from_ + begins * H)}. The spillway's crest on record is at {ft(crest_at)}.", 0.7, ["outflow_begins"],
                      from_ + begins * H, crest_at)
        elif abs(x) > 0.6 and x * full > 0:
            r = 2.0**x
            yield say("hms_outflow_off", "wrong" if abs(x) > 1.5 else "check", f"With the pool halfway between the spillway and the top of the dam, the table lets out {times(r)} what the spillway on record passes there."
                      + (" That is the factor between cubic meters per second and cubic feet per second." if abs(math.log(r * 35.3147)) < 0.2 else ""), 0.8, ["outflow_halfway", "outflow_at_crest"], r, 1.0)
    x = f("top_in_table")
    besides = 1.0 + g("spillway_cl") / max(2.6 * g("crest_length_ft"), 1.0)  # beside a large spillway the flow over the dam is hard to make out
    if abs(x) > 0.07 and abs(x) * H > 1.5 * (besides if besides == besides else 1.0):
        yield say("hms_top_level", "check", f"In the outflow table water runs over the top of the dam from about {ft(g('crest_ft') + x * H)}. The top of the dam is at {ft(g('crest_ft'))}.", 0.75, ["top_in_table"], g("crest_ft") + x * H, g("crest_ft"))


def _hours(h: float) -> str:
    return f"{h:.1f} hours" if h >= 2 else f"{60 * h:.0f} minutes"


def _rules(o: dict[str, float], pmf: Optional[bool]) -> Iterator[Finding]:
    f = lambda k: o.get(k, NAN)  # noqa: E731
    late = f("peak_place") > 0.97 or f("out_place") > 0.985 and f("still_rising") > 0.02
    if f("end_vs_peak") > 0.1 or late:
        yield Finding("hms_run_short", "wrong" if late else "check", ("The flow is still rising when the HEC-HMS run ends, so its peak is not in the results." if late else
                      f"When the HEC-HMS run ends, {100 * f('end_vs_peak'):.0f}% of the peak still flows into the reservoir. The end of the flood is missing."), confidence=0.95 if late else 0.8,
                      signs=["end_vs_peak", "peak_place"], numbers={"has": f("end_vs_peak"), "expected": 0.05})
    if f("points_on_rise") < 5:  # HEC-HMS itself warns when a step is longer than 0.29 times the lag, which is fewer than four on the rise
        yield Finding("hms_step_rough", "wrong" if f("points_on_rise") < 2.5 else "check" if f("points_on_rise") < 4 else "note", f"The unit hydrograph rises in {f('points_on_rise'):.1f} time steps. "
                      "HEC asks for five to ten, or the peak falls between two of them.", confidence=0.9, signs=["points_on_rise"], numbers={"has": f("points_on_rise"), "expected": 5.0})
    if f("base_share") > 0.1:
        yield Finding("hms_base_flow", "check", f"Base flow is {100 * f('base_share'):.0f}% of the peak of a design flood. In a flood this large it is a few percent at most.", confidence=0.8,
                      signs=["base_share"], numbers={"has": f("base_share"), "expected": 0.02})
    if f("runoff_share") > 1.02:
        yield Finding("hms_more_than_rain", "wrong", f"More water runs off ({f('runoff_in'):.1f} in) than rain falls ({f('rain_in'):.1f} in).", confidence=0.95, signs=["runoff_share"],
                      numbers={"has": f("runoff_share"), "expected": 0.9})
    elif f("runoff_share") > 0.993 and f("rain_in") > 2:
        yield Finding("hms_no_losses", "check", f"All of the {f('rain_in'):.1f} in of rain runs off. Even on wet clay some of it stays in the ground.", confidence=0.75, signs=["runoff_share"],
                      numbers={"has": f("runoff_share"), "expected": 0.9})
    elif f("rain_in") > 4 and f("runoff_share") < 0.15 and not abs(f("runoff_vs_known")) < 0.08:  # deep sand under woods keeps nine tenths of a 100-year storm
        yield Finding("hms_little_runoff", "check", f"Only {f('runoff_in'):.1f} in of the {f('rain_in'):.1f} in of rain runs off. A design storm this large fills the ground, and most of its rain runs off.", confidence=0.8,
                      signs=["runoff_share"], numbers={"has": f("runoff_share"), "expected": 0.5})
    if f("rain_in") < 1.0:
        yield Finding("hms_little_rain", "wrong", f"Only {f('rain_in'):.2f} in of rain falls in the whole storm. A design storm brings several times as much.", confidence=0.9, signs=["rain_in"],
                      numbers={"has": f("rain_in"), "expected": 6.0})
    if f("pool_to_top_of_table") <= 0.02:
        yield Finding("hms_table_end", "wrong", "The pool rises to the last row of the storage and outflow table. HEC-HMS knows nothing above it, so the highest pool and the outflow are not real.", confidence=0.95,
                      signs=["pool_to_top_of_table"], numbers={"has": f("pool_to_top_of_table"), "expected": 5.0})
    if f("start_share") < 0.7 and f("start_below_normal_ft") > 1.5:
        yield Finding("hms_start_low", "check", f"The reservoir starts {f('start_below_normal_ft'):.1f} ft below normal pool with {100 * f('start_share'):.0f}% of its water. The first part of the flood only fills it.",
                      confidence=0.7, signs=["start_share"], numbers={"has": f("start_share"), "expected": 1.0})
    if f("start_out_cfs") > max(0.12 * f("peak_cfs"), 3 * f("start_in_cfs"), 20):  # unaltered models with an open low-level outlet let out up to a tenth
        yield Finding("hms_start_high", "check", f"When the run starts, {f('start_out_cfs'):,.0f} cfs leave the reservoir and {f('start_in_cfs'):,.0f} cfs flow in. It starts fuller than an open spillway would let it get, "
                      "and runs off before the flood comes.", confidence=0.75, signs=["start_out_cfs", "start_in_cfs"], numbers={"has": f("start_out_cfs"), "expected": f("start_in_cfs")})
    if abs(f("water_lost")) > 0.03:
        yield Finding("hms_water_lost", "wrong", f"{100 * abs(f('water_lost')):.0f}% of the water that flows into the reservoir {'is gone' if f('water_lost') > 0 else 'comes from nowhere'}: outflow and storage do not add up to the inflow.",
                      confidence=0.85, signs=["water_lost"], numbers={"has": f("water_lost"), "expected": 0.0})
    if f("out_vs_in") > 1.05 and f("start_below_normal_ft") > -0.5:
        yield Finding("hms_out_above_in", "check", f"The reservoir lets out more ({100 * f('out_vs_in'):.0f}% of the peak inflow) than flows in. A dam that stands never makes a flood larger.", confidence=0.7,
                      signs=["out_vs_in"], numbers={"has": f("out_vs_in"), "expected": 1.0})
    c = f("creager")
    if f("area_sqmi") > 0.3 and (c > 320 or pmf and c < 18):
        yield Finding("hms_peak_odd", "check", f"The peak inflow is {f('peak_cfs'):,.0f} cfs from {f('area_sqmi'):.1f} square miles (Creager's C of {c:.0f}). "
                      + ("The largest floods ever measured in the United States have a C near 100, and design floods for dams reach about 200." if c > 320 else
                         "Probable maximum floods have a C of 30 to 200."), confidence=0.7, signs=["creager"], numbers={"has": c, "expected": 80.0})


# ------------------------------------------------------------------ in the project


def look(run) -> list[Finding]:
    """The checks on the HEC-HMS run of this project. Empty when it has not run with today's inputs."""
    from ..hec import hms_model
    from ..hydrology import sdf_requirement

    res, _ = hms_model.current(run)
    if res is None:
        return []
    d, h, about = run.project.dam, run.project.hydrology, known(run)
    o = signs(hms_model.plan(run), res.t_hr, res.inflow, res.outflow, res.elev, res.storage_acft, float(d.normal_pool_elev_ft), about)
    req = sdf_requirement(d.hazard_class, h.hazard_profile, d)
    return trained.join("hms", o, examine(o, req.kind == "pmf_fraction" and not h.sdf_peak_cfs and float(h.flow_ratio or req.flow_ratio) > 0.4, about))


def effects(run, sheet, only: Optional[set] = None) -> list[dict[str, Any]]:
    """What each value that the user changed on the HEC-HMS list does to the flood, from OpenEAP's own quick copy of the storm model: with OpenEAP's value back in its
    place and everything else as it is. [{key, label, value, suggested, inflow_cfs, inflow_back_cfs, pool_ft, pool_back_ft}]"""
    from ..project import Project

    changed = [v for v in sheet.changed if v.is_input and v.suggested is not None and (only is None or v.key in only)]
    if not changed:
        return []
    raw = run.project.model_dump(mode="json")
    now = _quick(run, run.project)
    out = []
    for v in changed:
        back = json.loads(json.dumps(raw))
        try:
            _put(back, v.key, v.suggested)
            was = _quick(run, Project.model_validate(back))
        except (ValueError, KeyError, IndexError, TypeError):
            continue
        out.append({"key": v.key, "label": v.label, "value": v.shown, "suggested": v.shown_suggestion, "inflow_cfs": now[0], "inflow_back_cfs": was[0], "pool_ft": now[1], "pool_back_ft": was[1]})
    return out


def _put(data: dict, path: str, value: Any) -> None:
    *way, last = path.split(".")
    for k in way:
        data = data[int(k)] if isinstance(data, list) else data[k]
    data[int(last) if isinstance(data, list) else last] = value


def _quick(run, project) -> tuple[float, float]:
    """(peak inflow, highest pool) of a project's design flood, without HEC-HMS."""
    from ..hydrology import Reservoir, design_inflow, route, sdf_requirement

    d, h = project.dam, project.hydrology
    if h.pmp_24hr_in is None and run.record.get("pmp.p24_in"):
        h = h.model_copy(update={"pmp_24hr_in": run.record.get("pmp.p24_in")})
    q, _ = design_inflow(d, h, run.ddf(), sdf_requirement(d.hazard_class, h.hazard_profile, d))
    r = route(Reservoir(d), q, h.timestep_min / 60.0, d.normal_pool_elev_ft if h.starting_pool == "normal" else min(o.crest_elev_ft for o in d.outlets), substeps=4)
    return r.peak_inflow, r.peak_elev


def in_words(e: dict[str, Any]) -> str:
    """One line for one of those effects."""
    a, b, dz = e["inflow_cfs"], e["inflow_back_cfs"], e["pool_ft"] - e["pool_back_ft"]
    if abs(a / b - 1) < 0.01 and abs(dz) < 0.05:
        return f"{e['label']}, {e['value']} instead of {e['suggested']}, changes the design flood by less than 1%."
    return (f"{e['label']}, {e['value']} instead of {e['suggested']}: the peak inflow is {a:,.0f} cfs with it and {b:,.0f} cfs without"
            + (f", and the pool gets {abs(dz):.1f} ft {'higher' if dz > 0 else 'lower'}." if abs(dz) >= 0.05 else "."))
