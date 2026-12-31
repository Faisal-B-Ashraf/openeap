"""Screening hydrology: design storm, SCS runoff and unit hydrograph, reservoir routing.

These calculations do two jobs:
  1. A screening estimate of the SDF inflow and peak pool, used to choose the breach
     scenarios and to write HEC-HMS inputs.
  2. An independent cross-check of HEC-HMS / HEC-RAS results the engineer imports later.

References
  NRCS NEH Part 630, Ch. 10 (runoff curve number), Ch. 15 (lag equation), Ch. 16 (unit hydrograph)
  NRCS TR-55 (1986), Appendix B (24-hour rainfall distributions, types I, IA, II and III)
  USACE HEC-HMS Technical Reference Manual (frequency storm, level-pool routing)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from typing import Callable, Optional

import numpy as np
import yaml

from .data.atlas14 import DDF
from .plain import Said, figures
from .project import Dam, HazardClass
from .units import ACRE_TO_SQFT
from .volumes import MOST, SAME, USUAL, by_volumes, exponent, on_table, open_crest, power, stand_in_pool

# --- design flood requirement -------------------------------------------------


def load_profiles() -> dict:
    return yaml.safe_load(resources.files("openeap.config").joinpath("hazard_profiles.yaml").read_text(encoding="utf-8"))


@dataclass
class SDFRequirement:
    profile: str
    hazard_class: str
    kind: str  # "pmf_fraction" | "ari"
    value: float
    reference: str
    verify: bool
    multiplier: float = 1.0  # "150% of the 100-year flood" -> 1.5, applied to the discharge
    size: Optional[str] = None  # "small" | "large" when the profile depends on dam size
    size_reason: str = ""

    @property
    def label(self) -> str:
        if self.kind == "pmf_fraction":
            return "PMF" if self.value == 1.0 else f"{self.value * 100:g}% of the PMF"
        base = f"{self.value:g}-year, 24-hour storm"
        return base if self.multiplier == 1.0 else f"{self.multiplier * 100:g}% of the {self.value:g}-year flood (24-hour storm)"

    @property
    def peak_of(self) -> str:
        """Which flood's peak is meant, in words that keep a share of a flood apart from the whole of it."""
        whole = "PMF" if self.kind == "pmf_fraction" else f"{self.value:g}-year flood"
        return f"the {self.label}" if self.flow_ratio == 1.0 else f"{self.label}, so {self.flow_ratio:g} times the peak of the {whole} itself"

    @property
    def flow_ratio(self) -> float:
        """Factor applied to the flood hydrograph (PMF fraction or percentage of a frequency flood)."""
        return self.value if self.kind == "pmf_fraction" else self.multiplier


def profile_for_state(state: Optional[str]) -> Optional[str]:
    """The profile listed for a state (two-letter code or name), if any."""
    if not state:
        return None
    from .states import code

    want = code(state) or str(state).strip().upper()
    for name, p in load_profiles().items():
        for st in p.get("states") or []:
            if want == (code(st) or str(st).strip().upper()):
                return name
    return None


def dam_size(profile: dict, dam) -> tuple[str, str]:
    """Size category under a profile's size rule: small only if every limit is met."""
    rule = (profile.get("size") or {}).get("small_if") or {}
    over, under = [], []
    for field_name, limit in rule.items():
        v = getattr(dam, field_name, None) if dam is not None else None
        label = field_name.replace("_ft", "").replace("_acft", "").replace("_", " ")
        units = "ft" if field_name.endswith("_ft") else "ac-ft" if field_name.endswith("_acft") else ""
        if v is None:
            over.append(f"{label} unknown")
        elif float(v) >= float(limit):
            over.append(f"{label} {float(v):g} {units} (at least {float(limit):g})")
        else:
            under.append(f"{label} {float(v):g} {units} (under {float(limit):g})")
    if over:
        return "large", "large: " + "; ".join(over)
    return "small", "small: " + "; ".join(under)


def sdf_requirement(hazard: HazardClass | str, profile: str = "fema_p94", dam=None) -> SDFRequirement:
    profiles = load_profiles()
    if profile not in profiles:
        raise Said(f"hydrology.hazard_profile in project.yaml is '{profile}' and has to be one of {', '.join(sorted(profiles))}.")
    p = profiles[profile]
    hz = hazard.value if isinstance(hazard, HazardClass) else str(hazard)
    if hz not in p["classes"]:
        raise Said(f"The rule '{profile}' (hydrology.hazard_profile in project.yaml) names no design flood for a dam of hazard class {hz}.")
    c = p["classes"][hz]
    size, why = None, ""
    if "type" not in c:
        size, why = dam_size(p, dam)
        c = c[size]
    return SDFRequirement(profile, hz, c["type"], float(c["value"]), p.get("reference", ""), bool(p.get("verify", True)),
                          float(c.get("multiplier", 1.0)), size, why)


ONE_STORM_SQMI = 20.0  # NEH 630 Ch. 16: "it is suggested that no subarea exceed 20 square miles in area"


# --- design storms ------------------------------------------------------------

SCS_TYPES = {"scs_type_i": "I", "scs_type_ia": "IA", "scs_type_ii": "II", "scs_type_iii": "III"}
# The crest of the Cascades, latitude and longitude. TR-55 (Figure B-2) has type IA on the ocean's side of it and type II on the other
_CASCADES = np.array([(42.0, -122.3), (43.0, -122.1), (44.0, -121.9), (45.0, -121.75), (46.0, -121.55), (47.0, -121.4), (48.0, -121.1), (49.0, -120.8)])


def storm_without_atlas14(lat: float, lon: float) -> str:
    """The storm type for Oregon and Washington, where NOAA Atlas 14 has no table to make a storm of."""
    return "scs_type_ia" if lon < np.interp(lat, _CASCADES[:, 0], _CASCADES[:, 1]) else "scs_type_ii"


@lru_cache(maxsize=1)
def _scs_table() -> dict[str, np.ndarray]:
    """The share of the day's rain that has fallen, every 0.1 hour, for each NRCS storm type. A table in coarser steps cuts the burst in the middle
    of type III, and the flood of a watershed that answers within half an hour comes out 20 to 30% too small."""
    rows = [r.split(",") for r in resources.files("openeap.config").joinpath("scs_storms.csv").read_text(encoding="utf-8").split("\n") if r and r[0] != "#"]
    return {name: np.array([float(r[i]) for r in rows[1:]]) for i, name in enumerate(rows[0])}


@dataclass
class Hyetograph:
    dt_hr: float
    incr_in: np.ndarray
    label: str

    @property
    def total_in(self) -> float:
        return float(self.incr_in.sum())

    @property
    def time_hr(self) -> np.ndarray:
        return np.arange(1, len(self.incr_in) + 1) * self.dt_hr


def scs_storm(total_in: float, dt_hr: float, kind: str = "II") -> Hyetograph:
    """kind: I, IA, II or III"""
    t = _scs_table()
    cum = np.interp(np.arange(0, 24 + 1e-9, dt_hr), t["hour"], t[kind]) * total_in
    return Hyetograph(dt_hr, np.diff(cum), f"SCS Type {kind} 24-hr, {total_in:.2f} in")


def balanced_storm(ddf: DDF, ari: int, dt_hr: float, duration_hr: float = 24.0, peak_frac: float = 0.5) -> Hyetograph:
    """Nested (alternating-block) storm built directly from the Atlas 14 DDF table,
    the same idea as the HEC-HMS Frequency Storm method."""
    n = int(round(duration_hr / dt_hr))
    cum = np.array([ddf.depth(ari, (k + 1) * dt_hr) for k in range(n)])
    blocks = np.diff(np.concatenate([[0.0], cum]))
    blocks = np.maximum(blocks, 0.0)
    order = np.zeros(n)
    center = min(n - 1, int(round(peak_frac * n)))
    left, right = center - 1, center + 1
    order[center] = blocks[0]
    for i, b in enumerate(blocks[1:], start=1):
        if (i % 2 == 1 and right < n) or left < 0:
            order[right] = b
            right += 1
        else:
            order[left] = b
            left -= 1
    return Hyetograph(dt_hr, order, f"Atlas 14 balanced {ari}-yr {duration_hr:g}-hr, {order.sum():.2f} in")


# --- runoff and unit hydrograph -------------------------------------------------


def scs_excess(hyeto: Hyetograph, cn: float, ia_ratio: float = 0.2, impervious_pct: float = 0.0) -> np.ndarray:
    s = 1000.0 / cn - 10.0
    ia = ia_ratio * s
    p = np.cumsum(hyeto.incr_in)
    q = np.where(p > ia, (p - ia) ** 2 / (p - ia + s), 0.0)
    imp = impervious_pct / 100.0
    return np.diff(np.concatenate([[0.0], q])) * (1.0 - imp) + hyeto.incr_in * imp


LAG_CN = (50.0, 95.0)  # the curve numbers that the NRCS lag equation may be used with (NEH 630 Ch. 15, p. 15-6)


def lag_cn(cn: float) -> float:
    """The curve number that goes into the lag equation. It stands there for how fast the ground lets the water go, and no smaller one than 50 and no larger one than 95 should be used."""
    return min(max(cn, LAG_CN[0]), LAG_CN[1])


def scs_lag_hr(length_ft: float, cn: float, slope_pct: float) -> float:
    """NEH 630 Ch. 15, eq. 15-4."""
    s = 1000.0 / lag_cn(cn) - 10.0
    return length_ft**0.8 * (s + 1) ** 0.7 / (1900.0 * slope_pct**0.5)


_UH_T = [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 4.5, 5.0]
_UH_Q = [0, .030, .100, .190, .310, .470, .660, .820, .930, .990, 1.0, .990, .930, .860, .780, .680, .560, .460, .390, .330, .280, .207, .147, .107, .077, .055, .040, .029, .021, .015, .011, .005, 0]


def _gamma_exponent(prf: float) -> float:
    """m in the gamma unit hydrograph q/qp = (t/tp)^m exp(m (1 - t/tp)) that has this peak rate factor
    (NEH 630 Ch. 16: PRF = 645.33 over the area under the dimensionless curve)."""
    from math import exp, lgamma, log

    lo, hi = 0.05, 60.0
    for _ in range(80):
        m = 0.5 * (lo + hi)
        if 645.33 / exp(m + lgamma(m + 1) - (m + 1) * log(m)) < prf:
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi)


@dataclass
class UnitHydrograph:
    dt_hr: float
    q_cfs_per_in: np.ndarray
    tp_hr: float
    qp_cfs_per_in: float
    raw_volume_in: float  # before normalization, a check on the discretization


def scs_unit_hydrograph(area_sqmi: float, lag_hr: float, dt_hr: float, peak_rate_factor: float = 484.0) -> UnitHydrograph:
    tp = dt_hr / 2.0 + lag_hr
    qp = peak_rate_factor * area_sqmi / tp
    if abs(peak_rate_factor - 484.0) < 1.0:  # the standard table (NEH 630 Table 16-1)
        t = np.arange(0, 5.0 * tp + dt_hr, dt_hr)
        q = np.interp(t / tp, _UH_T, _UH_Q) * qp
    else:
        m = _gamma_exponent(peak_rate_factor)
        t = np.arange(0, tp * (5.0 + 20.0 / m) + dt_hr, dt_hr)
        x = np.maximum(t / tp, 1e-9)
        q = np.exp(m * (np.log(x) + 1.0 - x)) * qp
    area_ft2 = area_sqmi * 27_878_400.0
    vol_in = q.sum() * dt_hr * 3600.0 / area_ft2 * 12.0
    q_norm = q / vol_in
    return UnitHydrograph(dt_hr, q_norm, tp, qp, vol_in)


def runoff_hydrograph(excess_in: np.ndarray, uh: UnitHydrograph, baseflow_cfs: float = 0.0, tail_hr: float = 24.0) -> np.ndarray:
    q = np.convolve(excess_in, uh.q_cfs_per_in)
    q = np.concatenate([[0.0], q, np.zeros(int(tail_hr / uh.dt_hr))])
    return q + baseflow_cfs


# --- reservoir ----------------------------------------------------------------

BY_VOLUMES = ("there the {:,.0f} acre-feet on record for it stand when storage grows with the third power of the depth, as in most reservoirs. Held against the lake's level in the lidar at 243 dams, this comes "
              "within 7% of the dam's height at half of them and is more than 15% off at one in five")


@dataclass
class Reservoir:
    """Elevation-storage-discharge model on the project datum."""

    dam: Dam
    keep_top: bool = False  # the engineer stands by the volume on record for the top of the dam, although it does not go with the level of the normal pool
    guessed: bool = False  # the storage at normal pool is OpenEAP's own guess (volumes.guessed), so it can't tell where that pool stands
    elev_storage: Callable[[float], float] = field(init=False)
    storage_elev: Callable[[float], float] = field(init=False)
    fit_note: str = field(init=False, default="")
    area_matched: bool = field(init=False, default=True)
    area_at_normal_acres: float = field(init=False, default=float("nan"))  # what the fitted curve gives the lake at normal pool
    normal_pool_given: bool = field(init=False, default=False)
    normal_pool_by_volumes: str = field(init=False, default="")  # what puts it there when only the volumes on record tell its level
    normal_pool_assumed: str = field(init=False, default="")  # where the normal pool came from when nothing gives it
    normal_pool_unknown: str = field(init=False, default="")  # and why nothing does

    def __post_init__(self) -> None:
        d = self.dam
        self.normal_pool_given = d.normal_pool_elev_ft is not None
        one = "The record gives one number for the storage at normal pool and at the top of the dam, which does not tell where the pool stands" if 0 < d.max_storage_acft <= SAME * d.normal_storage_acft else ""
        if not self.normal_pool_given and self.guessed:
            self.normal_pool_unknown = f"No record gives that level or the water behind the dam at it. The {d.normal_storage_acft:,.0f} acre-feet that the project has for it are OpenEAP's own guess"
            d.normal_pool_elev_ft, self.normal_pool_assumed = stand_in_pool(d)
        elif not self.normal_pool_given:
            if d.stage_storage:
                at, why = on_table(d)
            else:
                at, why = by_volumes(d), BY_VOLUMES.format(d.normal_storage_acft)
            low = open_crest(d)
            if d.streambed_elev_ft < low < at:
                self.normal_pool_by_volumes = (f"the crest of the lowest open spillway. By the volumes on record it would stand higher, at {at:.1f} ft, but such a spillway holds no water back above its crest"
                                               if at - low >= 0.1 else why)
                d.normal_pool_elev_ft = low
            elif d.stage_storage and not math.isnan(at):
                d.normal_pool_elev_ft, self.normal_pool_by_volumes = at, why
            elif one:
                self.normal_pool_unknown = one
                d.normal_pool_elev_ft, self.normal_pool_assumed = stand_in_pool(d)
        self._fit()
        if d.normal_pool_elev_ft is None:  # no normal storage either: a pool must stand somewhere for a fair-weather failure
            self.normal_pool_unknown = "Nothing gives the normal pool or the normal storage"
            d.normal_pool_elev_ft, self.normal_pool_assumed = stand_in_pool(d)

    def _fit(self) -> None:
        d = self.dam
        bed, crest = d.streambed_elev_ft, d.crest
        if d.stage_storage:
            pts = sorted(d.stage_storage)
            e = np.array([p[0] for p in pts])
            s = np.array([p[1] for p in pts])
            # extrapolate above the table with the last slope
            self.elev_storage = lambda h: float(np.interp(h, e, s) if h <= e[-1] else s[-1] + (h - e[-1]) * (s[-1] - s[-2]) / (e[-1] - e[-2]))
            self.storage_elev = lambda v: float(np.interp(v, s, e) if v <= s[-1] else e[-1] + (v - s[-1]) * (e[-1] - e[-2]) / (s[-1] - s[-2]))
            self.fit_note = "stage-storage table supplied by user"
            return
        # Power-law fit S = a (h - bed)^b through the normal pool and the top of the dam.
        hmax = crest - bed
        sn, smax, an = d.normal_storage_acft, d.max_storage_acft, d.surface_area_acres or 0.0
        acres = lambda: f"{self.area_at_normal_acres:,.0f} acres" + (f" vs {an:,.0f} acres" if an > 0 else "")  # noqa: E731
        hn = d.normal_pool_elev_ft - bed if d.normal_pool_elev_ft is not None else None
        law = lambda s, h, b: f"power-law fit S = {s:,.0f} ((h - {bed:g}) / {figures(h, 4)})^{b:.2f}"  # noqa: E731
        if sn > 0 and hn is not None and 0 < hn < hmax:
            # Normal pool known: the curve passes through it. With the volume on record for the top of the dam it goes up to there (hmax, Smax), and the surface area that this implies is looked at. Where
            # one number stands for both volumes, or no reservoir could hold them at these two levels, the lake's area at normal pool says how the curve goes on above it.
            both = power(hn, hmax, sn, smax)
            b = both if both <= MOST else exponent(hn, sn, an)
            self.b, self.a = b, sn / hn**b
            self.area_at_normal_acres = b * sn / hn
            self.area_matched = an <= 0 or abs(self.area_at_normal_acres - an) / an <= 0.25
            self.elev_storage = lambda h: float(sn * (max(h - bed, 0.0) / hn) ** b)
            self.storage_elev = lambda v: float(bed + hn * (max(v, 0.0) / sn) ** (1.0 / b))
            pool = f"through normal pool ({d.normal_pool_elev_ft:g} ft, {sn:,.0f} ac-ft)"
            if both <= MOST:
                self.fit_note = f"{law(sn, hn, b)} {pool} and top of dam (no stage-storage table); implied surface area at normal pool {acres()}"
                return
            by = f"by the lake's {figures(an, 4)} acres" if an > 0 else "with the third power that is usual"
            if both > MOST and self.keep_top:
                self.elev_storage = lambda h: float(np.interp(h - bed, (hn, hmax), (sn, smax)) if hn < h - bed <= hmax else (sn * (max(h - bed, 0.0) / hn) ** b if h - bed <= hn else smax * ((h - bed) / hmax) ** b))
                self.storage_elev = lambda v: float(bed + (np.interp(v, (sn, smax), (hn, hmax)) if sn < v <= smax else hn * (max(v, 0.0) / sn) ** (1.0 / b) if v <= sn else hmax * (v / smax) ** (1.0 / b)))
                self.fit_note = f"{law(sn, hn, b)} up to normal pool ({d.normal_pool_elev_ft:g} ft), {by}, and from there straight up to the {smax:,.0f} ac-ft that you confirmed for the top of the dam"
                return
            why = f"the {smax:,.0f} ac-ft on record for the top of the dam don't go with that level" if both > MOST else "the record gives the same storage for the top of the dam"
            self.fit_note = f"{law(sn, hn, b)} {pool}, {by}, because {why}; there it holds {self.elev_storage(crest):,.0f} ac-ft"
            return
        # No level for the normal pool. The exponent is then the one that most reservoirs have: held against the lake's level in the lidar at 243 dams that comes within 7% of the dam's
        # height at half of them. The lake's area on record is no help: with it two exponents fit the two volumes, one of them with the pool near the streambed, and neither comes closer.
        b = USUAL
        a = smax / hmax**b
        self.b, self.a = b, a
        self.elev_storage = lambda h: float(a * max(h - bed, 0.0) ** b)
        self.storage_elev = lambda v: float(bed + (max(v, 0.0) / a) ** (1.0 / b))
        self.fit_note = f"{law(smax, hmax, b)} through the top of dam (no stage-storage table), with the third power that is usual"
        if d.normal_pool_elev_ft is None and sn > 0:
            d.normal_pool_elev_ft = float(self.storage_elev(sn))
            self.normal_pool_by_volumes = BY_VOLUMES.format(sn)
            self.area_at_normal_acres = b * sn / (d.normal_pool_elev_ft - bed)
            self.area_matched = an <= 0 or abs(self.area_at_normal_acres - an) / an <= 0.25
            self.fit_note += (f" because nothing on the record gives the level of the normal pool: its {sn:,.0f} ac-ft then stand at {d.normal_pool_elev_ft:.1f} ft; implied surface area at normal pool "
                              f"{acres()}")

    def outflow(self, h: float) -> float:
        q = 0.0
        for o in self.dam.outlets:
            if h > o.crest_elev_ft:
                q += o.coefficient * o.length_ft * (h - o.crest_elev_ft) ** 1.5
        if h > self.dam.crest:
            q += self.dam.crest_coefficient * self.dam.crest_length_ft * (h - self.dam.crest) ** 1.5
        return q


@dataclass
class RoutingResult:
    t_hr: np.ndarray
    inflow: np.ndarray
    outflow: np.ndarray
    elev: np.ndarray
    storage_acft: np.ndarray
    mass_balance_error_pct: float

    @property
    def peak_inflow(self) -> float:
        return float(self.inflow.max())

    @property
    def peak_outflow(self) -> float:
        return float(self.outflow.max())

    @property
    def peak_elev(self) -> float:
        return float(self.elev.max())


def route(res: Reservoir, inflow_cfs: np.ndarray, dt_hr: float, start_elev: float, substeps: int = 20) -> RoutingResult:
    """Level-pool routing, dS/dt = I - O(h), integrated with RK4 sub-steps."""
    to_acft = 3600.0 / ACRE_TO_SQFT  # cfs*hr -> ac-ft
    n = len(inflow_cfs)
    S = np.zeros(n)
    O = np.zeros(n)
    H = np.zeros(n)
    s = res.elev_storage(start_elev)
    h = dt_hr / substeps

    def dsdt(s_: float, i_: float) -> float:
        return (i_ - res.outflow(res.storage_elev(s_))) * to_acft

    S[0], H[0], O[0] = s, start_elev, res.outflow(start_elev)
    for k in range(1, n):
        i0, i1 = inflow_cfs[k - 1], inflow_cfs[k]
        for j in range(substeps):
            a = i0 + (i1 - i0) * j / substeps
            b = i0 + (i1 - i0) * (j + 0.5) / substeps
            c = i0 + (i1 - i0) * (j + 1) / substeps
            k1 = dsdt(s, a)
            k2 = dsdt(s + 0.5 * h * k1, b)
            k3 = dsdt(s + 0.5 * h * k2, b)
            k4 = dsdt(s + h * k3, c)
            s = max(s + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0, 0.0)
        S[k] = s
        H[k] = res.storage_elev(s)
        O[k] = res.outflow(H[k])
    vin = np.trapezoid(inflow_cfs, dx=dt_hr) * to_acft
    vout = np.trapezoid(O, dx=dt_hr) * to_acft
    ds = S[-1] - S[0]
    err = 100.0 * (vin - vout - ds) / max(vin, 1e-9)
    t = np.arange(n) * dt_hr
    return RoutingResult(t, np.asarray(inflow_cfs, float), O, H, S, float(err))


def design_storm(hyd, ddf: Optional[DDF], req: SDFRequirement, dt: float) -> tuple[Hyetograph, float]:
    """The spillway design storm and the flow ratio applied to its runoff (the hydrology stage's rule). Where a study gives the peak of the flood into the reservoir, the dam's own ratio
    follows from that peak (design_inflow), and this one is for the side streams."""
    ratio = req.flow_ratio if hyd.flow_ratio is None or hyd.sdf_peak_cfs else hyd.flow_ratio
    if req.kind == "ari":
        storm = frequency_storm(hyd, ddf, int(req.value), dt, hyd.storm_depth_in)
    elif hyd.pmp_24hr_in is None and hyd.sdf_peak_cfs and ddf is not None:
        storm, ratio = frequency_storm(hyd, ddf, max(ddf.aris), dt), 1.0  # the study has the peak, and this storm gives the flood its shape. The rule's share is one of the PMF, not of this storm
    else:
        if hyd.pmp_24hr_in is None:
            raise ValueError("pmp_24hr_in is required for a PMF-based SDF")
        if ddf is not None and hyd.storm_method == "atlas14_balanced":
            shape = balanced_storm(ddf, max(ddf.aris), dt, peak_frac=hyd.storm_peak_pct / 100.0)
            storm = Hyetograph(dt, shape.incr_in * hyd.pmp_24hr_in / shape.total_in, f"PMP {hyd.pmp_24hr_in:.1f} in, Atlas 14 balanced shape")
        else:
            storm = scs_storm(hyd.pmp_24hr_in, dt, SCS_TYPES.get(hyd.storm_method, "II"))
        storm = _areal(storm, hyd.areal_reduction)
    return storm, ratio


def frequency_storm(hyd, ddf: Optional[DDF], ari: int, dt: float, depth_in: Optional[float] = None) -> Hyetograph:
    """The Atlas 14 storm of one recurrence interval, by the project's storm method; depth_in replaces the Atlas 14 depth."""
    kind = SCS_TYPES.get(hyd.storm_method)
    if ddf is None and (kind is None or not depth_in):
        raise Said(f"The {ari}-year storm needs the NOAA Atlas 14 table of the place, or an NRCS storm type (hydrology.storm_method) and the rain of "
                   "24 hours (hydrology.storm_depth_in).")
    if kind is None:
        storm = balanced_storm(ddf, ari, dt, hyd.storm_duration_hr, hyd.storm_peak_pct / 100.0)
    else:  # the NRCS types are 24-hour distributions
        storm = scs_storm(depth_in or ddf.depth(ari, 24.0), dt, kind)
    if depth_in:
        storm = Hyetograph(dt, storm.incr_in * depth_in / storm.total_in,
                           f"{storm.label.rsplit(',', 1)[0]}, {depth_in:.2f} in (entered)")
    return _areal(storm, hyd.areal_reduction)


def _areal(storm: Hyetograph, factor: float) -> Hyetograph:
    if factor == 1.0:
        return storm
    return Hyetograph(storm.dt_hr, storm.incr_in * factor, f"{storm.label}, x{factor:g} for the watershed's size")


def design_inflow(dam: Dam, hyd, ddf: Optional[DDF], req: SDFRequirement) -> tuple[np.ndarray, dict]:
    """Return (inflow hydrograph cfs at hyd.timestep_min, info dict). Where a study gives the peak, the whole flood is brought to it, unless somebody has set another ratio."""
    dt = hyd.timestep_min / 60.0
    info: dict = {"requirement": req.label, "stands_in": req.kind != "ari" and hyd.pmp_24hr_in is None}  # another storm in the place of the PMP
    storm, ratio = design_storm(hyd, ddf, req, dt)
    lag = hyd.lag_hr
    if lag is None:
        if hyd.hydraulic_length_ft and hyd.watershed_slope_pct:
            lag = scs_lag_hr(hyd.hydraulic_length_ft, hyd.curve_number, hyd.watershed_slope_pct)
            used = lag_cn(hyd.curve_number)
            info["lag_method"] = "NRCS lag equation (NEH 630 Ch. 15)" + (f" with a curve number of {used:g}" if used != hyd.curve_number else "")
        else:
            raise ValueError("Provide hydrology.lag_hr or hydraulic_length_ft and watershed_slope_pct")
    excess = scs_excess(storm, hyd.curve_number, hyd.initial_abstraction_ratio, hyd.impervious_pct)
    uh = scs_unit_hydrograph(dam.drainage_area_sqmi, lag, dt, hyd.peak_rate_factor)
    q = runoff_hydrograph(excess, uh) + hyd.baseflow_cfs
    info.update(side_ratio=ratio, own_peak_cfs=float(q.max()) * ratio)
    if hyd.sdf_peak_cfs:
        if not q.max() > 0:
            raise ValueError(f"The design storm ({storm.total_in:.1f} in of rain) runs off nowhere at a curve number of {hyd.curve_number:g}, so there is no flood that could be brought to the study's peak.")
        info["study_ratio"] = float(f"{hyd.sdf_peak_cfs / float(q.max()):.7g}")
        ratio = hyd.flow_ratio or info["study_ratio"]
    q = q * ratio
    info.update(
        storm=storm.label,
        rain_in=storm.total_in,
        runoff_in=float(excess.sum()) * ratio,
        lag_hr=lag,
        uh_tp_hr=uh.tp_hr,
        uh_qp_cfs_per_in=uh.qp_cfs_per_in,
        uh_raw_volume_in=uh.raw_volume_in,
        flow_ratio=ratio,
        storm_increments_in=storm.incr_in.tolist(),
        excess_in=float(excess.sum()),
    )
    return q, info
