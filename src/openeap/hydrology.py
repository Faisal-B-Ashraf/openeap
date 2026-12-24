"""Screening hydrology: design storm, SCS runoff and unit hydrograph, reservoir routing.

These calculations do two jobs:
  1. A screening estimate of the SDF inflow and peak pool, used to choose the breach
     scenarios and to write HEC-HMS inputs.
  2. An independent cross-check of HEC-HMS / HEC-RAS results the engineer imports later.

References
  NRCS NEH Part 630, Ch. 10 (runoff curve number), Ch. 15 (lag equation), Ch. 16 (unit hydrograph)
  NRCS TR-55 (1986), Table B-2 (24-hr Type II and III distributions)
  USACE HEC-HMS Technical Reference Manual (frequency storm, level-pool routing)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import resources
from typing import Callable, Optional

import numpy as np
import yaml

from .data.atlas14 import DDF
from .project import Dam, HazardClass
from .units import ACRE_TO_SQFT
from .volumes import SAME, exponent, stand_in_pool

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
        raise KeyError(f"hazard profile '{profile}' not found; available: {sorted(profiles)}")
    p = profiles[profile]
    hz = hazard.value if isinstance(hazard, HazardClass) else str(hazard)
    if hz not in p["classes"]:
        raise KeyError(f"profile '{profile}' has no SDF for hazard class '{hz}'")
    c = p["classes"][hz]
    size, why = None, ""
    if "type" not in c:
        size, why = dam_size(p, dam)
        c = c[size]
    return SDFRequirement(profile, hz, c["type"], float(c["value"]), p.get("reference", ""), bool(p.get("verify", True)),
                          float(c.get("multiplier", 1.0)), size, why)


# --- design storms ------------------------------------------------------------

# TR-55 Table B-2, cumulative fraction of 24-hr rainfall
_SCS_T = [0, 2, 4, 6, 7, 8, 8.5, 9, 9.5, 9.75, 10, 10.5, 11, 11.5, 11.75, 12, 12.5, 13, 13.5, 14, 16, 20, 24]
_SCS_II = [0, .022, .048, .080, .098, .120, .133, .147, .163, .172, .181, .204, .235, .283, .357, .663, .735, .772, .799, .820, .880, .952, 1.0]
_SCS_III = [0, .020, .043, .072, .089, .115, .130, .148, .167, .178, .189, .216, .250, .298, .339, .500, .702, .751, .785, .811, .886, .957, 1.0]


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
    cum = np.interp(np.arange(0, 24 + 1e-9, dt_hr), _SCS_T, _SCS_II if kind == "II" else _SCS_III) * total_in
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


def scs_lag_hr(length_ft: float, cn: float, slope_pct: float) -> float:
    """NEH 630 Ch. 15, eq. 15-4."""
    s = 1000.0 / cn - 10.0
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


@dataclass
class Reservoir:
    """Elevation-storage-discharge model on the project datum."""

    dam: Dam
    elev_storage: Callable[[float], float] = field(init=False)
    storage_elev: Callable[[float], float] = field(init=False)
    fit_note: str = field(init=False, default="")
    area_matched: bool = field(init=False, default=True)
    normal_pool_given: bool = field(init=False, default=False)
    normal_pool_assumed: str = field(init=False, default="")  # where the normal pool came from when nothing gives it
    normal_pool_unknown: str = field(init=False, default="")  # and why nothing does

    def __post_init__(self) -> None:
        d = self.dam
        self.normal_pool_given = d.normal_pool_elev_ft is not None
        if not self.normal_pool_given and not d.stage_storage and 0 < d.max_storage_acft <= SAME * d.normal_storage_acft:
            self.normal_pool_unknown = "The record gives one number for the storage at normal pool and at the top of the dam, which does not tell where the pool stands"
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
        # Power-law fit S = a (h - bed)^b through normal pool (storage and surface area) and top of dam.
        hmax = crest - bed
        sn, smax, an = d.normal_storage_acft, d.max_storage_acft, d.surface_area_acres
        self.area_matched = False
        b = 2.0
        hn = d.normal_pool_elev_ft - bed if d.normal_pool_elev_ft is not None else None
        if sn > 0 and hn is not None and 0 < hn < hmax and smax > sn:
            # Normal pool known: pass through (hn, Sn) and (hmax, Smax); check the surface area it implies.
            b = float(np.log(smax / sn) / np.log(hmax / hn))
            self.area_at_normal_acres = b * sn / hn
            self.area_matched = an <= 0 or abs(self.area_at_normal_acres - an) / an <= 0.25
            a = smax / hmax**b
            self.b, self.a = b, a
            self.elev_storage = lambda h: float(a * max(h - bed, 0.0) ** b)
            self.storage_elev = lambda v: float(bed + (max(v, 0.0) / a) ** (1.0 / b))
            self.fit_note = (f"power-law fit S = {a:.4g}(h - {bed:g})^{b:.3f} through normal pool ({d.normal_pool_elev_ft:g} ft, "
                             f"{sn:,.0f} ac-ft) and top of dam (no stage-storage table); implied surface area at normal pool "
                             f"{self.area_at_normal_acres:,.0f} acres vs {an:,.0f} acres")
            return
        if sn > 0 and hn is not None and 0 < hn < hmax and an > 0:
            # one number for both volumes: it stands for normal pool, and the lake's area there says how it goes on above
            b = exponent(hn, sn, an)
            self.b, self.a = b, sn / hn**b
            self.area_matched = abs(b * sn / hn - an) / an <= 0.25
            self.elev_storage = lambda h: float(self.a * max(h - bed, 0.0) ** b)
            self.storage_elev = lambda v: float(bed + (max(v, 0.0) / self.a) ** (1.0 / b))
            self.fit_note = (f"power-law fit S = {self.a:.4g}(h - {bed:g})^{b:.3f} through normal pool ({d.normal_pool_elev_ft:g} ft, {sn:,.0f} ac-ft) and the lake's {an:,.4g} acres, because the record gives "
                             f"the same storage for the top of the dam; there it holds {self.elev_storage(crest):,.0f} ac-ft")
            return
        if sn > 0:
            # S'(hn) = a b hn^(b-1) = An  with  hn = b Sn / An  and  a hmax^b = Smax
            # => f(b) = b ln(c / b) - ln(Smax / Sn) = 0 with c = hmax An / Sn; f peaks at b = c / e
            c = hmax * an / sn

            def f(b: float) -> float:
                return b * np.log(c / b) - np.log(smax / sn)

            lo, hi = 1.0, c / np.e
            if hi > lo and f(hi) >= 0 > f(lo):
                for _ in range(100):
                    mid = 0.5 * (lo + hi)
                    if f(mid) < 0:
                        lo = mid
                    else:
                        hi = mid
                b = 0.5 * (lo + hi)
                self.area_matched = True
        a = smax / hmax**b
        self.b, self.a = b, a
        self.elev_storage = lambda h: float(a * max(h - bed, 0.0) ** b)
        self.storage_elev = lambda v: float(bed + (max(v, 0.0) / a) ** (1.0 / b))
        self.fit_note = f"power-law fit S = {a:.4g}(h - {bed:g})^{b:.3f} through normal pool and top of dam (no stage-storage table)"
        if not self.area_matched:
            self.fit_note += "; surface area at normal pool could not be matched, exponent set to 2"
        if d.normal_pool_elev_ft is None and sn > 0:
            d.normal_pool_elev_ft = float(self.storage_elev(sn))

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
    """The spillway design storm and the flow ratio applied to its runoff (the hydrology stage's rule)."""
    if req.kind == "ari":
        storm = frequency_storm(hyd, ddf, int(req.value), dt, hyd.storm_depth_in)
    else:
        if hyd.pmp_24hr_in is None:
            raise ValueError("pmp_24hr_in is required for a PMF-based SDF")
        if ddf is not None and hyd.storm_method == "atlas14_balanced":
            shape = balanced_storm(ddf, max(ddf.aris), dt, peak_frac=hyd.storm_peak_pct / 100.0)
            storm = Hyetograph(dt, shape.incr_in * hyd.pmp_24hr_in / shape.total_in, f"PMP {hyd.pmp_24hr_in:.1f} in, Atlas 14 balanced shape")
        else:
            storm = scs_storm(hyd.pmp_24hr_in, dt, "III" if hyd.storm_method == "scs_type_iii" else "II")
        storm = _areal(storm, hyd.areal_reduction)
    return storm, req.flow_ratio if hyd.flow_ratio is None else hyd.flow_ratio


def frequency_storm(hyd, ddf: Optional[DDF], ari: int, dt: float, depth_in: Optional[float] = None) -> Hyetograph:
    """The Atlas 14 storm of one recurrence interval, by the project's storm method; depth_in replaces the Atlas 14 depth."""
    if ddf is None:
        raise ValueError("Atlas 14 table required for a frequency-based SDF")
    if hyd.storm_method == "atlas14_balanced":
        storm = balanced_storm(ddf, ari, dt, hyd.storm_duration_hr, hyd.storm_peak_pct / 100.0)
    else:  # the SCS types are 24-hour distributions
        storm = scs_storm(ddf.depth(ari, 24.0), dt, "II" if hyd.storm_method == "scs_type_ii" else "III")
    if depth_in:
        storm = Hyetograph(dt, storm.incr_in * depth_in / storm.total_in,
                           f"{storm.label.rsplit(',', 1)[0]}, {depth_in:.2f} in (entered)")
    return _areal(storm, hyd.areal_reduction)


def _areal(storm: Hyetograph, factor: float) -> Hyetograph:
    if factor == 1.0:
        return storm
    return Hyetograph(storm.dt_hr, storm.incr_in * factor, f"{storm.label}, x{factor:g} for the watershed's size")


def design_inflow(dam: Dam, hyd, ddf: Optional[DDF], req: SDFRequirement) -> tuple[np.ndarray, dict]:
    """Return (inflow hydrograph cfs at hyd.timestep_min, info dict)."""
    dt = hyd.timestep_min / 60.0
    info: dict = {"requirement": req.label}
    storm, ratio = design_storm(hyd, ddf, req, dt)
    lag = hyd.lag_hr
    if lag is None:
        if hyd.hydraulic_length_ft and hyd.watershed_slope_pct:
            lag = scs_lag_hr(hyd.hydraulic_length_ft, hyd.curve_number, hyd.watershed_slope_pct)
            info["lag_method"] = "NRCS lag equation (NEH 630 Ch. 15)"
        else:
            raise ValueError("Provide hydrology.lag_hr or hydraulic_length_ft and watershed_slope_pct")
    excess = scs_excess(storm, hyd.curve_number, hyd.initial_abstraction_ratio, hyd.impervious_pct)
    uh = scs_unit_hydrograph(dam.drainage_area_sqmi, lag, dt, hyd.peak_rate_factor)
    q = (runoff_hydrograph(excess, uh) + hyd.baseflow_cfs) * ratio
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
