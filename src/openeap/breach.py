"""Embankment breach parameters and peak breach outflow.

Every method returns its inputs, outputs and citation so the gate layer and the
calculation record can show exactly where a number came from.

References
  Froehlich, D.C. (2008). Embankment dam breach parameters and their uncertainties.
      J. Hydraul. Eng. 134(12). Bavg = 0.27 Ko Vw^(1/3) hb ; tf = 63.2 sqrt(Vw / (g hb^2)) [SI, s]
      Ko = 1.3 overtopping, 1.0 other ; side slope z = 1.0 overtopping, 0.7 other.
  Froehlich, D.C. (1995b). Embankment dam breach parameters revisited. Proc. ASCE Water Resources Eng.
      Bavg = 0.1803 Ko Vw^0.32 hb^0.19 [m] ; tf = 0.00254 Vw^0.53 hb^-0.90 [hr] ; Ko = 1.4 overtopping.
  Froehlich, D.C. (1995a). Peak outflow from breached embankment dam. J. Water Res. Plan. Mgmt 121(1).
      Qp = 0.607 Vw^0.295 hw^1.24 [SI]
  MacDonald, T.C. & Langridge-Monopolis, J. (1984). Breaching characteristics of dam failures.
      J. Hydraul. Eng. 110(5). Ver = 0.0261 (Vw hw)^0.769 [m3] ; tf = 0.0179 Ver^0.364 [hr] ;
      Qp = 1.154 (Vw hw)^0.412 [SI]
  Von Thun, J.L. & Gillette, D.R. (1990). Guidance on breach parameters. USBR internal memo.
      B = 2.5 hw + Cb [m] ; tf = 0.020 hw + 0.25 (erosion resistant) or 0.015 hw (easily erodible) [hr]
  USBR (1982). Guidelines for defining inundated areas downstream from Bureau of Reclamation dams.
      Qp = 19.1 hw^1.85 [SI]
  Wahl, T.L. (1998). Prediction of embankment dam breach parameters. USBR DSO-98-004 (summary of all of the above).
  Fread, D.C. (1988). The NWS DAMBRK model. Breach weir: Q = 3.1 b H^1.5 + 2.45 z H^2.5 [ft, cfs].
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from statistics import median
from typing import Literal, Optional

import numpy as np

from .plain import figures
from .units import ACRE_TO_SQFT, acft_to_m3, cms_to_cfs, ft_to_m, m_to_ft, G_SI

Mode = Literal["overtopping", "piping"]


@dataclass
class BreachInputs:
    mode: Mode
    hw_ft: float  # depth of water above breach invert at failure
    hb_ft: float  # breach height
    vw_acft: float  # reservoir volume above breach invert at failure
    crest_length_ft: float
    erodible: bool = True


@dataclass
class BreachEstimate:
    method: str
    bavg_ft: Optional[float]
    z: Optional[float]
    tf_hr: Optional[float]
    reference: str
    notes: str = ""
    fitted: str = ""  # how the shape was made to fit on the dam

    @property
    def bottom_width_ft(self) -> Optional[float]:
        if self.bavg_ft is None or self.z is None:
            return None
        return self.bavg_ft - self.z * self._hb

    _hb: float = field(default=0.0, repr=False)

    def as_dict(self) -> dict:
        d = asdict(self)
        d.pop("_hb", None)
        d["bottom_width_ft"] = self.bottom_width_ft
        return d


# Dam heights (ft) and volumes behind them (acre-ft) of the failed dams each set of formulas was fitted to
FITTED_TO = {"froehlich_2008": ((10, 305), (11.3, 535_000)), "froehlich_1995": ((12, 305), (11, 535_000)),
             "macdonald_1984": ((14, 305), (3, 535_000)), "von_thun_1990": ((12, 305), (22, 535_000))}
FITTED_TO_REF = "HEC-RAS Hydraulic Reference Manual, Performing a Dam Break Study with HEC-RAS"


def beyond_data(x: BreachInputs, method: str) -> str:
    """'' where the dam lies within the failed dams behind the formula, else what does not."""
    if method not in FITTED_TO:
        return ""
    (h0, h1), (v0, v1) = FITTED_TO[method]
    out = []
    if not h0 <= x.hb_ft <= h1:
        out.append(f"the breach is {x.hb_ft:.0f} ft high, and those dams were {h0} to {h1} ft")
    if not v0 <= x.vw_acft <= v1:
        out.append(f"the reservoir holds {figures(x.vw_acft)} acre-ft at the failure, and theirs held {v0:g} to {v1:,} acre-ft")
    return "; ".join(out)


NARROWEST = 1 / 3  # a breach is at least this share of its average width wide at its bottom


def give_a_bottom(e: BreachEstimate) -> bool:
    """Steeper sides for a breach that would have hardly any bottom: the formulas give an average width and side slopes, and where a small reservoir stands behind a high dam the slopes alone
    can take up all of that width. The average width stays. While a dam is piping, HEC-RAS lets water through the hole only over the width of the breach's bottom (seen in 6.6): none through
    a V, until its roof falls in and the whole flood comes at once. Says whether the sides had to change."""
    steepest = math.floor(100 * (1 - NARROWEST) * e.bavg_ft / e._hb) / 100
    if e.z <= steepest:
        return False
    e.z = steepest
    return True


def fit_on_dam(e: BreachEstimate, crest_length_ft: float) -> BreachEstimate:
    """A shape that can be: no wider at its top than the dam is long, and with a bottom."""
    if e.bavg_ft is None or e.z is None or e._hb <= 0:
        return e
    hb, was, said = e._hb, e.bavg_ft, []
    if was + e.z * hb > crest_length_ft:
        e.bavg_ft = max(crest_length_ft - e.z * hb, crest_length_ft / 2)
        said.append(f"The formula gives an average width of {was:.0f} ft, {was + e.z * hb:.0f} ft at the top. The dam is {crest_length_ft:.0f} ft long, so the breach is held to that")
    z, left = e.z, e.bavg_ft - e.z * hb
    if give_a_bottom(e):
        said.append(f"With side slopes of {z:g}:1 over {hb:.0f} ft, an average width of {e.bavg_ft:.0f} ft has {'no bottom' if left < 0.5 else f'only {left:.0f} ft at the bottom'}. The breach keeps that average width with "
                    f"steeper sides: {e.bottom_width_ft:.1f} ft at the bottom, side slopes {e.z:g}:1. HEC-RAS lets water through a piping hole only over its bottom width")
    if said:
        e.fitted = ". ".join(said) + "."
    return e


def froehlich_2008(x: BreachInputs) -> BreachEstimate:
    vw, hb = acft_to_m3(x.vw_acft), ft_to_m(x.hb_ft)
    ko = 1.3 if x.mode == "overtopping" else 1.0
    b = 0.27 * ko * vw ** (1 / 3)
    tf = 63.2 * math.sqrt(vw / (G_SI * hb**2)) / 3600.0
    z = 1.0 if x.mode == "overtopping" else 0.7
    e = BreachEstimate("froehlich_2008", m_to_ft(b), z, tf, "Froehlich (2008), J. Hydraul. Eng. 134(12)")
    e._hb = x.hb_ft
    return e


def froehlich_1995(x: BreachInputs) -> BreachEstimate:
    vw, hb = acft_to_m3(x.vw_acft), ft_to_m(x.hb_ft)
    ko = 1.4 if x.mode == "overtopping" else 1.0
    b = 0.1803 * ko * vw**0.32 * hb**0.19
    tf = 0.00254 * vw**0.53 * hb**-0.90
    z = 1.4 if x.mode == "overtopping" else 0.9
    e = BreachEstimate("froehlich_1995", m_to_ft(b), z, tf, "Froehlich (1995b); Wahl (1998) Table 2")
    e._hb = x.hb_ft
    return e


def macdonald_1984(x: BreachInputs) -> BreachEstimate:
    vw, hw = acft_to_m3(x.vw_acft), ft_to_m(x.hw_ft)
    ver = 0.0261 * (vw * hw) ** 0.769
    tf = 0.0179 * ver**0.364
    e = BreachEstimate(
        "macdonald_1984", None, 0.5, tf,
        "MacDonald & Langridge-Monopolis (1984), J. Hydraul. Eng. 110(5)",
        notes=f"eroded volume {ver:,.0f} m3; width needs embankment geometry, failure time only",
    )
    e._hb = x.hb_ft
    return e


def von_thun_1990(x: BreachInputs) -> BreachEstimate:
    hw = ft_to_m(x.hw_ft)
    vw = acft_to_m3(x.vw_acft)
    if vw < 1.23e6:
        cb = 6.1
    elif vw < 6.17e6:
        cb = 18.3
    elif vw < 1.23e7:
        cb = 42.7
    else:
        cb = 54.9
    b = 2.5 * hw + cb
    tf = 0.015 * hw if x.erodible else 0.020 * hw + 0.25
    e = BreachEstimate(
        "von_thun_1990", m_to_ft(b), 1.0, tf,
        "Von Thun & Gillette (1990); Wahl (1998) Table 2",
        notes=("easily erodible" if x.erodible else "erosion resistant") + f", Cb = {cb} m",
    )
    e._hb = x.hb_ft
    return e


METHODS = {f.__name__: f for f in (froehlich_2008, froehlich_1995, macdonald_1984, von_thun_1990)}

# Dams that do not wash away: blocks, slabs or the whole wall give way within minutes. How much of the dam goes no formula tells, so the suggestion is the wide, fast end of the ranges
# that the agencies give.
RIGID = {"concrete_gravity": "blocks", "masonry": "blocks", "buttress": "blocks", "concrete_arch": "arch", "timber_crib": "crib"}
AGENCY = "agency_ranges"
AGENCY_REF = "FERC Engineering Guidelines Ch. 2, Appendix II-A, Table 1; HEC-RAS Hydraulic Reference Manual, Estimating Breach Parameters; FEMA P-946 (2013), Section 9.2.2"


def rigid(kind: str, height_ft: float, crest_length_ft: float) -> BreachEstimate:
    """The breach of a concrete, masonry or timber dam. kind: a value of RIGID."""
    width, z, what = {
        "blocks": (0.5 * crest_length_ft, 0.0, "half the length of the dam"),
        "arch": (0.8 * crest_length_ft, 0.2 * crest_length_ft / height_ft, "the whole dam, as long as its crest at the top and 0.8 of that on average, because the valley narrows below"),
        "crib": (min(4.0 * height_ft, crest_length_ft), 0.0, "four times the height of the dam"),
    }[kind]
    e = BreachEstimate(AGENCY, width, round(z, 2), 0.1, AGENCY_REF, f"{what}, in 0.1 hour")
    e._hb = height_ft
    return e


def rigid_kind(word: Optional[str]) -> Optional[str]:
    """How a dam fails that is of this kind in the National Inventory of Dams' words or in OpenEAP's: a value of RIGID, or None for an embankment, an unusual kind or none given."""
    from .data.nid import OPENEAP_DAM_TYPE

    said = str(word or "").strip().lower()
    return RIGID.get({k.lower(): v for k, v in OPENEAP_DAM_TYPE.items()}.get(said, said))


def milder(kind: str, e: BreachEstimate) -> list[tuple[str, BreachEstimate]]:
    """What else is within the ranges, for the engineer to weigh: [(in words, breach)]. An arch goes as a whole and at once."""
    if kind == "arch":
        return []
    share = "a quarter of the length" if kind == "blocks" else "twice the height"
    return [(f"{share} in 0.1 hour", replace(e, bavg_ft=e.bavg_ft / 2)), (f"the same width in {'0.3' if kind == 'blocks' else '0.5'} hours", replace(e, tf_hr=0.3 if kind == "blocks" else 0.5))]


def smpdbk_peak_cfs(width_ft: float, hours: float, head_ft: float, acres: float) -> float:
    """The peak by the National Weather Service's simplified dam break equation: a weir as wide as the breach, under a pool that falls while it opens."""
    c = 23.4 * acres / width_ft
    return 3.1 * width_ft * (c / (hours + c / math.sqrt(head_ft))) ** 3


SMPDBK_REF = "Wetmore and Fread (1984); Colorado Division of Water Resources, Guidelines for Dam Breach Analysis (2010), Section 7.2.1"
NAMES = {"froehlich_2008": "Froehlich (2008)", "froehlich_1995": "Froehlich (1995)", "macdonald_1984": "MacDonald and Langridge-Monopolis (1984)", "von_thun_1990": "Von Thun and Gillette (1990)",
         AGENCY: "FERC's ranges for concrete, masonry and timber"}


def peak_flow_regressions(x: BreachInputs) -> dict[str, dict]:
    vw, hw = acft_to_m3(x.vw_acft), ft_to_m(x.hw_ft)
    out = {
        "froehlich_1995a": (0.607 * vw**0.295 * hw**1.24, "Froehlich (1995a)"),
        "macdonald_1984": (1.154 * (vw * hw) ** 0.412, "MacDonald & Langridge-Monopolis (1984)"),
        "usbr_1982": (19.1 * hw**1.85, "USBR (1982)"),
    }
    return {k: {"qp_cfs": cms_to_cfs(v), "reference": r} for k, (v, r) in out.items()}


@dataclass
class BreachHydrograph:
    t_hr: np.ndarray
    q_cfs: np.ndarray
    pool_elev: np.ndarray
    peak_cfs: float
    time_to_peak_hr: float
    volume_acft: float


def simulate_breach(
    est: BreachEstimate,
    res,  # hydrology.Reservoir
    failure_elev: float,
    invert_elev: float,
    initiation_elev: float,
    inflow_cfs: float = 0.0,
    dt_s: float = 10.0,
    t_max_hr: float = 12.0,
    wall: bool = False,
) -> BreachHydrograph:
    """Screening breach hydrograph: breach bottom erodes linearly from `initiation_elev`
    to `invert_elev` over tf while the width grows to its final value; outflow by the
    DAMBRK broad-crested breach weir; the pool draws down by level-pool continuity.
    This is an independent check on HEC-RAS, not a replacement for it.

    wall: the dam loses a block down to its foot and then the blocks beside it. HEC-RAS opens a
    breach that is wider than deep the same way, at one pace downward and sideways."""
    if est.bavg_ft is None or est.tf_hr is None:
        raise ValueError(f"{est.method} does not give a full breach geometry")
    z = est.z or 0.0
    b_final = max(est.bavg_ft - z * (est._hb or failure_elev - invert_elev), 0.0)  # the same bottom width as in HEC-RAS
    tf_s = est.tf_hr * 3600.0
    deep = initiation_elev - invert_elev
    pace = max(b_final, deep)
    s = res.elev_storage(failure_elev)
    n = int(t_max_hr * 3600 / dt_s)
    T, Q, H = np.zeros(n), np.zeros(n), np.zeros(n)
    for k in range(n):
        t = k * dt_s
        frac = min(t / tf_s, 1.0)
        bottom = initiation_elev - (min(pace * frac, deep) if wall else deep * frac)
        b = min(pace * frac, b_final) if wall else b_final * frac
        h = res.storage_elev(s)
        head = max(h - bottom, 0.0)
        qb = 3.1 * b * head**1.5 + 2.45 * z * head**2.5
        q = qb + res.outflow(h)
        s = max(s + (inflow_cfs - q) * dt_s / ACRE_TO_SQFT, 0.0)
        T[k], Q[k], H[k] = t / 3600.0, q, h
    i = int(Q.argmax())
    vol = float(np.trapezoid(Q, dx=dt_s) / ACRE_TO_SQFT)
    return BreachHydrograph(T, Q, H, float(Q[i]), float(T[i]), vol)


def ensemble(x: BreachInputs) -> dict:
    ests = [fit_on_dam(f(x), x.crest_length_ft) for f in METHODS.values()]
    widths = [e.bavg_ft for e in ests if e.bavg_ft]
    tfs = [e.tf_hr for e in ests if e.tf_hr]
    return {
        "inputs": asdict(x),
        "estimates": {e.method: e.as_dict() for e in ests},
        "objects": ests,
        "width_median_ft": median(widths),
        "width_spread": max(widths) / min(widths),
        "tf_median_hr": median(tfs),
        "tf_spread": max(tfs) / min(tfs),
        "peak_regressions": peak_flow_regressions(x),
    }
