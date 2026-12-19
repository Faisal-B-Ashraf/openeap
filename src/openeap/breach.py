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
from dataclasses import asdict, dataclass, field
from statistics import median
from typing import Literal, Optional

import numpy as np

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
) -> BreachHydrograph:
    """Screening breach hydrograph: breach bottom erodes linearly from `initiation_elev`
    to `invert_elev` over tf while the width grows to its final value; outflow by the
    DAMBRK broad-crested breach weir; the pool draws down by level-pool continuity.
    This is an independent check on HEC-RAS, not a replacement for it."""
    if est.bavg_ft is None or est.tf_hr is None:
        raise ValueError(f"{est.method} does not give a full breach geometry")
    z = est.z or 0.0
    hb_final = failure_elev - invert_elev
    b_final = max(est.bavg_ft - z * min(hb_final, est._hb or hb_final), 0.0)
    tf_s = est.tf_hr * 3600.0
    s = res.elev_storage(failure_elev)
    n = int(t_max_hr * 3600 / dt_s)
    T, Q, H = np.zeros(n), np.zeros(n), np.zeros(n)
    for k in range(n):
        t = k * dt_s
        frac = min(t / tf_s, 1.0)
        bottom = initiation_elev - (initiation_elev - invert_elev) * frac
        b = b_final * frac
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
    ests = [f(x) for f in METHODS.values()]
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
