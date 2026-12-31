"""The level of the reservoir from which a sunny-day failure starts.

FEMA P-946 takes the normal pool unless something speaks against it. Where a dam stores water, its reservoir stands close below the spillway all year, and the level makes little difference. A dam that
holds back floods keeps a small pool, fills up in a storm, and lets that water go in the days after it. If it fails then, many times more water comes down the valley without any rain. FEMA's Table 6-1
names the crest of the auxiliary spillway as the level that agencies take for that. Which of the two a plan is made for is for the engineer to decide."""

from __future__ import annotations

import re
from typing import Callable, NamedTuple, Optional

from . import breach as br
from .hydrology import Reservoir
from .intake import AT_USUAL, where

REF = "FEMA P-946 (2013), Section 6.1.1 and Table 6-1"
MATTERS = 1.5  # times the flood from the normal pool: from there on the engineer is asked
NORMAL, SPILLWAY = "normal pool", "spillway crest"  # breach.sunny_day_from in project.yaml
_NAMED = re.compile(r"\b(aux|emerg)", re.I)


class Levels(NamedTuple):
    pool: float  # ft, the normal pool
    spillway: float  # ft, the crest of the emergency spillway
    usual: bool  # no record gives that crest: it stands where spillways usually do
    acft: tuple[float, float]  # in the reservoir at the two levels
    cfs: tuple[float, float]  # the quick estimate of the flood at the dam from each

    @property
    def matter(self) -> bool:
        return self.cfs[1] > MATTERS * self.cfs[0]

    def crest(self) -> str:
        return f"the crest of its spillway ({self.spillway:,.1f} ft" + (", where spillways usually stand, because no record gives it)" if self.usual else ")")


def about(cfs: float) -> str:
    """A quick estimate in three figures."""
    return f"{float(f'{cfs:.3g}'):,.0f}"


def emergency(dam, usual: bool = True, below_ft: float = 0.0):
    """The spillway that runs only after a storm: one that is named so, else the lowest whose crest stands above the normal pool. None where there is none that far below the top of the dam.
    usual: also one that OpenEAP has put where spillways usually stand."""
    pool = dam.normal_pool_elev_ft
    above = [o for o in dam.outlets if pool is not None and pool + 0.1 < o.crest_elev_ft < dam.crest - below_ft and (usual or where(o) != AT_USUAL)]
    return min(above, key=lambda o: (not _NAMED.search(o.name or ""), o.crest_elev_ft), default=None)


def peak_cfs(dam, config, res, level: float, own: Optional[Callable] = None) -> float:
    """The quick estimate of the flood when the dam fails with the water at `level`. own: puts the engineer's values into the breach of the formula."""
    bottom = dam.streambed_elev_ft if config.bottom_elev_ft is None else config.bottom_elev_ft
    kind, hw = br.RIGID.get(dam.dam_type), level - bottom
    hb = dam.height_ft if config.bottom_elev_ft is None else dam.crest - bottom
    if hw <= 0 or hb <= 0:
        return 0.0
    if kind:
        e = br.rigid(kind, hb, dam.crest_length_ft)
    else:
        found = br.ensemble(br.BreachInputs("piping", hw, hb, res.elev_storage(level), dam.crest_length_ft))["objects"]
        e = next((x for x in found if x.method == (config.selected_method or "froehlich_2008") and x.bavg_ft is not None and x.tf_hr is not None), found[0])
    if own is not None:
        e = own(e) or e
    return br.simulate_breach(e, res, level, bottom, dam.crest if kind else bottom + 0.5 * hw, **({"dt_s": 3.0, "wall": True} if kind else {})).peak_cfs


def look(dam, config, res=None, own: Optional[Callable] = None) -> Optional[Levels]:
    """The two levels with what the reservoir holds there and the flood that would come from it. None where no spillway stands above the normal pool, or nobody knows how such a dam fails."""
    res = res or Reservoir(dam)
    o = emergency(res.dam)
    if o is None or dam.dam_type == "other":
        return None
    at = (float(res.dam.normal_pool_elev_ft), float(o.crest_elev_ft))
    return Levels(*at, where(o) == AT_USUAL, tuple(float(res.elev_storage(x)) for x in at), tuple(peak_cfs(res.dam, config, res, x, own) for x in at))


def start(dam, config) -> float:
    """The level from which the sunny-day failure starts: the one entered, else the one chosen, else the normal pool."""
    if config.piping_pool_elev_ft is not None:
        return config.piping_pool_elev_ft
    o = emergency(dam) if config.sunny_day_from == SPILLWAY else None
    return dam.normal_pool_elev_ft if o is None else o.crest_elev_ft


def calm(record) -> tuple[Optional[float], Optional[float]]:
    """The level of the reservoir before anything happens on the sunny day, and the acre-feet above the bottom of the breach at it. The dam fails from there, but for one case: the flood of a dam above it fills the
    reservoir first (hec/dams_above.py). Then the record of the breach is about the fuller reservoir, and these two stand beside it."""
    own = record.get("breach.sunny_day.calm_pool_elev_ft")
    return (own, record.get("breach.sunny_day.calm_acft")) if own is not None else (record.get("breach.sunny_day.failure_pool_elev_ft"), record.get("breach.sunny_day.vw_acft"))


def at(dam, config) -> str:
    """That level in words: what the pool stands at when the dam fails."""
    level = start(dam, config)
    if dam.normal_pool_elev_ft is None or abs(level - dam.normal_pool_elev_ft) < 0.05:
        return "normal pool"
    o = emergency(dam)
    return "the spillway crest" if o is not None and abs(level - o.crest_elev_ft) < 0.05 else f"{level:,.1f} ft"


def words(dam, config) -> str:
    """The same in the name of the failure."""
    what = at(dam, config)
    return "at normal pool" if what == "normal pool" else f"with the pool at {what}"
