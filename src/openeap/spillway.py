"""The spillway as the lidar shows it: the lowest way out of the reservoir over the ground. And where a spillway usually stands.

Two dams in three have the largest discharge of their spillway in the national inventory, one in three has a width, and hardly any the level of the crest. That level decides how high the design flood
stands behind the dam. OpenEAP used to put the crest at the normal pool then, and the water ran off too early.

The lowest way out was held against the crest that follows from the width and the discharge on record at 46 dams where that width can be right: within 5% of the dam's height at 63% of them, within 10% at
93%. At 16 such dams with the finest public lidar (cells of 3 ft) the way out is within a quarter of the width on record at 12 and within one and a half times at all of them. On the national elevation data with its cells of
33 ft narrow channels come out narrower: 0.85 times the record's width in the middle of 30 dams.

At one dam in five it lies at the level of the lake itself: the water runs over it all the time, and that is the crest of the spillway.

Where neither a width on record nor such a channel gives the crest, `usual` puts it where the spillways of embankments stand.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

WEIR = 2.6  # an earth channel as a broad weir, the lower end of HEC's range
CLEAR = 0.05  # a spillway's crest stands at least this share of the room above the lake over the lake, and as much below the top of the dam
LIKE = 3.0  # the channel in the lidar and the discharge on record go together within this factor
# How high the crest of a spillway without gates stands in an embankment, as a share of the dam's height. At 14,600 dams on record the width and the discharge give it: half of them have it between 0.83 and
# 0.94. With this one 85% are within a tenth of the height, with the crest at the normal pool 42%
USUAL = 0.88
PART = 1 / 3  # of the dam's length: one spillway in twenty is longer
PIPE_FT = 5.0  # what would be shorter than this at that height is the inlet of a pipe, and those stand at the normal pool
# A way out that lies farther than this share of the dam's height below its top: 4 of 172. At one of them, West Fork Kickapoo 1 in Wisconsin (WI00418), the flood of August 2018 had cut it into the ground beside the dam
DEEP = 0.4


@dataclass(frozen=True)
class Way:
    """The lowest way out of the reservoir."""

    crest_ft: float  # on the project's datum
    long_ft: float  # of a level weir that lets out as much with the water at the top of the dam
    top_ft: float
    navd88_ft: float
    at: tuple[float, float]  # longitude, latitude
    where: str
    lake: bool = False  # the lake itself runs off there
    deep: bool = False  # it lies far below the top of the dam

    @property
    def passes_cfs(self) -> float:
        return WEIR * self.long_ft * (self.top_ft - self.crest_ft) ** 1.5

    def goes_with(self, cfs: float) -> bool:
        """Whether the discharge on record can be that of this channel."""
        return cfs / LIKE <= self.passes_cfs <= cfs * LIKE

    def says(self) -> str:
        return f"the lowest way out of the reservoir over the ground at {self.crest_ft:,.1f} ft ({self.navd88_ft:,.1f} ft NAVD88), {'the level of the lake itself, ' if self.lake else ''}{self.where}, about as wide as a level weir of {self.long_ft:,.0f} ft"

    @property
    def doubt(self) -> str:
        """What else such a low place can be, or ""."""
        return " So far below the top of the dam it can also be damage, or a gap from work on the dam, that was there on the day of the flight." if self.deep else ""

    @property
    def link(self) -> str:
        """The place on an aerial photo."""
        from .hec.roads import photo

        return photo(*self.at)

    def row(self, name: str = "Spillway") -> dict:
        """The way out as a spillway of the project."""
        return {"name": name, "crest_elev_ft": self.crest_ft, "length_ft": round(self.long_ft, 1), "coefficient": WEIR, "source": f"measured in the USGS 3DEP lidar: {self.says()}"}


def usual(pool: float, bed: float, top: float, flow: float, dam_length: float) -> float:
    """The level of the crest of an embankment's spillway that neither a record nor the lidar gives.

    The normal pool tells little about it: at most dams it stands lower, at the inlet of a pipe that takes the everyday flow, and the storm fills the room up to the spillway. Never below the normal pool,
    and low enough for a spillway of a third of the dam's length to pass the discharge on record. flow: that discharge over the weir's coefficient."""
    at = bed + USUAL * (top - bed)
    if dam_length > 0:
        at = min(at, top - (flow / (PART * dam_length)) ** (2 / 3))
    return max(at, pool)


def passes(outlets, level_ft: float) -> float:
    """What these spillways let out with the water at this level, cfs. outlets: rows of the project."""
    of = lambda o, k: float((o.get(k) if isinstance(o, dict) else getattr(o, k)) or 0.0)  # noqa: E731
    return sum(of(o, "coefficient") * of(o, "length_ft") * max(level_ft - of(o, "crest_elev_ft"), 0.0) ** 1.5 for o in outlets)


def way(ev, dam, offset_ft: Optional[float], that_day: bool = False) -> Optional[Way]:
    """The lowest way out by the research at this dam: a place clearly lower than the top of the dam, or at the level of the lake where the lake itself runs off. None where the lidar shows neither, and where
    the lake runs off that stood below the normal pool that day: nobody knows then what it runs through. dam: anything with the project's dam fields. that_day: as the lake stood on the day of the flight, wherever its
    normal pool is."""
    from .research import reservoir as RS

    v = ev.first(RS.FACT) if ev is not None else None
    w, top = (v or {}).get("way_out") or {}, RS.top_of_dam(dam)
    if not w.get("weir_ft") or top is None or not v.get("lake") or (RS.tie(ev, dam) or (0.0, ""))[1]:  # where the lake ties the levels together the river runs over the dam itself
        return None
    off = float(offset_ft) if offset_ft is not None else v["crest_ft"] - top
    crest, lake = w["ft"] - off, v["water_ft"] - off
    pool = None if that_day else getattr(dam, "normal_pool_elev_ft", None)
    if pool is None and not that_day:
        pool = (RS.low_day(ev, dam) or (None,))[0]
    low = max(lake, float(pool)) if pool is not None else lake
    near = CLEAR * (top - lake)
    runs = crest <= lake + near
    if crest >= top - near or runs and low > lake + near:
        return None
    side, half = "left" if w["along_ft"] > 0 else "right", float(getattr(dam, "crest_length_ft", None) or 0.0) / 2
    beyond = abs(w["along_ft"]) - half
    where = f"about {abs(w['along_ft']):,.0f} ft to the {side} of the dam's middle" + (f", {beyond:,.0f} ft past its end" if half and beyond > 50 else "")
    if abs(w["up_ft"]) > 300:
        where += f" and {abs(w['up_ft']):,.0f} ft {'upstream' if w['up_ft'] > 0 else 'downstream'}"
    crest, level = (low, v["water_ft"]) if runs else (crest, w["ft"])
    deep = not runs and top - crest > DEEP * (top - float(getattr(dam, "streambed_elev_ft", None) or 0.0))
    return Way(round(crest, 1), float(w["weir_ft"]), float(top), float(level), tuple(w["at"]), where, runs, deep)
