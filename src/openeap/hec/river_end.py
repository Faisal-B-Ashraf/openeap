"""Where the river below the dam ends: in the sea, in one of the Great Lakes, or in a lake without an outlet. There is nothing further down to model. Or where the dam's stream comes out into open tidal water, as
a creek does that runs into the Hudson: the sea lies 30 miles further down there, but the tide sets the level already.

FEMA P-946 (section 8.1.1) ends the study of a breach flood where it enters a bay or the ocean, or where a large reservoir holds it. There the open water sets the level, not the river's slope: HEC's Hydraulic
Reference Manual gives a stage hydrograph as the boundary of a stream that flows into an estuary or bay, or into a lake of known level. OpenEAP holds the sea at high tide through the whole run, and a Great Lake
at its ordinary high water mark. A storm that comes in from the sea can stand much higher, and that is another study.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..research.overland import HOLLOW, LAKE
from . import large_river

NEAR_MI = 0.15
ROOM_CFS_FT = 10.0  # what a foot of the width of open tidal water takes in. The tide itself moves that much twice a day: a current of 1 to 2 ft/s in water 5 to 10 ft deep


@dataclass(frozen=True)
class RiverEnd:
    mile: float  # below the dam
    tidal_from: Optional[float] = None  # how far up the tide comes; None: the river does not end in the sea
    level_ft: Optional[float] = None  # how high the open water there stands without any flood, NAVD88: the sea at mean higher high water, a Great Lake at its ordinary high water mark
    about: str = ""  # the tide station, and the highest water on record there; or the lake
    in_reach: bool = True  # the mapped line that the research followed goes down to it
    lake: str = ""  # the one of the Great Lakes that the river runs into, or the lake or low ground that takes in the whole flood (research.overland)
    wide_ft: float = 0.0  # open tidal water, far above the sea: how wide it is there at least
    river: str = ""  # and the river that it belongs to, as the map writes it. Empty where the stream itself widens
    breach_cfs: float = 0.0  # what is left of the breach flood there on paper
    open_from: Optional[float] = None  # where the stream comes out into open tidal water, also where that has no room for the flood

    @property
    def sea(self) -> bool:
        return self.tidal_from is not None

    @property
    def takes_all(self) -> bool:
        """A lake or low ground that the lidar shows to have room for the whole flood. Its level is the one that it would have with all of that in it."""
        return self.lake in (LAKE, HOLLOW)

    @property
    def water(self) -> str:
        """The open water that it runs into, as in a sentence. Empty where the stream map does not say what the river ends in."""
        return (f"the tidal {self.river}" if self.river else "open tidal water") if self.wide_ft else "the sea" if self.sea else self.lake

    @property
    def says(self) -> str:
        return f"{'comes out into' if self.wide_ft else 'runs into' if self.takes_all else 'reaches'} {self.water}" if self.water else "ends on the national map (in a lake without an outlet, in one of the Great Lakes, or where it sinks into the ground)"

    @property
    def fema(self) -> str:
        """Why the study may end there. Empty where nobody knows what the river ends in."""
        return "" if not self.water else f"FEMA P-946 ends the study where the flood enters {'a bay or the ocean' if self.sea and not self.wide_ft else 'water that is large enough to hold it'}."

    @property
    def holds_cfs(self) -> float:
        """The largest flood that the open tidal water there is sure to take in without rising much."""
        return ROOM_CFS_FT * self.wide_ft

    def ends(self, mile: float) -> bool:
        """Whether a model whose last section lies at this river mile goes down to the end of the river."""
        return self.in_reach and mile >= self.mile - NEAR_MI

    def tidal(self, mile: float) -> bool:
        return self.sea and mile >= self.tidal_from

    def open(self, mile: float) -> bool:
        """Whether that place lies in open tidal water."""
        return self.open_from is not None and mile >= self.open_from - NEAR_MI


def of(run) -> Optional[RiverEnd]:
    """What the project's research found, or None where the river goes on beyond the reach."""
    ev = run.evidence()
    end = ev.first("downstream.river_end") if ev is not None else None
    if not end:
        return None
    sea = end.get("tidal_from_mile") is not None
    found = (ev.get(f"downstream.{'high_tide' if sea else 'lake_level'}_navd88_ft") or [None])[-1]
    level, about = (float(found.value), found.note or "") if found is not None else (None, "")
    water = (ev.first("downstream.open_water") if sea else None) or {}
    own = RiverEnd(float(end["river_mile"]), end.get("tidal_from_mile"), level, about, bool(end.get("in_reach", True)), "" if sea else about.split(":")[0], open_from=water.get("river_mile"))
    there = with_room(water.get("widths") or [], (ev.first("downstream.screening_flood") or {}).get("sections") or [])
    if there is None or own.in_reach and there[0] > own.mile - 0.5:
        return own
    mile, wide, left = there
    return RiverEnd(mile, own.tidal_from, level, about, wide_ft=wide, river=water.get("name") or "", breach_cfs=left, open_from=own.open_from)


def with_room(widths: list, sections: list[dict]) -> Optional[tuple[float, float, float]]:
    """The first place in the open tidal water that is wide enough for what is left of the breach flood on paper, moved down to the next section of the screening flood: its river mile, how wide the water is there, and
    what is left of the flood. widths: [[river mile, ft], ...]"""
    at = [float(x["river_mile"]) for x in sections]
    for mile, wide in widths:
        if len(at) < 3 or mile > at[-1] + 0.05:
            return None
        left = float(np.interp(mile, at, [large_river.left(x) for x in sections]))
        if left <= ROOM_CFS_FT * wide:
            return max(next((m for m in at if m >= mile - 0.05), at[-1]), at[1]), float(wide), left
    return None
