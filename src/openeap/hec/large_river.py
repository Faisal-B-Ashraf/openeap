"""The large river that the dam's stream runs into: the model may end there, and that river's own flow stays out of it.

FEMA P-946 (sections 6.3 and 8.1.1) follows a breach flood down to the confluence with a large river that has room for it, or to where it stays in the channel, and takes the
two-year flood for what a channel holds. A large river carries several times its mean flow in most years, so ROOM times the mean flow (NHDPlus) is a cautious stand-in for that.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from ..research.tributaries import MAX_STORM_SQMI

ROOM = 2.5


def the(name: Optional[str]) -> str:
    """A river's name in a sentence: the Savannah River, but Salt Creek."""
    if not name or name == "Unnamed tributary":
        return "a larger river"
    return f"the {name}" if name.split()[-1] in ("River", "Fork", "Branch") else name


@dataclass(frozen=True)
class LargeRiver:
    name: str  # as in a sentence: "the Savannah River"
    mile: float  # where the dam's stream runs into it
    end_mi: float  # the first lidar section from there on: a model that ends at the river ends here
    sqmi: float
    mean_cfs: float
    breach_cfs: float  # what is left of the breach flood there on paper

    @property
    def holds_cfs(self) -> float:
        return ROOM * self.mean_cfs

    def ends(self, mile: float) -> bool:
        """Whether a model whose last section lies at this river mile ends at the river."""
        return self.mile - 0.3 <= mile <= self.end_mi + 0.3


def own_flow(stream: dict) -> float:
    """What a side stream brings on a day without a storm. A river larger than the dam's stream brings nothing: the lidar shows the water of that river, not its bed, so its flow is in
    the ground already, and to add it would drown its valley."""
    return 0.0 if stream.get("receiving_river") else float(stream.get("mean_flow_cfs") or 0.0)


def left(x: dict) -> float:
    """What is left of the breach flood on paper at a section of the screening flood, with the dams on the way that fail too."""
    return float(x["breach_cfs"] if x.get("breach_cfs") is not None else x["q_cfs"]) + float(x.get("cascade_cfs") or 0.0)


def find(sections: Sequence[dict], streams: Sequence[dict]) -> Optional[LargeRiver]:
    """The first river below the dam that is too large for OpenEAP to give it a storm and has room for what is left of the breach flood. sections: of the screening flood."""
    at = [float(x["river_mile"]) for x in sections]
    for t in sorted(streams, key=lambda t: float(t.get("river_mile") or 0.0)):
        mile, mean, sqmi = (float(t.get(k) or 0.0) for k in ("river_mile", "mean_flow_cfs", "drainage_area_sqmi"))
        if not t.get("receiving_river") or sqmi < MAX_STORM_SQMI or not len(at) > 2 or not at[0] < mile <= at[-1]:
            continue
        there = float(np.interp(mile, at, [left(x) for x in sections]))
        if there <= ROOM * mean:
            return LargeRiver(the(t.get("name")), mile, max(next(m for m in at if m >= mile), at[1]), sqmi, mean, there)
    return None


def of(run) -> Optional[LargeRiver]:
    """The same from what the project's research found, or None where it found no such river or has not run."""
    ev = run.evidence()
    flood = ev.first("downstream.screening_flood") if ev is not None else None
    return find(flood.get("sections") or [], ev.first("downstream.side_streams") or []) if flood else None
