"""From which level of the reservoir does the sunny-day failure start? Asked where the crest of the spillway gives a much larger flood than the normal pool, as at dams that hold back floods."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Optional

from .. import sunny_day as SD
from ..plain import Said
from ..project import BreachConfig, Dam
from ..research.reservoir import for_floods
from .catalog import Requirement
from .engine import Draft, ItemState, today

PATH = "breach.sunny_day_from"


@lru_cache(maxsize=32)
def _levels(dam: str, breach: str) -> Optional[SD.Levels]:
    try:
        return SD.look(Dam(**json.loads(dam)), BreachConfig(**json.loads(breach)))
    except (Said, ValueError, TypeError, ZeroDivisionError):
        return None  # something about the dam is still missing


def question(draft: Draft) -> list[ItemState]:
    """The question, where the answer changes the flood and nobody has typed a level."""
    said, breach = draft.get(PATH), draft.data.get("breach") or {}
    if breach.get("piping_pool_elev_ft") is not None:
        return []
    v = _levels(json.dumps(draft.data.get("dam") or {}, sort_keys=True, default=str), json.dumps({k: x for k, x in breach.items() if k != "sunny_day_from"}, sort_keys=True, default=str))
    if v is None or not (said or v.matter):
        return []
    at = f"the crest of the spillway, {v.spillway:,.1f} ft"
    req = Requirement(
        path=PATH, group="Breach", kind="pick", need="recommended", label="Which water level does a sunny-day failure start from?", used_by=["breach", "hydraulics", "eap"], choices=["The normal pool", "The crest of the spillway"],
        why=(f"**The normal pool**, {v.pool:,.1f} ft: the reservoir holds {v.acft[0]:,.0f} acre-feet, and a failure sends about {SD.about(v.cfs[0])} cfs down the valley.\n\n"
             f"**{at[0].upper()}{at[1:]}**{' (where spillways usually stand, because no record gives it)' if v.usual else ''}: {v.acft[1]:,.0f} acre-feet and about {SD.about(v.cfs[1])} cfs.\n\n"
             f"{'The inventory names flood control among the purposes of this dam. The' if for_floods(draft.evidence()) else 'This'} reservoir has much room above its normal pool, which fills in a storm. If the dam fails in the days after one, before that water has run off, the larger flood comes without any rain."),
        get=("FEMA takes the normal pool as the default (FEMA P-946, Table 6-1). It names the crest of the auxiliary spillway for an earthquake, as the NRCS does, and asks for more water where the outlet can clog. "
             "The state's dam safety office may have a rule of its own."),
        fallback={"kind": "none", "text": "Until you decide, OpenEAP takes the normal pool, and the gate report keeps the question open."})
    if said:
        return [ItemState(req, "done", req.choices[int(said == SD.SPILLWAY)], draft.sources.get(PATH, "project.yaml"), req.need, f"The sunny-day failure starts from {at if said == SD.SPILLWAY else f'the normal pool, {v.pool:,.1f} ft'}.")]
    return [ItemState(req, "suggested", None, "", req.need, "OpenEAP takes the normal pool until you decide. Which of the two is this plan made for?")]


def answer(draft: Draft, pick: int, why: Optional[str] = None) -> None:
    draft.record(PATH, (SD.NORMAL, SD.SPILLWAY)[pick], f"user: decided in guided setup ({today()})" + (f". {why.strip()}" if why and why.strip() else ""))


def note(draft: Draft) -> str:
    """The reason given with an earlier answer."""
    return draft.sources.get(PATH, "").partition("). ")[2] if draft.get(PATH) else ""
