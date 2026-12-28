"""What a look-up could not find because one of its steps failed, and what the plan lacks for it.

A fact that is missing for that reason is not known. That is another thing than "there is none", and everything that reads the facts has to say which of the two it is."""

from __future__ import annotations

import re

from .. import net
from ..plain import in_a_row

# what the plan lacks while a step of the look-up (collect.STEPS) has failed
LACKS = {
    "NID inventory": "The project's numbers are not held against the ones in the inventory.",
    "Other dams and dikes at the same reservoir (NID)": "Nobody knows whether another dam or dike holds the same reservoir. Its failure would flood other people than this plan names.",
    "The drainage area on record against the streams near the dam (NHDPlus)": "Nothing shows yet that the stream which OpenEAP follows has the drainage area on record.",
    "The dam's place (USGS 3DEP lidar)": "The lidar does not confirm where the dam stands, so everything rests on the point given for it.",
    "USGS NLDI flow path": "The way of a flood below the dam is not known, so the roads, the homes, the other dams and the side streams there are missing, and HEC-RAS has no river to model.",
    "The dam's own stream and watershed (USGS 3DEP lidar)": "If the dam stands on a small stream that the national map lacks, OpenEAP does not know it.",
    "Whether the mapped stream ends on dry land, and where a flood goes from there (NHDPlus, lidar)": "The stream on the map ends before the reach does, and where a flood goes from there is not known.",
    "Dams on the mainstem (up/downstream)": "Other dams on the river may be missing.",
    "USGS gages downstream": "Whether there is a stream gage below the dam is not known.",
    "Drainage area from NHDPlus basin": "The drainage area is not held against the map's, and dams on the side streams above this one may be missing.",
    "Watershed length and land slope (for the lag time)": "Setup asks for what the lag time needs.",
    "Curve number from land cover and soils (MRLC NLCD, NRCS SSURGO)": "Setup asks for the curve number.",
    "3DEP lidar crest, toe and pool": "The levels of the project are not tied to the lidar's.",
    "Reservoir's volume by level (USGS 3DEP lidar)": "The water behind the dam at each level follows from the volumes on record alone.",
    "FEMA effective study and 1% profile": "Whether FEMA has a flood study here to hold the model against is not known.",
    "FEMA flood zone at downstream locations": "FEMA's flood zones at the places below the dam are missing.",
    "Side streams below the dam (NHDPlus)": "The water of the side streams below the dam is missing, so the storm floods come out too low there. Whether the river ends in the sea or in a lake is not known either.",
    "Where the stream comes out into open tidal water (lidar, NOAA)": "Where the river comes out into open tidal water is not known, so the model follows its line on the map to the end.",
    "High tide where the river reaches the sea (NOAA)": "The level of the sea at the river's mouth is not known.",
    "Whether the river runs into one of the Great Lakes (lidar, Corps of Engineers)": "Whether the river runs into one of the Great Lakes is not known, nor the level of the lake.",
    "Sizeable dams up- and downstream (NID)": "Nobody knows whether another dam on the river could fail together with this one, so OpenEAP can't ask about it.",
    "Downstream locations (roads, buildings, facilities)": "The plan lacks places that the flood reaches.",
    "Homes and road access around the flood": "The plan does not say which homes the flood reaches or cuts off.",
}
# the step that finds a fact
FOUND_BY = {
    "watershed.downstream_dams": "Dams on the mainstem (up/downstream)", "watershed.upstream_dams": "Dams on the mainstem (up/downstream)",
    "watershed.cascade_downstream": "Sizeable dams up- and downstream (NID)", "watershed.cascade_upstream": "Sizeable dams up- and downstream (NID)",
    "downstream.side_streams": "Side streams below the dam (NHDPlus)", "downstream.road_crossings": "Downstream locations (roads, buildings, facilities)",
    "downstream.buildings": "Downstream locations (roads, buildings, facilities)", "downstream.screening_flood": "Downstream locations (roads, buildings, facilities)",
    "downstream.footprints": "Homes and road access around the flood", "watershed.downstream_flowline": "USGS NLDI flow path",
}
WAITS = ("needs the stream at the dam", "needs the NHDPlus", "needs the NLDI flow path", "needs the screening corridor", "needs the dam's place")  # said by a step that had nothing to go on because one before it failed
AGAIN = "Look it up again later, with \"Refresh research\" in the guided setup or `openeap research`."


def further(miles: float) -> str:
    """How a user gets OpenEAP to look further down the river than these miles."""
    return f"on the setup page under \"How far down the river to look\", or with `openeap research <project file> --miles {min(miles + 10.0, 100.0):g}`"


def why(ev, fact: str) -> str:
    """Why nobody knows this fact: what the step that finds it said when it failed. "" where the fact is on file, and where the step went through and so found that there is none."""
    return "" if ev is None or ev.get(fact) else ev.failed().get(FOUND_BY[fact], "")


def places_missing(ev) -> str:
    """In words, which places that the flood reaches are missing on the list because their look-up failed. The step can fail for a part of them only, and the tax parcels are none of them."""
    said = "" if ev is None else ev.failed().get("Downstream locations (roads, buildings, facilities)", "")
    some = re.findall(r"(?:^|; )(the [a-z, ]+?) are missing, ", said)
    lost = [x for x in some if x != "the tax parcels"]
    return f"{in_a_row(lost)} are missing, because their look-up failed" if lost else "the look-up of the places below the dam failed" if said and not some else ""


def homes_missing(ev) -> bool:
    """Whether nobody knows which homes the flood reaches, because the look-up of the buildings and roads around it failed."""
    return bool(why(ev, "downstream.footprints"))


def own(failed: dict[str, str]) -> dict[str, str]:
    """The failed steps without those that only had nothing to go on because one before them failed."""
    return {step: reason for step, reason in failed.items() if not reason.startswith(WAITS)} or failed


def text(ev) -> str:
    """What was not found and why, and what the plan lacks for it. "" where every step went through."""
    failed = ev.failed()
    if not failed:
        return ""
    first = own(failed)
    later = [step for step in failed if step not in first]
    said = "Not found in the research: " + "; ".join(first) + ". " + _reasons(first)
    said += f" These had nothing to go on then: {'; '.join(later)}." if later else ""
    said += " What that means: " + " ".join(LACKS[step] for step in first if step in LACKS) if any(step in LACKS for step in first) else ""
    return said + (" " + AGAIN if any(map(net.unanswered, first.values())) else "")


def _reasons(failed: dict[str, str]) -> str:
    """Why steps failed, each reason said once."""
    by: dict[str, list[str]] = {}
    for step, reason in failed.items():
        by.setdefault(reason.rstrip("."), []).append(step)
    return " ".join(f"{'; '.join(steps)}: {reason}." if len(by) > 1 else f"{reason[:1].upper()}{reason[1:]}." for reason, steps in by.items())


def unanswered(ev) -> str:
    """For the setup page, as Markdown: the steps that found nothing because a public service did not answer, until a look-up goes through. "" where there are none."""
    first = {step: reason for step, reason in own(ev.failed()).items() if net.unanswered(reason)} if ev is not None else {}
    if not first:
        return ""
    return "\n".join(["**Not known yet, because a public service did not answer at the last look-up:**", *(f"- {step}{': ' + LACKS[step] if step in LACKS else ''}" for step in first), "",
                      f"{_reasons(first)} \"Refresh research\" looks it up again. What was found so far stays."])
