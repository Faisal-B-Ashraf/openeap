"""Which of three levels the HEC-RAS model of a project has, so that nobody takes a draft for more than it is.

validated: its river meets the rule against FEMA's published levels (fema_check.Agreement), whatever it was made of. So far only models on FEMA's own cross sections have (docs/hec_models.md).
own: it stands on data that the user gave: surveyed cross sections, a HEC-RAS model, a terrain file, or floods computed elsewhere. Held against FEMA's levels the same way.
screening: all others: OpenEAP made it from public data, lidar above all."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional

from . import own_ground, survey, their_model
from .ras_scene import folder

VALIDATED, OWN, SCREENING = "validated", "own", "screening"
NAMES = {VALIDATED: "Validated model", OWN: "Model on your own data, not validated", SCREENING: "Screening model, not validated"}
MEANS = {
    VALIDATED: "The river in it gives FEMA's published flood levels.",
    OWN: "It uses your survey, your HEC-RAS model or your terrain, and FEMA's levels have not confirmed it.",
    SCREENING: "OpenEAP made it from public data. It serves for a first draft that an engineer reviews.",
}
ROUGHLY = ", against an approximate FEMA study"
IN_1D = ("FEMA made its model for 1D. In 1D OpenEAP takes its cross sections whole, and such a model comes closer to FEMA's levels. For that, answer 1D to the first question of the HEC-RAS list "
         "(openeap models project.yaml --set ras:method=1d) and run HEC-RAS again.")
ONLY = "only from"
UNSEEN_MI, END_MI = 0.5, 0.25  # so far from the ends of the model FEMA's first and last compared section may stand, and so far above its lower end FEMA's own sections may end
FEMAS, YOURS = "fema", "yours"
WHOSE = "whose.json"  # beside the files of a HEC-RAS model that the project took in (their_model.FOLDER)


@dataclass(frozen=True)
class Level:
    key: str
    made_of: str  # in plain words, a full sentence
    approximate: bool = False  # validated against an approximate study of FEMA's only
    miles: Optional[tuple[float, float]] = None  # validated from this mile below the dam to that one only (part)
    tip: str = ""  # for the engineer, and not for the plan: how the model could reach a better level

    @property
    def name(self) -> str:
        if self.key != VALIDATED:
            return NAMES[self.key]
        return NAMES[self.key] + (ROUGHLY if self.approximate else "") + (f", {ONLY} mile {self.miles[0]:.1f} to mile {self.miles[1]:.1f} below the dam, not validated elsewhere" if self.miles else "")

    @property
    def said(self) -> str:
        return f"{self.name}. {self.made_of}"


def short(name: str) -> str:
    """The name of a level in the few words that a map's title block has room for."""
    return f"{NAMES[VALIDATED]}, miles {name.partition(f'{ONLY} mile ')[2].partition(' below')[0].replace('mile ', '')} only" if ONLY in name else name


def keep_whose(run, whose: str, steady: bool = True) -> None:
    """Whose HEC-RAS model the project has just taken in. steady: with the steady flow file that it was made for."""
    (folder(run) / their_model.FOLDER / WHOSE).write_text(json.dumps({"whose": whose, "steady": steady}), encoding="utf-8")


def whose(run) -> str:
    """Whose HEC-RAS model lies in the project: FEMAS, YOURS, or "" where there is none."""
    if not their_model.mark(run):
        return ""
    try:
        return str(json.loads((folder(run) / their_model.FOLDER / WHOSE).read_text(encoding="utf-8"))["whose"])
    except (OSError, ValueError, KeyError):
        return FEMAS  # projects from before there was a choice


def for_unsteady_flow(run) -> bool:
    """Whether the user's own HEC-RAS model in the project came without a steady flow file. Then somebody has made it for unsteady flow, and its lengths and roughness belong to the solver of a dam failure already."""
    try:
        d = json.loads((folder(run) / their_model.FOLDER / WHOSE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return d.get("whose") == YOURS and not d.get("steady", True)


def part(run, R, agreement) -> Optional[tuple[float, float]]:
    """From what mile below the dam to what mile FEMA's levels confirm the model, where that is not all of it. A model on FEMA's sections goes on below their last one on OpenEAP's own, down to the length that the project asks for."""
    miles = [x["river_mile"] for x in agreement.rows]
    last = max((r["river_mile"] for rows in R.scenarios.values() for r in rows), default=0.0)
    theirs = (_theirs(run) or (0.0, last))[1]
    return (min(miles), max(miles)) if min(miles) > UNSEEN_MI or max(miles) < last - UNSEEN_MI or theirs < last - END_MI else None


def _theirs(run) -> Optional[tuple[float, float]]:
    """From what mile to what mile the computed model has the sections of FEMA's own."""
    from . import ras_model

    there = ras_model.last(run).get("fema_miles") if run is not None else None
    return (float(there[0]), float(there[1])) if there else None


def of(run, R, agreement=None) -> Level:
    """R: the results, None before there are any. agreement: with FEMA's levels (fema_check.Agreement), None where nobody knows or it no longer counts."""
    from . import fema_model, hidden_bed
    from . import ras_settings as RS
    from .hms_model import HecError

    tip = ""
    if R is not None and R.meta.get("run_by") != "OpenEAP":
        made, own = "Its floods were computed outside OpenEAP.", True
    else:
        try:
            v = RS.ras(run).values()
        except (HecError, ValueError, KeyError):
            v = {}
        model, ground, cut = whose(run), bool(v) and own_ground.mark(run, v) is not None, bool(v) and survey.mark(run, v) is not None
        land = "your terrain file" if ground else "lidar"
        bed = ", and the riverbed comes from your surveyed cross sections" if cut else " and the riverbed under the water is an estimate" if v.get("river_bed") == hidden_bed.ESTIMATED else " and the riverbed under the water was not measured" if not ground else ""
        own = model == YOURS or ground or cut
        found = fema_model.source(run) if model == FEMAS else None
        study = f" (study {found['case']}, {found['study']})" if found else ""
        there = _theirs(run) if model == FEMAS and R is not None else None
        reach = f", from mile {there[0]:.1f} to mile {there[1]:.1f} below the dam" if there else ", from its first section on"
        made = ({FEMAS: f"The river's cross sections, bridges and roughness come from FEMA's own HEC-RAS model{reach}{study}. The ground {'above, below and' if there else 'above it and'} beside it is {land}.",
                 YOURS: f"The river's cross sections, and the bridges where it has them, come from the model or survey that you gave. The other ground is {land}."}.get(model)
                or f"The ground is {land}{bed}. Bridges have the sizes of the National Bridge Inventory where it knows them and you gave no others.")
        if v.get("method") == "2d" and model in (FEMAS, YOURS):  # their_model.into_ground, crossings
            theirs, tip = (f"FEMA's own HEC-RAS model{study}", IN_1D) if model == FEMAS else ("the model or survey that you gave", "")
            made = f"The river's channel with its roughness, and the bridges and culverts under the road banks, come from {theirs}. The ground beside the channel is {land}."
    yes = agreement is not None and agreement.validated
    return Level(VALIDATED if yes else OWN if own else SCREENING, made, yes and getattr(agreement, "approximate", False), part(run, R, agreement) if yes and R is not None else None,
                 "" if yes else tip)


def last(run) -> Optional[str]:
    """The name of the level that the last look at the results gave (pipeline.stage_hydraulics). None: no results yet."""
    return run.record.get("ras.model_level")
