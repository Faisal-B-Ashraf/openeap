"""The results of another HEC-RAS model in the project (ras_results_dir), beside floods that OpenEAP has computed itself.

The folder wins, because whoever brings in a model wants the plan to rest on it. But OpenEAP computes its own floods in such a project all the same, for half an hour and longer. At the end it said "Done."
and no more, while the plan and the maps went on showing the floods of the folder. The example of Lake Needwood is such a project, and its folder holds made-up numbers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

from ..plain import read_text
from . import ras_model

BUTTON = "Let the plan go by OpenEAP's own floods"


@dataclass(frozen=True)
class Both:
    folder: str  # as the project names it
    there: bool
    made_up: bool  # numbers for a demonstration

    def says(self) -> str:
        if not self.there:
            return (f"This project is set to take its floods from the folder {self.folder}, and that folder is not there. So the plan has no floods, "
                    "although OpenEAP has computed them here with HEC-RAS.")
        what = "It holds made-up numbers for the demonstration" if self.made_up else "It holds the results of another HEC-RAS model, which somebody brought in"
        return f"This project takes its floods from the folder {self.folder}. {what}. The plan and the maps go by that folder, not by the floods that OpenEAP has computed here with HEC-RAS."

    def how(self) -> str:
        return f"To change that, press \u201c{BUTTON}\u201d on the page \u201c2. HEC models\u201d, step 2, or type `openeap models <project file> --own`"


def beside(run) -> Optional[Both]:
    """None where the plan goes by OpenEAP's own floods, or where OpenEAP has none that fit today's inputs."""
    p = run.project
    if not p.ras_results_dir or ras_model.current(run)[0] is None:
        return None
    d = p.path(p.ras_results_dir)
    try:
        meta = yaml.safe_load(read_text(d / "model.yaml"))
    except (OSError, ValueError, yaml.YAMLError):  # the gate says what is wrong with them
        meta = None
    return Both(str(p.ras_results_dir), d.exists(), isinstance(meta, dict) and bool(meta.get("synthetic")))


def take_own(project: Path) -> str:
    """The plan goes by OpenEAP's own floods from now on. The folder stays as it is, and its name can be entered again in guided setup."""
    from ..guide.engine import Draft, del_dotted

    d = Draft.load(project)
    folder = d.get("ras_results_dir")
    if folder is None:
        return "The plan and the maps go by OpenEAP's own floods already."
    del_dotted(d.data, "ras_results_dir")
    d.sources.pop("ras_results_dir", None)
    d.save()
    return f"The plan and the maps go by OpenEAP's own floods now. The files in {folder} stay as they are."
