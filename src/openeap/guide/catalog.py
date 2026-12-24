"""The requirements catalog: every input OpenEAP needs, why, where to get it, and what
happens without it. Loaded from config/requirements.yaml so engineers can edit it."""

from __future__ import annotations

from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, Field


class Fallback(BaseModel):
    kind: Literal["none", "default", "assume", "compute", "fetch"] = "none"
    value: Any = None
    text: str = ""
    flagged_by: Optional[str] = None
    requires: list[str] = Field(default_factory=list)


class Requirement(BaseModel):
    path: str
    group: str
    label: str
    kind: Literal["text", "number", "integer", "choice", "multichoice", "table", "list", "textlist", "file", "yesno", "pick"]  # pick: one button per choice
    units: str = ""
    range: Optional[tuple[float, float]] = None
    choices: Optional[list[str]] = None
    choices_from: Optional[str] = None
    columns: list[str] = Field(default_factory=list)
    need: Literal["required", "recommended", "optional"] = "optional"
    need_if: dict[str, list[Any]] = Field(default_factory=dict)
    used_by: list[str] = Field(default_factory=list)
    why: str = ""
    get: str = ""
    facts: list[str] = Field(default_factory=list)
    fact_offset: Optional[str] = None
    tolerance: Optional[float] = None
    tolerance_pct: Optional[float] = None
    files: list[str] = Field(default_factory=list)
    fallback: Fallback = Field(default_factory=Fallback)

    def options(self) -> Optional[list[str]]:
        if self.choices_from == "hazard_profiles":
            from ..hydrology import load_profiles

            return [k for k in load_profiles() if k != "state_template"]
        return self.choices


class Catalog(BaseModel):
    groups: list[str]
    items: list[Requirement]

    def get(self, path: str) -> Requirement:
        for r in self.items:
            if r.path == path:
                return r
        raise KeyError(path)


def load_catalog(path: Optional[str | Path] = None) -> Catalog:
    if path:
        return Catalog.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    return _default()


@lru_cache(maxsize=1)
def _default() -> Catalog:
    text = resources.files("openeap.config").joinpath("requirements.yaml").read_text(encoding="utf-8")
    return Catalog.model_validate(yaml.safe_load(text))
