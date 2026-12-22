"""Which inundation limits an EAP must map, by regulator and hazard class (config/map_scenarios.yaml)."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Optional

import yaml

from ..states import code


@lru_cache(maxsize=1)
def config() -> dict:
    return yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "map_scenarios.yaml").read_text())


def scenario(sid: str) -> dict:
    """label, legend, plan, color, style for a scenario id (an unknown id gets a plain grey line)."""
    s = config()["scenarios"].get(sid)
    return dict(s) if s else {"label": sid, "legend": f"{sid.upper()} LIMIT", "plan": "", "color": "#bdbdbd",
                              "style": "solid"}


@dataclass
class Rule:
    id: str
    name: str
    source: str
    url: str
    hazard_class: str
    required: list[str]
    optional: list[str] = field(default_factory=list)
    ref: str = ""
    merge: str = ""
    gis: dict = field(default_factory=dict)
    picked_by: str = ""  # how the rule was chosen: state, project setting, or default
    class_name: str = ""  # the hazard class in the regulator's words (NY: Class C (high hazard))
    overridden: bool = False  # the project lists its own scenarios

    @property
    def all(self) -> list[str]:
        return self.required + [s for s in self.optional if s not in self.required]

    def describe(self) -> str:
        names = ", ".join(scenario(s)["label"] for s in self.required)
        return f"{self.name}, {self.class_name}: {names} ({self.source}; {' '.join(self.ref.split())})"


def _hazard(project) -> str:
    h = project.dam.hazard_class
    return str(getattr(h, "value", h) or "High")


def rule_for(project) -> Rule:
    """The rule for this dam: mapping.rule if set, else the dam's state, else the federal default."""
    cfg = config()["rules"]
    mp = getattr(project, "mapping", None)
    want = (getattr(mp, "rule", None) or "auto").strip().lower()
    st = code(project.dam.state)
    if want != "auto" and want in cfg:
        rid, how = want, "set in project.yaml (mapping.rule)"
    else:
        rid = next((k for k, v in cfg.items() if st and st in (v.get("states") or [])), "federal")
        how = f"the dam's state ({project.dam.state})" if rid != "federal" else (
            f"no state rule loaded for {project.dam.state or 'this state'}: federal default")
    r = cfg[rid]
    hz = _hazard(project)
    cls = (r.get("classes") or {}).get(hz) or (r.get("classes") or {}).get("*")
    if cls is None:  # the state's EAP rules do not cover this class: fall back to the federal default
        fed = cfg["federal"]["classes"]["*"]
        cls = {**fed, "ref": f"{r['name']} gives no EAP mapping rule for {hz} hazard dams; federal default: " + fed["ref"]}
    rule = Rule(rid, r["name"], r["source"], r.get("url", ""), hz, list(cls["required"]), list(cls.get("optional") or []),
                cls.get("ref", ""), cls.get("merge", ""), dict(r.get("gis") or {}), how,
                (r.get("class_names") or {}).get(hz) or f"{hz.lower()} hazard")
    own = getattr(mp, "scenarios", None)
    if own:
        rule.required, rule.optional, rule.overridden = list(own), [s for s in rule.all if s not in own], True
    return rule
