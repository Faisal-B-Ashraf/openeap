"""What HEC says is wrong with the HEC-RAS version at hand, as far as it touches this model.

HEC keeps a page of known issues for every version. data/ras_versions.yaml holds the ones that matter for a dam failure model, each with what a
model must have for it to matter, how to get around it and the version that cures it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Iterable, Optional

import yaml

from .finding import Finding


@dataclass(frozen=True)
class Known:
    """One known problem of a version."""
    id: str
    first: str
    last: str
    tells: str
    do: str
    when: tuple[str, ...] = ()
    cured: str = ""  # the first version without it; empty while HEC still works on it
    also: tuple[str, ...] = ()  # other versions that have it
    serious: bool = False  # it can make the answer wrong without a word
    own: str = ""  # how OpenEAP's own models keep clear of it

    def has(self, version: str) -> bool:
        v = key(version)
        return bool(v) and (key(self.first) <= v <= key(self.last) or v in map(key, self.also))


def key(version: str) -> tuple[int, ...]:
    """"HEC-RAS 6.4.1 June 2023", "6.41" and "6.4.1" are one version."""
    m = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", version or "")
    if not m:
        return ()
    a, b, c = int(m.group(1)), m.group(2), m.group(3)
    if c is None and len(b) == 2:  # plan files write 6.31 for 6.3.1, and 6.60 for 6.6
        b, c = b[0], b[1]
    return a, int(b), int(c or 0)


@lru_cache(maxsize=1)
def _data() -> dict:
    return yaml.safe_load(resources.files("openeap.expert").joinpath("data", "ras_versions.yaml").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def issues() -> tuple[Known, ...]:
    return tuple(Known(k, **{a: tuple(b) if isinstance(b, list) else b for a, b in v.items()}) for k, v in _data()["issues"].items())


def newest() -> str:
    return str(_data()["newest"])


def page(version: str) -> str:
    """HEC's page of known issues for this version."""
    return next((u for v, u in _data()["pages"].items() if key(v) == key(version)), "https://www.hec.usace.army.mil/confluence/spaces/RASKI")


def touching(version: str, traits: Iterable[str], ours: bool = True) -> list[Known]:
    """The known problems of this version that touch a model with these traits, the ones that can make its answer wrong first. ours: OpenEAP wrote the model."""
    has = set(traits)
    return sorted((k for k in issues() if k.has(version) and has.issuperset(k.when) and not (ours and k.own)), key=lambda k: not k.serious)


def traits(c) -> set[str]:
    """What a finished model has that some versions have trouble with (case.Case)."""
    return {c.kind, *(c.plan.get("has") or [])}


def expected(kind: str, v: Optional[dict] = None) -> set[str]:
    """The same for a model that OpenEAP is about to write, from its list of variables."""
    v = v or {}
    out = {kind, "breach", "several_plans", "structure_1d" if kind == "1d" else "structure_2d"}
    if kind == "2d":
        out |= {"inflow_2d", *(["adjusting_step"] if v.get("adjust_step") else []), *(["several_cores"] if int(v.get("cores") or 0) != 1 else [])}
        kinds = {str(x) for k, x in v.items() if k.startswith("road_") and k.endswith("_kind") and v.get(k[:-5]) in ("structure", "both")}
        out |= {"bridge_2d"} if "bridge" in kinds else set()
        out |= {"gate_2d", "energy_headwater"} if "gate" in kinds else set()
        out |= {"culvert_2d", "energy_headwater"} if kinds - {"bridge", "gate", "curve", "opening"} else set()
        out |= {"overflow_2d_equation"} if v.get("over_roads") != "weir" else set()  # over the roads that the flood drowns
    return out


def examine(c, ours: bool = True) -> list[Finding]:
    """The finding about the version that a run was made with; none when nothing on HEC's list touches it."""
    v = key(c.program)
    found = touching(c.program, traits(c), ours) if v and c.program.startswith("HEC-RAS") else []
    if not found:
        return []
    name = "HEC-RAS " + ".".join(str(x) for x in (v if v[2] else v[:2]))
    n = len(found)
    return [Finding("old_version", "check" if any(k.serious for k in found) else "note", f"HEC lists {n} problem{'s' if n > 1 else ''} of {name} that touch{'' if n > 1 else 'es'} this model. {found[0].tells}",
                    evidence=[f"{k.tells} {k.do}" + (f" (Cured in {k.cured}.)" if k.cured and k.cured not in k.do else "") for k in found] + [f"HEC's list for this version: {page(c.program)}"],
                    confidence=0.9, source="hec")]


def before(version: str, kind: str, v: Optional[dict] = None) -> list[str]:
    """Lines about the version for the page where the user sees which programs OpenEAP found, before anything runs."""
    if not key(version):
        return []
    out = [f"{k.tells} {k.do}" for k in touching(version, expected(kind, v))]
    if key(version) < key(newest()):
        out.append(f"HEC's newest version is {newest()} (as of {_data()['as_of']}).")
    return out
