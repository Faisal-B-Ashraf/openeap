"""Evidence log: every researched fact carries its source URL, the retrieval date, and the
method or verbatim quote that supports it. Proposed changes to the project file are kept
separate and only applied after an engineer signs them off."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from ..plain import write_text

Origin = Literal["official_api", "web", "derived", "user"]


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Fact(BaseModel):
    key: str
    value: Any
    units: str = ""
    source: str
    url: str
    retrieved: str = Field(default_factory=now)
    origin: Origin = "official_api"
    method: str = ""
    quote: str = ""
    note: str = ""

    @property
    def cited(self) -> bool:
        return self.url.startswith(("http://", "https://")) and bool(self.retrieved)


class Proposal(BaseModel):
    id: str
    field: str  # dotted path in project.yaml, e.g. "dam.normal_pool_elev_ft"
    value: Any
    reason: str
    fact_keys: list[str] = Field(default_factory=list)
    proposed_by: str = "openeap"


class EvidenceLog(BaseModel):
    facts: list[Fact] = Field(default_factory=list)
    proposals: list[Proposal] = Field(default_factory=list)
    log: list[str] = Field(default_factory=list)
    collector: int = 0  # research.collect.COLLECTOR_VERSION that wrote the official facts (0 = older than v0.3.3)
    path: Optional[str] = Field(default=None, exclude=True)

    def add(self, **kw) -> Fact:
        f = Fact(**kw)
        # replace an identical key+source fact (re-runs refresh, not duplicate)
        self.facts = [x for x in self.facts if not (x.key == f.key and x.source == f.source and x.origin == f.origin)]
        self.facts.append(f)
        return f

    def note(self, msg: str) -> None:
        self.log.append(f"{now()} {msg}")

    def failed(self) -> dict[str, str]:
        """The steps of the research whose latest attempt found nothing, and why. A step that has found something since is not among them."""
        latest: dict[str, str] = {}
        for m in self.log:
            msg = m.split(" ", 1)[-1]
            for tag in (" failed: ", " ok"):
                if tag in msg and (tag == " failed: " or msg.endswith(tag)):
                    latest[msg.split(tag)[0]] = msg
                    break
        return dict(m.split(" failed: ", 1) for m in latest.values() if " failed: " in m)

    def get(self, key: str) -> list[Fact]:
        return [f for f in self.facts if f.key == key]

    def first(self, key: str, default: Any = None) -> Any:
        fs = self.get(key)
        return fs[0].value if fs else default

    def propose(self, field: str, value: Any, reason: str, fact_keys: list[str], by: str = "openeap") -> Proposal:
        pid = f"research.update.{field}"
        self.proposals = [p for p in self.proposals if p.id != pid]
        p = Proposal(id=pid, field=field, value=value, reason=reason, fact_keys=fact_keys, proposed_by=by)
        self.proposals.append(p)
        return p

    def save(self, path: Optional[str | Path] = None) -> Path:
        p = Path(path or self.path)
        p.parent.mkdir(parents=True, exist_ok=True)
        write_text(p, json.dumps(self.model_dump(), indent=2, default=str))
        self.path = str(p)
        return p

    @classmethod
    def load(cls, path: str | Path) -> "EvidenceLog":
        p = Path(path)
        if not p.exists():
            e = cls()
        else:
            try:
                e = cls.model_validate_json(p.read_text(encoding="utf-8"))
            except ValueError:  # an older OpenEAP was stopped while it wrote it. Put aside, and the research runs again
                p.replace(p.with_name(p.name + ".damaged"))
                e = cls()
            e._drop_obsolete()
        e.path = str(p)
        return e

    def _drop_obsolete(self) -> None:
        """Logs written before v0.3.1 treated the lowest lidar return below the dam as the streambed.
        Lidar sees the tailwater water surface, not the bed, so those values (a lidar 'dam height',
        the streambed-based datum offset and pool depth) are dropped; re-run research to refresh."""
        def bad(f: "Fact") -> bool:
            if not f.source.startswith("USGS 3DEP"):
                return False
            return (f.key in ("dam.height_ft", "dam.streambed_navd88_ft", "reservoir.pool_above_streambed_ft")
                    or (f.key == "project.datum_offset_ft" and "from lidar streambed" in (f.method or "")))
        n = len(self.facts)
        self.facts = [f for f in self.facts if not bad(f)]
        if len(self.facts) < n:
            keys = {f.key for f in self.facts}
            self.proposals = [pr for pr in self.proposals if all(k in keys for k in pr.fact_keys)]
            self.log.append(f"{now()} dropped {n - len(self.facts)} lidar value(s) from an older version that used the "
                            "downstream water surface as the streambed; refresh research")


def set_dotted(data: dict, field: str, value: Any) -> None:
    cur = data
    parts = field.split(".")
    for k in parts[:-1]:
        cur = cur.setdefault(k, {})
    cur[parts[-1]] = value
