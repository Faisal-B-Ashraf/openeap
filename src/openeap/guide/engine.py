"""Guided setup engine: works out what is still needed, asks for it one item at a time,
and records where every input came from.

It needs no AI. For each input in the catalog it decides one of:

    done          provided, with a recorded source
    confirm       OpenEAP filled it in (a default, or a value with no recorded source); confirm or replace
    conflict      an official source disagrees with the value you have
    suggested     not provided, but research found it in an official source
    missing       not provided and nothing can stand in for it
    pending       not provided; OpenEAP can assume a value, which you confirm once
    assumed       you accepted OpenEAP's assumption
    will_compute  OpenEAP calculates it from other inputs
    will_fetch    OpenEAP downloads it from an official source on the first run
    not_needed    not needed for this dam (e.g. PMP for a low hazard dam)

The web UI, the terminal `openeap setup` and the optional AI helper all drive this engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Optional

import yaml

from .catalog import Catalog, Requirement, load_catalog

_MISSING = object()
ASK = ("missing", "pending", "confirm", "conflict", "suggested")
STAGE_ORDER = ["research", "intake", "hydrology", "breach", "hydraulics", "eap"]
ICONS = {"done": "✅", "assumed": "🟡", "will_compute": "🧮", "will_fetch": "🌐", "confirm": "❔", "conflict": "⚠️",
         "suggested": "💡", "missing": "❌", "pending": "❔", "not_needed": "➖"}


def today() -> str:
    return date.today().isoformat()


def get_dotted(data: dict, path: str, keep_empty_list: bool = False) -> Any:
    cur: Any = data
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return _MISSING
        cur = cur[part]
    if cur is None or cur == "" or (cur == [] and not keep_empty_list):
        return _MISSING
    return cur


def set_dotted(data: dict, path: str, value: Any) -> None:
    parts = path.split(".")
    cur = data
    for part in parts[:-1]:
        if not isinstance(cur.get(part), dict):
            cur[part] = {}
        cur = cur[part]
    cur[parts[-1]] = value


def del_dotted(data: dict, path: str) -> None:
    parts = path.split(".")
    cur = data
    for part in parts[:-1]:
        cur = cur.get(part, {})
        if not isinstance(cur, dict):
            return
    cur.pop(parts[-1], None)


# =============================================================================
# Draft project
# =============================================================================


class Draft:
    """A project.yaml that may still be incomplete."""

    def __init__(self, data: dict, path: Optional[str | Path] = None):
        self.data = data
        self.path = Path(path) if path else None

    # -- creation -------------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path) -> "Draft":
        return cls(yaml.safe_load(Path(path).read_text()) or {}, path)

    @classmethod
    def new(cls, path: str | Path, name: str, latitude: Optional[float] = None, longitude: Optional[float] = None) -> "Draft":
        dam: dict[str, Any] = {"name": name}
        if latitude is not None and longitude is not None:
            dam.update(latitude=latitude, longitude=longitude)
        d = cls({"project": {"name": f"{name} Emergency Action Plan"}, "dam": dam, "input_sources": {}}, path)
        d.sources["project.name"] = "user: entered in guided setup"
        d.sources["dam.name"] = "user: entered in guided setup"
        if "latitude" in dam:
            d.sources["dam.latitude"] = d.sources["dam.longitude"] = "user: entered in guided setup"
        return d

    @classmethod
    def from_nid(cls, path: str | Path, nid_id: str, fetch=None) -> "Draft":
        """Start from the public NID record. Values NID provides are recorded as such; values
        OpenEAP had to derive (the spillway, defaults) are left for the engineer to confirm."""
        from .. import intake
        from ..data import nid

        path = Path(path)
        fetch = fetch or (lambda i: nid.fetch_inventory(i, path.parent / "inputs"))
        inv = fetch(nid_id)
        data, notes = intake.project_from_nid(inv)
        data["hydrology"] = {k: v for k, v in data.get("hydrology", {}).items() if v is not None and k != "curve_number"}
        src = f"nid: National Inventory of Dams {nid_id}, https://nid.sec.usace.army.mil/api/dams/{nid_id}/inventory ({today()})"
        d = cls(data, path)
        d.data["input_sources"] = {}
        for k in nid.to_dam_fields(inv):
            if not k.startswith("_"):
                d.sources[f"dam.{k}"] = src
        words = nid.describe(inv)
        if "dam_type" in data["dam"] and words.get("dam type"):
            d.sources["dam.dam_type"] = (f"nid: National Inventory of Dams {nid_id}, dam type {words['dam type']} "
                                         f"(NID code table d_dam_type) ({today()})")
        if data["dam"].get("outlets"):
            d.sources["dam.outlets"] = "default: " + data["dam"]["outlets"][0]["source"] + " (screening only)"
        d.sources["dam.streambed_elev_ft"] = "default: local datum with streambed = 0 ft"
        d.sources["project.name"] = "named after the dam in the NID record"
        d.data["project"]["notes"] = notes
        return d

    # -- access ---------------------------------------------------------------
    @property
    def sources(self) -> dict[str, str]:
        return self.data.setdefault("input_sources", {})

    @property
    def root(self) -> Path:
        return self.path.parent if self.path else Path.cwd()

    def get(self, path: str, keep_empty_list: bool = False) -> Any:
        v = get_dotted(self.data, path, keep_empty_list)
        return None if v is _MISSING else v

    def record(self, path: str, value: Any, source: str) -> None:
        if value is None:
            del_dotted(self.data, path)
        else:
            set_dotted(self.data, path, value)
        self.sources[path] = source

    def save(self, path: Optional[str | Path] = None) -> Path:
        p = Path(path or self.path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(yaml.safe_dump(self.data, sort_keys=False, allow_unicode=True))
        self.path = p
        return p

    def evidence(self):
        from ..research.evidence import EvidenceLog

        f = self.root / self.data.get("research_dir", "research") / "facts.json"
        return EvidenceLog.load(f) if f.exists() else None

    def validate(self):
        """(Project, []) when complete, else (None, [problems])."""
        from pydantic import ValidationError

        from ..project import Project

        try:
            p = Project.model_validate(self.data)
            p.root = str(self.root.resolve())
            return p, []
        except ValidationError as e:
            return None, [f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}" for err in e.errors()]


# =============================================================================
# Assessment
# =============================================================================


@dataclass
class Suggestion:
    path: str
    value: Any
    source: str
    url: str = ""
    quote: str = ""
    note: str = ""

    def source_text(self) -> str:
        bits = [self.source]
        if self.url:
            bits.append(self.url)
        if self.quote:
            bits.append(f'"{self.quote}"')
        return ", ".join(bits)


@dataclass
class ItemState:
    req: Requirement
    status: str
    value: Any
    source: str
    need: str
    message: str
    suggestions: list[Suggestion] = field(default_factory=list)

    @property
    def ask(self) -> bool:
        if self.status in ("conflict", "suggested"):
            return True
        return self.status in ASK and self.need in ("required", "recommended")

    @property
    def blocks(self) -> bool:
        return self.need == "required" and self.status == "missing"

    @property
    def icon(self) -> str:
        return ICONS[self.status]


def _effective_need(req: Requirement, draft: Draft) -> str:
    for p, allowed in req.need_if.items():
        if draft.get(p) not in allowed:
            return "not_needed"
    return req.need


def _fact_suggestions(req: Requirement, draft: Draft, ev) -> list[Suggestion]:
    if ev is None or not req.facts:
        return []
    out = []
    offset = draft.get(req.fact_offset) if req.fact_offset else None
    if req.fact_offset and offset is None:
        offset = 0.0
    for key in req.facts:
        for f in ev.get(key):
            v = f.value
            if req.path == "downstream_dams_reviewed":
                v = [x.get("name") for x in (v or []) if x.get("name")]
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                v = round(v + (offset or 0.0), 2)
            elif isinstance(v, str) and req.kind in ("text", "choice"):
                pass
            else:
                continue
            out.append(Suggestion(req.path, v, f.source, f.url, f.quote or "", f.method))
    return out


def _agrees(req: Requirement, a: Any, b: Any) -> bool:
    if isinstance(a, list) or isinstance(b, list):
        return sorted(map(str, a or [])) == sorted(map(str, b or []))
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)
    if req.tolerance_pct is not None:
        return abs(a - b) <= abs(b) * req.tolerance_pct / 100
    return abs(a - b) <= (req.tolerance if req.tolerance is not None else 1e-6)


def assess_item(req: Requirement, draft: Draft, ev=None) -> ItemState:
    need = _effective_need(req, draft)
    value = draft.get(req.path, keep_empty_list=req.kind == "textlist")  # an empty list of dams means "none"
    src = draft.sources.get(req.path, "")
    fb = req.fallback
    if need == "not_needed":
        return ItemState(req, "not_needed", value, src, need, "Not needed for this dam.")
    sugg = _fact_suggestions(req, draft, ev)

    if value is not None:
        if src.startswith("default:"):
            return ItemState(req, "confirm", value, src, need,
                             f"OpenEAP filled this in ({src[8:].strip()}). Keep it or replace it.", sugg)
        off = [s for s in sugg if not _agrees(req, s.value, value)]
        if off and not draft.sources.get(req.path + "#reviewed"):
            s = off[0]
            return ItemState(req, "conflict", value, src, need,
                             f"You have {_fmt(value)}; {s.source} gives {_fmt(s.value)}. Decide which one governs.", sugg)
        if not src:
            return ItemState(req, "confirm", value, src, need, "Its source is not recorded. Confirm where it came from.", sugg)
        if src.startswith("assumed:"):
            return ItemState(req, "assumed", value, src, need, src[8:].strip(), sugg)
        return ItemState(req, "done", value, src, need, src, sugg)

    if src.startswith("assumed:"):
        return ItemState(req, "assumed", None, src, need, src[8:].strip(), sugg)
    if sugg:
        s = sugg[0]
        return ItemState(req, "suggested", None, src, need, f"{s.source} gives {_fmt(s.value)}. Use it?", sugg)
    if fb.kind == "compute":
        lacking = [p for p in fb.requires if draft.get(p) is None]
        if not lacking:
            return ItemState(req, "will_compute", None, src, need, fb.text, sugg)
        return ItemState(req, "missing", None, src, need,
                         f"Enter it, or provide {', '.join(lacking)} and OpenEAP will compute it. {fb.text}", sugg)
    if fb.kind == "fetch":
        return ItemState(req, "will_fetch", None, src, need, fb.text, sugg)
    if fb.kind in ("default", "assume"):
        if need == "optional":
            return ItemState(req, "assumed", None, src, need, fb.text, sugg)
        return ItemState(req, "pending", None, src, need, f"If you don't have it: {fb.text}", sugg)
    msg = "Needed before OpenEAP can run." if need == "required" else "Not provided."
    if fb.text:
        msg += " " + fb.text
    return ItemState(req, "missing", None, src, need, msg, sugg)


def assess(draft: Draft, catalog: Optional[Catalog] = None) -> list[ItemState]:
    cat = catalog or load_catalog()
    ev = draft.evidence()
    return [assess_item(r, draft, ev) for r in cat.items]


def next_question(states: list[ItemState], skipped: tuple[str, ...] = ()) -> Optional[ItemState]:
    for s in states:
        if s.ask and s.req.path not in skipped:
            return s
    return None


def readiness(states: list[ItemState]) -> dict[str, list[ItemState]]:
    """Blocking items for each stage (a stage needs its own inputs and those of earlier stages)."""
    out: dict[str, list[ItemState]] = {}
    acc: list[ItemState] = []
    for stage in STAGE_ORDER:
        acc = acc + [s for s in states if s.blocks and stage in s.req.used_by and s not in acc]
        out[stage] = list(acc)
    return out


def progress(states: list[ItemState]) -> tuple[int, int]:
    relevant = [s for s in states if s.need in ("required", "recommended")]
    settled = [s for s in relevant if not s.ask and not s.blocks]
    return len(settled), len(relevant)


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:,.2f}".rstrip("0").rstrip(".")
    if isinstance(v, list) and not v:
        return "none"
    if isinstance(v, list):
        return ", ".join(map(str, v)) if all(not isinstance(x, (dict, list)) for x in v) else f"{len(v)} rows"
    return str(v)


fmt = _fmt


# =============================================================================
# Answers
# =============================================================================


def coerce(req: Requirement, raw: Any) -> Any:
    """Turn a typed answer into the stored value, or raise ValueError with a plain reason."""
    k = req.kind
    if k in ("number", "integer"):
        try:
            v = float(str(raw).replace(",", "").strip())
        except ValueError:
            raise ValueError(f"{req.label} must be a number{' in ' + req.units if req.units else ''}.") from None
        if req.range and not (req.range[0] <= v <= req.range[1]):
            raise ValueError(f"{req.label} = {v:g} is outside the plausible range {req.range[0]:g} to {req.range[1]:g} {req.units}.")
        return int(round(v)) if k == "integer" else v
    if k == "choice":
        opts = req.options() or []
        for o in opts:
            if str(raw).strip().lower().replace(" ", "_") == o.lower().replace(" ", "_"):
                return o
        raise ValueError(f"Choose one of: {', '.join(opts)}.")
    if k in ("multichoice", "textlist"):
        items = raw if isinstance(raw, list) else [x.strip() for x in str(raw).replace(";", ",").split(",")]
        items = [x for x in items if x]
        if k == "multichoice":
            bad = [x for x in items if x not in (req.options() or [])]
            if bad:
                raise ValueError(f"Unknown choice(s) {', '.join(bad)}; choose from {', '.join(req.options() or [])}.")
        return items
    if k in ("table", "list"):
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"{req.label}: expected at least one row.")
        return raw
    s = str(raw).strip()
    if not s:
        raise ValueError(f"{req.label} cannot be empty.")
    return s


def set_value(draft: Draft, req: Requirement, raw: Any, source: str = "user: entered in guided setup") -> Any:
    v = coerce(req, raw)
    draft.record(req.path, v, source)
    _mark_reviewed(draft, req, "set by the engineer")
    return v


def accept_suggestion(draft: Draft, req: Requirement, s: Suggestion) -> Any:
    v = coerce(req, s.value)
    kind = "" if s.source.startswith(("document:", "chat:", "research:")) else "research: "
    draft.record(req.path, v, f"{kind}{s.source_text()} (accepted {today()})")
    _mark_reviewed(draft, req, f"chose {s.source}")
    return v


def _mark_reviewed(draft: Draft, req: Requirement, how: str) -> None:
    if req.facts:
        draft.sources[req.path + "#reviewed"] = f"official values reviewed, {how} ({today()})"


def keep_value(draft: Draft, req: Requirement, note: str = "") -> None:
    """Keep the current value despite a conflict or a default, and say why."""
    src = draft.sources.get(req.path, "")
    if src.startswith("default:") or not src:
        draft.sources[req.path] = f"user: confirmed in guided setup{' (' + note + ')' if note else ''} ({today()})"
    else:
        draft.sources[req.path + "#reviewed"] = f"kept over the official value{': ' + note if note else ''} ({today()})"


def accept_fallback(draft: Draft, req: Requirement) -> None:
    fb = req.fallback
    if fb.kind == "none":
        raise ValueError(f"{req.label} has no stand-in. {fb.text}".strip())
    text = f"assumed: {fb.text} (accepted {today()})"
    if fb.kind in ("default", "assume") and fb.value is not None:
        draft.record(req.path, fb.value, text)
        # a value with an "assumed:" source still counts as provided; keep the note visible
    else:
        draft.record(req.path, None, text)
