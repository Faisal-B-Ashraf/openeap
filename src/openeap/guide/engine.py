"""Guided setup engine: works out what is still needed, asks for it one item at a time,
and records where every input came from.

It needs no AI. For each input in the catalog it decides one of:

    done          provided, with a recorded source (you, a file, NID, or research that filled it in
                  automatically from an official service)
    assumed       OpenEAP stands in a documented default or screening value; the gate report flags it
    will_compute  OpenEAP calculates it from other inputs
    will_fetch    OpenEAP downloads it from an official source on the first run
    conflict      two sources disagree (e.g. NID and the USGS basin); you decide which governs
    suggested     a source that is not an official service (a document, the AI helper, the web
                  research agent) offers a value; you confirm it
    confirm       a value with no recorded source; say where it came from
    missing       not provided, and nothing official can supply or stand in for it
    not_needed    not needed for this dam (e.g. PMP for a low hazard dam)

Only conflict, suggested, confirm and missing are asked. Everything an official service can
supply is filled in by `autofill` (recorded with its source and "filled in automatically"), and
every default is applied without a question; both stay visible and can be replaced.

The web UI, the terminal `openeap setup` and the optional AI helper all drive this engine.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

from ..data import atlas14
from ..intake import place_spillway, spillway_source
from ..plain import number, to_yaml, write_text
from ..project import read_project
from ..states import name as state_name
from .catalog import Catalog, Requirement, load_catalog

_MISSING = object()
ASK = ("missing", "confirm", "conflict", "suggested")
AUTO = "filled in automatically"
OFFICIAL_ORIGINS = ("official_api", "derived")  # facts from official services (not the web agent or a document)
STAGE_ORDER = ["research", "intake", "hydrology", "breach", "hydraulics", "eap"]
ICONS = {"done": "✅", "assumed": "🟡", "will_compute": "🧮", "will_fetch": "🌐", "confirm": "❔", "conflict": "⚠️",
         "suggested": "💡", "missing": "❌", "optional": "⚪", "not_needed": "➖"}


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
        return cls(read_project(path), path)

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
            d.sources["dam.dam_type"] = f"nid: National Inventory of Dams {nid_id}, dam type {words['dam type']} ({today()})"
        data["hydrology"].pop("hazard_profile", None)  # applied (and recorded) as a default by autofill
        if data["dam"].get("outlets"):
            d.sources["dam.outlets"] = "default: back-calculated"
            spillway_source(d.data)
        d.sources["dam.streambed_elev_ft"] = "default: local datum with the streambed at 0 ft"
        d.sources["project.name"] = f"named after the dam{'' if data['dam'].get('name') else chr(39) + 's number'} in the NID record"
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
        was = pool_too_high(self) if path == "dam.outlets" else None
        if value is None:
            del_dotted(self.data, path)
        else:
            set_dotted(self.data, path, value)
        self.sources[path] = source
        if path == "dam.outlets":
            self.sources.pop("dam.outlets#reviewed", None)  # what was decided about the spillways before
        now = pool_too_high(self) if path == "dam.outlets" else None
        if now and (was is None or now.value < was.value - 0.05):  # whoever decided on the normal pool did not know of this spillway
            self.sources.pop("dam.normal_pool_elev_ft#reviewed", None)

    def save(self, path: Optional[str | Path] = None) -> Path:
        p = Path(path or self.path)
        p.parent.mkdir(parents=True, exist_ok=True)
        write_text(p, to_yaml(self.data, allow_unicode=True))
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
    origin: str = ""

    @property
    def official(self) -> bool:
        return self.origin in OFFICIAL_ORIGINS

    @property
    def named(self) -> str:
        """The source without the comma that some have at their end, for the sentence "…, gives 56.7"."""
        return self.source.rstrip(",")

    def source_text(self) -> str:
        bits = [self.named]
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
        return ICONS["optional" if self.status == "missing" and self.need == "optional" else self.status]  # a red cross only where something is really wanting


def _effective_need(req: Requirement, draft: Draft) -> str:
    for p, allowed in req.need_if.items():
        if _need_value(draft, p) not in allowed:
            return "not_needed"
    if req.path == "hydrology.sdf_peak_cfs":  # asked where one storm over the whole watershed is too simple, and welcome everywhere
        from ..hydrology import ONE_STORM_SQMI

        return req.need if (draft.get("dam.drainage_area_sqmi") or 0.0) > ONE_STORM_SQMI else "optional"
    if req.path in ("hydrology.pmp_24hr_in", "hydrology.pmp_source") and draft.get("hydrology.sdf_peak_cfs") and _need_value(draft, "rain.atlas14"):
        return "optional"  # the study has the flood, and the table of rain depths can give it its shape
    return req.need


def design_flood(draft: Draft):
    """The design flood rule that applies to the draft (profile chosen, or the one for its state), or None."""
    from ..hydrology import profile_for_state, sdf_requirement

    hz = draft.get("dam.hazard_class")
    if hz is None:
        return None
    profile = draft.get("hydrology.hazard_profile") or profile_for_state(draft.get("dam.state")) or "fema_p94"
    dam = _DamView(draft)
    try:
        return sdf_requirement(hz, profile, dam)
    except KeyError:
        return None


class _DamView:
    """Attribute access to the draft's dam values, for the size rules of a design flood profile."""

    def __init__(self, draft: Draft):
        self._d = draft

    def __getattr__(self, name):
        return self._d.get(f"dam.{name}")


_BY_LIDAR = ("normal_storage_acft", "max_storage_acft", "surface_area_acres", "crest_length_ft")  # what the lidar tells of the reservoir and the dam where no record does


class _OnRecord(_DamView):
    """The same without the numbers that the lidar has filled in because no record gives them. A volume at normal pool of 0 that names no source is one of those: earlier versions wrote it where the inventory
    has none."""

    def __getattr__(self, name):
        value = super().__getattr__(name)
        if name not in _BY_LIDAR or value is None:
            return value
        src = self._d.sources.get(f"dam.{name}", "")
        return None if _is_auto(src) and "3DEP" in src or not src and not value else value


def _need_value(draft: Draft, path: str):
    if path == "sdf.kind":  # PMF-based or frequency-based design flood
        req = design_flood(draft)
        return req.kind if req is not None else "pmf_fraction"  # unknown yet: keep asking as if PMF-based
    if path == "rain.atlas14":  # is there a table to make the design storm of
        return bool(draft.get("hydrology.atlas14_csv")) or atlas14.missing(draft.get("dam.state")) is None
    return draft.get(path)


def _fact_suggestions(req: Requirement, draft: Draft, ev) -> list[Suggestion]:
    if req.path == "dam.outlets":
        return _measured_spillway(req, draft, ev)
    if ev is None or not req.facts:
        return _where_no_record(req, draft, ev)
    if req.path == "dam.stage_storage":
        return _measured_volumes(req, draft, ev)
    if req.path == "dam.normal_pool_elev_ft" and _doubtful_pool(draft, ev):
        return _either_pool(req, draft, ev)
    if req.path == "datum_offset_ft" and (by := _tied_by_the_lake(draft, ev)):
        return by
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
            elif isinstance(v, list) and req.kind == "list" and v and all(isinstance(x, dict) for x in v):
                pass
            else:
                continue
            out.append(Suggestion(req.path, v, f.source, f.url, f.quote or "", f.method, f.origin))
    return out or _where_no_record(req, draft, ev)


def _where_no_record(req: Requirement, draft: Draft, ev) -> list[Suggestion]:
    """A volume of the reservoir, the lake's area or the dam's length that no record gives: from the lidar, which is filled in, or a rough guess, which is only offered."""
    name, dam = req.path.partition(".")[2], _OnRecord(draft)
    if req.path != f"dam.{name}" or name not in _BY_LIDAR or getattr(dam, name) is not None:
        return []
    from .. import volumes
    from ..research import place as PL
    from ..research import reservoir as RS

    if name == "crest_length_ft":
        v = PL.known(ev) or {}
        if not v.get("length_ft"):
            return []
        f = ev.get(PL.FACT)[0]
        return [Suggestion(req.path, v["length_ft"], f"{f.source}, along the crest of the dam from end to end", f.url, "", f.method, f.origin) if v["length_clear"] else
                Suggestion(req.path, v["length_ft"], "OpenEAP, a rough guess from the lidar, which does not show the crest clearly from end to end,", origin="computed")]
    round_ = lambda v: float(f"{v:.3g}")  # noqa: E731
    got, normal, top = RS.gap(ev, dam, draft.get("datum_offset_ft"), name), dam.normal_storage_acft, dam.max_storage_acft
    if got is not None and (name == "max_storage_acft" and got[0] < (normal or 0.0) or name == "normal_storage_acft" and top and got[0] > top):
        got = None  # it can't go together with the other volume on record, which the rough guess goes by
    if got is not None:
        f = ev.get(RS.FACT)[0]
        return [Suggestion(req.path, round_(got[0]), f"{f.source}, {got[1]}", f.url, "", f.method, f.origin)]
    seen = RS.pool(ev, dam)
    guess = volumes.from_the_other(dam, name, seen[0] if seen and not seen[1] else None)
    return [Suggestion(req.path, round_(guess[0]), f"OpenEAP, {guess[1]},", origin="computed")] if guess else []


def _measured_volumes(req: Requirement, draft: Draft, ev) -> list[Suggestion]:
    """The storage table that the lidar gives above the lake, on the project's datum. It follows the normal pool, the datum and the volume on record as they stand now."""
    from ..research import reservoir as RS

    got = RS.of(ev, _OnRecord(draft), draft.get("datum_offset_ft"))
    if got is None:
        return []
    f = ev.get(RS.FACT)[0]
    return [Suggestion(req.path, got[0], RS.source(f, got[1]), f.url, "", f.method, f.origin)]


def _tied_by_the_lake(draft: Draft, ev) -> list[Suggestion]:
    """The offset to NAVD88 where the crest that the lidar shows can't be the top of the dam. It follows the normal pool as somebody has given it, or as the volumes on record have it."""
    from ..research import reservoir as RS

    view = _OnRecord(draft)
    if _is_auto(draft.sources.get("dam.normal_pool_elev_ft", "")):
        view = SimpleNamespace(**{**(draft.data.get("dam") or {}), "normal_pool_elev_ft": None})
    off, by = RS.tie(ev, view) or (None, "")
    f = next(iter(ev.get("reservoir.water_surface_navd88_ft")), None)
    return [Suggestion("datum_offset_ft", off, f"{f.source}: {by}", f.url, "", f.method, "derived")] if by and f is not None else []


def _doubtful_pool(draft: Draft, ev) -> str:
    """What speaks against the water's level on the lidar's flight day as the normal pool, and the level that the record points to, or "". """
    from ..research import reservoir as RS

    return RS.doubt(ev, _OnRecord(draft))


def _kept_low(ev) -> str:
    """What speaks for the lower of the two levels."""
    from ..research import reservoir as RS

    if RS.for_floods(ev):
        return " The inventory names flood control among the purposes of this dam. If the reservoir is kept low for that, the level of the lake in the lidar is the right one."
    return " If the reservoir is kept low on purpose, to hold back floods, the level of the lake in the lidar is the right one."


def _lower_way(draft: Draft, ev):
    """The way out in the lidar that lies below the normal pool on record, and what that means (reservoir.lower_way), or None."""
    from ..research import reservoir as RS

    return RS.lower_way(ev, _OnRecord(draft), draft.get("datum_offset_ft"))


def _either_pool(req: Requirement, draft: Draft, ev) -> list[Suggestion]:
    """The level that the dam's record points to, that of the lowest way out in the lidar where it lies lower, and that of the lake in the lidar. None is filled in: until somebody decides, the calculation takes the
    first."""
    from ..research import reservoir as RS

    if draft.get(req.path) is not None and not _is_auto(draft.sources.get(req.path, "")):
        return []  # somebody has decided
    f = ev.get(req.facts[0])[0]
    view = _OnRecord(draft)
    known = " and ".join(["the lake's area"] * bool(view.surface_area_acres) + ["the volumes"])
    how = ("OpenEAP, the crest of the project's lowest spillway without gates" if RS.by_crest(ev, view) else
           f"OpenEAP, worked out from {known} on record, on the ground that the lidar shows above the lake" if RS.low_day(ev, view) else
           "OpenEAP, worked out from the volumes on record, with storage growing with the third power of the depth")
    out = [Suggestion(req.path, round(RS.by_record(ev, view), 1), how, origin="computed")]
    if (low := _lower_way(draft, ev)) and not low[0].lake:
        w = low[0]
        out.append(Suggestion(req.path, w.crest_ft, f"{ev.get(RS.FACT)[0].source}, the lowest way out of the reservoir", w.link, "", f"{w.where[0].upper()}{w.where[1:]}", "measured"))
    return [*out, Suggestion(req.path, round(float(f.value), 2), f"{f.source}, the lake on the day of the flight", f.url, f.quote or "", f.method, "measured")]


def _way_out(draft: Draft, ev):
    """The lowest way out of the reservoir in the lidar (spillway.Way), or None."""
    from ..spillway import way

    return way(ev, _OnRecord(draft), draft.get("datum_offset_ft"))


def pool_too_high(draft: Draft):
    """The question that a normal pool above the crest of an open spillway brings (volumes.Doubt), or None."""
    from .. import volumes

    return next((q for q in volumes.look(_DamView(draft)) if q.id == "intake.pool_and_spillway"), None)


def _with_that_spillway(draft: Draft, outlets: list[dict]) -> str:
    """What the setup says beside a spillway it offers where the normal pool that the project has can't stand behind it."""
    pool = draft.get("dam.normal_pool_elev_ft")
    if pool is None or not (q := pool_too_high(Draft({**draft.data, "dam": {**draft.data["dam"], "outlets": outlets}}, draft.path))):
        return ""
    return (f" The normal pool stands at {_fmt(pool)} ft in the project, {pool - q.value:.1f} ft above it. An open spillway can't hold the lake there. So take this one only if water can really run out at that level: "
            "OpenEAP then asks for the normal pool once more.")


def _measured_spillway(req: Requirement, draft: Draft, ev) -> list[Suggestion]:
    """The channel that the lidar shows, where the record has no discharge at all, or one so small that it can't be all that the reservoir lets out. It is offered, never filled in: whether water
    may run there is for somebody to see who knows the dam."""
    w, have = _way_out(draft, ev), draft.get(req.path) or []
    if w is None or have and not draft.sources.get(req.path, "").startswith("default:"):
        return []
    from .. import spillway as SP
    from ..research import reservoir as RS

    if have and w.passes_cfs <= SP.LIKE * SP.passes(have, w.top_ft):
        return []
    f = ev.get(RS.FACT)[0]
    rows = [*({k: v for k, v in o.items() if k != "kind"} for o in have), w.row("Auxiliary spillway" if have else "Spillway")]
    return [Suggestion(req.path, rows, f"{f.source}: {w.says()}", w.link, "", f"With the water at the top of the dam it lets out about {w.passes_cfs:,.0f} cfs.{w.doubt}", "measured")]


def _is_auto(src: str) -> bool:
    return AUTO in (src or "")


def _agrees(req: Requirement, a: Any, b: Any) -> bool:
    if req.path == "dam.stage_storage" and a and b:
        from ..research import reservoir as RS

        level = min(max(e for e, _ in a), max(e for e, _ in b))  # the highest that both reach
        x, y = RS.at(a, level), RS.at(b, level)
        return x > 0 and y > 0 and 1 / RS.APART <= x / y <= RS.APART
    if isinstance(a, list) or isinstance(b, list):
        return sorted(map(str, a or [])) == sorted(map(str, b or []))
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)
    if req.tolerance_pct is not None:
        return abs(a - b) <= abs(b) * req.tolerance_pct / 100
    return abs(a - b) <= (req.tolerance if req.tolerance is not None else 1e-6)


def _is_default(value: Any, default: Any) -> bool:
    """Whether this is the number a new project file is given, to the digit. A number near it is somebody's own."""
    try:
        return float(value) == float(default)
    except (TypeError, ValueError):
        return value == default


def assess_item(req: Requirement, draft: Draft, ev=None) -> ItemState:
    need = _effective_need(req, draft)
    value = draft.get(req.path, keep_empty_list=req.kind == "textlist")  # an empty list of dams means "none"
    src = draft.sources.get(req.path, "")
    fb = req.fallback
    if need == "not_needed":
        why = f"NOAA Atlas 14 does not cover {state_name(draft.get('dam.state'))}." if req.path == "hydrology.atlas14_csv" else "Not needed for this dam."
        return ItemState(req, "not_needed", value, src, need, why)
    if req.path == "mapping.parcels_file" and value is None:
        return _parcels_state(req, draft, ev, src, need)
    sugg = _fact_suggestions(req, draft, ev)

    channel = f"The lidar shows {sugg[0].source.partition(': ')[2]}. {sugg[0].note} Look at it on the aerial photo:" if req.path == "dam.outlets" and sugg else ""
    if value is not None:
        if channel and not draft.sources.get(req.path + "#reviewed"):
            return ItemState(req, "conflict", value, src, need, f"The discharge on record is what a pipe or a small weir lets out. {channel} is it a spillway of this dam? Without it the design flood stands "
                             f"higher behind the dam.{_with_that_spillway(draft, sugg[0].value)}", sugg)
        if src.startswith("default:"):
            return ItemState(req, "assumed", value, src, need,
                             f"OpenEAP filled this in ({src[8:].strip()}). Replace it if you have better data.", sugg)
        if req.path in ("dam.normal_pool_elev_ft", "dam.max_storage_acft", "dam.outlets") and not draft.sources.get(req.path + "#reviewed"):
            from .. import volumes  # two numbers on the dam's record that cannot both be true

            q = next((q for q in volumes.look(_DamView(draft)) if q.path == req.path), None)
            if q is not None and req.path == "dam.outlets":
                return ItemState(req, "conflict", value, src, need, q.says, [Suggestion(req.path, q.value, f"OpenEAP: {q.basis}", origin="computed")] if q.value else [])
            if q is not None:
                other = [s for s in sugg if _agrees(req, s.value, value)]
                return ItemState(req, "conflict", value, src, need, f"{q.says} The other numbers give {_fmt(q.value)}. Which one is right?",
                                 [Suggestion(req.path, q.value, f"OpenEAP, {q.basis}", origin="computed"), *other])
        if req.path == "dam.drainage_area_sqmi" and ev is not None and not draft.sources.get(req.path + "#reviewed"):
            from ..research import record_area

            acres = ev.first(record_area.ACRES)
            if record_area.still(acres, value):
                return ItemState(req, "conflict", value, src, need, f"{record_area.said(acres)} Which one is right?",
                                 [Suggestion(req.path, acres["sqmi"], f"OpenEAP, {acres['record']:,.10g} acres in square miles", origin="computed"), *(s for s in sugg if not _agrees(req, s.value, acres["sqmi"]))])
        off = [s for s in sugg if not _agrees(req, s.value, value)]
        if off and req.kind == "list":  # the engineer's own list stands; research's list stays in the evidence log
            off = []
        if off and not _is_auto(src) and not draft.sources.get(req.path + "#reviewed"):
            s = off[0]
            return ItemState(req, "conflict", value, src, need,
                             f"You have {_fmt(value)}; {s.source} gives {_fmt(s.value)}. Decide which one governs.", sugg)
        if not src:
            return ItemState(req, "confirm", value, src, need, "Its source is not recorded. Confirm where it came from.", sugg)
        if src.startswith("assumed:"):
            return ItemState(req, "assumed", value, src, need, src[8:].strip(), sugg)
        return ItemState(req, "done", value, src, need, src, sugg)

    blocker = _compute_blocker(req, draft) if fb.kind == "compute" else ""
    if src.startswith("assumed:") and not blocker and not (sugg and _is_auto(src)):
        return ItemState(req, "assumed", None, src, need, _explain(req, draft, ev, src[8:].strip()), sugg)
    if sugg and req.path == "dam.normal_pool_elev_ft" and (doubt := _doubtful_pool(draft, ev)):
        low, way = _kept_low(ev) if sugg[-1].value < sugg[0].value else "", _lower_way(draft, ev)
        return ItemState(req, "suggested", None, src, need, f"{doubt} OpenEAP takes that level until you decide.{f' {way[1]}' if way else ''}{low} Which one is right?", sugg)
    if sugg:
        s = sugg[0]
        ask = f"No record gives the spillway. {channel} is it the spillway?{_with_that_spillway(draft, s.value)}" if channel else f"{s.source} gives {_fmt(s.value)}. Use it?"
        return ItemState(req, "suggested", None, src, need, ask, sugg)
    if fb.kind == "compute":
        lacking = [p for p in fb.requires if draft.get(p) is None]
        if blocker:
            return ItemState(req, "missing", None, src, need, _explain(req, draft, ev, blocker), sugg)
        if not lacking:
            return ItemState(req, "will_compute", None, src, need, _preview(req, draft) or fb.text, sugg)
        names = " and ".join(_label(p).lower() for p in lacking)
        usgs = (" Look up official sources measures both from USGS data."
                if set(lacking) <= {"hydrology.hydraulic_length_ft", "hydrology.watershed_slope_pct"} else "")
        return ItemState(req, "missing", None, src, need,
                         f"Enter it, or give OpenEAP the {names} and it computes this.{usgs} {fb.text}", sugg)
    if fb.kind == "fetch":
        return ItemState(req, "will_fetch", None, src, need, fb.text, sugg)
    if fb.kind in ("default", "assume"):
        return ItemState(req, "assumed", None, src, need, _explain(req, draft, ev, fb.text), sugg)
    msg = "Needed before OpenEAP can run." if need == "required" else "Not provided."
    if fb.text:
        msg += " " + fb.text
    return ItemState(req, "missing", None, src, need, _explain(req, draft, ev, msg), sugg)


def _parcels_state(req: Requirement, draft: Draft, ev, src: str, need: str) -> ItemState:
    """Tax parcels: pulled by research where a state service covers the county; asked (by county, with the
    official page) only where none does."""
    if src.startswith("assumed:"):
        return ItemState(req, "assumed", None, src, need, src[8:].strip())
    facts = ev.get("downstream.parcels") if ev is not None else []
    if facts and (facts[-1].value or {}).get("features"):
        n = len(facts[-1].value["features"])
        return ItemState(req, "not_needed", None, src, need, f"Pulled from {facts[-1].source}: {n:,} parcels along the flood.")
    ran = bool(ev is not None and ev.get("downstream.screening_flood"))
    if not ran:
        return ItemState(req, "will_fetch", None, src, need,
                         "Look up official sources pulls the parcels from the state's public parcel service where one "
                         "covers the county, and asks for the county's file only where none does.")
    stf = ev.get("downstream.parcels_status")
    st = stf[-1].value if stf else {}
    state = st.get("state") or draft.get("dam.state") or "this state"
    county = st.get("county") or draft.get("dam.county")
    where = f"{county} County, {state}" if county else state
    if st.get("service") and st.get("covered") is None:
        return ItemState(req, "will_fetch", None, src, need,
                         f"{st['service']} did not answer when research ran ({st.get('note')}). OpenEAP asks "
                         "it again when the maps are built; nothing to upload.")
    if st.get("service"):
        msg = (f"{st['service']} has no parcels for {where} (the state shares only some counties). Download "
               f"{county + ' County' if county else 'the county'}'s tax parcel file from the county and upload it here "
               f"(zipped shapefile, GeoPackage or GeoJSON). Which counties the state carries: {st.get('page')}")
    else:
        msg = (f"OpenEAP knows no public statewide parcel service for {state}. Download "
               f"{county + ' County' if county else 'the county'}'s tax parcel file from the county's GIS or real "
               "property office and upload it here (zipped shapefile, GeoPackage or GeoJSON).")
    return ItemState(req, "missing", None, src, need, msg + " Skip it and the maps show building footprints only.")


def _label(path: str) -> str:
    try:
        return load_catalog().get(path).label
    except KeyError:
        return path


def _preview(req: Requirement, draft: Draft) -> str:
    """Show the computed value where it is cheap to compute, so 'will compute' is not a black box."""
    if req.path == "hydrology.lag_hr":
        from ..hydrology import lag_cn, scs_lag_hr

        L, S = draft.get("hydrology.hydraulic_length_ft"), draft.get("hydrology.watershed_slope_pct")
        cn = draft.get("hydrology.curve_number") or 75.0
        try:
            lag = scs_lag_hr(float(L), float(cn), float(S))
        except (TypeError, ValueError, ZeroDivisionError):
            return ""
        return (f"OpenEAP computes {lag:.2f} hr ({lag * 60:.0f} min) with the SCS lag equation from the hydraulic length "
                f"({_fmt(float(L))} ft), land slope ({_fmt(float(S))}%) and CN {_fmt(lag_cn(float(cn)))} (NRCS NEH 630 Ch. 15"
                + (f"; the equation is not to be used with one like {_fmt(float(cn))}" if lag_cn(float(cn)) != float(cn) else "") + ").")
    if req.path in ("hydrology.pmp_24hr_in", "hydrology.pmp_source"):
        est = _hmr51(draft)
        if est is None:
            return ""
        if req.path == "hydrology.pmp_source":
            return f"OpenEAP cites it: {est.source}."
        rule = design_flood(draft)
        use = ""
        if rule is not None and rule.kind == "pmf_fraction":
            use = (" The design flood is the full PMF." if rule.value == 1.0 else
                   f" The design flood is {rule.label}: OpenEAP applies that fraction to the PMF flood, not to the rainfall.")
        return (f"OpenEAP reads {est.depth_in:g} in from the HMR-51 24-hour maps: {est.source}.{use} "
                + " ".join(est.caveats()) + " The hydrology gate asks you to sign off on it.").replace("  ", " ")
    return ""


def _hmr51(draft: Draft):
    from .. import pmp

    lat, lon, area = draft.get("dam.latitude"), draft.get("dam.longitude"), draft.get("dam.drainage_area_sqmi")
    try:
        return pmp.hmr51_24hr(float(lat), float(lon), float(area))
    except (TypeError, ValueError):
        return None


def stand_in(q: ItemState, draft: Draft) -> str:
    """What OpenEAP does for an input that nobody gives. '' where nothing can stand in for it, as for the PMP of a dam in the West, which is on no map that OpenEAP reads."""
    fb = q.req.fallback
    return "" if fb.kind == "none" or fb.kind == "compute" and _compute_blocker(q.req, draft) else fb.text


def _compute_blocker(req: Requirement, draft: Draft) -> str:
    """Why OpenEAP cannot compute this input for this dam, or '' if it can or if what it takes is still missing."""
    if any(draft.get(p) is None for p in req.fallback.requires):
        return ""
    if req.path == "hydrology.pmp_24hr_in":
        from .. import pmp

        try:
            pmp.hmr51_24hr(float(draft.get("dam.latitude")), float(draft.get("dam.longitude")),
                           float(draft.get("dam.drainage_area_sqmi")))
        except (TypeError, ValueError) as e:  # OutsideHMR51 is a ValueError
            return f"OpenEAP cannot read the PMP from HMR-51 here: {e}."
    if req.path == "hydrology.pmp_source":
        if draft.get("hydrology.pmp_24hr_in") is not None:
            return "You entered the PMP depth, so say where it comes from (report, figure, area reduction)."
        if _compute_blocker(load_catalog().get("hydrology.pmp_24hr_in"), draft):
            return "Give the report and figure the PMP depth comes from."
    return ""


def _explain(req: Requirement, draft: Draft, ev, text: str) -> str:
    """Say why an assumption stands where research could not supply the value."""
    if req.path == "datum_offset_ft" and ev is not None:
        chk = ev.first("dam.lidar_crest_check")
        if isinstance(chk, str) and chk.startswith("not resolved"):
            return (f"{text} Lidar did not find a dry dam crest near the NID point ({chk[len('not resolved: '):]}), so the "
                    "NAVD88 tie could not be made automatically. Enter the offset from record drawings if you have them.")
        if chk is None:
            return f"{text} Look up official sources (or refresh research) to tie the datum through the lidar crest."
    if req.path == "hydrology.storm_depth_in" and (flood := design_flood(draft)) is not None:
        there = atlas14.missing(draft.get("dam.state"))
        return (f"{text} The design flood rule asks for the {flood.label}: enter the rain that this storm brings within 24 hours."
                + (f" {atlas14.ELSEWHERE[there]}." if there else ""))
    if req.path == "hydrology.sdf_peak_cfs" and (flood := design_flood(draft)) is not None:
        sqmi = float(draft.get("dam.drainage_area_sqmi") or 0.0)
        return f"{text} " + (f"The watershed of this dam has {sqmi:,.0f} square miles. " if sqmi >= 1 else "") + f"Enter the peak of {flood.peak_of}."
    if req.path == "hydrology.pmp_24hr_in":
        lon = draft.get("dam.longitude")
        report = "that report" if lon is not None and float(lon) < -105 else "the HMR-51 printed maps or the state's PMP study"  # text has named it in the West
        check = "" if atlas14.missing(draft.get("dam.state")) else "; the hydrology gate checks it against the 1000-year rainfall"
        return (f"{text} No official service publishes PMP depths as data yet (NOAA's modernized PMP is not expected "
                f"before 2027). Read the 24-hour PMP for this dam from {report}, and put the report and figure in the source box{check}."
                + (" Where a study gives the peak of this dam's design flood, enter that peak instead, and no PMP is needed." if _need_value(draft, "rain.atlas14") else ""))
    return text


# =============================================================================
# Automatic fill from official sources and defaults
# =============================================================================


def autofill(draft: Draft, catalog: Optional[Catalog] = None, ev=None) -> list[str]:
    """Fill every input that an official service supplies, and apply every default, without asking.

    * An empty input (or one OpenEAP filled in earlier, or a default) takes the value from research
      facts that come from official services (NID, USGS NLDI, 3DEP, NRCS, MRLC, FEMA), when those
      sources agree with each other. The source is recorded with "filled in automatically".
    * Values from you, a file, a document or NID are never replaced; a disagreeing official value
      shows up as a conflict instead.
    * An empty input with a default or an assumption gets it, recorded as "assumed: ...".
    Returns one line per change, for the page to show.
    """
    cat = catalog or load_catalog()
    ev = ev if ev is not None else draft.evidence()
    changes: list[str] = []
    for _ in range(3):  # what gets its source in one pass can give way to a better value in the next: after this a second call changes nothing
        before = copy.deepcopy(draft.data)
        changes += _fill(draft, cat, ev)
        if draft.data == before:
            break
    return changes


def _fill(draft: Draft, cat: Catalog, ev) -> list[str]:
    changes: list[str] = []
    for req in cat.items:
        if _effective_need(req, draft) == "not_needed":
            continue
        path, fb = req.path, req.fallback
        value = draft.get(path, keep_empty_list=req.kind == "textlist")
        src = draft.sources.get(path, "")
        if path == "dam.normal_storage_acft" and not src and _OnRecord(draft).normal_storage_acft is None:
            value = None
        replaceable = (value is None and (not src or _is_auto(src))) or (
            value is not None and (src.startswith("default:") or _is_auto(src)))
        sugg = _fact_suggestions(req, draft, ev)
        official = [s for s in sugg if s.official]
        if replaceable and official:
            first = official[0]
            if all(_agrees(req, s.value, first.value) for s in official):
                try:
                    v = coerce(req, first.value)
                except ValueError:
                    continue
                if value is None or not src.startswith("research:") or value != v:  # automatic values follow the research
                    draft.record(path, v, f"research: {first.source_text()} ({AUTO} {today()})")
                    changes.append(f"{req.label}: {_fmt(v)}{(' ' + req.units) if req.units and req.units != '%' else req.units} "
                                   f"from {first.source}")
            continue
        if replaceable and value is not None and src.startswith("research:") and _is_auto(src) and not official:
            draft.record(path, None, "")  # research no longer supports it (e.g. after a refresh)
            draft.sources.pop(path, None)
            changes.append(f"{req.label}: cleared; refreshed research no longer supplies it")
            value, src = None, ""
        if path == "hydrology.pmp_source" and value is None and not src:
            ps = draft.sources.get("hydrology.pmp_24hr_in", "")
            given = ps.split(":", 1)[-1].rsplit(" (", 1)[0].strip() if ps.startswith(("user:", "file:", "document:")) else ""
            if given and given != "entered in guided setup":
                draft.record(path, given, "copied from the source given with the PMP depth")
                changes.append(f"{req.label}: {given}")
            continue
        if fb.kind in ("default", "assume") and req.need != "required":
            fv, ftext = _fallback(req, draft)
            if not src:
                if value is None and not sugg:  # a value offered by a document or the web agent is asked, not assumed
                    draft.record(path, fv, f"assumed: {ftext} ({AUTO} {today()})")
                    if fv != fb.value:
                        changes.append(f"{req.label}: {_fmt(fv)} ({ftext})")
                elif fv is not None and _is_default(value, fv):
                    draft.sources[path] = f"assumed: {ftext} ({AUTO} {today()})"  # a template default, now documented
                elif fb.value is not None and _is_default(value, fb.value) and fv != fb.value:
                    draft.record(path, fv, f"assumed: {ftext} ({AUTO} {today()})")  # template default, but the state has a rule
                    changes.append(f"{req.label}: {_fmt(fv)} ({ftext})")
            elif src.startswith("assumed:") and _is_auto(src) and value != fv:  # follows the dam's state
                draft.record(path, fv, f"assumed: {ftext} ({AUTO} {today()})")
                changes.append(f"{req.label}: {_fmt(fv)} ({ftext})")
    moved = place_spillway(draft.data.get("dam") or {}, _way_out(draft, ev))
    if moved:
        changes.append(moved)
    spillway_source(draft.data)
    return changes


def follow(draft: Draft, ev=None) -> list[str]:
    """What was filled in from an older look-up follows a new one that was made outside of the setup. The setup page would do it the next time it opens, and HEC results made in between would then count as out of date.
    A project without such values was made by hand, and nothing is filled in there."""
    if not any(_is_auto(x) for x in draft.sources.values()):
        return []
    before = copy.deepcopy(draft.data)
    filled = autofill(draft, ev=ev)
    if draft.data != before:
        draft.save()
    return filled


def settle_area(draft: Draft, ev) -> str:
    """After a research run: a drainage area that the inventory has in acres goes into the project in square miles when the watershed that the research measured bears it out. Returns a line for the page when something changed."""
    from ..research import record_area

    acres, src = ev.first(record_area.ACRES), draft.sources.get(record_area.PATH, "")
    if not record_area.still(acres, draft.get(record_area.PATH)) or not acres["fits"] or not src.startswith("nid:") or draft.sources.get(record_area.PATH + "#reviewed"):
        return ""
    draft.record(record_area.PATH, acres["sqmi"], f"{src}, where it stands as {acres['record']:,.10g}. OpenEAP reads that as acres ({today()})")
    return f"Drainage area: {record_area.number(acres['sqmi'])} sq mi. The inventory's {acres['record']:,.10g} are acres: {record_area.number(acres['measured_sqmi'])} sq mi drain to the dam by {acres['by']}"


def _fallback(req: Requirement, draft: Draft) -> tuple[Any, str]:
    """The default for an input; the design flood rule follows the dam's state where OpenEAP has that state's rule."""
    fb = req.fallback
    if req.path == "hydrology.hazard_profile":
        from ..hydrology import load_profiles, profile_for_state

        st = draft.get("dam.state")
        name = profile_for_state(st)
        if name:
            p = load_profiles()[name]
            return name, f"the rule for {st} dams: {p.get('reference', name)}, with a sign-off"
    return fb.value, fb.text


def assess(draft: Draft, catalog: Optional[Catalog] = None) -> list[ItemState]:
    from . import place, sunny_day

    cat = catalog or load_catalog()
    ev = draft.evidence()
    out = []
    for r in cat.items:
        out.append(assess_item(r, draft, ev))
        if r.path == "dam.longitude":
            out += place.question(draft, ev)
        if r.path == "breach.piping_pool_elev_ft":
            out += sunny_day.question(draft)
        if r.path == "downstream_dams_reviewed":
            out += cascade_questions(draft, ev)
    return out


# =============================================================================
# Cascade failure: one yes or no per sizeable dam (cascade.py)
# =============================================================================


class _CascadeView:
    """The parts of a draft that cascade.py reads."""

    def __init__(self, draft: Draft):
        self.cascade_dams = draft.data.get("cascade_dams") or {}
        self.dam = SimpleNamespace(**{k: draft.get(f"dam.{k}") for k in ("latitude", "longitude", "height_ft", "max_storage_acft", "normal_storage_acft", "nid_max_discharge_cfs")})


def cascade_questions(draft: Draft, ev) -> list[ItemState]:
    """An item for each sizeable dam up- or downstream. It is asked only when the breach flood would likely overtop
    the dam and its failure would change the flood; the others stand, and can be opened and changed."""
    from .. import cascade as C

    name = draft.get("dam.name") or "this dam"
    out = []
    for r in C.rows(_CascadeView(draft), ev):
        if r["state"] in ("small", "no_data") and r["include"] is None:
            continue
        who = r.get("name") or r["key"]
        up = r["position"] == "upstream"
        req = Requirement(
            path=f"cascade_dams.{r['key']}.include", group="Downstream", kind="yesno", need="recommended",
            label=f"Cascade failure: does {who} fail too?", used_by=["research", "breach", "hydraulics", "eap"],
            choices=["Yes, it fails too", "No, it holds"],
            why=(f"{C.sentence(r)}. When a dam failure would take another dam with it, the "
                 "inundation maps include both failures (FERC Engineering Guidelines Ch. 6, Section 6-3.2.2 H; FEMA P-946, "
                 "Section 4.5)." if not up else
                 f"{C.sentence(r)}. If it fails, its water arrives at {name} and can take it along."),
            get=("Your judgment, with the dam's owner: how it is built, whether it can take water over its crest, and its "
                 "spillway capacity from its own records."),
            fallback={"kind": "none", "text": "Until you decide, the gate report keeps it open and the flood is computed "
                                              "without its failure."})
        src = draft.sources.get(req.path, "")
        why = C.finding(r, name)
        why = why[0].upper() + why[1:] + "."
        if r["include"] is not None:
            msg = ("Fails too: its failure is in the breach plans, the flood corridor and the maps." if r["include"] else
                   "Holds: the flood is computed without its failure.") + (f" {r['note']}." if r.get("note") else "")
            out.append(ItemState(req, "done", r["include"], src or "project.yaml", req.need, f"{msg} {why}"))
        elif r["state"] == "ask":
            out.append(ItemState(req, "missing", None, src, req.need,
                                 f"{why} Include the failure of {who} in the breach flood?"))
        else:
            out.append(ItemState(req, "assumed", None, src, req.need, f"Taken to hold. {why}"))
    return out


def answer_pick(draft: Draft, req: Requirement, pick: int, note: Optional[str] = None) -> None:
    """Record the answer to a question with buttons: the number of the button, from 0."""
    from . import place, sunny_day

    own = {place.PATH: place, sunny_day.PATH: sunny_day}.get(req.path)
    if own is not None:
        own.answer(draft, pick, note)
    else:
        answer_cascade(draft, req, pick == 0, note)


def note_of(draft: Draft, req: Requirement) -> str:
    """The reason given with an earlier answer."""
    from . import place, sunny_day

    own = {place.PATH: place, sunny_day.PATH: sunny_day}.get(req.path)
    return own.note(draft) if own is not None else cascade_note(draft, req)


def answer_cascade(draft: Draft, req: Requirement, include: bool, note: Optional[str] = None) -> None:
    """Record the engineer's yes or no, with the dam's name so that project.yaml can be read on its own.
    An empty note takes an earlier one away; no note at all leaves it."""
    from .. import cascade as C

    key = req.path.split(".")[1]
    row = next((r for r in C.rows(_CascadeView(draft), draft.evidence()) if r["key"] == key), {})
    c = draft.data.setdefault("cascade_dams", {}).setdefault(key, {})
    if row.get("name"):
        c.setdefault("name", row["name"])
    c["include"] = bool(include)
    if note is not None:
        c.pop("note", None)
        if note.strip():
            c["note"] = note.strip().rstrip(".")
    draft.sources[req.path] = f"user: decided in guided setup ({today()})"


def cascade_note(draft: Draft, req: Requirement) -> str:
    return ((draft.data.get("cascade_dams") or {}).get(req.path.split(".")[1]) or {}).get("note") or ""


def typed_source(source: str) -> str:
    """What the engineer wrote in the source box for a recorded answer, or ''."""
    m = re.match(r"user: (.*) \(\d{4}-\d\d-\d\d\)$", source or "")
    return m[1] if m and m[1] != "entered in guided setup" else ""


def flood_is_stale(draft: Draft) -> bool:
    """Whether the flood corridor has to be computed again for the cascade answers given so far, or for the first time because the dam's height and volume are known now.
    Waits until every question is answered or skipped by the caller."""
    from .. import cascade as C
    from ..research.collect import LOCATIONS_STEP, NO_VOLUME

    ev = draft.evidence()
    known = draft.get("dam.height_ft") and (draft.get("dam.max_storage_acft") or draft.get("dam.normal_storage_acft"))
    return C.stale(_CascadeView(draft), ev) or bool(known and ev is not None and ev.failed().get(LOCATIONS_STEP) == NO_VOLUME)


def titled(label: str) -> str:
    """A label with what follows on the same line."""
    return label if label.endswith("?") else f"{label}:"


def flood_waits(states: list[ItemState], skipped=()) -> bool:
    """Whether a question is still open whose answer changes the flood corridor: where the dam is, or what another dam does."""
    from .place import PATH

    return any(s.ask and (s.req.path == PATH or s.req.path.startswith("cascade_dams.")) and s.req.path not in skipped for s in states)


def next_question(states: list[ItemState], skipped: tuple[str, ...] = ()) -> Optional[ItemState]:
    for s in states:
        if s.ask and s.req.path not in skipped:
            return s
    return None


_AT_THE_START = ("project.name", "dam.name", "dam.latitude", "dam.longitude")  # typed before the first question


def answered(states: list[ItemState]) -> list[str]:
    """The inputs whose recorded source says that a person answered them, in the order in which setup asks."""
    return [s.req.path for s in states if s.req.path not in _AT_THE_START
            and (s.source.startswith(("user:", "file:", "document:", "chat:")) or "(accepted " in s.source)]


@dataclass
class Trail:
    """The questions answered or skipped so far, in that order, for going back through them."""
    paths: list[str] = field(default_factory=list)
    at: Optional[int] = None  # where going back has got to; None at the front

    def previous(self, states: list[ItemState], shown: Optional[str] = None) -> Optional[ItemState]:
        """The question before the one that is shown, or None at the first."""
        now = {s.req.path: s for s in states if s.status != "not_needed"}  # an answer can make a later question needless
        for p in reversed(self.paths[:self.at]):
            if p in now and p != shown:
                return now[p]
        return None

    def back(self, states: list[ItemState], shown: Optional[str] = None) -> Optional[str]:
        """Go to the question before the one that is shown."""
        s = self.previous(states, shown)
        if s is None:
            return None
        self.at = self.paths.index(s.req.path)
        return s.req.path

    def passed(self, path: str) -> None:
        """The question was answered, skipped or left as it is: on to the first open one."""
        if path not in self.paths:
            self.paths.append(path)
        elif self.at is None:
            self.paths.remove(path)
            self.paths.append(path)
        self.at = None


def in_units(req: Requirement) -> str:
    """" in ft", or " in inches", for "in in" reads like a slip."""
    return f" in {'inches' if req.units == 'in' else req.units}" if req.units else ""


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
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.3g}" if 0.0001 <= abs(v) < 1 else f"{v:,.2f}".rstrip("0").rstrip(".")  # a watershed of 0.086 square miles is not one of 0.09
    if isinstance(v, list) and not v:
        return "none"
    if isinstance(v, list) and all(isinstance(x, (list, tuple)) and len(x) == 2 and all(isinstance(y, (int, float)) for y in x) for x in v):
        from ..research.reservoir import words

        return f"a table of {words(v)}"
    if isinstance(v, list) and all(isinstance(x, dict) and {"crest_elev_ft", "length_ft"} <= x.keys() for x in v):
        size = lambda x: f"which lets out {x['flow_at_top_cfs']:,.0f} cfs with the water at the top of the dam," if x.get("flow_at_top_cfs") else f"{_fmt(x['length_ft'])} ft long"  # noqa: E731
        return "; ".join(f"{x.get('name') or 'spillway'}, {size(x)} with its crest at {_fmt(x['crest_elev_ft'])} ft" for x in v)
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
    if k == "pick":
        if raw not in (req.choices or []):
            raise ValueError("Choose one of: " + ", ".join(req.choices or []) + ".")
        return raw
    if k == "yesno":
        t = str(raw).strip().lower()
        if t in ("yes", "y", "true"):
            return True
        if t in ("no", "n", "false"):
            return False
        raise ValueError("Answer yes or no.")
    if k in ("number", "integer"):
        try:
            v = number(raw)
        except ValueError as e:
            raise ValueError(f"{req.label} must be a number{in_units(req)}. {e}.") from None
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
        for i, x in enumerate(raw if req.path == "dam.outlets" else ()):
            who = x.get("name") or f"row {i + 1}"
            if x.get("crest_elev_ft") is None:
                raise ValueError(f"{who} needs the level of its crest.")
            if x.get("length_ft") is None and x.get("flow_at_top_cfs") is None:
                raise ValueError(f"{who} needs its length, or for a pipe or gates the flow that it lets out with the water at the top of the dam.")
        return raw
    s = str(raw).strip()
    if not s:
        raise ValueError(f"{req.label} cannot be empty.")
    return s


def set_value(draft: Draft, req: Requirement, raw: Any, source: str = "user: entered in guided setup") -> Any:
    v = coerce(req, raw)
    if req.path.startswith("cascade_dams."):
        answer_cascade(draft, req, v)
        return v
    if req.kind == "pick":
        answer_pick(draft, req, req.choices.index(v))
        return v
    if req.path == "dam.outlets":
        v = by_flow(draft, v)
    draft.record(req.path, v, source)
    _mark_reviewed(draft, req, "set by the engineer")
    return v


def by_flow(draft: Draft, outlets: list[dict]) -> list[dict]:
    """The rows with the length of a weir for each pipe and each gate whose flow at the top of the dam is given."""
    from ..project import weir_length

    top = draft.get("dam.crest_elev_ft")
    top = float(top) if top is not None else float(draft.get("dam.streambed_elev_ft") or 0.0) + float(draft.get("dam.height_ft") or 0.0)
    for x in outlets:
        if x.get("flow_at_top_cfs") is not None and x["crest_elev_ft"] >= top > 0:
            raise ValueError(f"The crest of {x.get('name') or 'the spillway'} ({x['crest_elev_ft']:,.1f} ft) lies at the top of the dam ({top:,.1f} ft) or above it, so nothing can run out there.")
    return [x if x.get("flow_at_top_cfs") is None else {**x, "length_ft": weir_length(x["flow_at_top_cfs"], x.get("coefficient") or 3.0, top - x["crest_elev_ft"])} for x in outlets]


def accept_suggestion(draft: Draft, req: Requirement, s: Suggestion) -> Any:
    v = coerce(req, s.value)
    kind = "" if s.source.startswith(("document:", "chat:", "research:")) else "research: "
    draft.record(req.path, v, f"{kind}{s.source_text()} (accepted {today()})")
    _mark_reviewed(draft, req, f"chose {s.named}")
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
    blocker = _compute_blocker(req, draft) if fb.kind == "compute" else ""
    if blocker:
        raise ValueError(f"{req.label} has no stand-in here. {blocker}")
    text = f"assumed: {fb.text} (accepted {today()})"
    if fb.kind in ("default", "assume") and fb.value is not None:
        draft.record(req.path, fb.value, text)
        # a value with an "assumed:" source still counts as provided; keep the note visible
    else:
        draft.record(req.path, None, text)
