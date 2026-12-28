"""Claude research agent.

Claude searches and reads the web (state dam safety records, inspection reports, design and
record drawings, bathymetric surveys, PMP studies, FEMA FIS reports and model availability,
critical downstream facilities) and writes what it finds into the evidence log.

Provenance is enforced in code:
  * record_fact only accepts a URL that Claude actually opened with web_fetch in this run
    (or an official-service URL), and the supporting quote must appear in that page's text.
  * Claude cannot change project.yaml. It can only propose an update; the research gate
    turns every proposal into a sign-off item, and `openeap apply-research` applies only
    approved ones.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Optional

try:
    import anthropic
except ImportError:  # optional dependency
    anthropic = None

from ..plain import Said
from .collect import collect, derive_proposals
from .evidence import EvidenceLog

DEFAULT_MODEL = "claude-opus-5-5"

SYSTEM = """You are the research stage of OpenEAP, working for a licensed dam safety engineer who is
preparing a draft Emergency Action Plan. Your job is to find facts about one dam in official and
authoritative sources and record each one with its source. You never estimate or invent a value.

Start with collect_official_sources (NID, USGS flow path and basin, 3DEP lidar, FEMA flood maps).
Then use web_search and web_fetch to look for, in this order:
 1. State dam safety program records for this dam: inspection reports, hazard classification letters,
    EAP status, deficiencies (search the state program's site and the owner's site).
 2. Design and as-built information: spillway type, crest elevation and width, principal and emergency
    spillway dimensions, normal pool, top of dam, stage-storage data (NRCS watershed work plans and
    owner documents often have these for flood-control dams).
 3. Reservoir surveys: bathymetric or sedimentation surveys that would change the storage curve.
 4. The applicable PMP study (HMR-51/52 or a state site-specific PMP study) and its 24-hr depth for
    this drainage area, if stated.
 5. The FEMA Flood Insurance Study (FIS) report for the community and whether the effective HEC-RAS or
    HEC-2 model for this stream can be obtained (FEMA Engineering Library / Map Service Center).
 6. Critical facilities and low-lying areas downstream: schools, hospitals, nursing homes, campgrounds,
    roads and bridges that flood first. Record only places named in a source.
 7. Other dams upstream or downstream that the official sources missed.

Rules:
- record_fact needs a URL you opened with web_fetch in this session and a short verbatim quote from
  that page that states the value. If you only saw a search snippet, fetch the page first.
- Use these keys where they fit: dam.height_ft, dam.crest_elev_ft, dam.crest_length_ft, dam.crest_width_ft,
  dam.normal_pool_elev_ft, dam.top_of_dam_elev_ft, dam.max_storage_acft, dam.normal_storage_acft,
  dam.surface_area_acres, dam.drainage_area_sqmi, dam.hazard_class, spillway.principal, spillway.emergency,
  spillway.emergency_crest_elev_ft, spillway.emergency_width_ft, reservoir.storage_survey,
  hydrology.pmp_study, hydrology.pmp_24hr_in, state.inspection_report, state.eap_status, fema.fis_report,
  fema.model_available, downstream.critical_facility, downstream.low_lying_area, watershed.other_dam.
  Numbers go in `value` as numbers with `units`. Note the datum of any elevation in `units`.
- Propose a project update (propose_update) only when a recorded fact clearly supersedes the project
  value. The engineer approves or rejects every proposal.
- When sources disagree, record both. Do not choose.
- Stop when the list is covered or sources run out. Finish with a short summary: what you found, what
  you could not find, and which proposals need the engineer's decision.
"""

TOOLS = [
    {"type": "web_search_20260318", "name": "web_search", "max_uses": 25},
    {"type": "web_fetch_20260318", "name": "web_fetch", "max_uses": 30, "max_content_tokens": 60000},
    {"name": "collect_official_sources",
     "description": "Query NID, USGS NLDI (flow path, mainstem dams, gages, basin), USGS 3DEP lidar (crest, streambed, pool) "
                    "and FEMA NFHL (effective study, 1% profile). Returns a summary of the facts recorded.",
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "list_facts", "description": "List recorded facts whose key starts with a prefix ('' for all).",
     "input_schema": {"type": "object", "properties": {"prefix": {"type": "string"}}, "required": ["prefix"], "additionalProperties": False}},
    {"name": "record_fact",
     "description": "Record one fact with its source. The URL must be a page you opened with web_fetch in this session, and the "
                    "quote must be copied from that page.",
     "input_schema": {"type": "object", "properties": {
         "key": {"type": "string"},
         "value": {"description": "number, text, or a small object"},
         "units": {"type": "string"},
         "source": {"type": "string", "description": "publisher and document title"},
         "url": {"type": "string"},
         "quote": {"type": "string", "description": "short verbatim quote from the page supporting the value"},
         "note": {"type": "string"}},
         "required": ["key", "value", "units", "source", "url", "quote"], "additionalProperties": False}},
    {"name": "propose_update",
     "description": "Propose a change to project.yaml backed by recorded facts. The engineer must approve it.",
     "input_schema": {"type": "object", "properties": {
         "field": {"type": "string", "description": "dotted project field, e.g. dam.normal_pool_elev_ft"},
         "value": {"description": "new value"},
         "reason": {"type": "string"},
         "fact_keys": {"type": "array", "items": {"type": "string"}}},
         "required": ["field", "value", "reason", "fact_keys"], "additionalProperties": False}},
]

ALLOWED_FIELDS = re.compile(r"^(dam\.[a-z_]+|hydrology\.[a-z_0-9]+|datum_offset_ft|downstream_dams_reviewed)$")


def go_on(content: list) -> Any:
    """What to answer when a response was cut off at its length limit. Each call in it wants a result, or the next request is refused."""
    return [{"type": "tool_result", "tool_use_id": b.id, "content": "The answer was cut off at its length limit, so this call did not run. Go on in smaller steps.", "is_error": True}
            for b in content if getattr(b, "type", None) == "tool_use"] or "Continue."


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip().lower()


class ResearchAgent:
    def __init__(self, run, client=None, model: str = DEFAULT_MODEL, effort: str = "high", max_turns: int = 60,
                 http=None):
        if client is None and anthropic is None:
            raise Said("The research agent needs the optional 'anthropic' package: pip install 'openeap[agent]'")
        self.run_ = run
        self.client = client or anthropic.Anthropic()
        self.model, self.effort, self.max_turns = model, effort, max_turns
        self.ev: EvidenceLog = run.evidence()
        self.http = http
        self.fetched: dict[str, str] = {}
        self.official_urls: set[str] = set()

    # ---- bookkeeping of what Claude actually read ----------------------------
    def _observe(self, content: list) -> None:
        for b in content:
            t = getattr(b, "type", None)
            if t == "web_fetch_tool_result":
                c = getattr(b, "content", None)
                url = getattr(c, "url", None)
                doc = getattr(c, "content", None)
                src = getattr(doc, "source", None)
                text = getattr(src, "data", None) if src is not None else None
                if url:
                    self.fetched[url] = text if isinstance(text, str) else ""

    def _url_ok(self, url: str) -> tuple[bool, Optional[str]]:
        u = url.rstrip("/")
        for k, text in self.fetched.items():
            if k.rstrip("/") == u:
                return True, text
        if any(u.startswith(o.split("?")[0].rstrip("/")) for o in self.official_urls):
            return True, None
        return False, None

    # ---- tools -------------------------------------------------------------
    def tool_collect_official_sources(self) -> dict:
        lines: list[str] = []
        collect(self.run_.project, self.ev, self.http, printer=lines.append)
        derive_proposals(self.run_.project, self.ev)
        self.ev.save()
        self.official_urls = {f.url for f in self.ev.facts}
        summ = {f.key: (f.value if not isinstance(f.value, list) or len(f.value) <= 12 else f"{len(f.value)} items")
                for f in self.ev.facts if f.key not in ("watershed.downstream_flowline", "downstream.overland", "dam.own_stream", "dam.watershed", "dam.crest_profile")}
        return {"steps": lines, "facts": summ, "proposals": [p.model_dump() for p in self.ev.proposals]}

    def tool_list_facts(self, prefix: str) -> list[dict]:
        return [{"key": f.key, "value": f.value if not isinstance(f.value, list) or len(f.value) < 15 else f"{len(f.value)} items",
                 "units": f.units, "source": f.source, "url": f.url, "origin": f.origin}
                for f in self.ev.facts if f.key.startswith(prefix)]

    def tool_record_fact(self, key: str, value: Any, units: str, source: str, url: str, quote: str, note: str = "") -> dict:
        ok, text = self._url_ok(url)
        if not ok:
            return {"accepted": False, "reason": "That URL was not opened with web_fetch in this session. Fetch it first."}
        if text is not None:
            if not quote.strip() or _norm(quote) not in _norm(text):
                return {"accepted": False, "reason": "The quote was not found in the fetched page text. Copy it exactly."}
        if not re.match(r"^[a-z_]+(\.[a-z0-9_]+)+$", key):
            return {"accepted": False, "reason": "Key must look like 'dam.height_ft'."}
        self.ev.add(key=key, value=value, units=units, source=source, url=url, origin="web", quote=quote[:500], note=note,
                    method="found by the Claude research agent; quote verified against the fetched page")
        self.ev.save()
        return {"accepted": True}

    def tool_propose_update(self, field: str, value: Any, reason: str, fact_keys: list[str]) -> dict:
        if not ALLOWED_FIELDS.match(field):
            return {"accepted": False, "reason": "Only dam.*, hydrology.*, datum_offset_ft and downstream_dams_reviewed can be proposed."}
        missing = [k for k in fact_keys if not self.ev.get(k)]
        if missing or not fact_keys:
            return {"accepted": False, "reason": f"Record the supporting facts first: {missing or 'none given'}"}
        self.ev.propose(field, value, reason, fact_keys, by="claude research agent")
        self.ev.save()
        return {"accepted": True, "note": "The engineer will approve or reject this in the research gate."}

    def dispatch(self, name: str, args: dict) -> Any:
        fn = getattr(self, f"tool_{name}", None)
        if fn is None:
            return {"error": f"unknown tool {name}"}
        return fn(**args)

    # ---- loop --------------------------------------------------------------
    def run(self, printer: Callable[[str], None] = print) -> str:
        d = self.run_.project.dam
        task = (f"Research {d.name} (NID {d.nid_id}), {d.county} County, {d.state}, on {d.river}, at {d.latitude}, {d.longitude}. "
                f"Owner: {d.owner}. Completed {d.year_completed}.")
        messages: list = [{"role": "user", "content": task}]
        for _ in range(self.max_turns):
            resp = self.client.beta.messages.create(
                model=self.model, max_tokens=16000, system=SYSTEM, tools=TOOLS, messages=messages,
                thinking={"type": "adaptive"}, output_config={"effort": self.effort},
                cache_control={"type": "ephemeral"},
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            )
            if resp.stop_reason == "refusal":
                return "The model declined to continue. Facts recorded so far are kept."
            if resp.stop_reason == "schema_enforcement_failed":
                continue  # its calls don't fit their forms: none of it counts, ask again
            self._observe(resp.content)
            for b in resp.content:
                if getattr(b, "type", None) == "text" and b.text.strip():
                    printer(b.text)
                elif getattr(b, "type", None) == "server_tool_use":
                    printer(f"  -> {b.name}({json.dumps(getattr(b, 'input', {}))[:110]})")
            messages.append({"role": "assistant", "content": resp.content})
            if resp.stop_reason in ("pause_turn",):
                continue
            if resp.stop_reason == "max_tokens":
                messages.append({"role": "user", "content": go_on(resp.content)})
                continue
            uses = [b for b in resp.content if getattr(b, "type", None) == "tool_use"]
            if not uses:
                self.ev.note("research agent finished")
                self.ev.save()
                return next((b.text for b in reversed(resp.content) if getattr(b, "type", None) == "text"), "")
            results = []
            for u in uses:
                printer(f"  -> {u.name}({json.dumps(u.input)[:110]})")
                try:
                    out = self.dispatch(u.name, dict(u.input or {}))
                    results.append({"type": "tool_result", "tool_use_id": u.id, "content": json.dumps(out, default=str)[:60000]})
                except Exception as e:
                    results.append({"type": "tool_result", "tool_use_id": u.id, "content": f"{type(e).__name__}: {e}", "is_error": True})
            messages.append({"role": "user", "content": results})
        self.ev.save()
        return "Stopped after the maximum number of turns; facts recorded so far are kept."
