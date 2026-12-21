"""The OpenEAP agent: Claude drives the pipeline, explains each gate, asks the engineer
for sign-offs, and writes the EAP narrative.

Design rules (enforced in code, not only in the prompt):
  * Every number comes from deterministic tools. Narrative Claude writes is checked by
    eap.provenance; an untraced number fails the EAP gate.
  * Claude can *request* a sign-off but cannot record one. `request_signoff` calls a
    human-facing callback (CLI prompt or web UI) and returns the person's decision.
  * Stages run in order. A stage whose upstream gate is closed is refused.

Uses the Claude Messages API with a manual tool loop so each sign-off is a
human-in-the-loop pause.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Optional

try:
    import anthropic
except ImportError:  # optional dependency
    anthropic = None

from .eap.build import SECTIONS
from .gates import Status
from .pipeline import STAGE_FUNCS, STAGES, Run

DEFAULT_MODEL = "claude-opus-5-5"

SYSTEM_PROMPT = """You are OpenEAP, an assistant to a licensed dam safety engineer preparing a draft
Emergency Action Plan (EAP) in FEMA P-64 format. You work through fixed stages:
research -> intake -> hydrology -> breach -> hydraulics -> eap. Each stage ends in a validation gate.
The research stage has already collected cited facts (official sources and the web); its gate
shows where those facts disagree with the project inputs. Walk the engineer through each one.

How you work:
- Run each stage with run_stage, read its gate report, and explain the findings to the
  engineer in plain, specific language: what was checked, the value, the expected range,
  and the source (for example Froehlich 2008, FEMA P-94, NOAA Atlas 14).
- A FAIL blocks the stage. Explain the cause and what input to change; do not try to
  work around it. Stop and report if a FAIL cannot be fixed with information you have.
- WARN and SIGNOFF items need the engineer's decision. Call request_signoff for each one
  with a short, neutral explanation that includes the evidence for and against. Never
  recommend approval of something you have doubts about, and never claim a sign-off
  happened unless request_signoff returned "approve".
- Hazard classification, the spillway design flood, which downstream dams count, PMP
  depth, and breach parameter selection are engineering judgments. Present them; the
  engineer decides.
- Do not state any number you did not get from a tool. When you write EAP narrative with
  write_section, use only values from get_values, and keep the plain language an emergency
  manager needs. write_section rejects text with untraced numbers; fix and resubmit.
- If hydraulic results are missing, tell the engineer to run HEC-RAS with the files from
  write_hec_setup and import the results; do not invent them.
- Finish with a short summary: gate status per stage, open items, and output file paths.
"""


def _tool(name: str, description: str, props: dict, required: list[str]) -> dict:
    return {
        "name": name,
        "description": description,
        "strict": True,
        "input_schema": {"type": "object", "properties": props, "required": required, "additionalProperties": False},
    }


TOOLS = [
    _tool("get_status", "Gate status for every stage run so far, with the items still blocking each gate.", {}, []),
    _tool("run_stage", "Run one pipeline stage and return its gate report. Stages must run in order; a stage is refused "
          "if the previous gate is closed.", {"stage": {"type": "string", "enum": STAGES}}, ["stage"]),
    _tool("get_values", "Read computed or input values from the calculation record whose key starts with a prefix "
          "(e.g. 'sdf.', 'breach.sdf.', 'ras.structure.'). Each value has units, method and reference.",
          {"prefix": {"type": "string"}}, ["prefix"]),
    _tool("request_signoff", "Ask the engineer to approve or reject one WARN or SIGNOFF item. Blocks until a person "
          "answers. Returns their decision and note.",
          {"check_id": {"type": "string"}, "explanation": {"type": "string", "description": "evidence and context for the engineer"}},
          ["check_id", "explanation"]),
    _tool("write_section", "Write the narrative paragraphs for one EAP section. Tables, figures and sub-headings stay. "
          "Numbers must trace to the calculation record.",
          {"section_id": {"type": "string", "enum": [s for s, _ in SECTIONS]}, "text": {"type": "string"}},
          ["section_id", "text"]),
    _tool("write_hec_setup", "Write the HEC-HMS and HEC-RAS setup sheets for the engineer to run the models.", {}, []),
]

SignoffCallback = Callable[[Run, Any, str], dict]


def cli_signoff_prompt(run: Run, check, explanation: str) -> dict:
    import click

    click.secho(f"\n[sign-off requested] {check.status.value} {check.id}", fg="cyan", bold=True)
    click.echo(f"  Finding: {check.message}")
    if check.reference:
        click.echo(f"  Reference: {check.reference}")
    click.echo(f"  Agent's explanation: {explanation}")
    choice = click.prompt("  approve / reject / defer", type=click.Choice(["a", "r", "d"]), default="d")
    if choice == "d":
        return {"decision": "deferred"}
    engineer = click.prompt("  Engineer name")
    note = click.prompt("  Note", default="", show_default=False)
    run.signoffs.record(check.id, "approve" if choice == "a" else "reject", engineer, note, check.value)
    return {"decision": "approve" if choice == "a" else "reject", "engineer": engineer, "note": note}


class EAPAgent:
    def __init__(self, run: Run, signoff_callback: SignoffCallback, model: str = DEFAULT_MODEL,
                 effort: str = "high", client: Optional[anthropic.Anthropic] = None, max_turns: int = 80):
        self.run_ = run
        self.signoff_callback = signoff_callback
        self.model = model
        self.effort = effort
        if client is None and anthropic is None:
            raise RuntimeError("The Claude agent needs the optional 'anthropic' package: pip install 'openeap[agent]'")
        self.client = client or anthropic.Anthropic()
        self.max_turns = max_turns
        self.narrative: dict[str, str] = {}

    # -- tools ---------------------------------------------------------------
    def _check(self, check_id: str):
        for rep in self.run_.reports.values():
            for c in rep.checks:
                if c.id == check_id:
                    return c
        return None

    def _report_json(self, rep) -> dict:
        log = self.run_.signoffs
        return {
            "stage": rep.stage,
            "summary": rep.summary(),
            "gate_open": rep.is_open(log),
            "checks": [
                {**c.as_dict(), "signed_off": log.approved(c.id, c.value) if c.status in (Status.WARN, Status.SIGNOFF) else None}
                for c in rep.checks if c.status != Status.PASS
            ],
            "passed": [c.id for c in rep.checks if c.status == Status.PASS],
        }

    def tool_get_status(self) -> dict:
        log = self.run_.signoffs
        return {s: {"gate_open": r.is_open(log), "blocking": [f"{c.status.value} {c.id}" for c in r.blocking(log)]}
                for s, r in self.run_.reports.items()}

    def tool_run_stage(self, stage: str) -> dict:
        i = STAGES.index(stage)
        if i > 0 and not self.run_.gate_open(STAGES[i - 1]):
            prev = STAGES[i - 1]
            return {"error": f"The '{prev}' gate is not open. Resolve its blocking items first.",
                    "blocking": [f"{c.status.value} {c.id}" for c in self.run_.reports[prev].blocking(self.run_.signoffs)]
                    if prev in self.run_.reports else ["not run"]}
        # re-run the prerequisite chain so cached intermediate results exist
        for s in STAGES[:i]:
            if s not in self.run_.reports:
                STAGE_FUNCS[s](self.run_)
        rep = STAGE_FUNCS["eap"](self.run_, self.narrative) if stage == "eap" else STAGE_FUNCS[stage](self.run_)
        self.run_.save()
        out = self._report_json(rep)
        if stage == "eap":
            out["files"] = {k: str(v) for k, v in self.run_.cache.get("eap_files", {}).items()}
        return out

    def tool_get_values(self, prefix: str) -> dict:
        vals = {k: v for k, v in self.run_.record.values.items() if k.startswith(prefix)}
        return vals if len(json.dumps(vals, default=str)) < 40_000 else {"error": "too many values; use a longer prefix",
                                                                         "keys": sorted(vals)[:200]}

    def tool_request_signoff(self, check_id: str, explanation: str) -> dict:
        c = self._check(check_id)
        if c is None:
            return {"error": f"unknown check id '{check_id}'"}
        if c.status not in (Status.WARN, Status.SIGNOFF):
            return {"error": f"'{check_id}' is {c.status.value}; only WARN and SIGNOFF items take a sign-off"}
        if self.run_.signoffs.approved(c.id, c.value):
            return {"decision": "approve", "note": "already signed off"}
        return self.signoff_callback(self.run_, c, explanation)

    def tool_write_section(self, section_id: str, text: str) -> dict:
        from .eap.build import _all_known_numbers
        from .eap.provenance import untraced_numbers

        bad = untraced_numbers(text, _all_known_numbers(self.run_))
        if bad:
            return {"accepted": False, "untraced_numbers": sorted(set(bad)),
                    "fix": "Use only values from get_values (rounded is fine) or remove the numbers."}
        self.narrative[section_id] = text
        return {"accepted": True, "note": "Run the eap stage to rebuild the document."}

    def tool_write_hec_setup(self) -> dict:
        from .hec import hms, ras

        if "breach" not in self.run_.reports:
            return {"error": "run the breach stage first"}
        files = hms.write_setup(self.run_, self.run_.outdir / "hec") + ras.write_setup(self.run_, self.run_.outdir / "hec")
        return {"files": [str(f) for f in files]}

    def dispatch(self, name: str, args: dict) -> Any:
        fn = getattr(self, f"tool_{name}", None)
        if fn is None:
            return {"error": f"unknown tool {name}"}
        return fn(**args)

    # -- loop ----------------------------------------------------------------
    def _create(self, messages: list) -> Any:
        return self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort},
            cache_control={"type": "ephemeral"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )

    def draft_narrative(self, printer: Callable[[str], None] = print) -> dict[str, str]:
        """Narrative-only mode for the web UI: no sign-offs (the UI records those), just
        read values and write sections that pass the provenance check."""
        self.signoff_callback = lambda *a: {"decision": "deferred", "note": "sign-offs are recorded in the UI"}
        self.run(printer, task=(
            "The stages have already been run. Use get_values to read the calculation record, then write "
            "narrative with write_section for the 'purpose', 'project' and 'response' sections: clear, plain "
            "language for emergency managers, two or three short paragraphs each. Do not run stages or request sign-offs."))
        return self.narrative

    def run(self, printer: Callable[[str], None] = print, task: Optional[str] = None) -> str:
        p = self.run_.project
        task = task or (
            f"Prepare the draft EAP for {p.dam.name} (NID {p.dam.nid_id}). Work through every stage, "
            "request the engineer's sign-off on each WARN/SIGNOFF item, write narrative for the "
            "purpose, project and response sections, build the EAP, and summarize."
        )
        messages: list = [{"role": "user", "content": task}]
        for _ in range(self.max_turns):
            resp = self._create(messages)
            if resp.stop_reason == "refusal":
                return "The model declined this request. No changes were made after this point."
            for b in resp.content:
                if b.type == "text" and b.text.strip():
                    printer(b.text)
            messages.append({"role": "assistant", "content": resp.content})
            if resp.stop_reason == "pause_turn":
                continue
            if resp.stop_reason == "max_tokens":
                messages.append({"role": "user", "content": "Continue."})
                continue
            uses = [b for b in resp.content if b.type == "tool_use"]
            if not uses:
                return next((b.text for b in reversed(resp.content) if b.type == "text"), "")
            results = []
            for u in uses:
                printer(f"  -> {u.name}({json.dumps(u.input)[:120]})")
                try:
                    out = self.dispatch(u.name, dict(u.input or {}))
                    results.append({"type": "tool_result", "tool_use_id": u.id, "content": json.dumps(out, default=str)})
                except Exception as e:  # report tool errors to the model instead of crashing
                    results.append({"type": "tool_result", "tool_use_id": u.id, "content": f"{type(e).__name__}: {e}", "is_error": True})
            messages.append({"role": "user", "content": results})
        return "Stopped after the maximum number of turns."
