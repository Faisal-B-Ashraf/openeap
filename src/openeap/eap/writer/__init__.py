"""The EAP writer: a small open language model on this computer, tuned to write the running text of a dam's Emergency Action Plan. It is optional, and OpenEAP writes the whole plan without it.

It gets a sheet of facts out of the project and its calculation record (facts.py), never the plan. Every text is held against its sheet by a program (checks.py). A text with a finding is asked for
again, and after three tries it stays out: the plan keeps OpenEAP's own wording there. The texts are kept beside the draft under the mark of what the model was asked, so a text whose facts have
changed since is no longer used. How it was trained and tested: docs/eap_writer.md."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable, Optional

import requests

from ...guide.assistant import _error, awake, ollama_base, ollama_status
from ...plain import write_text
from .. import words
from ..provenance import untraced_numbers
from . import checks, facts, tasks

MODEL = "openeap-eap-writer"  # as Ollama knows it
TRIES = 3
FILE = "eap_writer.json"
LEVEL = {1: "Level 1", 2: "Level 2", 3: "Level 3"}
ABOUT = {"purpose": "Statement of purpose", "project": "Project description", "downstream": "What a failure would do downstream"}
BY = "Written by OpenEAP's EAP writer, an AI model on this computer, and held against the project's numbers by a program. Read it before you approve this plan."


def there(base_url: Optional[str] = None) -> str:
    """The writer's name in Ollama, or nothing where Ollama or the model is missing."""
    return next((m for m in ollama_status(base_url)[1] if m.split(":")[0].split("/")[-1] == MODEL), "")


def install(gguf: Path, base_url: Optional[str] = None) -> None:
    """Give the model file to the Ollama on this computer. Nothing is downloaded."""
    base, h = ollama_base(base_url), hashlib.sha256()
    with gguf.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise RuntimeError(f"{gguf.name} is not a model file (GGUF).")
        f.seek(0)
        while x := f.read(1 << 22):
            h.update(x)
        mark = f"sha256:{h.hexdigest()}"
        if requests.head(f"{base}/api/blobs/{mark}", timeout=60).status_code != 200:
            f.seek(0)
            _ok(requests.post(f"{base}/api/blobs/{mark}", data=f, timeout=3600))
    _ok(requests.post(f"{base}/api/create", json={"model": MODEL, "files": {gguf.name: mark}, "stream": False}, timeout=3600))


def _ok(r: Any) -> Any:
    if r.status_code >= 400:
        raise RuntimeError(f"Ollama says: {_error(r)}")
    return r


def _asked(sheet: facts.Sheet) -> str:
    """What the model reads, in the form it was trained on. Written here and not by Ollama, so that no version of Ollama changes it."""
    said = "".join(f"<|im_start|>{m['role']}\n{m['content'].strip()}<|im_end|>\n" for m in tasks.prompt(sheet))
    return said + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def ask(sheet: facts.Sheet, turn: int = 0, model: str = MODEL, base_url: Optional[str] = None) -> str:
    """One text. The first try is the model's likeliest, a further one is another."""
    r = _ok(requests.post(f"{ollama_base(base_url)}/api/generate", timeout=1800, json={
        "model": model, "prompt": _asked(sheet), "raw": True, "stream": False, "keep_alive": "15m",
        "options": {"temperature": 0.5 if turn else 0, "seed": turn, "num_ctx": 4096, "num_predict": 450, "stop": ["<|im_end|>"]}}))
    d = r.json()
    return "" if d.get("done_reason") == "length" else str(d.get("response") or "").strip()


def _sheets(run) -> list[facts.Sheet]:
    rec = {k: {"value": run.record.get(k)} for k in run.record.values}
    for sid, q in words.peaks_at_dam(run.cache.get("ras")).items():  # HEC-RAS's flows count, not the quick estimate
        rec[f"breach.{sid}.peak_outflow_cfs"] = {"value": q}
    return facts.for_plan(run.project, rec)


def _mark(sheet: facts.Sheet) -> str:
    return hashlib.sha256(_asked(sheet).encode()).hexdigest()[:16]


def _kept(run) -> dict[str, dict]:
    try:
        d = json.loads((run.outdir / FILE).read_text(encoding="utf-8"))
        return {k: v for k, v in d["texts"].items() if isinstance(v, dict) and isinstance(v.get("text"), str)}
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return {}


def name(sheet: facts.Sheet) -> str:
    if sheet.task == "message":
        return f"First call at {LEVEL[sheet.level or 3]}"
    return ABOUT.get(sheet.task) or f"{LEVEL[sheet.level or 3]}: {sheet.facts['What is seen at the dam']}"


@awake()
def write(run, say: Callable[[float, str], None] = lambda share, words: None, ask: Callable[..., str] = ask) -> list[tuple[str, str]]:
    """Have every text of the plan written that is not there yet, and keep what passes. Gives back [(text, why it stays out)]. A stopped round goes on where it was."""
    sheets, kept, out = _sheets(run), _kept(run), []
    texts = {m: kept[m] for s in sheets if (m := _mark(s)) in kept}
    for i, s in enumerate(sheets):
        say(i / len(sheets), name(s))
        if (m := _mark(s)) in texts and not checks.for_plan(texts[m]["text"], s):
            continue
        texts.pop(m, None)
        for turn in range(TRIES):
            t = ask(s, turn)
            found = checks.for_plan(t, s)
            if not found:
                texts[m] = {"what": name(s), "text": t, "tries": turn + 1}
                break
        else:
            out.append((name(s), "; ".join(sorted({f"{kind}: {what}".rstrip(": ") for _, kind, what in found}))))
        write_text(run.outdir / FILE, json.dumps({"model": MODEL, "texts": texts}, indent=1, ensure_ascii=False))
    say(1.0, "done")
    return out


def kept_mark(run) -> str:
    """Changes with every text, so that an approval ends when one of them does."""
    return hashlib.sha256(json.dumps(sorted(v["text"] for v in _kept(run).values())).encode()).hexdigest()[:12]


def _steps(text: str) -> list[list[str]]:
    return [[n, " ".join(t.split()), ""] for n, t in re.findall(r"(?ms)^\s*(\d+)[.)]\s+(.*?)(?=^\s*\d+[.)]\s|\Z)", text)]


def _paras(text: str) -> list[tuple]:
    return [("p", " ".join(t.split())) for t in re.split(r"\n\s*\n", text) if t.strip()]


def _with_hec_ras(run, text: str) -> str:
    """What the model leaves out or no sheet has: which failure a flow belongs to, whether it is an estimate, and where HEC-RAS has run, that nobody has to fill in a time that Section 7 has."""
    if "cubic feet" in text and not re.search(r"storm|sunny|fair weather", text, re.IGNORECASE):  # with only one failure on the sheet it does not say which
        text += " The flow is that of a failure on a day without a storm."
    if not words.peaks_at_dam(run.cache.get("ras")):
        return text + " The flows are quick estimates: HEC-RAS has not computed them yet."
    deep = [v["value"].get("max_depth_ft") or 0 for k, v in run.record.values.items() if k.startswith("ras.structure.") and k.endswith(".sunny_day") and isinstance(v["value"], dict)]
    if not deep or "[TIME" not in text:
        return text
    said = "Section 7 gives the time and the depth that HEC-RAS computed at each place." + (" The failure without a storm brings less than 1 ft of water to every one of them." if max(deep) < 1 else "")
    return "\n\n".join(" ".join(said if "[TIME" in s else s for s in re.split(r"(?<=[.!?])\s+", t)) for t in re.split(r"\n\s*\n", text))


def put_in(run, sections: dict[str, list], known: list[float], taken: Any = ()) -> str:
    """Put the kept texts into the plan's sections, and say what was done. Nothing happens where none are kept. Each one is held against its sheet once more: numbers that have changed since keep it out.
    taken: sections that somebody else's text fills."""
    kept = _kept(run)
    if not kept:
        return ""
    good, sheets = {}, _sheets(run)
    more = [float(x) for s in sheets if (x := s.facts.get("More places on the maps"))]  # counted for the sheet, so the record has it nowhere
    for s in sheets:
        t = (kept.get(_mark(s)) or {}).get("text", "")
        if t and not checks.for_plan(t, s) and not (s.task in ABOUT and untraced_numbers(t, known, more)):
            good[name(s)] = (s, t)
    left = [name(s) for s in sheets if name(s) not in good]
    lead = lambda sid: next((i for i, b in enumerate(sections[sid]) if b[0] != "p"), len(sections[sid]))
    if ABOUT["purpose"] in good and "purpose" not in taken:
        after = re.search(r"The EAP follows .*", " ".join(b[1] for b in sections["purpose"] if b[0] == "p"))  # the guidelines stay named
        sections["purpose"] = _paras(good[ABOUT["purpose"]][1]) + ([("p", after.group(0))] if after else []) + sections["purpose"][lead("purpose"):]
    if ABOUT["project"] in good and "project" not in taken:
        sections["project"] = _paras(good[ABOUT["project"]][1]) + sections["project"][lead("project"):]
    if ABOUT["downstream"] in good:
        sections["project"] = sections["project"] + [("h3", ABOUT["downstream"]), *_paras(_with_hec_ras(run, good[ABOUT["downstream"]][1]))]
    calls = [(s, t) for s, t in good.values() if s.task == "message"]
    acts = [(s, t) for s, t in good.values() if s.task == "actions"]
    if calls or acts:
        letter = chr(ord("A") + sum(b[0] == "h3" and str(b[1]).startswith("Appendix ") for b in sections["appendices"]))
        new: list[tuple] = [("h3", f"Appendix {letter}: What to say and what to do, problem by problem"), ("p", BY + " The table of emergency levels in Section 4 decides which level applies.")]
        for s, t in calls:
            new += [("p", f"{name(s)}, to {s.listener}. Fill in what stands in brackets, then read it out:"), *_paras(t)]
        for s, t in acts:
            new += [("p", f"{name(s)[0].upper()}{name(s)[1:]}"), ("table", ["Step", "What the dam owner does", "Time done"], _steps(t))]
        sections["appendices"] = sections["appendices"] + new
    return (f"{len(good)} of {len(sheets)} texts in this plan were written by the EAP writer, an AI model on this computer, and passed OpenEAP's checks. Read them before you approve the plan."
            + (f" Not in the plan, because they are missing, their facts have changed or a check found something: {'; '.join(left)}." if left else ""))
