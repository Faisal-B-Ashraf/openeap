"""Optional AI helper for guided setup.

Guided setup works without any AI: the engine knows what to ask, the file readers handle
tables, and every fallback is spelled out. An AI helper adds two things:

  * reading documents (reports, drawing notes, letters) and pulling out input values, and
  * a chat box that answers "what is this / where do I find it" and picks values out of what
    you type.

Pluggable providers:

  OllamaProvider  an open-source model running locally through Ollama (https://ollama.com). `openeap ai` says
                  which model fits this computer and downloads it. Nothing leaves your computer.
  ClaudeProvider  Claude through the Anthropic API (`pip install openeap[agent]` and a key).

Whatever the provider, a value is only offered if its quote is found word for word in the
document or in your message and the number in the quote matches. You still accept each one.
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import requests

from ..computer import awake
from .catalog import Catalog, Requirement, load_catalog
from .engine import ItemState, Suggestion, coerce

SCALAR_KINDS = ("number", "integer", "text", "choice")


# =============================================================================
# Providers
# =============================================================================


class Provider:
    name = "AI helper"
    chunk_chars = 12_000

    def json(self, system: str, prompt: str, schema: dict) -> dict:  # pragma: no cover - interface
        raise NotImplementedError


@dataclass(frozen=True)
class Model:
    """An open model that sat OpenEAP's exam (docs/training_record.md)."""
    name: str  # as Ollama knows it
    gb: float  # to download
    memory_gb: float  # what the computer should have
    says: str


MODELS = [Model("qwen3.5:9b", 6.6, 15.0, "the better of the two, for a computer with 16 GB of memory or more"),
          Model("qwen3.5:4b", 3.3, 7.0, "for a computer with 8 GB of memory")]


def memory_gb() -> float:
    """The memory of this computer, 0 when it cannot be told."""
    try:
        if sys.platform == "win32":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in ("total", "free", "page", "page_free", "virtual", "virtual_free", "more")]

            m = Status(size=ctypes.sizeof(Status))
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.total / 1e9
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (AttributeError, ValueError, OSError):
        return 0.0


def suggested_model(memory: Optional[float] = None) -> Model:
    """The model of the exam that fits this computer's memory."""
    m = memory_gb() if memory is None else memory
    return next((x for x in MODELS if m >= x.memory_gb), MODELS[-1])


def ollama_base(base_url: Optional[str] = None) -> str:
    base = base_url or os.environ.get("OLLAMA_HOST") or "http://localhost:11434"
    return (base if "://" in base else "http://" + base).replace("://0.0.0.0", "://127.0.0.1").rstrip("/")


class OllamaProvider(Provider):
    """A local open-source model served by Ollama (POST /api/chat, structured output via `format`)."""

    def __init__(self, model: Optional[str] = None, base_url: Optional[str] = None, timeout: float = 600.0,
                 num_ctx: int = 16384, most: int = 4000):
        self.base = ollama_base(base_url)
        self.timeout, self.num_ctx, self.most = timeout, num_ctx, most
        self.model = model or os.environ.get("OPENEAP_OLLAMA_MODEL") or self._first_model()
        self.name = f"{self.model} (local, Ollama)"
        self.chunk_chars = max(4000, int(num_ctx * 2.2))  # about 3.5 characters per token, leave room for the prompt

    def models(self) -> list[str]:
        r = requests.get(f"{self.base}/api/tags", timeout=10)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]

    def _first_model(self) -> str:
        """One of the models that sat the exam when it is there, else whichever there is."""
        ms = self.models()
        if not ms:
            raise RuntimeError("Ollama is running but has no models. `openeap ai --get` downloads the one that fits this computer.")
        return next((x.name for x in MODELS if x.name in ms), ms[0])

    def json(self, system: str, prompt: str, schema: dict) -> dict:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": prompt + "\n\nAnswer with JSON matching this schema:\n" + json.dumps(schema)}],
            "stream": False,
            "think": False,  # a model that thinks aloud first takes minutes on a computer without a graphics card, and some then leave the answer empty
            "format": schema,
            "keep_alive": "15m",
            "options": {"temperature": 0, "num_ctx": self.num_ctx, "num_predict": self.most},
        }
        r = requests.post(f"{self.base}/api/chat", json=body, timeout=self.timeout)
        if r.status_code >= 400:
            raise RuntimeError(f"Ollama says: {_error(r)}")
        d = r.json()
        try:
            return json.loads(d["message"]["content"])
        except ValueError:
            raise RuntimeError("The answer was cut off." if d.get("done_reason") == "length" else "The model did not keep to the form of the answer.") from None


def _error(r) -> str:
    try:
        return str(r.json().get("error") or r.reason)
    except ValueError:
        return str(r.reason)


@awake()
def pull(model: str, say: Callable[[float, str], None] = lambda share, words: None, base_url: Optional[str] = None) -> None:
    """Let Ollama download a model. say() hears the share that is there and how much that is in words. A stopped download goes on where it was."""
    total: dict[str, float] = {}
    have: dict[str, float] = {}
    with requests.post(f"{ollama_base(base_url)}/api/pull", json={"model": model, "stream": True}, stream=True, timeout=(10, 600)) as r:
        if r.status_code >= 400:
            raise RuntimeError(f"Ollama says: {_error(r)}")
        for line in r.iter_lines():
            d = json.loads(line) if line else {}
            if d.get("error"):
                raise RuntimeError(f"Ollama says: {d['error']}")
            if d.get("digest") and d.get("total"):
                total[d["digest"]], have[d["digest"]] = d["total"], max(d.get("completed", 0), have.get(d["digest"], 0))
                a, b = sum(have.values()), sum(total.values())
                say(a / b, f"{a / 1e9:.1f} of {b / 1e9:.1f} GB")
    say(1.0, "done")


class ClaudeProvider(Provider):
    """Claude through the Anthropic API."""

    chunk_chars = 400_000

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium", client: Any = None):
        if client is None:
            try:
                import anthropic
            except ImportError as e:
                raise RuntimeError("Claude needs the optional 'anthropic' package: pip install 'openeap[agent]'") from e
            client = anthropic.Anthropic()
        self.client, self.model, self.effort = client, model, effort
        self.name = f"Claude ({model})"

    def json(self, system: str, prompt: str, schema: dict) -> dict:
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if resp.stop_reason == "refusal":
            raise RuntimeError("Claude declined this request.")
        if resp.stop_reason == "max_tokens":
            raise RuntimeError("The answer was cut off; try a shorter document.")
        if resp.stop_reason == "schema_enforcement_failed":
            raise RuntimeError("Claude's answer did not fit the form that OpenEAP asked for. Try again.")
        text = next(b.text for b in resp.content if b.type == "text")
        return json.loads(text)


def ollama_status(base_url: Optional[str] = None) -> tuple[bool, list[str], str]:
    """(running, installed models, message)."""
    try:
        p = OllamaProvider.__new__(OllamaProvider)
        p.base = ollama_base(base_url)
        ms = p.models()
    except Exception:  # noqa: BLE001 - not there, not started, or something else on its port
        return False, [], "Ollama is not running on this computer. It is free: install it from https://ollama.com/download and start it."
    m = suggested_model()
    return True, ms, (f"Ollama is running with {len(ms)} model{'s' if len(ms) != 1 else ''}." if ms else f"Ollama is running but has no model yet. {m.name} fits this computer ({m.gb:g} GB to download).")


def claude_status() -> tuple[bool, str]:
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False, "Install the Claude extra: pip install 'openeap[agent]'."
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_PROFILE"):
        return True, "Claude is configured."
    return True, "Claude is installed; sign in with `ant auth login` or set ANTHROPIC_API_KEY."


def make_provider(kind: str, model: Optional[str] = None) -> Optional[Provider]:
    if kind in (None, "", "none"):
        return None
    if kind == "ollama":
        return OllamaProvider(model=model)
    if kind == "claude":
        return ClaudeProvider(model=model or "claude-opus-5-5")
    raise ValueError(f"unknown AI helper '{kind}' (none, ollama, claude)")


# =============================================================================
# Verification: the quote must be in the source text and carry the value
# =============================================================================


def _norm(s: str) -> str:
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace("\u00a0", " ")
    s = re.sub(r"-\s*\n\s*", "-", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def quote_in(quote: str, text: str, min_len: int = 8) -> bool:
    q, t = _norm(quote), _norm(text)
    if len(q) < min_len:
        return False
    return q in t or q.replace(" ", "") in t.replace(" ", "")


def _numbers(s: str) -> list[float]:
    out = []
    for m in re.finditer(r"(?<![\w.])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])-?\d+(?:\.\d+)?", s):
        try:
            out.append(float(m.group().replace(",", "")))
        except ValueError:
            pass
    return out


def verify(req: Requirement, value: Any, quote: str, text: str, min_quote: int = 8) -> tuple[Any, Optional[str]]:
    """(coerced value, None) if the value is supported by the quote and the quote by the text,
    else (None, reason)."""
    if not quote_in(quote, text, min_quote):
        return None, "the quote is not in the source text"
    try:
        v = coerce(req, value)
    except ValueError as e:
        return None, str(e)
    if req.kind in ("number", "integer"):
        if not any(abs(n - v) <= max(abs(v) * 5e-4, 0.005) for n in _numbers(quote)):
            return None, f"the number {v:g} is not in the quote"
    elif req.kind == "choice":
        if str(v).replace("_", " ").lower() not in _norm(quote).replace("_", " "):
            return None, f"'{v}' is not stated in the quote"
    elif str(v).lower() not in _norm(quote):
        return None, "the value is not in the quote"
    return v, None


# =============================================================================
# Reading documents
# =============================================================================


@dataclass
class Extraction:
    accepted: list[Suggestion] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)
    chunks: int = 0


DOC_SYSTEM = """You read dam engineering documents (inspection reports, design reports, record drawing notes,
state dam safety letters, reservoir surveys) and pull out the input values listed by the user.
Rules:
- Report a value only if the document states it explicitly for this dam. Never estimate, convert or calculate.
- Report the value in the units the document uses, and only if those units match the target units given.
- `quote` must be copied character for character from the document: the sentence or table row with the value.
- If two places give different values, report both.
- If nothing is found, return an empty list."""


def _targets(reqs: list[Requirement]) -> str:
    lines = []
    for r in reqs:
        opts = f" one of {r.options()}" if r.kind == "choice" else ""
        lines.append(f"- {r.path}: {r.label}{' [' + r.units + ']' if r.units else ''}{opts}")
    return "\n".join(lines)


def _schema(paths: list[str], with_reply: bool = False) -> dict:
    item = {"type": "object",
            "properties": {"path": {"type": "string", "enum": paths}, "value": {"type": "string"},
                           "quote": {"type": "string"}},
            "required": ["path", "value", "quote"], "additionalProperties": False}
    props: dict[str, Any] = {"values": {"type": "array", "items": item}}
    req = ["values"]
    if with_reply:
        props = {"reply": {"type": "string"}, **props}
        req = ["reply", "values"]
    return {"type": "object", "properties": props, "required": req, "additionalProperties": False}


def _chunks(text: str, size: int, overlap: int = 400) -> list[str]:
    if len(text) <= size:
        return [text]
    out, i = [], 0
    while i < len(text):
        out.append(text[i:i + size])
        i += size - overlap
    return out


def extract_from_document(provider: Provider, text: str, filename: str, catalog: Optional[Catalog] = None,
                          paths: Optional[list[str]] = None) -> Extraction:
    cat = catalog or load_catalog()
    reqs = [r for r in cat.items if r.kind in SCALAR_KINDS and (paths is None or r.path in paths)]
    by = {r.path: r for r in reqs}
    ex = Extraction()
    seen = set()
    for k, chunk in enumerate(_chunks(text, provider.chunk_chars)):
        ex.chunks += 1
        prompt = (f"Target inputs:\n{_targets(reqs)}\n\nDocument '{filename}'"
                  + (f" (part {k + 1})" if len(text) > provider.chunk_chars else "") + ":\n<document>\n" + chunk + "\n</document>")
        try:
            out = provider.json(DOC_SYSTEM, prompt, _schema(list(by)))
        except Exception as e:
            ex.rejected.append({"path": "", "value": "", "quote": "", "reason": f"helper error: {type(e).__name__}: {e}"})
            continue
        for it in out.get("values", []):
            r = by.get(it.get("path"))
            if r is None:
                continue
            v, why = verify(r, it.get("value"), it.get("quote", ""), text)
            if why:
                ex.rejected.append({**it, "reason": why})
                continue
            key = (r.path, str(v))
            if key in seen:
                continue
            seen.add(key)
            page = _page_of(it.get("quote", ""), text)
            ex.accepted.append(Suggestion(r.path, v, f"document: {filename}" + (f", page {page}" if page else ""),
                                          quote=it.get("quote", "").strip()))
    return ex


def _page_of(quote: str, text: str) -> Optional[int]:
    q = _norm(quote)
    page = None
    for m in re.finditer(r"\[page (\d+)\]", text):
        start = m.end()
        nxt = re.search(r"\[page \d+\]", text[start:])
        seg = text[start:start + (nxt.start() if nxt else len(text))]
        if q in _norm(seg):
            page = int(m.group(1))
            break
    return page


# =============================================================================
# Chat
# =============================================================================


@dataclass
class ChatReply:
    reply: str
    suggestions: list[Suggestion] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)


CHAT_SYSTEM = """You are the setup helper inside OpenEAP, an open-source tool that drafts dam Emergency Action Plans.
The engineer is filling in the inputs OpenEAP needs. You help by:
- explaining what an input is, why OpenEAP needs it and where engineers usually find it, using the catalog text given;
- explaining what OpenEAP will assume or calculate if they don't have it (the 'fallback'), and what the gate report will say;
- picking input values out of the engineer's own message.
Rules:
- Never supply dam data yourself. Values go in `values` only when the engineer's message states them; `quote` must be
  copied exactly from the engineer's message.
- Keep the reply under 120 words, plain language, no markdown tables.
- You cannot approve anything; approvals are a PE's sign-off in the gate report."""


def _item_text(s: ItemState) -> str:
    r = s.req
    fallback = f"none for this dam. {s.message}" if r.fallback.kind == "compute" and s.status == "missing" else f"{r.fallback.kind} {r.fallback.text}"
    return (f"{r.path} ({r.label}{', ' + r.units if r.units else ''}); status {s.status}; need {s.need}; "
            f"why: {r.why} get: {r.get} fallback: {fallback}")


def chat(provider: Provider, message: str, states: list[ItemState], current: Optional[ItemState] = None,
         history: Optional[list[tuple[str, str]]] = None) -> ChatReply:
    open_items = [s for s in states if s.ask or s.blocks]
    ctx = "\n".join(_item_text(s) for s in open_items[:25])
    cur = f"\nThe engineer is looking at: {_item_text(current)}" if current else ""
    hist = "\n".join(f"{who}: {txt}" for who, txt in (history or [])[-6:])
    prompt = (f"Inputs still open:\n{ctx}{cur}\n\nRecent conversation:\n{hist}\n\nEngineer: {message}")
    scalars = [s.req for s in states if s.req.kind in SCALAR_KINDS]
    by = {r.path: r for r in scalars}
    out = provider.json(CHAT_SYSTEM, prompt, _schema(list(by), with_reply=True))
    rep = ChatReply(str(out.get("reply", "")).strip())
    for it in out.get("values", []):
        r = by.get(it.get("path"))
        if r is None:
            continue
        v, why = verify(r, it.get("value"), it.get("quote", ""), message, min_quote=1)
        if why:
            rep.rejected.append({**it, "reason": why})
        else:
            rep.suggestions.append(Suggestion(r.path, v, "chat: stated by the engineer", quote=it.get("quote", "").strip()))
    return rep
