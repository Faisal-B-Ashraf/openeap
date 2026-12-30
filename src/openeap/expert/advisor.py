"""Answers in plain words: what a HEC message means, what a variable does, why a flood looks odd, which value to take.

It runs with a small free model on this computer (Ollama), and it runs without any. OpenEAP does all it can by itself: it knows the answers to the questions that come up
in every study (known.py), it finds the pages of HEC's manuals, its own notes on known problems, the variables of the two programs and the numbers of the run, and it does
the sums. A question that one of its own answers or a sum meets gets that at once. For all others a model puts what was found into words. Then OpenEAP reads the answer: every number has to stand in what the model was given or in the question, every source it names has to be one of those, and a change has to be one that the lists
allow. An answer that fails gets one more try. If that fails too, the sources themselves are shown.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

from ..hec.settings import bare, coerce, said
from . import sums
from .finding import SEVERITIES, problems
from .known import Answer, known, note
from .library import Online, best, library, words

PAGES, PAGE_WORDS = 4, 120  # how many pages of the manuals a question gets, and how much of each
LONGEST = 160  # words in an answer
OWN = 6  # how many of OpenEAP's own answers are looked at: the right one is among them far more often than it is the first
HMS = re.compile(r"\b(?:hms|curve number|cn|lag|unit hydrograph|hyetograph|loss (?:method|rate)|transform|abstraction|baseflow|base flow|subbasin|rain\w*|precip\w*|storm|pmp|pmf|reservoir routing|muskingum|snyder|clark|scs|runoff)\b", re.I)
RAS = re.compile(r"\b(?:ras|mesh|cells?|breach\w*|cross[- ]sections?|manning\w*|2d|1d|courant|theta|culverts?|bridges?|weirs?|terrain|rasmapper|breaklines?|normal depth|boundary|htab|"
                 r"unstable|instab\w+|shallow water|diffusion|gates?|levees?|inundation|velocity|water surface)\b", re.I)
MINE = re.compile(r"\b(?:my|our|this|these|the) (?:\w+ ){0,2}(?:model|runs?|results?|dam|breach|flood|peak|reservoir|project|storm|mesh|cells?|road|pool|answer|numbers?)\b|\b(?:why (?:is|did|does|are)|did it|is it|does it|what happened|went wrong|looks? (?:odd|wrong|high|low|strange))\b", re.I)
CHANGE = re.compile(r"\b(?:set|change|make|use|put|switch|try|increase|raise|lower|reduce|decrease|enter|turn|double|halve|take|want)\b", re.I)
DID = re.compile(r"\b(?:I|we)(?:'ve| have| has)? (?:just |already |now )?(?:changed|set|ran|updated|fixed|corrected|adjusted|applied|modified|rerun|started)\b", re.I)
# a sentence says "time step", the lists say "computation interval"
ALIKE = {"timestep": "computation interval", "step": "interval", "dt": "computation interval", "roughness": "manning", "n": "manning", "cells": "cell", "mesh": "cell", "grid": "cell", "resolution": "cell",
         "spacing": "distance", "sections": "cross sections", "failure": "breach", "warmup": "settle", "initial": "start", "rain": "storm depth", "rainfall": "storm depth", "cn": "curve number", "tc": "lag",
         "concentration": "lag", "elevation": "level", "downstream": "downstream end", "boundary": "downstream slope", "road": "roads", "bridge": "roads", "culvert": "roads", "duration": "hours"}


@dataclass
class Source:
    """One thing the answer may rest on."""
    kind: str  # sum | answer | finding | problem | variable | run | page | online
    title: str
    text: str
    url: str = ""
    key: str = ""
    mark: float = 0.0  # of an answer or a note: the chance that it is the one asked for
    pages: tuple = ()  # of an answer or a note: (title, web address) of what it rests on

    @property
    def name(self) -> str:
        return {"sum": "Worked out by OpenEAP", "answer": "OpenEAP's own answer", "finding": "Found in your run", "problem": "OpenEAP's notes", "variable": "On your list", "run": "Your model", "page": "", "online": "Online"}[self.kind]


@dataclass
class Change:
    program: str  # hms | ras
    key: str
    label: str
    was: str
    to: Any
    shown: str


@dataclass
class Reply:
    text: str
    sources: list[Source] = field(default_factory=list)  # those it rests on, the most important first
    sure: str = "yes"  # yes | partly | no
    changes: list[list[Change]] = field(default_factory=list)  # what the question asks to set. More than one in a group: it fits them all, and the user picks
    by: str = ""  # the model that wrote it; empty: put together without one
    refused: list[str] = field(default_factory=list)  # what was wrong with answers that are not shown
    also: list[str] = field(default_factory=list)  # questions close to this one that OpenEAP can answer
    offer: Any = None  # tools.Offer: a run that answers the question, after the user's yes


# ------------------------------------------------------------------ what there is to know


def _note(k: str) -> Source:
    p = problems()[k]
    return Source("problem", p.title, _cut(note(p), 150), next(iter(p.pages()), ("", ""))[1], k, pages=tuple(p.pages()[:2]))


def _answer(mark: float, a: Answer) -> Source:
    of, _, k = a.id.partition(".")
    return Source("problem" if of == "problem" else "answer", a.title, a.text, a.pages[0][1] if a.pages else "", k if of == "problem" else a.id, mark, a.pages)


def _cut(text: str, most: int) -> str:
    w = text.split()
    return text if len(w) <= most else " ".join(w[:most]).rstrip(",;:") + " ..."


def program_of(question: str) -> str:
    h, r = len(HMS.findall(question)), len(RAS.findall(question))
    return "hms" if h > r else "ras" if r > h else ""


def _worth(q: list[str], text: str) -> float:
    """The share of the question's words that a text has."""
    t = set(words(text))
    return sum(w in t for w in q) / max(len(q), 1)


def _pages(question: str, n: int, program: str, version: str) -> list[Source]:
    out = []
    for p in library().search(question, n, program, version):
        out.append(Source("page", p.cite, _cut(best(p.text, question, PAGE_WORDS), PAGE_WORDS), p.url))
    return out


def _variables(question: str, sheets: dict[str, Any]) -> list[tuple[float, str, Any]]:
    """The variables on the lists that a question is about: (how well they fit, program, variable), the best first."""
    text = question
    for q in reversed(sums.quantities(question)):  # "1.5 hours" says nothing about which one
        text = text[:q.at] + " " + text[q.end:]
    text = CHANGE.sub(" ", re.sub(r"time[- ]step", "timestep", text.lower()))  # "double" asks for a change, it names no variable
    q = [w for t in re.findall(r"[a-z0-9]+", text) for w in words(ALIKE.get(t, t))]
    q = list(dict.fromkeys(q))
    if not q:
        return []
    out = []
    for program, sheet in sheets.items():
        for v in sheet.vars:
            label = set(words(v.label))
            name, also = label | set(words(v.key.replace(".", " ").replace("_", " "))), set(words(f"{v.group} {v.why}"))
            picks = set(words(" ".join(f"{k} {x}" for k, x in v.choices.items()).replace("_", " "))) if v.choices else set()
            hit = sum(1.0 if w in name else 0.6 if w in picks else 0.15 if w in also else 0.0 for w in q)
            if hit < 0.9:
                continue
            aside = 0.4 if v.key.startswith(("side_", "road_")) and not re.search(r"\b(?:side|tributary|road|street|bridge|culvert|highway|railroad)\b", question, flags=re.I) else 0.0
            named = len(label & set(q)) / max(len(label), 1)
            out.append((hit + 0.5 * named + 0.5 * (named == 1) - 0.02 * len(name) - 0.05 * v.advanced - aside, program, v))
    return sorted(out, key=lambda x: -x[0])


def _variable(program: str, v) -> Source:
    room = f" Allowed: {v.low:g} to {v.high:g}." if v.low is not None and v.high is not None else ""
    pick = " Choices: " + "; ".join(f"{k} = {x}" for k, x in list(v.choices.items())[:8]) + "." if v.choices else ""
    text = f"Now {said(v, v.value)}" + (f", OpenEAP suggests {said(v, v.suggested)}" if v.changed and not v.unsaid else "") + f". {v.why}{room}{pick}"
    return Source("variable", f"{v.label} [{program}:{v.key}]", _cut(text, 90), v.link, f"{program}:{v.key}")


def _run(run, findings: list) -> list[Source]:
    """The model at hand in a few lines: what it is, its peaks, and what the checks found."""
    from . import doctor

    d, out = run.project.dam, []
    said = [f"{d.name}: {d.height_ft:g} ft high" + (f", {d.normal_storage_acft:,.0f} acre-ft at normal pool" if d.normal_storage_acft else "") + "."]
    for sid, rows in doctor.numbers(run).items():
        a, b = rows[0], rows[-1]
        if a["peak_cfs"] and b["peak_cfs"]:
            said.append(f"{doctor.FLOODS.get(sid, sid)}: peak {a['peak_cfs']:,.0f} cfs at the dam, {b['peak_cfs']:,.0f} cfs at river mile {b['mile']:g}.")
    out.append(Source("run", "The model and its last results", " ".join(said)))
    for f in findings[:4]:
        fix = next((x.label for x in f.fixes if x.changes), "")
        out.append(Source("finding", f"{SEVERITIES[f.severity]}: {f.title}", _cut(f.says + " " + f.problem.means + (f" OpenEAP's first way out: {fix}." if fix else ""), 110), next(iter(f.problem.pages()), ("", ""))[1], f.id))
    return out


def sheets_of(run) -> dict[str, Any]:
    """The lists of variables of a project, as far as they can be filled in now."""
    from ..hec import session
    from ..hec.hms_model import HecError

    out = {}
    for program in ("ras", "hms"):
        try:
            out[program] = session.sheet(run, program)
        except (HecError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return out


def _known(sheets: dict[str, Any]) -> dict[str, float]:
    """Numbers of the model for sums whose question leaves them out."""
    if "ras" not in sheets:
        return {}
    v = sheets["ras"].values()
    pick = {"step.cell": v.get("cell_ft") or v.get("xs_spacing_ft"), "courant.cell": v.get("cell_ft") or v.get("xs_spacing_ft"), "courant.step": v.get("step_s"), "samuels.slope": v.get("outlet_slope")}
    return {k: float(x) for k, x in pick.items() if isinstance(x, (int, float)) and x > 0}


def gather(question: str, run=None, findings: Iterable = (), sheets: Optional[dict[str, Any]] = None, online: Optional[Online] = None, before: str = "", version: str = "") -> list[Source]:
    """Everything an answer to the question can rest on, the closest first. findings: what the checks found in the run; before: the question asked before this one."""
    from . import messages

    ask = f"{question} {before}" if before and len(words(question)) < 5 else question  # "and in 1D?" goes on with the question before
    q, program, sheets = words(ask), program_of(ask), sheets or {}
    out: list[Source] = []
    for w in sums.worked(ask, _known(sheets) if MINE.search(ask) else None):
        out.append(Source("sum", w.title, w.text, "", w.id))
    said = [f for of in ("ras", "hms") for f in messages.read(question, of) or messages.alike(question, of)]  # an error message in the question
    for f in said[:3]:
        s = _note(f.id)
        out.append(Source("problem", s.title, _cut(f"{f.says} {s.text}", 170), s.url, f.id))
    if run is not None and (MINE.search(ask) or not q):
        near = sorted(findings, key=lambda f: -_worth(q, f"{f.title} {f.says}"))
        out += _run(run, near)
    have = {s.key for s in out}
    out += [s for s in (_answer(m, a) for m, a in known().find(ask, OWN, program) if m >= known().near) if s.key not in have]
    top = _variables(ask, sheets)
    out += [_variable(a, v) for hit, a, v in top[:4] if hit > 0.55 * top[0][0]]
    if out or library().touches(ask):
        out += _pages(ask, PAGES, program, version)
    if online is not None:
        have = {s.url for s in out}
        out += [Source("online", p.cite, _cut(p.text, PAGE_WORDS), p.url) for p in online.search(ask, 3, program) if p.url not in have and p.text][:4]
    return out


# ------------------------------------------------------------------ a change asked for in words


def asked_changes(question: str, sheets: dict[str, Any]) -> tuple[list[list[Change]], str]:
    """(what sentences such as "make the time step 5 seconds" ask to set, what to say about a value that is so already). A group with more than one: the words fit
    them all, as "make the breach 80 ft wide" fits both floods, and the user picks."""
    if not sheets or not CHANGE.search(question) or re.match(r"\s*(?:what|why|which|how|when|where|does|do|is|are|can|should|would)\b", question, flags=re.I) and not re.search(
            r"\b(?:can|could|would) you\b", question, flags=re.I):
        return [], ""
    out, already = [], []
    parts = re.split(r"\s*(?:[,;]|\band\b)\s+", question)
    whole = [question] if len(parts) == 1 or not all(_fits(x, question, sheets) for x in parts) else parts
    for x in whole:
        fit = _fits(x, question, sheets)
        new = [c for c in (proposed(p, v, to) for _, p, v, to in fit) if c]
        if new:
            out.append(new)
        elif fit:
            already.append(f"{fit[0][2].label} is at {said(fit[0][2], fit[0][2].value)} already.")
    return out, " ".join(already)


def _fits(part: str, whole: str, sheets: dict[str, Any]) -> list[tuple[float, str, Any, Any]]:
    """The variables that a sentence can mean, with the value it gives them: the best one, and those that fit nearly as well."""
    out = []
    for hit, program, v in _variables(part, sheets):
        to = _value(part, v)
        try:
            x = None if to is None else coerce(v, to)
        except ValueError:
            continue
        if x is not None and _way(part if CHANGE.search(part) else whole, v.value, x):
            out.append((hit, program, v, x))
    return [f for f in out if f[0] >= 0.88 * out[0][0]][:4]


def _way(text: str, was: Any, to: Any) -> bool:
    """Not "lower it to 0.05" when it is 0.045 now."""
    if isinstance(was, bool) or not isinstance(was, (int, float)) or not isinstance(to, (int, float)):
        return True
    up, down = re.search(r"\b(?:increase|raise|double|higher|bigger|larger|longer|wider)\b", text, flags=re.I), re.search(r"\b(?:lower|reduce|decrease|halve|cut|smaller|shorter|narrower)\b", text, flags=re.I)
    return not (up and not down and to < was or down and not up and to > was)


DIMENSION = {"ft": ("length", 1.0), "miles": ("length", 5280.0), "mi": ("length", 5280.0), "s": ("time", 1.0), "seconds": ("time", 1.0), "min": ("time", 60.0), "minutes": ("time", 60.0), "hours": ("time", 3600.0),
             "hr": ("time", 3600.0), "cfs": ("flow", 1.0), "in": ("inches", 1.0), "inches": ("inches", 1.0), "acre-ft": ("volume", 1.0), "%": ("percent", 1.0), "sq mi": ("area", 1.0), "square miles": ("area", 1.0),
             "ft/ft": ("slope", 1.0)}


def _value(text: str, v) -> Any:
    """The value for one variable in a sentence, in the variable's own unit."""
    if v.kind == "yesno":
        off = re.search(r"\b(?:off|no|don't|do not|without|disable)\b", text, flags=re.I)
        return False if off else True if re.search(r"\b(?:on|yes|with|enable|use)\b", text, flags=re.I) else None
    numbers = v.kind == "choice" and v.choices and all(isinstance(k, (int, float)) and re.match(r"[\d.]+\b", str(x)) for k, x in v.choices.items())
    if v.kind == "choice" and not numbers:
        t = set(words(text)) - set(words(v.label))
        by = {k: set(words(f"{str(k).replace('_', ' ')} {x}")) for k, x in v.choices.items()}
        every = {w for w in t if sum(w in x for x in by.values()) > max(1, len(by) / 2)}  # a word that nearly all of them have picks none
        fit = sorted(((len((t - every) & x) / (3 + len(x)), str(k).lower() in re.findall(r"[a-z0-9_]+", text.lower()), k) for k, x in by.items()), key=lambda x: (x[1], x[0]), reverse=True)
        clear = fit and (fit[0][1] or fit[0][0] > 0.08 and (len(fit) == 1 or fit[0][0] > 1.3 * fit[1][0]))
        return fit[0][2] if clear else None
    if v.kind != "number" and not numbers:
        return None
    if isinstance(v.value, (int, float)):
        for pat, f in ((r"\b(?:double|twice)\b", 2.0), (r"\b(?:halve|half)\b", 0.5)):
            if re.search(pat, text, flags=re.I) and not sums.quantities(text):
                return _nearest(v, v.value * f) if numbers else round(v.value * f, 6)
    kind, f = DIMENSION.get(v.units, ("plain", 1.0))
    got = [q for q in sums.quantities(text) if q.kind in (kind, "plain")]
    after = [q for q in got if re.search(r"\b(?:to|=|at|of|with)\s*$", text[:q.at], flags=re.I)]  # "from 10 to 5": the one after "to"
    pick = after[-1:] if after else got if len(got) == 1 else []
    if not pick:
        return None
    x = pick[0].value / f if pick[0].kind == kind and kind != "plain" else pick[0].value
    return _nearest(v, x) if numbers else round(x, 8)


def _nearest(v, x: float) -> Any:
    """The number of a list of numbers that is meant, None when the list has none like it: HEC-RAS takes a step of 15 or 20 s, but none of 17."""
    k = min(v.choices, key=lambda k: abs(k - x))
    return k if abs(k - x) <= 0.02 * max(abs(x), 1e-9) else None


def proposed(program: str, v, to: Any) -> Optional[Change]:
    """The change if the list takes that value, else None."""
    try:
        x = coerce(v, to)
    except ValueError:
        return None
    if x == v.value or v.kind == "note":
        return None
    return Change(program, v.key, v.label, bare(v, v.value), x, said(v, x))


# ------------------------------------------------------------------ the model's part

SYSTEM = f"""You are the helper inside OpenEAP, a program that builds dam failure flood models in HEC-HMS and HEC-RAS for Emergency Action Plans. An engineer asks a question. You answer from the numbered sources: sums that OpenEAP worked out, what its checks found in this run, its notes on known problems, the variables of the model, and pages of HEC's manuals.

Rules:
- Use only the sources. If they do not answer the question, say in one sentence what is missing and set "sure" to "no". Never guess.
- Begin with the answer itself. At most {LONGEST - 40} words, short plain sentences, no headings.
- Every number you write must stand in a source or in the question, with its unit. Do no arithmetic: sums are done for you.
- Never call a model or a flood right, good or validated because the checks found nothing. Only an official source, such as FEMA's published model, a stream gauge or high water marks, can confirm it.
- "sources" holds the numbers of the sources you used, the most important first.
- You cannot change or run anything, so never say that you did."""
ASKED = """
- If the engineer asks for a change of a variable, put it in "change": its name as it stands in [ ] and the new value in that variable's unit. Else leave it out."""


def _schema(names: list[str]) -> dict:
    props: dict[str, Any] = {"answer": {"type": "string"}, "sources": {"type": "array", "items": {"type": "integer"}}, "sure": {"type": "string", "enum": ["yes", "partly", "no"]}}
    if names:
        props["change"] = {"type": "object", "properties": {"name": {"type": "string", "enum": names}, "value": {"type": "string"}}, "required": ["name", "value"], "additionalProperties": False}
    return {"type": "object", "properties": props, "required": ["answer", "sources", "sure"], "additionalProperties": False}


def prompt(question: str, found: list[Source], history: Iterable[tuple[str, str]] = ()) -> str:
    rows = [f"[{i}] {s.name + ': ' if s.name else ''}{s.title}\n{s.text}" for i, s in enumerate(found, 1)]
    talk = "\n".join(f"Engineer: {_cut(a, 60)}\nYou: {_cut(b, 80)}" for a, b in list(history)[-2:])
    return "Sources:\n\n" + "\n\n".join(rows) + (f"\n\nBefore this:\n{talk}" if talk else "") + f"\n\nQuestion: {question}"


def _figures(text: str) -> list[sums.Quantity]:
    return sums.quantities(re.sub(r"\[\d+(?:,\s*\d+)*\]", " ", text))  # not the numbers of the sources


def _same(a: float, b: float) -> bool:
    """The same number, or one rounded from the other."""
    if a == b or abs(a - b) <= 0.006 * max(abs(a), abs(b)):
        return True
    if a <= 0 or b <= 0 or not 0.9 < a / b < 1.1:
        return False
    return any(abs(float(f"{b:.{d}g}") - a) <= 1e-9 * a or abs(float(f"{a:.{d}g}") - b) <= 1e-9 * b for d in (1, 2, 3))


def wrong(answer: dict, found: list[Source], question: str) -> list[str]:
    """What keeps an answer from being shown."""
    text, out = str(answer.get("answer", "")).strip(), []
    if len(text) < 15:
        return ["It is empty."]
    if DID.search(text):
        out.append("It says that something was changed or run. You cannot do that.")
    given = _figures(question + "\n" + "\n".join(f"{s.title}\n{s.text}" for s in found))
    by = {(q.kind, q.value) for q in given}
    odd = []
    for q in _figures(text):
        if q.kind == "plain" and q.value in (0, 1, 2, 3, 4):
            continue
        near = (v for k, v in by if q.kind == k or "plain" in (q.kind, k))  # a source may write the unit at the head of a column
        if not any(_same(q.value, v) or q.kind != "plain" and _same(_bare(q.said), v) for v in near):
            odd.append(q.said)
    if odd:
        out.append(f"{', '.join(dict.fromkeys(odd))} {'stands' if len(odd) == 1 else 'stand'} in no source.")
    if len(text.split()) > 1.5 * LONGEST:
        out.append("It is too long.")
    return out


def _bare(said: str) -> float:
    m = re.match(sums.NUM, said)
    return float(m.group(1).replace(",", "")) if m else float("nan")


def ask(question: str, provider=None, run=None, findings: Iterable = (), sheets: Optional[dict[str, Any]] = None, online: Optional[Online] = None, history: Iterable[tuple[str, str]] = (),
        version: str = "", say: Callable[[str], None] = lambda s: None, seen: Callable[[list[Source]], None] = lambda found: None) -> Reply:
    """Answer one question. provider: guide.assistant's OllamaProvider or ClaudeProvider, or None to do without a model. seen: gets the sources before the model
    starts to write, which takes a minute on a computer without a graphics card."""
    from . import tools

    question, history = " ".join(question.split())[:4000], list(history)
    if (r := tools.answer(question, run)) is not None:
        return r
    if sheets is None:
        sheets = sheets_of(run) if run is not None else {}
    say("Looking it up")
    found = gather(question, run, findings, sheets, online, history[-1][0] if history else "", version)
    changes, already = asked_changes(question, sheets)
    if changes or already:  # no model is needed for that, and none could do it better
        v = {f"{p}:{x.key}": _variable(p, x) for p, sheet in sheets.items() for x in sheet.vars if any(c.key == x.key and c.program == p for g in changes for c in g)}
        said = [f"{g[0].label}: from {g[0].was} to {g[0].shown}." if len(g) == 1 else f"That fits {len(g)} variables. Which one do you mean?" for g in changes]
        return Reply(" ".join([*said, already]).strip(), list(v.values()), "yes", changes)
    if not found:
        return Reply("I find nothing about that in HEC's manuals or in this project. I can help with dam failure models in HEC-HMS and HEC-RAS: their variables, their error messages and their results.", [], "no")
    if provider is None or met(question, found, bool(history)):
        return plain(question, found)
    names = [s.key for s in found if s.kind == "variable" and s.key] if CHANGE.search(question) else []
    seen(found)
    system, text, bad = SYSTEM + (ASKED if names else ""), prompt(question, found, history), []
    say(f"{getattr(provider, 'name', 'The model')} is writing the answer")
    for again in range(2):
        try:
            got = provider.json(system, text + (f"\n\nYour last answer was not shown: {' '.join(bad)} Answer again and keep to the rules." if again else ""), _schema(names))
        except Exception as e:  # noqa: BLE001 - a model that is not there or cannot answer must not take the sources away
            bad.append(f"{type(e).__name__}: {e}"[:200])
            break
        now = wrong(got, found, question)
        if not now:
            return _reply(got, found, sheets, getattr(provider, "name", "a model"), bad)
        bad += now
    r = plain(question, found)
    r.refused = bad
    return r


def _reply(got: dict, found: list[Source], sheets: dict[str, Any], by: str, bad: list[str]) -> Reply:
    use = [found[i - 1] for i in dict.fromkeys(int(x) for x in got.get("sources") or [] if str(x).lstrip("-").isdigit()) if 1 <= i <= len(found)]
    sure = got.get("sure") if got.get("sure") in ("yes", "partly", "no") else "partly"
    if sure == "yes" and not use:
        sure = "partly"
    c, change = got.get("change") or {}, None
    if c.get("name"):
        program, _, key = str(c["name"]).partition(":")
        v = next((x for x in sheets[program].vars if x.key == key), None) if program in sheets else None
        q = sums.quantities(str(c.get("value", "")))
        change = proposed(program, v, q[0].value if v is not None and v.kind == "number" and q else c.get("value")) if v is not None else None
    return Reply(re.sub(r"\s*\[\d+(?:,\s*\d+)*\]", "", str(got["answer"]).strip()), use, sure, [[change]] if change else [], by, bad)


def met(question: str, found: list[Source], goes_on: bool = False) -> bool:
    """Whether OpenEAP can answer by itself: with a sum that the question holds all numbers for, or with one of its own answers. Not a question about one's own model, one
    that goes on with the one before, or two in one: those need the pieces put together."""
    if goes_on and len(words(question)) < 5 or question.count("?") > 1 or len(question.split()) > 40 or any(s.kind in ("finding", "run") for s in found):
        return False
    return any(s.kind == "sum" or s.kind in ("answer", "problem") and s.mark >= known().sure for s in found)


def plain(question: str, found: list[Source]) -> Reply:
    """The answer without a model: the sums, what the checks found, OpenEAP's own answer or note, and the sentences of the manuals that are closest to the question."""
    sure = known().sure
    first = [s for s in found if s.kind in ("sum", "finding") or s.kind == "problem" and not s.mark or s.mark >= sure]  # a note without a mark: its message stands in the question
    own, pages = [s for s in found if s.mark], [s for s in found if s.kind in ("page", "online")]
    also = [s.title for s in own if s.mark < sure or s not in first[:2]]
    if first:
        top = first[:1] if first[0].kind == "sum" or first[0].mark else first[:2]
        backed = [Source("page", t, "", u) for s in top for t, u in s.pages]
        return Reply("\n\n".join(s.text for s in top), [*top, *backed, *pages[:1 if backed else 3]], "partly" if first[0].kind == "finding" else "yes", also=also)
    v = [s for s in found if s.kind == "variable"][:1]
    if v and _worth(words(question), v[0].title) >= 0.4:
        return Reply(f"{v[0].title.partition(' [')[0]}. {v[0].text}", v + pages[:3], "partly", also=also)
    if own:
        s = own[0]
        return Reply(f"The closest question that OpenEAP has an answer to: {s.title}\n\n{s.text}", [s, *(Source("page", t, "", u) for t, u in s.pages), *pages[:2]], "partly", also=also[1:])
    return Reply("This is what the manuals say closest to it:\n\n" + "\n\n".join(f"{_cut(best(s.text, question, 60), 60)}\n({s.title})" for s in pages[:3]), pages[:3], "partly")
