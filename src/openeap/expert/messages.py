"""Read what HEC-RAS and HEC-HMS say when they refuse a model or stop: which known problem it is, in plain words, with the program's own words as
evidence. A message nobody has seen before is passed on as it is, with the best pages of HEC's manuals, and is called unknown."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from functools import lru_cache

from .finding import Finding, Problem, problems

SEVERITY = {"ERROR": "stops", "WARNING": "check"}
NOISE = re.compile(  # lines that every run writes, or that only repeat that something went wrong
    r"map annotation settings|SystemExit|^\s*at |Traceback|^\s*File \"|ERROR (?:40052|20358)\b|WARNING 15303|NOTE \d+|JythonHms|Simulation run \".*\" failed"
    r"|^\W*$|^\d+\s*$|Completing Geometry|Preprocessing Geometry|Complete Process|Computation (?:Task|Speed)|Overall Volume Accounting|Unsteady Flow Computations", re.I)
TABLE = re.compile(r"(percent|volume|wsel|flow|accounting|minimum|maximum)\s+error|error\s+(percent|in|\(|iter)|\berror\b[\s\d.%-]*$|max\w* (cell )?wsel error", re.I)
BAD = re.compile(r"error|unstable|abort|fail|not found|invalid|cannot|unable|must |needs |not allowed|exceed|does not|missing|too (?:small|large|few|many)", re.I)


@lru_cache(maxsize=1)
def _known() -> list[tuple[Problem, re.Pattern, dict]]:
    return [(p, re.compile(s["match"], re.I), s) for p in problems().values() for s in p.says]


WORDS = {"FLOW-COMBINE": "inflow", "FLOW": "outflow", "ELEVATION": "water levels", "STORAGE": "storage"}  # HEC-HMS's names for its results


def _tell(template: str, m: re.Match) -> str:
    """The words of a pattern filled into its sentence: {what} as HEC wrote it, {What} with a capital letter."""
    d = {k: WORDS.get(t := re.sub(r"\s+", " ", v or "").strip(" ."), t) for k, v in m.groupdict().items()}
    return re.sub(r" {2,}", " ", template.format(**d, **{k.capitalize(): v[:1].upper() + v[1:] for k, v in d.items()}))


def read(text: str, of: str = "ras", run: str = "") -> list[Finding]:
    """The known problems in what a HEC program wrote, worst first; one finding per problem, whatever number of times it shows up."""
    text = (text or "").replace("\r\n", "\n")
    found: dict[str, Finding] = {}
    told: dict[str, list[str]] = {}
    taken: list[tuple[int, int]] = []
    for p, pattern, way in sorted(_known(), key=lambda x: bool(x[2].get("general"))):  # "X is not set for Y" comes last: a message with a page of its own has more to say
        if p.of != of or way.get("else") and p.id in found:
            continue
        for m in pattern.finditer(text):
            if way.get("general") and any(a < m.end() and m.start() < b for a, b in taken):
                continue
            taken.append(m.span())
            words = re.sub(r"\s+", " ", m[0]).strip()
            f = found.get(p.id)
            if f is None:
                level = re.match(r"(ERROR|WARNING)", words)
                f = found[p.id] = Finding(p.id, way.get("severity") or (SEVERITY[level[1]] if level else "stops"), "", confidence=0.97, source="hec", run=run)
                told[p.id] = []
            elif words.startswith("ERROR"):
                f.severity = "stops"
            if (t := _tell(way["tells"], m)) not in told[p.id]:
                told[p.id].append(t)
            if len(f.evidence) < 6 and words[:400] not in f.evidence:
                f.evidence.append(words[:400])
            for part, hint in (way.get("hints") or {}).items():
                if re.search(part, m["what"], re.I) and hint not in f.evidence:
                    f.evidence.append(hint)
            f.numbers.update({k: float(v.replace(",", "")) for k, v in m.groupdict().items() if v and re.fullmatch(r"-?[\d,]*\.?\d+", v)})
    for k, t in told.items():
        found[k].says = " ".join(t[:3]) + (f" And {len(t) - 3} more like it." if len(t) > 3 else "")
    stops = {k for k, f in found.items() if f.severity == "stops"}
    for k in list(found):  # what another problem brings along: that one is then what stopped the program
        after = problems()[k].after
        causes = [a for a in after if a in found]
        if k in stops:
            for a in causes:
                found[a].severity = "stops"
        if causes or "*" in after and any("*" not in problems()[j].after for j in stops - {k}):
            del found[k]
    return sorted(found.values(), key=lambda f: f.severity != "stops")


OURS = {"ras_too_long", "ras_stuck", "ras_no_results", "ras_held", "hms_held", "hms_no_results", "ras_path_long", "ras_solver_died", "ras_line_ends", "ras_terms",
        "ras_steady_run"}  # known by OpenEAP's own words, not HEC's; the last one's differ by two letters from those of a run that is no steady one


def _plain_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9][a-z0-9']*", text.lower())


@lru_cache(maxsize=1)
def _phrases() -> list[tuple[Problem, dict, str, list[str]]]:
    """The sentences that stand in the patterns, without the names and numbers around them."""
    out = []
    for p, pattern, way in _known():
        t = re.sub(r"\(\?![^()]*(?:\([^()]*\)[^()]*)*\)", "", pattern.pattern)  # what must not follow
        t = re.sub(r"\[(?:\\.|[^\]\\])*\](?:[*+?]\??|\{[^}]*\})?", "\n", t)
        t = re.sub(r"\\n[*+?]*", "\n", re.sub(r"\\s[*+?]*\??", " ", re.sub(r"\\[SdDwW][*+?]*\??", "\n", t)))
        t = re.sub(r"\(\?(?:P<\w+>|:)|[()|]\??[*+]?", "\n", t)
        t = re.sub(r"([\w\"/:.])\?", r"\1", re.sub(r"\\(\W)", r"\1", t))
        for x in t.split("\n"):
            w = _plain_words(x)
            if len(w) >= 4 and p.id not in OURS:
                out.append((p, way, " ".join(x.split()).strip(" :.,'\"?"), w))
    of = {}
    for p, _, _, w in out:
        of.setdefault(" ".join(w), set()).add(p.id)
    return [x for x in out if len(of[" ".join(x[3])]) == 1]  # one that two messages share tells neither


def _in_order(a: list[str], b: list[str]) -> int:
    """How many words of a stand in b in the same order. A word with a typing mistake counts."""
    same = lambda x, y: x == y or min(len(x), len(y)) > 4 and SequenceMatcher(None, x, y).ratio() >= 0.8  # noqa: E731
    row = [0] * (len(b) + 1)
    for x in a:
        now = [0]
        for j, y in enumerate(b):
            now.append(row[j] + 1 if same(x, y) else max(row[j + 1], now[j]))
        row = now
    return row[-1]


def alike(text: str, of: str = "ras", run: str = "") -> list[Finding]:
    """The known messages that a text holds in part or with typing mistakes, as when it was copied from a window by hand."""
    lines = [(x, _plain_words(x)) for x in re.split(r"\n|(?<=[.!?])\s", text or "") if x.strip()]
    lines = [(x, w) for x, w in lines if 4 <= len(w) <= 80][:60]
    found: dict[str, tuple[float, Finding]] = {}
    for p, way, phrase, w in _phrases():
        if p.of != of:
            continue
        for x, u in lines:
            n = _in_order(w, u)
            if n < 0.8 * len(w) or n < 0.6 * len(u) and n < 7:  # a few words of a message also stand in other sentences
                continue
            if n / len(w) + 0.01 * n > found.get(p.id, (0.0, None))[0]:
                level = re.match(r"ERROR|WARNING", phrase)
                f = Finding(p.id, way.get("severity") or (SEVERITY[level[0]] if level else "stops"), f'This looks like a message of {"HEC-RAS" if of == "ras" else "HEC-HMS"} that OpenEAP knows: "{phrase}".',
                            [x.strip()[:300]], confidence=0.75, source="hec", run=run)
                found[p.id] = (n / len(w) + 0.01 * n, f)
    return [f for _, f in sorted(found.values(), key=lambda x: -x[0])][:2]


def left_over(text: str, limit: int = 8) -> list[str]:
    """The lines that sound like trouble, for a message that is not known."""
    out = []
    for line in (text or "").splitlines():
        s = re.sub(r"\s+", " ", line).strip()
        if s and BAD.search(s) and not NOISE.search(s) and not TABLE.search(s) and s not in out:
            out.append(s[:300])
    return out[:limit]


def unknown(text: str, of: str = "ras", run: str = "") -> Finding:
    """A failure nobody has written down yet: HEC's words as they are, and where its manuals come closest."""
    from .library import library

    lines = left_over(text) or [x.strip()[:300] for x in (text or "").splitlines() if x.strip() and not NOISE.search(x)][-3:]
    f = Finding(f"{of}_unknown", "stops", f"{'HEC-RAS' if of == 'ras' else 'HEC-HMS'} stopped, and OpenEAP does not know this message yet.", lines, confidence=0.3,
                source="hec", run=run)
    if lines:
        f.evidence += [f"Closest in HEC's manuals: {p.book}, {p.title} ({p.url})" for p in library().search(" ".join(lines)[:400], 3)]
    return f


def explain(text: str, of: str = "ras", run: str = "") -> list[Finding]:
    """read(), or a known message that it comes close to, or the unknown one when nothing in it stops the program for a known reason."""
    found = read(text, of, run)
    if any(not any(pattern.search(ln) for p, pattern, _ in _known() if p.of == of) for ln in re.findall(r"ERROR \d{4,5}:.*", text or "")):  # HEC-HMS names a mistake that nobody has written down yet
        found = [f for f in found if "*" not in problems()[f.id].after]
    if any(f.severity == "stops" or f.id == "ras_steady_run" for f in found):  # a steady flow run that has finished is fine as it is
        return found
    close = [f for f in alike(text, of, run) if f.id not in {g.id for g in found}]
    return [*close, *found] if close else [unknown(text, of, run), *found]
