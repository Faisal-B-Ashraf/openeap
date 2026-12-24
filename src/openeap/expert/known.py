"""OpenEAP's own short answers to the questions that come up in a dam failure study, and how a question finds the right one.

The answers stand in data/answers/*.yaml, and OpenEAP's notes on known troubles (data/problems.yaml) are found the same way, with the words of people who see one (notes.yaml).
Each answer has some ways in which people ask for it, and names words that have to stand on a page of HEC's or FEMA's manuals
(tools/expert_lab/answers.py checks that and writes the pages down in pages.json). They need no AI: a question is compared with the ways of asking, by its words and,
where the small language encoder is there (meaning.py), by its meaning. What each kind of likeness counts was fitted to questions that an open model wrote
(tools/expert_lab/exam/ranking.py, data/ranking.json). An answer's mark is the chance that it is the one asked for.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from typing import Optional

import numpy as np

from .finding import problems
from .library import SAME, words

BOOKS = {"ras": "ras", "2d": "ras", "breach": "ras", "hms": "hms", "eap": "", "openeap": ""}  # which program a file of answers speaks of
# what people write around their question, such as "my model isn't working, what should I do?"
AROUND = re.compile(
    r"\b(?:my|our|the|this|a) (?:\w+ ){0,3}?(?:model|simulation|program|run|project|software|computer program)s? (?:in hec-?\w+(?: 2d)? )?(?:isn't|is not|won't|will not|is|keeps|says|doesn't|does not)"
    r"(?: \w+){0,2}?(?: working| running| acting (?:weird|strange|up))\b[^.?!]*[.?!]?|\bwhat (?:should|can|do) i (?:do|check|change|look at|need to do)[^.?!]*[.?!]?|"
    r"\bhow (?:do|can|should) i fix (?:it|this|that)[^.?!]*[.?!]?|\bhow to (?:fix|solve|resolve)(?: it| this)?[.?!]|\bwhat's (?:wrong|the fix|going on)[^.?!]*[.?!]?|\bwhat am i doing wrong[.?!]?|"
    r"\bwhat does (?:this|that|it) mean[.?!]?|\bin (?:hec-?ras|hec-?hms)(?: 2d)?\b|\bhec-?ras\b|\bhec-?hms\b", re.I)
TROUBLE = re.compile(r"\b(?:wrong|weird|strange|error|problem|fix|won't|isn't|not (?:work|run)|fail(?:s|ed) to|stuck|crash|says|why)\b", re.I)


@dataclass(frozen=True)
class Answer:
    id: str  # the file and the name in it: "breach.breach_size", or "problem.volume_error"
    asks: tuple  # ways to ask for it, the first of them its title
    text: str
    program: str = ""  # ras | hms | "" for both
    pages: tuple = field(default=(), compare=False)  # (title, web address) of the pages it rests on

    @property
    def title(self) -> str:
        return self.asks[0]


def _asked(text: str) -> list[str]:
    """The words of a question and what the manuals call them."""
    more = [w for q in re.findall(r"[a-z0-9]+", text.lower()) if q in SAME for w in words(SAME[q])]
    return list(dict.fromkeys(words(text) + more))


def _bare(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9.]+", text.lower())).rstrip(".")


def core(question: str) -> str:
    """A question without what people write around it."""
    t = " ".join(AROUND.sub(" ", question).split()).strip(" ,.;")
    return t if len(t.split()) >= 2 else question


def pieces(question: str) -> list[str]:
    """The sentences and clauses of a question."""
    return [x.strip() for x in re.split(r"(?<=[.?!;])\s+|, (?:but|and|so|even though) ", question) if len(x.split()) >= 3] or [question]


class Known:
    """How well each answer meets a question. FEATURES: likeness by meaning (m_) to the ways of asking, to the text and to the questions that an open model wrote for the answer (more), of
    the core of the question, all of it and its sentences; by words (w_) the same; how much of the question's words the answer has; whether it speaks of the other program; whether it is
    a note on a trouble and the question sounds like one."""

    FEATURES = ("m_core_ask", "m_core_text", "m_core_more", "m_ask", "m_text", "m_more", "m_part_ask", "m_part_text", "m_part_more", "w_core_ask", "w_ask", "w_way", "w_core_all", "w_all", "other",
                "trouble", "no_trouble")

    def __init__(self, answers: list[Answer], meaning=None, ranking: Optional[dict] = None):
        self.answers, self.meaning = answers, meaning
        n, told = len(answers), [set(_asked(" ".join(a.asks) + " " + a.text)) for a in answers]
        count: dict[str, int] = {}
        for t in told:
            for w in t:
                count[w] = count.get(w, 0) + 1
        self.rare = lambda w: math.log(1 + (n - count.get(w, 0) + 0.5) / (count.get(w, 0) + 0.5)) ** 2
        self.told = told
        self.ways = [(i, s, sum(map(self.rare, s)) ** 0.5) for i, a in enumerate(answers) for s in (set(_asked(x)) for x in a.asks)]
        self.of = np.array([i for i, _, _ in self.ways])
        self.by_title = {_bare(a.title): i for i, a in reversed(list(enumerate(answers)))}
        self.note = np.array([a.id.startswith("problem.") for a in answers])
        if meaning is not None:
            self.v_asks = meaning.vectors("asks", [x for a in answers for x in a.asks])
            self.v_text = meaning.vectors("texts", [a.text for a in answers])
            at, (v, of) = {a.id: i for i, a in enumerate(answers)}, meaning.more()
            self.v_more, self.of_more = v[[k in at for k in of]], np.array([at[k] for k in of if k in at], int)
        r = (ranking or {}).get("meaning" if meaning is not None else "words") or {}
        self.weight, self.none, self.sure, self.near = np.array([r.get("weights", {}).get(k, 0.0) for k in self.FEATURES]), r.get("none", 0.0), r.get("sure", 1.0), r.get("near", 0.0)

    def _by_meaning(self, text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Likeness to the closest way of asking, to the text, and to the closest of the ways and of the open model's questions."""
        v = self.meaning.of(text)
        ask = np.full(len(self.answers), -1.0)
        np.maximum.at(ask, self.of, self.v_asks @ v)
        more = ask.copy()
        np.maximum.at(more, self.of_more, self.v_more @ v)
        return ask, self.v_text @ v, more

    def _by_words(self, text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(likeness to the closest way of asking, how much of a way of asking the question has, how much of the question the answer has)"""
        q = set(_asked(text))
        size = sum(map(self.rare, q)) ** 0.5
        like, way = np.zeros(len(self.answers)), np.zeros(len(self.answers))
        if not size:
            return like, way, like
        for i, s, n in self.ways:
            if n and (both := q & s):
                hit = sum(map(self.rare, both))
                like[i], way[i] = max(like[i], hit / (size * n)), max(way[i], hit / n**2)
        return like, way, np.array([sum(map(self.rare, q & t)) for t in self.told]) / size**2

    def features(self, question: str, program: str = "") -> np.ndarray:
        """One row for each answer, one column for each of FEATURES."""
        short, n, none = core(question), len(self.answers), np.zeros(len(self.answers))
        like, way, all_ = self._by_words(question)
        like_core, _, all_core = self._by_words(short)
        m = [none] * 9
        if self.meaning is not None:
            m = [*self._by_meaning(short), *self._by_meaning(question)]
            m += [np.max(x, axis=0) for x in zip(*map(self._by_meaning, pieces(question)))]
        off = np.array([bool(program and a.program and a.program != program) for a in self.answers])
        bad = bool(TROUBLE.search(question))
        return np.column_stack([*m, like_core, like, way, all_core, all_, off, self.note & bad, self.note & (not bad)]).astype(float).reshape(n, len(self.FEATURES))

    def find(self, question: str, n: int = 3, program: str = "") -> list[tuple[float, Answer]]:
        """The answers that fit a question best, each with the chance that it is the one. program: 'ras' or 'hms' when the question sounds like one of them."""
        s = self.features(question, program) @ self.weight
        top = max(float(s.max()), self.none)
        p = np.exp(s - top)
        p /= p.sum() + math.exp(self.none - top)  # or none of them is
        if (i := self.by_title.get(_bare(question))) is not None:  # one of OpenEAP's own questions, picked from the list it offered
            p[i] = 1.0
        return [(float(p[i]), self.answers[i]) for i in np.argsort(-p, kind="stable")[:n]]


def read() -> list[Answer]:
    import yaml

    at = resources.files("openeap.expert").joinpath("data/answers")
    f = at.joinpath("pages.json")
    pages = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
    ways = {k: tuple(x.strip() for x in v.split("|")) for k, v in yaml.safe_load(at.joinpath("ways.yaml").read_text(encoding="utf-8")).items()}
    out = []
    for name, program in BOOKS.items():
        for a in yaml.safe_load(at.joinpath(f"{name}.yaml").read_text(encoding="utf-8")):
            key = f"{name}.{a['id']}"
            out.append(Answer(key, (*(x.strip() for x in a["ask"].split("|")), *ways.get(key, ())), " ".join(a["say"].split()), a.get("in", program), tuple(map(tuple, pages.get(key, ())))))
    more = yaml.safe_load(at.joinpath("notes.yaml").read_text(encoding="utf-8"))
    for k, p in problems().items():
        if not k.endswith("_unknown"):
            asks = (p.title, *(x.strip() for x in more.get(k, "").split("|") if x.strip()), *ways.get(f"problem.{k}", ()))
            out.append(Answer(f"problem.{k}", asks, note(p), p.of if p.of in ("ras", "hms") else "", tuple(p.pages()[:2])))
    return out


def note(p) -> str:
    """What OpenEAP knows about a trouble, as one text."""
    return p.means + (" Usual causes: " + "; ".join(x.rstrip(".") for x in p.causes[:4]) + "." if p.causes else "") + (" What helps: " + " ".join(p.fix[:3]) if p.fix else "")


@lru_cache(maxsize=1)
def known() -> Known:
    from .meaning import meaning

    f = resources.files("openeap.expert").joinpath("data/ranking.json")
    return Known(read(), meaning(), json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None)
