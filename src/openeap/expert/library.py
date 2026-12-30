"""Search the HEC manuals on this computer, and the web when the user allows it.

The library file holds the public manuals of HEC-RAS and HEC-HMS (user's manuals, reference manuals, guides, release notes, known issues)
and FEMA P-946 on dam breach studies and inundation maps, in short pieces, each with its title and web address, so that everything the expert says can point to its page. No AI is needed for it.
"""

from __future__ import annotations

import gzip
import json
import math
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib import resources
from typing import Iterable, Optional

import numpy as np

K1, B = 1.3, 0.6
TITLE, HEAD = 3, 2  # a word in the title of the page or of its section counts this many times
MEANING = 2.0  # what the likeness in meaning counts beside the words
ABOUT = 0.36  # the likeness (cosine) that some page has to a question on the subject. Of 180 such questions on the manuals' pages 5 stayed below, of 20 on other things 18
STOP = set("a an and are as at be by can do does for from has have how i if in into is it its may my not of on or our that the their then there "
           "these this to use used using user users was we what when where which will with you your".split())
# what people write -> what the manuals write
SAME = {"crash": "unstable error", "crashed": "unstable error", "blowup": "unstable", "blew": "unstable", "wiggle": "oscillation", "wiggles": "oscillation", "bouncing": "oscillation",
        "noisy": "oscillation", "timestep": "time step computation interval", "dt": "time step computation interval", "swe": "shallow water equations full momentum", "roughness": "manning roughness",
        "pmf": "probable maximum flood", "pmp": "probable maximum precipitation", "cn": "curve number", "tc": "time of concentration", "toc": "time of concentration", "bc": "boundary condition",
        "xs": "cross section", "xsec": "cross section", "dem": "terrain", "lidar": "terrain", "gis": "terrain mapper", "htab": "htab hydraulic table parameters", "piping": "piping breach",
        "clogged": "blocked obstruction debris", "clogging": "blocked obstruction debris", "sa": "storage area", "ice": "initial conditions elevation"}
HMS = ("HEC-HMS",)
RAS = ("HEC-RAS",)


@dataclass(frozen=True)
class Piece:
    book: str
    title: str
    head: str
    url: str
    text: str
    score: float = 0.0
    under: str = ""  # the page it stands under in the manual

    @property
    def cite(self) -> str:
        return f"{self.book}, {self.title}" + (f" ({self.head})" if self.head and self.head.lower() != self.title.lower() else "")

    @property
    def plain(self) -> str:
        """What the encoder reads."""
        return " ".join(f"{self.title}. {self.text}".split())


def words(text: str) -> list[str]:
    """The words of a text in a form in which 'cells', 'cell' and 'Cell' are one word."""
    return [stem(w) for w in re.findall(r"[a-z0-9]+(?:'s)?", text.lower()) if w not in STOP]


@lru_cache(maxsize=200_000)
def stem(w: str) -> str:
    w = w[:-2] if w.endswith("'s") else w
    if len(w) < 4 or w[0].isdigit():
        return w
    for end, put, least in (("ations", "", 4), ("ation", "", 4), ("ities", "", 5), ("ity", "", 5), ("ings", "", 4), ("ing", "", 4), ("ies", "y", 3), ("ied", "y", 3), ("ive", "", 5), ("ion", "", 5), ("ed", "", 4),
                            ("ly", "", 4), ("es", "", 4), ("s", "", 3), ("e", "", 4)):
        if w.endswith(end) and len(w) - len(end) >= least and not (end == "s" and w.endswith("ss")):
            w = w[:len(w) - len(end)] + put
            break
    return w[:-1] if len(w) > 4 and w[-1] == w[-2] and w[-1] not in "ls" else w


class Library:
    """Two ways to find a piece. By its words (BM25): a piece is good when it holds the question's rarer words, more so in its headings. And by its meaning, where the
    encoder is there: "how close together do I cut my sections" finds the page on cross section spacing."""

    def __init__(self, pieces: Iterable[Piece], meaning=None):
        self.pieces = list(pieces)
        self.meaning = meaning
        self.vectors = meaning.vectors("pages", [p.plain for p in self.pieces]) if meaning is not None else None
        posts: dict[str, dict[int, float]] = {}
        length = np.zeros(len(self.pieces))
        for i, p in enumerate(self.pieces):
            count: dict[str, float] = {}
            for part, times in ((p.text, 1), (p.title, TITLE), (p.head, HEAD), (p.under, 1)):
                for w in words(part):
                    count[w] = count.get(w, 0) + times
            for w, c in count.items():
                posts.setdefault(w, {})[i] = c
            length[i] = sum(count.values())
        n = len(self.pieces)
        norm = K1 * (1 - B + B * length / max(length.mean() if n else 1.0, 1.0))
        self.index = {}
        for w, at in posts.items():
            i, c = np.fromiter(at.keys(), int, len(at)), np.fromiter(at.values(), float, len(at))
            self.index[w] = (i, math.log(1 + (n - len(at) + 0.5) / (len(at) + 0.5)) * c * (K1 + 1) / (c + norm[i]))

    def __len__(self) -> int:
        return len(self.pieces)

    def _by_words(self, question: str) -> np.ndarray:
        asked = words(question)
        more = [w for q in re.findall(r"[a-z0-9]+", question.lower()) if q in SAME for w in words(SAME[q])]
        score = np.zeros(len(self.pieces))
        for w, weight in [(w, 1.0) for w in dict.fromkeys(asked)] + [(w, 0.6) for w in dict.fromkeys(more) if w not in asked]:
            if w in self.index:
                i, s = self.index[w]
                score[i] += weight * s
        return score

    def search(self, question: str, n: int = 5, program: str = "", version: str = "", per_page: int = 2) -> list[Piece]:
        """The best pieces. program: 'ras' or 'hms' to leave out the other program's books. version: leaves out notes on other versions of the program."""
        score = self._by_words(question)
        if self.vectors is not None and question.strip():
            score = score / max(score.max(), 1e-9) + MEANING * np.maximum(self.vectors @ self.meaning.of(question), 0.0)
        out, pages = [], {}
        for i in np.argsort(-score, kind="stable"):
            if len(out) == n or score[i] <= 0:
                break
            p = self.pieces[i]
            if program and p.book.startswith("HEC") and program.upper() not in p.book:
                continue
            of = re.search(r"\(HEC-\w+ ([\d.]+)", p.title)
            if of and version and not version.startswith(of.group(1)[:3]):
                continue
            page = p.url.split("?")[0]
            if pages.get(page, 0) >= per_page:
                continue
            pages[page] = pages.get(page, 0) + 1
            out.append(replace(p, score=float(score[i])))
        return out

    def touches(self, question: str) -> bool:
        """Whether the question has anything to do with what is in here. "What is the capital of France" has not."""
        if self.vectors is not None and question.strip():
            return float((self.vectors @ self.meaning.of(question)).max()) >= ABOUT
        return bool(self._by_words(question).any())

    def page(self, url: str) -> list[Piece]:
        return [p for p in self.pieces if p.url == url]

    def titled(self, title: str) -> Optional[Piece]:
        """The first piece of the page with this title."""
        if not hasattr(self, "_titles"):
            self._titles: dict[str, Piece] = {}
            for p in self.pieces:
                self._titles.setdefault(p.title.lower(), p)
        return self._titles.get(title.lower())


@lru_cache(maxsize=1)
def library() -> Library:
    """The manuals that come with OpenEAP. Reading and indexing them takes some two seconds, once."""
    from .meaning import meaning

    with gzip.open(resources.files("openeap.expert").joinpath("data/hec_library.jsonl.gz").open("rb"), "rt", encoding="utf-8") as f:
        return Library((Piece(d["book"], d["title"], d["head"], d["url"], d["text"], under=d.get("under", "")) for d in map(json.loads, f)), meaning())


# ------------------------------------------------------------------ live, on the web

HEC = "https://www.hec.usace.army.mil/confluence"
SPACES = {"ras": ("RASUM", "RAS1DTechRef", "R2DUM", "RMUM", "HGT", "RASAppGuide", "RASTraining", "RASKI", "RASRN"), "hms": ("HMSUM", "HMSTRM", "HMSGUIDES", "HMSAG", "HMSTR")}
WIKI = "https://en.wikipedia.org/w/api.php"
USGS = "https://pubs.usgs.gov/pubs-services/publication"
LONGEST = 300  # characters of a question sent to a web service


def clean(question: str, private: Iterable[str] = ()) -> str:
    """A question fit to leave this computer: without the names of the dam, its owner and places, coordinates, e-mail addresses and phone numbers."""
    q = " ".join(question.split())
    for w in sorted({x.strip() for x in private if x and len(x.strip()) > 2}, key=len, reverse=True):
        q = re.sub(rf"\b{re.escape(w)}\b", " ", q, flags=re.I)
    q = re.sub(r"\S+@\S+|https?://\S+|[A-Z]{2,3}\d{5,6}(?:S\d{3})?\b|-?\d{1,3}\.\d{4,}|\(?\d{3}\)?[ -]\d{3}-\d{4}|[A-Za-z]:\\\S+|/(?:home|Users)/\S+", " ", q)
    return " ".join(q.split())[:LONGEST]


def _plain(markup: str) -> str:
    import html

    t = re.sub(r"<(script|style)\b.*?</\1>", " ", markup, flags=re.S | re.I)
    t = re.sub(r"</(p|li|tr|h\d|div)>|<br\s*/?>", "\n", t, flags=re.I)
    t = html.unescape(re.sub(r"<[^>]+>", " ", t))
    return "\n".join(x for x in (" ".join(r.split()) for r in t.splitlines()) if x)


class Online:
    """Look things up while the user waits: HEC's own manual site, USGS publications and Wikipedia. All free and without a key."""

    def __init__(self, http=None, private: Iterable[str] = (), log=None):
        self.http, self.private, self.log = http or _http(), list(private), log or (lambda what: None)
        self.failed: list[str] = []

    def search(self, question: str, n: int = 4, program: str = "") -> list[Piece]:
        q = clean(question, self.private)
        if not q:
            return []
        out: list[Piece] = []
        for name, f in (("HEC", self.hec), ("USGS", self.usgs), ("Wikipedia", self.wikipedia)):
            try:
                self.log(f"{name}: {q}")
                out += f(q, n, program)
            except Exception as e:  # noqa: BLE001 - one source that is down must not stop the others
                self.failed.append(f"{name}: {type(e).__name__}")
        return out

    def hec(self, q: str, n: int = 4, program: str = "") -> list[Piece]:
        """HEC's public search over every manual, as it stands today."""
        spaces = SPACES.get(program, SPACES["ras"] + SPACES["hms"])
        cql = f'siteSearch ~ "{re.sub(chr(34), " ", q)}" and type = page and space in ({",".join(spaces)})'
        d = self.http.get_json(f"{HEC}/rest/api/content/search", {"cql": cql, "limit": n, "expand": "body.view,space"})
        out = []
        for r in d.get("results", []):
            text_ = _plain(r.get("body", {}).get("view", {}).get("value", ""))
            out.append(Piece(f"HEC online, {r.get('space', {}).get('name', '')}", r.get("title", "").lstrip("."), "", HEC + r["_links"]["webui"], best(text_, q)))
        return out

    def usgs(self, q: str, n: int = 3, program: str = "") -> list[Piece]:
        d = self.http.get_json(USGS, {"q": q, "page_size": n})
        return [Piece("USGS publications", r.get("title", ""), str(r.get("publicationYear", "")), f"https://pubs.usgs.gov/publication/{r.get('indexId', '')}", best(_plain(r.get("docAbstract") or ""), q))
                for r in d.get("records", [])[:n]]

    def wikipedia(self, q: str, n: int = 2, program: str = "") -> list[Piece]:
        d = self.http.get_json(WIKI, {"action": "query", "format": "json", "generator": "search", "gsrsearch": q, "gsrlimit": n, "prop": "extracts|info", "inprop": "url", "explaintext": 1, "exlimit": n, "exintro": 1})
        rows = sorted((d.get("query", {}).get("pages") or {}).values(), key=lambda r: r.get("index", 9))
        return [Piece("Wikipedia", r.get("title", ""), "", r.get("fullurl", ""), best(r.get("extract", ""), q)) for r in rows]


def best(text: str, question: str, most: int = 350) -> str:
    """The part of a page of up to `most` words that has the most to do with the question."""
    rows = [x for x in text.splitlines() if x.strip()]
    if sum(len(x.split()) for x in rows) <= most:
        return "\n".join(rows)
    asked, value = set(words(question)), []
    for x in rows:
        w = words(x)
        value.append(len(asked & set(w)) * 10 / (5 + len(w) ** 0.5) if w else 0.0)
    top, a, b = -1.0, 0, 0
    for i in range(len(rows)):
        n, s, j = 0, 0.0, i
        while j < len(rows) and (n == 0 or n + len(rows[j].split()) <= most):
            n, s, j = n + len(rows[j].split()), s + value[j], j + 1
        if s > top:
            top, a, b = s, i, j
    return " ".join("\n".join(rows[a:b]).split(" ")[:2 * most])


def _http():
    from ..net import Http

    return Http()


def lookup(question: str, n: int = 5, program: str = "", version: str = "", online: Optional[Online] = None) -> list[Piece]:
    """The manuals on this computer first, then the web when the user allowed it."""
    out = library().search(question, n, program, version)
    if online is not None:
        have = {p.title.lower() for p in out}
        out += [p for p in online.search(question, 3, program) if p.title.lower() not in have]
    return out
