"""Turn the copied HEC manuals (fetch_manuals.py; public pages of the U.S. Army Corps of Engineers) into the library that OpenEAP searches.

    python -I build_library.py <folder with the .jsonl files> <library.jsonl.gz>

Each entry is one piece of a page of up to some 250 words under its own heading, with the page's title and web address, so that an answer can cite it.
"""
import gzip
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

BOOKS = {"RASUM": "HEC-RAS User's Manual", "RAS1DTechRef": "HEC-RAS Hydraulic Reference Manual", "R2DUM": "HEC-RAS 2D User's Manual", "RMUM": "HEC-RAS Mapper User's Manual",
         "HGT": "HEC-RAS Guides and Tutorials", "RASAppGuide": "HEC-RAS Applications Guide", "RASTraining": "HEC-RAS Training", "RASKI": "HEC-RAS Known Issues", "RASRN": "HEC-RAS Release Notes",
         "HMSUM": "HEC-HMS User's Manual", "HMSTRM": "HEC-HMS Technical Reference Manual", "HMSAG": "HEC-HMS Applications Guide", "HMSGUIDES": "HEC-HMS Guides and Tutorials",
         "HMSTR": "HEC-HMS Training", "HMSVG": "HEC-HMS Validation Guide", "HMSRD": "HEC-HMS Rapid Digest"}
NOTICE = re.compile(r"do not copy, forward", re.I)  # class material that may not be passed on
WORDS = 250
SKIP = {"script", "style", "nav", "button", "svg", "noscript", "form", "footer", "header"}
BLOCK = {"p", "div", "li", "tr", "br", "table", "ul", "ol", "section", "pre", "blockquote", "dd", "dt"}


class Text(HTMLParser):
    """The text of a page as (level, text) blocks; level 1 to 6 for headings, 0 for text."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.buf, self.level, self.skip = [], [], 0, 0

    def handle_starttag(self, tag, attrs):
        if tag in SKIP:
            self.skip += 1
        if re.fullmatch("h[1-6]", tag):
            self.flush()
            self.level = int(tag[1])
        elif tag in BLOCK:
            self.flush()
            if tag == "li":
                self.buf.append("- ")
        elif tag in ("td", "th"):
            self.buf.append(" | ")

    def handle_endtag(self, tag):
        if tag in SKIP and self.skip:
            self.skip -= 1
        if re.fullmatch("h[1-6]", tag) or tag in BLOCK:
            self.flush()
            self.level = 0

    def handle_data(self, data):
        if not self.skip:
            self.buf.append(data)

    def flush(self):
        t = re.sub(r"\s+", " ", "".join(self.buf)).strip(" |")
        self.buf = []
        if t and t != "-":
            self.out.append((self.level, t))


def pieces(blocks, title):
    """(heading path, text) pieces of up to WORDS words, never across a heading."""
    path, text, n = [], [], 0
    for level, t in blocks + [(1, "")]:
        if level:
            if text:
                yield " > ".join(path[-2:]), "\n".join(text)
                text, n = [], 0
            path = path[:level - 1] + [t]
            path = [q for q in path if q and q != title]
            continue
        w = len(t.split())
        if n and n + w > WORDS:
            yield " > ".join(path[-2:]), "\n".join(text)
            text, n = text[-1:] if len(text[-1].split()) < 40 else [], 0
            n = sum(len(q.split()) for q in text)
        if w > 1.6 * WORDS:  # one very long paragraph
            words = t.split()
            for i in range(0, len(words), WORDS):
                yield " > ".join(path[-2:]), " ".join(words[i:i + WORDS])
            text, n = [], 0
            continue
        text.append(t)
        n += w


def titled(d: dict) -> str:
    """The page's title, with the version it speaks of where the manual keeps every version."""
    v = d.get("version")
    if d["space"] not in ("RASKI", "RASRN") or not v:
        return d["title"]
    return f"{d['title']} (HEC-RAS {v[0]}.{v[1]}{f'.{v[2]}' if v[2] else ''}{'' if v[3] else f' beta {v[4] or 1}'})"


def main(raw: Path, out: Path) -> None:
    seen, n, pages = set(), 0, {}
    with gzip.GzipFile(out, "wb", mtime=0) as z:
        for space, book in BOOKS.items():
            rows = [json.loads(x) for x in (raw / f"{space}.jsonl").open(encoding="utf-8")]
            for d in sorted(rows, key=lambda d: (not d.get("version"), d["title"])):
                title = titled(d)
                p = Text()
                p.feed(d["html"])
                p.flush()
                if any(NOTICE.search(t) for _, t in p.out):
                    continue
                for head, t in pieces(p.out, d["title"]):
                    if len(t.split()) < 8:
                        continue
                    key = re.sub(r"\W+", "", t.lower())[:400]
                    if key in seen:
                        continue
                    seen.add(key)
                    z.write((json.dumps({"book": book, "title": title, "head": head, "under": (d["path"] or [""])[-1], "url": d["url"], "text": t}, ensure_ascii=False) + "\n").encode())
                    n += 1
                    pages.setdefault(book, set()).add(d["url"])
    print(n, "pieces;", {k: len(v) for k, v in pages.items()}, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
