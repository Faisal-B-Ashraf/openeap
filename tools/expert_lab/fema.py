"""Add FEMA P-946 to the library that OpenEAP searches: "Federal Guidelines for Inundation Mapping of Flood Risks Associated with Dam
Incidents and Failures" (July 2013), a publication of the U.S. government in the public domain.

    pdftotext -layout p946.pdf p946.txt
    python -I fema.py p946.txt library.jsonl.gz

The pieces go to the end of the library, so that the numbers of the pieces before them stay as they are. Run again, it replaces its own pieces.
"""
import gzip
import json
import re
import sys
from pathlib import Path

BOOK = "FEMA P-946"
URL = "https://www.ferc.gov/media/inundation-mapping-flood-risks-associated-dam-incidents-and-failures-fema-p-946"  # a federal page that holds the document
WORDS = 200
FOOT = re.compile(r"^\s*(9-AUG-13|\d+-\d+$|[A-C]-\d+$)")
HEAD = re.compile(r"^\s{0,8}(SECTION \d+|\d{1,2}\.\d(?:\.\d){0,3})\s+(\S.*)$")
FIGURE = re.compile(r"^\s*(Figure|Table) \d+-\d+:")


# the tables people ask for most, typed from the document because their cells do not survive the way into plain text: section -> title, text
TABLES = {
    "5.1": ("Table 5-1: hazard potential classification", "FEMA hazard potential classification system. Low hazard potential: loss of human life none expected; economic, environmental and lifeline losses low and generally limited to "
            "the owner. Significant hazard potential: loss of human life none expected; economic, environmental and lifeline losses yes. High hazard potential: loss of human life probable, one or more expected; "
            "economic, environmental and lifeline losses yes. Source: FEMA 333 (2004a)."),
    "5.2": ("Table 5-3: dam size classification", "USACE Federal dam size classification system, by height or by storage, whichever gives the larger category. Small: height 25 to 40 feet, storage 50 to 1,000 acre-feet. "
            "Intermediate: height 40 to 100 feet, storage 1,000 to 50,000 acre-feet. Large: height more than 100 feet, storage more than 50,000 acre-feet. Source: USACE (1979)."),
    "6.1.1": ("Table 6-1: reservoir pool levels for a fair weather failure", "Range of initial reservoir pool levels for a fair weather (non-hydrologic) analysis. Normal pool with normal stream flow and a piping failure: FEMA, FERC, "
              "MSHA, National Dam Safety Review Board, U.S. Department of the Interior. Invert of the auxiliary spillway: NRCS, U.S. Department of the Interior. Top of dam: NRCS. "
              "The normal pool elevation is recommended as the default for the fair weather failure."),
    "9.4": ("Table 9-3: typical breach parameters", "Typical breach parameters or range of parameters. Earth-fill dams: average breach width 1/2 to 5 times the dam height, side slope of breach 0:1 to 1:1, breach formation time 0.1 to 4 hours. "
            "Concrete gravity dams: breach width a multiple of monolith widths, side slope 0:1, breach formation time 0.1 to 0.5 hours. Concrete arch dams: breach width the entire dam width, side slope 0:1 to the slope of "
            "the valley wall, breach formation time nearly instantaneous, 0.1 hour or less."),
    "11.3.2.5": ("Table 11-2: time intervals on inundation maps", "Time intervals of the flood wave's arrival to include on inundation maps. 0 to 30 minutes after the breach: every 5 minutes. 30 to 90 minutes after the breach: every 10 minutes."),
    "11.3.3.1": ("Table 11-4: rounding on inundation maps", "Rounding recommendations for the annotation of an inundation map. Flood depth 1 ft, water surface elevation 1 ft, discharge 100 cubic feet per second, arrival time 5 minutes, "
                 "time to peak inundation 5 minutes, velocity 1 ft per second, depth times velocity 1 square foot per second. Source: USDOI, 2011."),
}


def blocks(lines: list) -> list:
    """(number, title, paragraphs) of every section, without the page's feet, running heads and pictures."""
    out, running = [], ""
    for i, raw in enumerate(lines):
        t = raw.replace("\f", "").rstrip()
        if FOOT.match(t):
            running = "next"
            continue
        if running == "next":
            if not t.strip():
                continue
            running = ""
            if len(t) - len(t.lstrip()) > 40:  # the title of the section, repeated at the top of each page
                continue
        m = HEAD.match(t)
        if m and len(m.group(2)) < 95 and "...." not in t:
            title = m.group(2).strip()
            if m.group(1)[0] == "S" or re.match(r"[A-Z]", title):
                title = title.capitalize() if title.isupper() and len(title.split()) > 1 else title
                more = lines[i + 1].strip() if i + 1 < len(lines) else ""
                if more.isupper() and len(more) > 5 and not HEAD.match(more):
                    title += " " + more.lower()
                out.append((m.group(1).replace("SECTION ", ""), title, []))
                continue
        if out:
            out[-1][2].append(t)
    return out


def paragraphs(lines: list) -> list:
    """The running text of a section: lines joined, bullets kept, drawings' labels and empty tables left out."""
    out = [""]
    for t in lines:
        s = t.strip()
        if not s or len(re.findall(r"\S {3,}\S", t)) >= 2:  # nothing, or a row of a table with its cells side by side
            out.append("")
            continue
        if FIGURE.match(t) or s.startswith("Source:"):
            out += [s, ""]
            continue
        if s[0] in "•–" or re.match(r"\d\. [A-Z]", s):
            out.append("- " + s.lstrip("•– "))
        elif out[-1].endswith("-") and s[0].islower():
            out[-1] += s
        else:
            out[-1] = f"{out[-1]} {s}".strip()
    return [re.sub(r"\s+", " ", p) for p in out if len(p.split()) > 3]


def pieces(text: str) -> list:
    lines = text.split("\n")
    first = next(i for i, x in enumerate(lines) if re.match(r"\s*SECTION 2\s+BACKGROUND\s*$", x))
    last = next((i for i, x in enumerate(lines) if i > first and re.match(r"\s*APPENDIX A", x, re.I)), len(lines))
    out, chapter = [], ""
    for number, title, body in blocks(lines[first:last]):
        if "." not in number:
            chapter = title
        buf, n = [], 0
        for p in paragraphs(body) + [None]:
            w = len(p.split()) if p else 0
            if buf and (p is None or n + w > WORDS):
                if n >= 12:
                    out.append({"book": BOOK, "title": f"{number} {title}", "head": "", "under": chapter, "url": f"{URL}#{number}", "text": "\n".join(buf)})
                buf, n = [], 0
            if p:
                buf.append(p)
                n += w
        if number in TABLES:
            head, words = TABLES[number]
            out.append({"book": BOOK, "title": f"{number} {title}", "head": head, "under": chapter, "url": f"{URL}#{number}", "text": words})
    return out


def glossary(text: str) -> list:
    """One piece per term. The terms stand in a column of their own on the left."""
    lines = text.split("\n")
    first = max(i for i, x in enumerate(lines) if re.match(r"\s*Appendix B\s*$", x) and i < len(lines) - 100 and "Glossary" in lines[i + 1] and len(x) < 20)
    entries: list = []
    for page in "\n".join(lines[first:]).split("\f"):
        rows = [x for x in page.split("\n") if x.strip() and not re.match(r"\s*(Appendix B|Glossary|B-\d+)\s*$", x)]
        starts = [len(x) - len(x.lstrip()) for x in rows if x.startswith(" " * 12)]
        if not starts:
            continue
        col = min(starts)
        for x in rows:
            left, right = x[:col].strip(), x[col:].strip()
            if left and left[0].isupper() and (not entries or re.search(r"[.)”]$", entries[-1][1])):
                entries.append([left, right])
            elif entries:
                e = entries[-1]
                e[0] = f"{e[0]}{'' if e[0].endswith('-') else ' '}{left}".strip()
                e[1] = f"{e[1]}{'' if e[1].endswith('-') and right[:1].islower() else ' '}{right}".strip()
    return [{"book": BOOK, "title": f"Glossary: {a}", "head": "", "under": "Glossary", "url": f"{URL}#glossary-{re.sub('[^a-z0-9]+', '-', a.lower()).strip('-')}", "text": f"{a}: {b}"} for a, b in entries if len(b.split()) > 4]


def main(text: Path, library: Path) -> None:
    whole = text.read_text(encoding="utf-8", errors="replace")
    new = pieces(whole) + glossary(whole)
    with gzip.open(library, "rt", encoding="utf-8") as f:
        old = [x for x in f if json.loads(x)["book"] != BOOK]
    with gzip.GzipFile(library, "wb", mtime=0) as z:
        for x in old:
            z.write(x.encode())
        for d in new:
            z.write((json.dumps(d, ensure_ascii=False) + "\n").encode())
    print(len(old), "pieces and", len(new), "of", BOOK, library.stat().st_size, "bytes")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
