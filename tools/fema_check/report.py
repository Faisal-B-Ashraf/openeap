"""FEMA's 100-year flows out of the text of a county's flood insurance study, for streams whose flows its database leaves out.

The report's table "Summary of Discharges" names a stream, places on it, the drainage area there and the flows. It comes in two forms: the stream as a heading above its places, or in a column of its own (often broken over several lines).
The database gives such a stream no place on the map, so every row goes to one point and the drainage area says where it belongs (fema_check.with_nodes)."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Optional

NUMBER = re.compile(r"^<?(\d{1,3}(,\d{3})+|\d+(\.\d+)?|\.\d+|\*+|--+|N/A|-|\u2013|\u2014|\+)[*\d]?$")
TITLE = re.compile(r"summary\s+of\s+(peak\s+)?discharges", re.I)
HEADER = re.compile(r"table|summary|percent|chance|discharge|location|square|area", re.I)
ONE_PERCENT = {4: 2, 5: 3, 6: 3}  # which column: 10, 2, 1, 0.2 percent, or 10, 4, 2, 1, 0.2, or with another one behind the 1 percent
RISES = 1.03  # down the table the area gets smaller, and the flow may not get larger by more than this: else another stream has begun
FARTHEST = 0.05  # nor may the area fall below this share from one row to the next
MOST_PER_SQMI = 10000.0  # no 100-year flood is larger: the area was read wrong
FEWEST = 0.1  # a drainage area below this share of the row before, with a like flow, was read wrong


def plain(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", re.sub(r"\(.*?\)", "", s.lower()))).strip()


def _value(t: str) -> Optional[float]:
    try:
        return float(t.replace(",", "").strip("*<"))
    except ValueError:
        return None


def _numbers(line: str) -> Optional[tuple[str, list[Optional[float]]]]:
    """The words of a row and the drainage area and flows behind them."""
    words = line.split()
    k = len(words)
    while k and NUMBER.match(words[k - 1]):
        k -= 1
    if len(words) - k < 5:
        return None
    k, at = max(k, len(words) - 7), len(line)
    for w in reversed(words[k:]):
        at = line.rindex(w, 0, at)
    return line[:at].strip(), [_value(w) for w in words[k:]]


def rows(text: str) -> list[dict]:
    out, head = [], ""
    for page in text.split("\f"):
        if not TITLE.search(page) or len(re.findall(r"\.{8,}", page)) >= 5:  # the second is the list of contents
            continue
        lines = page.split("\n")
        usual = Counter(len(g[1]) for x in lines if (g := _numbers(x))).most_common(1)
        for i, line in enumerate(lines):
            if (got := _numbers(line)) is not None:
                area, *q = got[1][1:] if len(got[1]) == usual[0][0] + 1 and len(got[1]) > 5 and got[1][1] is not None else got[1]  # one number more than the other rows: the words end in one ("At County Road 179")
                cut = [plain(re.split(r"\s{2,}", x[:26].strip())[0]) if x[:12].strip() else "" for x in ([""] + lines + ["", ""])[i:i + 4]]
                out.append({"stream": plain(head), "words": plain(got[0]), "column": {" ".join(y for y in cut[a:b] if y) for a, b in ((0, 2), (0, 3), (1, 2), (1, 3), (1, 4))},
                            "sqmi": area, "cfs": q[ONE_PERCENT.get(len(q), 3)]})
            elif line.strip() and not re.search(r"\s\d[\d,.]*\s*$", line) and re.match(r"^\s{0,40}[A-Z]", line) and not HEADER.search(line):
                if i == 0 or not lines[i - 1].strip() or HEADER.search(lines[i - 1]):
                    head = line.strip()
    return out


def flows(text: str, stream: str) -> list[tuple[float, float]]:
    """(square miles, cfs of the 1% flood) of one stream, from its mouth up."""
    name, out = plain(stream), []
    for r in rows(text):
        named = r["words"].startswith(name + " ") and not r["words"].startswith(name + " trib")
        if not name or not r["sqmi"] or not r["cfs"] or not (r["stream"] == name or named or r["words"] == name or name in r["column"]):
            continue
        a, q = r["sqmi"], r["cfs"]
        if q > MOST_PER_SQMI * a:
            continue
        if out:
            a0, q0 = out[-1]
            if a < FEWEST * a0 and q > 0.5 * q0:
                continue
            if a > a0 or a < FARTHEST * a0 or q > RISES * q0:
                break
        out.append((a, q))
    return out


def nodes(folder: Path, streams: dict[str, list]) -> list[dict]:
    """In the form of Study.nodes. folder: with the report's volumes as text; streams: each with a point on it, lon and lat."""
    text = "\f".join(f.read_text(encoding="utf-8", errors="replace") for f in sorted(folder.glob("*V*.txt")) if not f.name.endswith(".pdf.txt"))
    return [{"stream": s, "at": at, "sqmi": a, "cfs": q} for s, at in streams.items() for a, q in flows(text, s)]
