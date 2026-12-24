"""Check OpenEAP's own short answers against HEC's manuals: every answer names a pattern that has to stand on one page of the library.

    python answers.py          which page backs each answer, and which has none
    python answers.py write    the same, and write the pages into src/openeap/expert/data/answers/pages.json
"""
import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from openeap.expert.library import library  # noqa: E402

DATA = ROOT / "src/openeap/expert/data/answers"


def pages_of(a: dict, of: str, most: int = 2) -> list:
    """The best pages for an answer among those that hold its proof: the nearer to the question and the answer, the better."""
    L = library()
    r = re.compile(str(a["proof"]), re.I | re.S)
    asks = " ".join(x.strip() for x in a["ask"].split("|"))
    program = {"ras": "ras", "2d": "ras", "breach": "ras", "hms": "hms"}.get(of, "")
    out, seen = [], set()
    for p in L.search(f"{asks} {a['say']}", 400, a.get("in", program), per_page=30):
        if p.url not in seen and r.search(" ".join(f"{p.title}. {p.text}".split())):
            seen.add(p.url)
            out.append(p)
            if len(out) == most:
                break
    return out


def main() -> None:
    none, back = [], {}
    for f in sorted(x for x in DATA.glob("*.yaml") if x.stem not in ("notes", "ways")):  # these two hold ways of asking, no answers
        for a in yaml.safe_load(f.read_text(encoding="utf-8")):
            a["id"] = f"{f.stem}.{a['id']}"
            assert a["id"] not in back, a["id"]
            got = pages_of(a, f.stem) if a.get("proof") else []
            back[a["id"]] = [[p.cite, p.url] for p in got]
            if not got and a.get("proof"):
                none.append(a["id"])
            if "-v" in sys.argv:
                r = re.compile(str(a["proof"]), re.I | re.S) if a.get("proof") else None
                for p in got[:1]:
                    m = r.search(" ".join(f"{p.title}. {p.text}".split()))
                    print(f"{a['id']}: {p.cite} | {m.group(0)[:260]}")
    print(f"{len(back)} answers, {len(none)} without a page: {' '.join(none)}")
    if "write" in sys.argv:
        (DATA / "pages.json").write_text(json.dumps(back, indent=0, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
