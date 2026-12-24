"""Copy the HEC manuals from the U.S. Army Corps of Engineers' public documentation site, page by page, through the site's own API.

    python fetch_manuals.py <folder> [SPACE ...]      writes <folder>/<SPACE>.jsonl: {"space", "title", "url", "version", "when", "html"}

The site keeps a page's older texts as pages named ".Title v6.4". The newest text of every page is kept; known issues and release notes keep them all.
"""

from __future__ import annotations

import json
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SITE = "https://www.hec.usace.army.mil/confluence"
SPACES = ("RASUM RAS1DTechRef R2DUM RMUM HGT RASAppGuide RASTraining RASKI RASRN HMSUM HMSTRM HMSAG HMSGUIDES HMSTR HMSVG HMSRD").split()
EVERY_VERSION = {"RASKI", "RASRN"}
STEP = 25


def get(path: str, **q) -> dict:
    u = f"{SITE}/rest/api/{path}?{urllib.parse.urlencode(q)}"
    for wait in (2, 6, 20, None):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "openeap"}), timeout=90) as r:
                return json.load(r)
        except (OSError, ValueError):
            if wait is None:
                raise
            time.sleep(wait)
    raise AssertionError


def pages(space: str) -> list[dict]:
    cql = f'space="{space}" and type=page order by title'
    total = get("content/search", cql=cql, limit=1)["totalSize"]
    with ThreadPoolExecutor(3) as ex:
        got = ex.map(lambda i: get("content/search", cql=cql, limit=STEP, start=i, expand="body.view,version,ancestors")["results"], range(0, total, STEP))
        return [p for part in got for p in part]


OLD = re.compile(r"\.(.*?) v(\d+)\.?(\d*)\.?(\d*)[._ -]*(?:(beta)[._ ]*(\d*))?", re.I)


def newest(space: str, found: list[dict]) -> list[dict]:
    out: dict[tuple, dict] = {}
    for p in found:
        m = OLD.fullmatch(p["title"])
        title, version = (m.group(1), (int(m.group(2)), int(m.group(3) or 0), int(m.group(4) or 0), 0 if m.group(5) else 1, int(m.group(6) or 0))) if m else (p["title"], (0,))
        path = [OLD.sub(r"\1", a["title"]) for a in p.get("ancestors", []) if a.get("title")]
        path = [t for i, t in enumerate(path) if t != title and t not in path[:i]]
        key = (title, version if space in EVERY_VERSION else None)  # titles are unique within a manual
        row = {"space": space, "title": title, "path": path, "url": SITE + p["_links"]["webui"], "version": list(version) if m else [], "when": p["version"]["when"][:10],
               "html": p["body"]["view"]["value"]}
        old = out.get(key)
        if old is None or tuple(old["version"] or (0,)) < version:
            if len(re.sub(r"<[^>]+>|\s+", "", row["html"])) > 40 or old is None:
                out[key] = row
    return list(out.values())


def main(folder: Path, spaces: list[str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for space in spaces:
        t0 = time.time()
        found = pages(space)
        kept = newest(space, found)
        with open(folder / f"{space}.jsonl", "w") as f:
            for row in kept:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{space}: {len(found)} pages with all their versions, {len(kept)} kept, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:] or list(SPACES))
