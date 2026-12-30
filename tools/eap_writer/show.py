"""show.py <out.jsonl> [count]: the texts and what the checks found, or only the counts"""
import collections
import json
import sys

rows = [json.loads(x) for x in open(sys.argv[1], encoding="utf-8")]
if len(sys.argv) == 2:
    for r in rows:
        print("==", r["dam"], r["task"], r["level"] or "", r["found"], "\n" + r["text"], "\n")
n = collections.Counter((h, k) for r in rows for h, k, _ in r["found"])
print(len(rows), "texts;", sum(any(h == "danger" for h, *_ in r["found"]) for r in rows), "with a dangerous error;", sum(bool(r["found"]) for r in rows), "with any;", dict(n))
