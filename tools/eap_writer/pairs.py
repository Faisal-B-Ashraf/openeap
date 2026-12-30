"""pairs.py <held-out dams> <untrained.jsonl> <trained.jsonl> <page data.json> <key.json> [seed]: 20 pairs for the blind comparison. Drawn by a fixed seed before anybody has read them, sides by coin; the key goes into a file of its own."""
import json
import random
import re
import sys
from pathlib import Path

from openeap.eap.writer import facts

root, rnd = Path(sys.argv[1]), random.Random(int(sys.argv[6]) if len(sys.argv) > 6 else 20261228)
B, C = ({r["id"]: r["text"] for r in map(json.loads, open(f, encoding="utf-8"))} for f in sys.argv[2:4])
NAMES = {"actions": "What the owner does", "message": "Words for the phone call", "downstream": "What a failure does downstream", "project": "Project description", "purpose": "Statement of purpose"}
rows, key, used = [], {}, set()
for task, many in (("actions", 7), ("message", 6), ("downstream", 3), ("project", 2), ("purpose", 2)):
    pool = sorted(i for i in C if f"/{task}/" in i)
    rnd.shuffle(pool)
    pool.sort(key=lambda i: i.split("/")[0] in used)  # another dam each time
    for i in pool[:many]:
        dam, _, seed = i.split("/")
        used.add(dam)
        s = {x.task: x for x in facts.sheets(root / dam, int(seed))}[task]
        rows.append((i, NAMES[task], s))
rnd.shuffle(rows)
out = []
for k, (i, name, s) in enumerate(rows, 1):
    swap = rnd.random() < 0.5
    a, b = (C[i], B[i]) if swap else (B[i], C[i])
    key[f"p{k:02d}"] = {"id": i, "A": "trained" if swap else "untrained", "B": "untrained" if swap else "trained"}
    what = f"Level {s.level}: {s.seen or 'nobody has said what is seen'}" + (f". Call to {s.listener}" if s.listener else "") if s.level else ""
    clean = lambda t: re.sub(r"\n{3,}", "\n\n", t.replace("**", "")).strip()  # noqa: E731
    out.append({"id": f"p{k:02d}", "kind": name, "dam": s.facts["Dam"], "place": s.facts.get("Place", ""), "what": what, "facts": [[x, y] for x, y in s.facts.items() if x != "Dam"], "A": clean(a), "B": clean(b)})
Path(sys.argv[4]).write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8")
Path(sys.argv[5]).write_text(json.dumps(key, indent=1), encoding="utf-8")
print(len(out), "pairs; trained is A in", sum(v["A"] == "trained" for v in key.values()))
