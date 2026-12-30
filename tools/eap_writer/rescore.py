"""rescore.py <folder of dams> <out.jsonl>: the checks once more on texts that are already written, for when the checks have changed"""
import json
import sys
from pathlib import Path

from openeap.eap.writer import checks
from openeap.eap.writer import facts

f = Path(sys.argv[2])
sheets: dict = {}
rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()]
for r in rows:
    if r["dam"] not in sheets:
        sheets[r["dam"]] = {s.task: s for s in facts.sheets(Path(sys.argv[1]) / r["dam"])}
    r["found"] = checks.check(r["text"], sheets[r["dam"]][r["task"]])
f.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
