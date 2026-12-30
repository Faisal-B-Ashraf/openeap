"""testset.py <folder of dams> <test.jsonl> [list of dams] [seed]: the prompts of the test, five texts for each dam (id, messages); with a list only the dams on it; another seed draws other problems at the dams"""
import json
import sys
from pathlib import Path

from openeap.eap.writer import facts
from openeap.eap.writer import tasks

only = set(Path(sys.argv[3]).read_text().split()) if len(sys.argv) > 3 else None
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
n = 0
with open(sys.argv[2], "w", encoding="utf-8") as w:
    for d in sorted(Path(sys.argv[1]).iterdir()):
        if (d / "EAP_draft.md").exists() and (only is None or d.name in only):
            for s in facts.sheets(d, seed):
                w.write(json.dumps({"id": f"{s.dam}/{s.task}/{seed}", "messages": tasks.prompt(s)}) + "\n")
                n += 1
print(n, "test texts")
