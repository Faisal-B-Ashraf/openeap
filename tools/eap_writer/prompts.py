"""prompts.py <folder of dams> <prompts.jsonl> [seeds]: the training prompts. Every seed draws another problem at the dam for the actions and the message; the three descriptions are taken once."""
import json
import sys
from pathlib import Path

from openeap.eap.writer import facts
from openeap.eap.writer import tasks

HELD = set((Path(__file__).resolve().parents[1] / "expert_lab" / "held_out.txt").read_text().split())
HELD |= set((Path(__file__).resolve().parent / "test_dams.txt").read_text().split())  # the test of the third training
LEFT_OUT = {"IL00450", "SC00695", "SC01151", "MD00046"}  # unclear which bank is the dam, no name on record, and the worked example
seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 2
n = 0
with open(sys.argv[2], "w", encoding="utf-8") as w:
    for d in sorted(Path(sys.argv[1]).iterdir()):
        if d.name in HELD | LEFT_OUT or not (d / "EAP_draft.md").exists():
            continue
        for seed in range(1, seeds + 1):
            for s in facts.sheets(d, seed):
                if seed > 1 and s.task in ("purpose", "project", "downstream"):
                    continue
                w.write(json.dumps({"id": f"{s.dam}/{s.task}/{seed}", "messages": tasks.prompt(s)}) + "\n")
                n += 1
print(n, "prompts")
