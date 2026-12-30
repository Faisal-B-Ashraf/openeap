"""standard.py <folder of dams> <out.jsonl>: OpenEAP's own wording (version A of the test) out of the drafts. Only the purpose is a text about the dam. The actions are the same general words for every dam and
every problem, and the rest are tables, so there is nothing to score."""
import json
import re
import sys
from pathlib import Path

from openeap.eap.writer import checks
from openeap.eap.writer import facts

with open(sys.argv[2], "w", encoding="utf-8") as w:
    for d in sorted(Path(sys.argv[1]).iterdir()):
        t = (d / "EAP_draft.md").read_text(encoding="utf-8")
        part = lambda a, b: re.search(rf"{a}[^\n]*\n(.*?)\n{b}", t, re.S)  # noqa: B023, E731
        for s in facts.sheets(d):
            m = part("## 2. Statement of Purpose", "## 3") if s.task == "purpose" else None
            if m:
                x = "\n".join(y for y in m.group(1).splitlines() if not y.startswith(("|", "#"))).strip()
                w.write(json.dumps({"dam": s.dam, "task": s.task, "level": s.level, "seen": s.seen, "text": x, "found": checks.check(x, s)}) + "\n")
