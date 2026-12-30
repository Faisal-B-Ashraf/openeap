"""lessons.py <folder of dams> <written.jsonl> <lessons.jsonl> [review.jsonl]: of the teacher's tries for every prompt the first one without any finding becomes a lesson. A prompt whose tries all have a finding gives none:
a text with an error must not be learned, not even a small one. The fourth file gets 20 of the lessons, spread over the kinds of text and the dams, for a person to read."""
import collections
import json
import random
import sys
from pathlib import Path

from openeap.eap.writer import checks
from openeap.eap.writer import facts
from openeap.eap.writer import tasks

root, tries, kinds = Path(sys.argv[1]), collections.defaultdict(list), collections.Counter()
for r in map(json.loads, open(sys.argv[2], encoding="utf-8")):
    tries[r["id"]].append(r)
sheets: dict = {}
lessons = []
for key in sorted(tries):
    dam, task, seed = key.split("/")
    if (dam, seed) not in sheets:
        sheets[dam, seed] = {s.task: s for s in facts.sheets(root / dam, int(seed))}
    s = sheets[dam, seed][task]
    for r in sorted(tries[key], key=lambda r: r["try"]):
        found = checks.check(r["text"], s)
        if r.get("whole", True) and not found:
            lessons.append({"id": key, "messages": tasks.prompt(s), "answer": r["text"], "level": s.level, "seen": s.seen, "facts": s.text()})
            break
        kinds.update({(task, h, k) for h, k, _ in found} or {(task, "fault", "cut off")})
with open(sys.argv[3], "w", encoding="utf-8") as w:
    w.writelines(json.dumps(x) + "\n" for x in lessons)
n = collections.Counter(x["id"].split("/")[1] for x in lessons)
print(len(lessons), "lessons out of", len(tries), "prompts", dict(n))
print("findings:", kinds.most_common(12))
if len(sys.argv) > 4:
    rnd, got, used = random.Random(3), [], set()
    for task, level, many in (("actions", 1, 2), ("actions", 2, 3), ("actions", 3, 2), ("message", 2, 3), ("message", 3, 3), ("downstream", None, 3), ("project", None, 2), ("purpose", None, 2)):
        pool = [x for x in lessons if x["id"].split("/")[1] == task and x["level"] == level]
        rnd.shuffle(pool)
        pool.sort(key=lambda x: x["id"].split("/")[0] in used)
        got += pool[:many]
        used |= {x["id"].split("/")[0] for x in pool[:many]}
    with open(sys.argv[4], "w", encoding="utf-8") as w:
        w.writelines(json.dumps(x) + "\n" for x in got)
