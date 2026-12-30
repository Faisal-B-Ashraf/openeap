"""Lets a model behind Ollama write the texts for a folder of dams:  write.py <folder of dams> <model> <out.jsonl> [at most this many dams]"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2] / "src")]
from openeap.eap.writer import checks
from openeap.eap.writer import facts
from openeap.eap.writer import tasks

HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")


def ask(model: str, sheet) -> tuple[str, float]:
    t = time.time()
    r = requests.post(f"{HOST}/api/chat", timeout=1800, json={"model": model, "stream": False, "think": False, "messages": tasks.prompt(sheet),
                      "options": {"temperature": 0, "num_ctx": 3072, "num_predict": 450}})
    r.raise_for_status()
    return r.json()["message"]["content"].strip(), time.time() - t


def main(root: str, model: str, out: str, most: str = "9999") -> None:
    f = Path(out)
    done = {(x["dam"], x["task"]) for x in map(json.loads, f.read_text().splitlines())} if f.exists() else set()
    todo = [s for d in sorted(p for p in Path(root).iterdir() if (p / "project.yaml").exists())[: int(most)] for s in facts.sheets(d) if (s.dam, s.task) not in done]

    def one(s):
        x, sec = ask(model, s)
        return {"dam": s.dam, "task": s.task, "level": s.level, "seen": s.seen, "listener": s.listener, "text": x, "found": checks.check(x, s), "seconds": round(sec, 1)}

    with ThreadPoolExecutor(int(os.environ.get("PARALLEL", "4"))) as pool, f.open("a") as w:
        for r in pool.map(one, todo):
            w.write(json.dumps(r) + "\n")
            w.flush()


if __name__ == "__main__":
    main(*sys.argv[1:])
