"""On Kaggle, without a graphics card (those have queues of hours to days, processors none): a larger open model (Qwen3.5 35B-A3B, Apache 2.0, 3B of its weights at work for each word) writes the candidate training texts. In: prompts.jsonl (id, messages). Out: written.jsonl (id, try, text). A run that was cut off goes on where it was if its
output is attached. Which texts are kept is decided later by the checks and by a person."""
import glob
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import requests

MODEL, TRIES, HOURS = "qwen3.5:35b-a3b", 1, 10.5
SHARD, SHARDS, MOST = 0, 1, 10**6  # this run takes every SHARDS-th dam from the SHARD-th on, and at most MOST texts
OUT = "/kaggle/working/written.jsonl"
start = time.time()
subprocess.run("(apt-get update -qq; apt-get install -y -qq zstd) >/dev/null 2>&1; curl -fsSL https://ollama.com/install.sh | sh", shell=True, check=True)
subprocess.Popen(["ollama", "serve"], env={**os.environ, "OLLAMA_NUM_PARALLEL": "2", "OLLAMA_KEEP_ALIVE": "-1"}, stdout=open("/tmp/ollama.log", "w"), stderr=subprocess.STDOUT)
time.sleep(8)
subprocess.run(["ollama", "pull", MODEL], check=True, stdout=subprocess.DEVNULL)
rows = [json.loads(x) for f in glob.glob("/kaggle/input/**/prompts.jsonl", recursive=True)[:1] for x in open(f)]
old = [x for f in glob.glob("/kaggle/input/**/written.jsonl", recursive=True) for x in open(f)]
done = {(r["id"], r["try"]) for r in map(json.loads, old)}
dams = sorted({r["id"].split("/")[0] for r in rows})[SHARD::SHARDS]
todo = [(r, k) for k in range(TRIES) for r in rows if r["id"].split("/")[0] in dams and (r["id"], k) not in done][:MOST]
print(len(rows), "prompts,", len(todo), "texts to write", flush=True)


def one(job):
    r, k = job
    if time.time() - start > HOURS * 3600:
        return None
    a = requests.post("http://127.0.0.1:11434/api/chat", timeout=1800, json={"model": MODEL, "stream": False, "think": False, "messages": r["messages"],
                      "options": {"temperature": 0.3 if k == 0 else 0.8, "seed": 100 + k, "num_ctx": 3072, "num_predict": 450}}).json()
    return {"id": r["id"], "try": k, "model": MODEL, "text": a["message"]["content"].strip(), "tokens": a.get("eval_count"), "whole": a.get("done_reason") == "stop", "seconds": round(a["total_duration"] / 1e9)}


with ThreadPoolExecutor(2) as pool, open(OUT, "w") as w:
    w.writelines(old)
    for i, a in enumerate(pool.map(one, todo)):
        if a:
            w.write(json.dumps(a) + "\n")
            w.flush()
            print("ROW" + json.dumps(a), flush=True)  # the log can be read from outside when the file cannot
        if i % 10 == 9:
            print(i + 1, round((time.time() - start) / 60), "minutes", flush=True)
