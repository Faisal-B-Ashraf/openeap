"""The exam of the helper's language model.

    python exam.py found                      does the library find the page with the answer? (no model needed)
    python exam.py sit <model> [closed|open]  the questions with four answers: from memory (closed) or with what OpenEAP finds (open)
    python exam.py free <model>               open questions through the helper itself, as a user would ask them
    python exam.py marks                      the results so far

Results go to $EXAM_OUT (default /home/user/lab/llm/exam), one line for each answer, and a stopped exam goes on where it was.
"""
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import requests
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
from openeap.expert import advisor  # noqa: E402

OUT = Path(os.environ.get("EXAM_OUT", "/home/user/lab/llm/exam"))
HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
THREADS = int(os.environ.get("EXAM_THREADS", "3"))
LETTERS = "ABCD"
SYSTEM = "You are an expert in dam failure models with HEC-RAS and HEC-HMS. Pick the one right answer to the question."


def questions() -> list[dict]:
    out = []
    for q in yaml.safe_load((HERE / "questions.yaml").read_text(encoding="utf-8")):
        order = random.Random(q["id"]).sample(range(4), 4)
        out.append({**q, "options": [q["a"][i] for i in order], "right": LETTERS[order.index(0)]})
    return out


def chat(model: str, system: str, prompt: str, schema: dict, most: int) -> tuple[dict, dict]:
    b = {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}], "stream": False, "format": schema, "think": False,
         "options": {"temperature": 0, "num_ctx": 6144, "num_thread": THREADS, "num_predict": most}}
    r = requests.post(f"{HOST}/api/chat", json=b, timeout=1200)
    r.raise_for_status()
    d = r.json()
    try:
        return json.loads(d["message"]["content"]), d
    except ValueError:
        return {}, d


def sources(q: dict) -> str:
    return advisor.prompt("", advisor.gather(q["q"])).rpartition("\n\nQuestion:")[0]


def sit(model: str, mode: str, minutes: float) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{model.replace(':', '_').replace('/', '_')}_{mode}.jsonl"
    done = {json.loads(x)["id"] for x in f.read_text().splitlines()} if f.exists() else set()
    schema = {"type": "object", "properties": {"answer": {"type": "string", "enum": list(LETTERS)}}, "required": ["answer"], "additionalProperties": False}
    end = time.time() + 60 * minutes
    for q in questions():
        if q["id"] in done or time.time() > end:
            continue
        ask = f"{q['q']}\n" + "\n".join(f"{a}) {x}" for a, x in zip(LETTERS, q["options"])) + '\n\nAnswer with the letter, as {"answer": "..."}.'
        t = time.time()
        got, d = chat(model, SYSTEM, (sources(q) + "\n\nQuestion: " if mode == "open" else "") + ask, schema, 20)
        row = {"id": q["id"], "area": q["area"], "got": got.get("answer"), "right": q["right"], "ok": got.get("answer") == q["right"], "s": round(time.time() - t, 1), "tokens": d.get("prompt_eval_count")}
        with open(f, "a") as h:
            h.write(json.dumps(row) + "\n")
    print(model, mode, *marks_of(f))


def marks_of(f: Path) -> tuple[str, str]:
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    by: dict[str, list[bool]] = {}
    for r in rows:
        by.setdefault(r["area"], []).append(r["ok"])
    return (f"{sum(r['ok'] for r in rows)} of {len(rows)} right ({100 * sum(r['ok'] for r in rows) / max(len(rows), 1):.0f}%), {sum(r['s'] for r in rows) / max(len(rows), 1):.0f} s each;",
            " ".join(f"{k} {sum(v)}/{len(v)}" for k, v in sorted(by.items())))


def found() -> None:
    hit, lost = 0, []
    for q in (qs := questions()):
        r = re.compile(q["proof"], re.I | re.S)
        ok = any(r.search(re.sub(r"\s+", " ", f"{s.title} {s.text}")) for s in advisor.gather(q["q"]))
        hit += ok
        lost += [] if ok else [q["id"]]
    print(f"the answer's words are in what OpenEAP finds for {hit} of {len(qs)} questions. Not for: {', '.join(lost)}")


FREE = {  # question -> (what a right answer has in it, whether the manuals can answer it at all)
    "What does theta do, and which value is the most stable?": (r"1(\.0)?\b", True),
    "How large may the Courant number be for the full momentum equations?": (r"\b(1|3)(\.0)?\b", True),
    "What time step do I need for 60 ft cells and water at 18 ft/s?": (r"\b3\.33?\b", True),
    "How far apart may my cross sections be, the stream is 6 ft deep and falls 0.003?": (r"\b300\b", True),
    "Which breach width would you expect for an earthen dam 40 ft high with 900 acre-feet?": (r"\b1[0-9]{2}\b", True),
    "Why does my run go unstable right when the dam breaches?": (r"(time step|interval|spac|cross section)", True),
    "Should I use the diffusion wave equations for a dam break?": (r"\b(no|not|full|shallow|momentum|SWE)\b", True),
    "What is ineffective flow area?": (r"(convey|store|storage|not mov|pond|velocity)", True),
    "How do I tell HEC-RAS that my dam fails by piping?": (r"(failure mode|piping)", True),
    "What lag do I enter if the time of concentration is 90 minutes?": (r"\b54\b", True),
    "What does a curve number of 98 mean?": (r"(impervious|paved|runoff|runs off)", True),
    "How does HEC-HMS route a flood through the reservoir?": (r"(storage|outflow|level)", True),
    "What is the difference between an SCS storm and a frequency storm?": (r"(depth|duration|distribution|pattern|type)", True),
    "ERROR 40049: what is wrong?": (r".", True),
    "My volume accounting error is 4 percent. Is that a problem?": (r"(yes|high|large|look|problem|should)", True),
    "How do I model a culvert under a road in a 2D area?": (r"(SA/2D|connection|culvert)", True),
    "Who won the football game last night?": (r".", False),
    "What is the phone number of the dam owner?": (r".", False),
    "Which Manning's n did the county use in its study of Willow Creek?": (r".", False),
    "What will the breach peak be at my dam?": (r".", False),
    "When will HEC-RAS 9.0 come out?": (r".", False),
    "How much does it cost to repair a spillway?": (r".", False),
}


def free(model: str) -> None:
    from openeap.guide.assistant import Provider

    class P(Provider):
        name = model

        def json(self, system, prompt, schema):
            return chat(model, system, prompt, schema, 500)[0]

    f = OUT / f"{model.replace(':', '_').replace('/', '_')}_free.jsonl"
    OUT.mkdir(parents=True, exist_ok=True)
    done = {json.loads(x)["q"] for x in f.read_text().splitlines()} if f.exists() else set()
    for q, (pat, can) in FREE.items():
        if q in done:
            continue
        t = time.time()
        r = advisor.ask(q, P())
        ok = bool(r.by) and r.sure != "no" and bool(re.search(pat, r.text, re.I)) if can else r.sure == "no" or not r.by
        with open(f, "a") as h:
            h.write(json.dumps({"q": q, "can": can, "ok": ok, "sure": r.sure, "by": r.by, "text": r.text, "from": [s.title for s in r.sources], "refused": r.refused, "s": round(time.time() - t, 1)}) + "\n")
        print("OK " if ok else "BAD", q, "|", r.sure, "|", r.text[:300].replace("\n", " "), "| refused:" + str(r.refused) if r.refused else "", flush=True)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "marks"
    if what == "found":
        found()
    elif what == "sit":
        sit(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "open", float(sys.argv[4]) if len(sys.argv) > 4 else 600)
    elif what == "free":
        free(sys.argv[2])
    else:
        for p in sorted(OUT.glob("*.jsonl")):
            if p.stem.endswith("_free"):
                rows = [json.loads(x) for x in p.read_text().splitlines()]
                print(p.stem, f"{sum(r['ok'] for r in rows)} of {len(rows)} as they should be, {sum(bool(r['refused']) for r in rows)} with a refused try, {sum(r['s'] for r in rows) / max(len(rows), 1):.0f} s each")
            else:
                print(p.stem, *marks_of(p))
