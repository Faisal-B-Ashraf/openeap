"""Test questions that OpenEAP's author did not write: an open model reads an answer, or a page of the manuals, and writes down who would ask what.

    python askers.py answers <model> <out.jsonl> [number]   three questions for each of OpenEAP's own answers and notes on troubles. The model sees the text and one or two words on its subject, not the wording of the questions kept with it
    python askers.py pages <model> <out.jsonl> [number]     the same for pages drawn by chance from the manuals
    python askers.py ways <model> <out.jsonl> [number]      eight more ways to ask for each answer, to find it by. Another model has to write these than the one that writes the test questions

The questions of the first two are only for measuring how well OpenEAP picks an answer or a page. A stopped run goes on where it was.
"""
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
ASK = """You help to test a search program for people who model the flood of a failing dam with the programs HEC-RAS and HEC-HMS. This is one entry of its help:

{text}

Write three different questions for which this entry is the full and direct reply. Someone who reads only the entry must have their question answered.
- owner: typed by the owner of a small dam, who knows no technical words
- newcomer: typed in a hurry by an engineer who is new to these programs, at most 12 words
- expert: asked by an engineer with long experience

First find out what the entry is about, and name it in "about" in a few words. Each question must make sense by itself and use your own words, not those of the entry."""
KEYS = ("owner", "newcomer", "expert")
WAYS = """This is one entry of the help for people who model the flood of a failing dam with the programs HEC-RAS and HEC-HMS:

{text}

Write down how eight different people would ask for exactly this entry. Someone who reads only the entry must have their question answered.
1 and 2: a dam owner without technical words
3 and 4: a new engineer in a hurry, at most 12 words
5: an experienced engineer
6: someone who describes what they see on the screen or in their results, or what worries them
7 and 8: only two to five key words, as typed into a search box
Vary the words from one to the next, and use other words than the entry where people would. Each must make sense by itself."""


def kept_out(question: str) -> bool:
    """One question in five is not used to train the encoder: the ranking is fitted on those."""
    return int(hashlib.sha256(question.encode()).hexdigest()[:8], 16) % 5 == 0


def clean(question: str) -> str:
    """Without the number that a model puts in front."""
    return re.sub(r"^\s*\d+[.):]\s*", "", question).strip()


def wanted(what: str, number: int) -> list:
    if what in ("answers", "ways"):
        from openeap.expert.known import known
        of = {"ras": "HEC-RAS", "2d": "HEC-RAS 2D", "breach": "dam breach", "hms": "HEC-HMS", "eap": "emergency action plan", "openeap": "the OpenEAP program", "problem": "trouble with a model"}
        told = [(a.id, f"[{of[a.id.partition('.')[0]]}: {a.id.partition('.')[2].replace('_', ' ')}] {a.text}") for a in known().answers]  # an answer alone does not always name its subject
        return random.Random(7).sample(told, min(number, len(told))) if what == "answers" else told[:number]
    from openeap.expert.library import library
    L = library()
    books = ("HEC-RAS User's Manual", "HEC-RAS Hydraulic Reference Manual", "HEC-RAS 2D User's Manual", "HEC-RAS Mapper User's Manual", "HEC-HMS User's Manual", "HEC-HMS Technical Reference Manual", "FEMA P-946",
             "HEC-RAS Guides and Tutorials", "HEC-HMS Guides and Tutorials")
    at = [i for i, p in enumerate(L.pieces) if p.book in books and 60 < len(p.text.split()) < 260]
    return [(str(i), f"{L.pieces[i].title}. {L.pieces[i].text}") for i in random.Random(7).sample(at, number)]


def main() -> None:
    import requests

    what, model, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    done = {json.loads(x)["id"] for x in out.read_text().splitlines()} if out.exists() else set()
    fields = ("about", *KEYS)
    schema = {"type": "object", "properties": {k: {"type": "string"} for k in fields}, "required": list(fields), "additionalProperties": False}
    if what == "ways":
        fields, schema = ("ways",), {"type": "object", "properties": {"ways": {"type": "array", "items": {"type": "string"}, "minItems": 8, "maxItems": 8}}, "required": ["ways"], "additionalProperties": False}
    for key, text in wanted(what, int(sys.argv[4]) if len(sys.argv) > 4 else 100 if what == "pages" else 10_000):
        if key in done:
            continue
        r = requests.post(f"{HOST}/api/chat", timeout=900, json={
            "model": model, "stream": False, "format": schema, "think": False, "messages": [{"role": "user", "content": (WAYS if what == "ways" else ASK).format(text=text)}],
            "options": {"temperature": 0.7, "seed": 11, "num_ctx": 2048, "num_predict": 300, "num_thread": int(os.environ.get("EXAM_THREADS", "3"))}})
        r.raise_for_status()
        try:
            got = json.loads(r.json()["message"]["content"])
        except ValueError:
            continue
        with open(out, "a", encoding="utf-8") as h:
            h.write(json.dumps({"id": key, "by": model, **{k: got.get(k, "") for k in fields}}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
