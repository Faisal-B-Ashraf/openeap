"""Make the search by meaning of OpenEAP's helper, three files in src/openeap/expert/data: encoder.npz (the encoder in 8 bits, without the words it will hardly meet), pages.npz (a vector for
each page of the library) and meaning.npz (the ways of asking, the answers and the questions that an open model wrote for them).

    python meaning.py <tuned.npz or model.safetensors> <vocab.txt> <page vectors .npy, made if it is not there> [ways.jsonl]

The model is all-MiniLM-L6-v2 (sentence-transformers, Apache License 2.0), trained further with tune_encoder.py. The vectors of the pages take some 20 minutes on 4 cores, so they are
kept and only new pages are done: with another encoder they need another file. A file whose contents have not changed is left alone, and an encoder.npz that is there keeps its words: delete it
to have them chosen again.
"""
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools" / "expert_lab" / "exam")]
from askers import clean  # noqa: E402
from openeap.expert.encoder import Encoder, Words  # noqa: E402
from openeap.expert.known import read  # noqa: E402
from openeap.expert.library import library  # noqa: E402
from openeap.expert.meaning import marks, pack  # noqa: E402

COMMON = 12000  # this many of the encoder's most common words stay in any case
DATA = ROOT / "src/openeap/expert/data"


def tensors(f: Path) -> dict:
    if f.suffix == ".npz":
        with np.load(f) as z:
            return {k: z[k] for k in z.files}
    b = f.read_bytes()
    n = struct.unpack("<Q", b[:8])[0]
    kind = {"F32": np.float32, "F16": np.float16}
    return {k: np.frombuffer(b, kind[v["dtype"]], count=int(np.prod(v["shape"])), offset=8 + n + v["data_offsets"][0]).reshape(v["shape"])
            for k, v in json.loads(b[8:8 + n]).items() if k != "__metadata__" and v["dtype"] in kind}


def encode(enc: Encoder, texts: list, at_once: int = 16) -> np.ndarray:
    order, out, t = sorted(range(len(texts)), key=lambda i: len(texts[i])), np.zeros((len(texts), 384), np.float32), time.time()
    for k in range(0, len(order), at_once):
        out[order[k:k + at_once]] = enc([texts[i] for i in order[k:k + at_once]])
    print(len(texts), "texts in", round(time.time() - t), "s")
    return out


def save(name: str, arrays: dict) -> float:
    """Write one of the files if it holds something else than before. Returns its size in MB."""
    f = DATA / f"{name}.npz"
    if f.exists():
        with np.load(f) as z:
            same = set(z.files) == set(arrays) and all(np.array_equal(z[k], arrays[k]) for k in z.files)
        if same:
            return f.stat().st_size / 1e6
    np.savez_compressed(f, **arrays)
    print(f.name, "written")
    return f.stat().st_size / 1e6


def main() -> None:
    w, vocab, keep = tensors(Path(sys.argv[1])), Path(sys.argv[2]).read_text(encoding="utf-8").split("\n"), Path(sys.argv[3])
    vocab = vocab[:-1] if not vocab[-1] else vocab
    pages, answers = [p.plain for p in library().pieces], read()
    asks, texts = [x for a in answers for x in a.asks], [a.text for a in answers]
    if (DATA / "encoder.npz").exists():
        with np.load(DATA / "encoder.npz") as z:
            had = set(bytes(z["vocab"]).decode("utf-8").split("\n"))
        stay = [i for i, x in enumerate(vocab) if x in had]
    else:
        cut, used = Words(vocab), set()
        for t in pages + asks + texts:
            used.update(cut(t, 10**6))
        least = vocab.index("the") - 50  # before the words stand the marks, the signs and the letters of all languages
        stay = [i for i, x in enumerate(vocab) if i in used or x in ("[PAD]", "[UNK]", "[CLS]", "[SEP]") or least <= i < least + COMMON or len(x.replace("##", "")) <= 2 and x.isascii()]
    words, emb = [vocab[i] for i in stay], "embeddings.word_embeddings.weight"
    small = {k: (v[stay] if k == emb else v) for k, v in w.items() if "pooler" not in k}
    out: dict = {"vocab": np.frombuffer("\n".join(words).encode("utf-8"), np.uint8)}
    for k, v in small.items():
        if v.ndim == 2:
            out["w:" + k], out["s:" + k] = pack(v)
        else:
            out["w:" + k] = v.astype(np.float32)
    light = Encoder({k[2:]: out[k].astype(np.float32) * out.get("s:" + k[2:], 1.0) for k in out if k.startswith("w:")}, words)
    old = np.load(keep) if keep.exists() else np.zeros((0, 384), np.float32)
    done = np.vstack([old, encode(light, pages[len(old):])]) if len(old) < len(pages) else old
    np.save(keep, done)
    mb = save("encoder", out)
    own: dict = {}
    for name, of, v in (("pages", pages, done), ("asks", asks, encode(light, asks)), ("texts", texts, encode(light, texts))):
        put = {"m:" + name: marks(of)}
        put["v:" + name], put["c:" + name] = pack(v)
        if name == "pages":
            mb += save(name, put)
        else:
            own.update(put)
    if len(sys.argv) > 4:
        have = {a.id for a in answers}
        got = [json.loads(x) for x in Path(sys.argv[4]).read_text(encoding="utf-8").splitlines()]
        more = [(q, r["id"]) for r in got if r["id"] in have for q in dict.fromkeys(map(clean, r["ways"])) if len(q.split()) >= 2]
        own["v:more"], own["c:more"] = pack(encode(light, [q for q, _ in more]))
        own["k:more"] = np.array([k for _, k in more])
    mb += save("meaning", own)
    full = Encoder(w, vocab)
    a, b = full(asks[:60]), light(asks[:60])
    print(f"{len(words)} of {len(vocab)} words stay; {mb:.1f} MB; cosine between the full and the small encoder: least {float((a * b).sum(1).min()):.4f}")


if __name__ == "__main__":
    main()
