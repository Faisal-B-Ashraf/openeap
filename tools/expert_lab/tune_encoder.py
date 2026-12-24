"""Train the small language encoder on dam failure studies: on HEC's manuals (public domain) and on questions that an open model wrote.

    python tune_encoder.py <model.safetensors> <vocab.txt> <out folder> [ways.jsonl ...]

It starts from all-MiniLM-L6-v2 (Apache License 2.0) and learns to bring together what belongs together: a page's title and its text, a sentence and the page it stands on,
a question and the answer it was written for (ways.jsonl from exam/askers.py; the labels come from the program that asked for the questions). Within a batch, every other text is a wrong
answer. Three batches in four are questions, and every other one of these holds questions about answers that are close to each other, which are the ones that get mixed up. It needs JAX
(pip install jax); OpenEAP itself does not. One question in five is kept out and shows how it gets on; exam/ranking.py fits the ranking on those.
EPOCHS=<number> says how often it goes through the questions.
"""
import json
import math
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools" / "expert_lab" / "exam")]
from askers import clean, kept_out  # noqa: E402
from openeap.expert.encoder import HEADS, Words  # noqa: E402
from openeap.expert.known import read  # noqa: E402
from openeap.expert.library import library  # noqa: E402

BATCH, SCALE, RATE, DECAY = 32, 20.0, 2e-5, 0.01
FROZEN = ("embeddings.", "encoder.layer.0.")  # what stays as it was
VAGUE = re.compile(r"^(?:overview|introduction|general|summary|references|example|appendix|contents|background|description|input|output|results?|note|notes|step \d+|figure|table)\b", re.I)


def tensors(f: Path) -> dict:
    import struct

    b = f.read_bytes()
    n = struct.unpack("<Q", b[:8])[0]
    kind = {"F32": np.float32, "F16": np.float16}
    return {k: np.frombuffer(b, kind[v["dtype"]], count=int(np.prod(v["shape"])), offset=8 + n + v["data_offsets"][0]).reshape(v["shape"]).astype(np.float32)
            for k, v in json.loads(b[8:8 + n]).items() if k != "__metadata__" and v["dtype"] in kind}


def _norm(x, w, b):
    m = x.mean(-1, keepdims=True)
    return (x - m) / jnp.sqrt(((x - m) ** 2).mean(-1, keepdims=True) + 1e-12) * w + b


def encode(w: dict, a, mask, layers: int = 6):
    """encoder.Encoder in JAX."""
    n, e = a.shape[1], "embeddings."
    x = _norm(w[e + "word_embeddings.weight"][a] + w[e + "position_embeddings.weight"][:n] + w[e + "token_type_embeddings.weight"][0], w[e + "LayerNorm.weight"], w[e + "LayerNorm.bias"])
    hide = (1.0 - mask)[:, None, None, :] * -1e9
    for k in range(layers):
        p = f"encoder.layer.{k}."
        lin = lambda y, name: y @ w[p + name + ".weight"].T + w[p + name + ".bias"]  # noqa: E731, B023
        q, c, v = (lin(x, f"attention.self.{s}").reshape(a.shape[0], n, HEADS, -1).transpose(0, 2, 1, 3) for s in ("query", "key", "value"))
        s = jax.nn.softmax(q @ c.transpose(0, 1, 3, 2) / math.sqrt(q.shape[-1]) + hide, axis=-1)
        y = (s @ v).transpose(0, 2, 1, 3).reshape(a.shape[0], n, -1)
        x = _norm(x + lin(y, "attention.output.dense"), w[p + "attention.output.LayerNorm.weight"], w[p + "attention.output.LayerNorm.bias"])
        x = _norm(x + lin(jax.nn.gelu(lin(x, "intermediate.dense"), approximate=False), "output.dense"), w[p + "output.LayerNorm.weight"], w[p + "output.LayerNorm.bias"])
    out = (x * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
    return out / jnp.linalg.norm(out, axis=1, keepdims=True)


def rows(cut: Words, texts: list, most: int) -> tuple[np.ndarray, np.ndarray]:
    """Tokens and mask, as wide as the next multiple of 16, so that few shapes have to be compiled."""
    ids = [cut(t, most) for t in texts]
    n = min(-(-max(map(len, ids)) // 16) * 16, most)
    a, m = np.zeros((len(ids), n), np.int32), np.zeros((len(ids), n), np.float32)
    for i, x in enumerate(ids):
        a[i, :len(x)], m[i, :len(x)] = x, 1
    return a, m


def pairs(ways: list[Path], seed: int = 3) -> tuple[list, list, list]:
    """(questions, pairs from the manuals, questions kept out), each as (question or title, text, what must not count as wrong for it)."""
    rng, asked, out, kept = np.random.default_rng(seed), [], [], []
    answers = {a.id: a for a in read()}
    for f in ways:
        for ln in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            a = answers.get(r["id"])
            if a is None:
                continue
            for q in dict.fromkeys(map(clean, r["ways"])):
                if len(q.split()) >= 2:
                    (kept if kept_out(q) else asked).append((q, f"{a.title} {a.text}", a.id))
    lib = [p for p in library().pieces if len(p.plain.split()) >= 40]
    for i in rng.permutation(len(lib)):
        p = lib[i]
        text = " ".join(p.plain.split())
        parts = [s for s in re.split(r"(?<=[.?!])\s+", text) if 7 <= len(s.split()) <= 40]
        title = p.title.split(":")[-1].strip()
        if len(parts) >= 3 and rng.random() < 0.5:  # a sentence and what stands around it
            s = parts[int(rng.integers(len(parts)))]
            out.append((s, " ".join(text.replace(s, " ").split()[:120]), p.url))
        elif not VAGUE.match(title) and len(title.split()) >= 2 and not text.startswith(title):
            out.append((title, " ".join(text.split()[:120]), p.url))
    return asked, out, kept


def batches(asked: list, lib: list, close: dict, rng) -> list[list]:
    """One pass through the questions: every other batch by chance, the others around a question with those about the closest answers; and a batch from the manuals for every three."""
    left, by_chance, out = {}, True, []
    for i in rng.permutation(len(asked)):
        left.setdefault(asked[i][2], []).append(i)
    while sum(map(len, left.values())) >= BATCH:
        ids = [k for k in left if left[k]]
        first = ids[int(rng.integers(len(ids)))]
        order = list(rng.permutation(ids)) if by_chance else [k for k in close[first] if left.get(k)]
        pick = [left[k].pop() for k in order[:BATCH]]
        while len(pick) < BATCH:  # fewer answers than that have questions left
            k = [k for k in left if left[k]]
            pick.append(left[k[int(rng.integers(len(k)))]].pop())
        out.append([asked[i] for i in pick])
        by_chance = not by_chance
    for _ in range(len(out) // 3 if len(lib) >= BATCH else 0):
        out.insert(int(rng.integers(len(out) + 1)), [lib[i] for i in rng.choice(len(lib), BATCH, replace=False)])
    return out


def main() -> None:
    w0, vocab, to = tensors(Path(sys.argv[1])), Path(sys.argv[2]).read_text(encoding="utf-8").split("\n"), Path(sys.argv[3])
    vocab = vocab[:-1] if not vocab[-1] else vocab
    to.mkdir(parents=True, exist_ok=True)
    cut, rng = Words(vocab), np.random.default_rng(1)
    asked, lib, kept = pairs([Path(x) for x in sys.argv[4:]])
    epochs, most = int(os.environ.get("EPOCHS", "4")), int(os.environ.get("STEPS", "0"))
    fixed = {k: jnp.asarray(v) for k, v in w0.items() if k.startswith(FROZEN) and "position_ids" not in k}
    w = {k: jnp.asarray(v) for k, v in w0.items() if not k.startswith((*FROZEN, "pooler."))}
    steps = epochs * (len(asked) // BATCH) * 4 // 3
    print(len(asked), "questions and", len(lib), "pairs from the manuals,", len(kept), "questions kept out, about", steps, "steps,", sum(v.size for v in w.values()), "numbers are trained", flush=True)

    def loss(w, a, am, b, bm, same):
        u, v = encode({**fixed, **w}, a, am), encode({**fixed, **w}, b, bm)
        s = SCALE * u @ v.T + same
        each = jnp.arange(len(s))
        return -(jax.nn.log_softmax(s, axis=1)[each, each].mean() + jax.nn.log_softmax(s, axis=0)[each, each].mean()) / 2

    @jax.jit
    def step(w, m, v, t, rate, *batch):
        e, g = jax.value_and_grad(loss)(w, *batch)
        size = jnp.sqrt(sum((x * x).sum() for x in g.values()))
        g = {k: x * jnp.minimum(1.0, 1.0 / size) for k, x in g.items()}
        m = {k: 0.9 * m[k] + 0.1 * g[k] for k in g}
        v = {k: 0.999 * v[k] + 0.001 * g[k] ** 2 for k in g}
        new = {k: w[k] - rate * (m[k] / (1 - 0.9 ** t) / (jnp.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8) + DECAY * w[k] * (w[k].ndim > 1)) for k in w}
        return new, m, v, e

    m, v = ({k: jnp.zeros_like(x) for k, x in w.items()} for _ in range(2))
    t0, seen, todo = time.time(), [], []
    answers = read()
    texts = [f"{a.title} {a.text}" for a in answers]
    see = jax.jit(lambda w, a, am: encode({**fixed, **w}, a, am))

    def vec(ts, long):
        return np.vstack([np.asarray(see(w, *rows(cut, (ts[i:i + 32] + [""] * 32)[:32], long)))[:len(ts[i:i + 32])] for i in range(0, len(ts), 32)])

    ids, few = [a.id for a in answers], [kept[i] for i in np.random.default_rng(5).permutation(len(kept))[:320]]

    def right() -> tuple[float, dict]:
        """(the share of the questions kept out whose answer comes first by meaning alone, for each answer the others by how close they are)"""
        T = vec(texts, 160)
        close = {ids[i]: [ids[j] for j in row] for i, row in enumerate(np.argsort(-(T @ T.T), axis=1))}
        return float(np.mean([ids[i] == k for i, (_, _, k) in zip((vec([q for q, _, _ in few], 48) @ T.T).argmax(axis=1), few)])) if few else float("nan"), close

    def keep(name: str) -> None:
        np.savez(to / name, **{k: np.asarray(x) for k, x in {**fixed, **w}.items()})

    first, close = right()
    print(f"before: {first:.3f} of the questions kept out", flush=True)
    for t in range(1, (most or steps) + 1):
        if not todo:
            if t > 1:
                hit, close = right()
                print(f"  {hit:.3f} of the questions kept out", flush=True)
                keep("last.npz")
            todo = batches(asked, lib, close, rng)
        pick = todo.pop(0)
        of = np.array([k for _, _, k in pick])
        same = np.where((of[:, None] == of[None]) & ~np.eye(BATCH, dtype=bool), -1e9, 0.0).astype(np.float32)
        rate = RATE * min(t / (0.1 * steps + 1), max(0.0, 1.0 - t / (steps + 1)) / 0.9)
        w, m, v, e = step(w, m, v, t, rate, *rows(cut, [p[0] for p in pick], 64), *rows(cut, [p[1] for p in pick], 160), same)
        seen.append(float(e))
        if t % 50 == 0:
            print(f"step {t} of {steps}, loss {np.mean(seen[-50:]):.3f}, {(time.time() - t0) / t:.2f} s a step", flush=True)
    print(f"after: {right()[0]:.3f} of the questions kept out", flush=True)
    keep("tuned.npz")


if __name__ == "__main__":
    main()
