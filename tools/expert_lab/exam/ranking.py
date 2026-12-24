"""Fit what each kind of likeness counts when OpenEAP looks for the answer to a question, and measure how often it finds the right one.

    python ranking.py fit <ways.jsonl>                 on the questions that tune_encoder.py did not train on; writes data/ranking.json
    python ranking.py score <answers.jsonl> [more]     on questions of another model, asked with askers.py answers

Set ENCODER=<tuned.npz>, VOCAB=<vocab.txt> and WAYS=<ways.jsonl> to use an encoder that is not in data/encoder.npz yet. The questions to score with must not be used to fit or to choose anything.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(Path(__file__).parent)]
from askers import clean, kept_out  # noqa: E402
from openeap.expert.advisor import program_of  # noqa: E402
from openeap.expert.encoder import Encoder  # noqa: E402
from openeap.expert.known import Known, read  # noqa: E402
from openeap.expert.meaning import meaning  # noqa: E402

TO = ROOT / "src" / "openeap" / "expert" / "data" / "ranking.json"
RIGHT = 0.9  # an answer is given without a model where it is the right one this often


class Fresh:
    """meaning.Meaning with an encoder from a file of its own. ways: the file with the open model's questions; those kept out stay out here too."""

    def __init__(self, weights: str, vocab: str, ways: str = ""):
        with np.load(weights) as z:
            self.encoder = Encoder({k: z[k] for k in z.files}, Path(vocab).read_text(encoding="utf-8").rstrip("\n").split("\n"))
        self.had: dict = {}
        self.asked = learned(Path(ways)) if ways else []

    def more(self) -> tuple[np.ndarray, list]:
        return self.vectors("more", [q for q, _ in self.asked]), [k for _, k in self.asked]

    def of(self, text: str) -> np.ndarray:
        if text not in self.had:
            self.had[text] = self.encoder([text])[0]
        return self.had[text]

    def vectors(self, name: str, texts: list) -> np.ndarray:
        order, out = sorted(range(len(texts)), key=lambda i: len(texts[i])), np.zeros((len(texts), 384), np.float32)
        for k in range(0, len(order), 32):
            out[order[k:k + 32]] = self.encoder([texts[i] for i in order[k:k + 32]])
        return out


def learned(ways: Path) -> list:
    """[(question, answer)] of those that the encoder was trained on."""
    got = [json.loads(x) for x in ways.read_text(encoding="utf-8").splitlines()]
    return [(q, r["id"]) for r in got for q in dict.fromkeys(map(clean, r["ways"])) if len(q.split()) >= 2 and not kept_out(q)]


def fit(X: np.ndarray, y: np.ndarray, use: np.ndarray, l2: float = 2e-3) -> tuple[np.ndarray, float]:
    """(weights, the score of "none of them"): the chances they give to the right answers are the highest there can be, also to "none" when the right answer is taken away."""
    A, each = X[:, :, use], np.arange(len(y))

    def f(p):
        w, b, out, g = p[:-1], p[-1], 0.0, np.zeros(len(p))
        s = A @ w
        for gone, share in ((False, 1.0), (True, 0.5)):
            t = np.column_stack([s, np.full(len(y), b)])
            if gone:
                t[each, y] = -np.inf
            t -= t.max(axis=1, keepdims=True)
            q = np.exp(t)
            q /= q.sum(axis=1, keepdims=True)
            hit = np.full(len(y), A.shape[1]) if gone else y
            out -= share * np.log(np.maximum(q[each, hit], 1e-12)).mean()
            d = q.copy()
            d[each, hit] -= 1.0
            g[:-1] += share * np.einsum("ij,ijk->k", d[:, :-1], A) / len(y)
            g[-1] += share * d[:, -1].mean()
        g[:-1] += 2 * l2 * w
        return out + l2 * w @ w, g

    r = minimize(f, np.r_[np.full(use.sum(), 3.0), 5.0], jac=True, method="L-BFGS-B")
    w = np.zeros(X.shape[2])
    w[use] = r.x[:-1]
    return w, float(r.x[-1])


def chances(X: np.ndarray, w: np.ndarray, none: float) -> np.ndarray:
    s = np.concatenate([X @ w, np.full((len(X), 1), none)], axis=1)
    p = np.exp(s - s.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def report(name: str, P: np.ndarray, y: np.ndarray) -> None:
    place = (P[:, :-1] > P[np.arange(len(y)), y][:, None]).sum(axis=1)
    print(f"{name:24s}" + "  ".join(f"first {n}: {np.mean(place < n):.3f}" if n > 1 else f"first: {np.mean(place < 1):.3f}" for n in (1, 3, 5, 6, 10)), f"  of {len(y)}", flush=True)


def surely(P: np.ndarray, y: np.ndarray, X: np.ndarray, w: np.ndarray, none: float) -> float:
    """The lowest chance from which the first answer is the right one RIGHT of the time, where half as many questions as these have no answer in the list."""
    gone = X @ w
    gone[np.arange(len(y)), y] = -np.inf
    s = np.concatenate([gone, np.full((len(y), 1), none)], axis=1)
    Q = np.exp(s - s.max(axis=1, keepdims=True))
    Q /= Q.sum(axis=1, keepdims=True)
    top, ok = np.r_[P[:, :-1].max(axis=1), Q[:, :-1].max(axis=1)], np.r_[P[:, :-1].argmax(axis=1) == y, np.zeros(len(y), bool)]
    count = np.r_[np.ones(len(y)), np.full(len(y), 0.5)]
    order = np.argsort(-top)
    right = np.cumsum((ok * count)[order]) / np.cumsum(count[order])
    fits = np.flatnonzero((right >= RIGHT) & (np.arange(len(order)) >= 20))
    return float(top[order[fits[-1]]]) if len(fits) else 1.0


def rows(known: Known, asked: list) -> tuple[np.ndarray, np.ndarray]:
    at = {a.id: i for i, a in enumerate(known.answers)}
    asked = [(q, k) for q, k in asked if k in at]
    return np.array([known.features(q, program_of(q)) for q, _ in asked], np.float32), np.array([at[k] for _, k in asked])


def main() -> None:
    what, files = sys.argv[1], [Path(x) for x in sys.argv[2:]]
    encoder = Fresh(os.environ["ENCODER"], os.environ["VOCAB"], os.environ.get("WAYS", "")) if os.environ.get("ENCODER") else meaning()
    known, F = Known(read(), encoder), Known.FEATURES
    got = [json.loads(x) for f in files for x in f.read_text(encoding="utf-8").splitlines()]
    if what == "fit":
        asked = [(q, r["id"]) for r in got for q in dict.fromkeys(map(clean, r["ways"])) if len(q.split()) >= 2 and kept_out(q)]
        X, y = rows(known, asked)
        out = {}
        for name, use in (("meaning", np.ones(len(F), bool)), ("words", np.array([not k.startswith("m_") for k in F]))):
            half = np.arange(len(y)) % 2 == 0
            P = np.zeros((len(y), X.shape[1] + 1))
            for a, b in ((half, ~half), (~half, half)):
                P[b] = chances(X[b], *fit(X[a], y[a], use))
            report(f"{name}, other half", P, y)
            w, none = fit(X, y, use)
            sure = surely(P, y, X, w, none)
            out[name] = {"weights": {k: round(float(v), 3) for k, v in zip(F, w) if v}, "none": round(none, 3), "sure": round(sure, 3), "near": 0.03}
            print(json.dumps(out[name]), flush=True)
        Path(os.environ.get("RANKING", TO)).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
        return
    ranking = json.loads(Path(os.environ.get("RANKING", TO)).read_text(encoding="utf-8"))
    who = ("owner", "newcomer", "expert")
    asked = [(r[k], r["id"], k) for r in got for k in who if isinstance(r.get(k), str) and r[k].strip()]
    X, y = rows(known, [(q, k) for q, k, _ in asked])
    kind = np.array([k for _, i, k in asked if i in {a.id for a in known.answers}])
    for name in ("meaning", "words"):
        r = ranking[name]
        P = chances(X, np.array([r["weights"].get(k, 0.0) for k in F]), r["none"])
        report(name, P, y)
        for k in who:
            report(f"  {k}", P[kind == k], y[kind == k])
        top, ok = P[:, :-1].max(axis=1), P[:, :-1].argmax(axis=1) == y
        print(f"  given without a model: {np.mean(top >= r['sure']):.3f} of the questions, right {np.mean(ok[top >= r['sure']]) if (top >= r['sure']).any() else float('nan'):.3f}", flush=True)


if __name__ == "__main__":
    main()
