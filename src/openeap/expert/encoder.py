"""What a sentence means as a list of numbers, so that "how wide will the hole in my dam get" finds the page on breach width although it shares no word with it.

A small transformer (all-MiniLM-L6-v2, Apache License 2.0, 22 million numbers) in plain numpy: no AI library, no download and no graphics card are needed, and a question takes
a few milliseconds.
"""

from __future__ import annotations

import math
import re
import unicodedata

import numpy as np

HEADS, LONGEST = 12, 256  # attention heads; tokens of a text that count


class Words:
    """BERT's way of cutting a text into the pieces of words that the model knows."""

    def __init__(self, vocab: list[str]):
        self.id = {w: i for i, w in enumerate(vocab)}
        self.cls, self.sep, self.unk = (self.id[x] for x in ("[CLS]", "[SEP]", "[UNK]"))

    def __call__(self, text: str, most: int = LONGEST) -> list[int]:
        t = "".join(c for c in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(c) != "Mn")
        out = [self.cls]
        for w in re.findall(r"[^\W_]+|[^\w\s]|_", t):
            i, got = 0, []
            while i < len(w):
                j = len(w)
                while j > i and ("##" if i else "") + w[i:j] not in self.id:
                    j -= 1
                if j == i:
                    got = [self.unk]
                    break
                got.append(self.id[("##" if i else "") + w[i:j]])
                i = j
            out += got
            if len(out) >= most - 1:
                break
        return out[:most - 1] + [self.sep]


def _norm(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    m = x.mean(-1, keepdims=True)
    return (x - m) / np.sqrt(((x - m) ** 2).mean(-1, keepdims=True) + 1e-12) * w + b


def _gelu(x: np.ndarray) -> np.ndarray:
    """x times the share of a normal distribution below x."""
    t = 1.0 / (1.0 + 0.3275911 * np.abs(x) / math.sqrt(2))
    erf = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-x * x / 2)
    return 0.5 * x * (1.0 + np.sign(x) * erf)


class Encoder:
    def __init__(self, weights: dict[str, np.ndarray], vocab: list[str]):
        self.w = {k: np.asarray(v, np.float32) for k, v in weights.items()}
        self.words = Words(vocab)
        self.layers = 1 + max(int(k.split(".")[2]) for k in self.w if k.startswith("encoder.layer."))

    def __call__(self, texts: list[str]) -> np.ndarray:
        """One row of length 1 for each text."""
        ids = [self.words(t) for t in texts]
        n = max(map(len, ids))
        a, mask = np.zeros((len(ids), n), int), np.zeros((len(ids), n), np.float32)
        for i, x in enumerate(ids):
            a[i, :len(x)], mask[i, :len(x)] = x, 1
        w, e = self.w, "embeddings."
        x = _norm(w[e + "word_embeddings.weight"][a] + w[e + "position_embeddings.weight"][:n] + w[e + "token_type_embeddings.weight"][0], w[e + "LayerNorm.weight"], w[e + "LayerNorm.bias"])
        hide = (1.0 - mask)[:, None, None, :] * -1e9
        for k in range(self.layers):
            p = f"encoder.layer.{k}."
            lin = lambda y, name: y @ w[p + name + ".weight"].T + w[p + name + ".bias"]  # noqa: E731, B023
            q, c, v = (lin(x, f"attention.self.{s}").reshape(len(ids), n, HEADS, -1).transpose(0, 2, 1, 3) for s in ("query", "key", "value"))
            s = q @ c.transpose(0, 1, 3, 2) / math.sqrt(q.shape[-1]) + hide
            s = np.exp(s - s.max(-1, keepdims=True))
            y = ((s / s.sum(-1, keepdims=True)) @ v).transpose(0, 2, 1, 3).reshape(len(ids), n, -1)
            x = _norm(x + lin(y, "attention.output.dense"), w[p + "attention.output.LayerNorm.weight"], w[p + "attention.output.LayerNorm.bias"])
            x = _norm(x + lin(_gelu(lin(x, "intermediate.dense")), "output.dense"), w[p + "output.LayerNorm.weight"], w[p + "output.LayerNorm.bias"])
        out = (x * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
        return out / np.linalg.norm(out, axis=1, keepdims=True)
