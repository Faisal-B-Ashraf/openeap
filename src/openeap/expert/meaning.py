"""The small language encoder that comes with OpenEAP, and the vectors of everything it is compared with.

data/encoder.npz holds the encoder (encoder.py) with its numbers rounded to 8 bits and the words it knows, data/pages.npz one vector for each page of the library, and data/meaning.npz one
for each way of asking, each answer and each question that an open model wrote for an answer. Three files, because they change at different times: the first hardly ever, the last with every
new answer. tools/expert_lab/meaning.py makes them. A text that has no vector there gets it when OpenEAP starts. Without the encoder OpenEAP goes by the words alone.
"""

from __future__ import annotations

import hashlib
import io
from functools import lru_cache
from importlib import resources
from typing import Optional

import numpy as np

from .encoder import Encoder


FILES = ("encoder", "pages", "meaning")


def marks(texts: list[str]) -> np.ndarray:
    """A number for each text, by which its stored vector is found."""
    return np.array([int.from_bytes(hashlib.sha256(t.encode()).digest()[:8], "little") for t in texts], np.uint64)


def pack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A matrix in 8 bits, with one scale for each row."""
    top = np.abs(x).max(axis=1, keepdims=True)
    scale = np.where(top > 0, top / 127.0, 1.0).astype(np.float32)
    return np.round(x / scale).astype(np.int8), scale


class Meaning:
    def __init__(self, data: dict[str, np.ndarray]):
        self.data = data
        w = {k[2:]: data[k].astype(np.float32) * data["s:" + k[2:]] if "s:" + k[2:] in data else data[k].astype(np.float32) for k in data if k.startswith("w:")}
        self.encoder = Encoder(w, bytes(data["vocab"]).decode("utf-8").split("\n"))
        self.last: tuple[str, Optional[np.ndarray]] = ("", None)

    def of(self, text: str) -> np.ndarray:
        """The vector of a question, of length 1."""
        if self.last[0] != text or self.last[1] is None:
            self.last = (text, self.encoder([text])[0])
        return self.last[1]

    def vectors(self, name: str, texts: list[str]) -> np.ndarray:
        """The vectors of texts that OpenEAP knows, from the file, and for a text that is new or was changed since the file was made worked out now."""
        if f"v:{name}" not in self.data:
            return self.encode(texts)
        at = {m: i for i, m in enumerate(self.data[f"m:{name}"].tolist())}
        i = np.array([at.get(m, -1) for m in marks(texts).tolist()], int)
        there, new = np.flatnonzero(i >= 0), np.flatnonzero(i < 0)
        out = np.zeros((len(texts), 384), np.float32)
        v = self.data[f"v:{name}"][i[there]].astype(np.float32) * self.data[f"c:{name}"][i[there]]
        out[there] = v / np.linalg.norm(v, axis=1, keepdims=True)
        if len(new):
            out[new] = self.encode([texts[k] for k in new])
        return out

    def more(self) -> tuple[np.ndarray, list[str]]:
        """(vectors, the answer each belongs to) of the questions that an open model wrote for OpenEAP's answers. Only their vectors are kept, not their words."""
        if "v:more" not in self.data:
            return np.zeros((0, 384), np.float32), []
        v = self.data["v:more"].astype(np.float32) * self.data["c:more"]
        return v / np.linalg.norm(v, axis=1, keepdims=True), [str(k) for k in self.data["k:more"]]

    def encode(self, texts: list[str], at_once: int = 16) -> np.ndarray:
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = np.zeros((len(texts), 384), np.float32)
        for k in range(0, len(order), at_once):
            out[order[k:k + at_once]] = self.encoder([texts[i] for i in order[k:k + at_once]])
        return out


@lru_cache(maxsize=1)
def meaning() -> Optional[Meaning]:
    data: dict[str, np.ndarray] = {}
    for name in FILES:
        f = resources.files("openeap.expert").joinpath(f"data/{name}.npz")
        if f.is_file():
            with np.load(io.BytesIO(f.read_bytes()), allow_pickle=False) as z:
                data.update({k: z[k] for k in z.files})
    return Meaning(data) if "vocab" in data else None
