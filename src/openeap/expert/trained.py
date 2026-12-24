"""The part of the troubleshooter that has learned: from thousands of models of real dams, sound ones and ones with one mistake planted in them (tools/expert_lab/train.py).

It reads the same signs as the checks and answers three questions about a finished run:

    does it look like a sound one?                    a forest of small decision trees
    if not, like which mistake does it look?          a second forest
    is one of its signs unlike every sound run?       the range of each sign over all sound runs, for mistakes of a kind that nobody planted

The checks are rules with a reason; this is a trained eye without one. So it never overrules a check: it backs what the checks say, or asks where they are silent, and says that it is a
likeness and not a proof. Everything is plain numpy on arrays in data/trained_<kind>.npz.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml

from .finding import Finding, problems

UNUSUAL = {"hms": "hms_unusual", "2d": "ras_unusual", "1d": "ras_unusual"}


class Forest:
    """Decision trees as arrays. A way that leads to -1 - i ends in leaf i; a missing value goes the way that the training found best for it."""

    def __init__(self, z, prefix: str, groups: int = 1):
        self.feature, self.limit, self.left, self.right, self.blank, self.mean, self.leaf, self.root = (z[f"{prefix}_{k}"] for k in ("feature", "limit", "left", "right", "blank", "mean", "leaf", "root"))
        self.groups = groups

    def ways(self, x: np.ndarray) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
        """(the leaf of each tree, the steps on the way: trees, nodes, where each led)."""
        at, steps = self.root.copy(), []
        going = np.flatnonzero(at >= 0)
        v = np.nan_to_num(x, nan=0.0)
        empty = np.isnan(x)
        while len(going):
            n = at[going]
            f = self.feature[n]
            left = np.where(empty[f] & (self.blank[n] // 2 == 2), self.blank[n] % 2 == 1, v[f] <= self.limit[n])
            to = np.where(left, self.left[n], self.right[n])
            steps.append((going, n, to))
            at[going] = to
            going = going[to >= 0]
        return -1 - at, steps

    def __call__(self, x: np.ndarray) -> np.ndarray:
        leaf, _ = self.ways(x)
        v = self.leaf[leaf]
        return np.array([v[i :: self.groups].sum() for i in range(self.groups)])

    def push(self, x: np.ndarray, n: int) -> np.ndarray:
        """How much each sign moved the score: along the way through every tree, the change of the mean score behind each step goes to the sign asked there."""
        out = np.zeros(n)
        _, steps = self.ways(x)
        for _, node, to in steps:
            after = np.where(to >= 0, self.mean[np.maximum(to, 0)], self.leaf[np.maximum(-1 - to, 0)])
            np.add.at(out, self.feature[node], after - self.mean[node])
        return out


class Model:
    def __init__(self, path: str | Path):
        z = np.load(path, allow_pickle=False)
        self.names, self.pages, self.about = [str(n) for n in z["names"]], [str(p) for p in z["pages"]], json.loads(str(z["about"]))
        self.whether, self.what = Forest(z, "whether"), Forest(z, "which", len(self.pages))
        self.low, self.high, self.middle, self.width = z["usual"]
        self.steps, self.chance = z["steps"], z["chance"]
        self.place = z["place"]
        self.asks_at, self.sure_at = self.about["limits"]
        self.strange_at = self.about["strange_limit"]

    def vector(self, signs: dict[str, float]) -> np.ndarray:
        x = np.array([signs.get(n, math.nan) for n in self.names], "float32")
        x[~np.isfinite(x)] = np.nan
        return x

    def limits(self, x: np.ndarray) -> tuple[float, float]:
        """From which score on it asks and is sure. A model from elsewhere, of whose place little is known, is measured against sound runs judged the same way."""
        return (self.asks_at, self.sure_at) if np.isfinite(x[self.place]).mean() > 0.4 else tuple(self.about["blind_limits"])

    def score(self, x: np.ndarray) -> float:
        """Above the first limit the run looks like one with a mistake in it."""
        return float(self.whether(x)[0])

    def which(self, x: np.ndarray) -> np.ndarray:
        """The chance of each page, for a run with a mistake in it."""
        s = self.what(x)
        s = np.exp(s - s.max())
        return s / s.sum()

    def strange(self, x: np.ndarray) -> np.ndarray:
        """How far each sign lies outside of everything seen in sound runs, in widths of the usual range. 0: inside."""
        with np.errstate(invalid="ignore"):
            return np.nan_to_num(np.maximum(np.maximum(x - self.high, self.low - x) / self.width, 0.0))

    def odds(self, score: float) -> float:
        """The share of wrong runs among as many wrong as sound ones with a score like this."""
        return float(self.chance[int(np.searchsorted(self.steps, score))])


@lru_cache(maxsize=4)
def model(kind: str) -> Optional[Model]:
    f = resources.files("openeap.expert").joinpath("data", f"trained_{kind}.npz")
    return Model(str(f)) if f.is_file() else None


@lru_cache(maxsize=1)
def words() -> dict[str, dict]:
    """What each sign is, in plain words, and how its number is written."""
    return yaml.safe_load(resources.files("openeap.expert").joinpath("data", "signs.yaml").read_text(encoding="utf-8"))


def written(how: str, v: float) -> str:
    if not math.isfinite(v):
        return "unknown"
    if how in ("log2", "ln"):
        r = 2.0**v if how == "log2" else math.exp(v)
        return f"{r:.0f} times" if r >= 20 else f"{r:.3g} times" if r >= 0.1 else f"1/{1 / r:.0f}"
    if how == "exp":
        v = math.exp(v)
    if how in ("share", "height"):
        return f"{100 * v:.0f}%" if abs(v) >= 0.1 else f"{100 * v:.1f}%"
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:.3g}"


def said(m: Model, name: str, x: np.ndarray) -> str:
    """One sign in words: what the run has, and between which values the sound runs lie."""
    i, w = m.names.index(name), words().get(name) or {"says": name, "as": "number"}
    a, b, v = (written(w["as"], float(q)) for q in (m.low[i], m.high[i], x[i]))
    return f"{w['says']}: {v}. In sound runs: {a if a == b else f'{a} to {b}'}."


def join(kind: str, signs: dict[str, float], found: list[Finding], run: str = "") -> list[Finding]:
    """The findings of the checks, together with what the trained part has to say about the same run."""
    m = model(kind)
    if m is None:
        return found
    x = m.vector(signs)
    if np.isfinite(x).mean() < 0.3:
        return found  # too little is known about this run to compare it
    score, out, (asks_at, sure_at) = m.score(x), m.strange(x), m.limits(x)
    asked = [f for f in found if f.severity != "note"]
    if score > asks_at:
        p = m.which(x)
        order = np.argsort(-p)
        first, share = m.pages[order[0]], float(p[order[0]])
        agrees = [f for f in asked if f.id in {m.pages[i] for i in order[:3] if p[i] > 0.1}]
        for f in agrees:
            f.evidence.append(f"{who(m)} sees it too.")
        if asked and not agrees and share > 0.6 and first not in {f.id for f in found}:
            asked[0].evidence.append(f"{who(m)} rather thinks of this: {problems()[first].title}.")
        if not asked:
            push = m.whether.push(x, len(m.names))
            top = [m.names[i] for i in np.argsort(-push) if push[i] > 0][:3]
            others = [problems()[m.pages[i]].title for i in order[1:3] if p[i] > 0.1]
            sure = score > sure_at
            return [*found, Finding(first, "check", f"No single number is out of bounds, but together they look like this mistake. {who(m)} compared the run with {m.about['sound']:,} sound and {m.about['wrong']:,} wrong ones of "
                                    f"{m.about['dams']} dams.{' It is a likeness, not a proof.' if not sure else ''}", [said(m, n, x) for n in top] + ([f"It could also be this: {'; or: '.join(others)}."] if others else []),
                                    confidence=round(m.odds(score) * min(share + 0.2, 1.0), 2), source="model", run=run, signs=top)]
    elif not asked and out.max() > m.strange_at:
        top = [m.names[i] for i in np.argsort(-out) if out[i] > 0.5 * m.strange_at][:3]
        return [*found, Finding(UNUSUAL[kind], "check", f"No check has anything against this run, but it is unlike all {m.about['sound']:,} sound runs that OpenEAP was trained on.", [said(m, n, x) for n in top], confidence=0.5,
                                source="model", run=run, signs=top)]
    return found


def who(m: Model) -> str:
    return "OpenEAP's trained eye"


def card(kind: str) -> dict[str, Any]:
    """What the model was trained on and how well it did, for the report and the manual."""
    m = model(kind)
    return m.about if m is not None else {}
