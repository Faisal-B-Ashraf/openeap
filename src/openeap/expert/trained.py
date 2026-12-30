"""The part of the troubleshooter that has learned: from thousands of models of real dams, unaltered ones and ones with one mistake planted in them (tools/expert_lab/train.py). Unaltered: as OpenEAP sets
them up, or with another choice that a careful engineer could make. Nobody has held them against an official study, so an unaltered model can be wrong too.

It reads the same signs as the checks and answers three questions about a finished run:

    does it look like an unaltered one?                    a forest of small decision trees
    if not, like which mistake does it look?          a second forest
    is one of its signs unlike every unaltered run?       the range of each sign over all unaltered runs, for mistakes of a kind that nobody planted

The checks are rules with a reason; this is a trained eye without one. So it never overrules a check: it backs what the checks say, or asks where they are silent, and says that it is a
likeness and not a proof. Everything is plain numpy on arrays in data/trained_<kind>.npz.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import yaml

from .finding import Finding, problems

UNUSUAL = {"hms": "hms_unusual", "2d": "ras_unusual", "1d": "ras_unusual"}
CHOICES = {"flood_stopped", "breach_drowned", "lost_over_levees"}  # right at an unaltered run too: they ask about a choice, to take a road as closed, the flow at the dam as steady rather than exact, or a levee as the end of the model, and not about a mistake
AT_A_LEVEL = ("outlet.slope", "outlet.vs_valley", "outlet.vs_suggested", "outlet.depth_vs_above", "outlet.water_slope")  # a model that ends in the sea or a lake has no slope there, and that is right. Every model of
# the training ends with normal depth, so the trees took a dam on the coast of Maine for one that nothing lets the water out of
NO_FLOOD = 0.9  # so much of the peak is the flow that keeps the model running: the reservoir holds the storm back. At a dam in West Virginia that looked like a mistake, because only 1 of 1,130 unaltered runs is like it
LIKE = 0.95  # so many of the signs that every model of the training had must be there. At HEC's own 59 examples that is so at 3, each with a reservoir, a dam and a breach: the others are rivers with levees, gates and pumps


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


ODD = ("odd.tied", "odd.tied_next", "odd.other", "odd.other_next", "odd.many")


def oddness(out: np.ndarray, tied: np.ndarray) -> np.ndarray:
    """How strange each run is, in five numbers that the trees read beside its signs. out: how far each sign lies outside of the unaltered runs, in widths; tied: which signs hold the model against the project. The
    numbers do not say which sign it is, so the trees also learn from them what a mistake looks like that nobody planted."""
    first, second = (np.partition(np.c_[np.zeros((len(out), 2)), np.where(q, out, 0.0)], -2, axis=1)[:, -2:][:, ::-1] for q in (tied, ~tied))
    return np.c_[np.log1p(first), np.log1p(second), (np.where(tied, out, 0.0) > 0.3).sum(axis=1)].astype("float32")


class Model:
    """HEC-RAS's 1D and 2D runs learned together (the sign is_2d tells them apart), but each kind has its own limits and is held against its own unaltered runs."""

    def __init__(self, path: str | Path, kind: str = "hms"):
        z = np.load(path, allow_pickle=False)
        self.names, self.pages, self.about, own = [str(n) for n in z["names"]], [str(p) for p in z["pages"]], json.loads(str(z["about"])), "" if kind == "hms" else f"_{kind}"
        self.about.update(self.about.get("of", {}).get(kind, {}))
        self.is_2d = float(kind == "2d")
        self.whether, self.what = Forest(z, "whether"), Forest(z, "which", len(self.pages))
        self.low, self.high, self.middle, self.width = z[f"usual{own}"]
        self.steps, self.chance = z[f"steps{own}"], z[f"chance{own}"]
        self.place, self.has = z[f"place{own}"], np.isfinite(self.middle)  # has: the signs that such runs have
        self.always = z[f"always{own}"] if f"always{own}" in z else np.zeros(len(self.names), bool)  # the signs that each of them has, wherever it comes from
        self.asks_at, self.sure_at = self.about["limits"]
        far = np.ravel(self.about["strange_limit"])
        self.tied = z["tied"] if "tied" in z else np.zeros(len(self.names), bool)
        self.strange_at = np.where(self.tied, far[0], far[-1])
        self.hints_at, self.blind_hints_at = (self.about.get(k, math.inf) for k in ("hint_limit", "blind_hint_limit"))
        self.vague = float(self.about.get("vague", 0.0))  # with a smaller share of the first page the trees see that something is wrong, and not what

    def vector(self, signs: dict[str, float]) -> np.ndarray:
        x = np.array([self.is_2d if n == "is_2d" else signs.get(n, math.nan) for n in self.names], "float32")
        x[~np.isfinite(x)] = np.nan
        return x

    def knows(self, x: np.ndarray) -> bool:
        """Whether much is known about the place. A model from elsewhere, of whose place little is known, is measured against unaltered runs judged the same way."""
        return bool(np.isfinite(x[self.place]).mean() > 0.4)

    def limits(self, x: np.ndarray) -> tuple[float, float]:
        """From which score on it asks and is sure."""
        return (self.asks_at, self.sure_at) if self.knows(x) else tuple(self.about["blind_limits"])

    def hint(self, x: np.ndarray) -> float:
        """From which score on it gives a hint without a question."""
        return self.hints_at if self.knows(x) else self.blind_hints_at

    def seen(self, x: np.ndarray) -> np.ndarray:
        """What the first trees read: the signs, and how strange the run is."""
        return np.r_[x, oddness(self.strange(x)[None], self.tied)[0]].astype("float32") if self.about.get("reads_odd") else x

    def score(self, x: np.ndarray) -> float:
        """Above the first limit the run looks like one with a mistake in it."""
        return float(self.whether(self.seen(x))[0])

    def usual(self, x: np.ndarray, names: Sequence[str]) -> np.ndarray:
        """The same with what unaltered runs mostly have at these signs, so that they speak neither for a mistake nor against one."""
        return np.where(np.isin(self.names, names), self.middle, x).astype("float32")

    def why(self, x: np.ndarray, many: int = 3, but: Sequence[str] = ()) -> list[str]:
        """The signs that speak loudest for a mistake: first those that no unaltered run has, then those that moved the score most. but: signs that are not this run's own."""
        out = self.strange(x)
        far, push = out / self.strange_at, self.whether.push(self.seen(x), len(self.names) + len(ODD))
        top = [int(i) for i in np.argsort(-far) if far[i] > 1]
        for i in np.argsort(-push):
            if push[i] > 0:
                j = int(i) if i < len(self.names) else int(np.argmax(np.where(self.tied == ("tied" in ODD[i - len(self.names)] or i == len(self.names) + 4), out, 0.0)))
                if self.names[j] not in ("is_2d", *but) and j not in top and (i < len(self.names) or out[j] > 0):
                    top.append(j)
        return [self.names[i] for i in top[:many]]

    def which(self, x: np.ndarray) -> np.ndarray:
        """The chance of each page, for a run with a mistake in it."""
        s = self.what(x)
        s = np.exp(s - s.max())
        return s / s.sum()

    def strange(self, x: np.ndarray) -> np.ndarray:
        """How far each sign lies outside of everything seen in unaltered runs, in widths of the usual range. 0: inside."""
        with np.errstate(invalid="ignore"):
            return np.nan_to_num(np.maximum(np.maximum(x - self.high, self.low - x) / self.width, 0.0))

    def odds(self, score: float) -> float:
        """The share of wrong runs among as many wrong as unaltered ones with a score like this."""
        return float(self.chance[int(np.searchsorted(self.steps, score))])


KINDS = ("hms", "1d", "2d")


@lru_cache(maxsize=4)
def model(kind: str) -> Optional[Model]:
    """Nothing for a run whose kind is not known, such as one that stopped before HEC-RAS wrote any water."""
    if kind not in KINDS:
        return None
    f = resources.files("openeap.expert").joinpath("data", f"trained_{'hms' if kind == 'hms' else 'ras'}.npz")
    return Model(str(f), kind) if f.is_file() else None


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
    """One sign in words: what the run has, and between which values the unaltered runs lie."""
    i, w = m.names.index(name), words().get(name) or {"says": name, "as": "number"}
    a, b, v = (written(w["as"], float(q)) for q in (m.low[i], m.high[i], x[i]))
    return f"{w['says']}: {v}. In runs without a planted mistake: {a if a == b else f'{a} to {b}'}."


def join(kind: str, signs: dict[str, float], found: list[Finding], run: str = "") -> list[Finding]:
    """The findings of the checks, together with what the trained part has to say about the same run."""
    m = model(kind)
    if m is None or run == "sdf_no_breach" and signs.get("flow.least_share", 0.0) > NO_FLOOD:
        return found
    x = m.vector(signs)
    if np.isfinite(x[m.has]).mean() < 0.3 or m.always.any() and np.isfinite(x[m.always]).mean() < LIKE:
        return found  # too little is known about this run to compare it, or it is a model of another kind, such as a river without a dam
    but = AT_A_LEVEL if signs.get("outlet.given") == 1.0 else ()
    x = m.usual(x, but)
    score, out, (asks_at, sure_at) = m.score(x), m.strange(x) / m.strange_at, m.limits(x)
    asked = [f for f in found if f.severity != "note" and f.id not in CHOICES]
    odd = [m.names[i] for i in np.argsort(-out) if out[i] > 1][:3]
    if score > asks_at:
        p = m.which(x)
        order = np.argsort(-p)
        first, share = m.pages[order[0]], float(p[order[0]])
        agrees = [f for f in asked if f.id in {m.pages[i] for i in order[:3] if p[i] > 0.1}]
        for f in agrees:
            f.evidence.append(f"{who(m)} sees it too.")
        if asked and not agrees and share > 0.6 and first not in {f.id for f in found}:
            asked[0].evidence.append(f"{who(m)} rather thinks of this: {problems()[first].title}.")
        if not asked and odd and share < m.vague:  # at a dam in Maine they named another mistake in each of its three floods, because of one number: the reservoir holds a quarter less than the record says
            return [*found, unlike(m, kind, x, out, run, m.odds(score), [problems()[m.pages[i]].title for i in order[:3]])]
        if not asked:
            top = m.why(x, but=but)
            others = [problems()[m.pages[i]].title for i in order[1:3] if p[i] > 0.1]
            sure = score > sure_at
            why = "No check finds a mistake, but not all numbers are like those of the runs in which none was planted, and" if odd else "No single number is out of bounds, but"
            return [*found, Finding(first, "check", f"{why} together they look like this mistake. {who(m)} compared the run with {m.about['wrong']:,} runs that have a planted mistake and {m.about['sound']:,} without one, of "
                                    f"{m.about['dams']} dams.{' It is a likeness, not a proof.' if not sure else ''}", [said(m, n, x) for n in top] + ([f"It could also be this: {'; or: '.join(others)}."] if others else []),
                                    confidence=round(m.odds(score) * min(share + 0.2, 1.0), 2), source="model", run=run, signs=top)]
    elif not asked and not odd and score > m.hint(x):
        p = m.which(x)
        first, top = m.pages[int(np.argmax(p))], m.why(x, but=but)
        if first not in {f.id for f in found}:
            return [*found, Finding(first, "note", f"No check finds a mistake, but {who(m)} sees more likeness to runs with a planted mistake here than in 19 of 20 runs without one, most of all to this mistake. That can be chance. Look at the numbers below once.",
                                    [said(m, n, x) for n in top], confidence=round(m.odds(score) * float(p.max()), 2), source="model", run=run, signs=top)]
    elif not asked and odd:
        return [*found, unlike(m, kind, x, out, run)]
    return found


def unlike(m: Model, kind: str, x: np.ndarray, out: np.ndarray, run: str, odds: float = 0.0, likes: Sequence[str] = ()) -> Finding:
    """The question about a run with a sign that no unaltered run has. likes: what the trees think of, where they can't tell which it is."""
    top = [m.names[i] for i in np.argsort(-out) if out[i] > 0.5][:3]
    return Finding(UNUSUAL[kind], "check", f"No check finds a mistake in this run, but it is unlike all {m.about['scores']['sound']:,} runs without a planted mistake that OpenEAP has learned from.",
                   [said(m, n, x) for n in top] + ([f"It looks a little like several mistakes: {'; '.join(likes)}. {who(m)} can't tell which."] if likes else []), confidence=round(max(odds, 0.5), 2), source="model", run=run, signs=top)


def who(m: Model) -> str:
    return "OpenEAP's trained eye"


def card(kind: str) -> dict[str, Any]:
    """What the model was trained on and how well it did, for the report and the manual."""
    m = model(kind)
    return m.about if m is not None else {}
