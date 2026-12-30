"""Train the checks that learn: models with one mistake in them against their sound twins, told apart by the signs of the finished run.

    python train.py try <hms|ras>       cross-validation by dam: every dam is judged by models that have never seen it
    python train.py unseen <hms|ras>    the same with one kind of mistake left out of the training: is it noticed all the same?
    python train.py fit <hms|ras>       the model that ships with OpenEAP, on all training dams   -> src/openeap/expert/data/trained_<hms|ras>.npz
    python train.py test <hms|ras>      that model on the dams set aside before the first training

The tables come from storms.py (HEC-HMS) and table.py (HEC-RAS). Two small forests of decision trees (LightGBM) are trained: one says whether a run looks like a sound
one, the other which mistake it looks like. openeap.expert.trained reads them with numpy alone. A mistake that changes the answer by less than a few percent is not one that has to be
found, so those runs are left out.

HEC-RAS runs take minutes, so there are few of them. Two things make more of them, and both were tried with cross-validation first: 1D and 2D models learn together, because most mistakes leave
the same marks in both, and the change that a mistake or another sound setting made at one dam (against the same model without it) is put onto unaltered runs of other dams (moved).
MORE=<another table.npz> takes its unaltered runs along, of dams at which only the three floods with OpenEAP's own values were computed (LAB_FIRST=1 in lab.py): so the limits rest on more valleys.
CONFIRMED=<another table.npz> takes all runs of dams along at which the river is FEMA's own model and FEMA's levels confirm it (confirmed.py, then RUNS=confirmed_runs table.py), and tells how those do by themselves.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Optional

import numpy as np

HERE = Path(__file__).resolve().parent
LAB = Path(os.environ.get("OPENEAP_LAB", "/home/user/lab"))
OUT = HERE.parent.parent / "src/openeap/expert/data"
sys.path[:0] = [str(HERE)]
warnings.filterwarnings("ignore")
THREADS = int(os.environ.get("THREADS", "2"))
FOLDS = int(os.environ.get("FOLDS", "5"))
FALSE_ALARMS = (0.02, 0.005)  # shares of unaltered runs that the two limits let through: from the first on it asks, from the second on it is sure
HINT = 0.05  # this share of the unaltered runs gets a hint without a question
STRANGE = (0.01, 0.005)  # the shares of unaltered runs that may look unlike all the others: by a sign that is tied to the project (signs.yaml), and by any other sign
ALWAYS = 0.97  # a sign that so many runs have belongs to the kind of model it learned from
KINDS = {"hms": ("hms",), "ras": ("1d", "2d")}  # each has its own limits
READS_ODD = {"hms": False, "ras": True}  # whether the forest that tells sound from wrong also reads how strange a run is. In the first try it then found 88% of the wrong 1D runs of dams it did not know, without 61%
MOVED = {"hms": 0, "ras": 8}  # onto so many unaltered runs the change of a mistake is put
FORESTS = {"hms": dict(learning_rate=0.1, feature_fraction=0.6, rounds=180, rounds_which=60), "ras": dict(learning_rate=0.06, feature_fraction=0.25, rounds=250, rounds_which=100)}

# HEC-HMS: the mistake that was planted -> the page about it. For HEC-RAS both have one name, except these.
HMS = {"rain_small": "hms_storm_depth", "rain_units": "hms_storm_depth", "rain_flat": "hms_storm_flat", "rain_cut": "hms_storm_cut", "loss_low": "hms_losses_low", "loss_none": "hms_losses_low",
       "impervious": "hms_losses_low", "loss_high": "hms_losses_high", "abstraction": "hms_losses_high", "lag_minutes": "hms_lag_odd", "lag_short": "hms_lag_odd", "lag_long": "hms_lag_odd",
       "no_transform": "hms_no_transform", "prf_odd": "hms_prf_odd", "area_units": "hms_area_odd", "area_low": "hms_area_odd", "area_high": "hms_area_odd", "base_flow": "hms_base_flow",
       "ratio_off": "hms_ratio_off", "step_long": "hms_step_rough", "run_short": "hms_run_short", "pool_low": "hms_start_low", "pool_high": "hms_start_high", "storage_units": "hms_storage_units",
       "storage_datum": "hms_storage_datum", "outflow_units": "hms_outflow_off", "spillway_size": "hms_outflow_off", "spillway_missing": "hms_spillway_missing", "spillway_low": "hms_spillway_level",
       "crest_off": "hms_top_level"}
RAS = {"storm_other": "inflow_other", "tables_low": "sections_narrow", "no_warmup": "start_jump", "double_soon": "breach_uneven",
       "road_table_low": "road_table_short", "start_late": "starts_late"}
# signs with a unit, which only say how large the dam and its watershed are
SIZES = {"start_in_cfs", "start_out_cfs", "rain_in", "rain_day_in", "runoff_in", "peak_cfs", "area_sqmi", "lag_hr", "rise_ft", "start_below_normal_ft", "pool_to_top_of_table", "storm.runoff_in", "storm.peak_per_sqmi", "cells.count", "valley.miles",
         "run.hours", "storage.acres", "output.seconds"}
# what is known about the place from elsewhere, in groups that go missing together
PLACE = {"hms": [("area_vs_map",), ("area_vs_record",), ("lag_vs_known",), ("base_vs_mean",), ("rain_vs_100yr",), ("rain_vs_need", "ratio_vs_need"), ("cn_vs_known", "rate_vs_soil", "runoff_vs_known", "loss_vs_known"),
                 ("land_slope",), ("storage_at_pool", "level_at_pool", "acres_at_pool"), ("storage_at_crest", "level_at_crest"), ("capacity_vs_record",),
                 ("outflow_begins", "outflow_halfway", "outflow_at_crest", "outflow_over_crest", "top_in_table"), ("start_share", "start_vs_pool"),
                 ("pool_over_crest", "rise_vs_height", "table_bottom", "table_top")]}
LAB_LIMITS = {"cells_coarse", "run_short", "output_coarse",  # where the lab saves time and an unaltered run is not quite sound: larger cells than OpenEAP suggests, a shorter run
              "start_from_rest",  # and the 1D runs that were made before OpenEAP put a section close behind the dam
              "starts_late",  # and the storm runs that began 3 hours before the pool stood highest, before they began with the storm's first water
              "road_drowned",  # and the 2D runs with the weir formula over every road, before OpenEAP took the 2D equations over those that the flood drowns
              "breach_piled",  # and the 2D runs with cells of the ordinary size right below the breach
              "mesh_narrow"}  # and the 2D area where the lab's piece of terrain ends inside the flood
DITHER = {"water_lost": 0.002, "still_rising": 0.002}  # exactly nothing in the fast copy of HEC-HMS, nearly nothing in HEC-HMS


@dataclass
class Table:
    kind: str
    names: list[str]
    X: np.ndarray
    dam: np.ndarray
    fault: np.ndarray  # "" for an unaltered run
    page: np.ndarray  # the problem that names it
    effect: np.ndarray
    blind: np.ndarray  # X for one who knows nothing about the place, as with a model from elsewhere
    model: np.ndarray  # hms, 1d or 2d
    flood: np.ndarray
    case: np.ndarray  # its name in the lab
    twin: np.ndarray  # X of the run that differs from this one only by the mistake, or, for an unaltered run with other settings than OpenEAP's, of the one with OpenEAP's
    fema: np.ndarray  # whether the river is FEMA's own model and gives FEMA's levels

    def of(self, rows: np.ndarray) -> "Table":
        return replace(self, **{f.name: getattr(self, f.name)[rows] for f in fields(self) if f.name not in ("kind", "names")})

    def plus(self, other: "Table") -> "Table":
        return replace(self, **{f.name: np.concatenate([getattr(self, f.name), getattr(other, f.name)]) for f in fields(self) if f.name not in ("kind", "names")})


def held_out(dams) -> set[str]:
    """The dams set aside for the last test: one in five by a rule that was fixed before the first training, but none that the checks were developed on."""
    from storms import seed

    used = {"SC01151", "IN00369", "OK00256", "PA00662", "AR00895", "PA00331", "IA02017", "OH00722", "TN09905"}
    used |= {x for x in (Path(__file__).parent / "second_draw.txt").read_text().splitlines() if not x.startswith("#")}
    return {d for d in dams if seed("held out", d) % 5 == 0 and d not in used}


def lab_limit(r: dict) -> str:
    """Why an unaltered run of the lab is neither taught nor counted as an unaltered one."""
    found = {x["id"] for x in r["found"] if x["severity"] != "note"}
    if r["fault"]:
        return ""
    return "the lab saved time on them, and the checks say so rightly" if found & LAB_LIMITS else \
        "HEC-RAS's own weir exponent of 1 made its flow at the dam wrong" if (r.get("varied") or {}).get("submergence") == 1.0 and "flow_flips" in found else ""


def untaught(r: dict) -> str:
    """Why a run is not learned from. The exam still counts the first two kinds."""
    if r.get("trickle"):
        return "the failure lets out next to nothing there, and the trained part is not asked then"
    if not r["fault"] and any(x["id"] == "lengths_wrong" and x["severity"] != "note" for x in r["found"]):
        return "OpenEAP itself had put wrong lengths into the model, which is mended since"
    return lab_limit(r)


def tables(kind: str) -> tuple[list[dict], list[str], np.ndarray, Optional[np.ndarray]]:
    """(the runs, the names of the signs, the signs, the same for one who knows nothing about the place)"""
    z = np.load(LAB / ("storms.npz" if kind == "hms" else "table.npz"), allow_pickle=False)
    R, names, X, B = json.loads(str(z["rows"])), [str(n) for n in z["names"]], z["X"].astype("float32"), z["blind"].astype("float32") if "blind" in z.files else None
    for what, first, all_ in (("MORE", -1, False), ("CONFIRMED", -101, True)):
        if kind != "hms" and os.environ.get(what):
            R, names, X, B = together(R, names, X, B, Path(os.environ[what]), first, all_)
    return R, names, X, B


def together(R: list[dict], names: list[str], X: np.ndarray, B: np.ndarray, other: Path, first: int, all_: bool) -> tuple[list[dict], list[str], np.ndarray, np.ndarray]:
    """The table with the runs of another one: all of them, or the unaltered ones. first: their variants count down from here, so that none of them is the twin of a run in this table.

    Kinds of mistakes that are not in the lab's own list belong to the extra exam. They stay out, so that the trees meet them unprepared there."""
    from faults import FAULTS

    z = np.load(other, allow_pickle=False)
    also = json.loads(str(z["rows"]))
    q, every = [i for i, r in enumerate(also) if not r["fault"] or all_ and r["fault"] in FAULTS], sorted({*names, *(str(n) for n in z["names"])})
    print(f"{sum(bool(r['fault']) and r['fault'] not in FAULTS for r in also) if all_ else 0} runs of {other.name} have a mistake of the extra exam and are not learned from")

    def wide(Y: np.ndarray, own: list[str]) -> np.ndarray:
        out = np.full((len(Y), len(every)), np.nan, "float32")
        out[:, [every.index(n) for n in own]] = Y
        return out

    X, B = (np.vstack([wide(a, names), wide(z[k][q], [str(n) for n in z["names"]])]) for a, k in ((X, "X"), (B, "blind")))
    return R + [{**also[i], "variant": first - also[i]["variant"], "fema": all_} for i in q], every, X, B


def load(kind: str) -> Table:
    R, names, X, every_blind = tables(kind)
    small = 0.08 if kind == "hms" else 0.05
    keep = np.array([(kind == "hms" or r["kind"] in KINDS[kind] and bool(r.get("ok"))) and (not r["fault"] or (r["effect"] is not None and r["effect"] >= small)) for r in R])
    twin = np.full(X.shape, np.nan, "float32")
    if kind != "hms":  # not taught as sound, and not counted as such
        sound = {(r["dam"], r["kind"], r["flood"], r["variant"]): i for i, r in enumerate(R) if not r["fault"] and r.get("ok")}
        for i, r in enumerate(R):
            j = sound.get((r["dam"], r["kind"], r["flood"], r["variant"] if r["fault"] or r["variant"] < 0 else 0), i)
            if j != i:
                twin[i] = X[j]
        why = np.array([untaught(r) if k else "" for r, k in zip(R, keep)])
        keep &= why == ""
        for w in sorted(set(why) - {""}):
            print(f"{(why == w).sum()} runs are left out: {w}")
    cols = [i for i, n in enumerate(names) if n not in SIZES and np.isfinite(X[keep][:, i]).mean() > 0.02]
    R = [r for r, k in zip(R, keep) if k]
    names_of = HMS if kind == "hms" else RAS
    page = np.array([names_of.get(r["fault"], r["fault"]) for r in R])
    names, X, twin = [names[i] for i in cols], X[keep][:, cols], twin[keep][:, cols]
    if kind == "hms":
        gone = {n for g in PLACE["hms"] for n in g}
        B = np.where([n in gone for n in names], np.nan, X).astype("float32")
    else:
        B = every_blind[keep][:, cols]
        two = np.array([[r["kind"] == "2d"] for r in R], "float32")
        names, X, B, twin = [*names, "is_2d"], np.hstack([X, two]), np.hstack([B, two]), np.hstack([twin, two])
    return Table(kind, names, X, np.array([r["dam"] for r in R]), np.array([r["fault"] for r in R]), page, np.array([r["effect"] or 0.0 for r in R]), B,
                 np.array([r.get("kind", kind) for r in R]), np.array([r.get("flood", "") for r in R]), np.array([r.get("case", "") for r in R]), twin, np.array([bool(r.get("fema")) for r in R]))


def moved(t: Table, rng, times: int) -> Table:
    """The change that a mistake (or another sound setting) made to the signs of its own model, put onto unaltered runs of the same kind and flood at other dams, so many times each."""
    of, onto = [], []
    for i in np.flatnonzero(np.isfinite(t.twin[:, :-1]).any(axis=1)):
        near = np.flatnonzero((t.fault == "") & (t.model == t.model[i]) & (t.flood == t.flood[i]) & (t.dam != t.dam[i]))
        pick = rng.choice(near, min(times, len(near)), replace=False) if len(near) else []
        of, onto = [*of, *[i] * len(pick)], [*onto, *pick]
    if not of:
        return t.of(np.zeros(0, int))
    out, base = t.of(np.array(of)), t.of(np.array(onto))
    here, before = np.isfinite(out.X), np.isfinite(out.twin)
    X = base.X + out.X - out.twin
    X = np.where(np.isfinite(X), X, np.where(here & ~before, out.X, np.where(before & ~here, np.nan, base.X))).astype("float32")  # a sign that came with the mistake or went with it
    X[:, -1] = out.X[:, -1]
    return replace(out, dam=base.dam, fema=base.fema, X=X, blind=np.where(np.isfinite(base.blind) | np.isfinite(out.blind), X, np.nan).astype("float32"))


def blurred(t: Table, rng) -> tuple[Table, np.ndarray]:
    """(the table with a second copy of every row in which some of what is known about the place is missing, and a third that knows nothing about it; the weights of the rows)"""
    X = t.X.copy()
    for group in PLACE.get(t.kind) or sorted({(n,) for i, n in enumerate(t.names) if not np.array_equal(t.X[:, i], t.blind[:, i], equal_nan=True)}):
        out = rng.random(len(X)) < 0.3
        for c in (t.names.index(n) for n in group if n in t.names):
            X[out, c] = np.nan
    all_ = replace(t.plus(t).plus(t), X=np.concatenate([t.X, X, t.blind]))
    for n, s in DITHER.items():
        if n in all_.names:
            all_.X[:, all_.names.index(n)] += rng.normal(0, s, len(all_.X)).astype("float32")
    return all_, np.repeat([1.0, 1.0, 0.5], len(t.X))


def grow(X: np.ndarray, y: np.ndarray, weight: np.ndarray, how: dict, seed: int, rounds: str = "rounds", **what):
    """One forest."""
    import lightgbm as lgb

    common = dict(num_threads=THREADS, verbosity=-1, learning_rate=how["learning_rate"], min_data_in_leaf=12, feature_fraction=how["feature_fraction"], bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0, max_bin=127, seed=seed)
    return lgb.train({**common, **what}, lgb.Dataset(X, y, weight=weight), how[rounds])


def whether(t: Table, seed: int = 1):
    """(the forest that tells sound from wrong, the rows it learned from and their weights)"""
    rng, times, how = np.random.default_rng(seed), MOVED[t.kind], FORESTS[t.kind]
    more = moved(t, rng, times) if times else t.of(np.zeros(0, int))
    b, weight = blurred(t.plus(more), rng)
    weight = weight * np.tile(np.r_[np.ones(len(t.X)), np.full(len(more.X), 1.0 / max(times, 1))], 3)
    wrong = b.fault != ""
    even = np.where(wrong, 1.0, weight[wrong].sum() / max(weight[~wrong].sum(), 1e-9))  # sound and wrong runs weigh the same
    return grow(np.c_[b.X, cross_odd(b, t)] if READS_ODD[t.kind] else b.X, wrong.astype(int), weight * even, how, seed, objective="binary", num_leaves=12), b, weight


def odd_against(b: Table, t: Table) -> np.ndarray:
    """How strange each run of b is against the unaltered runs of t, each kind against its own."""
    from openeap.expert.trained import ODD, oddness

    out = np.zeros((len(b.X), len(ODD)), "float32")
    for k in KINDS[t.kind]:
        q = b.model == k
        if q.any():
            out[q] = oddness(outside(b.X[q], ranges(t.of(t.model == k))), tied(t))
    return out


def cross_odd(b: Table, t: Table) -> np.ndarray:
    """The same for the runs that the forest learns from: each against the unaltered runs of other dams, as it will be with a dam that nobody has seen."""
    out = None
    for some, others in folds(t, 5):
        q = np.isin(b.dam, list(set(t.dam[others])))
        part = odd_against(b.of(q), t.of(some))
        out = np.zeros((len(b.X), part.shape[1]), "float32") if out is None else out
        out[q] = part
    return out


def read(b: Table, t: Table) -> np.ndarray:
    """What the forest that learned from t reads of the runs of b."""
    return np.c_[b.X, odd_against(b, t)] if READS_ODD[t.kind] else b.X


def learn(t: Table, seed: int = 1):
    """(the forest that tells sound from wrong, the forest that names the mistake, its classes)"""
    first, b, weight = whether(t, seed)
    wrong = b.fault != ""
    bad = b.of(wrong)
    classes = sorted(set(bad.page))
    y = np.searchsorted(classes, bad.page)
    n = np.bincount(y, minlength=len(classes))
    second = grow(bad.X, y, weight[wrong] * (n.mean() / n[y]) ** 0.5, FORESTS[t.kind], seed, "rounds_which", objective="multiclass", num_class=len(classes), num_leaves=7)
    return first, second, classes


def folds(t: Table, times: int = FOLDS):
    """(training rows, test rows) so many times: all runs of a dam stand on one side."""
    dams = np.array(sorted(set(t.dam)))
    part = {d: i % times for i, d in enumerate(np.random.default_rng(7).permutation(dams))}
    of = np.array([part[d] for d in t.dam])
    for i in range(times):
        yield of != i, of == i


@dataclass
class Verdicts:
    """What the models say about dams they have not seen."""
    score: np.ndarray  # of being wrong
    chance: np.ndarray  # of each page
    odd: np.ndarray  # how far the strangest sign lies outside of all unaltered runs: of those tied to the project, and of the others

    def of(self, rows: np.ndarray) -> "Verdicts":
        return Verdicts(self.score[rows], self.chance[rows], self.odd[rows])


def judged(t: Table) -> tuple[Verdicts, Verdicts, list[str]]:
    """(with all that is known about the place, knowing nothing about it, the pages)"""
    classes = sorted(set(t.page) - {""})
    out = [Verdicts(np.full(len(t.X), np.nan), np.zeros((len(t.X), len(classes)), "float32"), np.zeros((len(t.X), 2))) for _ in range(2)]
    for train, test in folds(t):
        a, b, c = learn(t.of(train))
        for v, X in zip(out, (t.X, t.blind)):
            v.score[test] = a.predict(read(replace(t, X=X).of(test), t.of(train)), raw_score=True)
            v.chance[np.ix_(test, [classes.index(x) for x in c])] = b.predict(X[test])
            for k in KINDS[t.kind]:
                v.odd[test & (t.model == k)] = strange(X[test & (t.model == k)], ranges(t.of(train & (t.model == k))), tied(t))
    return out[0], out[1], classes


def usual(t: Table) -> np.ndarray:
    """(lowest, highest, middle, width) of each sign over the unaltered runs. The width is that of the middle 95 in 100."""
    S = t.X[t.fault == ""]
    q = np.nanpercentile(S, (2.5, 50, 97.5), axis=0)
    width = np.maximum(q[2] - q[0], 0.05 + 0.02 * np.maximum(np.abs(q[0]), np.abs(q[2])))
    return np.array([np.nanmin(S, axis=0), np.nanmax(S, axis=0), q[1], width], "float32")


def ranges(t: Table) -> np.ndarray:
    """The same, with the width of a sign made larger by how far an unaltered run of some dam lies outside of all the other dams' runs. A sign that differs that much from dam to dam says little
    when it stands outside; without this, a few such signs set the limit for all (in the first trial it then found 28% of the 1D mistakes by itself, with this 61%)."""
    low, high, middle, width = usual(t)
    far = np.zeros(len(width), "float32")
    for some, others in folds(t, 8):
        X = t.X[others & (t.fault == "")]
        if len(X):
            far = np.maximum(far, outside(X, usual(t.of(some))).max(axis=0))
    return np.array([low, high, middle, width * (1 + 2 * far)], "float32")


def outside(X: np.ndarray, of: np.ndarray) -> np.ndarray:
    """How far each sign of each run lies outside of the range of the unaltered runs, in widths."""
    low, high, _, width = of
    return np.nan_to_num(np.maximum(np.maximum(X - high, low - X) / width, 0.0))


def tied(t: Table) -> np.ndarray:
    """Which signs hold the model against the project."""
    from openeap.expert.trained import words

    return np.array([bool(words().get(n, {}).get("tied")) for n in t.names])


def strange(X: np.ndarray, of: np.ndarray, own: np.ndarray) -> np.ndarray:
    """How far the strangest sign of each run lies outside of everything seen in unaltered runs: of the signs that are tied to the project (own), and of the others. Each kind has a limit of its own. With one for
    both, the land set it: in 2D the most unusual valley among the unaltered runs lay 150 widths outside, so that a breach twice as fast as the project's, 3 widths outside, went unnoticed."""
    far = outside(X, of)
    return np.stack([np.where(q, far, 0.0).max(axis=1) for q in (own, ~own)], axis=1)


def far(odd: np.ndarray, t: Table) -> np.ndarray:
    """From how many widths on a sign counts as strange, one that is tied to the project and any other."""
    sound = odd[t.fault == ""]
    shares = STRANGE if tied(t).any() else (0.0, STRANGE[0])
    return np.array([max(float(np.quantile(sound[:, i], 1 - f)), 0.25) for i, f in enumerate(shares)])


def limits(score: np.ndarray, t: Table) -> list[float]:
    """The scores that so many of the unaltered runs exceed."""
    sound = np.sort(score[t.fault == ""])
    return [float(np.quantile(sound, 1 - f)) for f in FALSE_ALARMS]


def hint(score: np.ndarray, t: Table) -> float:
    """The score from which on it gives a hint."""
    return float(np.quantile(score[t.fault == ""], 1 - HINT))


def vague(v: Verdicts, t: Table, classes, at: float) -> float:
    """The share of the first page below which the trees can't tell which mistake it is: of the wrong runs that they ask about with a smaller one, less than one in three has that mistake."""
    q = (t.fault != "") & (v.score > at)
    share, first = v.chance[q].max(axis=1), np.array(classes)[v.chance[q].argmax(axis=1)]
    order = np.argsort(share)
    right = np.cumsum((first == t.page[q])[order]) / np.arange(1, len(order) + 1)
    few = np.flatnonzero(right < 1 / 3)
    return float(share[order[few[-1]]]) if len(few) else 0.0


def report(t: Table, v: Verdicts, classes, at: list[float], title: str = "", hints_at: float = np.inf) -> dict:
    """The table of what is found and named, and the numbers in it."""
    score, chance = v.score, v.chance
    sound, bad = t.fault == "", t.fault != ""
    order = np.argsort(-chance, axis=1)
    right = np.array([classes.index(p) if p in classes else -1 for p in t.page])
    place = np.array([int(np.flatnonzero(order[i] == right[i])[0]) if right[i] >= 0 else 99 for i in range(len(right))])
    out = {"sound": int(sound.sum()), "wrong": int(bad.sum()), "dams": len(set(t.dam)), "false_alarms": float((score[sound] > at[0]).mean()), "false_alarms_sure": float((score[sound] > at[1]).mean()),
           "found": float((score[bad] > at[0]).mean()), "found_sure": float((score[bad] > at[1]).mean()), "first": float((place[bad] == 0).mean()), "three": float((place[bad] < 3).mean()),
           "area": float((np.searchsorted(np.sort(score[sound]), score[bad]) / max(sound.sum(), 1)).mean()), "kinds": {}}
    print(f"{title}: {out['dams']} dams, {out['sound']} unaltered runs, {out['wrong']} with a mistake that changes the answer")
    print(f"  asks about {out['false_alarms']:.1%} of the unaltered runs and {out['found']:.1%} of the wrong ones; sure at {out['false_alarms_sure']:.1%} and {out['found_sure']:.1%}")
    if np.isfinite(hints_at):
        out["hinted_sound"], out["hinted"] = (float((score[q] > hints_at).mean()) for q in (sound, bad))
        print(f"  a question or at least a hint at {out['hinted_sound']:.1%} of the unaltered runs and {out['hinted']:.1%} of the wrong ones")
    print(f"  the right page comes first for {out['first']:.1%} of the wrong runs and among the first three for {out['three']:.1%}; of a wrong and an unaltered run the wrong one looks worse in {out['area']:.1%}")
    for f in sorted(set(t.fault) - {""}):
        q = t.fault == f
        out["kinds"][f] = {"runs": int(q.sum()), "found": float((score[q] > at[0]).mean()), "first": float((place[q] == 0).mean()), "three": float((place[q] < 3).mean())}
        k = out["kinds"][f]
        miss = [classes[order[i, 0]] for i in np.flatnonzero(q & (place > 0))]
        print(f"    {f:18s} {k['runs']:5d}  found {k['found']:6.1%}  first {k['first']:6.1%}  three {k['three']:6.1%}   " + ", ".join(f"{m} {miss.count(m)}" for m in sorted(set(miss), key=lambda m: -miss.count(m))[:3]))
    return out


# ------------------------------------------------------------------ into plain arrays


def arrays(forest, prefix: str) -> dict[str, np.ndarray]:
    """A LightGBM forest as arrays that numpy can walk through: for every node the sign, the limit, where the two ways lead (a leaf is -1 minus its number) and the mean score."""
    d = forest.dump_model()
    feature, limit, left, right, blank, mean, leaf, root, first_leaf = [], [], [], [], [], [], [], [], []

    def walk(n) -> int:
        if "leaf_value" in n and "split_feature" not in n:
            leaf.append(n["leaf_value"])
            return -len(leaf)
        assert n["decision_type"] == "<=", n["decision_type"]
        i = len(feature)
        feature.append(n["split_feature"])
        limit.append(n["threshold"])
        blank.append({"None": 0, "Zero": 1, "NaN": 2}[n["missing_type"]] * 2 + bool(n["default_left"]))
        mean.append(n["internal_value"])
        left.append(0), right.append(0)
        left[i] = walk(n["left_child"])
        right[i] = walk(n["right_child"])
        return i

    for tree in d["tree_info"]:
        first_leaf.append(len(leaf))
        root.append(walk(tree["tree_structure"]))
    out = {"feature": np.array(feature, "int16"), "limit": np.array(limit, "float64"), "left": np.array(left, "int32"), "right": np.array(right, "int32"), "blank": np.array(blank, "int8"),
           "mean": np.array(mean, "float32"), "leaf": np.array(leaf, "float32"), "root": np.array(root, "int32")}
    return {f"{prefix}_{k}": v for k, v in out.items()}


def odds(score: np.ndarray, t: Table) -> tuple[np.ndarray, np.ndarray]:
    """(steps of the score, how often a score between two of them meant a mistake, for equal numbers of sound and wrong runs)"""
    edges = np.quantile(score, np.linspace(0, 1, 41))
    s, w = score[t.fault == ""], score[t.fault != ""]
    share = np.array([(np.mean((w >= lo) & (w <= hi)) + 1e-4) / (np.mean((w >= lo) & (w <= hi)) + np.mean((s >= lo) & (s <= hi)) + 2e-4) for lo, hi in zip(edges[:-1], edges[1:])])
    return edges[1:-1].astype("float32"), np.maximum.accumulate(share).astype("float32")


def fit(kind: str) -> None:
    from openeap.expert import trained

    t = load(kind)
    aside = held_out(set(t.dam))
    t = t.of(~np.isin(t.dam, list(aside)))
    known, blind, classes = judged(t)
    a, b, pages = learn(t)
    from openeap.expert.finding import problems

    if lost := [p for p in pages if p not in problems()]:
        raise SystemExit(f"The troubleshooter has no page for {', '.join(lost)}")
    bad = t.fault != ""
    about = {"kind": kind, "made": time.strftime("%Y-%m-%d"), "sound": int((~bad).sum()), "wrong": int(bad.sum()), "dams": len(set(t.dam)), "set_aside": sorted(aside)}
    data = {**arrays(a, "whether"), **arrays(b, "which"), "names": np.array(t.names), "pages": np.array(pages), "tied": tied(t)}
    for k in KINDS[kind]:  # 1D and 2D learned together, but each is held against its own unaltered runs
        q = t.model == k
        u, v, w, own = t.of(q), known.of(q), blind.of(q), "" if kind == "hms" else f"_{k}"
        at, blind_at, outer = limits(v.score, u), limits(w.score, u), far(v.odd, u)
        for name, q in (("sound", u.fault == ""), ("wrong", u.fault != "")):
            print(f"{k}: a sign unlike every unaltered run at {(v.odd[q] > outer).any(axis=1).mean():.1%} of the {name} runs")
        near, blind_near = hint(v.score, u), hint(w.score, u)
        told, told_blind = report(u, v, classes, at, k, near), report(u, w, classes, blind_at, f"{k}, knowing nothing about the place", blind_near)
        dim = vague(v, u, classes, at[0])
        print(f"  under a share of {dim:.2f} the first page is right at less than one in three: {((v.score > at[0]) & (v.chance.max(axis=1) < dim) & (u.fault != '')).sum()} wrong runs, "
              f"{((v.score > at[0]) & (v.chance.max(axis=1) < dim) & (u.fault == '')).sum()} unaltered ones")
        said = {"vague": dim, "limits": at, "blind_limits": blind_at, "hint_limit": near, "blind_hint_limit": blind_near, "strange_limit": outer.tolist(), "reads_odd": READS_ODD[kind], "scores": told, "blind_scores": told_blind}
        about.update(said if kind == "hms" else {"of": {**about.get("of", {}), k: said}})
        data[f"steps{own}"], data[f"chance{own}"] = odds(v.score, u)
        known_blind = np.isfinite(u.blind).mean(axis=0)
        data[f"usual{own}"], data[f"place{own}"], data[f"always{own}"] = ranges(u), (np.isfinite(u.X).mean(axis=0) > 0) & (known_blind < 0.01), known_blind > ALWAYS
    to = OUT / f"trained_{kind}.npz"
    np.savez_compressed(to, **data, about=np.array(json.dumps(about)))
    made = {k: trained.Model(to, k) for k in KINDS[kind]}
    pick = np.random.default_rng(3).choice(len(t.X), min(300, len(t.X)), replace=False)
    mine = np.array([made[t.model[i]].score(t.X[i]) for i in pick])
    which = np.array([made[t.model[i]].which(t.X[i]) for i in pick])
    print(f"{to.name}: {to.stat().st_size / 1e6:.2f} MB; differs from LightGBM by at most {np.abs(mine - a.predict(read(t.of(pick), t), raw_score=True)).max():.1e} and {np.abs(which - b.predict(t.X[pick])).max():.1e}")


def test(kind: str) -> None:
    from openeap.expert import trained

    every = load(kind)
    for k in KINDS[kind]:
        m = trained.Model(OUT / f"trained_{kind}.npz", k)
        t = every.of(np.isin(every.dam, m.about["set_aside"]) & (every.model == k))
        for title, Y, at, near in ((k, t.X, m.about["limits"], m.hints_at), (f"{k}, knowing nothing about the place", t.blind, m.about["blind_limits"], m.blind_hints_at)):
            X = np.full((len(Y), len(m.names)), np.nan, "float32")
            for j, n in enumerate(m.names):
                if n in t.names:
                    X[:, j] = Y[:, t.names.index(n)]
            v = Verdicts(np.array([m.score(x) for x in X]), np.array([m.which(x) for x in X]), np.array([(m.strange(x) / m.strange_at).max() for x in X]))
            report(t, v, m.pages, at, title, near)
            if t.fema.any():
                report(t.of(t.fema), v.of(t.fema), m.pages, at, f"{title}, on rivers that FEMA's levels confirm", near)
            print(f"  a sign unlike every unaltered run in the training: {(v.odd[t.fault == ''] > 1).mean():.1%} of the unaltered ones, {(v.odd[t.fault != ''] > 1).mean():.1%} of the wrong ones")


def unseen(kind: str) -> None:
    """Each page's mistakes left out of the training, then shown to the model."""
    t = load(kind)
    t = t.of(~np.isin(t.dam, list(held_out(set(t.dam)))))
    parts = list(folds(t))[: 1 if kind == "hms" else None]
    n, k, false = 0, 0, []
    for page in sorted(set(t.page) - {""}):
        score, odd = np.full(len(t.X), np.nan), np.full((len(t.X), 2), np.nan)
        for train, test_ in parts:
            forest, _, _ = whether(t.of(train & (t.page != page)))
            score[test_] = forest.predict(read(t.of(test_), t.of(train & (t.page != page))), raw_score=True)
            for m in KINDS[kind]:
                odd[test_ & (t.model == m)] = strange(t.X[test_ & (t.model == m)], ranges(t.of(train & (t.model == m))), tied(t))
        trees, sign = np.zeros(len(t.X), bool), np.zeros(len(t.X), bool)
        for m in KINDS[kind]:
            q = (t.model == m) & np.isfinite(score)
            trees |= q & (score > np.quantile(score[q & (t.fault == "")], 1 - FALSE_ALARMS[0]))
            sign |= q & (odd > far(odd[q], t.of(q))).any(axis=1)
        q, hit = (t.page == page) & np.isfinite(score), trees | sign
        if q.any():
            n, k = n + int(q.sum()), k + int(hit[q].sum())
            false.append(hit[(t.fault == "") & np.isfinite(score)].mean())
            print(f"  {page:24s} {q.sum():4d} runs, noticed without ever having seen it: by the trees {trees[q].mean():4.0%}, by a sign unlike all unaltered runs {sign[q].mean():4.0%}, by either {hit[q].mean():4.0%}", flush=True)
    print(f"  all kinds together: {k} of {n} noticed ({k / n:.0%}), with {np.mean(false):.1%} of the unaltered runs asked about")


if __name__ == "__main__":
    what, kind = sys.argv[1], sys.argv[2]
    t0 = time.time()
    if what == "try":
        t = load(kind)
        t = t.of(~np.isin(t.dam, list(held_out(set(t.dam)))))
        known, blind, names = judged(t)
        for k in KINDS[kind]:
            q = t.model == k
            u, v, w = t.of(q), known.of(q), blind.of(q)
            report(u, v, names, limits(v.score, u), k, hint(v.score, u))
            report(u, w, names, limits(w.score, u), f"{k}, knowing nothing about the place", hint(w.score, u))
            if u.fema.any():
                report(u.of(u.fema), v.of(u.fema), names, limits(v.score, u), f"{k}, on rivers that FEMA's levels confirm", hint(v.score, u))
            worst = [i for i in np.argsort(-v.score) if not u.fault[i]][:8]
            print("  the unaltered runs that look worst: " + ", ".join(f"{u.dam[i]} {u.case[i]} {v.score[i]:.1f} ({names[int(np.argmax(v.chance[i]))]})" for i in worst))
    else:
        {"fit": fit, "test": test, "unseen": unseen}[what](kind)
    print(f"{time.time() - t0:.0f} s")
