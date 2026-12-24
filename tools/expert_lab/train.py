"""Train the checks that learn: models with one mistake in them against their sound twins, told apart by the signs of the finished run.

    python train.py try <hms|2d|1d>       cross-validation by dam: every dam is judged by models that have never seen it
    python train.py unseen <hms|2d|1d>    the same with one kind of mistake left out of the training: is it noticed all the same?
    python train.py fit <hms|2d|1d>       the model that ships with OpenEAP, on all training dams   -> src/openeap/expert/data/trained_<kind>.npz
    python train.py test <hms|2d|1d>      that model on the dams set aside before the first training

The tables come from storms.py (HEC-HMS) and table.py (HEC-RAS). Two small forests of decision trees (LightGBM) are trained: one says whether a run looks like a sound
one, the other which mistake it looks like. openeap.expert.trained reads them with numpy alone. A mistake that changes the answer by less than a few percent is not one that has to be
found, so those runs are left out.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LAB = Path(os.environ.get("OPENEAP_LAB", "/home/user/lab"))
OUT = HERE.parent.parent / "src/openeap/expert/data"
sys.path[:0] = [str(HERE)]
warnings.filterwarnings("ignore")
THREADS = int(os.environ.get("THREADS", "2"))
FOLDS = int(os.environ.get("FOLDS", "5"))
FALSE_ALARMS = (0.02, 0.005)  # shares of sound runs that the two limits let through: from the first on it asks, from the second on it is sure
ROUNDS = 180
STRANGE = 0.01  # the share of sound runs that may look unlike all the others

# HEC-HMS: the mistake that was planted -> the page about it. For HEC-RAS both have one name, except these.
HMS = {"rain_small": "hms_storm_depth", "rain_units": "hms_storm_depth", "rain_flat": "hms_storm_flat", "rain_cut": "hms_storm_cut", "loss_low": "hms_losses_low", "loss_none": "hms_losses_low",
       "impervious": "hms_losses_low", "loss_high": "hms_losses_high", "abstraction": "hms_losses_high", "lag_minutes": "hms_lag_odd", "lag_short": "hms_lag_odd", "lag_long": "hms_lag_odd",
       "no_transform": "hms_no_transform", "prf_odd": "hms_prf_odd", "area_units": "hms_area_odd", "area_low": "hms_area_odd", "area_high": "hms_area_odd", "base_flow": "hms_base_flow",
       "ratio_off": "hms_ratio_off", "step_long": "hms_step_rough", "run_short": "hms_run_short", "pool_low": "hms_start_low", "pool_high": "hms_start_high", "storage_units": "hms_storage_units",
       "storage_datum": "hms_storage_datum", "outflow_units": "hms_outflow_off", "spillway_size": "hms_outflow_off", "spillway_missing": "hms_spillway_missing", "spillway_low": "hms_spillway_level",
       "crest_off": "hms_top_level"}
RAS = {"storm_other": "inflow_other", "spillway_low": "spillway_missing", "tables_low": "sections_narrow", "no_warmup": "start_jump", "double_soon": "breach_uneven",
       "road_table_low": "road_table_short"}
# signs with a unit, which only say how large the dam and its watershed are
SIZES = {"start_in_cfs", "start_out_cfs", "rain_in", "runoff_in", "peak_cfs", "area_sqmi", "lag_hr", "rise_ft", "start_below_normal_ft", "pool_to_top_of_table", "storm.runoff_in", "storm.peak_per_sqmi", "cells.count", "valley.miles",
         "run.hours", "storage.acres", "output.seconds"}
# what is known about the place from elsewhere, in groups that go missing together
PLACE = {"hms": [("area_vs_map",), ("area_vs_record",), ("lag_vs_known",), ("base_vs_mean",), ("rain_vs_100yr",), ("rain_vs_need", "ratio_vs_need"), ("cn_vs_known", "rate_vs_soil", "runoff_vs_known", "loss_vs_known"),
                 ("land_slope",), ("storage_at_pool", "level_at_pool", "acres_at_pool"), ("storage_at_crest", "level_at_crest"), ("capacity_vs_record",),
                 ("outflow_begins", "outflow_halfway", "outflow_at_crest", "outflow_over_crest", "top_in_table"), ("start_share", "start_vs_pool"),
                 ("pool_over_crest", "rise_vs_height", "table_bottom", "table_top")]}
LAB_LIMITS = {"cells_coarse", "run_short", "output_coarse"}  # where the lab saves time and a sound run is not quite sound: larger cells than OpenEAP suggests, a shorter run
DITHER = {"water_lost": 0.002, "still_rising": 0.002}  # exactly nothing in the fast copy of HEC-HMS, nearly nothing in HEC-HMS


@dataclass
class Table:
    kind: str
    names: list[str]
    X: np.ndarray
    dam: np.ndarray
    fault: np.ndarray  # "" for a sound run
    page: np.ndarray  # the problem that names it
    effect: np.ndarray
    blind: np.ndarray  # X for one who knows nothing about the place, as with a model from elsewhere

    def of(self, rows: np.ndarray) -> "Table":
        return Table(self.kind, self.names, self.X[rows], self.dam[rows], self.fault[rows], self.page[rows], self.effect[rows], self.blind[rows])


def held_out(dams) -> set[str]:
    """The dams set aside for the last test: one in five by a rule that was fixed before the first training, but none that the checks were developed on."""
    from storms import seed

    used = {"SC01151", "IN00369", "OK00256", "PA00662", "AR00895", "PA00331", "IA02017", "OH00722", "TN09905"}
    used |= {x for x in (Path(__file__).parent / "second_draw.txt").read_text().splitlines() if not x.startswith("#")}
    return {d for d in dams if seed("held out", d) % 5 == 0 and d not in used}


def load(kind: str) -> Table:
    z = np.load(LAB / ("storms.npz" if kind == "hms" else "table.npz"), allow_pickle=False)
    R, names, X = json.loads(str(z["rows"])), [str(n) for n in z["names"]], z["X"].astype("float32")
    small = 0.08 if kind == "hms" else 0.05
    keep = np.array([(kind == "hms" or r["kind"] == kind and r.get("ok")) and (not r["fault"] or (r["effect"] is not None and r["effect"] >= small)) for r in R])
    if kind != "hms":  # not taught as sound, and not counted as such
        found = [{x["id"] for x in r["found"] if x["severity"] != "note"} for r in R]
        lab = np.array([k and not r["fault"] and bool(f & LAB_LIMITS) for r, k, f in zip(R, keep, found)])
        own = np.array([k and not r["fault"] and (r.get("varied") or {}).get("submergence") == 1.0 and "flow_flips" in f for r, k, f in zip(R, keep, found)]) & ~lab
        keep &= ~lab & ~own
        print(f"{lab.sum()} runs without a planted mistake are left out: the lab saved time on them, and the checks say so rightly. {own.sum()} more, because HEC-RAS's own weir exponent of 1 made its flow at the dam wrong")
    cols = [i for i, n in enumerate(names) if n not in SIZES and np.isfinite(X[keep][:, i]).mean() > 0.02]
    R = [r for r, k in zip(R, keep) if k]
    names_of = HMS if kind == "hms" else RAS
    page = np.array([names_of.get(r["fault"], r["fault"]) for r in R])
    names, X = [names[i] for i in cols], X[keep][:, cols]
    if kind == "hms":
        gone = {n for g in PLACE["hms"] for n in g}
        B = np.where([n in gone for n in names], np.nan, X).astype("float32")
    else:
        B = z["blind"].astype("float32")[keep][:, cols]
    return Table(kind, names, X, np.array([r["dam"] for r in R]), np.array([r["fault"] for r in R]), page, np.array([r["effect"] or 0.0 for r in R]), B)


def blurred(t: Table, rng) -> tuple[Table, np.ndarray]:
    """(the table with a second copy of every row in which some of what is known about the place is missing, and a third that knows nothing about it; the weights of the rows)"""
    X = t.X.copy()
    for group in PLACE.get(t.kind) or sorted({(n,) for i, n in enumerate(t.names) if not np.array_equal(t.X[:, i], t.blind[:, i], equal_nan=True)}):
        out = rng.random(len(X)) < 0.3
        for c in (t.names.index(n) for n in group if n in t.names):
            X[out, c] = np.nan
    all_ = Table(t.kind, t.names, np.concatenate([t.X, X, t.blind]), *(np.concatenate([a, a, a]) for a in (t.dam, t.fault, t.page, t.effect)), np.concatenate([t.blind] * 3))
    for n, s in DITHER.items():
        if n in all_.names:
            all_.X[:, all_.names.index(n)] += rng.normal(0, s, len(all_.X)).astype("float32")
    return all_, np.repeat([1.0, 1.0, 0.5], len(t.X))


def learn(t: Table, seed: int = 1):
    """(the forest that tells sound from wrong, the forest that names the mistake, its classes)"""
    import lightgbm as lgb

    rng = np.random.default_rng(seed)
    b, weight = blurred(t, rng)
    common = dict(num_threads=THREADS, verbosity=-1, learning_rate=0.1, min_data_in_leaf=12, feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0, max_bin=127, seed=seed)
    wrong = (b.fault != "").astype(int)
    w = weight * np.where(wrong == 1, 1.0, wrong.sum() / max((wrong == 0).sum(), 1))
    first = lgb.train({**common, "objective": "binary", "num_leaves": 12}, lgb.Dataset(b.X, wrong, weight=w), ROUNDS)
    bad = b.of(wrong == 1)
    classes = sorted(set(bad.page))
    y = np.searchsorted(classes, bad.page)
    n = np.bincount(y, minlength=len(classes))
    second = lgb.train({**common, "objective": "multiclass", "num_class": len(classes), "num_leaves": 7}, lgb.Dataset(bad.X, y, weight=weight[wrong == 1] * (n.mean() / n[y]) ** 0.5), 60)
    return first, second, classes


def folds(t: Table):
    """(training rows, test rows) five times: all runs of a dam stand on one side."""
    dams = np.array(sorted(set(t.dam)))
    part = {d: i % FOLDS for i, d in enumerate(np.random.default_rng(7).permutation(dams))}
    of = np.array([part[d] for d in t.dam])
    for i in range(FOLDS):
        yield of != i, of == i


@dataclass
class Verdicts:
    """What the models say about dams they have not seen."""
    score: np.ndarray  # of being wrong
    chance: np.ndarray  # of each page
    odd: np.ndarray  # how far the strangest sign lies outside of all sound runs


def judged(t: Table) -> tuple[Verdicts, Verdicts, list[str]]:
    """(with all that is known about the place, knowing nothing about it, the pages)"""
    classes = sorted(set(t.page) - {""})
    out = [Verdicts(np.full(len(t.X), np.nan), np.zeros((len(t.X), len(classes)), "float32"), np.zeros(len(t.X))) for _ in range(2)]
    for train, test in folds(t):
        a, b, c = learn(t.of(train))
        usual = ranges(t.of(train))
        for v, X in zip(out, (t.X, t.blind)):
            v.score[test] = a.predict(X[test], raw_score=True)
            v.chance[np.ix_(test, [classes.index(x) for x in c])] = b.predict(X[test])
            v.odd[test] = strange(X[test], usual)
    return out[0], out[1], classes


def ranges(t: Table) -> np.ndarray:
    """(lowest, highest, middle, width) of each sign over the sound runs. The width is that of the middle 95 in 100."""
    S = t.X[t.fault == ""]
    q = np.nanpercentile(S, (2.5, 50, 97.5), axis=0)
    width = np.maximum(q[2] - q[0], 0.05 + 0.02 * np.maximum(np.abs(q[0]), np.abs(q[2])))
    return np.array([np.nanmin(S, axis=0), np.nanmax(S, axis=0), q[1], width], "float32")


def strange(X: np.ndarray, usual: np.ndarray) -> np.ndarray:
    """How far the strangest sign of each run lies outside of everything seen in sound runs, in widths."""
    low, high, _, width = usual
    return np.nan_to_num(np.maximum(np.maximum(X - high, low - X) / width, 0.0)).max(axis=1)


def limits(score: np.ndarray, t: Table) -> list[float]:
    """The scores that so many of the sound runs exceed."""
    sound = np.sort(score[t.fault == ""])
    return [float(np.quantile(sound, 1 - f)) for f in FALSE_ALARMS]


def report(t: Table, v: Verdicts, classes, at: list[float], title: str = "") -> dict:
    """The table of what is found and named, and the numbers in it."""
    score, chance = v.score, v.chance
    sound, bad = t.fault == "", t.fault != ""
    order = np.argsort(-chance, axis=1)
    right = np.array([classes.index(p) if p in classes else -1 for p in t.page])
    place = np.array([int(np.flatnonzero(order[i] == right[i])[0]) if right[i] >= 0 else 99 for i in range(len(right))])
    out = {"sound": int(sound.sum()), "wrong": int(bad.sum()), "dams": len(set(t.dam)), "false_alarms": float((score[sound] > at[0]).mean()), "false_alarms_sure": float((score[sound] > at[1]).mean()),
           "found": float((score[bad] > at[0]).mean()), "found_sure": float((score[bad] > at[1]).mean()), "first": float((place[bad] == 0).mean()), "three": float((place[bad] < 3).mean()), "kinds": {}}
    print(f"{t.kind}{title}: {out['dams']} dams, {out['sound']} sound runs, {out['wrong']} with a mistake that changes the answer")
    print(f"  asks about {out['false_alarms']:.1%} of the sound runs and {out['found']:.1%} of the wrong ones; sure at {out['false_alarms_sure']:.1%} and {out['found_sure']:.1%}")
    print(f"  the right page comes first for {out['first']:.1%} of the wrong runs and among the first three for {out['three']:.1%}")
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


def fit(kind: str) -> None:
    from openeap.expert import trained

    t = load(kind)
    aside = held_out(set(t.dam))
    t = t.of(~np.isin(t.dam, list(aside)))
    known, blind, classes = judged(t)
    at, blind_at, far = limits(known.score, t), limits(blind.score, t), float(np.quantile(known.odd[t.fault == ""], 1 - STRANGE))
    told, told_blind = report(t, known, classes, at), report(t, blind, classes, blind_at, ", knowing nothing about the place")
    a, b, classes = learn(t)
    # how often a score like this meant a mistake, for equal numbers of sound and wrong runs
    score = known.score
    edges = np.quantile(score, np.linspace(0, 1, 41))
    s, w = score[t.fault == ""], score[t.fault != ""]
    share = np.array([(np.mean((w >= lo) & (w <= hi)) + 1e-4) / (np.mean((w >= lo) & (w <= hi)) + np.mean((s >= lo) & (s <= hi)) + 2e-4) for lo, hi in zip(edges[:-1], edges[1:])])
    share = np.maximum.accumulate(share)
    about = {"kind": kind, "made": time.strftime("%Y-%m-%d"), "sound": told["sound"], "wrong": told["wrong"], "dams": told["dams"], "limits": at, "blind_limits": blind_at, "strange_limit": far, "scores": told, "blind_scores": told_blind, "set_aside": sorted(aside)}
    place = np.array([np.isfinite(t.X[:, i]).mean() > 0 and np.isfinite(t.blind[:, i]).mean() < 0.01 for i in range(len(t.names))])
    data = {**arrays(a, "whether"), **arrays(b, "which"), "names": np.array(t.names), "place": place, "pages": np.array(classes), "usual": ranges(t), "steps": edges[1:-1].astype("float32"), "chance": share.astype("float32"),
            "about": np.array(json.dumps(about))}
    to = OUT / f"trained_{kind}.npz"
    np.savez_compressed(to, **data)
    m = trained.Model(to)
    pick = np.random.default_rng(3).choice(len(t.X), 300, replace=False)
    mine = np.array([m.score(t.X[i]) for i in pick])
    which = np.array([m.which(t.X[i]) for i in pick])
    print(f"{to.name}: {to.stat().st_size / 1e6:.2f} MB; differs from LightGBM by at most {np.abs(mine - a.predict(t.X[pick], raw_score=True)).max():.1e} and {np.abs(which - b.predict(t.X[pick])).max():.1e}")


def test(kind: str) -> None:
    from openeap.expert import trained

    t, m = load(kind), trained.Model(OUT / f"trained_{kind}.npz")
    t = t.of(np.isin(t.dam, m.about["set_aside"]))
    for title, Y, at in (("", t.X, m.about["limits"]), (", knowing nothing about the place", t.blind, m.about["blind_limits"])):
        X = np.full((len(Y), len(m.names)), np.nan, "float32")
        for j, n in enumerate(m.names):
            if n in t.names:
                X[:, j] = Y[:, t.names.index(n)]
        v = Verdicts(np.array([m.score(x) for x in X]), np.array([m.which(x) for x in X]), np.array([m.strange(x).max() for x in X]))
        report(t, v, m.pages, at, title)
        print(f"  a sign unlike every sound run in the training: {(v.odd[t.fault == ''] > m.strange_at).mean():.1%} of the sound ones, {(v.odd[t.fault != ''] > m.strange_at).mean():.1%} of the wrong ones")


def unseen(kind: str) -> None:
    """Each page's mistakes left out of the training, then shown to the model."""
    t = load(kind)
    t = t.of(~np.isin(t.dam, list(held_out(set(t.dam)))))
    import lightgbm as lgb

    train, test_ = next(iter(folds(t)))
    n = k = 0
    for page in sorted(set(t.page) - {""}):
        a = t.of(train & (t.page != page))
        b, weight = blurred(a, np.random.default_rng(1))
        wrong = (b.fault != "").astype(int)
        w = weight * np.where(wrong == 1, 1.0, wrong.sum() / (wrong == 0).sum())
        m = lgb.train(dict(num_threads=THREADS, verbosity=-1, learning_rate=0.1, min_data_in_leaf=12, feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0, max_bin=127, objective="binary", num_leaves=12),
                      lgb.Dataset(b.X, wrong, weight=w), 100)
        s = m.predict(t.X[test_], raw_score=True)
        o = t.of(test_)
        lim = np.quantile(s[o.fault == ""], 1 - FALSE_ALARMS[0])
        q = o.page == page
        odd = strange(o.X, ranges(a))
        far = np.quantile(odd[o.fault == ""], 1 - STRANGE)
        hit = (s > lim) | (odd > far)
        n, k = n + int(q.sum()), k + int(hit[q].sum())
        print(f"  {page:24s} {q.sum():4d} runs, noticed without ever having seen it: by the trees {(s[q] > lim).mean():4.0%}, by a sign unlike all sound runs {(odd[q] > far).mean():4.0%}, by either {hit[q].mean():4.0%}")
    print(f"  all kinds together: {k} of {n} noticed ({k / n:.0%}), with {hit[o.fault == ''].mean():.1%} of the sound runs asked about")


if __name__ == "__main__":
    what, kind = sys.argv[1], sys.argv[2]
    t0 = time.time()
    if what == "try":
        t = load(kind)
        t = t.of(~np.isin(t.dam, list(held_out(set(t.dam)))))
        known, blind, names = judged(t)
        report(t, known, names, limits(known.score, t))
        report(t, blind, names, limits(blind.score, t), ", knowing nothing about the place")
    else:
        {"fit": fit, "test": test, "unseen": unseen}[what](kind)
    print(f"{time.time() - t0:.0f} s")
