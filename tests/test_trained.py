"""The trained part: the arithmetic of its trees, what it says beside the checks, and that it knows a storm model it has never seen."""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import test_storm as S

from openeap.expert import doctor, storm, trained
from openeap.expert.finding import Finding, problems
from openeap.gates import GateReport

CASES = next(m for m in S.test_a_storm_model_with_one_mistake_in_it.pytestmark if m.name == "parametrize").args[1]


def signs(change=None, known=S.KNOWN):
    p = copy.deepcopy(S.plan())
    if change:
        change(p, p["subbasins"][0], p["reservoir"])
    return storm.signs(p, *S.results(p), S.POOL, known)


def test_a_tree_of_two_steps():
    z = {"feature": [0, 1], "limit": [0.5, 2.0], "left": [-1, -2], "right": [1, -3], "blank": [4, 5], "mean": [0.0, 1.0], "leaf": [-1.0, 0.5, 3.0], "root": [0]}
    f = trained.Forest({f"a_{k}": np.array(v) for k, v in z.items()}, "a")
    got = lambda *x: float(f(np.array(x))[0])  # noqa: E731
    assert (got(0.4, 9), got(0.6, 1.0), got(0.6, 2.1)) == (-1.0, 0.5, 3.0)
    assert got(np.nan, 9.0) == 3.0  # a missing value goes right at the first step and left at the second
    assert got(0.6, np.nan) == 0.5
    push = f.push(np.array([0.6, 2.1]), 2)
    assert push.tolist() == [1.0, 2.0]  # from 0 to 1 by the first sign, from 1 to 3 by the second


def test_a_sound_storm_model_passes_with_and_without_knowing_the_place():
    for known in (S.KNOWN, None):
        assert trained.join("hms", signs(known=known), []) == []


@pytest.mark.parametrize("change,id,says", CASES)
def test_it_knows_the_mistakes_at_a_dam_it_has_never_seen(change, id, says):
    f, = trained.join("hms", signs(change), [])
    m = trained.model("hms")
    top = [m.pages[i] for i in np.argsort(-m.which(m.vector(signs(change))))[:3]]
    assert f.source == "model" and f.severity == "check" and {"hms_storage_off": "hms_storage_units"}.get(id, id) in top
    assert f.evidence and "In runs without a planted mistake:" in f.evidence[0]


def test_a_number_unlike_every_sound_run_is_asked_about_even_if_nobody_planted_such_a_mistake():
    f, = trained.join("hms", {**signs(), "water_lost": 0.4}, [])
    assert f.id == "hms_unusual" and "neither runs out nor stays in the reservoir: 40%" in f.evidence[0]
    rep = GateReport("hydrology")
    doctor._lines(rep, [f])
    assert "neither runs out nor stays in the reservoir: 40%. In runs without a planted mistake:" in rep.checks[0].message  # nobody can look into a number that the gate doesn't name


def test_it_backs_the_checks_and_does_not_ask_twice():
    o = signs(S.basin(prf=100.0))
    found = storm.examine(o, True, S.KNOWN)
    out = trained.join("hms", o, list(found))
    assert [f.id for f in out] == [f.id for f in found] and any("sees it too" in e for f in out for e in f.evidence)


def test_it_says_when_it_thinks_of_something_else():
    o = signs(S.basin(prf=100.0))
    other = Finding("hms_base_flow", "check", "made up")
    out = trained.join("hms", o, [other])
    assert out == [other] and problems()["hms_prf_odd"].title in other.evidence[-1]


def test_a_question_about_a_choice_does_not_keep_it_silent():
    choice = Finding("flood_stopped", "check", "A closed road holds the flood back.")
    first, second = trained.join("hms", signs(S.basin(prf=100.0)), [choice])
    assert first is choice and second.source == "model" and not choice.evidence


def test_a_run_of_which_too_little_is_known_is_left_alone():
    assert trained.join("hms", {"runoff_share": 5.0}, []) == []


def test_a_run_that_stopped_before_it_wrote_any_water_is_left_to_the_checks():
    found = [Finding("step_long", "check", "The step is too long.")]
    assert trained.model("") is None and trained.join("", {"breach.hole": 1.0}, found, "sdf") == found
    assert all(trained.model(k) for k in trained.KINDS)


def test_a_model_of_another_kind_is_left_to_the_checks(monkeypatch):
    """A river with gates and levees has none of the signs of a dam: the trained part, which learned from dams that break, saw a mistake in 32 of HEC's own 59 examples."""
    m, o = copy.copy(trained.model("hms")), signs(S.basin(prf=100.0))
    m.always = np.isfinite(m.vector(o))
    monkeypatch.setattr(trained, "model", lambda kind: m)
    assert [f.source for f in trained.join("hms", o, [])] == ["model"]
    some = [n for n, always in zip(m.names, m.always) if always][:: 10]
    assert trained.join("hms", {k: v for k, v in o.items() if k not in some}, []) == []


def little(folder, asks=1, at=0.5, **limits):
    """A trained part of two trees. The first asks for the number `asks`: 1 is is_2d, so that a run scores 2 in 2D and -1 in 1D. limits: for both kinds instead of their own."""
    def tree(prefix, **z):
        return {f"{prefix}_{k}": np.array(z.get(k, []), float if k in ("limit", "mean", "leaf") else int) for k in ("feature", "limit", "left", "right", "blank", "mean", "leaf", "root")}

    of = {k: {"limits": [a, a + 1.0], "blind_limits": [a + 0.5, a + 1.5], "strange_limit": 0.5, "scores": {"sound": n}, **limits} for k, a, n in (("1d", -2.0, 7), ("2d", 1.0, 5))}
    usual = {f"usual_{k}": np.array([[a, c], [a + 1.0, c], [a + 0.5, c], [1.0, 0.05]]) for k, a, c in (("1d", 1.0, 0.0), ("2d", 3.0, 1.0))}  # lowest, highest, middle, width of "volume_error" and "is_2d"
    each = {f"{n}_{k}": v for k in ("1d", "2d") for n, v in (("steps", np.array([0.0])), ("chance", np.array([0.2, 0.9])), ("place", np.array([True, False])))}
    np.savez(folder / "trained.npz", names=np.array(["volume_error", "is_2d"]), pages=np.array(["n_low", "n_high"]), about=np.array(json.dumps({"sound": 12, "wrong": 9, "dams": 3, "of": of})),
             **tree("whether", feature=[asks], limit=[at], left=[-1], right=[-2], blank=[4], mean=[0.0], leaf=[-1.0, 2.0], root=[0]), **tree("which", leaf=[0.0, 1.0], root=[-1, -2]), **usual, **each, tied=np.array([True, False]))
    return [trained.Model(folder / "trained.npz", k) for k in ("1d", "2d")]


def test_1d_and_2d_runs_share_the_trees_but_each_kind_has_its_own_limits(tmp_path):
    one, two = little(tmp_path)  # the pair of models: 1D, 2D
    x, y = one.vector({"volume_error": 3.5}), two.vector({"volume_error": 3.5})
    assert (one.score(x), two.score(y)) == (-1.0, 2.0) and (one.asks_at, two.asks_at) == (-2.0, 1.0)
    assert one.strange(x).tolist() == [1.5, 0.0] and not two.strange(y).any()  # 3.5 is usual in 2D and unlike every 1D run


def test_a_number_unlike_all_sound_runs_is_named_first(tmp_path, monkeypatch):
    model = little(tmp_path)[1]
    monkeypatch.setattr(trained, "model", lambda kind: model)
    usual_, odd = (trained.join("2d", {"volume_error": v}, [])[0] for v in (3.5, 9.0))
    assert (usual_.id, odd.id) == ("n_high", "n_high")  # the trees ask at both
    assert "No single number is out of bounds" in usual_.says and "not all numbers are like those of the runs in which none was planted" in odd.says and odd.signs[0] == "volume_error"


def test_where_the_trees_cannot_tell_which_mistake_it_is_the_strange_number_is_named(tmp_path, monkeypatch):
    """At a dam in Maine they named another mistake in each of its three floods, all because of one number: the reservoir holds a quarter less than the record says."""
    share = 1 / (1 + np.exp(-1))  # of the first of the two pages
    for limit, says in ((0.9 * share, "n_high"), (1.1 * share, "ras_unusual")):
        model = little(tmp_path, vague=limit)[1]
        monkeypatch.setattr(trained, "model", lambda kind: model)
        assert [f.id for v in (3.5, 9.0) for f in trained.join("2d", {"volume_error": v}, [])] == ["n_high", says]  # nothing strange about the first
    f = trained.join("2d", {"volume_error": 9.0}, [])[0]
    assert f.signs == ["volume_error"] and problems()["n_high"].title in f.evidence[-1] and "can't tell which" in f.evidence[-1]


def test_the_trees_also_read_how_strange_a_run_is(tmp_path, monkeypatch):
    """So a mistake that nobody planted counts, too: the trees know that something held against the project lies far outside, whatever it is."""
    model = little(tmp_path, asks=2, at=0.5, reads_odd=True, strange_limit=[5.0, 50.0])[1]  # number 2 is odd.tied, the first of trained.ODD
    monkeypatch.setattr(trained, "model", lambda kind: model)
    assert trained.join("2d", {"volume_error": 3.5}, []) == []
    f = trained.join("2d", {"volume_error": 6.0}, [])[0]  # two widths outside: less than what is a question by itself
    assert (f.id, f.severity, f.signs) == ("n_high", "check", ["volume_error"]) and "No single number is out of bounds" in f.says
    np.testing.assert_allclose(trained.oddness(np.array([[3.0, 0.2, 7.0, 0.4]]), np.array([True, True, False, True])), [[np.log(4), np.log(1.4), np.log(8), 0.0, 2.0]], rtol=1e-6)


def test_a_model_that_ends_at_a_given_level_needs_no_slope_there(tmp_path, monkeypatch):
    """Every model of the training ends with normal depth: the trees took a dam on the coast of Maine, whose river ends in the sea, for a model that nothing lets the water out of."""
    model = little(tmp_path, asks=0, at=99.0)[1]  # its first sign is asked for, and where it is missing the run looks wrong
    model.names = ["outlet.slope", "is_2d"]
    monkeypatch.setattr(trained, "model", lambda kind: model)
    assert [f.signs for f in trained.join("2d", {}, [])] == [["outlet.slope"]]
    assert trained.join("2d", {"outlet.given": 1.0}, []) == []
    x = model.usual(np.array([np.nan, 1.0], "float32"), trained.AT_A_LEVEL)
    assert x.tolist() == [3.5, 1.0] and not model.strange(x).any()


def test_a_storm_that_the_reservoir_holds_back_is_no_mistake(tmp_path, monkeypatch):
    """With the dam intact only the flow that keeps the model running was left below a dam in West Virginia, and no other unaltered run looks like that."""
    m = little(tmp_path)[1]
    monkeypatch.setattr(trained, "model", lambda kind: m)
    o = {"volume_error": 9.0, "flow.least_share": 0.98}
    assert trained.join("2d", o, [], "sdf_no_breach") == [] and trained.join("2d", o, [], "sdf") and trained.join("2d", {**o, "flow.least_share": 0.6}, [], "sdf_no_breach")


def test_a_run_a_little_like_the_wrong_ones_gets_a_hint_and_no_question(tmp_path, monkeypatch):
    def said(asks, hints, volume_error=3.5, found=()):
        model = little(tmp_path, limits=[asks, 9.0], hint_limit=hints)[1]
        monkeypatch.setattr(trained, "model", lambda kind: model)
        return [(f.id, f.severity, f.source) for f in trained.join("2d", {"volume_error": volume_error}, list(found))]

    assert said(1.0, 0.5) == [("n_high", "check", "model")]
    assert said(3.0, 1.0) == [("n_high", "note", "model")] and said(3.0, 2.5) == []
    assert said(3.0, 1.0, volume_error=9.0) == [("ras_unusual", "check", "model")]  # a sign unlike all unaltered runs is a question all the same
    rule = Finding("step_long", "check", "The step is too long.")
    assert said(3.0, 1.0, found=[rule]) == [("step_long", "check", "rule")]  # nothing to add where a check already asks


def test_every_sign_it_reads_has_words_and_every_page_exists():
    for kind in ("hms", "2d", "1d"):
        m = trained.model(kind)
        if m is not None:
            assert set(m.names) <= set(trained.words()), set(m.names) - set(trained.words())
            assert set(m.pages) <= set(problems())
            assert m.about["dams"] > (100 if kind == "hms" else 60) and m.about["set_aside"]
    assert {"hms_unusual", "ras_unusual"} <= set(problems())


@pytest.mark.parametrize("how,v,says", [("log2", 1.0, "2 times"), ("log2", -5.0, "1/32"), ("ln", 0.0, "1 times"), ("exp", float(np.log(0.0007)), "0.0007"), ("exp", float(np.log(8.0)), "8"), ("share", 0.034, "3.4%"), ("height", -0.23, "-23%"), ("number", 1234.5, "1,234"), ("number", float("nan"), "unknown")])
def test_numbers_in_words(how, v, says):
    assert trained.written(how, v) == says
