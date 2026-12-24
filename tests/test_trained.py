"""The trained part: the arithmetic of its trees, what it says beside the checks, and that it knows a storm model it has never seen."""

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import test_storm as S

from openeap.expert import storm, trained
from openeap.expert.finding import Finding, problems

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
    assert f.evidence and "In sound runs:" in f.evidence[0]


def test_a_number_unlike_every_sound_run_is_asked_about_even_if_nobody_planted_such_a_mistake():
    f, = trained.join("hms", {**signs(), "water_lost": 0.4}, [])
    assert f.id == "hms_unusual" and "neither runs out nor stays in the reservoir: 40%" in f.evidence[0]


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


def test_a_run_of_which_too_little_is_known_is_left_alone():
    assert trained.join("hms", {"runoff_share": 5.0}, []) == []


def test_every_sign_it_reads_has_words_and_every_page_exists():
    for kind in ("hms", "2d", "1d"):
        m = trained.model(kind)
        if m is not None:
            assert set(m.names) <= set(trained.words()), set(m.names) - set(trained.words())
            assert set(m.pages) <= set(problems())
            assert m.about["dams"] > 100 and m.about["set_aside"]
    assert {"hms_unusual", "ras_unusual"} <= set(problems())


@pytest.mark.parametrize("how,v,says", [("log2", 1.0, "2 times"), ("log2", -5.0, "1/32"), ("ln", 0.0, "1 times"), ("exp", float(np.log(0.0007)), "0.0007"), ("exp", float(np.log(8.0)), "8"), ("share", 0.034, "3.4%"), ("height", -0.23, "-23%"), ("number", 1234.5, "1,234"), ("number", float("nan"), "unknown")])
def test_numbers_in_words(how, v, says):
    assert trained.written(how, v) == says
