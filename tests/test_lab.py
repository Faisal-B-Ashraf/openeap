"""The tools behind the training: the small copies of finished runs, from which everything is measured again."""

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent / "tools" / "expert_lab"))
import kept


def test_a_road_with_two_names_keeps_both_in_the_small_copy(tmp_path):
    """HEC-RAS 6.6 puts a road inside a 2D area with that area and among the connections. The copy had it under the first name only, without its flow, so 9,900 instead of 62,000 cfs went past the road when the run was measured
    again."""
    big = np.arange(3000, dtype=np.float32).reshape(50, 60)
    with h5py.File(tmp_path / "run.hdf", "w") as f:
        f["Areas/Valley/Roads/1 Main St/Flow"] = big
        f["Areas/Valley/Roads/1 Main St/Unread"] = big + 1
        f["Areas/Valley/Roads/1 Main St"].attrs["kind"] = "weir"
        f["Connections/Valley 1 Main St"] = f["Areas/Valley/Roads/1 Main St"]
        f["Connections/Dam/Flow"] = big + 2
        f["Small"] = np.arange(5)
    kept.slimmed(tmp_path / "run.hdf", tmp_path / "slim.hdf", {"/Connections/Valley 1 Main St/Flow"})
    with h5py.File(tmp_path / "slim.hdf", "r") as g:
        for road in ("Connections/Valley 1 Main St", "Areas/Valley/Roads/1 Main St"):
            assert np.array_equal(g[f"{road}/Flow"][()], big) and g[road].attrs["kind"] == "weir" and "Unread" not in g[road]
        assert "Flow" not in g["Connections/Dam"] and g["Small"][()].tolist() == [0, 1, 2, 3, 4]


def test_the_extra_exam_stays_out_of_everything_the_expert_learned_from():
    """Its kinds of mistakes are in no list that the round of the lab or the training read, and it runs at dams that are set aside. Checks for these kinds came only after its first score, which stays in the training record."""
    import ast

    import faults

    from openeap.expert import trained

    here = Path(kept.__file__).parent
    late = next(ast.literal_eval(n.value) for n in ast.parse((here / "late_faults.py").read_text(encoding="utf-8")).body if isinstance(n, ast.Assign) and n.targets[0].id == "LATE")
    assert len(set(late)) == 13 and not set(late) & (set(faults.FAULTS) | set(trained.model("1d").pages) | set(trained.model("2d").pages))
    for f in ("lab.py", "table.py", "train.py", "kept.py"):
        text = (here / f).read_text(encoding="utf-8")
        assert not [k for k in late if k in text] and text.count("late_faults") == (f == "lab.py")  # there behind LAB_LATE
    assert "held_out.txt" in (here / "late.py").read_text(encoding="utf-8")
    assert "| **Wrong runs it asks about** | **66.1%** | **68.3%** |" in (here.parents[1] / "docs" / "training_record.md").read_text(encoding="utf-8")


def test_some_dams_of_the_lab_have_a_design_storm_by_years(tmp_path, monkeypatch):
    """What is trained on the PMF and half of it alone asks about every unaltered model with a 100-year storm."""
    pytest.importorskip("fcntl")  # the lab runs on Linux
    monkeypatch.setenv("OPENEAP_HMS", "set here, so that the lab doesn't set it for the other tests")
    import lab
    from openeap.hydrology import sdf_requirement

    rows = [x.split() for x in lab.BY_YEARS.read_text().splitlines() if not x.startswith("#")]
    assert len(rows) == len({dam for dam, _, _ in rows}) > 40
    assert {(r.kind, r.value, r.multiplier) for r in (sdf_requirement(hazard, rule) for _, hazard, rule in rows)} == {("ari", 100.0, 1.0), ("ari", 100.0, 1.5)}

    f = tmp_path / "project.yaml"
    f.write_text("dam: {hazard_class: High}\nhydrology: {hazard_profile: fema_p94}\n")
    lab.design_storm(tmp_path, "XX00000")
    assert yaml.safe_load(f.read_text())["dam"]["hazard_class"] == "High"
    dam, hazard, rule = rows[0]
    lab.design_storm(tmp_path, dam)
    assert yaml.safe_load(f.read_text()) == {"dam": {"hazard_class": hazard}, "hydrology": {"hazard_profile": rule}}


def test_the_effect_of_a_mistake_counts_the_flood_down_the_valley_and_its_time():
    """Cross sections three times as far apart left the peak at a dam in North Carolina as it was, and a quarter of the flood six miles down. The lab looked for that under names which no run has."""
    import table
    from openeap.expert.case import Case

    s, t = np.linspace(0.0, 30000.0, 25), np.arange(0.0, 6.01, 1 / 12)

    def run(fades=0.0, later=0.0, deeper=0.0, below=1.0):
        c = Case(kind="1d", t=t, s=s)
        q = 4000.0 * np.exp(-(1.5 + fades) * s / s[-1])
        q[s > 20000] *= below
        bed = 600.0 - 0.005 * s
        c.along.update(q_peak=q, t_peak=0.2 + (1.0 + later) * s / 15000, path_s=s, path_bed=bed, path_top=bed + 5.0 + deeper)
        c.series["dam_flow"] = np.full(len(t), 4000.0)
        c.known = {"flood": "sunny_day"}
        return c

    assert table.effect(run(), run()) == 0.0
    assert table.effect(run(fades=1.4), run()) == pytest.approx(0.9 * 1.4 / np.log(2), abs=0.12)
    assert table.effect(run(later=1.0), run()) == pytest.approx(0.9, abs=0.1) and table.effect(run(later=0.05), run()) == 0.0  # within two outputs
    assert table.effect(run(deeper=1.0), run()) == pytest.approx(0.2)
    a, b = run(below=0.01), run(below=0.004)  # nothing but the river's own water comes past a closed road
    assert table.effect(a, b) == 0.0


def test_what_a_mistake_changed_at_one_dam_is_taught_at_others_too():
    """HEC-RAS runs take minutes, so there are few of them. The change that a mistake made is put onto the unaltered runs of other dams, but only of the same kind of model and flood."""
    import train

    none = np.nan
    rows = [("A", "n_low", "1d", "sdf", [3.0, none, 7.0, 0], [1.0, 2.0, none, 0]),  # the first sign rose by 2, the second went, the third came
            ("A", "", "1d", "sdf", [1.0, 2.0, none, 0], [none] * 4),
            ("B", "", "1d", "sdf", [10.0, 20.0, none, 0], [none] * 4),
            ("B", "", "2d", "sdf", [50.0, 60.0, none, 1], [none] * 4),
            ("C", "", "1d", "sunny_day", [70.0, 80.0, none, 0], [none] * 4),
            ("C", "", "1d", "sunny_day", [71.0, 80.0, none, 0], [70.0, 80.0, none, 0])]  # another sound setting, at the only dam with such a run
    dam, fault, model, flood, X, twin = (np.array(v) for v in zip(*rows))
    t = train.Table("ras", ["a", "b", "c", "is_2d"], X, dam, fault, fault, np.ones(6), X, model, flood, dam, twin, np.zeros(6, bool))
    m = train.moved(t, np.random.default_rng(1), 3)
    assert m.fault.tolist() == ["n_low"] and m.model.tolist() == ["1d"]
    np.testing.assert_array_equal(m.X, [[12.0, none, 7.0, 0.0]])
    assert len(train.moved(t.of(fault == ""), np.random.default_rng(1), 3).X) == 0


def test_runs_on_femas_own_river_join_the_training_with_twins_of_their_own(tmp_path, monkeypatch):
    """A dam can stand in the lab's table with OpenEAP's own cross sections and in the confirmed one with FEMA's. What a mistake changed is seen against the run on the same sections."""
    import train

    def write(name, names, X, faults):
        rows = [{"dam": "KS01960", "kind": "1d", "case": f"sdf.0.{f}".rstrip("."), "flood": "sdf", "variant": 0, "fault": f, "ok": True, "effect": 1.0 if f else None, "found": []} for f in faults]
        np.savez(tmp_path / name, rows=json.dumps(rows), names=np.array(names), X=np.array(X, float), blind=np.array(X, float))

    write("table.npz", ["a", "b"], [[1, 2], [3, 2]], ["", "n_low"])
    write("fema.npz", ["a", "c"], [[10, 5], [14, 5], [10, 9], [10, 7]], ["", "n_low", "n_high", "end_level"])  # the last one is of the extra exam's kinds: the trees don't learn it
    monkeypatch.setattr(train, "LAB", tmp_path)
    monkeypatch.delenv("CONFIRMED", raising=False)
    monkeypatch.setenv("MORE", str(tmp_path / "fema.npz"))
    t = train.load("ras")
    assert t.fault.tolist() == ["", "n_low", ""] and not t.fema.any()  # of any other table only the unaltered runs
    monkeypatch.delenv("MORE")
    monkeypatch.setenv("CONFIRMED", str(tmp_path / "fema.npz"))
    t = train.load("ras")
    assert t.fema.tolist() == [False, False, True, True, True] and t.fault.tolist() == ["", "n_low", "", "n_low", "n_high"] and t.names == ["a", "b", "c", "is_2d"]
    np.testing.assert_array_equal(t.twin[:, 0], [np.nan, 1, np.nan, 10, 10])


def test_every_planted_mistake_leads_to_a_page_of_the_troubleshooter():
    """What the trained part names is shown with its page. Three kinds of the extra exam have none of their own."""
    import ast

    import faults
    import score
    import train

    from openeap.expert.finding import problems

    here = Path(kept.__file__).parent
    late = next(ast.literal_eval(n.value) for n in ast.parse((here / "late_faults.py").read_text(encoding="utf-8")).body if isinstance(n, ast.Assign) and n.targets[0].id == "LATE")
    pages = {k for k, p in problems().items() if p.of == "ras"}
    assert not [k for k in faults.FAULTS if train.RAS.get(k, k) not in pages]
    assert not [k for k in late if k not in pages and not score.ALSO[k] <= pages]
    assert not [k for v in score.ALSO.values() for k in v if k not in pages]


def test_what_was_put_in_is_held_against_the_project_with_a_limit_of_its_own():
    """The land differs from dam to dam: one odd valley among the unaltered runs must not hide a breach that opens much faster than the project says."""
    import train

    n = 200
    rng = np.random.default_rng(4)
    X = np.stack([rng.normal(0, 0.01, n), rng.normal(0, 1, n)], axis=1)  # breach.hours_ratio, which OpenEAP takes from the project, and the valley's slope
    X[0, 1], X[1, 0] = 800.0, -0.7  # an unaltered run in an odd valley, and a wrong one whose breach takes half the time
    fault = np.array([""] * n, dtype="<U12")
    fault[1] = "breach_fast"
    text = np.array(["1d"] * n)
    t = train.Table("ras", ["breach.hours_ratio", "valley.slope"], X, np.array([f"D{i % 40}" for i in range(n)]), fault, fault, np.ones(n), X, text, text, text, X, np.zeros(n, bool))
    many = np.array([f"p{i % 4}" for i in range(n)])
    v = train.Verdicts(np.ones(n), np.zeros((n, 4), "float32"), np.zeros((n, 2)))
    v.chance[np.arange(n), (np.arange(n) + (np.arange(n) < 0.2 * n)) % 4] = np.linspace(0.3, 0.9, n)  # the first page is wrong at the fifth of the runs with the smallest shares
    assert train.vague(v, train.replace(t, page=many, fault=many), ["p0", "p1", "p2", "p3"], 0.0) == pytest.approx(0.3 + 0.6 * 0.3, abs=0.01)  # up to there a third of them is right
    own = train.tied(t)
    assert own.tolist() == [True, False]
    odd = train.strange(X, train.usual(t.of(np.arange(n) != 0)), own)
    limits = train.far(odd, t)
    assert odd[0, 1] > 50 and odd[1, 0] < odd[0, 1]  # one limit for both would have to lie above the odd valley or ask about it
    assert (odd[1] > limits).any() and np.mean((odd[fault == ""] > limits).any(axis=1)) < 0.02
