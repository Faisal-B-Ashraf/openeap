"""Which input moves the flood most: the values that are tried, the runs beside the project's own ones, and the ranking."""

import json

import pytest

from openeap.hec import input_tests as IT
from openeap.hec import ras_model, session
from openeap.hec.hms_model import HecError
from test_hec_models import PROG, dam, fake  # noqa: F401 - the fixtures
from test_ras1d import one  # noqa: F401
from test_research import researched  # noqa: F401


def test_the_values_that_are_tried(one):  # noqa: F811
    run = one.hms_run(one())
    got, v = {t.key: t for t in IT.tests(run)}, IT.RS.ras(run).values()
    assert {"roughness", "width", "time", "end_slope"} <= set(got)
    low, high = got["roughness"].changes
    assert low["channel_n"] == pytest.approx(0.8 * v["channel_n"], abs=1e-4) and high["channel_n"] == pytest.approx(1.2 * v["channel_n"], abs=1e-4) and "n_by" not in low
    low, high = got["width"].changes
    assert low["sunny_day_bottom_width_ft"] < high["sunny_day_bottom_width_ft"] and low["sunny_day_bottom_width_ft"] <= v["sunny_day_bottom_width_ft"] <= high["sunny_day_bottom_width_ft"]
    assert set(got["width"].by_flood) == {"sunny_day", "sdf"} and IT.values({"low": "a", "high": "b", "by_flood": {"sdf": ("1 ft", "2 ft")}}, "sdf") == ("1 ft", "2 ft")
    low, high = got["time"].changes
    assert low["sdf_formation_hr"] <= v["sdf_formation_hr"] <= high["sdf_formation_hr"]
    assert [x["outlet_slope"] for x in got["end_slope"].changes] == pytest.approx([v["outlet_slope"] / 2, v["outlet_slope"] * 2])


def test_the_runs_stand_beside_the_project_and_leave_it_alone(one, fake):  # noqa: F811
    run = one.hms_run(one())
    ras_model.run_model(run, lambda s: None, PROG, http=object())
    before, text = (ras_model.results(run) / "profiles.csv").read_text(), one.path.read_text()
    said = []
    d = IT.check(run, PROG, said.append, only=("roughness",), http=object())
    assert [s for s in said if s.startswith("Run ")][0].startswith("Run 1 of 3: Roughness of the whole valley, high value") and sum("A first look" in s for s in said) <= 2 and not d["failed"]
    assert set(d["floods"]) == {"sunny_day", "sdf"} and d["floods"]["sdf"]["rank"][0]["key"] == "roughness"
    assert (ras_model.results(run) / "profiles.csv").read_text() == before and one.path.read_text() == text and "channel_n" not in run.project.models.ras
    assert json.loads((ras_model.folder(run) / IT.DONE).read_text())["floods"] == d["floods"]
    assert "Roughness of the whole valley (20% smoother to 20% rougher)" in IT.in_words(d)


def test_a_test_whose_one_end_is_the_model_as_it_is_runs_once(one, fake, monkeypatch):  # noqa: F811
    """OpenEAP takes the volume on record or the lidar's, so one of the two is the model's own. At a dam in South Carolina that was one run of 11 for nothing."""
    run, said = one.hms_run(one()), []
    monkeypatch.setattr(IT, "volumes", lambda run: (0.83, 1.0))
    todo = IT.tests(run)
    assert IT.how_many(todo) == 2 * len(todo) and f"computes the breach floods {2 * len(todo)} times" in session.ahead_of_inputs(run)
    d = IT.check(run, PROG, said.append, only=("volume",), http=object())
    assert [s for s in said if s.startswith("Run ")] == ["Run 1 of 2: the values of your project, in 1D", "Run 2 of 2: Volume of the reservoir, low value (83% of the model's)"]
    assert d["floods"]["sunny_day"]["rank"][0]["key"] == "volume" and "83% of the model's to 100% of the model's" in IT.in_words(d)


def test_the_volume_changes_only_in_the_runs_that_try_it(one, fake, tmp_path):  # noqa: F811
    run = one.hms_run(one())
    volumes = []
    for times in (1.0, 1.5):
        r = IT._copy(run, tmp_path / "try", {}, times)
        volumes.append(ras_model.write_model(r, http=object())[0].scene.elev_volume[-1][1])
    assert volumes[1] == pytest.approx(1.5 * volumes[0], rel=1e-3) and ras_model.VOLUME not in run.cache


def test_an_input_that_hec_ras_does_not_get_through_is_left_out(one, fake, monkeypatch):  # noqa: F811
    run, real = one.hms_run(one()), ras_model.run_model

    def runs(r, *a, **k):
        if "outlet_slope" in r.project.models.ras:
            raise HecError("HEC-RAS became unstable.")
        return real(r, *a, **k)

    monkeypatch.setattr(ras_model, "run_model", runs)
    d = IT.check(run, PROG, only=("end_slope",), http=object())
    assert "unstable" in d["failed"]["end_slope"] and not d["floods"]["sdf"]["rank"] and "Not tested" in IT.in_words(d)


def test_the_ranking_and_the_range_at_a_place():
    at = lambda *ft: {"sdf": {f"section: RM {i}": {"mile": float(i), "ft": x, "hr": 1.0 + i} for i, x in enumerate(ft)}}  # noqa: E731
    base = at(100.0, 90.0, 80.0)
    d = IT.compare(base, {"roughness": (at(99.0, 89.0, 79.5), at(101.0, 91.5, 80.5)), "end_slope": (at(100.0, 90.0, 83.0), at(100.0, 90.0, 79.0))})["sdf"]
    assert [(r["key"], r["middle_ft"], r["most_ft"]) for r in d["rank"]] == [("roughness", 2.0, 2.5), ("end_slope", 0.0, 4.0)]  # the slope matters only near the end
    assert [(p["low_ft"], p["high_ft"], p["most"]) for p in d["places"]] == [(99.0, 101.0, "roughness"), (89.0, 91.5, "roughness"), (79.0, 83.0, "end_slope")]
