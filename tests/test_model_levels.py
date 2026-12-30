"""The three levels of a model, the estimated bed under the lidar's water, and a surveyed channel."""

from types import SimpleNamespace as N

import numpy as np
import pytest

from openeap.hec import hidden_bed, level, ras1d, survey
from openeap.hec.ground import Ground
from openeap.hec.hms_model import HecError

RIVER = np.array([[0.0, 0.0], [4000.0, 0.0]])
SAME = N(transform=lambda x, y: (x, y))


def valley() -> Ground:
    """A stream 60 ft wide that runs east and falls 1 ft in 500, as the lidar sees it: level water between banks 6 ft high."""
    step = 5.0
    x, y = np.arange(-200.0, 4200.0, step) + step / 2, 1000.0 - np.arange(0.0, 2000.0, step) - step / 2
    X, Y = np.meshgrid(x, y)
    z = 100.0 - X / 500.0 + np.clip((np.abs(Y) - 30.0) / 2.0, 0.0, 6.0) + np.maximum(np.abs(Y) - 100.0, 0.0) * 0.02
    return Ground(z=z, x0=-200.0, y1=1000.0, step=step, epsg=2264)


def run(tmp_path, text: str = ""):
    f = tmp_path / "survey.csv"
    f.write_text(text)
    return N(project=N(path=lambda n: tmp_path / n)), {"survey_file": "survey.csv", "channel_n": 0.04}


def table(deep: float = 5.0, up: float = 0.0, flip: bool = False) -> str:
    rows = ["section,x,y,elevation"]
    for name, x in (("A", 1000.0), ("B", 2000.0)):
        p = [(y, 100.0 - x / 500.0 + up + ((abs(y) - 30.0) / 2.0 if abs(y) > 30 else -deep * (1 - abs(y) / 30.0))) for y in (45, 42, 39, 36, 30, 0, -30, -36, -39, -42, -45)]
        rows += [f"{name},{x},{y},{z}" for y, z in (p[::-1] if flip else p)]
    return "\n".join(rows)


@pytest.mark.parametrize("flip", [False, True])
def test_a_surveyed_channel_goes_into_the_ground(tmp_path, flip):
    r, v = run(tmp_path, table(flip=flip))
    g = valley()
    before = g.z.copy()
    said = survey.into(r, g, RIVER, v, SAME)
    assert "mile 0.19 to mile 0.38 comes from 2 surveyed cross sections, up to 5.0 ft below" in said or "up to 4." in said
    assert g.at([[1500.0, 0.0]])[0] == pytest.approx(97.0 - 5.0, abs=0.6)  # half way between the two
    assert g.at([[1500.0, 60.0]])[0] == pytest.approx(103.0, abs=0.1) and g.at([[3000.0, 0.0]])[0] == pytest.approx(94.0, abs=0.1)
    assert (g.z <= before + 1e-6).all()
    assert survey.span(r, v, RIVER, SAME) == (1000.0, 2000.0)


def test_a_survey_that_does_not_fit_is_refused(tmp_path):
    r, v = run(tmp_path, table(up=-40.0))
    with pytest.raises(HecError, match="another datum"):
        survey.into(r, valley(), RIVER, v, SAME)
    r, v = run(tmp_path, table().replace(",1000.0,", ",91000.0,").replace(",2000.0,", ",92000.0,"))
    with pytest.raises(HecError, match="surveyed cross sections in survey.csv lie more than"):
        survey.into(r, valley(), RIVER, v, SAME)


def test_a_surveys_points_in_any_order(tmp_path):
    """386: the rows of a table can stand in the order in which the points were shot, or by their level. OpenEAP took the way from row to row for the section, and said that its levels belong to another datum."""
    head, *rows = table().split("\n")
    by_level = "\n".join([head, *sorted(rows, key=lambda r: (r[0], float(r.split(",")[3])))])
    cut = {}
    for name, text in (("shot", table()), ("by level", by_level)):
        r, v = run(tmp_path, text)
        g = valley()
        assert survey.into(r, g, RIVER, v, SAME).endswith("part of the other.")
        cut[name] = g.z
    assert np.allclose(cut["shot"], cut["by level"])
    bent = np.array([[0.0, 0.0, 9.0], [0.0, 50.0, 5.0], [0.0, 100.0, 1.0], [50.0, 100.0, 5.0], [100.0, 100.0, 9.0]])
    assert survey._in_order(bent) is bent


def test_surveyed_sections_that_have_no_place_are_named(tmp_path):
    _, *rows = table().split("\n")
    third = lambda name, x: "\n".join(f"{name},{x},{r.split(',', 2)[2]}" for r in rows if r.startswith("A"))  # noqa: E731
    r, v = run(tmp_path, "\n".join([table(), third("C", 9000.0)]))
    assert "comes from 2 surveyed" in (said := survey.into(r, valley(), RIVER, v, SAME)) and said.endswith("1 more in your table lies over 1,000 ft from the river or beyond the ends of this model, and is left out.")
    r, v = run(tmp_path, "\n".join([table(), third("A", 3500.0)]))
    with pytest.raises(HecError, match="Two neighboring points of section A in survey.csv lie 2,5.. ft apart. Perhaps two places on the river have the same section name"):
        survey.into(r, valley(), RIVER, v, SAME)
    swapped = "\n".join([table().split("\n")[0], *(",".join([x[0], x[2], x[1], x[3]]) for x in (q.split(",") for q in table().split("\n")[1:]))])
    r, v = run(tmp_path, swapped)
    with pytest.raises(HecError, match="lie more than 1,000 ft from the river of this model, or beyond its ends. The coordinates have to be longitude and latitude"):
        survey.into(r, valley(), RIVER, v, SAME)


@pytest.mark.parametrize("text, says", [("a,b\n1,2", "no column section and none x"), (table().replace("A,1000.0,0,", "A,1000.0,middle,"), "something that is no number"), ("\n".join(table().split("\n")[:12]), "1 cross section. At least two"),
                                        ("section;x;y;elev\nA;1;1;1\nA;2;1;1\nB;1;1;1", "fewer than three points")])
def test_what_is_wrong_with_a_table(tmp_path, text, says):
    r, _ = run(tmp_path, text)
    with pytest.raises(ValueError, match=says):
        survey.usable(r, "survey.csv")
    survey.usable(r, "none")


def flat(s: float) -> ras1d.Section:
    sta = np.array([0.0, 80.0, 100.0, 160.0, 180.0, 260.0])
    z = np.array([20.0, 6.0, 0.0, 0.0, 6.0, 20.0]) + 100.0 - s / 500.0
    return ras1d.Section(s, "", np.array([[s, 130.0], [s, -130.0]]), 130.0, sta, z, (100.0, 160.0), [(0.0, 0.08), (100.0, 0.04), (160.0, 0.08)])


def test_the_estimated_bed():
    """600 cfs in 60 ft of width with a fall of 1 in 500 and n 0.04 stand (600 * 0.04 / (1.486 * 60 * 0.0447)) ** 0.6 = 2.9 ft deep on average, half as much again in the middle."""
    xs = [flat(s) for s in np.arange(0.0, 5001.0, 500.0)]
    xs[5].bank = True
    assert hidden_bed.under_water(xs, lambda s: 600.0, 0.04, (0.0, 1000.0)) == len(xs) - 4
    assert xs[8].bed == pytest.approx(100.0 - 8.0 - 1.5 * 2.9, abs=0.6)
    assert xs[5].bed == 95.0 and xs[1].bed == 99.0  # the top of a road, and where a survey shows the bed
    assert hidden_bed.under_water([flat(s) for s in (0.0, 500.0, 1000.0)], lambda s: 0.0, 0.04) == 0


@pytest.mark.parametrize("validated, whose, own, by, key", [(True, "yours", False, "OpenEAP", "validated"), (False, "yours", False, "OpenEAP", "own"), (False, "fema", False, "OpenEAP", "screening"), (None, "", False, "OpenEAP", "screening"),
                                                            (None, "", True, "OpenEAP", "own"), (None, "", False, "", "own"), (True, "", False, "", "validated")])
def test_the_three_levels(monkeypatch, validated, whose, own, by, key):
    from openeap.hec import fema_model, ras_settings

    monkeypatch.setattr(ras_settings, "ras", lambda run: N(values=lambda: {"river_bed": "estimated"}))
    monkeypatch.setattr(level, "whose", lambda run: whose)
    monkeypatch.setattr(fema_model, "source", lambda run: {"case": "09-05-1234S", "study": "Creek County"})
    monkeypatch.setattr(level.own_ground, "mark", lambda run, v: "x" if own else None)
    monkeypatch.setattr(level.survey, "mark", lambda run, v: None)
    got = level.of(None, N(meta={"run_by": by}, scenarios={}), None if validated is None else N(validated=validated, rows=[{"river_mile": 0.1}]))
    assert got.key == key and got.said.startswith(level.NAMES[key]) and ("not validated" in got.name) == (key != "validated")
    assert ("FEMA's own HEC-RAS model" in got.said) == ("study 09-05-1234S, Creek County" in got.said) == (whose == "fema") and ("riverbed under the water is an estimate" in got.said) == (by == "OpenEAP" and not whose)


@pytest.mark.parametrize("whose, says, tip", [("fema", "come from FEMA's own HEC-RAS model (study 09-05-1234S, Creek County)", True), ("yours", "come from the model or survey that you gave", False)])
def test_in_2d_only_the_channel_is_theirs(monkeypatch, whose, says, tip):
    """412: a draft plan in 2D said that the river's cross sections come from FEMA's model. In 2D the ground beside the channel is the lidar's, and below that dam 7 of 41 sections met FEMA's levels, 40 of 41 in 1D."""
    from openeap.gates import GateReport
    from openeap.hec import fema_model, ras_settings
    from openeap.pipeline import _validated

    monkeypatch.setattr(ras_settings, "ras", lambda run: N(values=lambda: {"method": "2d"}))
    monkeypatch.setattr(level, "whose", lambda run: whose)
    monkeypatch.setattr(fema_model, "source", lambda run: {"case": "09-05-1234S", "study": "Creek County"})
    monkeypatch.setattr(level.own_ground, "mark", lambda run, v: None)
    monkeypatch.setattr(level.survey, "mark", lambda run, v: None)
    R = N(meta={"run_by": "OpenEAP"}, scenarios={})
    got = level.of(None, R, None)
    assert "The river's channel with its roughness, and the bridges and culverts under the road banks, " + says in got.said and "The ground beside the channel is lidar." in got.said and "cross sections" not in got.said
    said = _validated(rep := GateReport("hydraulics"), R, None, got)
    (c,) = rep.checks
    assert ("answer 1D to the first question" in c.message) == tip and "answer 1D" not in said and said in c.message  # the hint is for the engineer, not for the plan
    assert not level.of(None, R, N(validated=True, approximate=False, rows=[{"river_mile": 0.1}])).tip


def test_an_approximate_study_is_named():
    from openeap.gates import GateReport
    from openeap.hec.fema_check import Agreement
    from openeap.pipeline import _validated

    limits = {"wsel_diff_warn_ft": 0.5, "share_within": 0.8}
    rows = [{"xs": str(k), "river_mile": float(k), "fema_ft": 10.0, "model_ft": 10.1, "diff_ft": 0.1, "approximate": k > 1} for k in range(5)]
    got = Agreement(rows, limits)
    assert got.validated and got.approximate and not Agreement([{**x, "approximate": False} for x in rows], limits).approximate
    at = level.Level(level.VALIDATED, "It has sections.", got.approximate)
    said = _validated(GateReport("hydraulics"), N(meta={"run_by": "OpenEAP"}, scenarios={"sdf": [{"river_mile": 4.0}]}), got, at)
    assert said.startswith("Validated model, against an approximate FEMA study. It has sections. FEMA's published flood profile confirms") and "zone A on the flood map" in said and "not validated" not in said


def test_levels_that_no_flood_model_can_miss_by_are_told_apart():
    """FEMA's levels for a county in Iowa are in meters, and one of its files in Ohio lies 85 ft under them. Such a model is not wrong by that much: the two can't be compared."""
    from openeap.hec.fema_check import Agreement

    row = lambda k, off: {"xs": str(k), "river_mile": k / 10, "diff_ft": off, "way": "1d"}  # noqa: E731
    limits = {"wsel_diff_warn_ft": 0.5, "share_within": 0.8}
    said = Agreement([row(k, 740.0 + k) for k in range(1, 8)], limits).in_words()
    assert "0 of 7 sections" in said and said.endswith("in the middle the two lie 744 ft apart, which is no error of a flood model: one of them has another datum or unit of length, or belongs to another river")
    assert "apart" not in Agreement([row(k, 3.0 + k) for k in range(1, 8)] + [row(9, -90.0)], limits).in_words()  # one bad section among others is something else


@pytest.mark.parametrize("theirs, last, miles", [(None, 1.6, None), (None, 5.0, (0.1, 1.5)), ([0.1, 1.5], 1.9, (0.1, 1.5)), ([0.1, 1.5], 1.6, None)])
def test_a_model_that_goes_on_below_femas_last_section_is_validated_down_to_there_only(monkeypatch, theirs, last, miles):
    from openeap.gates import GateReport
    from openeap.hec import ras_model, ras_settings
    from openeap.hec.fema_check import Agreement
    from openeap.pipeline import _validated

    monkeypatch.setattr(ras_settings, "ras", lambda run: N(values=lambda: {}))
    monkeypatch.setattr(ras_model, "last", lambda run: {"fema_miles": theirs} if theirs else {})
    monkeypatch.setattr(level, "whose", lambda run: "")
    off = Agreement([{"xs": str(k), "river_mile": k / 10, "fema_ft": 10.0, "model_ft": 10.1, "diff_ft": 0.1} for k in (1, 4, 8, 12, 15)], {"wsel_diff_warn_ft": 0.5, "share_within": 0.8})
    R = N(meta={"run_by": "OpenEAP"}, scenarios={"sdf": [{"river_mile": last}]})
    got = level.of(object(), R, off)
    said = _validated(GateReport("hydraulics"), R, off, got)
    assert got.miles == miles and got.name.startswith("Validated model") and (level.ONLY in got.name) == ("no official source confirms the rest" in said) == (miles is not None)
    if miles:
        assert got.name.endswith("only from mile 0.1 to mile 1.5 below the dam, not validated elsewhere")
        assert level.short(got.name) == "Validated model, miles 0.1 to 1.5 only"


def test_levels_that_belong_to_other_flows_than_the_file_names_are_told():
    """Below three dams in Iowa HEC-RAS passes over flows of FEMA's file that stand out of order, and FEMA's levels came out of it with 1,058 cfs instead of 2,657."""
    from openeap.hec import fema_check, fema_model

    limits = {"wsel_diff_warn_ft": 0.5, "wsel_diff_fail_ft": 2.0, "share_within": 0.8}
    row = lambda k, **x: {"xs": f"{k}", "river_mile": k / 10, "fema_ft": 100.0, "model_ft": 100.1, "diff_ft": 0.1, "approximate": False, "fema_cfs": 1058, **x}  # noqa: E731
    rows = [row(k) for k in range(1, 4)] + [row(4, named_cfs=1888), row(5, named_cfs=2657)]
    said = fema_check.in_words({"table": [{"way": "1d", **x} for x in rows], "their_model": True}, limits)
    assert "At 2 of these sections" in said and "at mile 0.5 (section 5) 1,058 cfs and not 2,657 cfs" in said and "smaller flows" in said and "lower there than those of the flood that the study names" in said
    assert "lower there" not in fema_check.other_flows([{**x, "diff_ft": 3.0} for x in rows], False) and "smaller flows" in fema_check.other_flows(rows, False)  # it does not give FEMA's levels: nobody knows with which flows they were made
    assert "larger flows" in fema_check.other_flows([row(1, named_cfs=900)], True) and "other flows" in fema_check.other_flows([row(1, named_cfs=900), row(2, named_cfs=2000)], True)
    assert not fema_check.other_flows([row(k) for k in range(1, 4)], True)
    d = {"stream": "Creek", "studies": [], "files": 1, "left": 0, "models": [{"n": 1, "file": "a/b.g01", "case": "11-1S", "study": "First", "date": "2020", "sections": 5}],
         "tried": [{"models": [1], "validated": True, "compared": 5, "within": 5, "from_mi": 0.1, "to_mi": 0.5, "worst": rows[0], "table": rows, "error": None}]}
    assert "1,058 cfs and not 2,657 cfs" in fema_model.in_words(d, limits)
