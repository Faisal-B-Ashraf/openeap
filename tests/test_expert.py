"""The HEC expert: its list of problems, HEC's own messages, the troubles of the computer."""

import json
import math
from pathlib import Path

import pytest

from openeap.expert import messages
from openeap.expert.finding import SEVERITIES, in_order, problems
from openeap.expert.library import library
from openeap.hec import place, ras_run
from openeap.hec.hms_model import HecError

REAL = json.loads((Path(__file__).parent / "data" / "hec_messages.json").read_text(encoding="utf-8"))  # word for word from HEC-RAS 6.6 and HEC-HMS 4.13


def test_every_known_problem_is_explained_and_has_a_page_in_hecs_manuals():
    for p in problems().values():
        if p.id.endswith("_unknown"):
            continue
        assert p.title and p.means and p.causes and p.fix and p.look, p.id
        assert p.of in ("ras", "hms", "dam", "list") and p.loud == bool(p.says), p.id
        assert not set(p.after) - set(problems()) - {"*"}, p.id
        assert all(library().titled(r) is not None for r in p.refs), (p.id, p.refs)
        assert p.refs or p.of in ("dam", "list"), p.id  # HEC has nothing to say about the National Inventory or a slip of the keys


@pytest.mark.parametrize("case", [c for c in REAL if c["means"]], ids=lambda c: c["case"])
def test_hecs_real_messages_are_understood(case):
    found = messages.explain(case["words"], case["of"])
    assert found[0].id == case["means"] and found[0].severity == "stops"
    assert found[0].says and "{" not in found[0].says and "None" not in found[0].says
    assert not case["means"].endswith("_unknown")


@pytest.mark.parametrize("last", ["it wrote no results.", "the result file holds no unsteady results."])
def test_the_reason_stays_when_no_results_were_written(last):
    for case in REAL:
        if case["means"] and case["of"] == "ras" and case["means"] not in ("ras_no_results", "ras_solver_died"):  # those two are the reason
            assert messages.explain(case["words"] + "\n" + last, "ras")[0].id == case["means"], case["case"]


def test_a_run_that_worked_says_nothing_that_stops_it():
    for case in REAL:
        if not case["means"]:
            assert [f.id for f in messages.read(case["words"], case["of"]) if f.severity == "stops"] == [], case["case"]


@pytest.mark.parametrize("typed, means", [
    ("Volume Elevation relationship does not have increasing volume", "ras_curve_falls"),
    ("volume elevation relationship dos not have increasing volume", "ras_curve_falls"),
    ("right bank station not in staton elevation data", "ras_section_banks"),
    ("Bottom of breach is beyond the left side of the weir", "ras_breach_off_dam"),
    ("the program cannot figure out an Initial Flow condition for my river", "ras_no_start_flow"),
])
def test_a_part_of_a_message_typed_by_hand_is_understood(typed, means):
    assert messages.explain(typed)[0].id == means


@pytest.mark.parametrize("said", ["How do I add an SA/2D connection at a road?", "The SA 2D Connection at Dam", "What is a bank station?", "Which side of the weir is the upstream side?",
                                  "Why does the storage curve have to rise with the volume?"])
def test_a_question_is_not_taken_for_a_message(said):
    assert messages.alike(said) == [] and messages.alike(said, "hms") == []


def test_a_message_nobody_has_seen_is_passed_on_with_the_manual_pages():
    found = messages.explain("Computing...\nError: the pump station Alpha has no efficiency curve for unsteady flow\n", "ras")
    assert found[0].id == "ras_unknown" and found[0].confidence < 0.5
    assert any("pump station Alpha" in e for e in found[0].evidence) and any("http" in e for e in found[0].evidence)
    assert in_order(found)[0].severity == list(SEVERITIES)[0]


def test_the_model_goes_to_a_plain_folder_when_hec_ras_could_not_work_in_the_projects(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENEAP_PLAIN", str(tmp_path / "plain"))
    ok = tmp_path / "Dams" / "out" / "hec" / "ras" / "model"
    assert place.plain(ok, windows=len(str(ok)) <= place.LONGEST) == ok
    for name in ("José", "a" * 200):
        own = tmp_path / name / "Mill Pond" / "out" / "hec" / "ras" / "model"
        to = place.plain(own, windows=True)
        assert str(to.relative_to(tmp_path)).isascii() and "Mill_Pond" in str(to) and to.name == "model"
        assert place.plain(own.with_name("model_1d"), windows=True).parent == to.parent
        assert place.plain(own, windows=False) == own
    own = tmp_path / "José" / "Mill Pond" / "out" / "hec" / "ras" / "model"
    to = place.plain(own, windows=True)
    to.mkdir(parents=True)
    place.plain(own, windows=True)
    assert str(to) in (own / place.NOTE).read_text(encoding="utf-8")


def test_line_ends_that_make_hec_ras_hang_are_put_back(tmp_path):
    good = b"Plan Title=A\r\nProgram Version=6.20\r\n"
    for k in ("p01", "g01", "prj", "hdf"):
        (tmp_path / f"openeap.{k}").write_bytes(good.replace(b"\r\n", b"\n"))
    ras_run._line_ends(tmp_path / "openeap.prj")
    assert all((tmp_path / f"openeap.{k}").read_bytes() == good for k in ("p01", "g01", "prj"))
    assert b"\r" not in (tmp_path / "openeap.hdf").read_bytes()  # not a text file


def test_a_comma_as_decimal_sign_stops_the_run_before_hec_ras_misreads_the_numbers(monkeypatch):
    monkeypatch.setattr(ras_run, "_decimal_sign", lambda: ",")
    with pytest.raises(HecError) as e:
        ras_run._numbers_read_right()
    assert messages.explain(e.value.words, e.value.program)[0].id == "ras_decimal"


def test_a_path_too_long_for_hec_ras_is_said_before_the_run(tmp_path):
    ras_run._fits(tmp_path)
    deep = tmp_path / ("x" * 120) / ("y" * 120)
    deep.mkdir(parents=True)
    with pytest.raises(HecError) as e:
        ras_run._fits(tmp_path)
    assert messages.explain(e.value.words, e.value.program)[0].id == "ras_path_long"


def opening(width, final=100.0, slope=1.0, piping=None, method="own values", **plan):
    """What the checks say about a 2D run whose breach has these widths over five hours. It should open from hour 1 to hour 1.5."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    t, share = opening_pace()
    opened = width > 0
    q = np.where(opened, 20000.0 * np.clip(width / final, 0, 1) * np.exp(-np.clip(t - 1.5, 0, None)), 100.0)
    c = Case(kind="2d", t=t)
    c.series.update(pool=np.where(opened, 130.0 - 25.0 * np.clip((t - 1.0) / 3, 0, 1), 130.0), tail=np.full(len(t), 98.0), dam_flow=q, breach_width=width, breach_bottom=np.where(opened, 130 - 30 * share, np.nan))
    c.dam.update(breach=True, name="Dam", bottom_width_ft=final, bottom_ft=100.0, left_slope=slope, right_slope=slope, breach_hr=1.0, formed_hr=0.5,
                 set={"hours": 0.5, "width_ft": final, "bottom_ft": 100.0, "trigger_ft": 130.0, "at_level": True, "weir_coef": 2.6, "piping": piping, "method": method} if method else {},
                 crest=[[0.0, 132.0], [500.0, 132.0]])
    c.plan.update(plan)
    return {f.id: f for f in checks.examine(c)}


def opening_pace():
    import numpy as np

    t = np.arange(0.0, 5.01, 1 / 60)
    return t, np.clip((t - 1.0) / 0.5, 0.0, 1.0)


def test_a_breach_that_the_water_digs_has_no_pace_of_its_own():
    """HEC's example of a physical breach widens as fast as the water digs. There is no plan to hold it against, and none either when the plan file is not beside the result."""
    import numpy as np

    late = np.where(opening_pace()[1] < 1, 82.0 * opening_pace()[1], 100.0)
    assert "breach_uneven" in opening(late) and "breach_uneven" not in opening(late, method="simplified") and "breach_uneven" not in opening(late, method=None)


def test_a_steady_flow_run_is_not_called_broken(tmp_path):
    """HEC's examples hold steady flow plans. They have no flood over time to check, and nothing is wrong with them."""
    import h5py
    from click.testing import CliRunner

    from openeap.expert.terminal import check_run

    with h5py.File(tmp_path / "one.p02.hdf", "w") as f:
        f["Results/Steady/Summary/x"] = 1.0
        f["Results/Summary/Compute Messages (text)"] = [b"Steady Flow Simulation HEC-RAS 6.6 September 2024\n\nFinished Steady Flow Simulation\n\nComputations Summary\n"]
    out = " ".join(CliRunner().invoke(check_run, [str(tmp_path / "one.p02.hdf")]).output.split())
    assert out.startswith("HEC-RAS finished this run. It is a steady flow run") and "did not finish" not in out and "does not know" not in out and "unsteady flow plan" in out
    assert [(f.id, f.severity) for f in messages.explain("Finished Steady Flow Simulation")] == [("ras_steady_run", "note")]
    assert [f.id for f in messages.explain("Finished Unsteady Flow Simulation")] != ["ras_steady_run"]


def test_a_jump_of_the_flow_before_the_highest_water_is_a_remark():
    """At a small dam in Nebraska the flow over a step in the bed jumped from 300 to 770 cfs for two minutes when the water below had drowned the step. The highest water came an hour later."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    def seen(later, lifts=None):
        s, t = np.linspace(0.0, 20000.0, 21), np.arange(0.0, 8.0, 1 / 60)
        q = 400.0 * np.exp(-(((t[:, None] - 3.0 - s / 20000.0) / 1.5) ** 2)) + 20.0
        q[150:153, 10] = 800.0  # half an hour before the flood's peak
        c = Case(kind="1d", s=s, t=t, flow=q, level=100.0 - s / 500.0 + 2.0 * (q / 420.0))
        c.level[:, 10] = np.where(t < 2.6, c.level[:, 10], c.level[:, 10] + later)
        if lifts is not None:
            c.level[150:153, 10] = np.delete(c.level[:, 10], [150, 151, 152]).max() + lifts
        c.series.update(dam_flow=q[:, 0], out_flow=q[:, -1])
        c.along.update(path_s=s, path_bed=100.0 - s / 500.0, q_peak=q.max(axis=0), bed=100.0 - s / 500.0, top=c.level.max(axis=0), width=np.full(21, 200.0))
        return next(f for f in checks.examine(c) if f.id == "flow_jump_1d")

    one = seen(3.0)
    assert one.severity == "note" and "afterwards" in one.says and "800 cfs" in one.says
    assert seen(-3.0).severity == "wrong" and "afterwards" not in seen(-3.0).says
    small = seen(0.0, lifts=0.2)  # as above a blocked railroad in Pennsylvania, when the water behind it reached the section
    assert small.severity == "note" and "lifts the highest level there by 0.2 ft only" in small.says and seen(0.0, lifts=1.5).severity == "wrong"


def test_a_river_over_months_neither_swings_nor_has_a_wrong_section():
    """HEC's example of two dams on the Mississippi runs for 258 days with hourly results. Its small ups and downs add up to twice the peak, and the river has dug a hole of 8 ft in 25 ft of water."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case
    from openeap.expert.signs import quick_wiggle

    t = np.arange(0.0, 6200.0, 1.0)
    river = 1.5e5 + 1.2e5 * np.sin(2 * np.pi * t / 3000) + 400.0 * (-1) ** np.arange(len(t))
    assert quick_wiggle(river, 1.0) < 0.5
    dam = np.where(t[:300] < 100, 1000.0, 1000.0 + 50000.0 * np.exp(-(t[:300] - 100) / 20))
    swings = dam + np.where((t[:300] > 110) & (t[:300] < 130), 20000.0 * (-1) ** np.arange(300), 0.0)
    assert quick_wiggle(dam, 0.1) < 0.1 and quick_wiggle(swings, 0.1) > 5 and quick_wiggle(np.concatenate([swings, np.full(5000, swings[-1])]), 0.1) > 5  # a real swing stays one in a long run

    def seen(deep, hole):
        s = np.linspace(0.0, 80000.0, 21)
        bed = 100.0 - s / 4000.0
        bed[10] -= hole
        c = Case(kind="1d", s=s, t=np.arange(0.0, 24.0, 1.0))
        c.level = np.repeat((100.0 - s / 4000.0 + deep)[None, :], 24, axis=0)
        c.flow = np.full_like(c.level, 5000.0)
        c.along.update(path_s=s, path_bed=bed, path_channel=bed, path_top=c.level[0] + 5.0)
        return "section_spike" in {f.id for f in checks.examine(c)}

    assert not seen(25.0, 8.0) and seen(25.0, 30.0) and seen(2.0, 9.0) and not seen(25.0, -8.0) and seen(2.0, -9.0)  # a hole, or a bar


def tables(file):
    """What the readers of a result file ask, for a small file of the test's own."""

    class File:
        ft = 1.0

        def __init__(self):
            from openeap.expert.case import Case

            self.c = Case(kind="2d")

        def get(self, name):
            return file[name][:] if name in file else None

    return File()


def test_a_connection_between_two_ponds_is_not_the_dam(tmp_path):
    """HEC's Muncie example has nine storage areas on the plain behind a levee. The connections between them were taken for the dam."""
    import h5py
    import numpy as np

    from openeap.expert.case import _between_basins

    row = np.dtype([(k, "S32") for k in ("Connection", "US SA/2D", "DS SA/2D")])
    with h5py.File(tmp_path / "one.hdf", "w") as f:
        f["Geometry/Storage Areas/Attributes"] = np.array([(b"Pond 1",), (b"Pond 2",)], np.dtype([("Name", "S32")]))
        f["Geometry/Structures/Attributes"] = np.array([(b"Road", b"Pond 1", b"Pond 2"), (b"Dam", b"Pond 1", b"Valley")], row)
        assert [_between_basins(tables(f), k) for k in ("Road", "Dam", "Other")] == [True, False, False]


def test_a_plain_behind_a_levee_gives_its_water_back_to_the_river(tmp_path):
    """HEC's Muncie example again, now with the plain in 2D. It has no way out of its own and needs none: the levee and the ends of the cross sections tie it to the river in 1D."""
    import h5py
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case, Mesh, _edges

    n, cell = 20, 100.0  # a square of 20 by 20 cells with cells outside all around it that HEC-RAS adds
    at = [(cell * i, cell * j) for j in range(n) for i in range(n)]
    pairs = [(j * n + i, j * n + i + 1) for j in range(n) for i in range(n - 1)] + [(j * n + i, j * n + i + n) for j in range(n - 1) for i in range(n)]
    for j in range(n):
        for i in range(n):
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                if not (0 <= i + di < n and 0 <= j + dj < n):
                    at.append((cell * (i + 0.5 * di), cell * (j + 0.5 * dj)))
                    pairs.append((j * n + i, len(at) - 1))
    real = np.arange(len(at)) < n * n
    row = np.dtype([(k, "S32") for k in ("Connection", "Groupname", "US SA/2D", "DS SA/2D")])

    def seen(levee, river, rim=np.nan):
        with h5py.File(tmp_path / "one.hdf", "w") as f:
            if levee:
                f["Geometry/Structures/Attributes"] = np.array([(b"", b"", b"", b"Plain")], row)
                f["Geometry/Structures/Centerline Info"] = np.array([[0, 2, 0, 1]])
                f["Geometry/Structures/Centerline Points"] = np.array([[0.0, 0.0], [0.0, 1900.0]])
            if river:
                f["Geometry/River Edge Lines/Polyline Info"] = np.array([[0, 5, 0, 1]])
                f["Geometry/River Edge Lines/Polyline Points"] = np.array([[0.0, 0.0], [1900.0, 0.0], [1900.0, 1900.0], [0.0, 1900.0], [0.0, 0.0]])
            r = tables(f)
            m = Mesh.__new__(Mesh)
            m.at, m.fc, m.real, m.low, m.cell_ft, m.rim = np.array(at), np.array(pairs), real, np.zeros(len(at)), cell, np.full(len(at), rim)
            _edges(r, m, np.full(len(at), 3.0), "Plain")
        c = Case(kind="2d", t=np.arange(0.0, 6.01, 1 / 12))
        c.mesh.update(r.c.mesh, cells=n * n)
        c.ends["lines"] = []
        return r.c.mesh, {x.id for x in checks.examine(c)}

    mesh, found = seen(False, False)
    assert mesh["edge_wet"] == mesh["edge_cells"] == 4 * n - 4 and "tied" not in mesh and {"no_outlet", "mesh_narrow"} <= found
    mesh, found = seen(True, False)
    assert mesh["tied"] == 1 and 0 < mesh["edge_wet"] < 4 * n - 4 and "no_outlet" not in found
    mesh, found = seen(True, True)
    assert mesh["edge_cells"] == 0 and not {"no_outlet", "mesh_narrow"} & found
    # HEC's Bald Eagle example: cells 500 ft wide with the river in them, and the edge of the mesh up on the ridge beside it
    mesh, found = seen(False, False, rim=10.0)
    assert mesh["edge_wet"] == 0 and mesh["edge_cells"] == 4 * n - 4 and "mesh_narrow" not in found
    assert seen(False, False, rim=1.0)[0]["edge_deepest_ft"] == 2.0


def test_a_levee_between_two_basins_stands_on_no_river(tmp_path):
    """In HEC's example of the L40 levee the river of the model lies elsewhere, 40 ft lower. The levee's breach must not be measured by it."""
    import h5py
    import numpy as np

    from openeap.expert.case import Case, _above_the_reach
    from openeap.expert.signs import Look

    class File:
        def __init__(self, f):
            self.f = f

        def get(self, name):
            return self.f[name][:] if name in self.f else None

    row = np.dtype([(k, "S32") for k in ("River Name", "Reach Name", "US Type", "US Name")])
    with h5py.File(tmp_path / "one.hdf", "w") as f:
        f["Geometry/River Centerlines/Attributes"] = np.array([(b"Creek", b"Low", b"Storage Area", b"Pool"), (b"Creek", b"Lower", b"External", b"")], row)
        assert [_above_the_reach(File(f), k) for k in ("Creek Low 5000", "Creek Low", "Creek Lower", "Creek")] == ["Pool", "Pool", None, None]
    c = Case(kind="1d")
    c.along.update(path_s=np.arange(0.0, 5000.0, 500.0), path_bed=np.full(10, -32.0))
    assert Look(c).bed == -32.0
    c.mesh["apart"] = True
    assert np.isnan(Look(c).bed)


def test_a_breach_time_by_another_formula_of_hec_is_a_remark():
    """HEC's example of a dam break takes Von Thun and Gillette's time, 48 minutes at a dam where Froehlich (2008) gives 2.8 hours. HEC names both formulas and advises to compare them."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    def found(hours, curve=True):
        t = np.arange(0.0, 48.0, 0.1)
        c = Case(kind="1d", t=t)
        c.series.update(pool=np.where(t < 10.05, 667.0, 600.0), dam_flow=np.where(t < 10.05, 1000.0, 400000.0))
        c.dam.update(breach=True, name="Dam", bottom_width_ft=361.0, bottom_ft=585.0, left_slope=0.5, right_slope=0.5, breach_hr=10.0, formed_hr=hours, set={"hours": hours, "method": "own values"},
                     crest=[[0.0, 683.0], [5000.0, 683.0]])
        if curve:
            c.reservoir["curve"] = [[570.0, 0.0], [630.0, 60000.0], [690.0, 250000.0]]
        return next((f for f in checks.examine(c) if f.id in ("breach_fast", "breach_slow", "breach_formula")), None)

    one = found(0.8)
    assert one.id == "breach_formula" and one.severity == "note" and "Von Thun and Gillette (1990)" in one.says and "Froehlich (2008) gives 2" in one.says
    assert found(0.05).id == "breach_fast" and found(0.05).severity == "wrong" and "Von Thun" not in found(0.05).says and found(2.5) is None and found(20.0).id == "breach_slow"
    # where cross sections run through the reservoir its volume is not known, so no formula says how long the breach takes. A breach within seconds still gets its question
    fast = found(5 / 3600, curve=False)
    assert fast.id == "breach_fast" and fast.severity == "check" and "5 seconds" in fast.says and "concrete arch dam" in fast.says and found(0.8, curve=False) is None


def test_a_breach_that_opens_unevenly_is_seen():
    """HEC-RAS widens and deepens a breach at one pace, the larger of its width and its height over the formation time. In a 2D run whose interval adjusts itself it can lose steps of
    that and make them up at once."""
    import numpy as np

    share = opening_pace()[1]
    assert "breach_uneven" not in opening(100.0 * share)
    late = np.where(share < 1, 82.0 * share, 100.0)
    f = opening(late)["breach_uneven"]
    assert f.severity == "wrong" and "behind by up to 17%" in f.says and "then grows by 20.7 ft at once, 30 minutes after it began" in f.says  # the jump, not just any growth
    assert "breach_uneven" not in opening(np.minimum(12.0, 32.0 * share), final=12.0)  # a narrow breach has its full width early
    said = opening(np.where(share > 0, -9.7, 0.0), final=-9.7)  # side slopes wider than the whole breach
    assert said["breach_negative"].severity == "wrong" and "-9.7 ft" in said["breach_negative"].says and not {"breach_never", "breach_narrow"} & set(said)


def test_the_most_a_breach_can_give_is_worked_out_as_hec_ras_lets_a_breach_grow():
    """The flows are those of HEC-RAS 6.6 in runs of four real dams, with the pool and the part of the formation time they came at. The water below held nothing back there."""
    import numpy as np

    from openeap.expert.signs import level_pool

    def flow(pool, share, crest, bottom, width, slope, hole=None, beside=(0.0, 0.0)):
        """From a reservoir so large that it does not fall, with a breach that stops growing there."""
        return level_pool(np.array([[bottom, 0.0], [pool - 1, 9.9e8], [pool, 1e9]]), pool, bottom, width, slope, 0.3, 2.6, progress=[[0, 0], [1, share]], crest=crest, hole=hole, beside=beside)[0]

    # over the crest: the bottom is all the way down after 54% of the time, because the breach is wider than deep. The sides count from the start.
    assert flow(248.14, 0.399, 246.40, 210.40, 67.1, 1.0) == pytest.approx(19646, rel=0.01)
    assert flow(241.97, 0.632, 246.40, 210.40, 67.1, 1.0) == pytest.approx(31203, rel=0.01)
    assert flow(586.61, 0.511, 586.60, 552.60, 30.1, 1.0) == pytest.approx(5909, rel=0.01)  # deeper than wide: it widens at the pace of its depth
    assert flow(586.61, 0.511, 586.60, 552.60, 30.1, 1.0, beside=(4380.0, 580.0)) == pytest.approx(5909 + 4380, rel=0.01)  # with what goes over the rest of the dam
    # piping: a square hole that grows around its level, and the sides count for nothing until the roof has fallen in
    pipe = (733.94, 0.5)
    assert flow(747.49, 0.105, 752.80, 720.48, 37.6, 0.7, pipe) == pytest.approx(229, rel=0.02) and flow(746.87, 0.427, 752.80, 720.48, 37.6, 0.7, pipe) == pytest.approx(3727, rel=0.01)
    assert flow(584.28, 0.442, 586.60, 552.60, 14.6, 0.7, (568.55, 0.5)) == pytest.approx(3463, rel=0.02)  # as wide as its bottom may be
    # a whole breach, with the reservoir (acre-feet) running empty in it: HEC-RAS had 11,712 cfs after 0.153 hours
    lake = np.array([[552.6, 0.0], [565, 0.1], [570, 0.2], [575, 1.5], [578, 5.2], [580, 12.9], [582, 30.4], [583.5, 49.2], [584.6, 66.0], [590, 341.6]])
    peak, when = level_pool(lake, 584.6, 552.6, 14.6, 0.7, 0.15, 2.6, crest=586.6, hole=(568.55, 0.5))
    assert peak == pytest.approx(11712, rel=0.03) and when == pytest.approx(0.15, abs=0.01)
    drained = level_pool(lake, 584.6, 552.6, 14.6, 0.7, 0.15, 2.6, crest=586.6, hole=(568.55, 0.5), beside=(3000.0, 582.0))[0]
    assert drained < peak  # a spillway that flows from the start empties this small reservoir before the breach is formed
    assert np.isnan(level_pool(lake, 552.0, 552.6, 14.6, 0.7, 0.15, 2.6)[0]) and np.isnan(level_pool(None, 584.6, 552.6, 14.6, 0.7, 0.15, 2.6)[0])


def test_a_peak_that_the_reservoir_cannot_give_is_told():
    """A model may use HEC's largest coefficient for a breach, which gives more than the estimate's 2.6."""

    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    def says(own, **set_):
        c = Case(kind="2d", t=np.linspace(0, 5, 301))
        c.series.update(pool=np.full(301, 130.0), dam_flow=np.full(301, 1000.0))
        c.dam.update(breach=True, bottom_width_ft=50.0, breach_hr=1.0, set=set_)
        c.plan["si"] = set_.pop("si", False)
        return {f.id: f for f in checks.examine(c, {"peak.vs_own_breach": math.log(own), "breach.wanted": 1.0})}.get("peak_out_of_range")

    assert says(1.04, weir_coef=2.6) is None and says(1.25, weir_coef=3.2) is None and says(1.25) is None and says(1.25, weir_coef=1.77, si=True) is None
    f = says(1.12, weir_coef=2.6)
    assert f.severity == "check" and "is 12% more than this reservoir can push through this breach (893 cfs" in f.says
    assert says(1.6, weir_coef=2.6).severity == says(1.6, weir_coef=26.0).severity == "wrong"


def test_a_breach_without_a_bottom_is_told_only_where_the_dam_is_piping():
    """HEC-RAS lets water through the hole of a piping dam only over the breach's bottom width, whatever its side slopes."""
    share = opening_pace()[1]
    f = opening(2.0 * share, final=2.0, piping=True)["breach_no_bottom"]
    assert f.severity == "wrong" and "2.0 ft wide at its bottom, but 34.0 ft on average" in f.says and f.numbers["expected"] == pytest.approx(17.0)
    assert opening(8.0 * share, final=8.0, piping=True)["breach_no_bottom"].severity == "check"
    assert "breach_no_bottom" not in opening(8.0 * share, final=8.0, slope=0.3, piping=True)  # nearly half of the average width
    assert "breach_no_bottom" not in opening(2.0 * share, final=2.0, piping=False)  # when the dam is overtopped the side slopes count from the start


def test_a_breach_below_the_ground_beside_the_dam_is_told():
    """HEC-RAS 6.6 takes a breach in 2D that is lower than the ground of the cells there, says nothing, and lets out only what stands above that ground."""
    from types import SimpleNamespace as NS

    import numpy as np

    from openeap.expert import case, checks

    x = np.arange(25.0, 1000.0, 50.0)  # two rows of cells along the foot of a dam 1,000 ft long, the stream 700 ft from its left end
    ground = 100.0 + 0.05 * np.abs(x - 700.0)
    n, k = len(x), np.arange(len(x))

    def said(center, bottom=101.5, below=0.0, named=False):
        rows = [np.column_stack((x, np.full(n, y - below))) for y in (-25.0, -200.0, -5.0)]  # the last are the ghost cells that HEC-RAS puts on the edge of the mesh
        m = NS(at=np.vstack(rows), low=np.r_[ground, ground - 30.0, np.full(n, np.nan)], real=np.arange(3 * n) < 2 * n, fc=np.vstack([np.column_stack((k, k + n)), np.column_stack((k, k + 2 * n))]), cell_ft=50.0)
        r = NS(line=np.array([[0.0, 0.0], [1000.0, 0.0]]), ft=1.0, c=case.Case(kind="2d", t=np.linspace(0, 5, 301)))
        r.c.series.update(pool=np.full(301, 130.0), dam_flow=np.full(301, 1000.0))
        r.c.dam.update(breach=True, breach_hr=1.0, bottom_width_ft=60.0, bottom_ft=bottom, left_slope=1.0, right_slope=1.0, breach_center_ft=center, set={"width_ft": 60.0, "bottom_ft": bottom}, crest=[[0.0, 132.0], [1000.0, 132.0]])
        if named:  # HEC-RAS's own list of the cells below the dam, for a dam in the middle of a 2D area
            r.below = [(y - 25.0, y + 25.0, i + n) for i, y in enumerate(x)]
        case._at_breach(r, m, "Valley")
        return {f.id: f for f in checks.examine(r.c)}.get("breach_in_ground")

    assert said(700.0) is None and said(650.0) is None
    f = said(300.0)  # stationed from the wrong end
    assert f.severity == "wrong" and f.numbers["has"] == pytest.approx(118.75) and "17.2 ft higher" in f.says and "lies 375 ft along the dam from the middle of the breach" in f.says
    f = said(700.0, bottom=95.0)  # at the right place, but the ground there was not cut down
    assert f.severity == "wrong" and "wrong place" not in f.says
    assert said(700.0, below=180.0) is None and said(300.0, below=180.0).numbers["has"] == pytest.approx(118.75)  # a wide dam: the mesh begins far below its middle
    assert said(300.0, named=True) is None and said(300.0, bottom=80.0, named=True).numbers["has"] == pytest.approx(88.75)  # the cells that HEC-RAS names count, not those at the edge


def test_a_design_flood_with_the_wrong_time_step_is_told_from_another_flood():
    import numpy as np

    from openeap.expert import checks, signs
    from openeap.expert.case import Case

    ht = np.arange(0.0, 48.01, 0.25)
    storm = 100.0 + 9000.0 * np.exp(-((ht - 9.0) / 2.5) ** 2)  # HEC-HMS's flood into the reservoir; the run begins in its hour 6
    t = np.arange(0.0, 12.01, 0.05)

    def said(into):
        c = Case(kind="1d", t=t)
        c.series.update(pool_in=into, dam_flow=np.full(len(t), 500.0), pool=np.linspace(130.0, 131.0, len(t)))
        c.known = {"storm": {"t": ht.tolist(), "inflow": storm.tolist(), "outflow": (0.6 * storm).tolist(), "pool": np.full(len(ht), 131.0).tolist(), "start_hr": 6.0}}
        return {f.id: f for f in checks.examine(c) if f.id.startswith("inflow")}

    right = np.interp(6.0 + t, ht, storm)
    assert said(right) == {} and said(1.04 * right) == {} and said(right + 300.0) == {}  # the river's own flow may be added to it
    slow = said(np.interp(6.0 + t / 4.0, ht, storm))
    assert list(slow) == ["inflow_interval"] and slow["inflow_interval"].numbers["has"] == pytest.approx(4.0, rel=0.04) and "4 times as slowly" in slow["inflow_interval"].says
    fast = said(np.interp(6.0 + t * 3.0, ht, storm))
    assert list(fast) == ["inflow_interval"] and "3 times as fast" in fast["inflow_interval"].says
    other = said(0.3 * right)
    assert list(other) == ["inflow_other"] and other["inflow_other"].severity == "wrong"
    assert list(said(right / 35.3147)) == ["inflow_units"]
    assert np.isnan(signs.slower(t, right[::-1].copy(), ht - 6.0, storm))  # another flood altogether


def test_a_cross_section_with_a_typing_error_is_told():
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    def said(off, at=4, road=None):
        c = Case(kind="1d", t=np.linspace(0, 5, 301))
        s = np.arange(0.0, 5000.0, 500.0)
        bed = 100.0 - 0.004 * s + np.array([0, 0, 3.0, 0, 0, -4.0, 0, 0, 0, 0])  # a riffle and a pool, as rivers have them
        top = bed + 14.0
        bed[at] += off
        c.s = s[::3]  # not every section is measured: none of the odd ones
        c.along.update(path_s=s, path_bed=bed, path_top=top)
        c.mesh.update(path_rs=[f"{5000 - x:g}" for x in s], roads=[] if road is None else [{"rs": "x", "s_ft": road, "table_cfs": 0.0, "flow_cfs": 0.0, "step": None}])
        c.dam.update(crest=[[0.0, 130.0], [500.0, 130.0]])
        return {f.id: f for f in checks.examine(c)}.get("section_spike")

    assert said(0.0) is None and said(4.0) is None
    f = said(10.0)
    assert f.severity == "wrong" and "lies 8.0 ft higher than at both of its neighbours. It stands across the river like a dam" in f.says and f.numbers["has"] == pytest.approx(8.0)
    assert "(river station 3000)" in f.says and f.places[0].mile == pytest.approx(2000 / 5280, abs=0.001)
    assert "a farm road over a culvert" in f.says and "farm road" not in said(-30.0).says
    assert said(-30.0).severity == "check" and "climb out" in said(-30.0).says
    assert said(10.0, road=2050.0) is None and said(14.0, road=2050.0).numbers["has"] == pytest.approx(12.0)  # beside a road the bed is cut for the opening


def river(path, start, end, unit="Acre Feet", reaches=1):
    """A result file of a 1D finite volume run: three cells of one acre each, with this much water at the start and at the end. 2 acre-feet come in and 17 go out."""
    import h5py
    import numpy as np

    from openeap.hec import ras_read as R

    acre = 43560.0 if unit == "Acre Feet" else 1000.0
    with h5py.File(path, "w") as f:
        f[f"{R.SECTIONS}/Attributes"] = np.array([(b"Creek", f"reach {k % reaches}".encode(), b"%d" % (900 - k)) for k in range(3)], dtype=[("River", "S16"), ("Reach", "S16"), ("RS", "S8")])
        f[f"{R.SECTIONS}/Property Tables/Cell Info"] = np.array([[0, 3], [3, 2], [5, 2]])
        f[f"{R.SECTIONS}/Property Tables/Cell Value"] = np.array([[100, 0, acre], [104, 4 * acre, acre], [120, 20 * acre, acre], [90, 0, acre], [93, 3 * acre, acre], [80, 0, acre], [90, 10 * acre, acre]])
        f[f"{R.SERIES}/Cross Sections/Cells"] = np.array([[150, 100 + a, 90 + b, 80 + c, 70] for a, b, c in (start, (9, 9, 9), end)], dtype="float32")
        v = f.create_group(R.ACCOUNT)
        v.attrs.update({"Error": -2.5, "Error Percent": 6.25, "Volume Starting": 38.0, "Volume Ending": 20.5, "Total Boundary Flux of Water In": 2.0, "Total Boundary Flux of Water Out": 17.0, "Vol Accounting in": unit})
        v.create_group("Volume Accounting 1D").attrs.update({"Reach Start 1D": 33.0, "Reach Final 1D": 15.5, "SA Starting": 5.0, "SA Final": 5.0})
    return path


def test_the_volume_error_of_a_finite_volume_run_comes_from_the_cells_and_not_from_hec_ras_s_account(tmp_path):
    """At a small dam in Ohio HEC-RAS 6.6 named an error of 6.7% where the cells its solver works with had not lost a drop."""
    import h5py

    from openeap.expert import checks
    from openeap.expert.case import Case
    from openeap.hec.ras_read import volume_error

    def of(*args, **kw):
        with h5py.File(river(tmp_path / "x.hdf", *args, **kw), "r") as f:
            return volume_error(f)

    for unit in ("Acre Feet", "1000 m^3"):
        got = of((10, 10, 10), (5, 5, 5), unit=unit)
        assert got == pytest.approx((0.0, 0.0, 6.25), abs=1e-4)  # the second cell stands above the end of its table
        assert all(type(x) is float for x in got)  # a number of numpy's own kind could not be written into the results' YAML file
    lost, pct, said = of((10, 10, 10), (5, 3, 5))
    assert (lost, pct, said) == pytest.approx((-2.0, 100 * 2 / 37, 6.25), rel=1e-4)  # water that is really missing is told
    assert of((10, 10, 10), (5, 5, 5), reaches=2) == (-2.5, 6.25, 6.25)  # cells of several reaches are not told apart: HEC-RAS's own number then

    def says(own, hec):
        c = Case(kind="1d", t=opening_pace()[0])
        c.quality.update(volume_error_pct=own, volume_error_acft=1.0, volume_error_hec_pct=hec)
        return {f.id: f for f in checks.examine(c)}

    f = says(0.02, 6.7)["volume_account"]
    assert f.severity == "note" and "6.7%" in f.says and "nothing is missing" in f.says
    assert not {"volume_error", "volume_account"} & set(says(0.02, 0.5)) and "volume_error" in says(4.0, 6.7) and "volume_account" not in says(4.0, 6.7)


def test_a_reservoir_that_falls_less_in_a_step_than_its_tolerance_makes_water():
    """At four of the first eight dams of the second round the valley got 2 to 3% more water than the small reservoir lost. HEC-RAS had taken steps as solved that moved the pool by less than 0.02 ft."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    def says(tol, water=3.0):
        t = np.arange(0.0, 4.0, 1 / 30)
        q = np.where(t > 0.1, 8000.0 * np.exp(-(t - 0.1) / 0.3), 50.0)
        c = Case(kind="2d", t=t)
        c.series.update(dam_flow=q, pool=1463.0 - np.cumsum(q) / q.sum() * 17.0)
        c.plan.update(step_s=2.0, sa_tol_ft=tol)
        c.quality.update(volume_error_pct=water, volume_error_acft=8.8)
        return {f.id: f for f in checks.examine(c) if f.id in ("volume_error", "reservoir_tolerance")}

    one = says(0.02)
    assert list(one) == ["reservoir_tolerance"] and one["reservoir_tolerance"].severity == "check" and "0.02 ft off" in one["reservoir_tolerance"].says and "3.0% more or less water" in one["reservoir_tolerance"].says
    assert says(0.05, 1.5)["reservoir_tolerance"].severity == "note" and list(says(0.0001)) == ["volume_error"] and not says(0.02, 0.6)


def test_the_sections_above_the_dam_belong_to_the_reservoir(tmp_path):
    """OpenEAP takes their water off the storage area's curve. At a very small reservoir the curve alone then looked too small."""
    import h5py
    import numpy as np

    from openeap.expert.case import Reader, _above_the_dam

    def of(cells, si=1.0):
        path = tmp_path / "x.hdf"
        path.unlink(missing_ok=True)
        with h5py.File(path, "w") as f:
            g = "Geometry/Cross Sections"
            f[f"{g}/Attributes"] = np.array([(b"30", 20.0 / si), (b"10", 22.0 / si), (b"5", 0.0)], dtype=[("RS", "S8"), ("Len Channel", "f8")])
            box = np.array([[0, 50], [0, 10], [100, 10], [100, 50]]) / si  # 100 ft wide, its bed at 10 ft
            f[f"{g}/Station Elevation Info"], f[f"{g}/Station Elevation Values"] = np.array([[0, 4], [4, 4], [8, 4]]), np.vstack([box] * 3)
            if cells:  # as HEC-RAS 6.6 has them: from section to section, and a quarter of the length across the dam
                f[f"{g}/Property Tables/Cell Info"] = np.array([[0, 2], [2, 2], [4, 2]])
                f[f"{g}/Property Tables/Cell Value"] = np.array([[z / si, w * (z - 10) * 100 / si**3, w * 100 / si**2] for w in (20.0, 5.5, 5.5) for z in (10, 20)])
        with h5py.File(path, "r") as f:
            r = Reader(f, path)
            r.ft = si
            r.c.reservoir["curve"] = [[5, 0.0], [10, 1.0], [15, 2.0], [40, 9.0]]
            _above_the_dam(r, [0, 1])
            return np.array(r.c.reservoir["curve"])

    for si in (1.0, 1 / 0.3048):
        assert of(True, si)[:, 1] == pytest.approx([0.0, 1.0, 2.0 + 25.5 * 500 / 43560, 9.0 + 25.5 * 3000 / 43560], rel=1e-6)  # above the end of a cell's table the walls go on straight
        assert of(False, si)[:, 1] == pytest.approx([0.0, 1.0, 2.0 + 20 * 500 / 43560, 9.0 + 20 * 3000 / 43560], rel=1e-6)  # finite difference: from the sections themselves
    assert of(True)[:, 0].tolist() == [5, 10, 15, 40]


def test_reach_lengths_are_held_against_the_river_line_section_by_section(tmp_path):
    """The line in the model runs straight from section to section. Where a stream in Kansas winds, its lengths added up to 1.4 times that line, and nothing was wrong with them."""
    import h5py
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Reader, Way, _lengths

    n = 14
    x = np.cumsum(np.r_[0.0, np.full(n - 1, 500.0)])
    winds = np.r_[np.ones(6), 1.3, 1.5, 2.6, 2.4, 1.6, 1.3, 1.1]

    def of(times=1.0, one=None, across=(), si=1.0, cut=True, by_length=False, drawn=1.0, miles=False):
        path = tmp_path / "x.hdf"
        path.unlink(missing_ok=True)
        with h5py.File(path, "w") as f:
            g = "Geometry/River Centerlines"
            f[f"{g}/Attributes"] = np.array([(b"Stream", b"Below dam")], dtype=[("River Name", "S16"), ("Reach Name", "S16")])
            f[f"{g}/Polyline Info"], f[f"{g}/Polyline Points"] = np.array([[0, n + 1, 0, 1]]), np.column_stack([np.r_[-300.0, x], np.zeros(n + 1)]) / si * drawn
            if cut:
                g = "Geometry/Cross Sections"
                f[f"{g}/Polyline Info"] = np.column_stack([2 * np.arange(n), np.full(n, 2), np.arange(n), np.ones(n, int)])
                f[f"{g}/Polyline Points"] = np.column_stack([np.repeat(x, 2), np.tile([-400.0, 400.0], n)]) / si * drawn
        long = np.r_[np.diff(x) * winds * times, 0.0]
        if one:
            long[one[0]] = one[1]
        with h5py.File(path, "r") as f:
            r = Reader(f, path)
            r.ft = si
            rs = 9000.0 - np.r_[0.0, np.cumsum(long[:-1] if by_length else np.diff(x) * winds)] / (5280.0 if miles else 1.0)
            way = Way({("Stream", "Below dam"): 0.0}, [("Stream", "Below dam", str(n - k)) for k in range(n)], rs, np.r_[0.0, np.cumsum(long[:-1])])
            return _lengths(r, way, list(range(n)), long, np.isin(np.arange(n - 1), across), np.full(n, 800.0))

    for si in (1.0, 1 / 0.3048):
        m = of(si=si)
        assert m["length_off"] == pytest.approx(0.0, abs=0.01) and "length_odd" not in m and m["line_ft"] == pytest.approx(13 * 500)  # from the first section to the last
    for k in (3.2808, 0.5, 2.0):
        assert of(k)["length_off"] == pytest.approx(math.log(k), abs=0.01)
    assert of(one=(2, 60.0))["length_odd"] == ["12", 60, 500] and of(one=(2, 5000.0))["length_odd"] == ["12", 5000, 500]
    assert "length_odd" not in of(one=(2, 60.0), across=(2,)) and "length_odd" not in of(one=(2, 420.0))  # a road stands there; a few feet
    assert "length_odd" not in of(one=(2, 5000.0), by_length=True)  # a loop that nearly closes: the river stations name the same distance
    assert "length_off" not in of(cut=False)
    # on the Mississippi the river stations are river miles, the lengths fit them, and the line on the map is drawn roughly
    assert of(1.3, by_length=True, miles=True)["line_ft"] is None and "length_off" not in of(1.3, by_length=True)
    assert of(1.3)["length_off"] == pytest.approx(math.log(1.3), abs=0.01) and of(3.2808, by_length=True)["length_off"] == pytest.approx(1.188, abs=0.01)
    # HEC's own older examples are drawn between 0 and 1: a sketch, nothing to compare. A map in meters under a model in feet is a mistake and stays one
    m = of(drawn=1 / 4500)
    assert m == {"line_ft": None, "map_scale": pytest.approx(1 / 4500)} and of(drawn=0.3048)["length_off"] == pytest.approx(1.188, abs=0.01)

    says = lambda **m: {f.id: f for f in checks.examine(wave_1d(**{"length_off": 0.0, **m}))}.get("lengths_wrong")  # noqa: E731
    assert says() is None and says(length_off=0.1) is None
    f = says(length_off=math.log(3.2808), path_ft=49212.0, line_ft=15000.0)
    assert f.severity == "wrong" and "3.3 times as long as the river line" in f.says and "feet and meters" in f.says and f.numbers["expected"] == pytest.approx(15000, rel=1e-3)
    assert "only 50% as long" in says(length_off=math.log(0.5)).says
    f = says(length_odd=["12", 60, 500])
    assert f.severity == "wrong" and "river station 12" in f.says and "No river is shorter" in f.says and says(length_odd=["12", 5000, 500]).severity == "check"
    found = {f.id: f for f in checks.examine(wave_1d(line_ft=None, map_scale=1 / 4492))}
    assert "lengths_wrong" not in found and found["no_map"].severity == "note" and "about 4,500 times smaller" in found["no_map"].says


def test_a_section_stands_where_its_neighbors_put_it_and_stations_can_be_negative():
    """The lower end of HEC's Bald Eagle Creek has the river stations 1, -897 and -1867. Without the minus sign they stood between 1972 and 1559, and a sound reach length looked impossible."""
    import numpy as np

    from openeap.expert.case import _places, station

    assert [station(x) for x in ("5.39*", "-897", ".8*", b"81454", "RS 12.5", "", "dam")] == [5.39, -897.0, 0.8, 81454.0, 12.5, None, None]
    s = np.array([0.0, 500.0, 1000.0, 1500.0, 2000.0])
    assert _places([[10.0], [520.0], [900.0, 1015.0, 4000.0], [1530.0], [600.0, 2040.0]], s).tolist() == [10.0, 520.0, 1015.0, 1530.0, 2040.0]
    assert np.isnan(_places([[10.0], [520.0], [], [1530.0], [2040.0]], s)[2]) and _places([[5.0], [7.0, 9.0]], s[:2]).tolist() == [5.0, 7.0]


def test_the_time_step_of_a_slow_flood_goes_by_its_time_of_rise():
    """HEC's own examples route floods that rise for a day with steps of 5 minutes: 14 cells in a step, and a 288th of the rise. HEC asks for a twentieth on medium and large rivers."""
    import numpy as np

    from openeap.expert import checks

    def run(hours, step, breach=False):
        c = wave_1d(100.0)
        c.t = c.t * hours
        c.plan["step_s"] = step
        c.along["area"] = c.along["area"] / 2
        c.known["flood"] = "sdf" if breach else "sdf_no_breach"
        if breach:
            c.dam.update(breach=True, name="Dam", bottom_width_ft=40.0, formed_hr=1.0 * hours, breach_hr=0.0, set={"hours": 1.0 * hours})
        return {f.id: f for f in checks.examine(c)}.get("step_long")

    assert run(24.0, 300.0) is None  # rises for 18 hours
    assert run(1.0, 300.0).severity == "wrong" and "rises to its peak within 9 steps" in run(1.0, 300.0).says  # rises for 43 minutes
    assert run(24.0, 300.0, breach=True).severity == "wrong"  # behind a dam that fails HEC asks for a small step whatever the flood
    assert np.isfinite(run(1.0, 300.0).numbers["expected"])


def test_a_canals_long_step_is_told_by_how_few_steps_its_flow_rises_in():
    """HEC's canal example: steps of 15 minutes, no dam, and gates that let the flow rise within an hour. That smooths the wave, but the model stands."""
    from openeap.expert import checks

    def run(step):
        c = wave_1d(100.0)
        c.known = {}
        c.plan["step_s"] = step
        c.along["area"] = c.along["area"] / 2
        return {f.id: f for f in checks.examine(c)}.get("step_long")

    f = run(900.0)  # it rises for 43 minutes
    assert f.severity == "check" and "rises to its peak within" in f.says and f.numbers["expected"] < 180
    assert run(60.0) is None


def test_wide_banks_are_a_mistake_only_where_the_river_does_not_fill_them():
    """In HEC's own examples the sections of a large river end at its banks: the flood stays between them, and the river fills most of that width before it."""
    import numpy as np

    from openeap.expert import checks

    def run(channel, before, own=False):
        c = wave_1d()
        c.known = c.known if own else {}
        c.along["channel"] = np.full(len(c.s), channel)
        if before is not None:
            c.along["low_width"] = np.full(len(c.s), before)
        return {f.id: f for f in checks.examine(c)}.get("banks_wide")

    assert run(30.0, 20.0) is None and run(100.0, 85.0) is None
    f = run(100.0, 4.0)
    assert f.severity == "wrong" and "before the flood the river fills 4.0% of that" in f.says
    assert run(100.0, 0.5).says.count("less than 1%") == 1 and run(100.0, None).severity == "wrong"
    assert run(100.0, 60.0, own=True).severity == "wrong" and run(30.0, 20.0, own=True) is None  # OpenEAP's own model that starts in the middle of a storm: the stream is far narrower than that


def test_water_above_the_end_of_a_section_goes_over_a_lateral_structure(tmp_path):
    import h5py
    import numpy as np

    from openeap.expert.case import SERIES, Reader, _over_the_side

    path = tmp_path / "x.hdf"
    with h5py.File(path, "w") as f:
        kinds = [("Type", "S16"), ("River", "S16"), ("Reach", "S16"), ("RS", "S8"), ("LW HW Position", "i4")]
        f["Geometry/Structures/Attributes"] = np.array([(b"Lateral", b"Stream", b"Below dam", b"8.5", 3), (b"Lateral", b"Stream", b"Below dam", b"5.5", 0), (b"Lateral", b"Other", b"Below dam", b"3.5", 0),
                                                        (b"Bridge", b"Stream", b"Below dam", b"2.5", 0)], dtype=kinds)
        for name, beside in (("Stream Below dam 8.5", [b"9", b"8", b"7"]), ("Stream Below dam 5.5", [b"6", b"5"]), ("Other Below dam 3.5", [b"4", b"3"])):
            f[f"{SERIES}/Lateral Structures/{name}/HW TW Segments/Headwater River Stations"] = np.array(beside)
    with h5py.File(path, "r") as f:
        got = _over_the_side(Reader(f, path), [("Stream", "Below dam", str(k)) for k in range(9, 0, -1)])
    assert got[:, 1].tolist() == [True] * 3 + [False] * 6 and got[:, 0].tolist() == [False] * 3 + [True] * 2 + [False] * 4


def test_a_waiting_count_that_hec_ras_does_not_take_is_named_as_the_cause():
    """HEC-RAS 6.6 takes a number over 100 as 1 and says nothing."""
    import numpy as np

    share = opening_pace()[1]
    late = np.where(share < 1, 82.0 * share, 100.0)
    f = opening(late, double_after=120.0, doublings=3.0)
    assert f["double_count"].severity == "wrong" and "breach_uneven" not in f and "over 100 as 1" in f["double_count"].says and "behind by up to 17%" in f["double_count"].evidence[0]
    assert opening(100.0 * share, double_after=120.0)["double_count"].severity == "note"  # nothing came of it this time
    assert "double_count" not in opening(late, double_after=100.0) and "double_count" not in opening(late, double_after=500.0, doublings=0.0)
    f = opening(100.0 * share, courant_min=0.6, courant_max=1.0)["courant_pair"]
    assert f.numbers["expected"] == 0.4 and "0.6" in f.says
    assert "courant_pair" not in opening(100.0 * share, courant_min=0.4, courant_max=1.0)


def test_a_flood_of_two_or_three_cells_is_asked_about():
    """At two real dams such a flood came out 1.4 and 2.0 ft too low, against one of more cells."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    def across(width, cell=100.0, flood="sunny_day"):
        t = np.arange(0.0, 6.01, 1 / 12)
        c = Case(kind="2d", t=t)
        c.s = np.linspace(50.0, 10000.0, 21)
        c.along.update(width=np.full(21, float(width)))
        c.mesh.update(cell_ft=cell, cells=5000)
        c.known = {"flood": flood, "suggested": {"cell_ft": 100.0}}
        return {f.id: f for f in checks.examine(c)}

    f = across(250.0)["cells_coarse"]
    assert f.severity == "check" and "2.5 cells" in f.says and f.numbers["expected"] == pytest.approx(250 / 6, abs=0.1)
    assert across(140.0)["cells_coarse"].severity == "wrong" and "cells_coarse" not in across(320.0) and "cells_coarse" not in across(320.0, flood="sdf")


def test_width_and_pace_are_measured_only_where_the_dams_flood_goes_by():
    """A blocked road can hold all of the sunny-day flood back, and below it only the river's own trickle is left. A river can also run right beside the dam's stream."""
    import numpy as np

    from openeap.expert import signs
    from openeap.expert.case import Case

    def look(q_peak, width, late, river=0.0):
        t = np.arange(0.0, 12.01, 1 / 12)
        c = Case(kind="2d", t=t)
        c.s = np.linspace(200.0, 10200.0, 21)
        t_peak = [1.25 + s / 5.5 / 3600 for s in c.s[:21 - late]] + [11.0] * late  # the peak runs at 5.5 ft/s as far as the flood goes
        dam = 20.0 + 1000.0 * np.interp(t, [1.0, 1.2, 3.0], [0.0, 1.0, 0.0])
        c.series.update(dam_flow=dam, pool=np.interp(t, [1.0, 3.0], [130.0, 100.0]), breach_width=np.interp(t, [1.0, 1.5], [0.0, 60.0]))
        c.flow = np.full((len(t), 21), 20.0)
        c.along.update(q_peak=np.array(q_peak, float), width=np.array(width, float), t_peak=np.array(t_peak, float), area=np.array(q_peak, float) / 4.0, n=np.full(21, 0.05),
                       bed=100.0 - 0.005 * c.s, top=106.0 - 0.005 * c.s, side_peak=np.full(21, river))
        c.dam.update(breach=True, center_ft=250.0, bottom_ft=100.0, bottom_width_ft=60.0, formed_hr=0.5, t_breach=1.0)
        c.mesh.update(cell_ft=50.0, cells=5000)
        c.known = {"flood": "sunny_day"}
        return signs.signs(c)

    stopped = look([900.0] * 6 + [20.0] * 15, [300.0] * 6 + [15.0] * 15, 15)  # a road bank at the seventh place
    assert stopped["cells.across"] == pytest.approx(6.0) and stopped["travel.fps"] == pytest.approx(5.5)
    beside = look([900.0] * 6 + [9000.0] * 15, [300.0] * 6 + [3000.0] * 15, 15)  # a river nine times as large
    assert beside["cells.across"] == pytest.approx(6.0) and beside["travel.fps"] == pytest.approx(5.5)
    # in North Carolina a river with a larger flood of its own comes in at the foot of the dam: when it peaks says nothing about the pace of the dam's flood
    ours = [1000.0] * 21
    assert look(ours, [300.0] * 21, 0)["travel.fps"] == pytest.approx(5.5) and "travel.fps" not in look(ours, [300.0] * 21, 0, river=1400.0)


def test_the_crest_beside_a_long_spillway_is_not_taken_from_the_hillside():
    from openeap.expert.signs import crest_of

    # the spillway is longer than the dam, and the ground beside the breach (at 490 ft) stands 20 ft over the crest
    dam = [(0, 418.0), (480, 418.0), (480, 437.6), (485, 437.6), (485, 439.2), (740, 439.2), (740, 413.4), (1325, 413.4)]
    assert crest_of(dam, 490.0, 413.4) == (413.4, pytest.approx(418.0))
    assert crest_of([(0, 418.0), (485, 418.0), (485, 413.4), (1325, 413.4)], 240.0, 413.4) == (413.4, pytest.approx(418.0))
    # in Connecticut the line runs over the hillside for longer than over the dam (1,103 to 1,701 ft); a crest set too high is still seen
    line = lambda top: [(0, 674.7), (782, 674.7), (782, 675.4), (984, 675.4), (984, 669.4), (1103, 669.4), (1103, top), (1701, top), (1701, 639.4), (2731, 639.4), (2731, top), (2758, top)]  # noqa: E731
    assert crest_of(line(656.3), 1618.0, 639.4)[1] == pytest.approx(674.7) and crest_of(line(656.3), 1618.0, 639.4, 656.3) == (639.4, pytest.approx(656.3))
    assert crest_of(line(662.0), 1618.0, 639.4, 656.3)[1] == pytest.approx(662.0) and crest_of(line(650.0), 1618.0, 639.4, 656.3)[1] == pytest.approx(650.0)
    assert crest_of([(0, 515.0), (300, 515.0), (300, 501.5), (900, 501.5)], 600.0, crest=501.5) == (501.5, pytest.approx(501.5))  # no spillway: the lowest level is the crest


def test_a_run_ends_too_early_only_where_the_flood_is_still_near_its_highest():
    """In Iowa blocked roads held the whole flood. It kept its largest flow to where it stood still, long before the end of the run."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    t = np.arange(0.0, 12.01, 1 / 12)
    c = Case(kind="2d", t=t)
    c.s = np.linspace(50.0, 20000.0, 21)
    c.along.update(q_peak=np.linspace(9000.0, 8500.0, 21), t_peak=np.linspace(1.0, 5.0, 21))
    c.series.update(dam_flow=9000.0 * np.exp(-((t - 1.0) ** 2)))
    c.dam.update(breach=True)
    said = lambda when, share=0.97: {f.id for f in checks.examine(c, {"breach.wanted": 1.0, "run.peaks_at_end": 0.0, "run.last_share": share, "run.last_vs_dam": -0.1, "run.last_peak_when": when})}  # noqa: E731
    assert "run_short" in said(0.97) and "run_short" not in said(0.5)
    assert "run_short" not in said(0.87, share=0.84)  # in North Carolina the peak had passed the last place 80 minutes before the end, and a sixth of the flood was gone

    # the dam's flood is through, but a large side stream near the lower end has not peaked: the map would show too little water there
    from openeap.expert.signs import signs

    c.along.clear()
    c.series["pool"] = 100.0 - 8 * np.clip(t - 0.8, 0, 1)
    side = lambda peaks: 12000.0 * np.exp(-(((t - peaks) / 4) ** 2))  # noqa: E731
    for peaks, rising in ((14.0, True), (9.0, False)):
        c.flow = np.column_stack([9000.0 * np.exp(-((t - 1.0 - s / 5000) ** 2)) + (side(peaks) if s > 19500 else 0.0) for s in c.s])  # at the last place only
        c.level = 80.0 + (np.abs(c.flow) / 100.0) ** 0.6
        for storm in ("sdf", "sunny_day"):
            c.known = {"flood": storm}
            f = {x.id: x for x in checks.examine(c, {**signs(c), "breach.wanted": 0.0})}
            assert ("run_short" in f) == (rising and storm == "sdf"), (peaks, storm)
            if "run_short" in f:
                assert f["run_short"].severity == "check" and "still rising" in f["run_short"].says and "side streams" in f["run_short"].says


def test_a_flow_at_the_dam_that_is_not_what_the_pool_lost_is_told():
    """HEC-RAS wrote 29% too little at a dam in Pennsylvania, and up to 42% too much at one in Arkansas, because the flow jumped from one step to the next."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    t = np.arange(0.0, 5.01, 1 / 12)
    real = 20000.0 * np.exp(-(((t - 1.0) / 0.5) ** 2)) + 1000.0

    def said(shown):
        c = Case(kind="2d", t=t)
        c.series.update(dam_flow=shown, pool=np.linspace(130.0, 110.0, len(t)), pool_volume=3000.0 - np.cumsum(np.r_[0.0, (real[1:] + real[:-1]) / 2 * 300.0]) / 43560.0)
        c.dam.update(breach=True, breach_hr=0.0, bottom_width_ft=50.0, bottom_ft=100.0, left_slope=1.0, right_slope=1.0, formed_hr=0.5)
        return {f.id: f.severity for f in checks.examine(c)}.get("flow_flips")

    assert said(real) is None and said(0.97 * real) is None
    assert said(0.71 * real) == "check"  # always the low step
    assert said(np.where(np.arange(len(t)) % 2 == 0, 1.3, 0.7) * real) is not None  # high and low by turns: their average is right
    assert said(0.5 * real) == "wrong"


def test_a_flood_of_a_few_minutes_is_compared_on_the_finer_hydrograph(tmp_path):
    """A reservoir of 66 acre-feet in Arkansas ran out in five minutes, between two or three outputs for the maps. The sound run looked 6% off."""
    import h5py
    import numpy as np

    from openeap.expert import case, checks
    from openeap.expert.case import Case
    from openeap.hec.ras_read import HYDRO

    curve = np.array([[100.0, 0.0], [130.0, 66.0]])
    t = np.arange(0.0, 1.0001, 1 / 600)  # every 6 seconds
    real = np.where(t < 0.2, 0.0, np.where(t < 0.25, (t - 0.2) * 20 * 11000.0, 11000.0 * np.exp(-(t - 0.25) / 0.04)))
    pool = np.interp(66.0 - np.r_[0.0, np.cumsum((real[1:] + real[:-1]) / 2 * 6.0)] / 43560.0, curve[:, 1], curve[:, 0])

    def said(shown):
        with h5py.File(tmp_path / "a.hdf", "w") as f:
            f[f"{HYDRO}/Time"] = t / 24.0
            f[f"{HYDRO}/SA 2D Area Conn/Dam/Structure Variables"] = np.column_stack([shown, pool])
            f[f"{HYDRO}/SA 2D Area Conn/Dam/Structure Variables"].attrs["Variable_Unit"] = np.array([[b"Total Flow", b"cfs"], [b"Stage HW", b"ft"]])
            r = case.Reader(f)
            r.c = c = Case(kind="2d", t=t[::20])  # the maps: every 2 minutes
            case._often(r, "SA 2D Area Conn/Dam")
        s = c.series
        assert s["often_t"][1] == pytest.approx(30 / 3600) and len(s["often_mean"]) == len(s["often_t"]) - 1 and c.dam["often"]["peak_cfs"] == shown.max()
        s.update(dam_flow=shown[::20], pool=pool[::20], pool_volume=np.interp(pool[::20], *curve.T))
        c.reservoir["curve"] = curve.tolist()
        c.dam.update(breach=True, breach_hr=0.2, bottom_width_ft=50.0, bottom_ft=100.0, left_slope=1.0, right_slope=1.0, formed_hr=0.05)
        return checks.Exam(c).z, {f.id for f in checks.examine(c)}

    sound, quiet = said(real)
    assert sound["dam.flips"] < 0.01 and abs(sound["water.made_early"]) < 0.005 and "flow_flips" not in quiet
    more, asked = said(1.3 * real)
    assert 0.2 < more["dam.flips"] < 0.31 and more["water.made_early"] == pytest.approx(0.3, abs=0.01) and "flow_flips" in asked


def test_a_run_that_stops_while_the_breach_still_opens_is_told(tmp_path):
    """It is not a breach that opens too fast, and not a peak that is too high for the small breach which stands there at the end."""
    import h5py
    import numpy as np

    from openeap.expert import case, checks

    t = np.arange(0.0, 3.001, 1 / 30)  # the plan's breach starts after 2.76 hours and takes 26 minutes, and the run ends after 3 hours
    grown = np.clip((t - 2.76) / 0.43, 0.0, 1.0)
    width, bottom = grown * 67.1, np.where(grown > 0, np.maximum(250.4 - grown * 67.1, 210.4), np.nan)
    flow, pool = 7400.0 + 26000.0 * np.clip((t - 2.76) / 0.24, 0, 1) ** 1.5, 250.0 - 5.5 * np.clip((t - 2.76) / 0.24, 0, 1) ** 2
    (tmp_path / "a.p01").write_text("Breach Loc=                ,                ,        ,True,Dam             \nBreach Method= 0 \nBreach Geom=98.1,67.1,210.4,1,1,False,0.5,230.2,0.43,2.6\n"
                                    "Breach Start=True,250,,\nBreach Progression= 2 \n       0       0       1       1\n")
    with h5py.File(tmp_path / "a.p01.hdf", "w") as f:
        f.create_group("Plan Data/Plan Information").attrs["Plan Filename"] = "a.p01"
        f[f"{case.SERIES}/Time"] = t / 24.0
        g = f.create_group(f"{case.SERIES}/SA 2D Area Conn/Dam")
        for name, columns, values in (("Structure Variables", ("Total Flow", "Weir Flow", "Stage HW", "Stage TW"), (flow, flow, pool, pool - 25)),
                                      ("Breaching Variables", ("Stage HW", "Stage TW", "Bottom-Width", "Bottom-Elevation", "Left Side Slope", "Right Side Slope", "Breach Flow"),
                                       (pool, pool - 25, width, bottom, 1 + 0 * t, 1 + 0 * t, flow - 7400.0))):
            g[name] = np.column_stack(values)
            g[name].attrs["Variable_Unit"] = np.array([[c.encode(), b"-"] for c in columns])
        g["Breaching Variables"].attrs["Breach at Time (Days)"] = 2.76 / 24
        r = case.Reader(f, tmp_path / "a.p01.hdf")
        r.c = c = case.Case(kind="2d", t=t)
        case._dam(r)
    assert c.dam["cut_off"] and c.dam["bottom_width_ft"] == 67.1 and "formed_hr" not in c.dam
    found = {f.id: f for f in checks.examine(c)}
    assert found["run_short"].severity == "wrong" and "still opening" in found["run_short"].says and "26 minutes" in found["run_short"].says
    assert not {"breach_uneven", "peak_out_of_range", "breach_narrow"} & set(found)


def test_water_runs_back_into_a_reservoir_only_where_the_reservoir_rises():
    """With the water level on both sides of the breach the flow HEC-RAS writes down jumps from step to step. At a dam in Pennsylvania every output showed 500 to 2,600 cfs into a pool that went on falling."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    t = np.arange(0.0, 5.01, 1 / 12)
    out = 20000.0 * np.exp(-(((t - 1.0) / 0.5) ** 2))

    def said(real, shown):
        c = Case(kind="2d", t=t)
        c.series.update(dam_flow=shown, pool=np.linspace(130.0, 110.0, len(t)), pool_volume=3000.0 - np.cumsum(np.r_[0.0, (real[1:] + real[:-1]) / 2 * 300.0]) / 43560.0)
        c.dam.update(breach=True, breach_hr=0.0, bottom_width_ft=50.0, bottom_ft=100.0, left_slope=1.0, right_slope=1.0, formed_hr=0.5)
        return "flow_backwards" in {f.id for f in checks.examine(c)}

    back = np.where(t > 3, -2600.0, out)
    assert said(back, back)  # the pool rises with it
    assert not said(np.where(t > 3, 1500.0, out), back)


def test_a_dam_on_another_datum_than_the_ground_is_told_from_a_whole_model_on_another_datum():
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    levels, volumes = np.linspace(100.0, 136.0, 19), np.linspace(0.0, 1.0, 19) ** 3 * 1000.0

    def run(dam=0.0, pool=0.0, ground=0.0):
        t = np.arange(0.0, 6.01, 1 / 12)
        c = Case(kind="2d", t=t)
        c.series.update(pool=np.full(len(t), 125.0 + pool), tail=np.full(len(t), 101.0 + ground), dam_flow=np.full(len(t), 50.0))
        c.dam.update(breach=False, name="Dam", crest=[[0.0, 132.0 + dam], [500.0, 132.0 + dam]])
        c.s = np.linspace(50.0, 10000.0, 21)
        c.along.update(bed=100.0 + ground - 0.002 * c.s, path_s=c.s, path_bed=100.0 + ground - 0.002 * c.s)
        c.reservoir["curve"] = [[float(z + dam), float(v)] for z, v in zip(levels, volumes)]
        c.known = {"flood": "sunny_day", "dam": {"crest_ft": 132.0, "bed_ft": 100.0, "pool_ft": 125.0, "height_ft": 32.0}, "curve": [[float(z), float(v)] for z, v in zip(levels, volumes)]}
        return {f.id: f for f in checks.examine(c)}

    assert not {"datum_shift", "crest_low", "storage_datum"} & set(run())
    f = run(dam=-5.0, pool=-5.0)
    assert f["datum_shift"].severity == "wrong" and "5.0 ft lower" in f["datum_shift"].says and not {"crest_low", "pool_low", "storage_datum"} & set(f)
    f = run(dam=-5.0, pool=-2.6)  # water below the dam held the pool up: the storage curve still gives it away
    assert f["datum_shift"].severity == "wrong" and "storage curve" in f["datum_shift"].says and not {"crest_low", "storage_datum"} & set(f)
    f = run(dam=-5.0, pool=-5.0, ground=-5.0)
    assert f["datum_shift"].severity == "note" and "the flood is right all the same" in f["datum_shift"].says and not {"crest_low", "pool_low", "storage_datum"} & set(f)


def test_low_ground_below_a_high_dam_on_a_steep_stream_is_no_pit():
    """A 112 ft high dam in Pennsylvania: its toe lies 390 ft from the crest, the stream below falls 3 to 5 ft in 100, and the lidar shows the dam's foot 14 ft lower than the record."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    def run(lower=0.0, foot=None):
        t = np.arange(0.0, 6.01, 1 / 12)
        c = Case(kind="2d", t=t)
        c.series.update(pool=np.full(len(t), 1339.0), tail=np.full(len(t), 1223.0), dam_flow=np.full(len(t), 50.0))
        c.dam.update(breach=False, name="Dam", crest=[[0.0, 1369.5], [840.0, 1369.5]])
        c.s = np.linspace(0.0, 10000.0, 41)
        bed = np.interp(c.s, [0, 400, 2000, 10000], [1223.0, 1203.0, 1158.0, 1040.0]) - np.where(c.s < 600, lower, 0.0)
        c.along.update(bed=bed, path_s=c.s, path_bed=bed)
        c.known = {"flood": "sunny_day", "dam": {"crest_ft": 1369.5, "bed_ft": 1257.5, "pool_ft": 1339.0, "height_ft": 112.0, "foot_ft": foot}}
        return {f.id: f for f in checks.examine(c)}

    assert "ground_low" not in run(foot=1243.5)
    f = run(lower=20.0, foot=1243.5)["ground_low"]
    assert "lower than the ground the lidar shows at the dam's foot (1,243.5 ft)" in f.says
    assert "lower than the streambed in the project (1,257.5 ft)" in run(lower=20.0)["ground_low"].says


def wave_1d(gap=500.0, suggested=500.0, **mesh):
    """A flood that runs down 15,000 ft of an even valley, as a 1D model has it."""
    import numpy as np

    from openeap.expert.case import Case

    s = np.linspace(0, 15000, 31)
    t = np.arange(0.0, 4.01, 1 / 12)
    c = Case(kind="1d", t=t, s=s, flow=1000.0 * np.exp(-(((t[:, None] - 1.0 - s[None, :] / 30000) / 0.5) ** 2)) + 20.0)
    bed = 600.0 - 0.01 * s
    c.level = bed + 1.0 + c.flow / 1000
    c.series.update(dam_flow=c.flow[:, 0], pool=np.full(len(t), 630.0))
    c.mesh.update({"cell_ft": gap, "longest_gap_ft": gap, "path_ft": 15000.0, "line_ft": 15000.0, **mesh})
    a = np.ones(len(s))
    c.along.update(bed=bed, top=c.level.max(axis=0), q_peak=c.flow.max(axis=0), t_peak=t[c.flow.argmax(axis=0)], t_top=t[c.level.argmax(axis=0)], area=200.0 * a, width=100.0 * a, channel=30.0 * a, n=0.05 * a,
                   n_channel=0.04 * a, n_beside=0.08 * a, path_s=s, path_bed=bed, path_top=c.level.max(axis=0))
    c.known = {"flood": "sunny_day", "dam": {"crest_ft": 640.0, "bed_ft": 600.0, "height_ft": 40.0}, "suggested": {"spacing_ft": suggested}}
    return c


def test_sections_that_suit_the_largest_flood_are_not_asked_about_for_a_smaller_one():
    """Samuels' limit goes down with the depth. At a dam in Vermont a third of the distance changed the sunny-day flood's peaks by 2%."""
    from openeap.expert import checks

    def run(gap, suggested):
        return {f.id: f for f in checks.examine(wave_1d(gap, suggested))}.get("sections_sparse")

    f = run(500.0, 500.0)
    assert f.severity == "note" and "500 ft apart" in f.says and "names 30 ft" in f.says
    assert run(1500.0, 500.0).severity == "check" and run(500.0, None).severity == "check"  # three times as far apart as OpenEAP would have them; a model it knows nothing about


def test_a_stream_too_steep_for_1d_is_named_as_the_cause_of_the_swings():
    """Below a dam in New Hampshire the stream falls 135 ft within 600 ft. HEC gives 1 in 10 as the limit for 1D."""
    import numpy as np

    from openeap.expert import checks, fixes
    from openeap.expert.case import Case

    miles = np.array([0.0, 0.1, 0.2, 0.3, 0.41, 0.43, 0.45, 0.47, 0.49, 0.53, 0.7, 1.0, 1.5, 2.0, 2.5, 3.0])
    bed = np.array([613.0, 586.0, 556.0, 531.0, 518.7, 495.2, 467.1, 441.4, 426.8, 383.5, 383.0, 326.4, 326.3, 326.2, 326.0, 325.0])

    def run(steep=True, swings=False):
        t = np.arange(0.0, 4.01, 1 / 12)
        c = Case(kind="1d", t=t, s=miles * 5280)
        z = bed if steep else np.interp(miles, [0, 3], [613.0, 325.0])
        c.flow = 5000.0 * np.exp(-(((t[:, None] - 1.0 - miles[None, :] / 6) / 0.5) ** 2)) + 20.0
        if swings:
            c.flow[:, 8:11] += 2500.0 * (np.arange(len(t)) % 2)[:, None] * (t[:, None] > 0.5)
        c.level = z + 5.0 + c.flow / 1000
        c.series.update(dam_flow=c.flow[:, 0], pool=np.full(len(t), 640.0))
        c.dam.update(breach=False, name="Dam", crest=[[0.0, 650.0], [500.0, 650.0]])
        a = np.ones(len(miles))
        c.along.update(bed=z, top=c.level.max(axis=0), q_peak=c.flow.max(axis=0), t_peak=t[c.flow.argmax(axis=0)], t_top=t[c.level.argmax(axis=0)], area=900.0 * a, width=120.0 * a, n=0.05 * a, path_s=c.s, path_bed=z, path_top=c.level.max(axis=0))
        c.known = {"flood": "sdf_no_breach", "dam": {"crest_ft": 650.0, "bed_ft": 613.0, "height_ft": 37.0}}
        return {f.id: f for f in checks.examine(c)}

    assert "steep_1d" not in run(steep=False)
    f = run()["steep_1d"]
    assert f.severity == "note" and "Between 0.41 and 0.53 miles below the dam the stream falls 135 ft, 21 ft in every 100" in f.says
    got = run(swings=True)
    assert got["steep_1d"].severity == "check" and "swing there" in got["steep_1d"].says and not {"oscillation", "flow_jump_1d", "fast_flow_1d"} & set(got)
    assert got["steep_1d"].evidence and "oscillation" in run(steep=False, swings=True)
    assert "steep_1d" in fixes.WAYS


def test_a_wave_between_two_close_road_banks_is_no_error_of_the_computation():
    """In Indiana a flood went to and fro for a quarter of an hour between a blocked railroad and a blocked highway 700 ft apart."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    t, s = np.arange(0.0, 4.01, 1 / 12), np.arange(0.0, 15001.0, 500.0)

    def run(*roads):
        c = Case(kind="1d", t=t, s=s)
        bed = 600.0 - s / 500
        c.flow = 5000.0 * np.exp(-(((t[:, None] - 1.0 - s[None, :] / 30000) / 0.5) ** 2)) + 20.0
        c.flow[:, 14:16] += 2500.0 * (np.arange(len(t)) % 2)[:, None] * ((t > 0.5) & (t < 2.5))[:, None]  # at 7,000 and 7,500 ft
        c.level = bed + 5.0 + c.flow / 1000
        c.series.update(dam_flow=c.flow[:, 0], pool=np.full(len(t), 640.0))
        c.dam.update(breach=False, name="Dam", crest=[[0.0, 650.0], [500.0, 650.0]])
        a = np.ones(len(s))
        c.along.update(bed=bed, top=c.level.max(axis=0), q_peak=c.flow.max(axis=0), t_peak=t[c.flow.argmax(axis=0)], t_top=t[c.level.argmax(axis=0)], area=900.0 * a, width=120.0 * a, n=0.05 * a,
                       path_s=s, path_bed=bed, path_top=c.level.max(axis=0))
        c.mesh["roads"] = [{"rs": str(k), "s_ft": q, "table_cfs": 50000.0, "flow_cfs": 7000.0, "top_ft": 620.0, "step": None} for k, q in enumerate(roads)]
        c.known = {"flood": "sdf_no_breach", "dam": {"crest_ft": 650.0, "bed_ft": 600.0, "height_ft": 50.0}}
        return {f.id for f in checks.examine(c)}

    assert "oscillation" in run() and "oscillation" in run(6500.0) and "oscillation" in run(1000.0, 7500.0)  # one bank, or two far apart
    assert "oscillation" not in run(6500.0, 7500.0)


def test_a_larger_streams_flood_that_stops_the_dams_flood_for_an_hour_is_no_swing():
    """At a dam in Ohio the flood of a larger stream comes back up the valley. The dam's flood stops, runs backwards and goes on hours later, and the check for swings asked about it."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    t, s, one = np.arange(0.0, 12.01, 1 / 60), np.arange(0.0, 15001.0, 500.0), np.ones(31)

    def run(*waves, cfs_per_ft=1000.0, loss=None):
        c = Case(kind="1d", t=t, s=s)
        bed, hump = 600.0 - s / 500, lambda at, wide: np.exp(-(((t[:, None] - at - s[None, :] / 30000) / wide) ** 2))
        c.flow = 5000.0 * hump(3.0, 1.0) + 100.0
        for at, wide, much in waves:
            c.flow[:, 20:] += much * hump(at, wide)[:, 20:]
        c.level = bed + 5.0 + np.abs(c.flow) / cfs_per_ft
        c.series.update(dam_flow=c.flow[:, 0], pool=np.full(len(t), 640.0))
        c.dam.update(breach=False, name="Dam", crest=[[0.0, 650.0], [500.0, 650.0]])
        c.along.update(bed=bed, top=c.level.max(axis=0), q_peak=c.flow.max(axis=0), t_peak=t[c.flow.argmax(axis=0)], t_top=t[c.level.argmax(axis=0)], area=900.0 * one, width=120.0 * one, n=0.05 * one,
                       path_s=s, path_bed=bed, path_top=c.level.max(axis=0), **({} if loss is None else {"path_loss": loss}))
        c.known = {"flood": "sdf_no_breach", "dam": {"crest_ft": 650.0, "bed_ft": 600.0, "height_ft": 50.0}}
        return {f.id: f for f in checks.examine(c)}

    assert "oscillation" not in run((5.0, 0.5, -4000.0), (6.5, 0.5, 4000.0), (8.0, 0.5, -3000.0), (9.5, 0.5, 3000.0))
    quick = [(2.0 + 0.2 * k, 0.04, 2500.0) for k in range(10)]
    f = run(*quick)["oscillation"]
    assert "miles below the dam" in f.says and f.places[0].mile > 1.8 and "hardly touched" not in f.says  # the level there rocks by feet
    # above an open road across a plain in Illinois a loss coefficient was the cause, and the depths moved by inches
    at = np.arange(31) == int(np.abs(s - 5280 * f.places[0].mile).argmin())
    assert "up to 0.5" in run(*quick, loss=0.5 * at)["oscillation"].says and "Loss coefficients" not in run(*quick, loss=0.5 * np.roll(at, -5))["oscillation"].says
    says = run(*quick, cfs_per_ft=10000.0)["oscillation"].says
    assert "moves by 0." in says and "hardly touched" in says



def test_a_dam_that_lets_another_flow_through_than_its_formula_gives_is_named():
    """In New Hampshire HEC-RAS 6.6 let 135 cfs over a spillway for hours and wrote 555 beside it, what its own formula gives at that pool."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case, _passes

    t, s, one = np.arange(0.0, 12.01, 1 / 60), np.arange(0.0, 15001.0, 500.0), np.ones(31)
    flow = 800.0 * np.exp(-(((t - 3.0) / 1.0) ** 2)) + np.where(t > 3, 555.0, 150.0)

    def run(below):
        c = Case(kind="1d", t=t, s=s)
        bed = 600.0 - s / 500
        c.flow = np.tile(below[:, None], (1, 31))
        c.level = bed + 5.0 + c.flow / 1000
        c.series.update(dam_flow=flow, pool=np.full(len(t), 640.0))
        c.dam.update(breach=False, name="Dam", crest=[[0.0, 650.0], [500.0, 650.0]])
        c.along.update(bed=bed, top=c.level.max(axis=0), q_peak=c.flow.max(axis=0), t_peak=t[c.flow.argmax(axis=0)], t_top=t[c.level.argmax(axis=0)], area=900.0 * one, width=120.0 * one, n=0.05 * one,
                       path_s=s, path_bed=bed, path_top=c.level.max(axis=0))
        c.known = {"flood": "sdf_no_breach", "dam": {"crest_ft": 650.0, "bed_ft": 600.0, "height_ft": 50.0}}
        _passes(c, below)
        return c.dam.get("apart"), {f.id: f for f in checks.examine(c)}

    apart, found = run(np.where(t > 5.5, 135.0, flow))
    assert apart["hours"] == pytest.approx(6.5, abs=0.2) and apart["formula_cfs"] == pytest.approx(555, abs=5) and apart["passes_cfs"] == pytest.approx(135, abs=5)
    f = found["dam_flow_apart"]
    assert f.severity == "wrong" and "135 cfs" in f.says and "556 cfs" in f.says and "640.0 ft" in f.says and "oscillation" not in found
    assert not run(flow)[0] and not run(np.interp(t - 1 / 60, t, flow))[0]  # the river below is a minute behind
    assert not run(flow + 300.0 * (-1.0) ** np.arange(len(t)))[0]  # a flow that jumps from step to step: another check has it

def test_the_flood_runs_ahead_through_a_pond_and_nowhere_else():
    """In Iowa 1.6 miles of the valley fill up behind a blocked road. The water in there hardly moves, and the flood crosses it like a wave on a lake: that is no wrong travel time."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    s = np.linspace(0.0, 30000.0, 31)
    pond = s < 8500.0

    def run(times=1.0, slope=0.002, deep=16.0, beside=1.0):
        """The peak takes `times` as long as it should. beside: how many times as wide the water stands as it flows."""
        depth, speed = np.where(pond, deep, 8.0), np.where(pond, 0.4, 5.0)
        wave = np.where(pond, speed + np.sqrt(32.2 * depth), 5 / 3 * speed)
        arrives = 1.0 + times * np.concatenate([[0.0], np.cumsum(np.diff(s) / wave[1:])]) / 3600
        t = np.arange(0.0, arrives[-1] + 2.0, 1 / 60)
        q = 9000.0 * np.exp(-s / 60000.0)
        flow = 100.0 + q * np.exp(-(((t[:, None] - arrives) / 0.3) ** 2))
        c = Case(kind="1d", t=t, s=s, flow=flow, level=100 - slope * s + depth * (flow / flow.max(0)) ** 0.4)
        a = np.ones(len(s))
        c.series.update(pool=np.full(len(t), 130.0), dam_flow=flow[:, 0])
        c.dam.update(breach=True, name="Dam", bottom_width_ft=60.0)
        c.along.update(q_peak=flow.max(0), t_peak=t[flow.argmax(0)], t_top=t[flow.argmax(0)], bed=100 - slope * s, top=c.level.max(0), area=flow.max(0) / speed, width=beside * flow.max(0) / speed / depth, n=0.05 * a,
                       flow_area=flow.max(0) / speed, flow_width=flow.max(0) / speed / depth, path_s=s, path_bed=100 - slope * s, path_top=c.level.max(0))
        return {f.id: f for f in checks.examine(c)}

    assert "wave_speed" not in run() and "wave_speed" not in run(times=1.8)  # a flood that spreads out is a little slower than its wave
    assert "times as fast" in run(times=0.2)["wave_speed"].says  # faster than any wave: 42 ft/s in water 8 ft deep
    pond[:] = False
    assert "wave_speed" not in run(times=1.8) and "only 26% as fast" in run(times=4.0)["wave_speed"].says
    assert "wave_speed" not in run(times=4.0, beside=3.0)  # at a dam in Pennsylvania the ponds behind two blocked banks and the side valleys had to fill as well


def test_a_flood_at_the_start_that_is_not_real_is_seen():
    """HEC-RAS guesses the water at the start of a 1D run. In South Carolina it ran off with 90,000 cfs where the river carries 4,000, and the dam had not failed yet."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    t, s = np.arange(0.0, 12.01, 1 / 12), np.linspace(100.0, 20000.0, 21)
    miles = s / 5280
    flood = lambda at, high: high * np.exp(-(((t - at) / 0.4) ** 2))  # noqa: E731

    def run(wave, breaks=6.0, hours=0.3, backed_up=0.0):
        flow = np.stack([100.0 + flood(breaks + 0.2 * m, 9000.0 * np.exp(-0.2 * m)) for m in miles], axis=1)
        flow[:, 12:] += (wave * np.exp(-t / hours))[:, None]
        c = Case(kind="1d", t=t, s=s, flow=flow, level=100 - 0.002 * s + (flow / 100) ** 0.4 + backed_up * t[:, None])
        c.series.update(pool=np.full(len(t), 130.0), dam_flow=100.0 + flood(breaks, 9000.0))
        c.along.update(q_peak=flow.max(0), t_peak=t[flow.argmax(0)], bed=100 - 0.002 * s, top=108 - 0.002 * s, width=np.full(21, 400.0), channel=np.full(21, 50.0), n_beside=np.full(21, 0.08), n_channel=np.full(21, 0.04),
                       path_bed=100 - 0.002 * s)
        c.dam.update(breach=False, name="Dam")
        return {f.id: f for f in checks.examine(c)}

    assert not {"start_jump", "flow_jump_1d"} & set(run(0.0)) and "start_jump" not in run(700.0)  # small against the flood that follows
    f = run(6000.0)["start_jump"]
    assert f.severity == "wrong" and "2.28 miles" in f.says and "starts with 6,100 cfs and falls to" in f.says and "flow_jump_1d" not in run(6000.0)
    assert "start_jump" not in run(0.0, breaks=0.9)  # a dam that fails as the run starts is the flood itself
    assert "start_jump" not in run(6000.0, backed_up=8.0)  # the river further down rises and holds the water back: less flow, but a higher level


def test_the_flood_is_followed_down_the_river_where_the_2d_areas_only_lie_beside_it(tmp_path):
    """HEC's Bald Eagle example with several 2D areas: the river with the dam in it is in 1D, and the towns behind the levees are in 2D. The largest town was taken for the valley."""
    import h5py
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import SERIES, _left_out, _river_leads

    reach = np.dtype([(k, "S32") for k in ("River Name", "Reach Name", "US Type", "US Name", "DS Type", "DS Name")])

    def leads(up="External", down="External", dam=None, lines=0, sections=9):
        with h5py.File(tmp_path / "one.hdf", "w") as f:
            f["Geometry/Cross Sections/Attributes"] = np.array([(b"Creek", b"Lower")] * sections, [("River", "S16"), ("Reach", "S16")])
            f[f"{SERIES}/Cross Sections/Water Surface"] = np.zeros((2, sections))
            f["Geometry/River Centerlines/Attributes"] = np.array([(b"Creek", b"Lower", up.encode(), b"", down.encode(), b"")], reach)
            if lines:
                f["Geometry/Boundary Condition Lines/Attributes"] = np.array([(b"Out",)] * lines, [("Name", "S16")])
            for k in ("Town", "Plain"):
                f[f"{SERIES}/2D Flow Areas/{k}/Water Surface"] = np.zeros((2, 4))
            r = tables(f)
            r.f = f
            r.c.dam.update(dam or {})
            return _river_leads(r, ["Town", "Plain"]), _left_out(r, [("Creek", "Lower")]), _left_out(r, area="Town")

    assert leads() == (True, {"reaches": [], "areas": ["Plain", "Town"]}, {"reaches": ["Creek, Lower"], "areas": ["Plain"]})
    assert leads(dam={"where": "inline"}, lines=2)[0] and leads(up="2D Flow Area", lines=1)[0]  # the dam stands in it; or it takes over where a 2D area ends
    assert not leads(down="2D Flow Area", dam={"where": "inline"})[0] and not leads(lines=1)[0] and not leads(sections=3)[0]
    assert leads(dam={"where": "connection", "up": "Plain", "down": "Town"})[::2] == (False, {"reaches": ["Creek, Lower"], "areas": []})  # the reservoir itself is in 2D

    c = wave_1d()
    c.mesh.update(reach="Creek, Lower", left_out={"reaches": [], "areas": ["Town", "Plain"]})
    said = {f.id: f for f in checks.examine(c)}["part_unseen"]
    assert said.severity == "note" and "down the river reach Creek, Lower. They did not look at the 2D areas Town and Plain, which are in this run too." in said.says
    c.mesh["left_out"] = {"reaches": ["Mill Run, Upper"], "areas": []}
    assert "the river reach Mill Run, Upper, which is in this run too." in {f.id: f for f in checks.examine(c)}["part_unseen"].says


def test_the_flood_is_followed_through_a_junction_into_the_next_reach(tmp_path):
    """HEC's junction example: a creek joins a river, and the river parts further down. Models of larger valleys are made of such reaches, each with river stations of its own."""
    import h5py
    import numpy as np

    from openeap.expert.case import SERIES, Reader, _one

    path, reaches = tmp_path / "one.hdf", {  # river, reach: (upper end, lower end, feet to the junction above and below, river stations, flow)
        ("River", "Upper"): ("External", "", "Junction", "Fork", np.nan, 60.0, (3, 2, 1), 5000.0),
        ("Creek", "Creek"): ("External", "", "Junction", "Fork", np.nan, 40.0, (2, 1), 800.0),
        ("River", "Middle"): ("Junction", "Fork", "Junction", "Parting", 50.0, 30.0, (9, 8), 5800.0),
        ("River", "Left"): ("Junction", "Parting", "External", "", 20.0, np.nan, (4, 3), 1500.0),
        ("River", "Right"): ("Junction", "Parting", "External", "", 25.0, np.nan, (4, 3), 4300.0)}
    kinds = [(k, "S16") for k in ("River Name", "Reach Name", "US Type", "US Name", "DS Type", "DS Name")] + [("Junction to US XS", "f4"), ("DS XS to Junction", "f4")]
    sections = [(river, reach, rs, q) for (river, reach), v in reaches.items() for rs, q in zip(v[6], [v[7]] * 3)]
    with h5py.File(path, "w") as f:
        f["Geometry/River Centerlines/Attributes"] = np.array([(*k, *v[:6]) for k, v in reaches.items()], kinds)
        g, n = f.create_group("Geometry/Cross Sections"), len(sections)
        g["Attributes"] = np.array([(a, b, str(rs), 40.0, 60.0, 500.0) for a, b, rs, _ in sections], [("River", "S16"), ("Reach", "S16"), ("RS", "S8"), ("Left Bank", "f4"), ("Right Bank", "f4"), ("Len Channel", "f4")])
        g["Station Elevation Info"] = np.column_stack([4 * np.arange(n), np.full(n, 4)])
        g["Station Elevation Values"] = np.tile([[0.0, 30.0], [40.0, 10.0], [60.0, 10.0], [100.0, 30.0]], (n, 1))
        t = np.arange(5.0)
        f[f"{SERIES}/Cross Sections/Flow"] = np.array([q for *_, q in sections]) * np.array([0.1, 0.5, 1.0, 0.5, 0.1])[:, None]
        f[f"{SERIES}/Cross Sections/Water Surface"] = np.full((5, n), 15.0)
        r = Reader(f, path)
        r.c.t, r.c.dam = t, {"where": "inline", "name": "River Upper 2.5"}
        _one(r)
    c = r.c
    assert c.kind == "1d" and c.mesh["path_rs"] == ["2", "1", "9 of Middle", "8 of Middle", "4 of Right", "3 of Right"]  # below the dam, and the larger flow where the river parts
    assert c.along["path_s"].tolist() == pytest.approx([0.0, 500.0, 610.0, 1110.0, 1165.0, 1665.0]) and c.mesh["zero_lengths"] == 0
    assert c.mesh["reach"].endswith("River, Middle and on through River, Right") and c.mesh["left_out"]["reaches"] == ["Creek, Creek", "River, Left"]
    assert c.along["q_peak"].tolist() == [5000.0, 5000.0, 5800.0, 5800.0, 4300.0, 4300.0]
    assert c.along["side_peak"].tolist() == [0.0, 0.0, 800.0, 800.0, 800.0, 800.0]  # what the creek brings


def test_a_plan_that_closes_part_of_the_valley_is_not_for_an_action_plan(tmp_path):
    """HEC's example of a floodway study. Models made for flood insurance maps often hold such a plan beside the real one."""
    import h5py
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import read_ras

    def told(method, base):
        path = tmp_path / "one.hdf"
        with h5py.File(path, "w") as f:
            f.create_group("Plan Data/Plan Information")
            if method is not None:
                f["Plan Data/Encroachments/Attributes"] = np.array([(b"5.99", method), (b"5.95", method)], np.dtype([("RS", "S8"), ("Method", "i4")]))
                f["Plan Data/Encroachments"].attrs["Base Plan Filename"] = np.bytes_(base)
        c = wave_1d()
        c.plan = read_ras(path).plan
        c.mesh.update(edge_cells=31, edge_wet=12, edge_deepest_ft=3.0)
        return {x.id: x for x in checks.examine(c)}

    f = told(1, "Creek.p02")
    assert f["floodway"].severity == "wrong" and "at 2 cross sections" in f["floodway"].says and "in the plan Creek.p02" in f["floodway"].says and "sections_narrow" not in f
    assert "floodway" not in told(0, "") and "floodway" not in told(None, "") and "sections_narrow" in told(None, "")


def test_a_river_that_starts_with_another_flow_than_comes_in_is_told():
    """HEC's Muncie example starts with 1,000 cfs and gets 13,500 from the first step on. HEC asks for the same flow in both places."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.signs import Look, start_wave

    def run(starts, comes, most=0.0):
        c = wave_1d()
        c.flow = c.flow + most
        c.ends.update(starts_cfs=starts, comes_in_cfs=comes)
        return {f.id: f for f in checks.examine(c)}.get("start_step")

    f = run(100.0, 900.0)  # the flood's own peak is 1,020 cfs
    assert f.severity == "check" and "begins with a wave of its own" in f.says and f.numbers["expected"] == 900.0
    assert "begins with a drop of its own" in run(300.0, 100.0).says and run(300.0, 100.0).severity == "note"
    assert run(100.0, 100.0) is None and run(100.0, 160.0) is None and run(100.0, 160.0, most=5000.0) is None
    c = wave_1d()
    c.flow = np.linspace(100.0, 5000.0, len(c.t))[:, None] * np.ones(c.flow.shape[1])  # a river that only rises has no wave to begin with
    c.level = 600.0 + c.flow / 1000
    assert start_wave(Look(c), c).max() == 0.0


def test_a_run_that_starts_in_the_middle_of_a_storm_has_the_storms_own_flow_and_streams():
    """At a dam in Tennessee the run starts 11 hours into the storm, with 7,300 cfs in the river. In West Virginia a stream joins 0.09 miles below the end of the model, and HEC-RAS has its water too."""
    import numpy as np

    from openeap.expert.case import Case
    from openeap.expert.signs import signs

    t, s, ht = np.arange(0.0, 12.01, 0.1), np.linspace(100.0, 20000.0, 21), np.arange(0.0, 24.01, 0.5)
    storm = lambda h: 2000.0 + 20000.0 * np.exp(-(((h - 10.0) / 3.0) ** 2))  # noqa: E731

    def run(more=0.0, joins=(1.0,), mile=(1.0, 6.05)):
        flow = np.repeat((storm(t + 6.0) + more + 40000.0 * np.exp(-(((t - 6.0) / 0.4) ** 2)))[:, None], 21, axis=1)
        c = Case(kind="1d", t=t, s=s, flow=flow, level=100 - 0.002 * s + (flow / 100) ** 0.4)
        c.series.update(pool=np.full(len(t), 130.0), dam_flow=flow[:, 0], pool_in=storm(t + 6.0) + more, in_flow=sum(k * 0.2 * storm(t + 6.0) for k in joins))
        c.along.update(q_peak=flow.max(0), t_peak=t[flow.argmax(0)], bed=100 - 0.002 * s, top=108 - 0.002 * s, area=np.full(21, 4000.0), width=np.full(21, 400.0), n=np.full(21, 0.05))
        c.dam.update(breach=True, name="Dam", bottom_width_ft=60.0)
        q = storm(ht).tolist()
        c.known = {"flood": "sdf", "dam": {"height_ft": 30.0, "sqmi": 10.0}, "reach": {"modeled_mi": 6.0},
                   "storm": {"t": ht.tolist(), "inflow": q, "outflow": q, "pool": [120.0] * len(ht), "start_hr": 6.0, "sides": [{"mile": m, "mean_cfs": 5.0, "q": (0.2 * storm(ht)).tolist()} for m in mile]}}
        return signs(c)

    assert run()["flow.least_share"] == pytest.approx(0.0, abs=0.01) and run(9000.0)["flow.least_share"] == pytest.approx(0.15, abs=0.02)
    assert run()["sides.volume_vs_hms"] == 0.0 and run(joins=(1.0, 1.0))["sides.volume_vs_hms"] == pytest.approx(0.0, abs=0.01)  # the stream at the model's end can be in it or not
    assert run(joins=(2.0, 2.0))["sides.volume_vs_hms"] == pytest.approx(np.log(2), abs=0.01)
    assert run(joins=(0.5,))["sides.volume_vs_hms"] == pytest.approx(np.log(0.5), abs=0.01)
    assert run(joins=(2.0,), mile=(1.0, 4.0))["sides.volume_vs_hms"] == pytest.approx(0.0, abs=0.01) and run(joins=(1.0,), mile=(1.0, 4.0))["sides.volume_vs_hms"] == pytest.approx(np.log(0.5), abs=0.01)


def test_a_failure_that_still_matters_at_the_end_is_not_asked_about_at_a_large_river():
    """FEMA P-946 ends the study at a large river with room for the flood: no question there. Anywhere else the river of the model is too short."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    def ask(river=None, brings=9000.0):
        t, s = np.arange(4.0), np.array([0.0, 7000.0, 14256.0])
        runs = {}
        for sid, top, q in (("sdf", 6.0, 20000.0 + brings), ("sdf_no_breach", 0.0, 20000.0)):
            c = Case(kind="2d", t=t, s=s, flow=np.full((4, 3), q), level=np.full((4, 3), 100.0 + top), known={"flood": sid, "reach": {"large_river": river} if river else {}})
            c.along = {"bed": np.array([95.0, 92.0, 90.0]), "top": np.array([110.0, 105.0, 100.0]) + top, "q_peak": np.full(3, q)}
            runs[sid] = c
        return [f.id for f in checks.compare(runs)]

    river = {"name": "the Savannah River", "mile": 2.51, "end_mi": 2.7, "holds_cfs": 23000.0}
    assert ask() == ["river_too_short"] and ask(river) == []
    assert ask(river, brings=60000.0) == ["river_too_short"] and ask({**river, "mile": 5.0, "end_mi": 5.2}) == ["river_too_short"]


def test_a_bank_that_stops_the_flood_is_told_and_a_waterfall_is_not():
    """At a dam in Iowa a closed road half a mile down let 1 of 16,500 cfs past, and in Nebraska one 400 ft below the dam drowned the breach. Every run finished without a word."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    s = np.arange(0.0, 20001.0, 250.0)

    def ask(bank=10000.0, high=12.0, past=0.05, own=1.0, falls=0.0, steep=0.0, **known):
        top = 506.0 - 0.004 * s - falls * (s > bank) - steep * np.minimum(s, bank)
        top = np.where(s <= bank, np.maximum(top, np.interp(bank, s, top) + high), top)
        q = 20000.0 * np.interp(s, [bank - high / 0.004 - 250.0, bank, bank + 250.0], [1.0, (1.0 + past) / 2, past])
        c = Case(kind="2d", t=np.linspace(0, 5, 51), s=s, flow=np.tile(q, (51, 1)), level=np.tile(top, (51, 1)), known={"flood": "sunny_day", **known})
        c.along.update(path_s=s, path_bed=top - 6.0, path_top=top, top=top, bed=top - 6.0, q_peak=q)
        c.mesh.update(path=[[0.0, 0.0], [20000.0, 0.0]], path_at=[0.0, 20000.0])
        c.series.update(dam_flow=np.full(51, 20000.0), pool=np.full(51, 530.0))
        c.dam.update(breach=True, bottom_width_ft=50.0, breach_hr=1.0)
        return next(checks.flood_stopped(checks.Exam(c, {"peak.vs_own_breach": math.log(own), "breach.wanted": 1.0})), None)

    f = ask()
    assert f.severity == "check" and "stops most of this flood 1.89 miles below the dam: 20,000 cfs come to it and 1,000 cfs get past" in f.says and "hardly any flood" in f.says and "another dam" in f.says
    road = ask(reach={"roads": [0.4, 1.92]})
    assert "where a road crosses the river" in road.says and "another dam" not in road.says and road.numbers["mile"] == pytest.approx(1.89, abs=0.01) and (f.numbers["road"], road.numbers["road"]) == (0.0, 1.0)
    x = np.arange(0.0, 20001.0, 500.0)  # Minnesota: the flood runs straight down the valley, and the stream, along which the maps count the miles, winds a quarter longer
    winds = [[a, 375.0 * (i % 2), 625.0 * i / 5280] for i, a in enumerate(x)]
    road = ask(reach={"roads": [0.4, 2.39], "river": winds})
    assert "2.37 miles below the dam, where a road crosses the river" in road.says and road.numbers["mile"] == pytest.approx(2.367, abs=0.001) and road.places[0].mile == 2.367 and road.places[0].x == pytest.approx(10000.0)
    assert ask(high=0.0, past=1.0, falls=20.0) is None and ask(high=0.0, past=0.8, falls=20.0) is None and ask(past=0.8) is None  # a waterfall; a bank that the flood runs over
    assert ask(high=0.0, steep=0.05) is None  # Vermont: a small flood dies away on its way down a steep hollow, where the water falls at every step
    drowned = ask(bank=1000.0, past=0.9, own=0.7)
    assert "holds this flood back 0.19 miles" in drowned.says and "stands against the dam, so the breach lets out 20,000 cfs at most, where 28,600 cfs would come" in drowned.says
    assert ask(bank=1000.0, past=0.9) is None and ask(bank=6000.0, past=0.9, own=0.7) is None


def test_a_lone_high_cell_counts_inside_the_mesh_not_at_its_edge():
    """A fine mesh along a river in Indiana ended on a bluff. The cells there have one or two neighbors, all of them on the valley floor 37 ft below, and that is no error of the terrain."""
    from types import SimpleNamespace

    import numpy as np

    from openeap.expert import case

    n = 12
    at = np.array([(50.0 * i, 50.0 * j) for i in range(n) for j in range(n)])
    border = [k for k, (x, y) in enumerate(at) if x in (0, 550) or y in (0, 550)]
    inner = [(k, k + d) for k in range(n * n) for d in (1, n) if (d == n or (k + 1) % n) and k + d < n * n]
    low = 100.0 + 0.01 * at[:, 0]

    def spike(cell: int) -> tuple[float, float]:
        z = low.copy()
        z[cell] += 40.0
        r = SimpleNamespace(ft=1.0, c=SimpleNamespace(mesh={}))
        m = SimpleNamespace(at=np.vstack([at, at[border]]), real=np.r_[np.ones(n * n, bool), np.zeros(len(border), bool)], low=np.r_[z, z[border]], size=np.full(n * n + len(border), 2500.0), cell_ft=50.0,
                            fc=np.array(inner + [(k, n * n + i) for i, k in enumerate(border)]), inner=np.r_[np.ones(len(inner), bool), np.zeros(len(border), bool)])
        case._hollows(r, m, np.ones(len(m.at), bool))
        return r.c.mesh["spike_ft"], r.c.mesh["small_hollow_ft"]

    assert spike(5 * n + 5)[0] == pytest.approx(39.5, abs=0.6)
    assert spike(0)[0] < 1 and spike(5)[0] < 1


def test_results_that_are_older_than_the_model_beside_them_are_told(tmp_path):
    """HEC-RAS finishes, somebody changes the breach or the inflow in it, and the old results stay beside the new model without a word."""
    import h5py

    from openeap.expert import case, checks

    side = "2D: Valley BCLine: Side 1"
    plan = ("Plan Title=Sunny day\r\nSimulation Date=01JAN2030,0000,01JAN2030,0600\r\nComputation Interval=5SEC\r\nBreach Loc=                ,                ,        ,True,Dam             \r\n"
            "Breach Method= 0 \r\nBreach Geom=98.1,60,210.4,1,1,False,0.5,230.2,0.43,2.6\r\nBreach Start=True,250,,\r\n")
    flow = ("Initial Storage Elev=Reservoir       ,330.00\r\nBoundary Location=                ,                ,        ,        ,                ,Valley          ,                ,Side 1             \r\n"
            "Interval=1HOUR\r\nFlow Hydrograph= 7 \r\n     200     300     900     500     300     250     200\r\nUse DSS=False\r\n"
            "Boundary Location=                ,                ,        ,        ,                ,Valley          ,                ,Outlet             \r\nFriction Slope=0.004,0\r\n")
    with h5py.File(tmp_path / "a.p01.hdf", "w") as f:
        a = f.create_group("Plan Data/Plan Information").attrs
        for k, v in {"Plan Filename": "a.p01", "Flow Filename": "a.u01", "Geometry Filename": "a.g01", "Simulation Start Time": "01Jan2030 00:00:00", "Simulation End Time": "01Jan2030 06:00:00",
                     "Computation Time Step Base": "5SEC"}.items():
            a[k] = v.encode()
        f["Plan Data/Breach Data/Names"], f["Plan Data/Breach Data/Bottom Widths"], f["Plan Data/Breach Data/Side Slopes"] = [b"Connection|Dam"], [60.0], [[1.0, 1.0]]
        start, drives = "Event Conditions/Unsteady/Initial Conditions", "Event Conditions/Unsteady/Boundary Conditions"
        f[f"{start}/Storage Area Names"], f[f"{start}/Storage Area Elevations"] = [b"Reservoir       "], [330.0]
        f[f"{drives}/Flow Hydrographs/{side}"] = [[h / 24, q] for h, q in enumerate((200, 300, 900, 500, 300, 250, 200))]
        f[f"{drives}/Normal Depths/2D: Valley BCLine: Outlet"] = [0.004]
        f.create_group("Geometry").attrs["Geometry Time"] = b"24Dec2026 06:20:42"

    def said(plan=plan, flow=flow, saved="24Dec2026 06:20:42"):
        for name, words in (("a.p01", plan), ("a.u01", flow)):
            (tmp_path / name).write_bytes(words.encode())
        with h5py.File(tmp_path / "a.g01.hdf", "w") as g:
            g.create_group("Geometry").attrs["Geometry Time"] = saved.encode()
        with h5py.File(tmp_path / "a.p01.hdf", "r") as f:
            r = case.Reader(f, tmp_path / "a.p01.hdf")
            case._since(r)
        found = [x for x in checks.newer_model(checks.Exam(r.c))]
        return r.c.plan["changed"], found[0] if found else None

    assert said() == ([], None)
    for old, new, words in (("01JAN2030,0600", "01JAN2030,0200", "the length of the run (6 hours in the results, 2 now)"), ("5SEC", "20SEC", "the computation interval (5 s in the results, 20 s now)"),
                            ("98.1,60,", "98.1,160,", "the bottom width of the breach (60 ft in the results, 160 ft now)"), (",1,1,False", ",0.5,0.5,False", "the side slope of the breach (1 in the results, 0.5 now)")):
        assert said(plan=plan.replace(old, new))[0] == [words]
    for old, new, words in (("330.00", "334.50", "the level that Reservoir starts at (330 ft in the results, 334.5 ft now)"), ("0.004,0", "0.04,0", "the slope at Outlet (0.004 in the results, 0.04 now)"),
                            ("     900", "    9000", "the flow at Side 1 (up to 900 cfs in the results, 9,000 now)"), ("     500     300", "     800     800", "the hydrograph at Side 1")):
        assert said(flow=flow.replace(old, new))[0] == [words]
    other, finding = said(plan.replace("5SEC", "20SEC"), flow.replace("330.00", "331"), "24Dec2026 09:05:00")
    assert len(other) == 2 and finding.severity == "wrong" and "; and the geometry. Run the plan again" in finding.says
    other, finding = said(saved="24Dec2026 09:05:00")
    assert not other and finding.severity == "check" and "Dec 24, 2026, 09:05" in finding.says
    assert said(flow=flow.replace("Use DSS=False", "Use DSS=True").replace("     900", "    9000")) == ([], None)  # then the hydrograph stands in another file
    for f in ("a.p01", "a.u01", "a.g01.hdf"):
        (tmp_path / f).unlink()
    with h5py.File(tmp_path / "a.p01.hdf", "r") as f:  # the result alone
        r = case.Reader(f, tmp_path / "a.p01.hdf")
        case._since(r)
    assert r.c.plan["changed"] == [] and r.c.plan["geometry_saved"] is None
