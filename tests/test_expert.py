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
        assert p.of in ("ras", "hms", "dam", "list") and (p.says or not p.loud), p.id  # at a few, such as hms_reach_odd, a check looks for it and HEC may say it too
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


@pytest.mark.parametrize("words", ["forrtl: severe (24): end-of-file during read, unit 9999", "'wmic' is not recognized as an internal or external command,\noperable program or batch file."])
def test_a_windows_11_without_wmic_is_named(words):
    f = messages.explain(words + "\nHEC-RAS did not finish the plan: it wrote no results.", "ras")[0]
    assert (f.id, f.severity) == ("ras_no_wmic", "stops") and "6.0 to 6.6" in f.says


def test_a_run_that_worked_says_nothing_that_stops_it():
    for case in REAL:
        if not case["means"]:
            assert [f.id for f in messages.read(case["words"], case["of"]) if f.severity == "stops"] == [], case["case"]


def test_a_refusal_that_nobody_has_written_down_is_quoted(tmp_path):
    """HEC-RAS 6.2 refused Norbeck Rd / State Hwy 28 as the name of a connection. OpenEAP 0.12.0 said that it had closed without a message."""
    plan = tmp_path / "openeap.p01.data_errors.txt"
    odd = lambda said: (plan.write_bytes(said.encode()), messages.explain(ras_run.words(tmp_path / "openeap.prj", 1) + "\nit wrote no results."))[1]  # noqa: E731
    f, = odd("SA/2D Connection: 13 E West Hwy\r\n    the connection stands on its head.\r\n")
    assert (f.id, f.severity) == ("ras_refused", "stops") and "13 E West Hwy the connection stands on its head" in f.says
    f, = odd("SA/2D Connection: 13 E West Hwy / \r\nthe connection name has fore slashes(/) in it.\r\nSA/2D Connection: 3 Norbeck Rd / S\r\nthe connection name has fore slashes(/) in it.\r\n")
    assert f.id == "ras_name_slash" and "“13 E West Hwy /”" in f.says.replace('"', "“", 1).replace('"', "”", 1) and "3 Norbeck Rd / S" in f.says
    plan.unlink()
    assert messages.explain(ras_run.words(tmp_path / "openeap.prj", 1) + "\nit wrote no results.")[0].id == "ras_no_results"


def test_a_flood_that_passes_the_end_of_a_bridges_table_is_told_with_its_place():
    """HEC-RAS 6.6 below a dam in Lexington, Kentucky, on FEMA's own bridges."""
    said = ("*****  Warning!  Extrapolated above/beyond Rating Curve (Bridge/Culvert/etc.)  *****\r\n(The extrapolation may have been caused by model instability)\r\n"
            "At River   River      Reach   Below dam      R.S.   30196\r\n\r\nUnsteady Went Unstable\r\n")
    f = messages.explain(said, "ras")[0]
    assert f.id == "ras_unstable" and "the bridge or culvert at river station 30196" in f.says and any("HTab" in x for x in f.problem.fix)


def test_a_finished_run_whose_own_tables_failed_gets_a_note_and_no_question(tmp_path):
    """HEC-RAS 6.2 at Lake Needwood, Maryland: all floods were there, and beside two plans stood a file with an error."""
    from openeap.expert import checks
    from openeap.expert.case import Case

    said = ("Error running the unsteady post processor\r\nError Message: Error reading dss pathname: /RIVER BELOW DAM/77109 INL STRUCT/STAGE-HW//20SEC/DESIGN FLOOD BREACH/\r\n")
    f, = checks.told(checks.Exam(Case(kind="1d", finished=True, messages="Finished Unsteady Flow Simulation\n" + said), {}))
    assert (f.id, f.severity) == ("ras_own_tables", "note") and "77109 INL STRUCT/STAGE-HW" in f.says and "HEC-RAS computed the flood" in f.says
    assert not list(checks.told(checks.Exam(Case(kind="1d", finished=True, messages="Finished Unsteady Flow Simulation\nWARNING: anything"), {})))
    (tmp_path / "openeap.p01.PostProcessError.txt").write_bytes(said.encode())
    (tmp_path / "openeap.p01").write_text("Plan Title=Design flood breach")
    assert "STAGE-HW" in ras_run.words(tmp_path / "openeap.prj", 1)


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


@pytest.mark.parametrize("beach, wrong", [(5.0, True), (1.0, False)])
def test_ground_above_the_given_level_shuts_the_downstream_end(tmp_path, beach, wrong):
    """HEC-RAS 6.6 let nothing out over the beach of a bay in Rhode Island that stands higher than the sea's level at the model's edge, and the valley behind it filled up."""
    import h5py
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case, Mesh, _shut

    n, wide = 10, 100.0  # ten cells along the shore, the creek in one of them, and the cells outside that HEC-RAS adds
    m = Mesh.__new__(Mesh)
    m.fc, m.real, m.length = np.column_stack([np.arange(n), np.arange(n) + n]), np.arange(2 * n) < n, np.full(n, wide)
    ground = np.full(n, beach, "f4")
    ground[4] = -0.5
    base = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/2D Flow Areas/Valley/Boundary Conditions"
    with h5py.File(tmp_path / "one.hdf", "w") as f:
        f["Geometry/Boundary Condition Lines/Attributes"] = np.array([(b"Outlet", b"Valley", b"External")], [("Name", "S32"), ("SA-2D", "S16"), ("Type", "S8")])
        f["Geometry/Boundary Condition Lines/External Faces"] = np.array([(0, i) for i in range(n)], [("BC Line ID", "i4"), ("Face Index", "i4")])
        f["Geometry/2D Flow Areas/Valley/Faces Minimum Elevation"] = ground
        f[f"{base}/Outlet"] = np.column_stack([np.full(5, 1.8), np.arange(5.0)])
        f["Event Conditions/Unsteady/Boundary Conditions/Stage Hydrographs/2D: Valley BCLine: Outlet"] = np.zeros((2, 2))
        r = tables(f)
        r.f = f
        _shut(r, m, np.r_[np.full(n, 12.0), np.full(n, 1.8)], "Valley")
    shut = r.c.ends.get("shut")
    if not wrong:
        assert shut is None
        return
    assert (shut["line"], shut["level_ft"], shut["shut_ft"], shut["of_ft"]) == ("Outlet", pytest.approx(1.8), 900.0, 1000.0) and shut["share"] > 0.7 and shut["deep_ft"] == pytest.approx(7.0)
    c = Case(kind="2d", t=np.arange(0.0, 6.01, 1 / 12))
    c.ends |= {"shut": shut, "lines": [{"name": "Outlet", "kind": "stage hydrograph", "acft": 5.0}, {"name": "Outlet 2", "kind": "normal depth", "acft": 0.0}], "outlet": {"name": "Outlet", "kind": "stage hydrograph"},
               "normal_depth_slopes": [0.017]}
    f = next(x for x in checks.examine(c) if x.id == "outlet_shut")
    assert f.severity == "wrong" and "900 of the 1,000 ft of it that the flood reaches" in f.says and "7.0 ft deep" in f.says and not math.isfinite(checks.Exam(c)("outlet.slope")) and checks.Exam(c)("outlet.given") == 1.0


@pytest.mark.parametrize("kind, given", [("Stage Hydrographs", True), ("Rating Curves", True), ("Normal Depths", False)])
def test_what_stands_at_the_lower_end_of_a_1d_river(tmp_path, kind, given):
    from types import SimpleNamespace

    import h5py
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case, Reader, _ends

    drives = "Event Conditions/Unsteady/Boundary Conditions"
    with h5py.File(tmp_path / "x.p01.hdf", "w") as f:
        for group, rs, v in (("Flow Hydrographs", "9000", np.zeros((2, 2))), (kind, "1", [0.004] if kind == "Normal Depths" else np.zeros((2, 2)))):
            x = f.create_dataset(f"{drives}/{group}/River: River  Reach: Below dam  RS: {rs}", data=v)
            x.attrs.update({"River": b"River", "Reach": b"Below dam", "RS": rs.encode()})
        r = Reader(f, tmp_path / "x.p01.hdf")
        r.c = Case(kind="1d", t=np.arange(0.0, 6.01, 1 / 12))
        r.river = SimpleNamespace(way=SimpleNamespace(sections=[("River", "Below dam", "9000"), ("River", "Below dam", "1")]))
        _ends(r)
    assert r.c.ends["outlet"]["kind"] == {"Stage Hydrographs": "stage hydrograph", "Rating Curves": "rating curve", "Normal Depths": "normal depth"}[kind]
    assert (checks.Exam(r.c)("outlet.given") == 1.0) == given


@pytest.mark.parametrize("edge, deepest, asks", [(13, 19.1, True), (13, 14.7, True), (13, 12.0, False), (7, 19.1, False), (28, 6.5, True)])
def test_a_flood_that_runs_along_the_edge_of_its_mesh(edge, deepest, asks):
    """At a dam in West Virginia a mesh made too narrow had water at 7% of its edge only, but as deep as the flood itself: 2 to 3 ft too high and 1.6 times too much flow further down."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    c = Case(kind="2d", t=np.arange(0.0, 6.01, 1 / 12))
    c.mesh.update(cells=2290, cell_ft=75.0, edge_cells=175, edge_wet=edge, edge_deepest_ft=deepest)
    bed = np.linspace(600.0, 560.0, 25)
    c.along.update(bed=bed, top=bed + 17.6)
    said = [x.says for x in checks.examine(c) if x.id == "mesh_narrow"]
    assert bool(said) == asks and (not said or ("as deep as the flood itself" in said[0]) == (deepest > 14))


def test_a_breach_that_leaves_much_of_a_low_pool_in_the_reservoir():
    """In Oklahoma a breach that stopped 6 ft above the streambed spared a sixth of the dam's height. But the pool stood only 17 ft deep there, and the sunny-day flood lost a third of its peak."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    def run(bottom, pool):
        t = np.arange(0.0, 6.0, 0.02)
        c = Case(kind="1d", t=t)
        c.series.update(pool=np.where(t > 1.0, bottom, pool), dam_flow=np.where(t > 1.0, 3000.0, 10.0))
        c.dam.update(breach=True, name="Dam", bottom_width_ft=40.0, bottom_ft=bottom, left_slope=0.7, right_slope=0.7, breach_hr=1.0, formed_hr=0.4, crest=[[0.0, 138.0], [900.0, 138.0]],
                     set={"hours": 0.4, "method": "own values", "piping": True})
        c.reservoir["curve"] = [[100.0, 0.0], [116.6, 150.0], [138.0, 1400.0]]
        c.known = {"flood": "sunny_day", "dam": {"height_ft": 38.0, "crest_ft": 138.0, "bed_ft": 100.0, "pool_ft": pool}}
        return {f.id: f for f in checks.examine(c)}.get("breach_shallow")

    f = run(106.1, 116.6)
    assert f.severity == "check" and "The reservoir stands only 16.6 ft above the streambed when the dam fails, so that is 37% of its depth." in f.says
    assert run(106.1, 137.0) is None and run(100.0, 116.6) is None and run(101.5, 116.6) is None  # a small part of a deep reservoir, and a breach down to the bed or nearly so
    assert run(115.0, 137.0).severity == "wrong" and "The reservoir stands only" not in run(115.0, 137.0).says


def test_maps_written_too_seldom_for_a_small_reservoir():
    """In Rhode Island the breach took 33 minutes, but the flood stood above half of its peak for 6 of them only, and maps written every 5 minutes missed a quarter of the peak."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    def run(every, wide=0.05, size=1.0):
        fine = np.arange(0.0, 6.0, 1 / 120)  # every half minute
        flow = size * (40.0 + 3000.0 * np.exp(-(((fine - 1.556) / wide) ** 2)))
        t = np.arange(0.0, 5.99, every / 60)
        c = Case(kind="2d", t=t)
        pool = np.interp(fine, [0.0, 1.3, 1.8, 6.0], [120.0, 120.0, 101.0, 101.0])
        c.series.update(pool=np.interp(t, fine, pool), dam_flow=np.interp(t, fine, flow), often_t=fine, often_flow=flow, often_mean=(flow[1:] + flow[:-1]) / 2, often_pool=pool)
        c.dam.update(breach=True, name="Dam", bottom_width_ft=40.0, bottom_ft=100.0, left_slope=0.7, right_slope=0.7, breach_hr=1.0, formed_hr=0.55, crest=[[0.0, 125.0], [900.0, 125.0]],
                     set={"hours": 0.55, "method": "own values", "piping": True}, often={"every_s": 30.0, "peak_cfs": float(flow.max())})
        c.reservoir["curve"] = [[100.0, 0.0], [120.0, 264.0], [125.0, 400.0]]
        c.plan.update(output_s=60.0 * every)
        return {f.id: f for f in checks.examine(c)}.get("output_coarse")

    f = run(5)
    assert f.severity == "check" and "for only 5 minutes" in f.says and "The highest levels are right" in f.says and f.numbers["expected"] == 60.0
    assert run(1) is None and run(5, wide=0.4) is None  # written often enough, and a flood that takes its time
    f = run(40)
    assert "but the breach forms in" in f.says and f.severity != "note" and "lets out no more" not in f.says  # not one output while it forms
    f = run(40, size=0.007)
    assert f.severity == "note" and "The failure lets out no more than 21.2 cfs" in f.says, f.says


def test_volumes_that_were_converted_twice():
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    def run(times, own=True):
        t = np.arange(0.0, 6.0, 0.1)
        c = Case(kind="1d", t=t)
        c.series.update(pool=np.full(len(t), 120.0), dam_flow=np.full(len(t), 50.0))
        curve = [[100.0, 0.0], [120.0, 264.0], [125.0, 400.0]]
        c.reservoir["curve"] = [[z, times * v] for z, v in curve]
        c.dam.update(breach=False, name="Dam", crest=[[0.0, 125.0], [900.0, 125.0]])
        c.known = {"flood": "sdf_no_breach", "dam": {"height_ft": 25.0, "crest_ft": 125.0, "bed_ft": 100.0, "pool_ft": 120.0, "normal_acft": 264.0, "max_acft": 400.0}, **({"curve": curve} if own else {})}
        return {f.id: f for f in checks.examine(c)}.get("storage_units")

    for times in (0.8107, 1.2335):
        assert run(times).severity == "wrong" and "thousands of cubic meters" in run(times).says
        assert run(times, own=False).severity == "check"  # the inventory's volumes are often a fifth off
    assert "a second conversion" in run(0.8107).says and run(1.0) is None and run(0.9) is None


def test_a_dam_that_stands_dry_and_lets_out_next_to_nothing(monkeypatch):
    """A dry dam in South Carolina (SC02468) has 0.1 acre-feet on record at its normal pool. The model's two cross sections in the reservoir hold 0.9, and the failure lets out 41 cfs: three questions about a flood that nobody would see."""
    import numpy as np

    from openeap.expert import checks, doctor
    from openeap.expert.case import Case

    def made(more=0.75, size=1.0, times=1.0):
        t = np.arange(0.0, 3.0, 1 / 60)
        flow = size * (4.2 + 37.0 * np.exp(-(((t - 1.0) / 0.1) ** 2)))
        c = Case(kind="1d", t=t, s=np.array([100.0, 2000.0]), flow=np.stack([flow, flow], axis=1), level=np.full((len(t), 2), 100.0))
        curve = [[100.0, 0.0], [104.0, 0.1], [106.0, 0.7], [117.0, 130.0], [120.0, 200.0]]
        c.series.update(pool=np.interp(t, [0.0, 1.0, 1.2, 3.0], [104.0, 104.0, 100.5, 100.5]), dam_flow=flow)
        c.reservoir["curve"] = [[z, times * v + (more if 100.0 < z < 110.0 else 0.0)] for z, v in curve]
        c.dam.update(breach=True, name="Dam", bottom_width_ft=10.0, bottom_ft=100.0, breach_hr=1.0, formed_hr=0.05, set={"hours": 0.05}, crest=[[0.0, 117.0], [500.0, 117.0]])
        c.plan["step_s"] = 30.0
        c.known = {"flood": "sunny_day", "curve": curve, "dam": {"height_ft": 17.0, "crest_ft": 117.0, "bed_ft": 100.0, "pool_ft": 104.0, "normal_acft": 0.1, "max_acft": 137.0}}
        return c

    def run(**k):
        return {f.id: f for f in checks.examine(made(**k))}

    f = run()
    assert "storage_off" not in f and [f[k].severity for k in ("pilot_high", "step_long")] == ["note"] * 2, {k: (v.severity, v.says) for k, v in f.items()}
    assert all("lets out no more than 41.2 cfs, which stays in the stream's channel, so nothing in the plan hangs on it." in f[k].says for k in ("pilot_high", "step_long"))
    f = run(size=100.0)  # the same shares in a flood of 4,120 cfs
    assert all(f[k].severity in ("check", "wrong") and "lets out no more" not in f[k].says for k in ("pilot_high", "step_long"))
    assert f["storage_off"].severity == "wrong"  # here the water at the normal pool is the whole flood
    assert run(more=8.0)["storage_off"].severity == "wrong"  # 8 acre-feet are a twentieth of the full reservoir
    assert "storage_off" in run(times=1.6)  # the full reservoir counts as before

    past = []
    monkeypatch.setattr(doctor.trained, "join", lambda kind, z, found, flood: past.append(kind) or found)
    doctor.seen(made())
    assert past == []  # nor does the trained part ask: it learned from floods
    doctor.seen(made(size=100.0))
    assert past == ["1d"]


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


def test_the_breach_of_a_wall_is_not_held_against_failed_embankments(monkeypatch):
    """Half of a masonry dam 400 ft long gone within 6 minutes: by the formulas from banks of earth that would be far too wide and too fast."""
    import numpy as np

    from openeap.expert import checks, doctor
    from openeap.expert.case import Case

    def run(width, hours, kind="masonry", suggested=200.0, slope=0.0, own=True):
        t = np.arange(0.0, 6.0, 0.02)
        c = Case(kind="1d", t=t)
        c.series.update(pool=np.where(t > 1.0, 80.0, 99.0), dam_flow=np.where(t > 1.0, 30000.0, 100.0))
        c.dam.update(breach=True, name="Dam", bottom_width_ft=width - slope * 30, bottom_ft=70.0, left_slope=slope, right_slope=slope, breach_hr=1.0, formed_hr=hours, crest=[[0.0, 100.0], [400.0, 100.0]],
                     set={"hours": hours, "method": "own values", "piping": False})
        c.reservoir["curve"] = [[70.0, 0.0], [85.0, 100.0], [100.0, 500.0]]
        if own:
            c.known = {"flood": "sunny_day", "dam": {"kind": kind, "height_ft": 30.0, "crest_ft": 100.0, "bed_ft": 70.0},
                       "breach": {"width_ft": suggested, "slope": 0.0, "hours": 0.1, "mode": "overtopping", "pool_ft": 99.0}}
        return c

    def found(*a, **k):
        return {f.id: f for f in checks.examine(run(*a, **k)) if f.id in ("breach_wide", "breach_narrow", "breach_fast", "breach_slow", "breach_formula")}

    assert found(200.0, 0.1) == {} and found(200.0, 0.3) == {}
    less = found(100.0, 0.1)["breach_narrow"]
    assert less.severity == "check" and "one or more blocks" in less.says and "50% of the 200.0 ft that OpenEAP suggests" in less.says
    assert found(300.0, 0.1)["breach_wide"].severity == "check"
    assert found(200.0, 1.0)["breach_slow"].severity == "check" and "0.1 to 0.5 hours" in found(200.0, 1.0)["breach_slow"].says and found(200.0, 2.0)["breach_slow"].severity == "wrong"
    assert "goes as a whole" in found(160.0, 0.1, "concrete_arch", 320.0)["breach_narrow"].says and set(found(320.0, 0.3, "concrete_arch", 320.0)) == {"breach_slow"}
    assert found(200.0, 0.1, "earthen", 80.0)["breach_wide"].severity == "wrong"
    # somebody else's model does not say what the dam is built of
    asked = found(200.0, 0.1, own=False)
    assert asked and all(f.severity == "check" and "a dam of concrete or masonry fail like that" in f.evidence[0] for f in asked.values())
    assert any(f.severity == "wrong" for f in found(200.0, 0.1, slope=0.5, own=False).values())

    past = []
    monkeypatch.setattr(doctor.trained, "join", lambda kind, z, found, flood: past.append(kind) or found)
    doctor.seen(run(200.0, 0.1))
    assert past == []  # the trained part has only seen banks of earth and rock
    doctor.seen(run(80.0, 0.5, "earthen", 80.0))
    assert past == ["1d"]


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


def test_a_breach_that_is_drowned_while_it_lets_out_the_most():
    """A dam in Nebraska (NE02383): with the submergence exponent of 3 the design flood came to 30,600 cfs at the dam, with HEC's own curve to 35,400."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    def asked(exponent, tail=1470.8, roof=np.nan):
        t = np.arange(0.0, 10.0, 0.05)
        q, gone = 100.0 + 30500.0 * np.exp(-(((t - 5.0) / 0.4) ** 2)), t > 4.5
        c = Case(kind="2d", t=t)
        c.series.update(pool=np.where(gone, 1473.6, 1475.7), tail=np.full(len(t), tail), dam_flow=q, breach_flow=q * gone, breach_width=57.5 * gone, breach_bottom=np.where(gone, 1431.9, np.nan),
                        breach_top=np.full(len(t), roof))
        c.dam.update(breach=True, name="Dam", bottom_width_ft=57.5, bottom_ft=1431.9, left_slope=0.7, right_slope=0.7, breach_hr=4.5, formed_hr=0.6, crest=[[0.0, 1495.3], [2500.0, 1495.3]])
        c.plan["submergence"] = exponent
        return next((f for f in checks.examine(c) if f.id == "breach_drowned"), None)

    f = asked(3.0)
    assert f.severity == "check" and "at 93% of the height above it" in f.says and "exponent of 3" in f.says and "1.5 ft higher than HEC's own curve would" in f.says and "30,600 cfs" in f.says
    assert asked(2.0).severity == "note" and asked(1.0) is None
    assert asked(3.0, tail=1455.0) is None and asked(3.0, roof=1465.0) is None  # water that does not reach half way up, and a hole under a roof, which follows another law


def test_the_water_that_piles_up_in_the_cells_below_a_breach():
    """HEC-RAS brings the flow of a breach to rest in the cells that it pours into and holds the breach back for the water there: at a dam in Nebraska (NE01690) 6 ft above the cells around, and 7% off the peak."""
    from types import SimpleNamespace as NS

    import numpy as np

    from openeap.expert import case, checks

    side, rows, t = 21, 6, np.arange(0.0, 10.0, 0.05)
    n = side * rows
    nr = np.arange(n).reshape(rows, side)  # rows of cells below the dam, then the ghost cells that HEC-RAS puts on the edge of the mesh
    fc = np.vstack([np.column_stack((nr[:-1].ravel(), nr[1:].ravel())), np.column_stack((nr[:, :-1].ravel(), nr[:, 1:].ravel())), np.column_stack((nr[0], n + np.arange(side)))])
    low = np.r_[np.full(n, 100.0), np.full(side, np.nan)]
    low[nr[:, 13:]] = 150.0  # a hillside that the flood does not get to
    real = np.arange(n + side) < n

    def said(pile, pool=118.0, exponent=3.0, around=110.0, cell=50.0, inside=False):
        q, gone = 100.0 + 30000.0 * np.exp(-(((t - 5.0) / 0.4) ** 2)), t > 4.5
        c = case.Case(kind="2d", t=t)
        c.series.update(pool=np.where(gone, pool, 131.0), tail=np.full(len(t), around + pile), dam_flow=q, breach_flow=q * gone, breach_width=60.0 * gone, breach_bottom=np.where(gone, 101.5, np.nan), breach_top=np.full(len(t), np.nan))
        c.dam.update(breach=True, name="Dam", bottom_width_ft=60.0, bottom_ft=101.5, left_slope=1.0, right_slope=1.0, breach_hr=4.5, formed_hr=0.6, crest=[[0.0, 132.0], [1050.0, 132.0]])
        c.plan["submergence"], c.mesh["cell_ft"] = exponent, 50.0
        wse = np.where(low > 149.0, low, around) * np.ones((len(t), 1))
        wse[:, nr[0, 10]] = around + pile
        there = real | inside  # inside: the reservoir is a part of the mesh too, and the dam stands on faces in its middle
        wse[:, n:] = pool
        case._piled(c, NS(low=np.nan_to_num(low, nan=100.0), real=there, fc=fc, length=np.full(len(fc), cell), inner=there[fc[:, 0]] & there[fc[:, 1]]), wse, [int(nr[0, 10])], range(n, n + side) if inside else ())
        return {f.id: f for f in checks.examine(c)}

    f = said(6.0)["breach_piled"]
    assert f.severity == "check" and "it stands 6.0 ft higher there than in the cells around" in f.says and "about 10% less gets out" in f.says and "30,100 cfs" in f.says
    assert "They reach only 0.5 times the breach's width beyond it" in f.says  # three sides of 50 ft, and the breach is 74.5 ft wide on average up to the water below it
    assert "at 116.0 ft in the cells below the breach, at 110.0 ft around them, and at 118.0 ft above the dam" in f.evidence[0]
    assert said(6.0, inside=True)["breach_piled"].says == f.says
    assert "breach_drowned" not in said(6.0)  # it is drowned only by the pile
    assert "breach_piled" not in said(6.0, pool=128.0)  # high, but the breach does not feel it
    assert said(6.0, pool=118.6)["breach_piled"].severity == "note"
    assert "breach_piled" in said(6.0, cell=80.0) and "breach_piled" not in said(6.0, cell=90.0)  # cells that reach far enough let as much out as the full flow equations do
    assert "breach_piled" in said(6.0, exponent=2.0) and "breach_piled" not in said(6.0, exponent=1.0)  # and so does HEC's own curve in short ones
    both = said(1.0, pool=125.0, around=122.0)  # deep in water all around: that is the exponent's part, and the pile adds to it
    assert "breach_drowned" in both and both["breach_piled"].severity == "check"
    assert not {"breach_drowned", "breach_piled"} & set(said(1.0, pool=125.0, around=122.0, cell=110.0))
    small = said(0.1, pool=112.0, around=111.3)  # an inch that means much just below the level of the reservoir says nothing
    assert "breach_drowned" not in small and "breach_piled" not in small


def test_a_dam_that_stands_though_the_lake_got_to_the_level_of_its_breach():
    """At Lake Needwood the lake rose to 365.35 ft and the breach waited for 365.30. HEC-RAS holds that against the water right above the dam, which came to 365.29."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    def says(trigger, after=1.0, **near):
        t = np.arange(0.0, 20.0, 0.1)
        rise = np.sin(np.pi * t / 20)
        c = Case(kind="1d", t=t)
        c.series.update(pool=355.0 + 10.35 * rise, dam_flow=2000.0 + 30000.0 * rise * np.where(t > 10, after, 1.0))
        c.dam.update(breach=False, name="Dam", crest=[[0.0, 368.0], [500.0, 368.0]], set={"trigger_ft": trigger}, **near)
        c.known.update(flood="sdf")
        return next((f.says for f in checks.examine(c) if f.id == "breach_never"), "")

    assert "waits for 365.30 ft. The lake gets to 365.35 ft, but HEC-RAS looks at the water right above the dam, which already runs there and only reaches 365.29 ft" in says(365.3, above_ft=365.29)
    assert "never gets above 365.3 ft" in says(367.0, above_ft=365.29) and "never gets above 365.4 ft" in says(367.0)
    assert says(365.3).endswith("No breach opens in the results.")  # the water right above the dam is not in every result file
    assert not says(365.3, after=2.0)  # twice the flow at the same levels: a breach did open, and the file only does not say so


def test_a_lake_that_runs_out_before_the_breach_is_named_as_the_cause():
    """The page's run at Smith and Morehouse Dam stopped with "the pool never gets above 7,692.2 ft". The cause was the lower spillway."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    def says(flood="sunny_day", **known):
        t = np.arange(0.0, 20.0, 0.1)
        c = Case(kind="1d", t=t)
        c.series.update(pool=7696.0 - 0.3 * t, dam_flow=1800.0 - 60.0 * t)
        c.dam.update(breach=False, name="Dam", crest=[[0.0, 7704.0], [500.0, 7704.0]], set={"trigger_ft": 7696.7})
        c.known.update(flood=flood, dam={"spillway_ft": 7688.5, **known})
        return next((f.says for f in checks.examine(c) if f.id == "breach_never"), "")

    said = says()
    assert "The breach waits for the pool to reach 7,696.7 ft, and the pool never gets above 7,696.0 ft. The lowest spillway begins to flow at 7,688.5 ft, so the lake runs out through it before the breach begins." in said
    assert "gates or boards" in said
    for other in (says("sdf"), says(spillway_ft=7696.5), says(spillway_ft=None)):
        assert "never gets above" in other and "runs out through it" not in other


def test_the_flow_that_holds_a_lake_is_neither_a_pilot_flow_nor_a_mistake():
    """Where the lake stands above an open spillway until a sunny-day failure, that much runs down the river all the time."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case
    from openeap.expert.signs import signs

    def seen(held):
        t = np.arange(0.0, 24.0, 0.1)
        wave = 8000.0 * np.exp(-(((t - 13.0) / 1.0) ** 2))
        c = Case(kind="1d", t=t)
        c.s = np.arange(6.0) * 1000.0
        c.flow = np.array([1834.0 + wave * (1 - 0.05 * k) for k in range(6)]).T
        c.level = np.array([103.0 - 5 * k + wave / 2000 for k in range(6)]).T
        c.series.update(pool=np.where(t < 12, 150.0, 140.0), dam_flow=c.flow[:, 0])
        c.dam.update(breach=True, name="Dam", crest=[[0.0, 160.0], [500.0, 160.0]], set={"trigger_ft": 149.9})
        c.known.update(flood="sunny_day", dam={"spillway_ft": 142.0}, reach={"mean_cfs": 35.0, "held_cfs": held})
        z = signs(c)
        return z["flow.least_share"], z["flow.base_vs_mean"], checks.examine(c)

    share, base, found = seen(0.0)
    assert share > 0.15 and base > 3 and "breach_never" in {f.id for f in found}
    assert not any("to keep the model stable" in x for f in found for x in [f.says, *f.evidence])  # beside a dam that stands to the end every flow is large
    share, base, _ = seen(1834.0)
    assert share == 0 and base == pytest.approx(0.0, abs=0.01)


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


def test_a_river_in_flood_is_not_held_against_the_formulas_for_the_failure():
    """Lewiston Dam, California: 755,000 cfs came out of the dam, 1.9 times the largest formula, but 376,000 cfs of it were the river's own flood, which ran out before the dam failed."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    def says(before, peak=755000.0, formula=404545.0, breach_hr=1.0):
        t = np.linspace(0, 5, 301)
        c = Case(kind="1d", t=t)
        c.series.update(pool=np.full(301, 130.0), dam_flow=np.where(t < 1.5, before, peak))
        c.dam.update(breach=True, bottom_width_ft=50.0, breach_hr=breach_hr, set={})
        return {f.id: f for f in checks.examine(c, {"peak.vs_largest_known": math.log(peak / formula), "breach.wanted": 1.0})}.get("peak_out_of_range")

    assert says(376000.0) is None
    f = says(3000.0)
    assert f.severity == "check" and f.says == "The peak out of the dam (755,000 cfs) is 1.9 times the largest that the formulas from past failures give for this dam." and f.numbers["expected"] == pytest.approx(407545)
    assert "is 2 times the largest" in (f := says(100000.0, peak=1009090.0)).says and f.says.endswith("give for this dam, with the 100,000 cfs that came out of it before it failed.")
    assert says(376000.0, breach_hr=None) is not None  # nobody knows when it failed


def test_a_breach_without_a_bottom_is_told_only_where_the_dam_is_piping():
    """HEC-RAS lets water through the hole of a piping dam only over the breach's bottom width, whatever its side slopes."""
    share = opening_pace()[1]
    f = opening(2.0 * share, final=2.0, piping=True)["breach_no_bottom"]
    assert f.severity == "wrong" and "2.0 ft wide at its bottom, but 34.0 ft on average" in f.says and f.numbers["expected"] == pytest.approx(17.0)
    assert opening(8.0 * share, final=8.0, piping=True)["breach_no_bottom"].severity == "check"
    assert "breach_no_bottom" not in opening(8.0 * share, final=8.0, slope=0.3, piping=True)  # nearly half of the average width
    assert "breach_no_bottom" not in opening(2.0 * share, final=2.0, piping=False)  # when the dam is overtopped the side slopes count from the start


def test_a_piping_breach_with_the_right_average_width_can_still_be_too_wide_at_its_bottom():
    """Through the hole HEC-RAS lets water over the bottom width only. At two dams of the lab a bottom twice as wide with upright sides, the same on average, gave a peak 23% and 24% higher, and no check said so."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    def says(bottom, slope, piping=True):
        c = Case(kind="1d", t=np.linspace(0, 5, 301))
        c.series.update(pool=np.full(301, 130.0), dam_flow=np.full(301, 1000.0))
        c.dam.update(breach=True, bottom_width_ft=bottom, bottom_ft=100.0, left_slope=slope, right_slope=slope, breach_hr=1.0, formed_hr=0.5, crest=[[0.0, 130.0], [500.0, 130.0]],
                     set={"hours": 0.5, "width_ft": bottom, "bottom_ft": 100.0, "piping": piping})
        c.known.update(breach={"width_ft": 20.0, "slope": 0.7, "hours": 0.5}, dam={"kind": "earthen", "height_ft": 30.0, "crest_ft": 130.0})
        return next((f for f in checks.examine(c) if f.id in ("breach_wide", "breach_narrow")), None)

    assert says(20.0, 0.7) is None and says(26.0, 0.5) is None
    f = says(48.0, 0.1)
    assert f.id == "breach_wide" and f.severity == "check" and "48.0 ft wide at its bottom, 2.4 times the 20.0 ft" in f.says and "too high" in f.says
    assert says(48.0, 0.1, piping=False) is None  # an overtopped dam opens over its whole width
    f = says(11.0, 1.0)
    assert f.id == "breach_narrow" and "too low" in f.says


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

    def said(into, back=0.0):
        c = Case(kind="1d", t=t)
        c.series.update(pool_in=into + back, dam_flow=np.full(len(t), 500.0) - np.where(back > 0, 500.0 + back, 0.0), pool=np.linspace(130.0, 131.0, len(t)))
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
    assert said(right, np.where(t > 11.0, 20000.0, 0.0)) == {}  # the valley runs back into the emptied reservoir, and HEC-RAS writes that as inflow too
    assert np.isnan(signs.slower(t, right[::-1].copy(), ht - 6.0, storm))  # another flood altogether

    def least(more, pilot=5.0, kind="1d"):
        c = Case(kind=kind, t=t)
        c.series.update(pool_in=right + more, dam_flow=np.full(len(t), 500.0), pool=np.linspace(130.0, 131.0, len(t)))
        c.known = {"flood": "sdf_no_breach", "chosen": {"pilot_cfs": pilot},
                   "storm": {"t": ht.tolist(), "inflow": storm.tolist(), "outflow": (0.6 * storm).tolist(), "pool": np.full(len(ht), 131.0).tolist(), "start_hr": 6.0}}
        return {f.id: f for f in checks.examine(c) if f.id in ("pilot_high", "pool_fed", "inflow_other", "inflow_interval")}

    said = least(700.0, pilot=700.0)  # the dam holds, and the least flow of the river goes into its reservoir as well
    assert list(said) == ["pilot_high"] and said["pilot_high"].severity == "check" and "700 cfs flow into the reservoir all the time on top of the flood that HEC-HMS gives, 7.7% of that flood's peak" in said["pilot_high"].says
    assert least(100.0) == {} and list(least(700.0)) == ["pool_fed"] == list(least(700.0, kind="2d"))
    much = least(2600.0)["pool_fed"]  # before, this counted as another flood
    assert much.severity == "wrong" and much.numbers["has"] == pytest.approx(2600.0)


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


def river(path, start, end, unit="Acre Feet", reaches=1, tables="Property Tables"):
    """A result file of a 1D finite volume run: three cells of one acre each, with this much water at the start and at the end. 2 acre-feet come in and 17 go out. tables: what HEC-RAS calls the group of its tables."""
    import h5py
    import numpy as np

    from openeap.hec import ras_read as R

    acre = 43560.0 if unit == "Acre Feet" else 1000.0
    with h5py.File(path, "w") as f:
        f[f"{R.SECTIONS}/Attributes"] = np.array([(b"Creek", f"reach {k % reaches}".encode(), b"%d" % (900 - k)) for k in range(3)], dtype=[("River", "S16"), ("Reach", "S16"), ("RS", "S8")])
        f[f"{R.SECTIONS}/{tables}/Cell Info"] = np.array([[0, 3], [3, 2], [5, 2]])
        f[f"{R.SECTIONS}/{tables}/Cell Value"] = np.array([[100, 0, acre], [104, 4 * acre, acre], [120, 20 * acre, acre], [90, 0, acre], [93, 3 * acre, acre], [80, 0, acre], [90, 10 * acre, acre]])
        f[f"{R.SERIES}/Cross Sections/Cells"] = np.array([[150, 100 + a, 90 + b, 80 + c, 70] for a, b, c in (start, (9, 9, 9), end)], dtype="float32")
        v = f.create_group(R.ACCOUNT)
        v.attrs.update({"Error": -2.5, "Error Percent": 6.25, "Volume Starting": 38.0, "Volume Ending": 20.5, "Total Boundary Flux of Water In": 2.0, "Total Boundary Flux of Water Out": 17.0, "Vol Accounting in": unit})
        v.create_group("Volume Accounting 1D").attrs.update({"Reach Start 1D": 33.0, "Reach Final 1D": 15.5, "SA Starting": 5.0, "SA Final": 5.0})
    return path


def test_where_a_finite_volume_run_made_its_water_is_read_from_the_cells(tmp_path):
    """Two hours of 1,000 cfs. Below an inline structure 1,121 go on, and one acre-foot stays there: HEC-RAS made 21 between the second section and the third."""
    import h5py
    import numpy as np

    from openeap.hec import ras_read as R

    f = h5py.File(river(tmp_path / "x.hdf", (1, 1, 1), (1, 1, 2)), "r+")
    del f[f"{R.SECTIONS}/Attributes"]
    f[f"{R.SECTIONS}/Attributes"] = np.array([(b"Creek", b"reach", rs) for rs in (b"900", b"800", b"700")], dtype=[("River", "S16"), ("Reach", "S16"), ("RS", "S8")])
    f[f"{R.SERIES}/Time"] = np.array([0.0, 1.0, 2.0]) / 24
    f[f"{R.SERIES}/Cross Sections/Flow"] = np.repeat([[1000.0, 1000.0, 1121.0]], 3, axis=0)
    assert R.made_between(f) is None  # without the list of its structures it can't be told which cell lies where
    f["Geometry/Structures/Attributes"] = np.array([(b"Inline", b"800")], dtype=[("Type", "S16"), ("US RS", "S8")])
    assert R.made_between(f) == pytest.approx([0.0, 21.0], abs=0.01)  # one cell between the first two sections, two around the structure
    del f["Geometry/Structures/Attributes"]
    f["Geometry/Structures/Attributes"] = np.array([(b"Bridge", b"800")], dtype=[("Type", "S16"), ("US RS", "S8")])
    assert R.made_between(f) is None  # a cell too many for a river without an inline structure
    f.close()


def test_the_volume_error_of_a_finite_volume_run_comes_from_the_cells_and_not_from_hec_ras_s_account(tmp_path):
    """At a small dam in Ohio HEC-RAS 6.6 named an error of 6.7% where the cells its solver works with had not lost a drop."""
    import h5py

    from openeap.expert import checks, signs
    from openeap.expert.case import Case
    from openeap.hec import ras_read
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
    # HEC-RAS 6.2 has another name for its tables: at a dam in Iowa OpenEAP took HEC-RAS's 7.9% there, tried other ways to compute the flood and asked about water that wasn't missing
    assert of((10, 10, 10), (5, 5, 5), tables="Hyd Property Tables") == pytest.approx((0.0, 0.0, 6.25), abs=1e-4)
    assert of((10, 10, 10), (5, 5, 5), reaches=2) == (-2.5, 6.25, 6.25)  # cells of several reaches are not told apart: HEC-RAS's own number then
    assert of((10, 10, 10), (5, 5, 5), tables="Tables of 2027") == (-2.5, 6.25, 6.25)  # a version of HEC-RAS that nobody has seen yet

    def uncounted(tables, solver=None, cells=True):
        with h5py.File(river(tmp_path / "x.hdf", (10, 10, 10), (5, 5, 5), tables=tables), "r+") as f:
            if solver:
                f.require_group("Plan Data/Plan Parameters").attrs["1D Methodology"] = solver
            if not cells:
                del f[f"{ras_read.SERIES}/Cross Sections/Cells"]
            return ras_read.uncounted(f)

    assert not any(uncounted(x, b"Finite Volume") for x in ("Property Tables", "Hyd Property Tables")) and uncounted("Tables of 2027") and uncounted("Property Tables", b"Finite Volume", cells=False)
    assert not uncounted("Tables of 2027", b"Finite Difference", cells=False)  # the other solver has no cells

    def says(own, hec, **known):
        c = Case(kind="1d", t=opening_pace()[0])
        c.quality.update(volume_error_pct=own, volume_error_acft=1.0, volume_error_hec_pct=hec)
        return {f.id: f for f in checks.examine(c, signs.signs(c) | known)}

    f = says(0.02, 6.7)["volume_account"]
    assert f.severity == "note" and "6.7%" in f.says and "nothing is missing" in f.says
    assert not {"volume_error", "volume_account"} & set(says(0.02, 0.5)) and "volume_error" in says(4.0, 6.7) and "volume_account" not in says(4.0, 6.7)
    assert says(1.1, 7.3)["volume_error"].severity == says(4.0, 6.7)["volume_error"].severity == "check"  # the cells of unaltered runs lost less than half a percent
    assert not {"volume_error"} & (set(says(0.9, 7.3)) | set(says(1.9, 1.9)))  # HEC-RAS's own number for a finite difference run is no better than 2%
    little = {"water.made_early": 0.005}  # half a percent by the time the flood had left the dam: what a river makes further down does not show there
    assert says(1.1, 7.3, **little)["volume_error"].severity == "check" and says(4.0, 4.0, **little)["volume_error"].severity == "note"


def test_steps_that_hec_ras_left_unsolved_are_counted_from_the_steps_and_not_from_its_summary(tmp_path):
    """HEC's own exercise on a 2D model that goes wrong: in 89% of the steps a cell was more than half a foot off, by 15.5 ft at most. The gate took the error from HEC-RAS's summary, which leaves the cells out."""
    import h5py
    import numpy as np

    from openeap.hec import ras_read as R

    log = ("Maximum iteration location              \t\tRS\t WSEL\tERROR\tITERATIONS\r\n01JAN2030 07:49:48  River           \tBelow dam       \t21827   \t  819.11\t   0.142\t20\r\n"
           "01JAN2030 07:50:42  River           \tBelow dam       \t21827   \t  819.11\t  -0.711\t20\r\n01JAN2030 07:51:30  River           \tBelow dam       \t1200.5* \t  -19.12\t   0.641\t20\r\n")

    def of(two=None, one=None, log=None, ft=1.0, cells=None, top=None):
        with h5py.File(tmp_path / "x.hdf", "w") as f:
            if top is not None:
                f[f"{R.SECTIONS}/Attributes"] = np.array([(b"River", b"Below dam", b"21827"), (b"River", b"Below dam", b"1200.5*")], dtype=[(k, "S16") for k in ("River", "Reach", "RS")])
                f[f"{R.SERIES}/Cross Sections/Water Surface"] = np.array([[800.0, -30.0], top], "float32")
            f.create_group("Results/Unsteady/Summary").attrs["Maximum WSEL Error"] = 0.0004
            f[f"{R.SERIES}/Time"] = np.linspace(0.0, 1 / 24, 13)
            f.create_group("Plan Data/Plan Information").attrs["Computation Time Step Base"] = b"6SEC"
            for name, x in (("2D Global/2D Iteration Error", two), ("Global/1D Iteration Error", one)):
                if x is not None:
                    f[f"{R.ITERATES}/{name}"] = np.array(x, "float32")
            if cells is not None:
                f[f"{R.ITERATES}/2D Global/2D Iterations"] = np.array([(20, 0, k) for k in cells])
            if log is not None:
                f[R.LOG] = np.array([log.encode()])
        with h5py.File(tmp_path / "x.hdf", "r") as f:
            x = R.unsolved(f, ft)
        assert np.isnan(x.pct) or R.left_of(R.left_row(x)).places == x.places
        return x

    x = of(two=[0.01, 0.6, -3.0, 0.4])
    assert (x.pct, x.ft) == pytest.approx((50.0, 3.0)) and np.isnan(x.spread_pct) and x.matters("2d") == "note"  # a file that does not say which cells
    x = of(two=[0.01, 0.1, 0.1, 0.4], ft=3.0)
    assert (x.pct, x.ft) == pytest.approx((25.0, 1.2))  # a model in meters
    x = of(two=[0.6] * 9 + [0.1], cells=[5, 5, 5, 6, 6, 7, 7, 8, 9, 10])  # five cells: the three most frequent are off in seven of ten steps, two more in one each
    assert (x.pct, x.spread_pct, x.places) == pytest.approx((90.0, 20.0, 5))
    x = of(one=[[0.01, 900.0], [0.2, 5.0]])
    assert (x.pct, x.ft) == pytest.approx((0.0, 0.2))  # its second column is a flow
    x = of(log=log)  # the finite volume solver leaves a line for each such step, and an hour has 600 of 6 seconds
    assert (x.pct, x.ft, x.places) == pytest.approx((100 * 2 / 600, 0.711, 2))
    assert of(log="Finished Unsteady Flow Simulation") == R.Unsolved(0.0, 0.0, 0.0, 0, 0.0) and np.isnan(of().pct) and R.left_row(of()) == {}  # a file that does not say
    assert of(two=[0.01, 0.6], log=log).pct == 50.0
    assert np.isnan(x.top_ft) and [round(of(log=log, top=q).top_ft, 3) for q in ([830.0, 5.0], [820.2, 5.0], [830.0, -18.1], [820.5, -10.0])] == [0.0, 0.711, 0.641, 0.0]  # where the water stood at its highest
    both = of(one=[[0.01, 900.0], [0.711, 5.0]], log=log, top=[830.0, 5.0])  # HEC's Linux solver writes both, the table and the lines
    assert (both.pct, both.ft, both.top_ft) == pytest.approx((50.0, 0.711, 0.0))
    assert of(log=log, top=[2461.0, 5.0], ft=3.0).top_ft == pytest.approx(0.0) and of(log=log, top=[819.9, 5.0], ft=3.0).top_ft == pytest.approx(2.133, abs=0.001)


@pytest.mark.parametrize("kind, left, severity", [  # share of the steps, furthest off, share without the three cells that are off most often, how many cells
    ("1d", (0.6, 0.7, 0.0, 1), None), ("1d", (0.05, 3.0, 0.0, 1), "check"), ("1d", (0.02, 3.7, 0.0, 1, 0.0), None), ("1d", (0.02, 3.7, 0.0, 1, 1.4), "check"), ("1d", (6.7, 3.7, 0.0, 1, 0.0), "check"), ("1d", (6.7, 0.9, 0.0, 1), "check"), ("1d", (48.0, 6.0, 0.0, 1), "wrong"),
    ("2d", (3.0, 8.0, 0.0, 2), None), ("2d", (48.4, 4.4, 0.1, 7), "note"), ("2d", (23.9, 10.2, 6.1, 10), "check"), ("2d", (89.2, 15.5, 26.4, 31), "wrong")])
def test_a_run_that_went_on_without_having_solved_its_steps_is_told(kind, left, severity):
    from openeap.expert import checks
    from openeap.expert.case import Case
    from openeap.hec.ras_read import Unsolved, left_row

    c = Case(kind=kind, t=opening_pace()[0])
    c.quality.update(left_row(Unsolved(*left)), ws_error_ft=0.0001, cells=[{"area": "Valley", "cell": "52", "steps": 9, "off": 9, "error_ft": left[1]}])
    f = {f.id: f for f in checks.examine(c)}.get("not_converged")
    assert (f and f.severity) == severity
    if f:
        assert f"{left[1]:.1f} ft at most" in f.says and ("much of what it wrote down" in f.says) == (severity == "wrong") and f.places[0].says == ("river station 52" if kind == "1d" else "cell 52 of Valley")
        assert ("1.4 ft where the water stood at its highest" in f.says, "still rising or falling there" in f.says) == (left[4:] == (1.4,), left[4:] == (0.0,))  # Kansas: 3.7 ft off, 17 ft below the highest water there
        assert ("less than 0.1% of its steps" in f.says) == (left[0] < 0.1) and (f"at {left[3]} different cells in turn" in f.says) == (kind == "2d" and severity != "note")


BURIED = ("The SA 2D Connection at  2 Mill Rd  Valley\nhas a culvert lower than the cell it is connected to.\n  Group #1    Elev US:   556.15  Cell            13734  cell elev:    558.91\n"
          "  Group #1    Elev DS:   555.60  Cell            13733  cell elev:    557.62\n\n")  # word for word from HEC-RAS 6.7, but for the names
RAISED = ("The SA 2D Connection at  Middle Levee  Valley\nhas a weir elevation lower than the cells they are connected to.\nThe weir elevation will be raised to the minimum cell elevation.\n\n"
          "  The weir was raised a maximum of:     0.48 at station:    84.58\n\t\n")


def test_structures_that_hec_ras_found_under_the_ground_of_their_cells_are_told():
    """HEC-RAS 6.7 goes on with them, and says it only in the log. In HEC's own exercise that is one of the five things to find."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case, buried_and_raised

    buried, raised = buried_and_raised("Finished Preprocessing Geometry\n" + BURIED + RAISED + "Unsteady Input Summary:\n")
    assert buried == [{"where": "2 Mill Rd", "area": "Valley", "what": "culvert", "level_ft": 556.15, "ground_ft": 558.91, "cell": 13734}]
    assert raised == [{"where": "Middle Levee", "ft": 0.48, "at_ft": 84.6}]
    metric, _ = buried_and_raised(BURIED, 3.0)
    assert metric[0]["ground_ft"] - metric[0]["level_ft"] == pytest.approx(3 * 2.76) and buried_and_raised("Finished Unsteady Flow Simulation\n") == ([], [])

    def says(**mesh):
        c = Case(kind="2d", t=np.linspace(0, 1, 11))
        c.mesh.update(mesh)
        return {f.id: f for f in checks.examine(c) if f.id in ("opening_in_ground", "weir_raised")}

    got = says(buried=buried, raised=raised)
    assert got["opening_in_ground"].severity == "check" and "At 2 Mill Rd a culvert begins at 556.1 ft, 2.8 ft under the lowest ground" in got["opening_in_ground"].says
    assert got["weir_raised"].severity == "note" and "The crest of Middle Levee lay up to 0.5 ft under" in got["weir_raised"].says
    deep = {**buried[0], "where": "3 Dam Rd", "level_ft": 550.0}
    worse = says(buried=[buried[0], deep], raised=[*raised, {"where": "Dam", "ft": 1.8, "at_ft": 210.0}])
    assert "At 3 Dam Rd" in worse["opening_in_ground"].says and "The same is said of 1 more" in worse["opening_in_ground"].says  # the deepest first
    assert worse["weir_raised"].severity == "check" and "The crest of Dam lay up to 1.8 ft" in worse["weir_raised"].says
    there = says(buried=[{**buried[0], "at": [60.0, 1320.0]}], path=[[0.0, 0.0], [0.0, 5280.0]], path_at=[0.0, 5280.0])["opening_in_ground"].places
    assert [p.says for p in there] == ["0.25 miles below the dam"] and not got["opening_in_ground"].places
    assert says(buried=[{**buried[0], "level_ft": 558.7}])["opening_in_ground"].severity == "note" and not says(raised=[{**raised[0], "ft": 0.2}]) and not says()


def test_a_reservoir_that_falls_less_in_a_step_than_its_tolerance_makes_water():
    """At four of the first eight dams of the second round the valley got 2 to 3% more water than the small reservoir lost. HEC-RAS had taken steps as solved that moved the pool by less than 0.02 ft."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    def says(tol, water=3.0, fall=17.0):
        t = np.arange(0.0, 4.0, 1 / 30)
        q = np.where(t > 0.1, 8000.0 * np.exp(-(t - 0.1) / 0.3), 50.0)
        c = Case(kind="2d", t=t)
        c.series.update(dam_flow=q, pool=1463.0 - np.cumsum(q) / q.sum() * fall)
        c.plan.update(step_s=2.0, sa_tol_ft=tol)
        c.quality.update(volume_error_pct=water, volume_error_acft=8.8)
        return {f.id: f for f in checks.examine(c) if f.id in ("volume_error", "reservoir_tolerance")}

    one = says(0.02)
    assert list(one) == ["reservoir_tolerance"] and one["reservoir_tolerance"].severity == "check" and "0.02 ft off" in one["reservoir_tolerance"].says and "3.0% more or less water" in one["reservoir_tolerance"].says
    assert says(0.05, 1.5)["reservoir_tolerance"].severity == "note" and list(says(0.0001)) == ["volume_error"] and not says(0.02, 0.6)
    assert list(says(0.0001, fall=0.1)) == ["volume_error"]  # no finer tolerance is left to try


def test_the_sections_above_the_dam_belong_to_the_reservoir(tmp_path):
    """OpenEAP takes their water off the storage area's curve. At a very small reservoir the curve alone then looked too small."""
    import h5py
    import numpy as np

    from openeap.expert.case import Reader, _above_the_dam

    def of(cells, si=1.0, tables="Property Tables"):
        path = tmp_path / "x.hdf"
        path.unlink(missing_ok=True)
        with h5py.File(path, "w") as f:
            g = "Geometry/Cross Sections"
            f[f"{g}/Attributes"] = np.array([(b"30", 20.0 / si), (b"10", 22.0 / si), (b"5", 0.0)], dtype=[("RS", "S8"), ("Len Channel", "f8")])
            box = np.array([[0, 50], [0, 10], [100, 10], [100, 50]]) / si  # 100 ft wide, its bed at 10 ft
            f[f"{g}/Station Elevation Info"], f[f"{g}/Station Elevation Values"] = np.array([[0, 4], [4, 4], [8, 4]]), np.vstack([box] * 3)
            if cells:  # as HEC-RAS 6.6 has them: from section to section, and a quarter of the length across the dam
                f[f"{g}/{tables}/Cell Info"] = np.array([[0, 2], [2, 2], [4, 2]])
                f[f"{g}/{tables}/Cell Value"] = np.array([[z / si, w * (z - 10) * 100 / si**3, w * 100 / si**2] for w in (20.0, 5.5, 5.5) for z in (10, 20)])
        with h5py.File(path, "r") as f:
            r = Reader(f, path)
            r.ft = si
            r.c.reservoir["curve"] = [[5, 0.0], [10, 1.0], [15, 2.0], [40, 9.0]]
            _above_the_dam(r, [0, 1])
            return np.array(r.c.reservoir["curve"])

    for si in (1.0, 1 / 0.3048):
        for tables in ("Property Tables", "Hyd Property Tables"):  # HEC-RAS 6.6 and 6.2
            assert of(True, si, tables)[:, 1] == pytest.approx([0.0, 1.0, 2.0 + 25.5 * 500 / 43560, 9.0 + 25.5 * 3000 / 43560], rel=1e-6)  # above the end of a cell's table the walls go on straight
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

    def of(times=1.0, one=None, across=(), si=1.0, cut=True, by_length=False, drawn=1.0, miles=False, slip=False, loop=None):
        path = tmp_path / "x.hdf"
        path.unlink(missing_ok=True)
        with h5py.File(path, "w") as f:
            g = "Geometry/River Centerlines"
            f[f"{g}/Attributes"] = np.array([(b"Stream", b"Below dam")], dtype=[("River Name", "S16"), ("Reach Name", "S16")])
            stream = np.column_stack([np.r_[-300.0, x], np.zeros(n + 1)])
            if loop is not None:  # the stream on the map goes 500 ft aside between this section and the next one
                stream = np.insert(stream, loop + 2, [[x[loop] + 10.0, 0.0], [x[loop] + 10.0, 500.0], [x[loop] + 490.0, 500.0], [x[loop] + 490.0, 0.0]], axis=0)
            f[f"{g}/Polyline Info"], f[f"{g}/Polyline Points"] = np.array([[0, len(stream), 0, 1]]), stream / si * drawn
            if cut:
                g = "Geometry/Cross Sections"
                f[f"{g}/Polyline Info"] = np.column_stack([2 * np.arange(n), np.full(n, 2), np.arange(n), np.ones(n, int)])
                f[f"{g}/Polyline Points"] = np.column_stack([np.repeat(x, 2), np.tile([-400.0, 400.0], n)]) / si * drawn
        long = np.r_[np.diff(x) * winds * times, 0.0]
        named = long[:-1].copy()
        if one:
            long[one[0]] = one[1]
        with h5py.File(path, "r") as f:
            r = Reader(f, path)
            r.ft = si
            rs = 9000.0 - np.r_[0.0, np.cumsum(long[:-1] if by_length else named if slip else np.diff(x) * winds)] / (5280.0 if miles else 1.0)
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
    m = of(1.3, by_length=True, miles=True)
    assert m["line_ft"] is None and "length_off" not in of(1.3, by_length=True)
    assert m["path"][3] == [1500.0, 0.0] and m["path_at"][3] == pytest.approx(1950.0)  # where the sections stand is known all the same, so a finding there has a place on the map and its mile on it
    for miles, k in ((True, 2), (False, 8), (True, 8)):  # there a distance with a digit too many stands out from the river stations, also where the river winds
        m = of(1.15, one=(k, 10 * 575 * winds[k]), miles=miles, slip=True)
        assert m["line_ft"] is None and "length_off" not in m and m["length_odd"] == [str(n - k), pytest.approx(5750 * winds[k], abs=1), pytest.approx(575 * winds[k], abs=1)]
    assert "length_odd" not in of(1.15, one=(2, 1100.0), slip=True) and "length_odd" not in of(1.15, one=(2, 5750.0), across=(2,), slip=True)
    assert of(1.15, one=(2, 60.0), slip=True)["length_odd"] == ["12", 60, 500]
    assert "length_odd" not in of(1.15, one=(2, 300.0), by_length=True)  # the stations name the same short distance: the line is drawn roughly
    assert "length_odd" not in of(1.15, one=(2, 2000.0), slip=True, loop=2) and "length_odd" in of(1.15, one=(2, 2000.0), slip=True)  # the stream winds more than the stations say, as at a dam in Indiana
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
    assert "along the river line it is 500 ft" in says(length_odd=["12", 5000, 500], line_ft=15000.0).says and "by the river stations and by the river line it is 500 ft at most" in says(length_odd=["12", 5000, 500], line_ft=None, length_off=None).says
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


def test_a_small_flood_that_stays_in_the_brook_gives_no_question_about_banks_or_roughness():
    """In West Virginia a storm that the dam holds back ran as 53 cfs in a brook 20 to 34 ft wide, and its n was that of the channel."""
    import numpy as np

    from openeap.expert import checks

    def run(channel, n=0.047):
        c = wave_1d()
        c.along.update(channel=np.full(len(c.s), channel), width=np.full(len(c.s), 1.1 * channel), low_width=np.full(len(c.s), 0.6 * channel), n=np.full(len(c.s), n))
        c.known["dam"]["sqmi"], c.known["reach"] = 4.0, {"modeled_mi": 6.0, "streams": [{"mile": 2.0, "sqmi": 9.0}, {"mile": 9.7, "sqmi": 24.0}]}
        c.known["suggested"].update(n=0.106, channel_n=0.045)
        return {f.id: f.says for f in checks.examine(c) if f.id in ("banks_wide", "n_low", "n_slip")}

    assert run(33.0) == {}
    assert list(run(600.0)) == ["banks_wide", "n_low"]  # the whole valley floor between the banks
    assert "12% of the 0.045 that OpenEAP suggests for the channel" in run(33.0, 0.0056)["n_slip"]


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


def test_what_runs_over_a_levee_and_out_of_the_model_is_read(tmp_path):
    import h5py
    import numpy as np

    from openeap.expert.case import SERIES, Reader, Way, _sideways

    path, names = tmp_path / "x.hdf", ["Type", "River", "Reach", "RS", "US Type", "DS Type", "DS River", "DS Reach", "DS RS", "DS SA/2D"]
    rows = [("Lateral", "Stream", "Below dam", "8.5", "XS", "--", "", "", "", ""), ("Lateral", "Stream", "Below dam", "5.5", "XS", "SA", "", "", "", "Behind the levee"),
            ("Lateral", "Stream", "Below dam", "4.5", "XS", "XS", "Creek", "Upper", "7", ""), ("Lateral", "Other", "Below dam", "3.5", "XS", "--", "", "", "", ""), ("Bridge", "Stream", "Below dam", "2.5", "XS", "XS", "", "", "", "")]
    with h5py.File(path, "w") as f:
        f["Geometry/Structures/Attributes"] = np.array([tuple(x.encode() for x in r) for r in rows], dtype=[(k, "S20") for k in names])
        f[f"{SERIES}/Time"] = np.array([0.0, 0.5, 1.0])
        for rs, q in (("8.5", [0.0, 200.0, 0.0]), ("5.5", [0.0, 50.0, -50.0]), ("4.5", [10.0, 10.0, 10.0])):
            d = f.create_dataset(f"{SERIES}/Lateral Structures/Stream Below dam {rs}/Structure Variables", data=np.array([[7.0, x] for x in q]))
            d.attrs["Variable_Unit"] = np.array([[b"Stage HW", b"ft"], [b"Total Flow", b"cfs"]])
    with h5py.File(path, "r") as f:
        way = Way({("Stream", "Below dam"): 0.0}, [("Stream", "Below dam", str(k)) for k in range(9, 0, -1)], np.arange(9.0, 0.0, -1.0), np.arange(9) * 100.0)
        got = _sideways(Reader(f, path), way)
    assert [(x["rs"], x["s_ft"], x["to"], x["peak_cfs"]) for x in got] == [("8.5", 50.0, "", 200.0), ("5.5", 350.0, "Behind the levee", 50.0), ("4.5", 450.0, "Creek, Upper, 7", 10.0)]
    assert [x["acft"] for x in got] == pytest.approx([100 * 86400 / 43560, 12.5 * 86400 / 43560, 10 * 86400 / 43560], abs=0.01)  # what comes back counts against it


def test_water_that_leaves_the_model_over_a_levee_is_asked_about():
    """In Nebraska 64% of a sunny-day flood ran over FEMA's levees and out of the model, and OpenEAP blamed a closed road that was not there."""
    import numpy as np

    from openeap.expert import checks

    def ask(*gone, rule=checks.lost_over_levees):
        c = wave_1d(sideways=[{"rs": rs, "s_ft": s, "to": to, "peak_cfs": q, "acft": v} for rs, s, to, q, v in gone])
        return next(rule(checks.Exam(c)), None)

    c = wave_1d()
    flood = float(np.trapezoid(c.flow, c.t, axis=0).max()) * 3600 / 43560
    f = ask(("7698", 5000.0, "", 200.0, 0.3 * flood), ("6109", 8000.0, "", 100.0, 0.2 * flood), ("5000", 9000.0, "Behind the levee", 100.0, 0.2 * flood))
    assert f.severity == "check" and f.says.startswith("At 2 places from 0.9 to 1.5 miles below the dam (river stations 7698 to 6109) ") and " 50% of this flood" in f.says and "No map shows it" in f.says
    assert "7698" in f.evidence[0] and "200 cfs" in f.evidence[0] and f.places[0].mile == pytest.approx(0.95, abs=0.05) and f.numbers["has"] == pytest.approx(0.5 * flood)
    one = ask(("7698", 5000.0, "", 20.0, 0.05 * flood))
    assert one.severity == "note" and one.says.startswith("At 0.9 miles below the dam (river station 7698) ")
    assert ask(("7698", 5000.0, "", 20.0, 0.01 * flood)) is None and ask(("7698", 5000.0, "Pond", 500.0, 0.5 * flood)) is None and ask() is None


def test_a_flood_that_leaves_over_the_levees_is_not_held_by_a_road():
    import numpy as np

    from openeap.expert import checks

    def ask(aside):
        c = wave_1d(sideways=[{"rs": "7698", "s_ft": 8000.0, "to": "", "peak_cfs": aside, "acft": 20.0}])
        low = c.s > 7900.0
        c.flow[:, low] *= 0.2
        c.along["path_top"] = np.where(low, c.along["path_top"], np.maximum(c.along["path_top"], np.interp(7900.0, c.s, c.along["path_top"]) + 12.0))
        c.dam.update(breach=True, bottom_width_ft=50.0, breach_hr=1.0)
        return next(checks.flood_stopped(checks.Exam(c, {"peak.vs_own_breach": 0.0, "breach.wanted": 1.0})), None)

    assert "stops most of this flood" in ask(50.0).says and ask(700.0) is None


def test_a_flood_that_hec_ras_itself_stops_at_a_road_has_one_reason():
    """HEC-RAS's table for the road let next to nothing over it. The question about something across the valley said that a closed road does that."""
    import numpy as np

    from openeap.expert import checks

    def ask(shut, at=7800.0):
        c = wave_1d(roads=[{"rs": "4900", "s_ft": at, "table_cfs": 90.0, "flow_cfs": 90.0, "step": None, "part": None, "shut": {"table_cfs": 90.0, "crest_cfs": 9000.0, "over_ft": 11.0} if shut else None}])
        low = c.s > 7900.0
        c.flow[:, low] *= 0.1
        c.along["path_top"] = np.where(low, c.along["path_top"], np.maximum(c.along["path_top"], np.interp(7900.0, c.s, c.along["path_top"]) + 12.0))
        c.dam.update(breach=True, bottom_width_ft=50.0, breach_hr=1.0)
        e = checks.Exam(c, {"peak.vs_own_breach": 0.0, "breach.wanted": 1.0})
        return [f.id for f in [*checks.road_part(e), *checks.flood_stopped(e)]]

    assert ask(False) == ["flood_stopped"] and ask(True) == ["road_part"] and ask(True, at=9000.0) == ["road_part", "flood_stopped"]
    assert ask(True, at=2000.0) == ["road_part"]  # what is left of the flood below such a road means nothing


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
    f = across(6.0, cell=20.0)["cells_coarse"]  # 34 cfs below a dry dam in South Carolina: OpenEAP lays no smaller cells
    assert f.severity == "check" and "only about 6 ft wide" in f.says and "20 ft is the smallest cell that OpenEAP lays" in f.says and f.numbers["least"]
    assert across(6.0, cell=20.0, flood="sdf")["cells_coarse"].severity == "wrong"
    f = across(4200.0, cell=600.0, flood="sdf")["cells_coarse"]  # wide enough for seven cells, but six times the cells that this model should have
    assert f.severity == "check" and "6 times the 100 ft" in f.says and f.numbers["expected"] == pytest.approx(100.0) and "cells_coarse" not in across(4200.0, cell=375.0, flood="sdf")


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
    # a railroad right below the dam in South Carolina held all but 15 cfs back: one place says nothing about the cells across the flood
    assert np.isnan(look([900.0] + [20.0] * 20, [90.0] + [15.0] * 20, 20)["cells.across"]) and look([900.0] * 3 + [20.0] * 18, [90.0] * 3 + [15.0] * 18, 18)["cells.across"] == pytest.approx(1.8)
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
    said = lambda when, share=0.99: {f.id for f in checks.examine(c, {"breach.wanted": 1.0, "run.peaks_at_end": 0.0, "run.last_share": share, "run.last_vs_dam": -0.1, "run.last_peak_when": when})}  # noqa: E731
    assert "run_short" in said(0.97) and "run_short" not in said(0.5)
    assert "run_short" not in said(0.87, share=0.84)  # in North Carolina the peak had passed the last place 80 minutes before the end, and a sixth of the flood was gone
    assert "run_short" not in said(0.9, share=0.95)  # and at another dam there 45 minutes before the end: the flow was down by a twentieth, the water by 0.6 ft
    c.flow = np.tile(np.linspace(414.0, 421.0, 21), (len(t), 1))  # in Rhode Island the pond above a closed road had let its most through: less water comes from above than passes the last place
    assert "run_short" not in said(0.97)
    c.flow = np.tile(np.linspace(650.0, 421.0, 21), (len(t), 1))  # and here more is on its way
    assert "run_short" in said(0.97)
    c.flow = np.zeros((0, 0))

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
            assert ("run_short" in f) == rising, (peaks, storm)
            if "run_short" in f:
                late = f["run_short"]
                assert "still rising" in late.says and ("side streams" in late.says, late.severity) == ((True, "check") if storm == "sdf" else (False, "wrong")) and "closed road" not in late.says


@pytest.mark.parametrize("peak, comes, above, rise, how", [(1000.0, 25.0, 0.0, 0.8, "note"), (1000.0, 25.0, 0.0, 1.6, "wrong"), (1000.0, 70.0, 0.0, 0.8, "wrong"), (1000.0, 25.0, 300.0, 0.8, "wrong"),
                                                           (20000.0, 450.0, 0.0, 0.8, "note"), (20000.0, 600.0, 0.0, 0.8, "wrong")])
def test_a_little_water_that_still_comes_when_the_run_ends_is_no_flood_that_is_missing(peak, comes, above, rise, how):
    """In New York closed roads stopped a small flood. Three days later 27 cfs more than at the start ran through the flat valley miles below, still a little more from hour to hour, and the plan could not go on."""
    import numpy as np

    from openeap.expert import checks

    c = wave_1d()
    far = c.s > 9000.0
    c.flow = np.where(far, 20.0, c.flow * peak / 1000.0) + np.outer(c.t / c.t[-1], np.where(far, comes, above))
    c.level = np.where(far, c.level[0] + np.outer(c.t / c.t[-1], np.full(len(c.s), rise)), c.level)
    c.series["dam_flow"] = c.flow[:, 0]
    c.along.update(q_peak=c.flow.max(axis=0), t_peak=c.t[c.flow.argmax(axis=0)], top=c.level.max(axis=0), t_top=c.t[c.level.argmax(axis=0)])
    found = {f.id: f for f in checks.examine(c)}["run_short"]
    assert found.severity == how and "still rising" in found.says
    assert (f"no more than {comes:.0f} cfs over the first flow came there or were on their way, and the water stood 0.8 ft higher" in found.says) == (how == "note"), found.says


def test_a_run_that_ends_while_the_water_still_rises_behind_a_closed_road_is_asked_about():
    """In Pennsylvania a closed road held a small flood. Half an hour after the flow had peaked the pond was 9.7 ft lower than it became, and no check looked at levels."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case
    from openeap.expert.signs import signs

    def run(hours: float, river: float = 0.0):
        t = np.arange(0.0, hours + 0.01, 1 / 12)
        c = Case(kind="2d", t=t, known={"flood": "sunny_day"})
        c.s = np.linspace(100.0, 8000.0, 12)
        out = 4000.0 * np.where(t < 0.5, t / 0.5, np.exp(-(t - 0.5) / 0.6)) + river  # the reservoir empties within some hours
        share = np.r_[np.ones(4), np.linspace(0.9, 0.01, 4), np.zeros(4)]  # a closed road stands behind the eighth place and lets nothing by
        c.flow = np.outer(out, share)
        fills = np.cumsum(out) * 300 / 43560  # acre-feet
        pond = np.interp(fills, [0, 100, 300, 600, 5000], [0, 12, 20, 26, 60])  # its level over the ground
        ground = 100.0 - 0.002 * c.s
        c.level = np.column_stack([np.maximum(ground[i] + 0.3 * share[i] * (out / 100) ** 0.6, ground[7] + pond if i < 8 else ground[i]) for i in range(12)])
        c.series.update(dam_flow=out, pool=130.0 - np.interp(np.cumsum(out), [0, out.sum()], [0, 25]))
        c.dam.update(breach=True, breach_hr=0.0)
        return {f.id: f for f in checks.examine(c, {**signs(c), "breach.wanted": 0.0}) if f.id == "run_short"}

    early = run(1.0)["run_short"]
    assert early.severity == "wrong" and "still rising" in early.says and "closed road" in early.says and early.places[0].mile < 1.0
    assert not run(8.0)  # the pond has stopped
    assert not run(8.0, river=8.0)  # only the stream still fills it, for days



def test_a_flow_at_the_dam_that_is_not_what_the_pool_lost_is_told():
    """HEC-RAS wrote 29% too little at a dam in Pennsylvania, and up to 42% too much at one in Arkansas, because the flow jumped from one step to the next."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    t = np.arange(0.0, 5.01, 1 / 12)
    real = 20000.0 * np.exp(-(((t - 1.0) / 0.5) ** 2)) + 1000.0

    def said(shown, known=None, river=0.0):
        c = Case(kind="2d", t=t, known=known or {}, flow=np.full((len(t), 1), river))
        c.series.update(dam_flow=shown, pool=np.linspace(130.0, 110.0, len(t)), pool_volume=3000.0 - np.cumsum(np.r_[0.0, (real[1:] + real[:-1]) / 2 * 300.0]) / 43560.0)
        c.dam.update(breach=True, breach_hr=0.0, bottom_width_ft=50.0, bottom_ft=100.0, left_slope=1.0, right_slope=1.0, formed_hr=0.5)
        return {f.id: f.severity for f in checks.examine(c)}.get("flow_flips")

    assert said(real) is None and said(0.97 * real) is None
    assert said(0.71 * real) == "check"  # always the low step
    assert said(0.71 * real, {"suggested": {"step_s": 5.0}}) == "note"  # OpenEAP's own results take what the pool lost
    assert said(np.where(np.arange(len(t)) % 2 == 0, 1.3, 0.7) * real) is not None  # high and low by turns: their average is right
    assert said(0.5 * real) == "wrong" and said(0.5 * real, river=100000.0) == "wrong"
    assert said(0.5 * real, river=5e6) is None  # a dam in New York held the whole storm back but for 1 cfs, and the side streams brought 43,900


def test_a_breach_deep_in_water_whose_flow_jumps_after_the_peak_is_read_from_the_pool():
    """A dam in Pennsylvania, 2D, OpenEAP's own settings: from an hour after the peak on HEC-RAS wrote 0 and 150,000 cfs by turns, while the pool lost 75,000. The peak had been 88,800."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case
    from openeap.expert.signs import Look

    t = np.arange(0.0, 6.001, 1 / 120)
    real = 20000.0 * np.exp(-(((t - 2.0) / 1.2) ** 2)) + 3000.0
    curve = np.array([[100.0, 0.0], [130.0, 9000.0]])
    pool = np.interp(8400.0 - np.cumsum(np.r_[0.0, (real[1:] + real[:-1]) / 2 * 30.0]) / 43560.0, curve[:, 1], curve[:, 0])

    def look(drowned=0.97, **plan):
        jumps = np.where(t > 3.0, np.where(np.arange(len(t)) % 2 == 0, 2.1, -0.1), 1.0) * real
        c = Case(kind="2d", t=t[::10], known={"flood": "sdf", "suggested": {"step_s": 6.0}})
        c.plan.update({"submergence": 3.0, "step_s": 6.0, "courant_min": 0.1, **plan})
        c.reservoir["curve"] = curve.tolist()
        c.series.update(dam_flow=jumps[::10], pool=pool[::10], tail=100.0 + drowned * (pool[::10] - 100.0), breach_bottom=np.full(len(c.t), 100.0), pool_volume=np.interp(pool[::10], *curve.T),
                        often_t=t, often_flow=jumps, often_mean=(jumps[1:] + jumps[:-1]) / 2, often_pool=pool)
        c.dam.update(breach=True, breach_hr=0.0, bottom_width_ft=50.0, bottom_ft=100.0, left_slope=1.0, right_slope=1.0, formed_hr=0.5, often={"peak_cfs": float(jumps.max()), "peak_hr": 3.0})
        return Look(c), {f.id: f for f in checks.examine(c)}

    x, found = look()
    assert x.peak == pytest.approx(23000.0, rel=0.01) and x.t[x.i_peak] == pytest.approx(2.0, abs=0.1) and x.jumps_from == pytest.approx(3.0, abs=0.25) and x.jumps_drowned == pytest.approx(0.97)
    f = found["flow_flips"]
    assert f.severity == "note" and "minutes after the peak" in f.says and "97%" in f.says and "take what the reservoir lost" in f.says and "peak_out_of_range" not in found
    for other in (dict(submergence=1.0), dict(step_s=12.0), dict(courant_min=0.45), dict(drowned=0.6)):  # a setting of the user's that makes it jump, or a breach that is not drowned: something is wrong
        assert look(**other)[1]["flow_flips"].severity == "wrong", other


def test_a_flood_of_a_few_minutes_is_compared_on_the_finer_hydrograph(tmp_path):
    """A reservoir of 66 acre-feet in Arkansas ran out in five minutes, between two or three outputs for the maps. The unaltered run looked 6% off."""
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


def test_a_hole_without_a_bottom_is_named_where_the_run_broke_off(tmp_path, monkeypatch):
    """A 1D model in Nebraska with a piping breach 0 ft wide at its bottom: "went unstable" after 13 minutes, with the breach half open, and HEC-RAS said no more than that."""
    import h5py
    import numpy as np

    from openeap.expert import case, others

    t = np.arange(0.0, 0.217, 1 / 60)
    pool, bottom = 250.0 - 0.1 * t, np.where(t > 0, 230.2 - 40 * t, np.nan)
    (tmp_path / "a.p01").write_text("Breach Loc=                ,                ,        ,True,Dam             \nBreach Method= 0 \nBreach Geom=98.1,0,210.4,2,2,True,0.5,230.2,0.43,2.6\n"
                                    "Breach Start=True,250,,\nBreach Progression= 2 \n       0       0       1       1\n")
    with h5py.File(tmp_path / "a.p01.hdf", "w") as f:
        f.create_group("Plan Data/Plan Information").attrs["Plan Filename"] = "a.p01"
        f[f"{case.SERIES}/Time"] = t / 24.0
        g = f.create_group(f"{case.SERIES}/SA 2D Area Conn/Dam")
        for name, columns, values in (("Structure Variables", ("Total Flow", "Weir Flow", "Stage HW", "Stage TW"), (5 + 0 * t, 5 + 0 * t, pool, pool - 25)),
                                      ("Breaching Variables", ("Stage HW", "Stage TW", "Bottom-Width", "Bottom-Elevation", "Left Side Slope", "Right Side Slope", "Breach Flow"),
                                       (pool, pool - 25, 0 * t, bottom, 0 * t, 0 * t, 0 * t))):
            g[name] = np.column_stack(values)
            g[name].attrs["Variable_Unit"] = np.array([[c.encode(), b"-"] for c in columns])
        g["Breaching Variables"].attrs["Breach at Time (Days)"] = 0.0
        r = case.Reader(f, tmp_path / "a.p01.hdf")
        r.c = c = case.Case(kind="1d", t=t, finished=False, messages="1D Solution went unstable")
        case._dam(r)
    monkeypatch.setattr(case, "read_ras", lambda hdf: c)
    seen = others.look_over(tmp_path / "a.p01.hdf")
    assert not seen.finished and [f.id for f in seen.found[:2]] == ["ras_unstable", "breach_no_bottom"]
    assert seen.found[1].severity == "check" and seen.found[1].says.startswith("This may have led to it: The dam fails by piping, and the breach is 0.0 ft wide at its bottom")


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


def test_a_reservoir_that_opens_wider_than_any_valley_is_asked_about():
    """The volumes that the inventory has for a dam in Pennsylvania, at levels that don't go with them: 13,430 acre-feet 1 ft below the top of the dam and 25,114 at the top. The design storm vanished in it."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case
    from openeap.expert.signs import widening

    z = np.linspace(100.0, 187.0, 88)
    law = lambda b, at=86.0, v=13430.0: np.column_stack([z, v * ((z - 100.0) / at) ** b])  # noqa: E731
    assert widening(law(3.0), 186.0, 187.0) == pytest.approx(3.0, abs=0.01) and widening(law(54.0), 186.0, 187.0) == pytest.approx(54.0, abs=0.5)
    assert widening(law(3.0)[40:], 186.0, 187.0) != widening(law(3.0)[40:], 186.0, 187.0)  # it begins with water in it: nan
    assert widening(np.vstack([[0.0, 0.0], law(3.0)[1:]]), 186.0, 187.0) == pytest.approx(3.0, abs=0.1)  # its first row only says that there is no water at 0 ft
    assert widening(law(3.0), 186.0, 187.0, bed=140.0) < 2.0  # the ground at the dam's foot lies higher than the lowest row

    def asked(curve, top=187.0, **known):
        t = np.arange(0.0, 6.01, 1 / 12)
        c = Case(kind="2d", t=t)
        c.series.update(pool=np.full(len(t), 186.0), tail=np.full(len(t), 101.0), dam_flow=np.full(len(t), 50.0))
        c.dam.update(breach=False, name="Dam", crest=[[0.0, top], [500.0, top]])
        c.s = np.linspace(50.0, 10000.0, 21)
        c.along.update(bed=100.0 - 0.002 * c.s, path_s=c.s, path_bed=100.0 - 0.002 * c.s)
        c.reservoir["curve"] = curve.tolist()
        c.known = known
        return {f.id: f for f in checks.examine(c)}.get("storage_widens")

    f = asked(law(54.0))
    assert f.severity == "check" and "the storage curve gains 11,600 acre-feet. For that the lake would have to cover 11,600 acres there, and right below that level it has 6,290." in f.says and "with the 54th power of the depth" in f.says, f.says
    assert not asked(law(3.0)) and not asked(law(8.0))  # a flat shore: 8.2 is the highest that the ground around a real lake gave
    assert not asked(law(54.0), suggested={"step_s": 5.0})  # its own list asks about the volumes before the run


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


def test_a_look_that_breaks_off_is_no_secret(monkeypatch):
    """At one dam in Kansas the check of the lower end broke in all of its 1D runs, and nobody would have known."""
    import numpy as np

    from openeap.expert import checks, signs

    c = wave_1d()  # all sections of the last half of the valley stand close together at its end
    s = c.along["path_s"] = np.r_[np.linspace(0, 8000, 26), np.linspace(14900, 15000, 5)]
    c.along["path_bed"], c.along["path_top"] = 600.0 - 0.01 * s, 604.0 - 0.01 * s
    empty = wave_1d()  # HEC-RAS wrote nothing about the dam
    empty.dam["set"] = {"trigger_ft": 630.0}
    empty.series["pool"] = empty.series["dam_flow"] = np.zeros(0)
    for one in (c, empty):
        assert "check_broke" not in {f.id for f in checks.examine(one)} and not one.gaps
    empty.gaps.append("dam: no dam (no connection or inline structure with results)")  # what a model does not have is no look that broke
    assert "check_broke" not in {f.id for f in checks.examine(empty)}

    def _edges(x, c, o):
        raise IndexError("index 0 is out of bounds")

    def narrow_roads(e):
        raise ValueError("no road")

    monkeypatch.setattr(signs, "_edges", _edges)
    f, = [f for f in checks.examine(wave_1d()) if f.id == "check_broke"]
    assert f.severity == "note" and "A look of OpenEAP's at this run broke off" in f.says and "the edges of the model and its lower end" in f.says and "IndexError" in f.evidence[0]
    monkeypatch.setattr(checks, "RULES", [*checks.RULES, narrow_roads])
    f, = [f for f in checks.examine(wave_1d()) if f.id == "check_broke"]
    assert f.says.startswith("2 looks of OpenEAP's at this run broke off") and f.says.endswith("lower end and narrow roads here.") and len(f.evidence) == 2


def test_a_result_that_could_not_be_read_does_not_count_as_checked():
    from openeap.expert import checks
    from openeap.expert.case import Case

    part, none = wave_1d(), Case(kind="", finished=True)
    part.gaps.append("read quality: KeyError: 'Maximum Iterations'")
    none.gaps.append("read two: AttributeError: 'NoneType' object has no attribute 'astype'")
    f, = [f for f in checks.examine(part) if f.id == "check_broke"]
    assert f.severity == "note" and f.says.endswith("So nobody has checked HEC-RAS's own errors and iterations here.") and f.evidence == part.gaps
    f, = [f for f in checks.examine(none) if f.id == "check_broke"]
    assert f.severity == "check" and "HEC-RAS finished this run" in f.says and "nobody has checked this run" in f.says
    none.finished = None  # a run that did not finish has other findings
    assert not [f for f in checks.examine(none) if f.id == "check_broke"]


def test_sections_that_suit_the_largest_flood_are_not_asked_about_for_a_smaller_one():
    """Samuels' limit goes down with the depth. At a dam in Vermont a third of the distance changed the sunny-day flood's peaks by 2%."""
    from openeap.expert import checks

    def run(gap, suggested):
        return {f.id: f for f in checks.examine(wave_1d(gap, suggested))}.get("sections_sparse")

    f = run(500.0, 500.0)
    assert f.severity == "note" and "500 ft apart" in f.says and "names 30 ft" in f.says
    assert run(1500.0, 500.0).severity == "check" and run(500.0, None).severity == "check"  # three times as far apart as OpenEAP would have them; a model it knows nothing about
    f = run(640.0, 500.0)  # a little farther, but this flood is small: at two dams in the Carolinas such a flood ran out within six miles
    assert f.severity == "check" and "names 30 ft" in f.says and f.numbers["expected"] == pytest.approx(500.0)


def test_a_section_that_ends_where_the_next_one_begins_is_not_too_short(tmp_path):
    """At the inside of a bend in Oklahoma FEMA's sections stand together like the spokes of a wheel, 3 to 14 ft apart, and the check asked why they end under water (find 370). Sections side by side in a straight valley don't meet."""
    import h5py
    import numpy as np

    from openeap.expert.case import Reader, _at_another

    lines = [[(0, 0), (500, 0), (1000, 0)], [(8, 6), (300, 400)], [(20, 1000), (1000, 1000)], [(20, 1022), (1000, 1022), (1000, 1022)], [(1060, 1022), (2000, 1022)]]  # the last one begins 60 ft past the end of the one before it
    path = tmp_path / "x.hdf"
    with h5py.File(path, "w") as f:
        n = np.array([len(q) for q in lines])
        f["Geometry/Cross Sections/Polyline Info"] = np.column_stack([np.r_[0, np.cumsum(n)[:-1]], n, 0 * n, 0 * n + 1])
        f["Geometry/Cross Sections/Polyline Points"] = np.array([p for q in lines for p in q], float)
    with h5py.File(path, "r") as f:
        assert _at_another(Reader(f, path), [0, 1, 2, 3]).tolist() == [[False, False], [True, False], [False, False], [False, False]]


def test_a_creek_that_is_gone_from_femas_sections_is_named():
    """In the exam on FEMA's rivers a creek filled up to the height of its water by 5 to 10 ft at every section got no question: only FEMA's file knows where the bed is (find 372). The whole model on another datum is another mistake."""
    import numpy as np

    from openeap.expert import checks

    def run(more, some=1.0):
        c = wave_1d()
        n = len(c.s)
        rs, bed = [str(9000 - 10 * i) for i in range(n)], np.array(c.along["path_bed"], float)
        now = bed + np.where(np.arange(n) < some * n, more, 0.0)
        c.mesh.update(path_rs=rs, stations=rs)
        c.along.update(path_bed=now, path_channel=now)
        c.known["fema"] = [[r, float(z), 1000.0, 1100.0, 500.0, 0.04] for r, z in zip(rs, bed)]
        return {f.id: f for f in checks.examine(c)}.get("creek_filled")

    wave = 7.0 + 2.0 * np.sin(np.arange(31))
    f = run(wave)
    assert f.severity == "wrong" and "At 31 of the 31 cross sections" in f.says and "by 7.0 ft in the middle" in f.says and "no longer confirm" in f.says and run(wave, some=0.3).severity == "wrong"
    assert run(0.0) is None and run(7.0) is None and run(-wave) is None and run(30 * wave) is None and run(wave, some=0.08) is None  # one or two sections may be another matter (section_spike)


def test_the_roughness_of_femas_sections_is_held_against_femas():
    """FEMA's levels confirm its model with FEMA's roughness. In Oklahoma (OK02087) it is twice what the land cover gives, and the check asked about it (find 371). A roughness that somebody changed since shows much sooner."""
    import numpy as np

    from openeap.expert import checks, signs

    def run(n, theirs=0.12, share=1.0):
        c = wave_1d()
        rs = [str(9000 - 10 * i) for i in range(len(c.s))]
        c.mesh["stations"], a = rs, np.ones(len(c.s))
        c.along.update(n=n * a, n_channel=0.8 * n * a, n_beside=1.6 * n * a)
        c.known["suggested"].update(n=0.055, channel_n=0.04)
        if theirs:
            c.known["fema"] = [[r, 500.0, 1000.0, 1100.0, 500.0, 0.8 * theirs] for r in rs[:int(share * len(rs))]]
        assert signs.signs(c)["rough.vs_suggested"] == pytest.approx(np.log(n / (theirs if theirs and share > 0.5 else 0.055)))
        return next((f for f in checks.examine(c) if f.id in ("n_low", "n_high")), None)

    assert run(0.12) is None and run(0.12, theirs=None).id == "n_high" and run(0.12, share=0.4).id == "n_high"  # few of FEMA's sections say nothing about the others
    assert run(0.15).severity == "check" and "FEMA's model" in run(0.15).says and run(0.15).numbers["expected"] == pytest.approx(0.12) and run(0.06).severity == "wrong" and run(0.06).id == "n_low"


def test_what_femas_own_model_has_so_is_no_question():
    """FEMA's sections are surveyed: a scour hole, a wide channel or a long way between two of them is no mistake of the user's. A section that was changed since stays one."""
    import numpy as np

    from openeap.expert import checks

    def run(ident, hole=(), channel=100.0, given=True, gone=0, scour=20.0):
        c = wave_1d(1500.0)
        n = len(c.along["path_bed"])
        rs = [str(9000 - 10 * i) for i in range(n)]
        bed = np.array(c.along["path_bed"], float)
        theirs = bed.copy()
        theirs[4] -= scour  # FEMA's own model has a hole there
        now = theirs.copy()
        for i, deep in hole:
            now[i] -= deep
        c.along.update(path_bed=now, path_channel=now, channel=np.full(len(c.s), channel), low_width=np.full(len(c.s), 4.0))
        c.mesh.update(path_rs=rs, stations=[rs[int(np.argmin(np.abs(c.along["path_s"] - s)))] for s in c.s])
        if given:
            c.known["fema"] = [[r, float(z), 1000.0, 1100.0] for r, z in zip(rs, theirs)] + [["1", 0.0, 0.0, 1.0]] * gone
        return {f.id: f for f in checks.examine(c)}.get(ident)

    f = run("section_spike")
    assert f.severity == "note" and "FEMA's own model has it so" in f.says and run("section_spike", given=False).severity in ("check", "wrong")
    f = run("section_spike", hole=[(8, 12.0)])  # smaller than FEMA's own hole, but not FEMA's
    assert f.severity in ("check", "wrong") and "river station 8920" in f.says and "FEMA" not in f.says
    assert run("section_spike", hole=[(3, -30.0)]).severity in ("check", "wrong")  # the one beside it was changed
    f = run("banks_wide")
    assert f.severity == "note" and "FEMA's own model has them there" in f.says and run("banks_wide", channel=140.0).severity == "wrong" and run("banks_wide", given=False).severity == "wrong"
    f = run("sections_sparse", scour=0.0)
    assert f.severity == "note" and "as in FEMA's own model" in f.says and run("sections_sparse", gone=1, scour=0.0).severity == "check"  # one of FEMA's sections is missing


@pytest.mark.parametrize("given, severity", [(None, "check"), (200.0, "note"), (10.0, "check")])
def test_a_reach_length_that_femas_own_file_has_wrong_is_no_question(given, severity):
    """South Carolina: a section stands 10 ft below another one, whose length still goes to the next but one, 200 ft away. The user can't know better than the published model."""
    from openeap.expert import checks

    c = wave_1d(1500.0)
    c.mesh["length_odd"] = ["8920", 200, 10]
    if given:
        c.known["fema"] = [["8920", 500.0, 1000.0, 1100.0, given]]
    f = {f.id: f for f in checks.examine(c)}["lengths_wrong"]
    assert f.severity == severity and ("FEMA's own model has it so" in f.says) == (severity == "note")


@pytest.mark.parametrize("fema", [False, True])
def test_water_over_the_ends_of_femas_sections_has_another_way_out(fema):
    """FEMA's end at its 100-year flood. OpenEAP makes them as long as it can by itself, so the list's margin changes nothing there: only 2D does."""
    from types import SimpleNamespace

    from openeap.expert import checks, fixes
    from openeap.hec.settings import Var

    c = wave_1d(1500.0)
    c.mesh.update(edge_wet=20, edge_cells=60, edge_deepest_ft=9.0, edge_at=[["8920", 9.0], ["8910", 4.0]])
    if fema:
        c.known["fema"] = [["8920", 500.0, 1000.0, 1100.0]]
    f = {f.id: f for f in checks.examine(c)}["sections_narrow"]
    assert f.severity == "wrong" and ("FEMA drew its cross sections for the 100-year flood" in f.says) == fema
    of = lambda key, now, choices=None: Var(key, "ras", "", key, now, "", "", value=now, choices=choices or {}, kind="choice" if choices else "number")  # noqa: E731
    ways = fixes.ways(f, fixes.Desk({"ras": SimpleNamespace(vars=[of("margin_ft", 500.0), of("xs_rise", 0.0), of("method", "1d", {"1d": "1D", "2d": "2D"})])}))
    assert ("margin_ft" in str([w.changes for w in ways])) != fema and any(w.changes.get("ras", {}).get("method") == "2d" and ("no longer confirm" in w.effect) == fema for w in ways)


def test_sections_far_apart_that_samuels_would_allow_are_measured_against_openeaps_own_spacing():
    """The text said "1,404 ft apart, and the rule asks for about 4,340 ft or less": no reason to ask at all."""
    from openeap.expert import checks

    def run(suggested, slope):
        c = wave_1d(1400.0, suggested)
        bed = 500.0 - slope * c.s
        rise = bed - c.along["bed"]
        c.along.update(bed=bed, top=c.along["top"] + rise)
        c.level = c.level + rise
        for k in ("path_bed", "path_top"):
            if k in c.along:
                c.along[k] = c.along[k] + rise
        return {f.id: f for f in checks.examine(c)}.get("sections_sparse")

    f = run(700.0, 0.0002)
    assert "1,400 ft apart, 2 times the 700 ft that OpenEAP takes at most" in f.says and "allows up to" in f.says and "or less" not in f.says
    assert run(None, 0.0002) is None  # a study's own sections, close enough by the rule


def test_a_stream_too_steep_for_1d_is_named_as_the_cause_of_the_swings():
    """Below a dam in New Hampshire the stream falls 135 ft within 600 ft. HEC gives 1 in 10 as the limit for 1D."""
    import numpy as np

    from openeap.expert import checks, fixes
    from openeap.expert.case import Case

    miles = np.array([0.0, 0.1, 0.2, 0.3, 0.41, 0.43, 0.45, 0.47, 0.49, 0.53, 0.7, 1.0, 1.5, 2.0, 2.5, 3.0])
    bed = np.array([613.0, 586.0, 556.0, 531.0, 518.7, 495.2, 467.1, 441.4, 426.8, 383.5, 383.0, 326.4, 326.3, 326.2, 326.0, 325.0])

    def run(steep=True, swings=False, quarry=False):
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
        if quarry:  # as below a dam in Ohio: the deep ground lies in the cross sections, but beside the creek
            c.along["path_channel"] = np.interp(miles, [0, 3], [613.0, 325.0])
        c.known = {"flood": "sdf_no_breach", "dam": {"crest_ft": 650.0, "bed_ft": 613.0, "height_ft": 37.0}}
        return {f.id: f for f in checks.examine(c)}

    assert "steep_1d" not in run(steep=False) and "steep_1d" not in run(quarry=True)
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

    def run(*waves, cfs_per_ft=1000.0, loss=None, first=20):
        c = Case(kind="1d", t=t, s=s)
        bed, hump = 600.0 - s / 500, lambda at, wide: np.exp(-(((t[:, None] - at - s[None, :] / 30000) / wide) ** 2))
        c.flow = 5000.0 * hump(3.0, 1.0) + 100.0
        for at, wide, much in waves:
            c.flow[:, first:] += much * hump(at, wide)[:, first:]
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
    assert "at 10 more of the 31 places" in f.says and f.says.endswith("times.") and "model ends" not in f.says
    end = run(*quick, first=30)["oscillation"]
    assert end.places[0].mile > 2.8 and "The model ends there, and the places above it are calm." in end.says and "more of the" not in end.says
    # above an open road across a plain in Illinois a loss coefficient was the cause, and the depths moved by inches
    at = np.arange(31) == int(np.abs(s - 5280 * f.places[0].mile).argmin())
    assert "up to 0.5" in run(*quick, loss=0.5 * at)["oscillation"].says and "Loss coefficients" not in run(*quick, loss=0.5 * np.roll(at, -5))["oscillation"].says
    says = run(*quick, cfs_per_ft=10000.0)["oscillation"].says
    assert "moves by 0." in says and "hardly touched" in says
    # above the mouth of a stream eight times as large in South Carolina: 5,000 cfs go up and down by 500 from minute to minute for hours, and the level stands still
    small = [(1.0 + 0.1 * k, 0.02, 400.0) for k in range(60)]
    f = run(*small, cfs_per_ft=10000.0)["oscillation"]
    assert f.severity == "note" and "of its peak from one result to the next" in f.says and "Take the flow from the places beside this one" in f.says
    assert run(*small, cfs_per_ft=500.0)["oscillation"].severity != "note"  # there the level moves with it


def test_a_1d_flow_that_jumps_between_the_measured_places_is_seen():
    """Below a dam in Ohio 25 places were measured on 15 miles of river with 177 cross sections. Between two of them the flow of a flood jumped between 9,000 and 380,000 cfs for a quarter of a mile, and no check
    spoke of it."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case, _in_the_flood

    t, s, every = np.arange(0.0, 12.01, 1 / 60), np.arange(0.0, 15001.0, 500.0), np.arange(0.0, 15001.0, 100.0)
    flood = 5000.0 * np.exp(-((t - 4.0) ** 2)) + 50.0
    q = np.repeat(flood[:, None], len(every), axis=1)
    zigzag = np.where(np.arange(len(t)) % 2, 1.0, -1.0)
    during, late = q.copy(), q.copy()
    during[:, 71:75] += (2000.0 * zigzag * ((t > 4.0) & (t < 4.3)))[:, None]  # between the places at 7,000 and at 7,500 ft
    late[:, 71:75] += (1500.0 * zigzag * ((t > 9.0) & (t < 9.3)))[:, None]  # small ones after the flood has passed

    def said(flow, factor=1.0):
        c = Case(kind="1d", t=t, s=s, flow=np.repeat(flood[:, None], 31, axis=1), level=np.repeat(600.0 + flood[:, None] / 1000, 31, axis=1) - s / 500)
        c.series.update(dam_flow=flood, pool=np.full(len(t), 640.0))
        c.dam.update(breach=False, name="Dam", crest=[[0.0, 650.0], [500.0, 650.0]])
        c.along.update(bed=595.0 - s / 500, top=c.level.max(axis=0), q_peak=c.flow.max(axis=0), path_s=every, path_swings=factor * _in_the_flood(flow, t))
        c.mesh["path_rs"] = [str(int(15000 - x)) for x in every]
        c.known = {"flood": "sdf_no_breach", "dam": {"crest_ft": 650.0, "bed_ft": 595.0, "height_ft": 55.0}}
        return [f for f in checks.examine(c) if f.id == "oscillation"]

    f, = said(during)
    assert f.severity == "wrong" and "river station 7" in f.says and "at 4 cross sections in a row" in f.says and "many feet too high" in f.says and 1.3 < f.places[0].mile < 1.5
    assert _in_the_flood(late, t).max() < 0.3 < 1.0 < _in_the_flood(during, t).max() and said(late) == said(q) == []
    f, = said(during, 1.5 / _in_the_flood(during, t).max())
    assert f.severity == "check"
    assert len(_in_the_flood(q[:3], t[:3])) == len(every)  # a run of three results


def test_an_empty_reservoir_that_rocks_with_the_water_below_it_is_a_note():
    """At a dam in Arkansas the flow through the breach went to and fro by 150 of 17,000 cfs for four hours, long after the flood, with the water level on both sides. The first place below the dam
    went with it, and OpenEAP asked about a mistake of the computation."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    t, s, one = np.arange(0.0, 12.01, 1 / 60), np.arange(0.0, 15001.0, 500.0), np.ones(31)

    def run(late=0.0, below=0.0):
        c = Case(kind="1d", t=t, s=s)
        bed, zig = 600.0 - s / 500, (np.arange(len(t)) % 2)[:, None]
        c.flow = 17000.0 * np.exp(-(((t[:, None] - 2.1 - s[None, :] / 30000) / 0.5) ** 2)) + 320.0
        c.flow[:, :2] += late * zig * (t[:, None] > 5.0)
        c.flow[:, 15:20] += below * zig * (np.abs(t[:, None] - 2.4) < 0.8)
        c.level = bed + 5.0 + c.flow / 1000
        c.series.update(dam_flow=c.flow[:, 0], pool=np.interp(t, [0, 2, 3], [640.0, 640.0, 605.0]))
        c.dam.update(breach=True, breach_hr=2.0, bottom_width_ft=40.0, name="Dam", crest=[[0.0, 650.0], [500.0, 650.0]])
        c.along.update(bed=bed, top=c.level.max(axis=0), q_peak=c.flow.max(axis=0), t_peak=t[c.flow.argmax(axis=0)], t_top=t[c.level.argmax(axis=0)], area=900.0 * one, width=120.0 * one, n=0.05 * one,
                       path_s=s, path_bed=bed, path_top=c.level.max(axis=0))
        c.known = {"flood": "sdf", "dam": {"crest_ft": 650.0, "bed_ft": 600.0, "height_ft": 50.0}}
        return {f.id: f for f in checks.examine(c)}.get("oscillation")

    assert run() is None
    f = run(late=75.0)
    assert f.severity == "note" and "After the reservoir has run out" in f.says
    for late in (0.0, 75.0):  # what swings while the flood is there is asked about, with or without that
        f = run(late, below=700.0)
        assert f.severity == "check" and "miles below the dam goes up and down" in f.says and f.places[0].mile > 1.3 and 1.9 < f.numbers["has"] < 3


def test_water_that_goes_to_and_fro_right_below_a_structure_is_told_as_a_note():
    """At a dam in North Carolina 30,000 cfs came out of the opening of a railroad bank into one cell of a 2D mesh and rocked between it and the next one. The flow 300 ft above and below was calm."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    t, s = np.arange(0.0, 12.01, 1 / 60), np.arange(0.0, 15001.0, 500.0)

    def run(places, part, level=0.0):
        c, zig = Case(kind="2d", t=t, s=s), (np.arange(len(t)) % 2 - 0.5)[:, None] * 2
        c.flow = 17000.0 * np.exp(-(((t[:, None] - 4.0 - s[None, :] / 30000) / 1.5) ** 2)) + 320.0
        c.level = 605.0 - s / 500 + c.flow / 2000
        c.level[:, places] += level * zig * (c.flow[:, places] > 8000.0)
        c.flow[:, places] *= 1.0 + part * zig * (np.abs(t[:, None] - 4.0) > 0.7)
        c.series.update(dam_flow=c.flow[:, 0], pool=np.full(len(t), 640.0))
        c.dam.update(breach=False, name="Dam", crest=[[0.0, 650.0], [500.0, 650.0]])
        c.along.update(bed=600.0 - s / 500, top=c.level.max(axis=0), q_peak=c.flow.max(axis=0), t_peak=t[c.flow.argmax(axis=0)], t_top=t[c.level.argmax(axis=0)])
        c.known = {"flood": "sdf_no_breach", "dam": {"crest_ft": 650.0, "bed_ft": 600.0, "height_ft": 50.0}}
        return {f.id: f for f in checks.examine(c)}.get("oscillation")

    f = run([15], 0.04)
    assert f.severity == "note" and "in 2D the water does that where much of it comes out of a structure" in f.says.replace("In 2D", "in 2D") and "Take the flow from the places beside this one" in f.says and f.places[0].mile == pytest.approx(1.42, abs=0.01)
    assert run([15], 0.0) is None
    assert run([15], 0.2).severity != "note"  # so much that the largest flow is no longer that of the places beside it
    assert run([14, 15, 16, 17], 0.04).severity != "note"  # a longer stretch
    assert run([15], 0.04, level=1.0).severity != "note"  # the level goes up and down with it


def test_water_that_rocks_in_the_pond_above_a_closed_road_is_no_swing():
    """At a dam in South Carolina a bank holds a pond 70 ft deep and miles long. The flood that ran into it made it rock like a lake, by half an inch, and the check asked about a flow that went up and down."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    t, s, one = np.arange(0.0, 12.01, 1 / 60), np.arange(0.0, 15001.0, 500.0), np.ones(31)
    bed, hump = 600.0 - s / 250, lambda at, wide: np.exp(-(((t[:, None] - at - s[None, :] / 30000) / wide) ** 2))

    def run(pond, rocks=1e-5):
        c = Case(kind="1d", t=t, s=s)
        c.flow = 5000.0 * hump(3.0, 1.0) + 100.0
        for k in range(10):
            c.flow[:, 20:28] += 2500.0 * hump(2.0 + 0.2 * k, 0.04)[:, 20:28]
        c.level = np.maximum(bed + 5.0 + c.flow / 10000, pond + rocks * c.flow)
        c.series.update(dam_flow=c.flow[:, 0], pool=np.full(len(t), 640.0))
        c.dam.update(breach=False, name="Dam", crest=[[0.0, 650.0], [500.0, 650.0]])
        c.along.update(bed=bed, top=c.level.max(axis=0), q_peak=c.flow.max(axis=0), t_peak=t[c.flow.argmax(axis=0)], t_top=t[c.level.argmax(axis=0)], area=900.0 * one, width=120.0 * one, n=0.05 * one,
                       path_s=s, path_bed=bed, path_top=c.level.max(axis=0))
        c.known = {"flood": "sdf_no_breach", "dam": {"crest_ft": 650.0, "bed_ft": 600.0, "height_ft": 50.0}}
        return {f.id: f for f in checks.examine(c)}

    assert run(0.0)["oscillation"].severity != "note"  # the same flow in an open valley
    assert "oscillation" not in run(590.0)  # the pond reaches up to mile 0.7 and is 20 to 50 ft deep where the flow goes to and fro
    assert "oscillation" in run(590.0, rocks=2e-4)  # a pond whose level goes up and down by half a foot



def test_a_spillway_that_stands_too_low_is_named():
    """At a dam in Pennsylvania a spillway 16 ft too low took 12% off the design flood, and no check said a word."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    def run(sill, crest=132.0, spillway=125.0):
        t = np.arange(0.0, 6.01, 1 / 12)
        c = Case(kind="1d", t=t)
        c.series.update(pool=120.0 - 0.4 * t, dam_flow=np.full(len(t), 900.0))
        c.dam.update(breach=False, name="Dam", crest=[[0.0, crest], [200.0, crest], [200.0, sill], [260.0, sill], [260.0, crest], [500.0, crest]])
        c.known = {"flood": "sdf_no_breach", "dam": {"crest_ft": 132.0, "bed_ft": 100.0, "height_ft": 32.0, "spillway_ft": spillway}}
        return {f.id: f for f in checks.examine(c)}

    assert not {"spillway_low", "spillway_missing"} & (set(run(125.0)) | set(run(124.6)))
    assert "spillway_missing" in run(132.0, spillway=130.4) and "spillway_missing" not in run(130.4, spillway=130.4)  # 1.6 ft below the crest
    f = run(113.0)["spillway_low"]
    assert f.severity == "wrong" and "at 113.0 ft, 12.0 ft below the spillway's crest (125.0 ft)" in f.says and "900 cfs leave it when the run begins" in f.says
    assert "spillway_low" not in run(118.0, crest=125.0)  # the whole dam 7 ft too low is one mistake, not two


def test_a_reservoir_that_was_given_too_much_water_is_named_though_it_has_run_down(tmp_path):
    """In 1D the river settles for some hours before the run begins. At a dam in Connecticut the pool ran down by 12 ft in that time, and the flood was 5% larger without a word."""
    import h5py
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case, Reader, _reservoir

    def run(given, first=125.5, id="pool_high", **dam):
        t = np.arange(0.0, 6.01, 1 / 12)
        c = Case(kind="1d", t=t)
        c.series.update(pool=np.linspace(first, 105.0, len(t)), dam_flow=np.full(len(t), 900.0))
        c.reservoir["given_ft"] = given
        c.known = {"flood": "sunny_day", "dam": {"crest_ft": 132.0, "bed_ft": 100.0, "pool_ft": 125.0, "height_ft": 32.0, "spillway_ft": 125.0, **dam}}
        return next((f for f in checks.examine(c) if f.id == id), None)

    f = run(131.0)
    assert f.severity == "check" and "gives the reservoir 131.0 ft to start with, 6.0 ft above the normal pool (125.0 ft)" in f.says and "run down to 125.5 ft" in f.says
    assert run(125.0) is None and run(126.0) is None and run(None) is None
    assert "starts with the reservoir at 130.0 ft" in run(130.0, first=130.0).says  # it still stands that high
    assert run(130.0, first=130.0, fails_from_ft=130.0) is None  # the engineer wants the failure to start from there
    assert "starts with the reservoir at 125.5 ft, 4.5 ft below the level that the failure should start from (130.0 ft)" in run(125.5, id="pool_low", fails_from_ft=130.0).says

    with h5py.File(tmp_path / "x.hdf", "w") as h:
        h["Geometry/Storage Areas/Attributes"] = np.array([(b"Pond",), (b"Reservoir",)], dtype=[("Name", "S16")])
        h["Event Conditions/Unsteady/Initial Conditions/Storage Area Names"] = [b"Reservoir       ", b"Pond            "]
        h["Event Conditions/Unsteady/Initial Conditions/Storage Area Elevations"] = [131.0, 90.0]
        r = Reader(h, tmp_path / "x.hdf")
        r.c.dam["up"] = "Reservoir"
        _reservoir(r)
    assert r.c.reservoir["given_ft"] == 131.0


def test_a_pool_that_the_water_below_the_dam_holds_up_is_no_mistake():
    """A closed road 400 ft below a dam in Rhode Island held the river at 203.1 ft, over the dam's crest. HEC-HMS, which lets the outflow fall freely, had the pool at 200.4 ft."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    def run(below):
        t = np.arange(0.0, 6.01, 1 / 12)
        level = np.column_stack([np.linspace(below, below + 6.0, len(t)), np.linspace(188.0, 194.0, len(t))])
        c = Case(kind="1d", t=t, s=np.array([0.0, 1500.0]), level=level, flow=np.full(level.shape, 4000.0))
        c.series.update(pool=np.linspace(203.24, 210.0, len(t)), dam_flow=np.full(len(t), 4000.0))
        c.known = {"flood": "sdf", "dam": {"crest_ft": 198.7, "bed_ft": 179.7, "pool_ft": 196.2, "height_ft": 19.0, "spillway_ft": 197.5},
                   "storm": {"t": [0.0, 9.0, 24.0], "pool": [196.2, 200.4, 211.0], "inflow": [0.0, 8000.0, 40000.0], "outflow": [0.0, 3800.0, 40000.0], "start_hr": 9.0}}
        return next((f for f in checks.examine(c) if f.id == "pool_high"), None)

    assert run(203.14) is None
    f = run(186.0)
    assert f.severity == "check" and "starts with the reservoir at 203.2 ft, 2.8 ft above the pool HEC-HMS has at that hour (200.4 ft)" in f.says


def test_a_dam_that_lets_another_flow_through_than_its_formula_gives_is_named():
    """In New Hampshire HEC-RAS 6.6 let 135 cfs over a spillway for hours and wrote 555 beside it, what its own formula gives at that pool."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case, _passes

    t, s, one = np.arange(0.0, 12.01, 1 / 60), np.arange(0.0, 15001.0, 500.0), np.ones(31)
    flow = 800.0 * np.exp(-(((t - 3.0) / 1.0) ** 2)) + np.where(t > 3, 555.0, 150.0)

    def run(below, dam=flow, side=0.0):
        c = Case(kind="1d", t=t, s=s)
        bed = 600.0 - s / 500
        c.flow = np.tile(below[:, None], (1, 31))
        c.flow[:, 5:] += side
        c.level = bed + 5.0 + c.flow / 1000
        c.series.update(dam_flow=dam, pool=np.full(len(t), 640.0))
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
    # the reservoir holds the whole storm in a dam in New York, and the water of the side streams stands up to the dam and runs back a little
    apart, found = run(np.where((t > 5) & (t < 10), -25.0, 5.0), np.full(len(t), 5.0), side=43000.0)
    assert apart["passes_cfs"] == pytest.approx(-25.0) and "dam_flow_apart" not in found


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

    def run(wave, breaks=6.0, hours=0.3, backed_up=0.0, often=None, size=1.0, fails=False):
        flow = np.stack([100.0 + flood(breaks + 0.2 * m, 9000.0 * np.exp(-0.2 * m)) for m in miles], axis=1)
        flow[1 if often else 0:, 12:] += (wave * np.exp(-t / hours))[1 if often else 0:, None]
        flow *= size
        c = Case(kind="1d", t=t, s=s, flow=flow, level=100 - 0.002 * s + (flow / 100) ** 0.4 + backed_up * t[:, None])
        c.series.update(pool=np.full(len(t), 130.0), dam_flow=size * (100.0 + flood(breaks, 9000.0)))
        c.along.update(q_peak=flow.max(0), t_peak=t[flow.argmax(0)], bed=100 - 0.002 * s, top=108 - 0.002 * s, width=np.full(21, 400.0), channel=np.full(21, 50.0), n_beside=np.full(21, 0.08), n_channel=np.full(21, 0.04),
                       path_bed=100 - 0.002 * s)
        c.dam.update(breach=fails, name="Dam", **({"often": often} if often else {}))
        return {f.id: f for f in checks.examine(c)}

    assert not {"start_jump", "flow_jump_1d"} & set(run(0.0)) and "start_jump" not in run(400.0)  # small against the flood that follows
    assert (f := run(800.0)["start_jump"]).severity == "note" and "only the first hours show that wave" in f.says
    f = run(6000.0)["start_jump"]
    assert f.severity == "wrong" and "2.28 miles" in f.says and "starts with 6,100 cfs and falls to" in f.says and "flow_jump_1d" not in run(6000.0)
    assert run(6000.0, fails=True)["start_jump"].severity == "wrong" == run(6000.0, size=0.0025)["start_jump"].severity
    f = run(6000.0, size=0.0025, fails=True)["start_jump"]  # out of a dry reservoir in Nebraska came 21 cfs
    assert f.severity == "note" and "The failure lets out no more than 22.8 cfs, which stays in the stream's channel" in f.says and "can be that wave's" not in f.says, f.says
    assert "start_jump" not in run(0.0, breaks=0.9)  # a dam that fails as the run starts is the flood itself
    assert "start_jump" not in run(6000.0, backed_up=8.0)  # the river further down rises and holds the water back: less flow, but a higher level
    assert "start_jump" not in run(6000.0, often={"peak_cfs": 9100.0, "peak_hr": 0.04}) and "start_jump" in run(6000.0, often={"peak_cfs": 9100.0, "peak_hr": 6.0})  # a small reservoir that ran out before the second output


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


@pytest.mark.parametrize("si, later, tail", [(False, 300.0, 17.0), (True, 300.0, 17.0), (False, 1000.0, 17.0), (False, 600.0, 23.0)])
def test_the_checks_too_take_the_water_above_a_road_from_the_pond_there(tmp_path, monkeypatch, si, later, tail):
    """What HEC-RAS writes at the section right above a road can stand 11 ft under the pond, where the stream falls steeply under the road. See ras_read.above_roads."""
    import h5py
    import numpy as np

    from openeap.expert.case import SERIES, Reader, _one
    from openeap.hec import road_tables

    m, n = 0.3048 if si else 1.0, 6
    with h5py.File(tmp_path / "one.hdf", "w") as f:
        f.create_group("Geometry").attrs["SI Units"] = str(si)
        g = f.create_group("Geometry/Cross Sections")
        g["Attributes"] = np.array([(b"Creek", b"Reach", str(600 - 100 * i), 40.0 * m, 60.0 * m, 500.0 * m) for i in range(n)],
                                   [("River", "S16"), ("Reach", "S16"), ("RS", "S8"), ("Left Bank", "f4"), ("Right Bank", "f4"), ("Len Channel", "f4")])
        g["Station Elevation Info"] = np.column_stack([4 * np.arange(n), np.full(n, 4)])
        g["Station Elevation Values"] = (np.tile([[0.0, 30.0], [40.0, 10.0], [60.0, 10.0], [100.0, 30.0]], (n, 1)) - np.repeat([0, 0, 0, 6, 6, 6], 4)[:, None] * [[0.0, 1.0]]) * m  # the bed falls 6 ft under the road
        g["Manning's n Info"], g["Manning's n Values"] = np.column_stack([np.arange(n), np.ones(n, int)]), np.tile([[0.0, 0.05]], (n, 1))
        f["Geometry/Structures/Attributes"] = np.array([(b"Bridge", b"Creek", b"Reach", b"350", b"400")], [("Type", "S16"), ("River", "S16"), ("Reach", "S16"), ("RS", "S8"), ("US RS", "S8")])
        table = f.create_group("Geometry/Structures/Property Tables/Creek, Reach (350)")
        table["Info"], table["Values"] = np.array([(0, 3), (3, 3)]), np.array([(0.0, 14.0), (500.0, 21.0), (1000.0, 23.0), (0.0, 16.0), (500.0, 21.5), (1000.0, 23.2)]) * [m**3, m]
        rise = np.array([0.0, 2.0, 5.0, 3.0, 1.0])[:, None]
        f[f"{SERIES}/Cross Sections/Flow"] = np.array([0.0, 200.0, 500.0, later, 100.0])[:, None] * np.ones((1, n)) * m**3
        level = 12.0 + rise * np.ones((1, n))
        level[2, 3] = tail  # right below the road
        f[f"{SERIES}/Cross Sections/Water Surface"] = level * m
        f[f"{SERIES}/Cross Sections/Cells"] = (12.0 + rise * np.array([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]]) + np.array([[0, 0, 7.0, 0, 0, 0, 0]])) * m  # the third one ends at the section above the road
        r = Reader(f)
        r.c.t = np.arange(5.0)
        _one(r)
    assert r.c.along["path_top"] == pytest.approx([17.0, 17.0, 24.0, tail, 17.0, 17.0]) and r.levels[0] == pytest.approx([12.0, 12.0, 19.0, 12.0, 12.0, 12.0])
    u = r.c.mesh["roads"][0]["under"]
    assert (u["pond_ft"], u["written_ft"], u["falls_ft"], u["flow_cfs"]) == pytest.approx((24.0, 17.0, 6.0, max(500.0, later) if tail < 20.0 else 500.0), rel=1e-4)
    if tail > 20.0:  # water that is backed up from below held it, and the largest flow came when that was gone
        assert 0.8 < u["high_ft"] < 1.01
    elif later > 500.0:  # the flood needs nearly that level a little later
        assert 0.5 < u["high_ft"] < 0.8
    else:
        assert 2.3 < u["high_ft"] < 2.55  # its own table has 500 cfs with 21.5 ft above the road, and in the stretch above it steady flow stands an inch higher
    assert r.c.mesh["roads"][0]["shut"] is None  # a file without the road's crest
    for crest, shut in ((18.0, {"table_cfs": 500.0, "crest_cfs": 2.6 * 200 * 3.0**1.5, "over_ft": 6.0}), (22.5, None)):  # a road 200 ft long. At 21 ft, the last level but one of its table, that has 500 cfs. The second time the water stands 1.5 ft over it
        monkeypatch.setattr(road_tables, "crests", lambda f, every=False: {"Creek, Reach (350)": (None, None, np.full(round(200 * m), crest * m))} if every else {})  # noqa: B023
        with h5py.File(tmp_path / "one.hdf") as f:
            r = Reader(f)
            r.c.t = np.arange(5.0)
            _one(r)
        assert r.c.mesh["roads"][0]["shut"] == (shut and pytest.approx(shut, rel=0.02))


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
    c = wave_1d()  # HEC-RAS gave up after three minutes: there is no later flow to hold the first against
    c.t, c.flow, c.level, c.series = 0.1 * c.t[:4], c.flow[:4], c.level[:4], {k: x[:4] for k, x in c.series.items()}
    checks.examine(c)
    assert c.t[-1] < 1 / 6 and not c.gaps
    c.series = {k: x for k, x in c.series.items() if k != "dam_flow"}  # and before it wrote the flow at the dam
    checks.examine(c)
    assert not c.gaps


def test_a_storm_run_that_begins_with_the_valley_full_or_without_the_first_water_is_asked_about():
    """Lake Needwood, 1D: the run began at the storm's 12th hour from a steady flow, with 45,500 acre-feet in the valley, as much as the whole flood brings. The same in 2D began dry and missed 7,900 of 60,000."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    t, s, ht = np.arange(0.0, 12.01, 0.1), np.linspace(100.0, 20000.0, 21), np.arange(0.0, 24.01, 0.5)
    storm = lambda h: 100.0 + 20000.0 * np.exp(-(((h - 10.0) / 3.0) ** 2))  # noqa: E731

    def run(kind="1d", start=8.0, stood=0.9, ours=True, date=True, stream=1.0, size=1.0):
        flow = np.repeat((size * storm(t + start) + 40000.0 * np.exp(-(((t - 6.0) / 0.4) ** 2)))[:, None], 21, axis=1)
        c = Case(kind=kind, t=t, s=s, flow=flow, level=100 - 0.002 * s + (flow / 100) ** 0.4)
        c.series.update(pool=np.full(len(t), 130.0), dam_flow=flow[:, 0], pool_in=size * storm(t + start), in_flow=0.2 * size * storm(t + start))
        c.along.update(q_peak=flow.max(0), t_peak=t[flow.argmax(0)], bed=100 - 0.002 * s, top=108 - 0.002 * s, area=np.full(21, 4000.0), width=np.full(21, 400.0), n=np.full(21, 0.05))
        c.dam.update(breach=True, name="Dam", bottom_width_ft=60.0)
        c.quality.update(stood_acft=stood * 10000.0, came_acft=10000.0)
        c.known = {"flood": "sdf"}
        if ours:
            c.plan["begins"] = f"01Jan2030 {int(start):02d}:00:00" if date else None
            q = storm(ht).tolist()
            c.known.update(reach={"modeled_mi": 6.0}, dam={"height_ft": 30.0, "sqmi": 10.0},
                           storm={"t": ht.tolist(), "inflow": q, "outflow": q, "pool": [120.0] * len(ht), "start_hr": 1.0 if date else start, "begins": "2030-01-01T00:00:00",
                                  "sides": [{"mile": stream, "mean_cfs": 5.0, "q": (3.0 * storm(np.maximum(ht, 0) + 6.0)).tolist()}]})
        return next((f for f in checks.examine(c) if f.id == "starts_late"), None)

    full = run()
    assert full.severity == "wrong" and "begins 8.0 hours into the storm" in full.says and "9,000 acre-feet stand in the valley at the first moment, 90%" in full.says
    assert run(date=False).says == full.says  # an older list without the date of the storm: by its own hour
    dry = run("2d", stood=0.0)
    assert dry.severity == "wrong" and "starts dry" in dry.says
    beyond = run("2d", start=7.0, stream=9.0)  # a stream below the end of the model does not count, not even one that joins 800 ft below it
    assert beyond.severity == "check" and run("2d", start=7.0, stream=6.15).says == beyond.says and run("2d", start=7.0, stream=6.05).severity == "wrong"
    assert run(start=1.0, stood=0.01, stream=9.0) is None and run("2d", start=1.0, stood=0.0, stream=9.0) is None
    # a model that somebody else made: only the water in it and the flows that come in can tell
    other = run(ours=False)
    assert other.severity == "wrong" and "of the storm's largest flow already comes in" in other.says and run(ours=False, start=2.0) is None and run(ours=False, stood=0.1) is None and run("2d", ours=False) is None
    # a dam's failure on a sunny day, read without its project: 24 cfs that come down the stream every day are no storm. OpenEAP's own run in Kentucky was told so
    assert run(ours=False, size=0.001) is None and run(ours=False, size=0.1).severity == "wrong"


def test_a_valley_that_is_full_before_the_storm_is_asked_about():
    """Held against the run without a storm: a lake below the dam is there on any day, water behind closed roads is not."""
    from types import SimpleNamespace

    import numpy as np

    from openeap.expert import checks, fixes
    from openeap.expert.case import Case
    from openeap.hec.settings import Var

    def ask(stood, dry=200.0, kind="1d", storm=True, came=10000.0, begins=6.0):
        t, s, runs = np.arange(4.0), np.array([0.0, 7000.0, 14256.0]), {}
        for sid, acft in (("sunny_day", dry), ("sdf", stood), ("sdf_no_breach", stood)):
            c = Case(kind=kind, t=t, s=s, flow=np.full((4, 3), 92.0), level=np.full((4, 3), 100.0), known={"flood": sid})
            c.along = {"bed": np.array([95.0, 92.0, 90.0]), "top": np.array([110.0, 105.0, 100.0]), "q_peak": np.full(3, 20000.0)}
            c.quality.update(stood_acft=acft, came_acft=came if sid != "sunny_day" else 30.0)
            if storm:
                c.known.update(storm={"t": [0.0, 6.0, 24.0], "inflow": [0.0, 32.0, 9000.0], "outflow": [0.0, 32.0, 9000.0], "pool": [1.0, 1.0, 9.0], "start_hr": begins, "sides": []}, reach={"modeled_mi": 6.0}, dam={"height_ft": 30.0, "sqmi": 10.0})
            runs[sid] = c
        return [f for f in checks.compare(runs) if f.id == "starts_full"]

    full = ask(7070.0)
    assert [(f.run, f.severity) for f in full] == [("sdf", "wrong"), ("sdf_no_breach", "wrong")]
    assert "7,070 acre-feet stand in the valley already. In the run without a storm it is 200 acre-feet." in full[0].says and "the dam lets 92 cfs through" in full[0].says and "By then the storm had brought 7.93 acre-feet." in full[0].says
    assert [f.severity for f in ask(1000.0)] == ["check"] * 2 and "the storm had brought" not in ask(1000.0, storm=False)[0].says
    assert not ask(600.0) and not ask(7070.0, dry=6900.0) and not ask(7070.0, kind="2d") and not ask(float("nan")) and not ask(7070.0, came=200000.0)
    assert not ask(1000.0, begins=10.0)  # by then the storm itself had brought 350 acre-feet

    of = lambda key, suggested, value: Var(key, "ras", "Runs", key, suggested, "", "hr", value=value, changed=True)  # noqa: E731
    desk = fixes.Desk({"ras": SimpleNamespace(vars=[of("sdf_start_hr", 3.0, 6.0), of("sdf_hours", 20.0, 18.0)])})
    way = fixes.ways(full[0], desk)[0]
    assert way.changes == {"ras": {"sdf_start_hr": None, "sdf_hours": None}} and way.kind == "input" and "the storm's own water fills the ponds" in way.effect


def test_the_water_in_the_valley_at_the_start_is_read_without_the_reservoir(tmp_path):
    """HEC-RAS's own account of a river has the cells of the finite volume solver, of a 2D area what stands in it; the reservoir is a storage area of its own."""
    import h5py
    import numpy as np

    from openeap.hec.ras_read import ACCOUNT, first_water

    with h5py.File(tmp_path / "a.hdf", "w") as f:
        assert all(np.isnan(first_water(f)))
        g = f.create_group(ACCOUNT)
        g.attrs["Total Boundary Flux of Water In"] = 800.0
        g.create_group("Volume Accounting 2D/Valley").attrs["Vol Starting"] = 12.0
        assert first_water(f) == (12.0, 800.0)
        g.create_group("Volume Accounting 1D").attrs.update({"Reach Start 1D": 30.0, "SA Starting": 5000.0})
        assert first_water(f) == (42.0, 800.0)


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
    # in Kentucky two brooks bring next to nothing, and a large stream that the model leaves out joins at its end: "3 times the water"
    assert run(joins=(1e-4,), mile=(6.05,))["sides.volume_vs_hms"] == 0.0 == run(joins=(0.0,), mile=(6.05,))["sides.volume_vs_hms"]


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


def test_a_failure_that_lowers_the_design_flood_is_asked_about():
    """At a dam in Indiana the design flood stood 2.6 ft lower at mile 7.2 with the dam failing than with the dam intact, because HEC-RAS had another table for a bridge in the second flood. Nothing asked: only the flows were compared."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    def ask(lower, kind="1d", apart=0.0, breaks=True):
        t, s, way = np.arange(4.0), np.array([0.0, 5280.0, 10560.0]), np.linspace(0.0, 10560.0, 9)
        runs = {}
        for sid in ("sdf", "sdf_no_breach"):
            fails = sid == "sdf"
            c = Case(kind=kind, t=t, s=s + 0.0, flow=np.full((4, 3), 20000.0 + 5000.0 * fails), level=np.full((4, 3), 100.0), known={"flood": sid, "reach": {}})
            top = np.linspace(110.0, 90.0, 9) + 0.5 * fails
            top[5] -= (0.5 + lower) * fails
            c.along = {"bed": np.array([95.0, 85.0, 75.0]), "top": top[[0, 4, 8]], "q_peak": np.full(3, 20000.0 + 5000.0 * fails), "path_s": way + apart * fails, "path_top": top, "path_bed": top - 12.0}
            c.mesh.update(stations=["10560", "5280", "0"], path_rs=[f"{10560 - x:g}" for x in way])
            c.dam.update({"breach": True, "bottom_width_ft": 40.0} if fails and breaks else {})
            runs[sid] = c
        return [f for f in checks.compare(runs) if f.id == "breach_no_effect"]

    f, = ask(2.6)
    assert f.severity == "wrong" and "1.25 miles below the dam (river station 3960) is 2.6 ft lower than with the dam holding" in f.says and f.numbers["has"] == pytest.approx(-2.6)
    assert not ask(0.4) and not ask(-0.5) and not ask(2.6, kind="2d") and not ask(2.6, apart=300.0) and not ask(2.6, breaks=False)


def test_a_bank_that_stops_the_flood_is_told_and_a_waterfall_is_not():
    """At a dam in Iowa a closed road half a mile down let 1 of 16,500 cfs past, and in Nebraska one 400 ft below the dam drowned the breach. Every run finished without a word."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    s = np.arange(0.0, 20001.0, 250.0)

    def ask(bank=10000.0, high=12.0, past=0.05, own=1.0, falls=0.0, steep=0.0, every=1, **known):
        top = 506.0 - 0.004 * s - falls * (s > bank) - steep * np.minimum(s, bank)
        top = np.where(s <= bank, np.maximum(top, np.interp(bank, s, top) + high), top)
        q = 20000.0 * np.interp(s, [bank - high / 0.004 - 250.0, bank, bank + 250.0], [1.0, (1.0 + past) / 2, past])
        at = slice(None, None, every)  # the flow is known at some of the places along the path only
        c = Case(kind="2d", t=np.linspace(0, 5, 51), s=s[at], flow=np.tile(q[at], (51, 1)), level=np.tile(top[at], (51, 1)), known={"flood": "sunny_day", **known})
        c.along.update(path_s=s, path_bed=top - 6.0, path_top=top, top=top[at], bed=top[at] - 6.0, q_peak=q[at])
        c.mesh.update(path=[[0.0, 0.0], [20000.0, 0.0]], path_at=[0.0, 20000.0])
        c.series.update(dam_flow=np.full(51, 20000.0), pool=np.full(51, 530.0))
        c.dam.update(breach=True, bottom_width_ft=50.0, breach_hr=1.0)
        return next(checks.flood_stopped(checks.Exam(c, {"peak.vs_own_breach": math.log(own), "breach.wanted": 1.0})), None)

    f = ask()
    assert f.severity == "check" and "stops most of this flood 1.89 miles below the dam: 20,000 cfs come to it and 1,000 cfs get past" in f.says and "hardly any flood" in f.says and "another dam" in f.says
    assert "20,000 cfs come to it and 1,000 cfs get past" in ask(every=9).says  # Nebraska: halfway between the places above and below the road the flow seemed to be 2,240 cfs, where 473 got past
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
    assert drowned.numbers["at_dam"] == 20000.0 and drowned.numbers["free"] == pytest.approx(28571, abs=1) and "free" not in f.numbers
    assert ask(bank=1000.0, past=0.9) is None and ask(bank=6000.0, past=0.9, own=0.7) is None


def test_a_rough_valley_right_below_the_dam_is_no_bank_across_it():
    """South Carolina, design flood on FEMA's cross sections: with the doubled roughness that HEC advises right below a dam that fails the water falls by 3.8 ft from 400 to 800 ft below it, and the breach lets out a quarter less than on its
    own. The question named a closed road, a railroad or another dam, where there is only the valley."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    s = np.arange(0.0, 20001.0, 400.0)

    def ask(n, fall=4.5, roads=()):
        top = np.where(s <= 400.0, 968.6, 968.6 - fall - 0.002 * (s - 800.0))
        c = Case(kind="1d", t=np.linspace(0, 5, 51), s=s[::3], flow=np.full((51, 17), 40000.0), level=np.tile(top[::3], (51, 1)), known={"flood": "sdf"})
        c.along.update(path_s=s, path_bed=top - 33.0, path_top=top, top=top[::3], bed=top[::3] - 33.0, q_peak=np.full(17, 40000.0), flow_area=np.full(17, 7100.0), flow_width=np.full(17, 400.0), n=np.full(17, n))
        c.mesh.update(roads=[{"s_ft": x} for x in roads])
        c.series.update(dam_flow=np.full(51, 40000.0), pool=np.full(51, 975.0))
        c.dam.update(breach=True, bottom_width_ft=150.0, breach_hr=1.0)
        return next(checks.flood_stopped(checks.Exam(c, {"peak.vs_own_breach": math.log(0.75), "breach.wanted": 1.0})), None)

    assert ask(0.18) is None  # 4.0 of the 4.5 ft by Manning's equation
    bank = ask(0.09)  # 1.0 ft: something else holds the water
    assert bank.id == "flood_stopped" and "holds this flood back 0.08 miles below the dam" in bank.says and "A closed road, a railroad or another dam does that" in bank.says
    assert "13.2 ft there" in ask(0.18, fall=14.0).evidence[0] and "where a road crosses the river" in ask(0.18, roads=[430.0]).says  # Iowa, a railroad's bank; and a closed road, whatever the valley does


def test_the_flood_is_stopped_by_what_stands_in_the_model_and_not_by_a_road_of_the_map():
    """At a dam in Kansas, in 2D, a road of the stream map crosses a quarter of a mile down without a bank. The question named it, and it was the ground right below the dam, 7 ft over the bottom of the breach."""
    from types import SimpleNamespace

    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case
    from openeap.expert.fixes import Desk, with_fixes

    s = np.arange(0.0, 8001.0, 100.0)

    def ask(bank=1200.0, high=7.0, structures=(), sug=None, pool=509.0, **dam):
        """The breach goes down to 500 ft, and from the foot of the dam to the bank the ground stands so much higher."""
        bed = np.where(s <= bank, 500.0 + high, 499.0 - 0.004 * (s - bank))
        top = np.where(s <= bank, 500.0 + high + 1.0, bed + 1.0)
        q = np.where(s <= bank, 517.0, 33.0)
        c = Case(kind="2d", t=np.linspace(0, 5, 51), s=s, flow=np.tile(q, (51, 1)), level=np.tile(top, (51, 1)), known={"flood": "sunny_day", "reach": {"roads": [0.23]}, "suggested": sug or {}})
        c.along.update(path_s=s, path_bed=bed, path_top=top, top=top, bed=bed, q_peak=q)
        c.mesh.update({} if structures is None else {"structures": list(structures)})
        c.series.update(dam_flow=np.full(51, 517.0), pool=np.full(51, pool))
        c.dam.update({"breach": True, "bottom_width_ft": 20.0, "breach_hr": 0.5, "bottom_ft": 500.0, "above_ft": pool, **dam})
        (f,) = with_fixes(list(checks.flood_stopped(checks.Exam(c, {"peak.vs_own_breach": math.log(0.5), "breach.wanted": 1.0}))), Desk({"ras": SimpleNamespace(vars=[])}))
        return f

    ground = ask()
    assert "road" not in ground.says and "stands up to 7.0 ft higher than the bottom of the breach, so only the top 2.0 ft of the 9.0 ft of water above that bottom can run out" in ground.says
    assert (ground.numbers["road"], ground.numbers["ground"]) == (0.0, 7.0) and [x.by_hand[:23] for x in ground.fixes] == ["The dam's drawings show"]
    road = ask(structures=[{"name": "1 Mill Rd", "s_ft": 1380.0, "off_ft": 0.0}], sug={"method": "2d"})
    assert "where a road crosses the river" in road.says and "A closed road does that" in road.says and (road.numbers["road"], road.numbers["ground"]) == (1.0, 0.0)
    theirs = ask(structures=[{"name": "Sayers Dam", "s_ft": 1380.0, "off_ft": 0.0}, {"name": "Levee", "s_ft": 1250.0, "off_ft": 900.0}])  # a model that somebody else made: by the name that it has there
    assert "at Sayers Dam" in theirs.says and "Sayers Dam does that, and HEC-RAS lets it stand" in theirs.says
    other = ask(high=2.0)  # low ground: something stands there that is no structure of the model
    assert "A closed road, a railroad or another dam does that" in other.says and other.numbers["ground"] == 0.0 and "OpenEAP knows no road and no other dam at this place" in other.fixes[0].by_hand
    assert ask(bottom_ft=math.nan).numbers["ground"] == 0.0 and "where a road crosses" in ask(structures=None).says  # a run that was measured by an older version


def test_the_pond_behind_a_closed_road_is_no_wide_plain():
    """North Carolina, 1D, sunny day: the flood fell from 1,710 to 159 cfs behind a closed road, and besides that question the checks asked whether 1D loses the flood on a wide plain there."""
    import numpy as np

    from openeap.expert import checks
    from openeap.expert.case import Case

    s = np.arange(0.0, 20001.0, 250.0)

    def asks(past, bank):
        q = 20000.0 * np.interp(s, [7000.0, 8000.0, 8250.0], [1.0, (1.0 + past) / 2, past])
        top = 506.0 - 0.004 * s
        top = np.where(s <= 8000.0, np.maximum(top, np.interp(8000.0, s, top) + bank), top)
        k = [0, 12, 28, 34, 60, 80]  # the places whose series are kept
        c = Case(kind="1d", t=np.linspace(0, 5, 51), s=s[k], flow=np.tile(q[k], (51, 1)), level=np.tile(top[k], (51, 1)), known={"flood": "sunny_day"})
        c.along.update(path_s=s, path_bed=top - 6.0, path_top=top, top=top[k], bed=top[k] - 6.0, q_peak=q[k], width=np.array([100.0, 100.0, 120.0, 600.0, 500.0, 500.0]))
        c.series.update(dam_flow=np.full(51, 20000.0), pool=np.full(51, 530.0))
        c.dam.update(breach=True, bottom_width_ft=50.0, breach_hr=1.0)
        return [f.id for f in checks.cross_sections(checks.Exam(c, {"valley.drop_most": 0.9, "valley.drop_widens": 1.6})) if f.id == "wide_plain_1d"]

    assert asks(0.1, 0.0) == ["wide_plain_1d"] and asks(0.1, 12.0) == []


def test_the_weir_formula_and_the_2d_equations_over_a_road_each_in_its_place(tmp_path):
    """A road in Pennsylvania lay 31 ft under the flood, and the weir formula with an exponent of 3 held the water above it 0.7 ft too high. Over one in Kansas the water fell 8 ft, and there the 2D
    equations held it 2.7 ft too low."""
    h5py = pytest.importorskip("h5py")
    import numpy as np
    from shapely.geometry import LineString

    from openeap.expert import case, checks

    text = [("Mode", "S30"), ("US Type", "S10"), ("US SA/2D", "S16"), ("DS Type", "S10"), ("DS SA/2D", "S16"), ("Connection", "S16")]

    def ask(flow, above, below, by_2d=False, exponent=3.0, si=False, breach=False, crest=((0.0, 100.0), (1000.0, 100.0)), **known):
        """A road with a level crest 1,000 ft long at 100 ft, 5,280 ft down the valley."""
        m = 0.3048 if si else 1.0
        with h5py.File(tmp_path / "x.hdf", "w") as f:
            g = f.create_group("Geometry/Structures")
            f["Geometry"].attrs["SI Units"] = str(si)
            row = (b"Weir/Gate/Culverts", b"2D", b"Valley", b"2D", b"Valley", b"1 Mill Rd", int(by_2d), 2.6 * m**0.5)
            g["Attributes"] = np.array([row], dtype=[*text, ("Use 2D for Overflow", "u1"), ("Weir Coef", "f4")])
            g["Table Info"] = np.array([(0, len(crest))], dtype=[("Centerline Profile (Index)", "i4"), ("Centerline Profile (Count)", "i4")])
            g["Profile Data"], g["Centerline Info"], g["Centerline Points"] = np.array(crest) * m, np.array([[0, 2, 0, 1]]), np.array([[-500.0, -5280.0], [500.0, -5280.0]]) * m
            con = f.create_group(f"{case.SERIES}/SA 2D Area Conn/Valley 1 Mill Rd")
            rise = np.array([0.0, 0.5, 1.0, 1.0, 1.0, 0.4])
            v = con.create_dataset("Structure Variables", data=np.column_stack([rise * flow * m**3, 98.0 * m + rise * (above - 98.0) * m, 90.0 * m + rise * (below - 90.0) * m]))
            v.attrs["Variable_Unit"] = np.array([[b"Total Flow", b"cfs"], [b"Stage HW", b"ft"], [b"Stage TW", b"ft"]])
            if breach:
                con["Breaching Variables"] = np.zeros((6, 9))
            r = case.Reader(f)
            r.c.known.update(known)
            r.c.plan["submergence"], r.c.kind, r.c.along["path_s"] = exponent, "2d", np.linspace(0.0, 10560.0, 41)
            case._weirs(r, LineString([(0.0, 0.0), (0.0, -10560.0)]))
            stands[:] = r.c.mesh["structures"]
            return r.c.mesh["weirs"], [x for x in checks.over_the_road(checks.Exam(r.c, {}))]

    stands = []

    q = 2.6 * 1000 * 30**1.5 * 0.77**3  # 28.5 of 30 ft: at 95% the curve lets 77% of the free flow over
    for si in (False, True):
        (w,), (f,) = ask(q, 130.0, 128.5, si=si)
        assert w["formula_ft"] == pytest.approx(30.0, abs=0.01) and w["free_ft"] == pytest.approx(28.87, abs=0.02) and w["s_ft"] == pytest.approx(5280.0, abs=1.0) and w["share"] == pytest.approx(0.95, abs=1e-3)
        assert stands[0]["name"] == "1 Mill Rd" and stands[0]["s_ft"] == w["s_ft"]
        assert f.id == "road_drowned" and "stands 30.0 ft over Mill Rd, 1.00 miles below the dam, and the water below it at 95% of that height" in f.says and "exponent of 3" in f.says and "1.1 ft too high" in f.says
    assert ask(q, 130.0, 128.5, exponent=1.0)[1] == [] and ask(q, 130.0, 128.5, by_2d=True)[1] == []  # HEC's own curve; the 2D equations, where they belong
    assert ask(20.0, 100.2, 92.0)[0] == [] and [x["name"] for x in stands] == ["1 Mill Rd"]  # hardly any water runs over it, and it stands there all the same
    falls = 2.6 * 1000 * 9**1.5
    assert ask(falls, 109.0, 92.0)[1] == []
    (w,), (f,) = ask(falls, 106.6, 92.0, by_2d=True)
    assert f.id == "weir_by_2d" and "stands 6.6 ft over the crest, and below the crest on the other side" in f.says and "2.4 ft higher" in f.says and f.problem.title and w["share"] == 0.0 and f.severity == "check"
    for flood in ("sdf", "sdf_no_breach"):  # in OpenEAP's own model both design floods run on one geometry, and the way over the road is chosen for the larger one
        (f,) = ask(falls, 106.6, 92.0, by_2d=True, flood=flood, suggested={"submergence_exponent": 3.0})[1]
        assert (f.severity, "chose the way for that one" in f.says) == (("check", False) if flood == "sdf" else ("note", True))
    # Kentucky: an open road. The water stands below its top and 27 ft over the bottom of its opening, which the question called 27 ft over the road
    gap = ((0.0, 100.0), (480.0, 100.0), (485.0, 72.0), (515.0, 72.0), (520.0, 100.0), (1000.0, 100.0))
    (w,), (f,) = ask(4000.0, 99.2, 98.3, crest=gap)
    assert w["opening"] and f.id == "road_drowned" and "stands 27.2 ft over the bottom of the opening in Mill Rd, 1.00 miles below the dam" in f.says and "takes the water through it by the weir formula" in f.says
    assert "run through it" in f.evidence[0] and "of water over its bottom" in f.evidence[0]
    (w,), (f,) = ask(9000.0, 90.0, 70.0, by_2d=True, crest=gap)
    assert f.says.startswith("Water falls freely through the opening in Mill Rd, 1.00 miles below the dam: it stands 18.0 ft over its bottom, and below its bottom on the other side")
    for dips in (((0.0, 110.0), (500.0, 100.0), (1000.0, 110.0)), ((0.0, 130.0), (5.0, 100.0), (1000.0, 112.0))):  # a road that dips, and one whose lowest place lies at the foot of the valley's side
        assert not ask(q, 130.0, 128.5, crest=dips)[0][0]["opening"]
    assert ask(falls, 108.5, 92.0, by_2d=True)[1] == [] and ask(falls, 106.6, 92.0, by_2d=True, breach=True) == ([], []) and ask(20.0, 100.1, 92.0) == ([], [])


def test_a_bridge_in_a_2d_area_whose_opening_the_terrain_closes(tmp_path):
    """A bridge in a 2D area only says how much it holds the water back. The water goes through the sides of the cells under it, and where these stand on the road's fill nothing gets through. At an interstate in
    Kansas the flood stood 6.7 ft too high above such a bridge, without a word from HEC-RAS."""
    h5py = pytest.importorskip("h5py")
    import numpy as np
    from shapely.geometry import LineString

    from openeap.expert import case, checks

    def ask(lowest, opening, water=95.0, si=False, bridge=True):
        """A road of 300 ft across the valley with three cells above and three below it. Its bridge is 60 ft wide, from the bed at 80 ft to the deck at 100 ft. lowest, opening: the lowest ground of the side of a cell under
        the bridge, and how many square feet that side leaves free under the deck."""
        m = 0.3048 if si else 1.0
        y = np.array([-150.0, -50.0, 50.0, 150.0])
        points = np.array([[x, v] for x in (0.0, -100.0, 100.0) for v in y])  # on the road, above it, below it
        ends = [(0, 1), (1, 2), (2, 3), (1, 5), (2, 6), (1, 9), (2, 10)]
        sides = [(0, 3), (1, 4), (2, 5), (0, 1), (1, 2), (3, 4), (4, 5)]
        table = [[(100.0, 0.0), (130.0, 3000.0)], [(lowest, 0.0), (100.0, opening), (130.0, opening + 3000.0)] if lowest < 100.0 else [(lowest, 0.0), (130.0, 2900.0)], *[[(100.0, 0.0), (130.0, 3000.0)]] * 5]
        first = np.r_[0, np.cumsum([len(t) for t in table])]
        profiles = [[(0.0, 100.0), (119.9, 100.0), (120.0, 80.0), (180.0, 80.0), (180.1, 100.0), (300.0, 100.0)], [(0.0, 100.0), (300.0, 100.0)]]
        at = {"US BR": (0, 6), "DS BR": (0, 6), "US BR Lid": (6, 2), "DS BR Lid": (6, 2)} if bridge else dict.fromkeys(("US BR", "DS BR", "US BR Lid", "DS BR Lid"), (0, 0))
        with h5py.File(tmp_path / "x.hdf", "w") as f:
            g, s = f.create_group("Geometry/2D Flow Areas/Valley"), f.create_group("Geometry/Structures")
            f["Geometry"].attrs["SI Units"] = str(si)
            g["Cells Center Coordinate"], g["Cells Minimum Elevation"] = np.array([[x, v] for x in (-50.0, 50.0) for v in (-100.0, 0.0, 100.0)]) * m, np.full(6, 80.0) * m
            g["Cells Surface Area"], g["Faces Cell Indexes"] = np.full(6, 1e4) * m**2, np.array(sides, "int32")
            g["Faces NormalUnitVector and Length"] = np.array([[1.0, 0.0, 100.0 * m]] * len(sides))
            g["FacePoints Coordinate"], g["Faces FacePoint Indexes"] = points * m, np.array(ends, "int32")
            g["Faces Area Elevation Info"], g["Faces Area Elevation Values"] = np.array([[a, b - a] for a, b in zip(first, first[1:])]), np.vstack(table) * [m, m**2]
            s["Attributes"] = np.array([(b"Connection", b"Valley", b"Valley", b"2 Mill Rd")], dtype=[(k, "S16") for k in ("Type", "US SA/2D", "DS SA/2D", "Connection")])
            s["Table Info"] = np.array([tuple(v for x in at.values() for v in x)], dtype=[(f"{k} Profile ({n})", "i4") for k in at for n in ("Index", "Count")])
            s["Profile Data"], s["Centerline Info"], s["Centerline Points"] = np.vstack(profiles) * m, np.array([[0, 2, 0, 1]]), np.array([[0.0, -150.0], [0.0, 150.0]]) * m
            r = case.Reader(f)
            r.c.kind, r.c.along["path_s"] = "2d", np.linspace(0.0, 10560.0, 41)
            case._bridges(r, case.Mesh(r, "Valley"), "Valley", np.full(6, water), LineString([(-5280.0, 0.0), (5280.0, 0.0)]))
            return r.c.mesh.get("bridges") or [], list(checks.bridge_filled(checks.Exam(r.c, {})))

    for si in (False, True):
        (b,), (f,) = ask(101.0, 0.0, si=si)
        assert b["room_ft2"] == pytest.approx(1200.0, rel=0.01) and b["free_ft2"] == 0.0 and (b["bed_ft"], b["low_ft"]) == pytest.approx((80.0, 101.0), abs=0.01) and b["s_ft"] == pytest.approx(5280.0, abs=1.0)
        assert (f.id, f.severity) == ("bridge_filled", "check") and "under Mill Rd, 1.00 miles below the dam, closes its whole opening: it stands at 101.0 ft or higher there" in f.says and f.problem.title and len(f.places) == 1
    (b,), (f,) = ask(90.0, 480.0)
    assert "leaves only 40% of its opening free" in f.says and "1,200 square feet by the bridge's sections and 480 by the sides" in f.evidence[0]
    assert ask(80.0, 1200.0)[1] == [] and ask(80.0, 1200.0)[0][0]["free_ft2"] == pytest.approx(1200.0, rel=0.01)
    assert ask(80.0, 5000.0)[0][0]["free_ft2"] == pytest.approx(1200.0, rel=0.01)  # what lies beside the opening doesn't make up for it
    assert ask(101.0, 0.0, water=80.5) == ([], []) and ask(101.0, 0.0, bridge=False) == ([], [])  # the flood doesn't get there; a culvert is no bridge


def test_more_water_through_a_narrow_cross_section_than_fits(tmp_path):
    """In a test valley with a bank across it HEC-RAS 6.6's finite volume solver held 12,000 cfs at 15.3 ft above an opening 20 ft wide at its bottom with sides 2 to 1, and just as high in the opening itself.
    A fine 2D grid put 20.3 ft of water above it."""
    h5py = pytest.importorskip("h5py")
    from types import SimpleNamespace

    import numpy as np

    from openeap.expert import case, checks

    def ask(above=15.3, below=5.3, flow=12000.0, road=False, wide=20.0, si=False, tables="Property Tables"):
        """Six sections of a valley 600 ft wide, 500 ft apart, with a bank and its opening in the fourth. road: the bank is a structure of the model, between the third and the fourth. tables: HEC-RAS 6.2 calls them otherwise."""
        m, s = 0.3048 if si else 1.0, 500.0 * np.arange(6)
        bed, h, rise = 100.0 - 0.002 * s, np.linspace(0.0, 40.0, 81), np.array([0.2, 0.6, 1.0, 0.8])[:, None]
        area, width = (lambda i: wide * h + 2 * h**2 if i == 3 else 600.0 * h), (lambda i: wide + 4 * h if i == 3 else np.full(81, 600.0))
        with h5py.File(tmp_path / "x.hdf", "w") as f:
            f.create_group("Geometry").attrs["SI Units"] = str(si)
            g = f.create_group(f"Geometry/Cross Sections/{tables}")
            g["XSEC Info"] = np.array([[81 * i, 81] for i in range(6)])
            v = g.create_dataset("XSEC Value", data=np.vstack([np.column_stack([(b + h) * m, 0 * h, area(i) * m**2, 0 * h, width(i) * m]) for i, b in enumerate(bed)]))
            v.attrs["Variables"] = np.array([[c.encode()] for c in ("Elevation", "Area LOB", "Area Chan", "Area ROB", "Top Width")])
            x = f.create_group(f"{case.SERIES}/Cross Sections")
            x["Flow"], x["Water Surface"] = np.tile(flow * rise, (1, 6)) * m**3, np.where(s < 1600, bed[3] + above * rise, bed + below * rise) * m
            r = case.Reader(f)
            r.c.kind, r.c.t = "1d", np.arange(4) / 2
            r.river = SimpleNamespace(keep=list(range(6)), geo=[np.array([[0.0, b + 40], [1.0, b], [600.0, b], [601.0, b + 40]]) for b in bed], across=np.arange(5) == (2 if road else 9), way=SimpleNamespace(s=s))
            case._narrow(r)
            r.c.mesh["path_rs"], r.c.along["path_s"] = [f"{2501 - x:.0f}" for x in s], s
            return r.c.mesh.get("squeezes") or [], list(checks.squeezed(checks.Exam(r.c, {})))

    for si, tables in ((False, "Property Tables"), (True, "Property Tables"), (False, "Hyd Property Tables")):
        (x,), (f,) = ask(si=si, tables=tables)
        # critical flow in that opening: 7,760 cfs with 15.3 ft of water above it, and 18.9 ft for 12,000
        assert x["at"] == 3 and x["flow_cfs"] == pytest.approx(12000, rel=1e-3) and x["fits_cfs"] == pytest.approx(7760, rel=0.01) == x["most_cfs"] and x["higher_ft"] == pytest.approx(3.6, abs=0.1), x
        assert f.severity == "check" and "river station 1001" in f.says and "1.5 times what fits" in f.says and "a cross section where the water is 81 ft wide" in f.says and f.places[0].mile == pytest.approx(0.28, abs=0.01), f.says
    assert ask(above=20.3)[1] == []  # as the fine grid has it
    assert ask(below=16.0)[0] == [] and ask(wide=400.0)[0] == []  # no step, and an opening that is hardly narrower than the valley
    assert ask(road=True)[0] == []  # it has a formula of its own


def test_more_water_through_a_narrow_opening_than_fits(tmp_path):
    """HEC-RAS takes the flow area of a cell's side at the higher of the two levels beside it. So the 2D equations sent 2.7 times as much water through the opening of a railroad bank as critical flow allows,
    and the water above it stood 9 ft too low. Not a word of it in HEC-RAS's messages."""
    h5py = pytest.importorskip("h5py")
    import numpy as np
    from shapely.geometry import LineString

    from openeap.expert import case, checks

    def ask(flow=12000.0, above=13.8, below=4.5, bottom=20.0, si=False, speeds=False, road=False, breach=False, other=0.0, begins=0.0, let_in=False):
        """A row of nine cells of 100 ft. Between the fourth and the fifth a bank with an opening, its sides 2 to 1. other: more water that comes down the valley past the bank. begins: where the river leaves
        the dam. let_in: another structure lets its water into the cell above the bank."""
        m, n = 0.3048 if si else 1.0, 9
        bed = lambda x: 100.0 - 0.001 * x  # noqa: E731
        x = np.r_[np.arange(n) * 100.0 + 50.0, -50.0, 950.0]
        low = np.r_[bed(np.arange(1, n + 1) * 100.0), np.nan, np.nan]
        sides = [(i, i + 1) for i in range(n - 1)] + [(n, 0), (n - 1, n + 1)]
        at = np.array([100.0 * (i + 1) for i in range(n - 1)] + [0.0, 900.0])
        h = np.linspace(0.0, 30.0, 61)
        rows = [np.column_stack([bed(a) + h, bottom * h + 2 * h**2 if i == 3 else 100.0 * h]) for i, a in enumerate(at)]
        with h5py.File(tmp_path / "x.hdf", "w") as f:
            g = f.create_group("Geometry/2D Flow Areas/Valley")
            f["Geometry"].attrs["SI Units"] = str(si)
            g["Cells Center Coordinate"], g["Cells Minimum Elevation"], g["Cells Surface Area"] = np.column_stack([x, 0 * x]) * m, low * m, np.r_[np.full(n, 1e4), 0, 0] * m**2
            g["Faces Cell Indexes"], g["Faces NormalUnitVector and Length"] = np.array(sides, "int32"), np.array([[1.0, 0.0, 100.0 * m]] * len(sides))
            g["Cells Volume Elevation Info"], g["Cells Volume Elevation Values"] = np.array([[2 * i, 2] for i in range(n)] + [[0, 0]] * 2), np.array([v for z in low[:n] for v in ((z * m, 0.0), ((z + 30) * m, 3e5 * m**3))])
            g["Faces Area Elevation Info"], g["Faces Area Elevation Values"] = np.array([[61 * i, 61] for i in range(len(sides))]), np.vstack(rows) * [m, m**2]
            if road:
                s = f.create_group("Geometry/Structures")
                s["Centerline Info"], s["Centerline Points"] = np.array([[0, 2, 0, 1]]), np.array([[400.0, -60.0], [400.0, 60.0]]) * m
            if let_in:
                s = f.create_group(f"{case.SERIES}/2D Flow Areas/Valley/2D Hyd Conn/Weir/HW TW Segments")
                s["HW TW Station"], s["Tailwater Cells"] = np.array([0.0, 100.0]) * m, np.array([b"     3"])
            rise = np.array([0.1, 0.5, 1.0, 0.8])
            wse = np.where(np.arange(n + 2) < 4, bed(x) + 0.05 + above * rise[:, None], bed(x) + below * rise[:, None])
            q = np.tile(flow * rise[:, None], (1, len(sides)))
            v = q / np.array([[np.interp(max(w[a] if a < n else -9e9, w[b] if b < n else -9e9), *r.T) for (a, b), r in zip(sides, rows)] for w in wse])
            f[f"{case.BASE}/Summary Output/2D Flow Areas/Valley/Maximum Face Velocity"] = np.vstack([v.max(axis=0), 0 * v[0]]) * m
            speed = f.create_dataset("speed", data=v * m)
            r = case.Reader(f)
            mesh = case.Mesh(r, "Valley")
            wse[:, n:] = np.nan
            if speeds:
                got = mesh.flow(speed, wse)
                assert got[:, :8] == pytest.approx(q[:, :8] * m**3, rel=1e-3)
                q = got * r.cfs
            r.c.kind, r.c.t, r.c.s, r.c.flow = "2d", np.arange(4) / 2, np.array([50.0, 450.0, 850.0]), np.tile((flow + other) * rise[:, None], (1, 3))
            r.c.mesh |= {"path": [[0.0, 0.0], [900.0 * m, 0.0]], "path_at": [0.0, 900.0]}
            if breach:
                r.c.dam |= {"breach_center_ft": 30.0, "set": {"width_ft": 50.0}}
                r.below = [(0.0, 60.0, 3)]  # it pours into the cell above the bank
            case._squeezed(r, mesh, "Valley", wse, q, LineString([(begins, 0.0), (900.0, 0.0)]))
            return r.c.mesh.get("squeezes") or [], list(checks.squeezed(checks.Exam(r.c, {})))

    for si in (False, True):
        (x,), (f,) = ask(si=si)
        # the level and the speed above give an energy of 15.0 ft over the opening's bottom. Critical flow with it is 7,430 cfs; 12,000 need 18.9 ft
        assert x["flow_cfs"] == pytest.approx(12000, rel=1e-3) and x["fits_cfs"] == pytest.approx(7430, rel=0.02) == x["most_cfs"] and x["higher_ft"] == pytest.approx(3.9, abs=0.15) and x["sides"] == 1, x
        assert x["wide_ft"] == pytest.approx(75, abs=3) and x["place_cfs"] == pytest.approx(12000)
        assert (f.id, f.severity) == ("squeezed", "check") and f.says.startswith("0.08 miles below the dam HEC-RAS sends 12,000 cfs through an opening") and "1.6 times what fits" in f.says and f.problem.title and f.places[0].x == pytest.approx(400 * (0.3048 if si else 1), abs=0.1)
    assert ask(speeds=True)[0][0]["flow_cfs"] == pytest.approx(12000, rel=1e-3) and ask(speeds=True, si=True)[0][0]["fits_cfs"] == pytest.approx(7430, rel=0.02)  # a plan that writes only the speeds
    assert ask(other=60000.0)[1][0].severity == "note" and ask(other=200000.0)[1] == []  # a small part of the flood
    assert ask(flow=7000.0) == ([], []) and ask(bottom=80.0) == ([], [])  # as much as fits; an opening as wide as the valley
    assert ask(road=True) == ([], []) and ask(breach=True) == ([], []) and ask(let_in=True) == ([], [])  # a structure of the model stands there; the cells below the breach, or below another structure
    (f,) = ask(begins=300.0)[1]  # right at the foot of the dam its spillway and its gates decide how large the flood is
    assert f.severity == "note" and f.says.endswith("higher than the maps show. How large it is, the dam decides.")
    (x,), (f,) = ask(flow=15000.0, above=18.0, below=16.0)  # with deep water on both sides critical flow would nearly let it through
    assert x["higher_ft"] == pytest.approx(1.9, abs=0.1) and f.severity == "note"


def test_the_shortest_step_of_a_2d_run_is_known_in_every_version(tmp_path):
    """HEC-RAS 6.2 does not write its steps down at the outputs. Taken for the plan's interval, a run that had halved it by itself would look as if the water crossed several cells in one step."""
    import h5py
    import numpy as np

    from openeap.expert import case

    def least(**tables):
        with h5py.File(tmp_path / "x.hdf", "w") as f:
            f.create_group("Geometry")
            for k, v in tables.items():
                f[{"steps": f"{case.SERIES}/2D Flow Areas/Valley/Computations/Time Step", "clock": "Results/Unsteady/Output/Output Blocks/Computation Block/Global/Time"}[k]] = v
            r = case.Reader(f)
            r.c.plan["step_s"] = 8.0
            return case._least_step(r, "Valley")

    clock = np.cumsum([0.0, 8.0, 8.0, 4.0, 2.0, 2.0, 4.0, 8.0]) / 86400  # days
    assert least(steps=[[8.0], [2.0], [8.0]], clock=clock) == least(clock=clock) == 2.0
    assert least() == least(clock=[0.0]) == 8.0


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
        r = SimpleNamespace(ft=1.0, c=SimpleNamespace(mesh={}), get=lambda key: None)
        m = SimpleNamespace(at=np.vstack([at, at[border]]), real=np.r_[np.ones(n * n, bool), np.zeros(len(border), bool)], low=np.r_[z, z[border]], size=np.full(n * n + len(border), 2500.0), cell_ft=50.0,
                            fc=np.array(inner + [(k, n * n + i) for i, k in enumerate(border)]), inner=np.r_[np.ones(len(inner), bool), np.zeros(len(border), bool)])
        case._hollows(r, m, np.ones(len(m.at), bool))
        return r.c.mesh["spike_ft"], r.c.mesh["small_hollow_ft"]

    assert spike(5 * n + 5)[0] == pytest.approx(39.5, abs=0.6)
    assert spike(0)[0] < 1 and spike(5)[0] < 1


def test_the_ground_in_front_of_a_closed_road_is_no_hole_in_the_terrain():
    """A highway in Pennsylvania runs over a bank 48 ft high, 220 ft below the lowest ground of the valley. Its opening is closed, and the check took the ground in front of it for missing lidar data."""
    from types import SimpleNamespace

    import numpy as np

    from openeap.expert import case

    n = 14
    at = np.array([(50.0 * i, 50.0 * j) for i in range(n) for j in range(n)])
    border = [k for k, (x, y) in enumerate(at) if x in (0, 650) or y in (0, 650)]
    inner = [(k, k + d) for k in range(n * n) for d in (1, n) if (d == n or (k + 1) % n) and k + d < n * n]
    low = 100.0 + 0.01 * at[:, 0]
    low[[5 * n + 6, 5 * n + 7, 6 * n + 6]] = 80.0, 84.0, 83.0

    def hole(line=None, top: float = 0.0) -> float:
        info = np.array([(0, 2)], [("Centerline Profile (Index)", "<i4"), ("Centerline Profile (Count)", "<i4")])
        road = {} if line is None else {"Attributes": np.zeros(1, [("Mode", "S8")]), "Table Info": info, "Profile Data": np.array([[0.0, top], [650.0, top]]), "Centerline Info": np.array([[0, 2, 0, 1]]),
                                        "Centerline Points": np.array(line, float)}
        r = SimpleNamespace(ft=1.0, c=SimpleNamespace(mesh={}), get=lambda key: road.get(key.rsplit("/", 1)[1]))
        m = SimpleNamespace(at=np.vstack([at, at[border]]), real=np.r_[np.ones(n * n, bool), np.zeros(len(border), bool)], low=np.r_[low, low[border]], size=np.full(n * n + len(border), 2500.0), cell_ft=50.0,
                            fc=np.array(inner + [(k, n * n + i) for i, k in enumerate(border)]), inner=np.r_[np.ones(len(inner), bool), np.zeros(len(border), bool)])
        case._hollows(r, m, np.ones(len(m.at), bool))
        return r.c.mesh["small_hollow_ft"]

    beside, far = [(425, 0), (425, 650)], [(625, 0), (625, 650)]
    assert hole() == pytest.approx(22.5, abs=0.6) == hole(far, 130.0) == hole(beside, 95.0)
    assert hole(beside, 130.0) == 0.0


def test_results_that_are_older_than_the_model_beside_them_are_told(tmp_path):
    """HEC-RAS finishes, somebody changes the breach or the inflow in it, and the old results stay beside the new model without a word."""
    import h5py

    from datetime import datetime

    from openeap.expert import case, checks
    from openeap.hec import kept_runs

    side = "2D: Valley BCLine: Side 1"
    plan = ("Plan Title=Sunny day\r\nSimulation Date=01JAN2030,0000,01JAN2030,0600\r\nComputation Interval=5SEC\r\nBreach Loc=                ,                ,        ,True,Dam             \r\n"
            "Breach Method= 0 \r\nBreach Geom=98.1,60,210.4,1,1,False,0.5,230.2,0.43,2.6\r\nBreach Start=True,250,,\r\n")
    flow = ("Initial Storage Elev=Reservoir       ,330.00\r\nBoundary Location=                ,                ,        ,        ,                ,Valley          ,                ,Side 1             \r\n"
            "Interval=1HOUR\r\nFlow Hydrograph= 7 \r\n     200     300     900     500     300     250     200\r\nUse DSS=False\r\n"
            "Boundary Location=                ,                ,        ,        ,                ,Valley          ,                ,Outlet             \r\nFriction Slope=0.004,0\r\n"
            "Boundary Location=                ,                ,        ,        ,                ,Valley          ,                ,Harbor             \r\nInterval=1HOUR\r\nStage Hydrograph= 7 \r\n"
            "    3.48    3.48    3.48    3.48    3.48    3.48    3.48\r\nUse DSS=False\r\n")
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
        f[f"{drives}/Stage Hydrographs/2D: Valley BCLine: Harbor"] = [[h / 24, 3.48] for h in range(7)]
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
                            ("     900", "    9000", "the flow at Side 1 (up to 900 cfs in the results, 9,000 now)"), ("     500     300", "     800     800", "the hydrograph at Side 1"),
                            ("    3.48", "    9.20", "the water level at Harbor (up to 3.48 ft in the results, 9.20 now)")):
        assert said(flow=flow.replace(old, new))[0] == [words]
    other, finding = said(plan.replace("5SEC", "20SEC"), flow.replace("330.00", "331"), "24Dec2026 09:05:00")
    assert len(other) == 2 and finding.severity == "wrong" and "; and the geometry. Run the plan again" in finding.says
    other, finding = said(saved="24Dec2026 09:05:00")
    assert not other and finding.severity == "check" and "Dec 24, 2026, 09:05" in finding.says
    # OpenEAP wrote its model again after a run that was cut off, found it the same as before, and took the flood that was finished
    here, at = tmp_path / kept_runs.FOLDER / kept_runs.HERE, datetime(2026, 12, 24, 9, 6).timestamp()
    here.parent.mkdir()
    here.write_text(json.dumps({"p01": ["mark", *kept_runs._file(tmp_path / "a.p01.hdf"), at]}))
    assert said(saved="24Dec2026 09:05:00") == ([], None)
    assert said(saved="24Dec2026 11:05:00")[1].id == "old_results"  # and somebody saved the geometry after that
    here.write_text(json.dumps({"p01": ["mark", 1, 2, at]}))  # another program has written these results
    assert said(saved="24Dec2026 09:05:00")[1].id == "old_results"
    assert said(flow=flow.replace("Use DSS=False", "Use DSS=True").replace("     900", "    9000")) == ([], None)  # then the hydrograph stands in another file
    for f in ("a.p01", "a.u01", "a.g01.hdf"):
        (tmp_path / f).unlink()
    with h5py.File(tmp_path / "a.p01.hdf", "r") as f:  # the result alone
        r = case.Reader(f, tmp_path / "a.p01.hdf")
        case._since(r)
    assert r.c.plan["changed"] == [] and r.c.plan["geometry_saved"] is None


def test_the_roughness_of_a_2d_model_is_held_against_the_land_cover_class_by_class():
    """A small flood stays in the stream and in the woods beside it: its Manning's n is far from the one value of the whole valley, and still what the land cover gives."""
    from openeap.expert.context import known
    from openeap.expert.signs import against_cover

    dam = {"height_ft": 30.0, "crest_elev_ft": 30.0}
    table = known("sunny_day", dam, {}, 0.0, values={"near_dam_n": 2.0}, suggested={"near_dam_n": 2.0, "manning_n": 0.08})["suggested"]["n_table"]
    # woods, the channel and grass, and woods in the four steps right below the dam
    held = [[0.15, 0.45], [0.045, 0.2], [0.035, 0.15], [0.2812, 0.05], [0.2437, 0.05], [0.2062, 0.05], [0.1687, 0.05]]
    times = lambda k, t=table: math.exp(against_cover([[round(k * n, 5), w] for n, w in held], t))  # noqa: E731
    assert times(1.0) == pytest.approx(1.0, abs=0.002) and times(0.5) == pytest.approx(0.5, rel=0.01) and times(1.19) == pytest.approx(1.19, rel=0.01)
    assert math.isnan(against_cover([[0.08, 1.0]], table)) and math.isnan(against_cover([[0.0512, 0.6], [0.0931, 0.4]], table)) and math.isnan(against_cover([], table))
    # the project gives woods half of what OpenEAP suggests: the model does what the project says, and the note still says that it is little
    changed = known("sunny_day", dam, {}, 0.0, values={"near_dam_n": 2.0, "n_41": 0.075}, suggested={"near_dam_n": 2.0, "n_41": 0.15, "manning_n": 0.08})["suggested"]["n_table"]
    woods = [[0.075, 0.5], [0.045, 0.2], [0.035, 0.1], [0.1406, 0.2]]
    assert math.exp(against_cover(woods, changed)) == pytest.approx(0.5**0.7, rel=0.02)
    # four values under a small flood right below a dam in Pennsylvania, 0.433 times what they should be, fit another number by chance. Those of the whole area fit only the right one
    few = [[0.0309, 0.576], [0.0366, 0.209], [0.1219, 0.164], [0.0731, 0.051]]
    area = [[round(0.4334 * n, 4), 0.1] for n in (0.15, 0.09, 0.038, 0.045, 0.035, 0.2812, 0.1687, 0.0712, 0.0844, 0.026)]
    assert math.exp(against_cover(few, table, area)) == pytest.approx(0.4334, rel=0.01)
    assert math.isnan(against_cover(few, table, [[0.05, 0.4], [0.061, 0.3], [0.1, 0.2], [0.131, 0.1]]))  # another map of the land


def test_true_and_false_stay_what_they_are_in_a_kept_case(tmp_path):
    import numpy as np

    from openeap.expert.case import Case

    c = Case(kind="1d", mesh={"from_rest": [{"dam": np.bool_(False), "rs": np.str_("25427"), "ft": np.float32(2.5), "n": np.int64(3)}]})
    c.save(tmp_path / "case.npz")
    assert Case.load(tmp_path / "case.npz").mesh["from_rest"] == [{"dam": False, "rs": "25427", "ft": 2.5, "n": 3}]
