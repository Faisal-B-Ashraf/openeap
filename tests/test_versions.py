"""What HEC lists as wrong with a version of HEC-RAS, and the terrain that version 6.4 can lift by 1.0."""

import numpy as np
import pytest

from test_hec_models import dam, fake, researched  # noqa: F401 - the fixtures

from openeap.expert import doctor
from openeap.expert import versions as V
from openeap.expert.case import Case
from openeap.expert.finding import Finding, problems
from openeap.hec import fema_model, hms_model, input_tests, programs, ras_model, session

KNOWN = {"1d", "2d", "breach", "breach_2d_equation", "breach_simplified", "breach_dlbreach", "several_cores", "adjusting_step", "over_500000_cells", "terrain_edits", "structure_1d", "structure_2d",
         "several_areas", "bridge_2d", "culvert_2d", "gate_2d", "inflow_2d", "overflow_2d_equation", "energy_headwater", "several_plans"}


def test_one_version_has_many_names():
    assert V.key("HEC-RAS 6.4.1 June 2023") == V.key("6.41") == V.key("6.4.1") == (6, 4, 1)
    assert V.key("6.60") == V.key("6.6") == (6, 6, 0) and V.key("HEC-RAS 7.0.2") > V.key("6.6") > V.key("6.5")
    assert V.key("") == V.key("newest") == ()


def test_the_list_holds_together():
    assert len(V.issues()) >= 20
    for k in V.issues():
        assert V.key(k.first) and V.key(k.first) <= V.key(k.last), k.id
        assert not k.cured or V.key(k.cured) > V.key(k.last), k.id
        assert set(k.when) <= KNOWN and k.tells.endswith(".") and k.do.endswith("."), k.id
        assert all(V.page(v).endswith("v" + v) for v in (k.first, k.last)), k.id
    assert V.key(V.newest()) == max(V.key(v) for v in V._data()["pages"])


def test_only_what_touches_the_model_is_told():
    ids = lambda *a, **k: {x.id for x in V.touching(*a, **k)}  # noqa: E731
    bridge = {"2d", "breach", "structure_2d", "inflow_2d", "bridge_2d", "several_cores"}
    assert "bridge_flow_reported_low" in ids("6.2", bridge) and "bridge_flow_reported_low" not in ids("6.2", bridge - {"bridge_2d"}) | ids("6.3", bridge)
    assert {"bridges_in_several_areas"} <= ids("6.0", bridge | {"several_areas"}, ours=False) and "bridges_in_several_areas" not in ids("6.3", bridge | {"several_areas"}, ours=False)
    equation = {"2d", "breach", "breach_2d_equation"}  # OpenEAP uses the weir equation at the dam, another model may not
    assert "breach_with_2d_equation" in ids("6.2", equation, ours=False) and "breach_with_2d_equation" not in ids("6.2", equation)
    assert V.touching("6.2", bridge)[0].serious  # what can make the answer wrong comes first
    assert V.before("", "2d") == [] and "7.0.2" in V.before("6.2", "1d")[-1] and not any("newest" in x for x in V.before(V.newest(), "2d"))


def _installed(tmp_path, monkeypatch, *versions):
    """HEC-RAS as OpenEAP finds it on a computer with these versions in the usual place."""
    for v in versions:
        (tmp_path / "HEC" / "HEC-RAS" / v).mkdir(parents=True)
        (tmp_path / "HEC" / "HEC-RAS" / v / "Ras.exe").write_text("")
    monkeypatch.delenv("OPENEAP_RAS", raising=False)
    monkeypatch.setattr(programs, "_program_files", lambda: [tmp_path])
    monkeypatch.setattr(programs, "_registry", lambda word: [])
    return programs.find_ras()


def test_1d_takes_a_version_before_7_where_one_is_installed(tmp_path, monkeypatch):
    p = _installed(tmp_path, monkeypatch, "6.2", "6.6", "7.0.1", "5.0.7", "7.0.2")
    one = programs.suited(p, "1d")
    assert (p.version, one.version) == ("7.0.2", "6.6") and one.folder == tmp_path / "HEC" / "HEC-RAS" / "6.6" and one.usable and one.name == "HEC-RAS"
    assert one.others == ["7.0.2", "7.0.1", "6.2", "5.0.7"] and programs.suited(one, "1d") is one
    assert programs.suited(p, "2d") is p and "OpenEAP takes 6.6 for 1D" in p.message() and "for 1D" not in one.message()


def test_the_test_versions_of_7_count_as_7(tmp_path, monkeypatch):
    p = _installed(tmp_path, monkeypatch, "6.4.1", "6.7 Beta 4")
    assert (p.version, programs.suited(p, "1d").version) == ("6.7", "6.4.1") and programs.suited(p, "2d") is p


@pytest.mark.parametrize("versions", [("7.0.2",), ("7.0.1", "7.0.2"), ("5.0.7", "7.0.2"), ("6.2", "6.6")])
def test_1d_takes_the_newest_where_there_is_no_choice(versions, tmp_path, monkeypatch):
    p = _installed(tmp_path, monkeypatch, *versions)
    assert p.version == versions[-1] and programs.suited(p, "1d") is p and "for 1D" not in p.message()


def test_the_version_that_somebody_names_is_the_one_that_runs(tmp_path, monkeypatch):
    _installed(tmp_path, monkeypatch, "6.6", "7.0.2")
    monkeypatch.setenv("OPENEAP_RAS", str(tmp_path / "HEC" / "HEC-RAS" / "7.0.2"))
    assert programs.suited(programs.find_ras(), "1d").version == "7.0.2"


ONE, TWO = V.expected("1d"), V.expected("2d")


def test_what_openeap_s_own_trials_showed_is_told_for_1d_with_version_7():
    for v in ("6.7", "7.0", "7.0.1", "7.0.2"):
        x, = V.ours(v, ONE)
        assert "can lose a dam failure" in x and "HEC does not list it" in x and "Install HEC-RAS 6.6 beside version 7" in x
        assert V.ours(v, TWO) == V.ours(v, ONE - {"breach"}) == [] and x not in V.before(v, "1d")  # HEC's list is another one
    assert V.ours("6.6", ONE) == V.ours("6.2", ONE) == V.ours("", ONE) == []
    assert V.before("6.6", "1d")[-1].endswith("For 1D keep a version 6.") and "keep" not in V.before("6.6", "2d")[-1]
    for k in V.issues("seen"):
        assert V.key(k.first) <= V.key(k.last) and set(k.when) <= KNOWN and k.tells.endswith(".") and k.do.endswith(".") and k.id not in {x.id for x in V.issues()}


@pytest.mark.parametrize("program, kind, has, named", [("HEC-RAS 7.0.1 June 2026", "1d", ["breach"], True), ("HEC-RAS 6.6 September 2024", "1d", ["breach"], False), ("HEC-RAS 7.0.1 June 2026", "2d", ["breach"], False),
                                                       ("HEC-RAS 7.0.1 June 2026", "1d", [], False), ("HEC-HMS 4.13", "1d", ["breach"], False)])
def test_a_run_of_version_7_that_swings_names_the_version_first(program, kind, has, named):
    """0.14.0 named the crest of the dam and the step as the usual causes, and another try with them changed nothing."""
    c = Case(kind=kind, program=program)
    c.plan["has"] = has
    found = V.name(c, [Finding("sections_sparse", "check", "a", ["1"]), Finding("dam_flow_apart", "check", "b", ["2"]), Finding("oscillation", "note", "c", ["3"])])
    assert [f.evidence[-1] for f in found] == ["1", "2", "3"] and [len(f.evidence) for f in found] == [1, 2 if named else 1, 1]
    assert not named or found[1].evidence[0].startswith("This run was made with HEC-RAS 7.0.1. In 1D, HEC-RAS 7 can lose")
    calm = V.name(c, [Finding("sections_sparse", "check", "a", ["1"])])
    assert calm[0].evidence == ["1"] and V.name(c, []) == [] and V.LOST < set(problems())


def _of(dam, method):  # noqa: F811
    session.edit(dam.path, dam.hms_run(dam()), "ras", {"method": method})
    return dam.hms_run(dam())


@pytest.mark.parametrize("method, version", [("1d", "6.6"), ("2d", "7.0.1")])
def test_every_way_to_a_run_takes_the_version_for_its_model(method, version, dam, fake, tmp_path, monkeypatch):  # noqa: F811
    p, took = _installed(tmp_path / "programs", monkeypatch, "6.6", "7.0.1"), []
    run = _of(dam, method)
    monkeypatch.setattr(programs, "find_ras", lambda: p)
    monkeypatch.setattr(ras_model, "run_model", lambda r, say, prog: took.append(prog.version))
    monkeypatch.setattr(fema_model, "first", lambda r, prog, say: took.append(prog.version))
    monkeypatch.setattr(session, "_look_over", lambda *a, **k: None)
    session.run_programs(dam.path, "ras", lambda s: None, offline=True)
    assert took == [version] * 2 and session._river_ready(dam.path, None, True)[1].version == version
    a = session.ahead(run, "ras")
    assert a["known_for"] == f"HEC-RAS {version}" and a["ours"] == [] and "run breaks off" not in session.ahead_text(run, "ras")
    monkeypatch.setattr(input_tests, "check", lambda r, prog, say: prog.version)
    assert session.test_inputs(dam.path, offline=True) == "6.6"  # they are always 1D


def test_who_has_version_7_alone_reads_it_before_a_1d_run_and_after_one_that_broke_off(dam, fake, tmp_path, monkeypatch):  # noqa: F811
    p = _installed(tmp_path / "programs", monkeypatch, "7.0.1")
    run = _of(dam, "1d")
    monkeypatch.setattr(programs, "find_ras", lambda: p)
    said, = V.ours("7.0.1", ONE)
    assert session.ahead(run, "ras")["ours"] == [said] and said in session.ahead_text(run, "ras")

    def breaks(r, say, prog):
        raise hms_model.HecError("HEC-RAS did not finish the plan: Unsteady Went Unstable. It says: 1D Solution went unstable")

    monkeypatch.setattr(ras_model, "run_model", breaks)
    monkeypatch.setattr(fema_model, "first", lambda r, prog, say: None)
    monkeypatch.setattr(doctor, "by_itself", lambda found, tried: None)
    with pytest.raises(hms_model.HecError) as e:
        session.run_programs(dam.path, "ras", lambda s: None, offline=True)
    assert str(e.value).endswith(said) and "ran away" in str(e.value)


def test_a_culvert_under_a_road_that_the_flood_drowns_and_version_7_0_1():
    own = {"road_mill_rd": "structure", "road_mill_rd_kind": "box"}
    told = lambda v: any("passes nothing" in x for x in V.before("7.0.1", "2d", v))  # noqa: E731
    assert told(own) and not told(own | {"over_roads": "weir"}) and not told(own | {"road_mill_rd": "blocked"})


def test_the_finding_about_a_run():
    c = Case(program="HEC-RAS 6.2 March 2022", kind="2d", plan={"has": ["breach", "bridge_2d", "structure_2d"]})
    f, = V.examine(c)
    assert f.id == "old_version" and f.severity == "check" and "HEC-RAS 6.2 that touch" in f.says and any("RASKI" in x for x in f.evidence) and f.problem.title
    c.plan["has"].remove("bridge_2d")
    assert V.examine(c) == []
    c.program = "HEC-HMS 4.13"
    assert V.examine(c) == []


@pytest.mark.parametrize("off", [(0.0, 0.0), (1.0, 1.0), (1.0, 2.5)])
def test_a_terrain_that_comes_out_too_high_is_made_again(off, tmp_path, monkeypatch):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    from openeap.hec import ras_run
    from openeap.hec.hms_model import HecError
    from openeap.hec.programs import Program

    z = np.add.outer(np.arange(60.0), np.arange(80.0)) * 0.1 + 700
    z[:20, :20] = np.nan
    tif = tmp_path / "ground_ft.tif"
    kind = dict(driver="GTiff", height=60, width=80, count=1, dtype="float32", crs="EPSG:26918", transform=from_origin(0, 600, 10, 10), nodata=np.nan)
    with rasterio.open(tif, "w", **kind) as f:
        f.write(z.astype("float32"), 1)
    made = []

    def create(prog, src, prj, out, say):
        with rasterio.open(src) as f:
            ground = f.read(1)
        made.append(ground)
        with rasterio.open(out.with_name(f"{out.stem}.{src.stem}.tif"), "w", **{**kind, "nodata": -9999.0}) as f:
            f.write(np.where(np.isnan(ground), -9999.0, ground + off[min(len(made), 2) - 1]).astype("float32"), 1)
        return out

    monkeypatch.setattr(ras_run, "_create_terrain", create)
    go = lambda: ras_run.make_terrain(Program("HEC-RAS", "", "", (6, 0), version="6.4"), tif, tmp_path / "p.prj", tmp_path / "Terrain.hdf")  # noqa: E731
    if off == (1.0, 2.5):
        with pytest.raises(HecError, match=r"\+1.50 ft off"):
            go()
    else:
        go()
        assert len(made) == (2 if off[0] else 1)
        assert np.nanmedian(made[-1] - z) == pytest.approx(-off[0], abs=1e-3) and np.isnan(made[-1][:20, :20]).all()
    assert not list(tmp_path.glob("ground_ft_moved.tif"))
