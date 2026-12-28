"""What HEC lists as wrong with a version of HEC-RAS, and the terrain that version 6.4 can lift by 1.0."""

import numpy as np
import pytest

from openeap.expert import versions as V
from openeap.expert.case import Case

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
