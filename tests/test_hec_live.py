"""HEC-HMS and HEC-RAS for real, on a computer that has them. Off unless OPENEAP_LIVE=1 (a RAS run takes a minute)."""

import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from openeap.hec import ras_files, ras_read, ras_run
from openeap.hec.programs import find_hms, find_ras

live = os.environ.get("OPENEAP_LIVE") == "1"


@pytest.mark.skipif(not (live and find_ras().usable), reason="needs OPENEAP_LIVE=1 and HEC-RAS")
def test_ras_computes_a_made_up_valley(tmp_path):
    import h5py
    from pyproj import CRS

    import valley

    keep = os.environ.get("OPENEAP_LIVE_DIR")
    out = Path(keep) / "valley" if keep else tmp_path
    shutil.rmtree(out, ignore_errors=True)
    prog = find_ras()
    prj = ras_files.write(valley.scene(), valley.plans(), out, ras_run.version_text(prog))
    tif = valley.ground().save(out / "Terrain" / "ground_ft.tif")
    wkt = out / "Terrain" / "Projection.prj"
    wkt.write_text(CRS.from_epsg(valley.EPSG).to_wkt("WKT1_ESRI"))
    ras_run.make_terrain(prog, tif, wkt, out / "Terrain" / "Terrain.hdf", print)
    for i, pl in enumerate(valley.plans(), 1):
        hdf = ras_run.compute(prog, prj, i, 900, print)
        with h5py.File(hdf, "r") as f:
            ws = f["Results/Unsteady/Output/Output Blocks/Base Output/Summary Output/2D Flow Areas/Valley/Maximum Water Surface"][0]
            assert len(ws) >= len(valley.scene().cells)
        r = ras_read.read(hdf, pl.sid)
        cut = ras_read.Cuts(r.mesh, np.array([[valley.X0, valley.Y0], [valley.X0 + valley.LENGTH, valley.Y0]]))
        flows = [round(float(cut.flow(r, s).max())) for s in (500.0, 3000.0, 6500.0, 11000.0)]
        print(pl.sid, "breach at", r.breach_hr, "hr; dam", round(float(r.dam_flow.max())), "cfs; down the valley", flows, "volume error", r.volume_error_pct)
        assert (r.breach_hr is not None) == (pl.breach is not None)
        assert flows[0] == pytest.approx(float(r.dam_flow.max()), rel=0.15) and flows[-1] < 1.1 * flows[0]


@pytest.mark.skipif(not (live and find_ras().usable), reason="needs OPENEAP_LIVE=1 and HEC-RAS")
def test_ras_takes_manning_n_from_the_land_cover(tmp_path):
    """The stream channel and two kinds of land cover reach the cell faces, and the runs use them."""
    from dataclasses import replace
    from types import SimpleNamespace

    import h5py
    from pyproj import CRS

    import valley
    from openeap.hec import ras_cover, ras_model
    from openeap.hec.ras_scene import Cover

    keep = os.environ.get("OPENEAP_LIVE_DIR")
    out = Path(keep) / "cover" if keep else tmp_path
    shutil.rmtree(out, ignore_errors=True)
    prog, sc = find_ras(), valley.scene()
    plans = [replace(p, breach=None, hours=3.0) for p in valley.plans()[1:]]
    x0, y1 = valley.X0 - 200.0, valley.Y0 + valley.HALF + 200.0
    codes = np.full((340, 1240), 41, "uint8")
    codes[:, 620:] = 71  # grass in the lower half
    codes = ras_cover.draw_channel(codes, np.array([[valley.X0, valley.Y0], [valley.X0 + valley.LENGTH + 100, valley.Y0]]), lambda s: 100.0, x0, y1, 10.0)
    table = [(0, "NoData", 0.06), (1, "Stream channel", 0.045), (41, "Deciduous forest", 0.15), (71, "Grassland", 0.03)]
    b = SimpleNamespace(cover=Cover(codes, x0, y1, 10.0, table, None), scene=sc)
    prj = ras_files.write(sc, plans, out, ras_run.version_text(prog), cover=True)
    hdf = ras_cover.write_layer(out / ras_cover.FOLDER, codes, x0, y1, 10.0, valley.EPSG, table)
    tif = valley.ground().save(out / "Terrain" / "ground_ft.tif")
    (out / "Terrain" / "Projection.prj").write_text(CRS.from_epsg(valley.EPSG).to_wkt("WKT1_ESRI"))
    ras_run.make_terrain(prog, tif, out / "Terrain" / "Projection.prj", out / "Terrain" / "Terrain.hdf", print)
    ras_model._land_cover(b, plans, prj, prog, 900, print)
    g = prj.with_suffix(".g01.hdf")
    print("geometry file:", ras_cover.used(g, ras_files.AREA))
    r = ras_read.read(ras_run.compute(prog, prj, 1, 900, print), plans[0].sid)
    n = ras_cover.used(prj.with_suffix(".p01.hdf"), ras_files.AREA)
    mixed = ras_cover.values(prj.with_suffix(".p01.hdf"), ras_files.AREA)
    print("result file:", n, "volume error", r.volume_error_pct, "different values:", len(mixed), mixed[:12])

    # does the tie outlive a change of the text geometry (a finer or moved mesh)?
    ras_files.write(replace(sc, manning=0.061), plans, out, ras_run.version_text(prog), cover=True)
    ras_run.compute(prog, prj, 1, 900, print)
    with h5py.File(g, "r") as f:
        print("after a new .g01:", ras_cover.used(g, ras_files.AREA), {k: v for k, v in f["Geometry"].attrs.items() if "Land" in k})
    assert hdf.exists() and n[0] < 0.035 and n[2] > 0.14
    assert len(mixed) > 10  # a face partly in the stream has a value between the two


@pytest.mark.skipif(not (live and find_hms().usable), reason="needs OPENEAP_LIVE=1 and HEC-HMS")
def test_hms_agrees_with_openeap(tmp_path):
    from openeap.hec import hms_model
    from openeap.pipeline import Run, stage_hydrology
    from openeap.project import Project

    src = Path(__file__).resolve().parents[1] / "examples" / "lake_needwood"
    shutil.copytree(src, tmp_path / "nw", ignore=shutil.ignore_patterns("out", "sample_output"))
    r = Run(Project.load(tmp_path / "nw" / "project.yaml"), tmp_path / "nw" / "out", offline=True)
    stage_hydrology(r)
    own = r.cache["sdf_routing"]
    res = hms_model.run_model(r, print)
    assert abs(res.inflow.max() / own.peak_inflow - 1) < 0.02
    assert abs(res.elev.max() - own.peak_elev) < 0.15
