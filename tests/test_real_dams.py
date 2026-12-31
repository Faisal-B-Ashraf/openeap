"""Things that went wrong on real dams in the training lab, each with the smallest case that shows it."""

import math

import numpy as np
import pytest
import shapely

from openeap.hec import ground, ras_run, ras_scene
from openeap.research.terrain import flow_direction

LON, LAT = -77.0, 39.0
FT_LAT = 0.3048 / 111_320
FT_LON = FT_LAT / math.cos(math.radians(LAT))


def line(*xy):
    return [(LON + x * FT_LON, LAT + y * FT_LAT) for x, y in xy]


def test_the_flow_direction_is_right_when_the_river_line_begins_above_the_dam():
    """NHDPlus gives the whole flowline a dam is on: here 2,000 ft of it lie above the dam."""
    fx, fy = flow_direction(line((-2000, 0), (-900, 0), (900, 0), (900, -3000)), LON, LAT)
    assert fx == pytest.approx(1.0, abs=1e-3) and abs(fy) < 1e-3
    assert flow_direction(line((0, 0), (0, -300), (0, -900)), LON, LAT)[1] == pytest.approx(-1.0, abs=1e-3)  # and when it begins at the dam
    assert flow_direction(line((-900, 0), (0, 0)), LON, LAT)[0] == pytest.approx(1.0, abs=1e-3)  # and when it ends there


def axis(length=600.0):
    return ras_scene.Axis(np.array([0.0, 0.0]), np.array([1.0, 0.0]), np.array([0.0, -1.0]), 0.0, 1.0)


def test_only_the_ground_near_the_dam_counts_as_the_reservoirs_side():
    """The line of the dam's foot once went on to both sides through everything. In Iowa it cut off an arm of a lake a mile beside the dam, in Rhode Island the marsh behind a beach, in New York a valley with 39 ft of water."""
    straight = np.column_stack([np.zeros(150), -np.arange(0, 15000, 100.0)])
    behind = ras_scene._behind(axis(), straight, 600.0, 0.0, 100.0, 100.0, 500.0)
    assert behind.covers(shapely.box(-950, -99, 950, 2000)) and not behind.intersects(shapely.box(1100, -5000, 9000, 9000)) and not behind.intersects(shapely.box(-9000, -5000, -1100, 9000))
    wider = ras_scene._behind(axis(), straight, 600.0, 400.0, 100.0, 100.0, 500.0)  # the dam's line in the model is longer by its spillways
    assert wider.covers(shapely.box(-1350, -99, 1350, 2000)) and not wider.intersects(shapely.box(1500, -5000, 9000, 9000))


def test_a_river_that_turns_back_past_the_dam_keeps_its_valley():
    """Below the dam the river runs south, then east, then north past the end of the dam: the ground nearer to it than to the dam belongs to the 2D area."""
    turns = [(0, 0), (0, -1500), (900, -1500), (900, 6000)]
    river = np.array([(q.x, q.y) for q in shapely.line_interpolate_point(shapely.LineString(turns), np.arange(0, 9900, 100.0))])
    behind = ras_scene._behind(axis(), river, 600.0, 0.0, 100.0, 100.0, 500.0)
    assert behind.contains(shapely.Point(0, 500)) and behind.contains(shapely.Point(500, 0)) and behind.contains(shapely.Point(-900, 400))
    assert not any(behind.contains(shapely.Point(900, y)) for y in (-50, 0, 500, 1000, 3000, 6000))


def test_a_storage_curve_never_stands_still():
    ev = ras_scene.rising([(100.0, 0.0), (100.5, 0.0), (101.0, 0.0), (101.5, 0.01), (102.0, 0.3), (103.0, 0.3), (104.0, 9.0)])
    v = [s for _, s in ev]
    assert v[0] == 0 and all(b > a for a, b in zip(v, v[1:])) and v[-1] == 9.0 and v[4] == 0.3
    # the normal pool at 24.308 ft and the spillway's crest at 24.31, both rounded for HEC-RAS
    assert ras_scene.rising([(24.0, 86.76), (24.31, 89.0), (24.31, 89.01), (24.41, 89.74)]) == [(24.0, 86.76), (24.31, 89.0), (24.41, 89.74)]


def test_the_foot_of_the_dam_is_where_its_face_ends_in_the_lidar():
    y = 1000.0 - (np.arange(400) + 0.5) * 5.0
    face = np.clip(80.0 + np.minimum(y, 0.0) / 4.0, 0.0, 80.0)  # 4 to 1 from the crest at y = 0: 320 ft long
    g = ground.Ground(np.repeat(face[:, None], 400, axis=1).astype("float32"), -1000.0, 1000.0, 5.0, 2248)
    assert ras_scene.foot_of_dam(g, axis(), 0.0, 600.0, 190.0) == pytest.approx(300.0, abs=25)
    assert ras_scene.foot_of_dam(g, axis(), 0.0, 600.0, 350.0) == 350.0  # never closer than the list says


def test_what_hec_ras_refuses_before_computing_is_shown(tmp_path):
    (tmp_path / "openeap.p02.data_errors.txt").write_text("Storage Area: Reservoir       \r\n - Volume Elevation relationship does not have increasing volume.\r\n")
    said = ras_run.messages(tmp_path / "openeap.prj", 2)
    assert "refused the data" in said and "Storage Area: Reservoir" in said and "does not have increasing volume" in said


def test_a_note_on_hec_ras_s_own_map_does_not_stand_before_what_stopped_the_run(tmp_path):
    """HEC-RAS 7.0.1 at a dam in Iowa: "not stable (... It says: The generated edge lines have self intersections ...)", and only behind it that the solution went unstable."""
    note = "The generated edge lines have self intersections, the interpolation surface may not generate correctly because of this.  See the points in the error layer."
    (tmp_path / "openeap.p03.computeMsgs.txt").write_text(f"Writing Geometry...\r\n{note}\r\n1D Solution went unstable\r\n")
    assert ras_run.messages(tmp_path / "openeap.prj", 3) == "It says: 1D Solution went unstable"
    (tmp_path / "openeap.p04.computeMsgs.txt").write_text(f"Writing Geometry...\r\n{note}\r\n")
    assert note in ras_run.messages(tmp_path / "openeap.prj", 4)  # better than nothing


def test_two_unnamed_streams_at_one_place_keep_their_own_floods():
    from openeap.side_inflows import coincident_inflows

    t = {"name": "Unnamed tributary", "river_mile": 0.4, "curve_number": 75.0, "watershed_slope_pct": 4.0, "receiving_river": False, "mean_flow_cfs": 1.0}
    streams = [{**t, "comid": 1, "drainage_area_sqmi": 1.0, "hydraulic_length_ft": 9000.0}, {**t, "comid": 2, "drainage_area_sqmi": 2.0, "hydraulic_length_ft": 14000.0},
               {**t, "comid": 3, "drainage_area_sqmi": 0.05, "hydraulic_length_ft": 1500.0}]  # the last is too small to model
    storm = np.r_[np.zeros(40), np.full(20, 0.3), np.zeros(200)]
    rows, hydro, _ = coincident_inflows(streams, None, storm, "storm", 6.0, 1.0, False, 0.1)
    assert len(hydro) == 2 and [r.get("label") in hydro for r in rows] == [True, True, False]
    assert hydro[rows[1]["label"]].max() > hydro[rows[0]["label"]].max()


def test_no_normal_storage_still_gives_a_pool():
    from openeap.hydrology import Reservoir
    from openeap.project import Dam

    base = dict(nid_id="X", name="X", latitude=40.0, longitude=-80.0, state="PA", hazard_class="High", height_ft=20.0, crest_length_ft=500.0, max_storage_acft=900.0,
                surface_area_acres=60.0, drainage_area_sqmi=1.0, dam_type="earthen", normal_storage_acft=0.0, streambed_elev_ft=0.0)
    dry = Reservoir(Dam(**base))
    assert dry.dam.normal_pool_elev_ft == 16.0 and "80%" in dry.normal_pool_assumed
    weir = Reservoir(Dam(**base, outlets=[{"name": "Spillway", "crest_elev_ft": 14.0, "length_ft": 40.0}]))
    assert weir.dam.normal_pool_elev_ft == 14.0 and "spillway" in weir.normal_pool_assumed
