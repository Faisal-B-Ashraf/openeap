"""Where the water of a 2D run is read: at a mile, right below the dam, and on both sides of a road."""

from types import SimpleNamespace

import numpy as np
import pytest

from openeap.hec import openings, ras1d_run, ras_read, road_report, road_results
from openeap.hec.roads import Way

SLOPE = 0.03


def valley(cell=100.0, long=6000.0, turn=0.0, tilt=0.0):
    """A steep valley as a grid of cells, its river along the middle, turned about where the river begins. tilt: how much the floor falls to the river's right."""
    x, y = (q.ravel() for q in np.meshgrid(np.arange(-500.0, long + 500.0, cell) + cell / 2, np.arange(-600.0, 600.0, cell) + cell / 2))
    low = 500.0 - SLOPE * x + (0.05 * np.abs(y) if not tilt else tilt * y)
    c, s = np.cos(turn), np.sin(turn)
    mesh = ras_read.Mesh(np.column_stack((c * x - s * y, s * x + c * y)), low, np.zeros((0, 2), int), np.zeros(0), np.ones(len(x), bool), np.full(len(x), cell**2))
    line = np.column_stack((np.linspace(0.0, long, 61), np.zeros(61)))
    return mesh, np.column_stack((c * line[:, 0] - s * line[:, 1], s * line[:, 0] + c * line[:, 1])), x, y


def places(monkeypatch, mesh, river, cell, sunny=None, toe=0.0, sid="sdf"):
    for k in ("Cuts", "Depth"):
        monkeypatch.setattr(ras_read, k, lambda *a, **kw: None)
    monkeypatch.setattr(ras_read.Places, "_last", lambda self: None)
    b = lambda c, own=None: SimpleNamespace(scene=SimpleNamespace(cell_ft=c, perimeter=[(0, 0), (1, 0), (1, 1)]), sunny=own, ground=None, tide=None)  # noqa: E731
    own = None if sunny is None else b(sunny)
    built = b(cell, own)
    built.of = lambda s: own if s == "sunny_day" and own else built
    return ras_read.Places(SimpleNamespace(sid=sid, mesh=mesh), built, river, toe)


@pytest.mark.parametrize("turn", (0.0, 0.6))
def test_the_water_at_a_mile_is_read_across_the_valley_and_not_further_down(monkeypatch, turn):
    mesh, river, x, y = valley(turn=turn)
    look = places(monkeypatch, mesh, river, 100.0)
    for s in (0.0, 730.0, 3210.0, 6000.0):  # also where the river's line begins and ends
        i = look.near(s)
        assert abs(x[i] - s) <= 50.0 and abs(y[i]) == 50.0, (s, x[i], y[i])


def test_low_ground_beside_a_river_that_the_map_draws_off_its_place_is_found(monkeypatch):
    mesh, river, x, y = valley()
    look = places(monkeypatch, mesh, river + [0.0, 220.0], 100.0)
    i = look.near(2000.0)
    assert abs(x[i] - 2000.0) <= 50.0 and abs(y[i]) == 50.0


def test_every_flood_is_read_at_the_same_place_below_the_dam(monkeypatch):
    at = {}
    for sid, cell in (("sdf", 150.0), ("sunny_day", 50.0)):  # the sunny-day flood on a finer mesh of its own
        mesh, river, x, y = valley(cell)
        i = places(monkeypatch, mesh, river, 150.0, sunny=50.0, toe=40.0, sid=sid).first()
        at[sid] = x[i]
        assert abs(x[i] - 340.0) <= cell / 2
    assert abs(at["sdf"] - at["sunny_day"]) <= 100.0


def test_a_road_at_a_slant_is_read_on_both_sides_of_its_own_bank(monkeypatch):
    mesh, river, x, y = valley(tilt=0.1)  # the floor lies lowest on the right, where this road comes down the valley to meet the river's side
    s, crest = 3000.0, [(3000.0 + 2.0 * k, float(k)) for k in (-600, 600)]
    look = places(monkeypatch, mesh, river, 100.0)
    side = lambda i: x[i] - s - 2.0 * y[i]  # < 0: above the bank  # noqa: E731
    above, below = look.beside(s, crest)
    assert side(above) < 0 < side(below) and abs(x[above] - s + openings.BESIDE_FT) <= 50.0 and abs(x[below] - s - openings.BESIDE_FT) <= 50.0
    assert side(look.beside(s)[0]) > 0  # without its crest the lowest ground lies on the other side
    look.pl.top = np.where(side(np.arange(len(x))) < 0, 480.0, 450.0)  # a pond above the bank
    look.pl.wse, look.pl.t_hr, look.flow = look.pl.top[None], np.array([1.0]), lambda s: np.array([900.0])
    way = Way(SimpleNamespace(kind="road", s=s, crest=crest, key="r", name="Mill Rd", mile=0.57), "open", top=477.0, said="open", by="you")
    row, = road_results.rows("sdf", [way], look.pl, look, 0.0, 0.0)
    assert (row["over_road_ft"], row["over_from_hr"], row["level_above_ft"], row["level_below_ft"]) == (3.0, 1.0, 480.0, 450.0) and row["bed_fall_ft"] == round(look.pl.mesh.low[above] - look.pl.mesh.low[below], 1) > 0 and road_results.depth_over(way, look.pl, look, 10.0) == -7.0
    assert max(openings.BESIDE_FT, 150.0) == openings.BESIDE_FT and abs(x[places(monkeypatch, mesh, river, 100.0, sunny=200.0).beside(s)[0]] - s + 300.0) <= 50.0  # past the cells along the bank


def test_an_open_road_in_a_steep_valley_is_not_under_the_water_that_stands_higher_up(monkeypatch, tmp_path):
    mesh, river, x, y = valley()
    look = places(monkeypatch, mesh, river, 100.0)
    deep = 4.0
    look.pl.wse = np.vstack([mesh.low, mesh.low + deep]).astype(float)
    look.pl.top, look.pl.t_hr, look.flow = mesh.low + deep, np.array([0.0, 1.0]), lambda s: np.array([0.0, 900.0])
    bed = 500.0 - SLOPE * 3000.0
    road = SimpleNamespace(kind="road", s=3000.0, crest=[(3000.0, -500.0), (3000.0, 500.0)], key="r", name="Mill Rd", mile=0.57)
    row, = road_results.rows("sdf", [Way(road, "open", top=bed + 14.0, said="open", by="you")], look.pl, look, 0.0, 0.0)
    assert row["over_road_ft"] == 0.0 and row["over_from_hr"] == ""  # 500 ft up the valley the water stands 15 ft higher, over the road's own level
    assert row["level_above_ft"] == pytest.approx(bed + 200.0 * SLOPE + deep + 2.5, abs=1.6) and row["level_above_ft"] - row["level_below_ft"] == pytest.approx(400.0 * SLOPE, abs=3.1)
    assert road_report.held(row) == pytest.approx(0.0, abs=0.2)  # the valley falls so much itself
    road_results._write(tmp_path / "roads.csv", [{**row, "bed_fall_ft": row["bed_fall_ft"] - 2.0}])
    _, head, (cells,) = road_report.blocks(road_report.read(tmp_path))[-1]
    assert dict(zip(head, cells)) == {"Road": "Mill Rd", "River mile": "0.57", "Design flood breach: largest flow (cfs)": "900", "Design flood breach: held back (ft)": "2.0", "Design flood breach: over the road (ft)": "dry"}


def test_a_road_in_1d_is_read_at_the_cross_sections_next_to_it():
    look = object.__new__(ras1d_run.Places1D)
    look.s = np.array([0.0, 280.0, 940.0, 1070.0, 1600.0, 2000.0, 2400.0])
    assert look.beside(1000.0, [(0.0, 0.0), (1.0, 1.0)]) == (2, 3)  # not the one 720 ft up the river
    assert look.beside(2000.4) == (4, 6) and look.beside(-5.0) == (0, 0) and look.beside(2400.0) == (5, 6)  # on a cross section, above the first and at the last
    look.s = np.array([0.0, 500.0, 501.5, 900.0])
    assert look.beside(500.75) == (1, 2)  # FEMA's two sections on both sides of something thin
