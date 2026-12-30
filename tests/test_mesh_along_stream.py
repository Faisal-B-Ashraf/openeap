"""Rows of 2D cells along a stream."""

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

from openeap.hec import ras_mesh


def test_rows_of_cells_follow_the_stream():
    """A stream as wide as a cell that winds through a regular grid: the rows stand on its line, HEC-RAS can take every cell, and there are about as many as before."""
    x = np.linspace(0.0, 3000.0, 400)
    stream = np.column_stack((x, 600.0 + 200.0 * np.sin(x / 300.0)))
    area = Polygon([(0, 0), (3000, 0), (3000, 1200), (0, 1200)])

    def on_the_line(streams):
        P, pts, problems = ras_mesh.build(area, 50.0, streams=streams)
        order, geoms = ras_mesh.cells_of(Polygon(P), pts)
        assert not problems and all(g.geom_type == "Polygon" and ras_mesh.sides(g, Polygon(P)) <= ras_mesh.MAX_SIDES for g in geoms)
        return int((shapely.distance(shapely.points(pts), LineString(stream)) < 1.0).sum()), len(pts)

    on, many = on_the_line([stream])
    off, few = on_the_line([])
    assert on > 0.9 * LineString(stream).length / 50.0 - 2 and off < 0.3 * on and abs(many - few) < 0.05 * few


def test_a_road_bank_keeps_its_cells_where_a_stream_crosses_it():
    area = Polygon([(0, 0), (3000, 0), (3000, 1200), (0, 1200)])
    bank, stream = np.array([[1500.0, 100.0], [1500.0, 1100.0]]), np.array([[0.0, 610.0], [3000.0, 640.0]])
    plain = ras_mesh.build(area, 50.0, [(bank, 0)])[1]
    rows = ras_mesh.build(area, 50.0, [(bank, 0)], streams=[stream])[1]
    beside = lambda p: {tuple(q) for q in np.round(p[np.abs(p[:, 0] - 1500.0) < 30.0], 3)}  # noqa: E731
    assert len(beside(plain)) > 20 and beside(plain) == beside(rows)
