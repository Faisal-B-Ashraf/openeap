"""How far the water runs to the lower end of a watershed, which sets its lag time: over the lidar's ground, inside the watershed of the map."""

import numpy as np
import pytest
from test_large_rivers import river
from test_overland import place, stream
from test_own_stream import Hills, feet, hills

from openeap.gates import Status
from openeap.hec.settings import hms
from openeap.pipeline import stage_hydrology
from openeap.research import flow_length as FL
from openeap.research import sources as S
from openeap.research import tributaries as TR

VALLEY = {"type": "Polygon", "coordinates": [[place(x, s) for x, s in ((-2_500, -6_000), (2_500, -6_000), (2_500, 4_890), (-2_500, 4_890), (-2_500, -6_000))]]}  # of the creek at x = 0
SQMI = 5_000 * 10_890 / 5280**2
TRUE_FT = 2_490 + 10_890  # down the side of the valley, and then along the creek


class Creek(Hills):
    """The map has only the lowest part of the creek, `short`, or one that comes out of a river far away."""

    def __init__(self, begins, comes_from=(), **kw):
        super().__init__(lambda x, s: hills(x, s, dam=False), [stream(700, "Dry Creek", (0, begins), (0, 4_890), into=802, sqkm=5.0), *comes_from], 700, **kw)

    def get_json(self, url, params=None):
        if "/navigation/UM/flowlines" in url:
            return {"features": [{"properties": {"nhdplus_comid": c}, "geometry": f["geometry"]} for c, f in self.streams.items()]}
        return super().get_json(url, params)


def test_the_longest_way_runs_from_the_divide_to_the_lower_end():
    ft, line = FL.longest(Creek(0), VALLEY, place(0, 4_890))
    way = feet(line)
    assert ft == pytest.approx(TRUE_FT, rel=0.03) and abs(abs(way[0][0]) - 2_500) < 80 and way[0][1] < -5_800 and way[-1] == pytest.approx([0, 4_890], abs=60)
    low = way[(way[:, 1] > -5_000)]
    assert np.abs(low[:, 0]).max() < 60  # along the creek
    # the map's lower end stands beside the creek of the lidar: all of the water still comes to it
    assert FL.longest(Creek(0), VALLEY, place(120, 4_600))[0] == pytest.approx(ft, rel=0.02)
    # the stream's line ends in an island of the map's watershed, beside it
    apart = {"type": "MultiPolygon", "coordinates": [VALLEY["coordinates"], [[place(x, s) for x, s in ((-200, 5_000), (200, 5_000), (200, 5_400), (-200, 5_400), (-200, 5_000))]]]}
    assert FL.longest(Creek(0), apart, place(0, 5_100))[0] == pytest.approx(ft, rel=0.01)


def test_the_maps_length_counts_where_it_is_usual(monkeypatch):
    usual = S.neh_flow_length_ft(SQMI)
    got = FL.of(Creek(-5_000), 700, VALLEY)
    assert got["by"] == "map" and got["total_ft"] == got["map_ft"] == pytest.approx(10_890, rel=0.01) and 0.5 * usual < got["total_ft"]
    always = FL.of(Creek(-5_000), 700, VALLEY, always=True)
    assert always["by"] == "lidar" and always["total_ft"] == pytest.approx(TRUE_FT, rel=0.03) and always["map_ft"] == got["total_ft"]
    # the creek of the map goes up the river that it leaves: hundreds of miles
    leaves = stream(701, "Long River", (900_000, 1_000_000), (0, -5_000), into=700, sqkm=9_000.0)
    http = Creek(-5_000, [leaves])
    assert S.flow_length_ft(S.nldi_navigate(http, 700, "UM", "flowlines", 1000.0), VALLEY)["total_ft"] > 1e6
    got = FL.of(http, 700, VALLEY)
    assert got["by"] == "lidar" and got["total_ft"] == pytest.approx(TRUE_FT, rel=0.03) and got["map_ft"] > 1e6
    # and nobody can follow the ground: then what is usual for the area
    monkeypatch.setattr(http, "get_bytes", lambda *a, **kw: (_ for _ in ()).throw(ValueError("the elevation service does not answer")))
    got = FL.of(http, 700, VALLEY)
    assert got["by"] == "formula" and got["total_ft"] == pytest.approx(usual, rel=0.002) and "does not answer" in got["failed"]
    assert "did not give the line" in FL.of(http, 702, VALLEY)["failed"]
    monkeypatch.setattr(http, "streams", {700: http.streams[700]})
    got = FL.of(http, 700, VALLEY, always=True)
    assert got["by"] == "map" and got["total_ft"] == pytest.approx(10_890, rel=0.01)
    assert FL.of(http, 700, None)["total_ft"] == pytest.approx(9_890, rel=0.01)  # the channel alone, without a watershed


def test_a_side_stream_does_not_go_up_the_river_either(monkeypatch):
    monkeypatch.setattr(TR, "land_inputs", lambda *a: {})
    leaves = stream(701, "Long River", (900_000, 1_000_000), (0, -5_000), into=700, sqkm=9_000.0)
    for more, by in (([], "map"), ([leaves], "lidar")):
        http = Creek(-5_000, more, basin_sqmi=2.0)
        got = TR.basin_inputs(http, 700)
        assert got["length_by"] == by and got["basin_area_sqmi"] == pytest.approx(2.0, rel=0.02) and FL.usual(got["hydraulic_length_ft"], 2.0)


@pytest.mark.parametrize("ft, status, says", [(38_000.0, Status.PASS, "38,000 ft, goes with its 9.51"), (3_071_570.0, Status.SIGNOFF, "3,071,570 ft in this project"), (15_000.0, Status.WARN, "15,000 ft in this"), (7.4, Status.SIGNOFF, "7.4 miles are 39,072 ft")])
def test_a_length_that_goes_with_no_such_watershed_is_asked_about(tmp_path, ft, status, says):
    """At Devils Lake Dam in Texas (TX04749) the national map's stream leads up the Trinity River, 582 miles. The design flood came out at 2,017 cfs from 9.5 square miles under 47 inches of rain, and no check said a word."""
    run, by = river(tmp_path, 9.51, lag_hr=None, hydraulic_length_ft=ft, watershed_slope_pct=4.0)
    gate, peak = by["hydrology.flow_length"], run.record.get("sdf.peak_inflow_cfs")
    assert gate.status is status and says in gate.message
    if status is not Status.PASS:
        more = float(gate.message.split("at most ")[1].split(" cfs")[0].replace(",", ""))
        assert (more > 1.2 * peak) == (ft > 39_000) and f"instead of {peak:,.0f}" in gate.message and "38,973 ft are usual" in gate.message


def test_a_length_that_an_earlier_version_took_from_the_map_is_looked_up_again(tmp_path):
    run, by = river(tmp_path, 1.88, lag_hr=None, hydraulic_length_ft=1_570.0, watershed_slope_pct=9.0)
    assert "Look the dam up again" not in by["hydrology.flow_length"].message
    run.project.input_sources["hydrology.hydraulic_length_ft"] = "research: USGS NLDI upstream mainstem and basin (extension to the divide)"
    gate = next(c for c in stage_hydrology(run).checks if c.id == "hydrology.flow_length")
    assert gate.status is Status.SIGNOFF and "Look the dam up again: OpenEAP follows the water over the lidar's ground then. Or measure the longest way" in gate.message


def test_a_lag_that_somebody_gives_needs_no_length(tmp_path):
    assert "hydrology.flow_length" not in river(tmp_path, 9.51, lag_hr=3.0, hydraulic_length_ft=10.0, watershed_slope_pct=4.0)[1]


def test_a_small_curve_number_counts_as_50_in_the_lag_and_as_itself_in_the_runoff(tmp_path):
    sandy, by = river(tmp_path, 3.0, lag_hr=None, hydraulic_length_ft=20_000.0, watershed_slope_pct=4.0, curve_number=35)
    middle, other = river(tmp_path, 3.0, lag_hr=None, hydraulic_length_ft=20_000.0, watershed_slope_pct=4.0, curve_number=50)
    gate = by["hydrology.lag_curve_number"]
    assert gate.status is Status.INFO and gate.value == 50 and "35, lies outside the range of 50 to 95" in gate.message and "runoff with 35" in gate.message and "hydrology.lag_curve_number" not in other
    assert sandy.record.get("sdf.lag_hr") == middle.record.get("sdf.lag_hr") and sandy.record.get("sdf.peak_inflow_cfs") < 0.8 * middle.record.get("sdf.peak_inflow_cfs")
    why = lambda run: next(v.why for v in hms(run).vars if v.key == "hydrology.lag_hr")  # noqa: E731
    assert "from 50 to 95, so 50 counts in it." in why(sandy) and "counts in it" not in why(middle)
    assert "hydrology.lag_curve_number" not in river(tmp_path, 3.0, lag_hr=2.0, curve_number=35)[1]


def test_a_studys_peak_stays_whatever_the_length(tmp_path):
    says = river(tmp_path, 9.51, lag_hr=None, hydraulic_length_ft=3_071_570.0, watershed_slope_pct=4.0, sdf_peak_cfs=20_000.0)[1]["hydrology.flow_length"].message
    assert "at most" not in says and "The lag time follows from it" in says
