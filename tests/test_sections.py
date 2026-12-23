"""Cross sections with arrival times on the map sheets and in the EAP, from a results folder."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Polygon

from openeap.eap import build, mapset
from openeap.eap import sections as XS
from openeap.pipeline import Run, stage_breach, stage_hydraulics, stage_hydrology, stage_intake
from openeap.project import Project

EX = Path(__file__).resolve().parents[1] / "examples" / "lake_needwood"


@pytest.fixture(scope="module")
def needwood(tmp_path_factory):
    dst = tmp_path_factory.mktemp("xs") / "lake"
    shutil.copytree(EX, dst, ignore=shutil.ignore_patterns("sample_output", "out"))
    run = Run(Project.load(dst / "project.yaml"), dst / "out", offline=True)
    for stage in (stage_intake, stage_hydrology, stage_breach, stage_hydraulics):
        stage(run)
    return run


def test_every_sheet_with_a_section_shows_times_and_depths_and_maps_can_be_made_twice(needwood, monkeypatch):
    drawn, draw = [], XS.draw
    monkeypatch.setattr(XS, "draw", lambda ax, sheet, *a: drawn.append((sheet.number, draw(ax, sheet, *a))) or drawn[-1][1])
    for _ in range(2):  # the second time over the files of the first
        ms = mapset.build_maps(needwood)
    assert not [p for p in ms["problems"] if "failed" in p] and ms["set"]["pdf"].exists() and ms["gis"]
    sheets = {s.number for s in ms["sheets"] if s.kind == "detail"}
    assert {n for n, _ in drawn} == sheets and all(rm for _, rm in drawn)
    assert "cross_sections" in ms["layers"] and '"cross_sections"' in ms["web"].read_text() and "Cross sections" in ms["qgis"].read_text()
    blocks = build._section_blocks(ms)
    head, body = next(b[1:] for b in blocks if b[0] == "table")
    assert head[:2] == ["River mile", "Arrival (h:mm)"] and "Rise (ft)" in head and len(body) >= 3


def test_the_label_and_the_datum(needwood):
    secs = XS.collect(needwood.cache["ras"], ["sdf", "sunny_day"], 10.0)
    x = next(s for s in secs if s["river_mile"] == 4.0)
    raw = {sid: next(r for r in rows if r["river_mile"] == 4.0) for sid, rows in needwood.cache["ras"].scenarios.items()}
    assert x["datum"] == "NAVD88" and x["cases"]["sdf"]["peak_wse_ft"] == pytest.approx(raw["sdf"]["peak_wse_ft"] + 10, abs=0.06)
    assert x["cases"]["sdf"]["rise_ft"] == pytest.approx(raw["sdf"]["peak_wse_ft"] - raw["sdf_no_breach"]["peak_wse_ft"], abs=0.06)
    lines = XS.text(XS.rows(x, {"sdf": "SDF", "sunny_day": "Sunny-day"})).split("\n")
    assert lines[0].split() == ["RIVER", "MILE", "4", "SDF", "Sunny-day"] and len({len(v) for v in lines}) == 1
    assert next(v for v in lines if v.startswith("Above dam intact")).split()[-1] == "-"
    assert XS.collect(needwood.cache["ras"], ["sdf"], None)[0]["datum"] == "project datum"
    assert not any(v.startswith("Hours 1 ft up") for v in lines)  # these results do not say how long the water stays
    x["cases"]["sdf"]["duration_hr"] = 7.25
    row = next(v for v in XS.text(XS.rows(x, {"sdf": "SDF", "sunny_day": "Sunny-day"})).split("\n") if v.startswith("Hours 1 ft up"))
    assert row.split()[-2:] == ["7.2", "-"]


def test_the_eap_says_whose_results_and_what_kind_of_model(needwood):
    from types import SimpleNamespace as NS

    assert build._whose_results(needwood.cache["ras"]) == "the engineer-supplied HEC-RAS results" and build._how_drawn(needwood.cache["ras"]) == ""
    one, two = (NS(meta={"run_by": "OpenEAP", "method": m}) for m in ("1d", "2d"))
    assert "OpenEAP's own" in build._whose_results(one)
    assert "one-dimensional" in build._how_drawn(one) and "two-dimensional" in build._how_drawn(two)


def test_a_section_crosses_the_flood_at_the_river_and_not_a_pond_beside_it():
    river = np.array([[0.0, 0.0], [0.0, -10000.0]])
    flood = Polygon([(-300, 0), (300, 0), (300, -10000), (-300, -10000)]).union(Polygon([(900, -4000), (1500, -4000), (1500, -6000), (900, -6000)]))
    seg = XS.across(5000.0, river, np.array([0.0, 10000.0]), flood)
    assert sorted(seg[:, 0]) == pytest.approx([-300, 300]) and seg[:, 1] == pytest.approx([-5000, -5000])


def test_a_section_goes_on_over_a_road_bank_in_the_flood():
    river = np.array([[0.0, 0.0], [0.0, -10000.0]])
    flood = Polygon([(-300, 0), (900, 0), (900, -10000), (-300, -10000)]).difference(Polygon([(200, -20000), (260, -20000), (260, 20000), (200, 20000)]))
    seg = XS.across(5000.0, river, np.array([0.0, 10000.0]), flood)
    assert sorted(seg[:, 0]) == pytest.approx([-300, 900])


def test_the_base_flow_counts_in_the_volume_check(needwood):
    R = needwood.cache["ras"]
    rep = needwood.reports["hydraulics"]
    before = next(c for c in rep.checks if c.id == "hydraulics.sunny_day.volume")
    d = Path(needwood.project.root) / "ras_results"
    text = (d / "model.yaml").read_text()
    (d / "model.yaml").write_text(text + "\nsummary: {sunny_day: {inflow_acft: 50}}\n")
    try:
        after = next(c for c in stage_hydraulics(needwood).checks if c.id == "hydraulics.sunny_day.volume")
    finally:
        (d / "model.yaml").write_text(text)
        needwood.cache["ras"] = R
    assert after.value < before.value


def test_the_gate_report_prints_to_a_windows_file():
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    r = subprocess.run([sys.executable, "-c", "from openeap.cli import ICON, click; click.echo(ICON['SIGNOFF'] + ' SIGNOFF')"], env=env, capture_output=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split()[-1] == b"SIGNOFF"


def test_sections_and_outlined_properties_share_a_sheet(needwood, monkeypatch):
    """The full map set of a finished project: results at the river miles and impacted homes on the same pages."""
    from shapely.geometry import mapping, shape

    from openeap.eap.impacts import Impacts

    def homes(run, floods, line, *a):
        rows = []
        for no, (x, y) in enumerate(line[:: max(len(line) // 40, 1)], 1):
            g = shape(floods["sdf"]).representative_point() if no == 1 else None
            x, y = (g.x, g.y) if g is not None else (x, y)
            rows.append({"no": no, "status": "impacted", "address": f"{no} Mill Rd", "city": "", "road": "Mill Rd", "parcels": [], "buildings": 1, "impacted": 1,
                         "cut_off": 0, "surrounded": 0, "cases": ["sdf"], "why": [], "people": 3, "use": ["Residential"], "river_mile": 0.1 * no,
                         "longitude": x, "latitude": y, "geometry": mapping(Polygon([(x, y), (x + 3e-4, y), (x + 3e-4, y + 3e-4), (x, y + 3e-4)]))})
        return Impacts(properties=rows, structures=[{"property": r["no"], "status": "impacted", "cases": ["sdf"], "surrounded": False, "why": "", "id": r["no"], "occ": "Residential",
                                                     "pop": 3, "longitude": r["longitude"], "latitude": r["latitude"], "river_mile": r["river_mile"], "geometry": r["geometry"]}
                                                    for r in rows], cases=["sdf"], has_roads=True)

    monkeypatch.setattr(mapset, "impacts_for", homes)
    ms = mapset.build_maps(needwood)
    assert not [p for p in ms["problems"] if "failed" in p] and ms["set"]["pdf"].exists() and "properties" in ms["layers"]


def test_the_end_of_the_model_is_marked_and_checked(needwood, monkeypatch):
    from types import SimpleNamespace as NS

    from openeap.eap import sheets as SH
    from openeap.gates import GateReport, Status
    from openeap.pipeline import _model_end

    drawn, tag = [], SH._match_line
    monkeypatch.setattr(SH, "_match_line", lambda ax, sheet, tags, *a: drawn.append((sheet.number, tags[0])) or tag(ax, sheet, tags, *a))
    ms = mapset.build_maps(needwood)
    end = next(float(n.split("river mile ")[1].split(" because")[0]) for n in ms["notes"] if "limits end" in n)
    assert 5.0 < end < 7.0
    marks = [(n, t) for n, t in drawn if "MODEL ENDS" in t]
    assert marks and all(f"RIVER MILE {end:.1f}" in t for _, t in marks) and marks[0][0] == max(s.number for s in ms["sheets"] if not s.access)

    def check(sdf, intact, sunny):
        rep = GateReport(stage="hydraulics")
        one = lambda wse, arr=None: [{"river_mile": 0.0, "peak_wse_ft": 50.0}, {"river_mile": 14.5, "peak_wse_ft": wse, "arrival_hr": arr}]  # noqa: E731
        _model_end(rep, NS(meta={"run_by": "OpenEAP"}, scenarios={"sdf": one(sdf, 3.0), "sdf_no_breach": one(intact), "sunny_day": one(5.0, sunny)}), 2.0, 15.0)
        return rep.checks[0]

    assert check(10.0, 9.0, None).status == Status.PASS
    far = check(14.1, 9.0, 4.0)
    assert far.status == Status.WARN and "5.1 ft" in far.message and "sunny-day" in far.message and "reach_mi" in far.message
