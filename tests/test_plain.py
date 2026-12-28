"""Files that are whole or not there at all (plain.py), and what happens to half a file of an older OpenEAP."""

import errno
import json
import os
from pathlib import Path

import numpy as np
import pytest

from openeap import plain
from openeap.data import nid
from openeap.hec import ras_scene
from openeap.hec.ground import Ground
from openeap.hec.hms_model import HecError
from openeap.research.evidence import EvidenceLog


def test_a_file_is_whole_or_as_it_was(tmp_path):
    f = tmp_path / "project.yaml"
    plain.write_text(f, "name: Río Grande\n")
    assert plain.read_text(f) == "name: Río Grande\n"

    def full(part):  # the disk is full after a few letters
        part.write_text("na")
        raise OSError(errno.ENOSPC, "No space left on device")

    with pytest.raises(OSError):
        plain.whole(f, full)
    assert plain.read_text(f) == "name: Río Grande\n" and os.listdir(tmp_path) == ["project.yaml"]
    with pytest.raises(FileNotFoundError):
        plain.write_text(tmp_path / "gone" / "project.yaml", "x")  # a folder that isn't there says so


def test_a_file_that_another_program_reads_is_written_all_the_same(tmp_path, monkeypatch):
    """On Windows a file can't be replaced while OneDrive or a virus scanner has it open."""
    f, tries, real = tmp_path / "a.json", [], os.replace
    f.write_text("old")
    monkeypatch.setattr(plain.time, "sleep", lambda s: None)

    def busy(a, b):
        tries.append(1)
        if len(tries) < 3:
            raise PermissionError(13, "in use")
        real(a, b)

    monkeypatch.setattr(plain.os, "replace", busy)
    plain.write_text(f, "new")
    assert f.read_text() == "new" and len(tries) == 3

    def never(a, b):
        raise PermissionError(13, "in use")

    monkeypatch.setattr(plain.os, "replace", never)
    plain.write_bytes(f, b"newer")
    assert f.read_text() == "newer" and os.listdir(tmp_path) == ["a.json"]


def test_a_file_that_another_program_holds_for_a_moment_is_taken_away_all_the_same(tmp_path, monkeypatch):
    f, tries, waited = tmp_path / "a.csv", [], []
    f.write_text("old")
    monkeypatch.setattr(plain.time, "sleep", waited.append)
    real = Path.unlink

    def busy(self, missing_ok=False):
        tries.append(1)
        if len(tries) < 4:
            raise PermissionError(13, "in use", str(self))
        real(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", busy)
    plain.take_away(f)
    plain.take_away(f)  # it is not there any more
    assert not f.exists() and len(tries) == 5 and sum(waited) < 2
    tries.clear()
    monkeypatch.setattr(plain.time, "sleep", lambda s: tries.clear())  # this one stays open
    with pytest.raises(PermissionError):
        plain.take_away(f)


def test_a_link_stays_a_link(tmp_path):
    real, link = tmp_path / "real.yaml", tmp_path / "link.yaml"
    real.write_text("a")
    try:
        link.symlink_to(real)
    except OSError:
        pytest.skip("no links here")
    plain.write_text(link, "b")
    assert link.is_symlink() and real.read_text() == "b"


def test_half_a_file_of_an_older_openeap_is_made_again(tmp_path, monkeypatch):
    half = tmp_path / "half.json"
    half.write_text('{"roads": [{"na')
    assert plain.read_kept(half, []) == [] and plain.read_kept(tmp_path / "none.json") is None
    # the national inventory's record of a dam
    (tmp_path / "nid_XX00001.json").write_text('{"nidId": "XX0')
    monkeypatch.setattr(nid.net, "get", lambda *a, **k: type("R", (), {"json": lambda self: {"nidId": "XX00001"}})())
    assert nid.fetch_inventory("XX00001", tmp_path) == {"nidId": "XX00001"} == json.loads((tmp_path / "nid_XX00001.json").read_text())
    # the research log: put aside, and the research starts again
    log = tmp_path / "evidence.json"
    log.write_text('{"facts": [')
    e = EvidenceLog.load(log)
    assert e.facts == [] and e.path == str(log) and (tmp_path / "evidence.json.damaged").exists() and not log.exists()


def test_half_a_terrain_is_downloaded_again(tmp_path, monkeypatch):
    gr = Ground(np.arange(600.0).reshape(20, 30).astype("float32"), 1000.0, 2000.0, 10.0, 2263)
    f = gr.save(tmp_path / "lidar.tif")
    back = Ground.load(f)
    assert np.array_equal(back.z, gr.z) and (back.x0, back.y1, back.step, back.epsg) == (1000.0, 2000.0, 10.0, 2263) and os.listdir(tmp_path) == ["lidar.tif"]
    from shapely.geometry import box

    run = type("Run", (), {"offline": True})()
    monkeypatch.setattr(ras_scene, "folder", lambda r: tmp_path)
    area, v = box(1000.0, 1800.0, 1300.0, 2000.0), {"terrain_ft": 10.0, "terrain_file": "none"}
    with pytest.raises(HecError):
        ras_scene._ground(run, area, 2263, v, ras_scene.NO_FETCH, print)
    monkeypatch.setattr(ras_scene.G, "fetch", lambda *a, **k: gr)
    assert ras_scene._ground(run, area, 2263, v, object(), print) is gr
    (kept,) = (tmp_path / "ground").glob("lidar_*.tif")
    kept.write_bytes(kept.read_bytes()[:200])
    assert ras_scene._ground(run, area, 2263, v, object(), print) is gr and kept.stat().st_size > 1000


def test_a_rounded_number_is_written_in_full():
    """The draft EAP of a dam in Maine gave its lake "2.11e+03 acres"."""
    assert [plain.figures(v) for v in (8.0, 8.254, 37.41, 0.0123, 999.6, 2112.0, 12345.6, 1234567)] == ["8", "8.25", "37.4", "0.0123", "1,000", "2,110", "12,300", "1,230,000"]
    assert [plain.figures(v, 4) for v in (37.41, 2112.0, 12345.6)] == ["37.41", "2,112", "12,350"]


def test_a_decimal_comma_is_not_read_as_a_thousands_separator():
    """0,5 hours typed for the breach's time became 5."""
    from openeap.guide.files import parse_stage_storage
    from openeap.hec.settings import Var, coerce

    for typed, is_ in (("1,250", 1250), ("1,250.5", 1250.5), (" 12,345,678 ", 12345678), ("0.5", 0.5), (".5", 0.5), ("1e3", 1000), (-77.1, -77.1), ("\u221277.1", -77.1), ("+3", 3)):
        assert plain.number(typed) == is_
    for typed in ("0,5", "1,25", "12,5000", "1.234,5", "five", "", None, "nan", "inf", "5 ft"):
        with pytest.raises(ValueError, match="is not a number"):
            plain.number(typed)
    with pytest.raises(ValueError, match="write 0.5 with a point"):
        coerce(Var("t", "ras", "Breach", "Time", 0.4, "", low=0, high=12), "0,5")
    rows = [{"Elevation (ft)": e, "Storage (acre-ft)": s} for e, s in (("100", "0"), ("105,5", "12"), ("110", "1,250"), ("120", "2,500"), ("Source: survey of 2019", ""))]
    said = parse_stage_storage(rows)
    assert said.problems == ["A number in the table can't be read: '105,5'. Write numbers with a decimal point (0.5 or 1,250.5)."]
    rows[1]["Elevation (ft)"] = "105.5"
    assert not parse_stage_storage(rows).problems and parse_stage_storage(rows).value[2] == [110.0, 1250.0]
