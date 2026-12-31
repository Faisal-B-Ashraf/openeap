"""Floods that HEC-RAS has finished are taken and not computed again, and only where nothing in the model has changed. fake_ras.py stands in for HEC-RAS."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from openeap import computer, progress
from openeap.hec import fema_model, hms_model, kept_runs, programs, ras1d_run, ras_cover, ras_files, ras_model, ras_run, road_tables, session
from test_hec_models import PROG, dam, fake  # noqa: F401 - the fixtures
from test_research import researched  # noqa: F401 - the fixture


class CutOff(BaseException):
    """The computer goes down: nothing in OpenEAP catches it."""


@pytest.fixture
def ras(dam, fake, monkeypatch):  # noqa: F811
    """ras.run(changes of the list): the whole HEC-RAS part once. Returns the floods that HEC-RAS computed in it, as (number, minutes). ras.stop: at which of them the computer goes down."""
    hec, x = ras_run.compute, SimpleNamespace(stop=0, said=[], computed=[], dam=dam)

    def compute(prog, prj, i, limit, say):
        plan = prj.with_suffix(f".p{i:02d}").read_text()
        a, b = (datetime.strptime(d, "%d%b%Y,%H%M") for d in re.search(r"Simulation Date=(\w+,\d+),(\w+,\d+)", plan).groups())
        x.computed.append((i, (b - a).total_seconds() / 60))
        for f in ras_run.made(prj, i):  # as the real one does
            f.unlink(missing_ok=True)
        if len(x.computed) == x.stop:
            raise CutOff
        out = hec(prog, prj, i, limit, say)
        prj.with_suffix(f".p{i:02d}.computeMsgs.txt").write_text(plan)
        return out

    def go(**changes):
        if changes:
            session.edit(dam.path, dam.hms_run(dam()), "ras", changes)
        x.computed, x.said = [], []
        x.summary = json.dumps(ras_model.run_model(dam.hms_run(dam()), x.said.append, PROG, http=object())["summary"], sort_keys=True)
        prj = next(x.model(m) for m in ("1d", "2d") if x.model(m).exists()) / "openeap.prj"
        for i in (1, 2, 3):  # whatever stands beside a plan was computed from this very plan
            assert prj.with_suffix(f".p{i:02d}.computeMsgs.txt").read_text() == prj.with_suffix(f".p{i:02d}").read_text()
        return x.computed

    monkeypatch.setattr(ras_run, "compute", compute)
    x.run, x.model = go, lambda method: ras_model.model_folder(dam(), method)
    return x


@pytest.mark.parametrize("method", ["1d", "2d"])
def test_a_run_that_was_cut_off_goes_on_from_the_floods_that_are_finished(ras, method):
    """Windows restarts for its updates when nobody looks, and a flood in 2D can take an hour."""
    first = ras.run(method=method)
    summary = ras.summary
    shutil.rmtree(ras.model(method))
    ras.stop = len(first)
    with pytest.raises(CutOff):
        ras.run()
    ras.stop = 0
    short = [x for x in first if x[1] < 10]  # HEC-RAS works out Manning's n of the cell faces in these, and they come again every time
    assert len(short) == {"1d": 0, "2d": 2}[method] and len(first) - len(short) >= 4
    assert ras.run() == [*short, first[-1]] and ras.summary == summary
    assert sum("nothing in its model has changed since" in x for x in ras.said) == len(first) - len(short) - 1
    assert ras.run() == short and ras.summary == summary


def of_version(version):
    """kept_runs.mark as OpenEAP had it up to 0.14.1, for that version."""
    def mark(prog, prj, number):
        h = hashlib.sha256(f"OpenEAP {version}, HEC-RAS {prog.version}, plan {number}".encode())
        for x in kept_runs._given(prj, number):
            h.update(len(x).to_bytes(8, "little"))
            h.update(x)
        return [h.hexdigest()[:24]]
    return mark


@pytest.mark.parametrize("method", ["1d", "2d"])
def test_an_update_takes_the_finished_floods_whose_model_comes_out_as_it_was(ras, monkeypatch, method):
    """The news of 0.14.1 said so, and it computed all of them again: its marks held its own number."""
    with monkeypatch.context() as older:
        older.setattr(kept_runs, "_marks", of_version("0.14.1"))
        first = ras.run(method=method)
        short, summary = ras.run(), ras.summary  # what comes again at every run (HEC-RAS's Manning's n of the cell faces)
    assert len(first) > len(short) + 2 and ras.run() == short and ras.summary == summary
    assert ras.run() == short  # and from now on under the new marks
    if method == "1d":
        assert ras.run(sunny_day_side_slope=1.0) == [x for x in first if x[0] == 3]
        ras_model.forget_floods(ras.dam())
        with monkeypatch.context() as unknown:
            unknown.setattr(kept_runs, "_marks", of_version("0.11.0"))
            ras.run(sunny_day_side_slope=None)
        assert ras.run() == first


def test_a_change_to_one_flood_computes_that_flood_only(ras):
    first = ras.run(method="1d")
    sunny = [x for x in first if x[0] == 3]
    assert len(first) > len(sunny) == 1
    assert ras.run(sunny_day_side_slope=1.0) == sunny
    assert ras.run(sunny_day_side_slope=None) == []  # back again, and the first results are still there
    assert ras.run(sunny_day_side_slope=1.0) == []
    assert ras.run(channel_n=0.06) == first  # this one changes them all
    ras_model.forget_floods(ras.dam())
    assert ras.run() == first


def test_when_the_floods_were_last_found_to_belong_to_their_model_is_kept(ras, monkeypatch):
    """HEC-RAS writes the time of saving into the geometry's file anew at every start of OpenEAP. The check for old results holds it against this time, not against that of the results."""
    ras.run(method="1d")
    hdf, now = ras.model("1d") / "openeap.p01.hdf", time.time()
    assert abs(kept_runs.looked_at(hdf).timestamp() - now) < 600
    monkeypatch.setattr(kept_runs.time, "time", lambda: now + 86400.0)
    assert ras.run() == [] and kept_runs.looked_at(hdf).timestamp() == pytest.approx(now + 86400.0, abs=1.0)
    os.utime(hdf, ns=(hdf.stat().st_atime_ns, hdf.stat().st_mtime_ns + 10**9))
    assert kept_runs.looked_at(hdf) is None  # somebody else's results


def test_a_roads_new_table_in_a_later_flood_makes_the_earlier_ones_no_older_than_the_model(ras, monkeypatch):
    """At a dam in New Hampshire HEC-RAS's table for a road got other points for the design flood. OpenEAP wrote the geometry again for it, and then asked whether the sunny-day breach of a minute
    before was older than the model."""
    road = SimpleNamespace(way=SimpleNamespace(road=SimpleNamespace(name="Dogford Rd")), rs="5", most=1000.0, high=110.0, given=())
    found = iter([[], [(road, [road_tables.Step(400.0, 2600.0, 100.0, 0.6)], 0.6)]])  # the sunny-day breach comes first
    prj = ras.model("1d") / "openeap.prj"
    geometry, here = prj.with_suffix(".g01"), prj.parent / kept_runs.FOLDER / kept_runs.HERE

    def resize(sc, k, q):  # the geometry was written ten minutes ago, and the floods since then ended one minute ago
        k.most = q
        os.utime(geometry, (time.time() - 600.0,) * 2)
        here.write_text(json.dumps({k: [*v[:3], v[3] - (60.0 if k == "p03" else 0.0)] for k, v in json.loads(here.read_text()).items()}))

    monkeypatch.setattr(ras1d_run.road_tables, "wrong", lambda *_: next(found, []))
    monkeypatch.setattr(ras1d_run.road_tables, "resize", resize)
    first = [i for i, _ in ras.run(method="1d")]
    assert any("Running it again with other points in that table" in x for x in ras.said) and first.count(3) == 1
    assert all(kept_runs.looked_at(prj.with_suffix(f".p0{i}.hdf")).timestamp() > geometry.stat().st_mtime - 1.0 for i in (1, 2, 3))


def test_a_wrong_table_of_a_studys_bridge_is_made_again_in_its_own_way(ras, monkeypatch):
    theirs = SimpleNamespace(alone=False, over=False, past=None, drowned=False, flat=False)
    bridge = SimpleNamespace(name="FEMA's bridge 2.73 miles below the dam", rs="5", more=lambda *_: "with the energy equation alone for low flow under that bridge",
                             up=SimpleNamespace(theirs=theirs, table=(960.0, 4e5)), beside=(theirs, None))
    found = iter([[], [(bridge, [road_tables.Step(25951.0, 42272.0, 950.0, 7.2)], 1.8)]])
    monkeypatch.setattr(ras1d_run.road_tables, "wrong", lambda *_: next(found, []))
    ras.run(method="1d")
    (said,) = [x for x in ras.said if "FEMA's bridge" in x]
    assert "from 25,951 to 42,272 cfs, about 7.2 ft too high. Running it again with the energy equation alone for low flow under that bridge" in said


def test_a_flood_from_before_the_geometry_was_written_is_not_taken_for_one_of_it(tmp_path):
    prj, since = tmp_path / "a.prj", time.time() - 100.0
    here = tmp_path / kept_runs.FOLDER / kept_runs.HERE
    here.parent.mkdir()
    for i in (1, 2, 3):
        prj.with_suffix(f".p0{i}.hdf").write_bytes(b"x" * i)
    said = {f"p0{i}": [f"mark {i}", *kept_runs._file(prj.with_suffix(f".p0{i}.hdf")), since + d] for i, d in ((1, 50.0), (2, -50.0), (3, 50.0))}
    here.write_text(json.dumps({**said, "p03": ["mark 3", 1, 2, since + 50.0]}))  # and another program has written the third
    kept_runs.still(prj, since)
    now = json.loads(here.read_text())
    assert now["p01"][:3] == said["p01"][:3] and now["p01"][3] > since + 90.0 and now["p02"] == said["p02"] and now["p03"] == ["mark 3", 1, 2, since + 50.0]


def test_results_that_somebody_computed_in_hec_ras_itself_are_not_taken_for_openeaps(ras):
    first = ras.run(method="1d")
    hdf = ras.model("1d") / "openeap.p01.hdf"
    os.utime(hdf, ns=(hdf.stat().st_atime_ns, hdf.stat().st_mtime_ns + 10**9))
    assert ras.run() == [x for x in first if x[0] == 1]


def test_a_flood_whose_results_can_not_be_read_is_computed_again_and_not_kept(ras, monkeypatch):
    first = ras.run(method="1d")
    hdf = ras.model("1d") / "openeap.p02.hdf"
    s = hdf.stat()
    hdf.write_bytes(bytes(s.st_size))  # a disk that failed: the file has its size and its time, and nothing in it
    os.utime(hdf, ns=(s.st_atime_ns, s.st_mtime_ns))
    assert first[-1][0] == 2 and ras.run() == first[-1:]  # the first look, computed under the same number, is still there
    assert ras.run() == []
    real = ras1d_run.read
    monkeypatch.setattr(ras1d_run, "read", lambda f, sid, *a: (_ for _ in ()).throw(hms_model.HecError("The dam did not fail.")) if sid == "sunny_day" else real(f, sid, *a))
    for _ in range(2):  # the same mistake tomorrow, unless something is mended
        with pytest.raises(hms_model.HecError, match="did not fail"):
            ras.run(sunny_day_side_slope=1.0)
        assert ras.computed == [x for x in first if x[0] == 3]


@pytest.fixture
def model(tmp_path):
    """The files that HEC-RAS reads for a small 2D plan, and some that it does not read."""
    m = tmp_path / "model"
    (m / "Terrain").mkdir(parents=True)
    for name, text in {"prj": "Proj Title=T\nCurrent Plan=p01\nDefault Exp/Contr=0.3,0.1\nEnglish Units\n", "p01": "Plan Title=T\nGeom File=g01\nFlow File=u01\n", "u01": "Flow Title=T\nFlow Hydrograph= 2 \n     1.0     2.0\n",
                       "g01": f"Geom Title=T\nNode Last Edited Time=Dec/25/2026 07:00:00\nStorage Area 2D PointsPerimeterTime=25Dec2026 07:00:00\nStorage Area Mannings=0.06\n{ras_files.BY_COVER}\n",
                       "p02": "Plan Title=U\nGeom File=g01\nFlow File=u02\n", "u02": "Flow Title=U\n", "rasmap": "<RASMapper/>"}.items():
        (m / f"openeap.{name}").write_text(text)
    (m / "Terrain" / "ground_ft.tif").write_bytes(b"ground")
    (m / "Terrain" / "Projection.prj").write_text("PROJCS")
    layer(m, 0.10)
    return m


def layer(m, n):
    ras_cover.write_layer(m / ras_cover.FOLDER, np.full((4, 5), 41, "uint8"), 0.0, 40.0, 10.0, 2248, [(0, "NoData", 0.08), (41, "Deciduous forest", n)])


def test_all_that_hec_ras_reads_for_a_flood_counts_and_nothing_else(model, monkeypatch):
    mark = lambda prog=PROG: kept_runs.mark(prog, model / "openeap.prj", 1)  # noqa: E731

    def after(name, old, new):
        """The mark with another text in one file, which then gets its own text back."""
        f = model / name
        was = f.read_text()
        assert old in was
        f.write_text(was.replace(old, new))
        try:
            return mark()
        finally:
            f.write_text(was)

    first = mark()
    for name, old, new in (("openeap.g01", "Edited Time=Dec/25/2026 07:00", "Edited Time=Dec/26/2026 09:30"), ("openeap.g01", "PerimeterTime=25Dec2026 07", "PerimeterTime=26Dec2026 09"),
                           ("openeap.prj", "Current Plan=p01", "Current Plan=p02"), ("openeap.u02", "Title=U", "Title=V"), ("openeap.p02", "Title=U", "Title=V"), ("openeap.rasmap", "RASMapper", "Other")):
        assert after(name, old, new) == first, (name, new)
    for name, old, new in (("openeap.g01", "Mannings=0.06", "Mannings=0.07"), ("openeap.p01", "Title=T", "Title=V"), ("openeap.u01", "2.0", "2.1"), ("openeap.prj", "English", "SI Metric"),
                           ("openeap.prj", "0.3,0.1", "0.5,0.3"), ("Terrain/ground_ft.tif", "ground", "Ground"), ("Terrain/Projection.prj", "PROJCS", "PROJCRS")):
        assert after(name, old, new) != first, (name, new)
    assert mark(replace(PROG, version="6.6")) != first == mark()
    layer(model, 0.10)
    assert mark() == first  # the layer gets a number of its own whenever it is written
    layer(model, 0.12)
    assert mark() != first
    look = after("openeap.g01", ras_files.BY_COVER, "")  # a first look takes one value for the whole valley, and finds the layer of the last run beside it
    layer(model, 0.10)
    assert after("openeap.g01", ras_files.BY_COVER, "") == look
    monkeypatch.setattr(kept_runs, "WAY", kept_runs.WAY + 1)
    assert mark() != first


def test_the_oldest_floods_go_where_they_take_too_much_room(tmp_path, monkeypatch):
    def folder(*sizes):
        d = tmp_path / kept_runs.FOLDER
        shutil.rmtree(d, ignore_errors=True)
        for i, n in enumerate(sizes):
            (d / str(i)).mkdir(parents=True)
            (d / str(i) / "openeap.p01.hdf").write_bytes(bytes(n))
            os.utime(d / str(i), (1000 + i, 1000 + i))
        (d / kept_runs.HERE).write_text("{}")
        kept_runs._tidy(d)
        assert (d / kept_runs.HERE).exists()
        return "".join(sorted(x.name for x in d.iterdir() if x.is_dir()))

    monkeypatch.setattr(shutil, "disk_usage", lambda d: SimpleNamespace(free=100 * kept_runs.GB))
    monkeypatch.setattr(kept_runs, "KEEP", 3)
    assert folder(10, 10, 10, 10) == "123"
    monkeypatch.setattr(kept_runs, "MOST_GB", 25 / kept_runs.GB)
    assert folder(10, 10, 10) == "12" and folder(30) == ""
    monkeypatch.setattr(kept_runs, "ROOM_GB", 3.0)
    assert folder(10) == "0"
    monkeypatch.setattr(shutil, "disk_usage", lambda d: SimpleNamespace(free=kept_runs.GB))
    assert folder(10) == ""


def test_a_flood_that_is_there_already_says_nothing_about_the_pace_of_the_computer(tmp_path, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(progress, "paces", lambda: {})
    p = progress.Progress([progress.Step("a", "Flood A", 600.0, "ras"), progress.Step("b", "Flood B", 600.0, "ras")], lambda s: None, tmp_path / "progress.json")
    p.now = lambda: now[0]
    p.start("a")
    p.there()
    now[0] += 2.0
    p.start("b")
    assert p.pace.get("ras", 1.0) == 1.0


# ------------------------------------------------------------------ the page says what happened, and the computer stays awake


@pytest.mark.parametrize("again", [True, False])
def test_a_run_that_is_gone_is_explained(tmp_path, monkeypatch, again):
    j = session._job(tmp_path)
    j.mkdir(parents=True)
    then = time.time() - 3600
    (j / "job.json").write_text(json.dumps({"what": "ras", "pid": 2**22 - 7, "started": then}))
    (j / "log.txt").write_text("Running HEC-RAS 6.6, 3 of 3: design flood breach (21 hours of flood)\n")
    os.utime(j / "log.txt", (then + 60, then + 60))
    monkeypatch.setattr(session, "started", lambda: then + (300 if again else -9000))
    s = session.state(tmp_path)
    assert not s["running"] and s["ok"] is False
    assert s["error"].startswith(f"It was cut off {progress.when(then + 60)}, {'because the computer was started again' if again else 'without a word'}")
    assert "It said last: Running HEC-RAS 6.6, 3 of 3" in s["error"] and "run it again and it goes on from there" in s["error"]


def test_the_page_knows_its_run_by_its_number_and_the_time_it_began(tmp_path):
    """After a restart of the computer another program can have the number of the old run: the page itself, for example."""
    j = session._job(tmp_path)
    j.mkdir(parents=True)
    began = time.time()
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        assert abs(computer.born(p.pid) - began) < 5 and computer.born(2**22 - 7) == 0.0
        for started, runs in ((began, True), (began - 7200, False)):
            (j / "job.json").write_text(json.dumps({"what": "ras", "pid": p.pid, "started": started}))
            assert session.state(tmp_path)["running"] is runs
        session.stop(tmp_path)  # and it does not stop a program that is not its own
        assert p.poll() is None
    finally:
        p.kill()
        p.wait()
    assert computer.born(p.pid) == 0.0


def test_windows_is_asked_to_stay_awake_and_gets_its_own_way_back(monkeypatch):
    asked = []

    @computer.awake()
    def work(x):
        assert asked[-1] == 0x80000001
        return 1 / x

    assert work.__name__ == "work" and computer.started() > 1e9
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(computer, "_windows", lambda: SimpleNamespace(SetThreadExecutionState=lambda x: asked.append(x) or 0x80000000))
    assert work(4) == 0.25 and asked == [0x80000001, 0x80000000]
    with pytest.raises(ZeroDivisionError):
        work(0)
    assert asked == [0x80000001, 0x80000000] * 2


def test_a_program_started_here_ends_with_openeap(monkeypatch):
    """OpenEAP's window was closed in the middle of a flood. HEC-RAS went on without it and held the model's files, so the next start stopped."""
    did = []
    windows = SimpleNamespace(CreateJobObjectW=lambda safety, name: did.append("job") or 77, SetInformationJobObject=lambda job, kind, x, size: did.append((job, kind, x[2], size)) or 1,
                              AssignProcessToJobObject=lambda job, handle: did.append((job, handle)) or 1)
    monkeypatch.setattr(computer, "_job", [])
    monkeypatch.setattr(sys, "platform", "linux")
    computer.ends_with_us(SimpleNamespace(_handle=5))
    assert did == []  # nothing to do on Linux
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(computer, "_windows", lambda: windows)
    for handle in (5, 6):
        computer.ends_with_us(SimpleNamespace(_handle=handle))
    assert did == ["job", (77, 9, 0x2000, 144), (77, 5), (77, 6)]  # one job for all of them, which Windows closes with OpenEAP


def test_a_program_that_takes_too_long_is_stopped():
    assert computer.run([sys.executable, "-c", "print('done')"], 60).stdout == "done\n"
    began = time.time()
    with pytest.raises(subprocess.TimeoutExpired):
        computer.run([sys.executable, "-c", "import time; time.sleep(60)"], 0.5)
    assert time.time() - began < 20


def test_one_openeap_at_a_time_computes_a_project(dam, fake, monkeypatch):  # noqa: F811
    """Two windows on one project: the second wrote the model's files anew while HEC-RAS was reading them."""
    run = dam.hms_run(dam())
    note, written = run.outdir / "hec" / session.AT_WORK, []
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(100)"])
    monkeypatch.setattr(programs, "find_ras", lambda: PROG)
    monkeypatch.setattr(session, "prepare", lambda r: written.append(r) or "")
    try:
        note.write_text(json.dumps({"pid": other.pid, "born": computer.born(other.pid), "began": time.time()}))
        for start in (lambda: session.run_programs(dam.path, "ras", lambda s: None, offline=True), lambda: session.timed(run, "ras", print).__enter__()):
            with pytest.raises(hms_model.HecError, match="in another window already. It began at .*M. Wait until it is done or stop it there, then run this again"):
                start()
        assert not written and json.loads(note.read_text())["pid"] == other.pid
    finally:
        other.kill()
        other.wait()
    with session.timed(run, "ras", print):  # the other one is gone
        assert json.loads(note.read_text())["pid"] == os.getpid()
        session._alone(run.outdir)
    assert not note.exists()


def test_what_takes_long_keeps_the_computer_awake():
    from openeap.eap import mapset
    from openeap.expert import others
    from openeap.guide import assistant
    from openeap.hec import input_tests
    from openeap.pipeline import run_stages
    from openeap.research import collect

    for f in (session.run_programs, session.measure_roads, session.check_fema, session.find_fema, session.take_fema, input_tests.check, ras_model.run_model, run_stages, collect.collect, assistant.pull, others._hms, mapset.build_maps):
        assert hasattr(f, "__wrapped__"), f


def test_a_disk_without_room_is_told_before_the_run_and_after_one_that_broke_off(dam, fake, monkeypatch):  # noqa: F811
    """The disk filled up during the second flood at two dams. A program that breaks off so leaves words that lead elsewhere, and OpenEAP would have tried it again with shorter steps."""
    run, free, did = dam.hms_run(dam()), [9000.0], []

    def breaks(r, say, prog):
        did.append(prog.version)
        raise hms_model.HecError("HEC-RAS did not finish the plan: Unsteady Went Unstable")

    monkeypatch.setattr(kept_runs, "ROOM_GB", 3.0)
    monkeypatch.setattr(session, "room", lambda *places: (free[0], Path("Dams")))
    monkeypatch.setattr(ras_model, "run_model", breaks)
    monkeypatch.setattr(programs, "find_ras", lambda: PROG)
    monkeypatch.setattr(fema_model, "first", lambda r, prog, say: None)
    assert session.ahead(run, "ras")["room"] == ""
    free[0] = 1234.0
    said = session.ahead(run, "ras")["room"]
    assert said.startswith("Only 1.2 GB are free on the disk with Dams. ") and said.endswith("begins at the first one again.") and said in session.ahead_text(run, "ras")
    free[0] = 300.0
    with pytest.raises(hms_model.HecError, match="^Only 300 MB are free on the disk with Dams.* and run again.$"):
        session.run_programs(dam.path, "ras", lambda s: None, offline=True)
    assert did == []
    free[0] = 1234.0
    monkeypatch.setattr(session, "full", lambda *places: "The disk with Dams is full: 12 MB of it are free.")
    with pytest.raises(hms_model.HecError) as e:
        session.run_programs(dam.path, "ras", lambda s: None, offline=True)
    assert str(e.value).startswith("The disk with Dams is full: 12 MB of it are free. That is most likely why HEC-RAS did not finish.") and str(e.value).endswith("Went Unstable") and len(did) == 1
