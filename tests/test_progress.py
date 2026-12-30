"""What is said before a long run, the bar while it goes on, and the times of the HEC steps."""

import io
import json
import os
import re
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from openeap import progress as PG
from openeap.cli import main
from openeap.hec import ras_model, session, timing
from test_hec_models import PROG, dam, fake  # noqa: F401 - the fixtures
from test_research import researched  # noqa: F401 - the fixture


class Clock:
    t = 1_700_000_000.0

    def __call__(self):
        return self.t


def three():
    return [PG.Step("a", "First", 60.0, "2d"), PG.Step("b", "Second", 120.0, "2d"), PG.Step("c", "Third", 20.0)]


def test_the_time_left_follows_the_pace_of_this_computer(own_home):
    c, seen = Clock(), []
    p = PG.Progress(three(), now=c, watch=lambda v: seen.append(v["percent"]))
    p.start("a")
    assert PG.look(p.data(), c.t)["left_s"] == pytest.approx(200)
    c.t += 30
    v = PG.look(p.data(), c.t)
    assert v["percent"] == pytest.approx(15) and v["left_s"] == pytest.approx(170) and (v["number"], v["of"], v["label"]) == (1, 3, "First")
    c.t += 90  # it takes 120 s and not 60: this computer is half as fast, so the second step will take longer too
    p.start("b")
    assert PG.look(p.data(), c.t)["left_s"] == pytest.approx(120 * (120 + 60) / (60 + 60) + 20)
    c.t += 400  # far over its time: something is always left, and the bar never goes back or reaches the end
    v = PG.look(p.data(), c.t)
    assert v["left_s"] > 20 and 80 < v["percent"] < 99
    p.start("c")
    c.t += 20
    p.end()
    assert PG.look(p.data(), c.t)["percent"] == 100 and seen == sorted(seen)
    assert json.loads((own_home / "pace.json").read_text()) == {"2d": pytest.approx(520 / 180, abs=0.01)}
    assert PG.Progress(three(), now=c).data()["steps"][0]["est"] == pytest.approx(60 * 520 / 180, rel=0.01)  # known the next time


def test_a_program_that_tells_how_far_it_is_is_believed():
    c = Clock()
    p = PG.Progress(three(), now=c)
    p.start("a")
    c.t += 60
    p.at(0.25)  # so the step takes 240 s, not 60
    left = PG.look(p.data(), c.t)["left_s"] - 140
    assert 30 < left < 180
    c.t += 160
    p.at(220 / 240)
    assert PG.look(p.data(), c.t)["left_s"] - 140 == pytest.approx(20, abs=17)


def test_a_step_can_run_again_be_skipped_or_change_size():
    c, said = Clock(), []
    p = PG.Progress(three(), said.append, now=c)
    p.start("b")
    assert [s.state for s in p.steps] == ["skipped", "now", "next"] and said[-1].startswith("[1/2] Second (about 2 minutes)")
    c.t += 120
    p.start("b", 60.0)
    assert len(said) == 1 and PG.look(p.data(), c.t)["left_s"] == pytest.approx(80)
    p.size("c", 300.0)
    assert PG.look(p.data(), c.t)["left_s"] == pytest.approx(360)
    p.start("nothing like that")
    p.end(ok=False)
    assert not PG.look(p.data(), c.t)["percent"] == 100 and PG.paces() == {}
    assert PG.of(print).start("x") is None and PG.of(p) is p


def test_when_the_work_goes_back_the_time_left_counts_the_runs_that_come_once_more(own_home):
    """A flood reached the edge of its mesh, and OpenEAP made the mesh wider and ran all floods again: "99% done, about 2 minutes left" stood there for a quarter of an hour."""
    c = Clock()
    p = PG.Progress([PG.Step("mesh", "The mesh", 100), PG.Step("a", "Run 1", 300), PG.Step("b", "Run 2", 300), PG.Step("maps", "Maps", 50)], now=c)
    for key, s in (("mesh", 100), ("a", 300), ("b", 300)):
        p.start(key)
        c.t += s
    v = PG.look(p.data(), c.t)
    assert v["percent"] > 85 and v["left_s"] < 90
    p.again("mesh")
    v = PG.look(p.data(), c.t)
    assert v["left_s"] == pytest.approx(750, abs=1) and v["percent"] == pytest.approx(700 / 1450 * 100, abs=1) and v["number"] == 1
    c.t += 100
    p.start("b")  # what the first run has shown still holds
    c.t += 300
    p.start("maps")
    v = PG.look(p.data(), c.t)
    assert v["left_s"] == pytest.approx(50, abs=1) and v["percent"] > 90
    p.again("nothing of the kind")
    assert PG.look(p.data(), c.t)["number"] == v["number"]


def test_hec_ras_tells_how_far_it_is(tmp_path):
    import h5py
    import numpy as np

    from openeap.hec import ras_run

    plan, hdf = tmp_path / "x.p02", tmp_path / "x.p02.tmp.hdf"
    plan.write_bytes(b"Plan Title=x\r\nSimulation Date=01JAN2000,1800,02JAN2000,0700\r\nHDF Flush=1\r\n")
    hours = ras_run.plan_hours(plan)
    assert hours == 13 and ras_run.how_far(hdf, hours) is None  # nothing there yet
    with h5py.File(hdf, "w") as f:
        f["Geometry"] = 1
    assert ras_run.how_far(hdf, hours) is None  # still working out its tables
    with h5py.File(hdf, "a") as f:
        f[ras_run.TIMES] = 5 + np.arange(0, 6.6, 0.1) / 24
    assert ras_run.how_far(hdf, hours) == pytest.approx(0.5)


@pytest.mark.parametrize("hours, done, stopped", [(5.9, None, ""), (5.9, 0.01, ""), (6.1, 0.4, ""), (23.0, 0.97, ""), (6.1, None, "in 366 minutes and was stopped."), (6.1, 0.0, "in 366 minutes and was stopped."),
                                                  (6.1, 0.2, "computed 20% of the flood, and at that pace all of it would take 30 hours."), (12.0, 0.45, "take 27 hours.")])
def test_a_slow_flood_that_moves_on_is_not_stopped(hours, done, stopped):
    from openeap.expert import messages
    from openeap.hec import ras_run

    says = ras_run.too_long(hours * 3600, 6 * 3600, done, hours * 3600)
    assert says.endswith(stopped) and bool(says) == bool(stopped)
    # its file is not read any more from 95% on. A flood that never comes to its end is stopped all the same
    assert not ras_run.too_long(10 * 3600, 6 * 3600, 0.96, 9.6 * 3600) and ras_run.too_long(13.1 * 3600, 6 * 3600, 0.96, 9.6 * 3600)
    if done == 0.2:
        found = messages.explain(f"{says} Larger cells or a longer computation interval make it faster.", "ras")[0]
        assert found.id == "ras_too_long" and found.says == "OpenEAP stopped HEC-RAS after 366 minutes. It was at 20% of the flood. At that pace all of it would take 30 hours."


def on_windows(monkeypatch, clock, p, stopped, **more):
    """HEC-RAS as OpenEAP starts and watches it on Windows: `p` is its process, and an hour passes at once."""
    from openeap.hec import ras_run

    quiet = SimpleNamespace(terms=lambda say: False, stopped=lambda: "", ever=False)
    for name, stand_in in (dict(sys=SimpleNamespace(platform="win32"), subprocess=SimpleNamespace(Popen=lambda *a, **k: p), time=SimpleNamespace(time=clock, sleep=lambda s: setattr(clock, "t", clock.t + s)), ends_with_us=lambda p: None,
                               _stop=stopped.append, _env=lambda root: {"PATH": ""}, _wmic=lambda folder: None, _numbers_read_right=lambda: None, _fits=lambda folder: None,
                               _line_ends=lambda prj: None, _to_fast_cores=lambda p, plan: None, _minimize=lambda pid: None, _Windows=lambda pid, notes: quiet) | more).items():
        monkeypatch.setattr(ras_run, name, stand_in)


@pytest.mark.parametrize("flush, share, ends, says", [
    (1, lambda h: h / 14, 14.0, ""), (0, lambda h: h / 14, 14.0, ""), (1, lambda h: None if int(h * 100) % 3 else h / 14, 14.0, ""),  # its file can't be read while HEC-RAS writes it
    (1, lambda h: h / 40, 40.0, "in 360 minutes and was stopped. It had computed 15% of the flood, and at that pace all of it would take 40 hours."), (0, lambda h: None, 9.0, "in 360 minutes and was stopped."),
    (1, lambda h: None, 9.0, "has stood still at the very start for 30 minutes"), (1, lambda h: min(h / 9, 0.5), 99.0, "has stood still at 50% of the run for 30 minutes"),
    (1, lambda h: min(h / 9, 0.97), 99.0, "has stood still at 95% of the run for 165 minutes"), (0, lambda h: min(h / 9, 0.97), 99.0, "in 705 minutes and was stopped.")])
def test_hec_ras_is_watched_while_it_computes(tmp_path, monkeypatch, flush, share, ends, says):
    from openeap.hec import ras_run
    from openeap.hec.hms_model import HecError

    clock, heard, stopped, t0 = Clock(), [], [], Clock.t
    hours = lambda: (clock.t - t0) / 3600  # noqa: E731
    p = SimpleNamespace(pid=1, poll=lambda: 0 if stopped or hours() >= ends else None)
    on_windows(monkeypatch, clock, p, stopped, how_far=lambda hdf, h: share(hours()), verdict=lambda hdf: "")
    (tmp_path / "x.p01").write_bytes(b"Simulation Date=01JAN2000,1800,02JAN2000,0700\r\nHDF Flush=%d\r\n" % flush)
    run = lambda: ras_run.compute(SimpleNamespace(folder=tmp_path), tmp_path / "x.prj", 1, 6 * 3600, heard.append)  # noqa: E731
    if not says:
        assert run().name == "x.p01.hdf" and not stopped
        assert [s for s in heard if "lets it go on" in s] == ["HEC-RAS has computed this flood for 6 hours and is at 43%. It moves on, so OpenEAP lets it go on. At this pace it needs 8 hours more"]
        return
    with pytest.raises(HecError, match=re.escape(says)):
        run()
    assert stopped == [p]


@pytest.mark.parametrize("says, writes, box, kept", [("Unsteady Finished Successfully", 2.0, 9.0, 2.25), ("Unsteady Finished Successfully", 3.0, 9.0, 3.25), ("Unsteady Finished Successfully", 3.9, 9.0, 4.0),
                                                     ("Unsteady Finished Successfully", 2.0, 2.1, 2.1), ("Unsteady Finished Successfully", 2.0, 1.0, 0), ("Unsteady Went Unstable", 2.0, 9.0, 0)])
def test_a_finished_run_is_kept_where_hec_ras_does_not_close(tmp_path, monkeypatch, says, writes, box, kept):
    """It wrote its results until hour `writes` and then stood there until its four hours were up, or showed a message window at hour `box`. The run was thrown away for that."""
    import h5py

    from openeap.hec import ras_run
    from openeap.hec.hms_model import HecError

    clock, heard, stopped, t0, hdf = Clock(), [], [], Clock.t, tmp_path / "x.p01.hdf"
    p = SimpleNamespace(pid=1, poll=lambda: 0 if stopped else None)

    def sleep(s):
        clock.t += s
        h = (clock.t - t0) / 3600
        if h >= 2 and not hdf.exists():
            with h5py.File(hdf, "w") as f:
                f.create_group("Results/Unsteady/Summary").attrs["Solution"] = says.encode()
        if 2 <= h <= writes + 0.01:
            os.utime(hdf, (clock.t, clock.t))

    window = SimpleNamespace(terms=lambda say: False, stopped=lambda: "Could not write its own tables" if (clock.t - t0) / 3600 >= box else "", ever=False)
    on_windows(monkeypatch, clock, p, stopped, how_far=lambda hdf, h: None, time=SimpleNamespace(time=clock, sleep=sleep), _Windows=lambda pid, notes: window)
    (tmp_path / "x.p01").write_bytes(b"Simulation Date=01JAN2000,1800,02JAN2000,0700\r\n")
    run = lambda: ras_run.compute(SimpleNamespace(folder=tmp_path), tmp_path / "x.prj", 1, 4 * 3600, heard.append)  # noqa: E731
    if kept:
        assert run() == hdf and stopped == [p] and heard[-1] == "HEC-RAS had computed all of it but did not close. OpenEAP closed it and keeps the results"
        assert kept < (clock.t - t0) / 3600 < kept + 0.04
        return
    with pytest.raises(HecError, match="shows a message: Could not write" if box < 9 else "in 240 minutes and was stopped"):
        run()
    assert stopped == [p]


def test_words_for_times():
    assert [PG.about(x) for x in (10, 70, 400, 1500, 4000, 7300)] == ["under a minute", "about 1 minute", "about 7 minutes", "about 25 minutes", "about 1 hour 5 minutes",
                                                                      "about 2 hours"]
    known = {"2d": 1.0}
    assert PG.total([PG.Step("a", "", 2000.0, "2d")], known) == "about 25 to 50 minutes"
    assert PG.total([PG.Step("a", "", 2000.0, "2d")], {}) == "about 20 to 55 minutes"  # never run here: a wider guess
    assert PG.total([PG.Step("a", "", 5000.0, "2d")], known) == "about 1 hour 5 minutes to 2 hours"
    assert PG.total([PG.Step("a", "", 2000.0, "1d")], {"1d": 1.0}) == "about 30 to 40 minutes"  # 1D varies less
    assert PG.spent(1) == "1 second" and PG.spent(185) == "3 minutes"


def test_the_bar_stays_under_the_text_in_a_terminal():
    class Terminal(io.StringIO):
        def isatty(self):
            return True

    c, t, pipe = Clock(), Terminal(), io.StringIO()
    p = PG.Progress(three(), now=c)
    with PG.Bar(t) as b:
        b.follow(p)
        p.out = b
        p.start("a")
        c.t += 30
        p("a line of text")
    out = t.getvalue()
    assert "a line of text\n" in out and re.search(r"\[#+-+\] 15%, just started, about 3 min left, done around \d+:\d\d [AP]M", out)
    with PG.Bar(pipe) as b:
        b.follow(p)
        b("only this")
    assert pipe.getvalue() == "only this\n"


@pytest.mark.parametrize("method", ["2d", "1d"])
def test_every_step_of_a_hec_ras_run_is_announced_and_happens(dam, fake, method):  # noqa: F811
    session.edit(dam.path, dam.hms_run(dam()), "ras", {"method": method})
    run = dam.hms_run(dam())
    text = session.ahead_text(run, "ras")
    assert text.startswith("Now the modeling: HEC-RAS. It takes about ") and "on this computer." in text and "sunny-day breach" in text and "falling asleep" in text
    said = []
    with session.timed(run, "ras", said.append) as p:
        ras_model.run_model(run, p, PROG, http=object())
    assert [s.state for s in p.steps] == ["done"] * len(p.steps) and len(p.steps) == (8 if method == "2d" else 6)
    v = PG.read(run.outdir / "hec" / session.PROGRESS)
    assert v["percent"] == 100 and v["left_s"] == 0
    # the sizes are those of the model as it was built
    b, pl = fake["built"], fake["plans"][-1]
    assert next(s for s in p.steps if s.key == pl.sid).base_s == pytest.approx(timing.plan_s(b, pl))  # the last run, on a geometry that HEC-RAS knows


def test_more_cells_and_longer_runs_take_longer_and_1d_is_the_quick_one(dam):  # noqa: F811
    run = dam.hms_run(dam())
    base = sum(s.base_s for s in timing.steps(run, "ras"))
    fine = session.ahead(run, "ras", {"cell_ft": 10, "step_s": 0.5})
    assert set(session.answer_times(run, session.sheet(run, "ras").vars[0])) == {"1d", "2d"}
    session.edit(dam.path, run, "ras", {"cell_ft": 10, "step_s": 0.5})
    again = dam.hms_run(dam())
    assert sum(s.base_s for s in timing.steps(again, "ras")) > 2 * base and session.ahead(again, "ras") == fine
    # Lake Needwood as measured: 22,190 cells and 152 sections at 4 s, 13 hours
    assert timing.compute_s("2d", "sdf", 22190, 13, 4) == pytest.approx(932, rel=0.1) and timing.compute_s("2d", "sunny_day", 22190, 21, 4) == pytest.approx(103, rel=0.1)
    assert timing.compute_s("1d", "sdf", 152, 13, 4) == pytest.approx(81, rel=0.1)


def test_the_terminal_says_how_long_before_it_asks(dam, monkeypatch):  # noqa: F811
    from openeap.hec import programs

    monkeypatch.setattr(programs, "find_all", lambda: [PROG, PROG])
    dam.hms_run(dam())
    r = CliRunner().invoke(main, ["models", str(dam.path), "--offline"], input="\nn\n\nn\n")
    assert r.exit_code == 0, r.output
    assert "Now the modeling: HEC-HMS. It takes under a minute on this computer." in r.output
    assert r.output.index("Now the modeling: HEC-RAS") < r.output.index("Run HEC-RAS now?")


def test_the_look_up_of_the_sources_says_which_step_runs(researched):  # noqa: F811
    """It takes minutes since it reads the lidar, and the page only said that something runs."""
    import inspect

    from openeap.guide import engine, lookup
    from openeap.research import collect as C
    from test_research import FakeHttp

    written = re.findall(r'^ {4,8}step\(("[^"]+"|\w+)[,)]', inspect.getsource(C.collect), re.M)
    assert [json.loads(w) if w[0] == '"' else getattr(C, w) for w in written] == list(C.STEPS)  # a new step needs its time there
    assert PG.total(lookup.ahead(), {}) == "about 1 to 4 minutes" and PG.total(lookup.ahead(C.FLOOD_STEPS), {}) == "about 1 minute"

    class Watched(PG.Bar):
        def follow(self, p):
            self.progress, p.watch = p, lambda v: seen.append((v["percent"], v["label"]))

    run, _ = researched
    for only in (None, C.FLOOD_STEPS):
        bar, seen = Watched(), []
        lookup.run_research(engine.Draft.load(run.project.root + "/project.yaml"), FakeHttp(), printer=bar, only=only)
        assert [s.label for s in bar.progress.steps] == [s.label for s in lookup.ahead(only)]  # not the time of steps that nobody asked for
        labels = list(dict.fromkeys(label for _, label in seen if label))
        assert labels == [s.label for s in lookup.ahead(only) if s.label in labels] and labels[-1] == lookup.AFTER and C.LOCATIONS_STEP in labels
        assert [p for p, _ in seen] == sorted(p for p, _ in seen) and seen[-1][0] == 100
        assert [x[4:].split(":")[0] for x in bar.lines if x[:3] in ("  ✓", "  ✗")] == labels[:-1]


def test_a_look_up_goes_on_while_another_page_is_open(researched, monkeypatch):  # noqa: F811
    """A click on another page left it running unseen. Back on the setup page there was the button to look the dam up, as if nothing had been started, and in the end it wrote over what had been answered meanwhile."""
    pytest.importorskip("streamlit")
    import threading
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    from openeap.guide import engine, lookup
    from openeap.research import collect as C
    from test_research import FakeHttp

    path, collect, go = Path(researched[0].project.root) / "project.yaml", C.collect, threading.Event()
    monkeypatch.setattr(C, "collect", lambda p, ev, http, **k: go.wait(60) and collect(p, ev, FakeHttp(), **k))
    monkeypatch.setenv("OPENEAP_PROJECT", str(path))
    monkeypatch.setenv("OPENEAP_OFFLINE", "1")
    (path.parent / "research" / "facts.json").unlink()  # a project that nothing was looked up for yet
    at = AppTest.from_file(str(Path(PG.__file__).with_name("webui.py")), default_timeout=90).run()
    assert not at.exception and any(m.value.startswith("**Look the dam up first.**") and m.value.endswith("That takes about 1 to 4 minutes.") for m in at.markdown)

    first = lookup.start(path, "Looking the dam up", "The dam is looked up.", "The dam was not looked up")
    assert lookup.start(path, "", "", "") is first is lookup.job(path) and first.runs()  # no second one beside it
    at.sidebar.radio[0].set_value("2. HEC models").run()
    assert not at.exception and first.runs()
    d = engine.Draft.load(path)
    d.record("project.prepared_by", "Somebody", "user: typed meanwhile")
    d.save()
    threading.Timer(1.0, go.set).start()
    at.sidebar.radio[0].set_value("1. Guided setup").run()  # shows how far it is, and then what it found
    assert not at.exception and lookup.job(path) is None
    said = [i.value for i in at.info]  # the page starts anew when it fills in what was found, and what the look-up said stays
    assert said[0] == "The dam is looked up. All 20 steps found what they look for." and said[1].startswith("Filled in automatically")
    assert any(". Looking everything up again takes " in c.value for c in at.caption)
    assert engine.Draft.load(path).get("project.prepared_by") == "Somebody"

    monkeypatch.setattr(C, "collect", lambda *a, **k: 1 / 0)
    next(b for b in at.button if b.label == "Refresh research").click().run()
    assert not at.exception and any(w.value.startswith("The dam was not looked up (") and w.value.endswith("The button below tries it again.") for w in at.warning)


def test_openeap_looks_further_down_the_river_when_it_is_asked_to(researched, monkeypatch):  # noqa: F811
    """The gate said "set reach_mi in project.yaml", and nothing on the pages did that."""
    pytest.importorskip("streamlit")
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    from openeap.guide import engine, lookup
    from openeap.research import collect as C

    path, began, far = Path(researched[0].project.root) / "project.yaml", [], []
    now = researched[0].project.reach_mi
    monkeypatch.setenv("OPENEAP_PROJECT", str(path))
    monkeypatch.setenv("OPENEAP_OFFLINE", "1")
    monkeypatch.setattr(lookup, "start", lambda path, doing, *a: began.append((engine.Draft.load(path).get("reach_mi"), doing)))
    at = AppTest.from_file(str(Path(PG.__file__).with_name("webui.py")), default_timeout=90).run()
    button = lambda: next(b for b in at.button if b.label == "Look the dam up again, this far")  # noqa: E731
    assert not at.exception and f"How far down the river to look ({now:g} miles)" in [x.label for x in at.expander] and button().disabled
    next(x for x in at.number_input if x.label == "Miles of river below the dam").set_value(25.0).run()
    button().click().run()
    assert not at.exception and began == [(25.0, "Looking 25 miles down the river")]

    monkeypatch.setattr(C, "collect", lambda p, ev, *a, **k: far.append(p.reach_mi))
    r = CliRunner().invoke(main, ["research", str(path), "--miles", "30"])
    assert r.exit_code == 0 and far == [30.0] and engine.Draft.load(path).get("reach_mi") == 30.0, r.output
    d = engine.Draft.load(path)
    d.data["dam"].pop("height_ft")  # a project that is not complete yet
    lookup.run_research(d, object(), printer=str)
    assert far == [30.0, 30.0]


def test_the_app_shows_the_steps_before_and_the_bar_during_a_run(dam, tmp_path, monkeypatch):  # noqa: F811
    pytest.importorskip("streamlit")
    import subprocess
    import sys
    import time
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    dam.hms_run(dam())
    monkeypatch.setenv("OPENEAP_PROJECT", str(dam.path))
    monkeypatch.setenv("OPENEAP_OFFLINE", "1")
    at = AppTest.from_file(str(Path(PG.__file__).with_name("webui.py")), default_timeout=60)
    at.session_state["path"] = str(dam.path)
    at.run()
    at.sidebar.radio[0].set_value("2. HEC models").run()
    assert not at.exception, at.exception
    text = "\n".join(m.value for m in at.markdown)
    assert "**What happens when you run HEC-RAS**: it takes **about" in text and "1. Ground of the valley" in text

    out = dam.path.parent / "out"
    job = out / "hec" / "job"
    job.mkdir(parents=True, exist_ok=True)
    p = PG.Progress(timing.steps(dam.hms_run(dam()), "ras"), file=out / "hec" / session.PROGRESS)
    p.start("ground")
    p.start("look")
    sleeper, began = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]), time.time()
    try:
        (job / "job.json").write_text(json.dumps({"pid": sleeper.pid, "what": "ras", "started": began}))
        (job / "log.txt").write_text("a line from the run\n")
        monkeypatch.setitem(session._started, str(job.resolve()), sleeper)
        at.run()
        assert not at.exception, at.exception
        text = "\n".join(m.value for m in at.markdown)
        assert "**HEC-RAS is running**, step 2 of 8: First look with large cells" in text and "✅ Ground of the valley" in text and "What happens when" not in text
    finally:
        sleeper.kill()
    # when it is over, the box says what came out, without how long it would take and how far it was
    (job / "log.txt").write_text(session.ahead_text(dam.hms_run(dam()), "ras") + "\n[1/8] Ground of the valley (1 minute). Just started.\nHEC-RAS: the design flood\nThe runs finished\nDone.\n", encoding="utf-8")
    (job / "done.json").write_text(json.dumps({"ok": True, "ended": began + 600}))
    at.run()
    assert not at.exception and [x.strip() for x in next(s.value for s in at.success if "finished in" in s.value).splitlines()] == ["HEC-RAS finished in 10.0 min.", "HEC-RAS: the design flood", "The runs finished"]


def test_a_steady_run_without_a_summary_counts_by_its_levels(tmp_path):
    """HEC-RAS 6.6 writes "Steady Finished Successfully" into the result file. Whether 6.2 writes it, too, nobody had seen when 0.14.0 was made."""
    import h5py

    from openeap.hec import ras_run

    hdf, at = tmp_path / "x.p01.hdf", "Results/Steady/Output/Output Blocks/Base Output/Steady Profiles/Cross Sections/"
    for name, said in ((at + "Flow", "the result file holds no unsteady results."), (at + "Water Surface", "")):
        with h5py.File(hdf, "a") as f:
            f[name] = [[1.0]]
        assert ras_run.verdict(hdf) == said
    with h5py.File(hdf, "a") as f:
        f.create_group("Results/Steady/Summary").attrs["Solution"] = b"Steady did not finish"
    assert ras_run.verdict(hdf) == "Steady did not finish."
