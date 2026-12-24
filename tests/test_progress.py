"""What is said before a long run, the bar while it goes on, and the times of the HEC steps."""

import io
import json
import re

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
    assert text.startswith("Now the modeling: HEC-RAS. It takes about ") and "on this computer." in text and "sunny-day breach" in text and "awake" in text
    said = []
    with session.timed(run, "ras", said.append) as p:
        ras_model.run_model(run, p, PROG, http=object())
    assert [s.state for s in p.steps] == ["done"] * len(p.steps) and len(p.steps) == (8 if method == "2d" else 6)
    v = PG.read(run.outdir / "hec" / session.PROGRESS)
    assert v["percent"] == 100 and v["left_s"] == 0
    # the sizes are those of the model as it was built
    b, pl = fake["built"], fake["plans"][-1]
    assert next(s for s in p.steps if s.key == pl.sid).base_s == pytest.approx(timing.plan_s(b, pl))


def test_more_cells_and_longer_runs_take_longer_and_1d_is_the_quick_one(dam):  # noqa: F811
    run = dam.hms_run(dam())
    base = sum(s.base_s for s in timing.steps(run, "ras"))
    fine = session.ahead(run, "ras", {"cell_ft": 10, "step_s": 0.5})
    assert set(session.answer_times(run, session.sheet(run, "ras").vars[0])) == {"1d", "2d"}
    session.edit(dam.path, run, "ras", {"cell_ft": 10, "step_s": 0.5})
    again = dam.hms_run(dam())
    assert sum(s.base_s for s in timing.steps(again, "ras")) > 2 * base and session.ahead(again, "ras") == fine
    # Lake Needwood as measured: 22,190 cells and 177 sections at 4 s, 13 hours
    assert timing.compute_s("2d", "sdf", 22190, 13, 4) == pytest.approx(932, rel=0.1) and timing.compute_s("2d", "sunny_day", 22190, 21, 4) == pytest.approx(103, rel=0.1)
    assert timing.compute_s("1d", "sdf", 177, 13, 4) == pytest.approx(138, rel=0.1)


def test_the_terminal_says_how_long_before_it_asks(dam, monkeypatch):  # noqa: F811
    from openeap.hec import programs

    monkeypatch.setattr(programs, "find_all", lambda: [PROG, PROG])
    dam.hms_run(dam())
    r = CliRunner().invoke(main, ["models", str(dam.path), "--offline"], input="\nn\n\nn\n")
    assert r.exit_code == 0, r.output
    assert "Now the modeling: HEC-HMS. It takes under a minute on this computer." in r.output
    assert r.output.index("Now the modeling: HEC-RAS") < r.output.index("Run HEC-RAS now?")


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
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        (job / "job.json").write_text(json.dumps({"pid": sleeper.pid, "what": "ras", "started": time.time()}))
        (job / "log.txt").write_text("a line from the run\n")
        monkeypatch.setitem(session._started, str(job.resolve()), sleeper)
        at.run()
        assert not at.exception, at.exception
        text = "\n".join(m.value for m in at.markdown)
        assert "**HEC-RAS is running**, step 2 of 8: First look with large cells" in text and "✅ Ground of the valley" in text and "What happens when" not in text
    finally:
        sleeper.kill()
