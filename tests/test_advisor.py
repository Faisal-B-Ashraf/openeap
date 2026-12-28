"""The helper: sums by formula, sources for every number, changes in plain words, and answers without any AI."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

sys.path.insert(0, str(Path(__file__).parent))
from test_hec_models import PROG, dam, fake, researched  # noqa: F401 - the fixtures

from openeap.cli import main
from openeap.expert import advisor, doctor, known, library, sums, talk
from openeap.expert.meaning import marks, meaning
from openeap.guide import assistant
from openeap.hec import session
from test_doctor import page  # noqa: E402, F401 - the web page as a user sees it


@pytest.mark.parametrize("question,value,near", [
    ("What time step should I use for 100 ft cells if the water moves at 20 ft/s?", 5.0, 0.01),
    ("Which time step for 30 m cells at 4 m/s?", 7.5, 0.05),
    ("What is the Courant number with a 10 s interval, 50 ft cells and 12 ft/s?", 2.4, 0.01),
    ("How far apart can cross sections be for a stream 8 ft deep with a slope of 0.002?", 600, 1),
    ("How much flow goes over a spillway 100 ft long with 4 ft of head and a coefficient of 2.6?", 2080, 1),
    ("What head does a 200 ft long spillway need to pass 5,000 cfs with a coefficient of 3?", 4.11, 0.02),
    ("tc is 2 hours, what lag do I enter?", 72, 0.01),
    ("What is the lag of a watershed with a flow path of 10,000 ft, a slope of 4% and a curve number of 35?", 2.234, 0.01),  # as with 50
    ("What is the chance of a 100-year flood in the next 30 years?", 26.0, 0.1),
    ("Critical depth for 2,000 cfs in a 50 ft wide opening", 3.68, 0.02),
    ("Froude number for 15 ft/s and 6 ft deep", 1.08, 0.01),
    ("1,500 cfs for 6 hours is how many acre-feet of volume?", 743.8, 1),
    ("cross-section spacing for a slope of 5 ft per mile and a depth of 12 ft", 1901, 1),
    ("gate of 5 x 8 ft under 20 ft of head", 861, 2),
])
def test_a_sum_in_plain_words_gets_the_right_number(question, value, near):
    w = sums.worked(question)[0]
    assert abs(w.results[0][1] - value) <= near, w.text
    assert sums.fmt(w.results[0][1]) in w.text or sums.shown(w.results[0][1], "time") in w.text or sums.shown(3600 * w.results[0][1], "time") in w.text or "miles" in w.text


@pytest.mark.parametrize("question,given", [  # two numbers of the same kind: which is which has to come from the words, and from what is possible
    ("How much water goes over a 200 ft weir with 3 ft of water?", {"length": 200, "head": 3}),
    ("3 ft of water over a 200 ft weir, what flow?", {"length": 200, "head": 3}),
    ("The road is 300 ft long and overtopped by 2 ft, how much flow goes over the road?", {"length": 300, "head": 2}),
    ("What's the discharge with 6 feet of head on a 75-foot spillway?", {"length": 75, "head": 6}),
    ("How much comes through a 4x4 ft sluice gate with 25 ft of water above it?", {"area": 16, "head": 25}),
    ("The dam is 60 ft high and the road is 2 miles downstream, water at 10 ft/s, how long until it arrives?", {"distance": 10560, "speed": 10}),
])
def test_numbers_of_the_same_kind_go_to_the_right_place(question, given):
    w = sums.worked(question)[0]
    assert {k: v for k, v in w.given.items() if k in given} == given, w.text


def test_when_a_sentence_can_be_read_two_ways_it_is_asked_about():
    q = "The crest is 12 ft wide and 400 ft long and the water is 1 ft over the top. What flow?"
    assert not sums.worked(q) and [n.key for n in sums.missing(q)[1]] == ["length"]


def test_every_sum_says_what_it_assumed_and_where_the_formula_stands():
    w = sums.worked("How much flow goes over a spillway 100 ft long with 4 ft of head?")[0]
    assert w.assumed and "coefficient" in w.text.lower() and w.source


@pytest.mark.parametrize("question", ["What does theta do?", "My breach takes 0.5 hours, is that fine?", "Why did my run stop?", "What is a storage area?"])
def test_a_question_without_a_sum_gets_none(question):
    assert not sums.worked(question)


def test_a_missing_number_is_named():
    of, need = sums.missing("Which time step for 50 foot cells?")
    assert [n.key for n in need] == ["speed"]


def test_numbers_of_an_answer_have_to_stand_in_its_sources():
    found = [advisor.Source("page", "A page", "Use a time step of 10 seconds with cells of 100 ft. Theta runs from 0.6 to 1.0.")]
    ok = lambda text: not advisor.wrong({"answer": text}, found, "What about 2,640 ft?")  # noqa: E731
    assert ok("Take 10 seconds, and theta 1.0 is the most stable.") and ok("Half a mile is 2,640 ft, 0.5 miles.") and ok("A step of 0.167 minutes is 10 s.")
    assert not ok("Take 15 seconds.") and not ok("Cells of 300 ft are fine.") and not ok("I have set the time step to 10 seconds.") and not ok("")


class Liar:
    """A model that says what it is told to, one answer after the other."""
    name = "a small model"

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def json(self, system, prompt, schema):
        self.asked.append(prompt)
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


def test_a_made_up_number_gets_a_second_try_and_then_is_not_shown():
    bad, good = {"answer": "Theta should be 0.35 for a dam break.", "sources": [1], "sure": "yes"}, {"answer": "Theta 1.0 is the most stable value for the run.", "sources": [1], "sure": "yes"}
    m = Liar(bad, good)
    r = advisor.ask("What does theta do in the 2D equations?", m)
    assert r.by == "a small model" and "1.0" in r.text and "0.35" in m.asked[1] and r.sources
    r = advisor.ask("What does theta do in the 2D equations?", Liar(bad))
    assert not r.by and "0.35" not in r.text and r.refused and r.sources


def test_a_model_that_is_not_there_leaves_the_sources():
    class Gone:
        name = "gone"

        def json(self, *a):
            raise ConnectionError("nothing listens there")

    r = advisor.ask("What does theta do in the 2D equations?", Gone())
    assert r.sources and "ConnectionError" in r.refused[0]


def test_an_error_message_in_the_question_is_read_first():
    r = advisor.gather("HEC-RAS says: ERROR: Solution went unstable at 01JAN2030 05:15:00 what now?")
    assert r[0].kind == "problem" and r[0].key == "ras_unstable"


def test_a_question_off_the_subject_gets_no_invention():
    r = advisor.ask("xyzzy plugh", None)
    assert r.sure == "no" and not r.sources


def test_a_change_in_plain_words_is_understood_or_left_alone(dam):  # noqa: F811
    run = dam.hms_run(dam())
    s = advisor.sheets_of(run)
    v = s["ras"].var
    step = v("step_s").value

    def one(q):
        groups, _ = advisor.asked_changes(q, s)
        assert len(groups) == 1 and len(groups[0]) == 1, (q, groups)
        return groups[0][0].program, groups[0][0].key, groups[0][0].to

    assert one("set the time step to 5 seconds") == ("ras", "step_s", 5)
    assert one("please double the computation interval") == ("ras", "step_s", 2 * step)
    assert one("change the curve number to 82") == ("hms", "hydrology.curve_number", 82)
    assert one("set the lag to 100 minutes")[1:] == ("hydrology.lag_hr", pytest.approx(5 / 3, rel=1e-3))
    assert one("turn off the adjusting time step") == ("ras", "adjust_step", False)
    assert one("could you switch to 1D?") == ("ras", "method", "1d")
    assert one("use the diffusion wave equations")[1] == "equation"
    assert v("channel_n").value < 0.05 < v("manning_n").value and one("lower manning's n to 0.05")[1] == "manning_n"
    both, _ = advisor.asked_changes("make the breach 80 ft wide", s)
    assert len(both) == 1 and {c.key for c in both[0]} == {"sunny_day_bottom_width_ft", "sdf_bottom_width_ft"}
    two, _ = advisor.asked_changes("set the time step to 5 seconds and the curve number to 82", s)
    assert [g[0].key for g in two] == ["step_s", "hydrology.curve_number"]
    assert advisor.asked_changes(f"set the time step to {step:g} seconds", s)[1].endswith("already.")
    for q in ("What does the time step do?", "Why is the curve number 75?", "make it better", "set the time step to -4 seconds", "How do I change the time step to 5 seconds?"):
        assert advisor.asked_changes(q, s) == ([], ""), q
    r = advisor.ask("make the breach 80 ft wide", None, run, (), s)
    assert "Which one" in r.text and len(r.changes[0]) == 2 and len(r.sources) == 2


def test_a_change_on_request_goes_through_the_log(dam):  # noqa: F811
    run = dam.hms_run(dam())
    said = doctor.asked(dam.path, run, "ras", "step_s", 2, "make the time step 2 seconds")
    run = dam.hms_run(dam())
    row = doctor.log(run)[-1]
    assert said and session.sheet(run, "ras").var("step_s").value == 2
    assert row["did"] == "changed" and row["who"] == "user" and "make the time step 2 seconds" in row["says"] and row["changes"][0]["now"] == 2
    assert "make the time step 2 seconds" in (doctor.folder(run) / doctor.LOG_TEXT).read_text()


def test_the_names_of_a_project_do_not_leave_the_computer(dam):  # noqa: F811
    run = dam.hms_run(dam())
    names = talk.private(run)
    assert run.project.dam.name in names
    q = library.clean(f"Why is the breach peak at {run.project.dam.name} ({run.project.dam.nid_id or 'MD00046'}) so high? Call 301-555-0100 or me@example.com, 39.12345 -77.12345", names)
    assert run.project.dam.name not in q and "MD0" not in q and "555" not in q and "@" not in q and "39.12" not in q and "breach peak" in q


def test_ask_on_the_command_line_needs_no_ai():
    r = CliRunner().invoke(main, ["ask", "--ai", "none", "Which", "time", "step", "for", "100", "ft", "cells", "at", "20", "ft/s?"])
    assert r.exit_code == 0 and re.search(r"\b5(\.0)? s", r.output), r.output
    r = CliRunner().invoke(main, ["ask", "--ai", "none", "--json", "What does theta do in the 2D equations?"])
    d = json.loads(r.output)
    assert d["sources"] and any("hec.usace.army.mil" in s["url"] for s in d["sources"]) and not d["changes"]


def test_a_question_picked_from_the_list_gets_its_own_answer():
    k = known.known()
    for a in k.answers[::9]:
        first = k.find(a.title + "?", 3)
        assert first[0][0] == 1.0 and known._bare(first[0][1].title) == known._bare(a.title), a.id
    found = k.find("Which time step should I take for a dam break?", len(k.answers))
    chances = [p for p, _ in found]
    assert chances == sorted(chances, reverse=True) and 0 < sum(chances) <= 1.0001
    assert max(p for p, _ in k.find("Which wine goes with grilled trout?", 1)) < k.sure


def test_what_people_write_around_their_question_does_not_count():
    assert known.core("Volume error is 5 percent, what should I do?") == "Volume error is 5 percent"
    assert known.core("What does this mean?") == "What does this mean?"  # nothing would be left
    assert known.pieces("The run stops. How long should the breach take to form?") == ["The run stops.", "How long should the breach take to form?"]


def test_only_what_is_new_since_the_search_was_made_is_worked_out_again(monkeypatch):
    m = meaning()
    asks = [x for a in known.read() for x in a.asks]
    done, encode = [], m.encode
    monkeypatch.setattr(m, "encode", lambda texts: done.append(list(texts)) or encode(texts))
    new = "Which way does the wind blow over a reservoir?"
    v = m.vectors("asks", [asks[3], new, asks[0]])
    assert done == [[new]] and np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)
    assert np.allclose(v[[2, 0]], m.vectors("asks", [asks[0], asks[3]])) and len(done) == 1
    assert v[0] @ m.of(asks[3]) > 0.99  # rounded to 8 bits, else the same
    # What comes with OpenEAP was made after its answers and its library were written, so that the first question does not have to wait for minutes.
    for name, texts in (("asks", asks), ("texts", [a.text for a in known.read()]), ("pages", [p.plain for p in library.library().pieces])):
        assert np.isin(marks(texts), m.data[f"m:{name}"]).mean() > 0.95, name


def test_a_number_picks_a_question_from_the_list(monkeypatch):
    near = ["What is the Courant number?", "Which time step for 100 ft cells at 20 ft/s?"]
    asked = []

    def ask(text, *a, **k):
        asked.append(text)
        return advisor.Reply("The closest question that OpenEAP has an answer to: ...", [], "partly", also=near)

    monkeypatch.setattr(advisor, "ask", ask)
    r = CliRunner().invoke(main, ["ask", "--ai", "none"], input="steps\n2\n7\n\n")
    assert r.exit_code == 0 and asked == ["steps", near[1], "7"] and "Or did you mean:" in r.output and "2  Which time step" in r.output, r.output


def test_the_model_offered_fits_the_memory():
    small, big = assistant.suggested_model(8.2), assistant.suggested_model(31.0)
    assert small.gb < big.gb and assistant.suggested_model(0) == small and assistant.memory_gb() > 0.5


def test_a_download_reports_how_far_it_is(monkeypatch):
    class R:
        status_code = 200
        rows = [{"status": "pulling manifest"}, {"digest": "a", "total": 100, "completed": 50}, {"digest": "b", "total": 300}, {"digest": "a", "total": 100, "completed": 100}, {"digest": "b", "total": 300, "completed": 300}, {"status": "success"}]

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def iter_lines(self):
            return [json.dumps(x).encode() for x in self.rows]

    monkeypatch.setattr(assistant.requests, "post", lambda url, **k: R())
    said = []
    assistant.pull("some:model", lambda share, words: said.append(share))
    assert said[0] == 0.5 and said[-1] == 1.0
    R.rows = [{"error": "no such model"}]
    with pytest.raises(RuntimeError, match="no such model"):
        assistant.pull("some:model")


def test_the_chat_box_answers_and_changes_what_the_user_confirms(dam, page, monkeypatch):  # noqa: F811
    monkeypatch.setattr(assistant, "ollama_status", lambda base_url=None: (False, [], "Ollama is not running."))
    dam.hms_run(dam())
    at = page()
    at.chat_input[0].set_value("What does theta do in the 2D equations?").run()
    assert not at.exception, at.exception
    assert len(at.chat_message) == 2 and any("hec.usace.army.mil" in c.value for c in at.caption)
    at.chat_input[0].set_value("make the time step 5 seconds").run()
    next(b for b in at.button if b.key == "ask-set-1-0").click().run()
    assert not at.exception, at.exception
    assert session.sheet(dam(), "ras").var("step_s").value == 5
    assert not [b for b in at.button if b.key == "ask-set-1-0"] and doctor.log(dam())[-1]["problem"] == "asked"
