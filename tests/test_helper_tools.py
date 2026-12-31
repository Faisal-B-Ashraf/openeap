"""The helper's tools: which question gets which, what it says, and that nothing starts without a yes."""

import json

import pytest

from openeap.expert import advisor, tools
from openeap.hec import fema_check, input_tests, ras_model, session
from test_longer import dam, fake, ran, researched  # noqa: F401

DRAFT = """# EAP
## Roads that flood
| Road | Mile | Depth |
|---|---|---|
| **Mill Road** | 1.2 | 6.5 ft |
| Lake Drive | 2.0 | 1.1 ft |

## Notes
- Close Mill Road first.
"""


@pytest.mark.parametrize("question,what", [
    ("Compare my model with FEMA", "_fema"), ("does this model match fema's levels?", "_fema"), ("Is my model good?", "_fema"), ("How accurate are my results?", "_fema"), ("can I trust this model", "_fema"),
    ("Which input matters most?", "_inputs"), ("find better values", "_inputs"), ("optimize my input variables", "_inputs"), ("How sensitive is it? run a sensitivity analysis", "_inputs"),
    ("What does the EAP say about Mill Road?", "_eap"), ("where is Lake Drive mentioned in the draft", "_eap"),
    ("How do I calibrate the roughness in HEC-RAS?", None), ("What does theta do?", None), ("Set the roughness to 0.06", None), ("Why is the peak at the dam so high?", None), ("What is FEMA P-946?", None),
])
def test_which_question_gets_which_tool(question, what, monkeypatch):
    got = []
    for f in ("_fema", "_inputs", "_eap"):
        monkeypatch.setattr(tools, f, lambda *a, f=f: got.append(f))
    tools.answer(question, object())
    assert got == ([what] if what else [])


def test_a_model_is_validated_only_with_the_comparison_behind_it(dam, fake, monkeypatch):  # noqa: F811
    run = ran(dam)
    began = []
    monkeypatch.setattr(session, "start_fema", lambda *a: began.append(a))
    monkeypatch.setattr(fema_check, "river_mark", lambda r, *_: "now")
    r = advisor.ask("Is my model good?", None, run)
    assert "it is not validated" in r.text and r.offer.key == "fema" and not began

    def compared(diffs, mark="now"):
        rows = [{"way": "1d", "xs": str(i), "river_mile": 1.0 + i, "fema_ft": 100.0, "model_ft": 100.0 + d, "diff_ft": d} for i, d in enumerate(diffs)]
        (ras_model.folder(run) / fema_check.CHECKED).write_text(json.dumps({"mark": mark, "method": "1d", "their_model": False, "table": rows}))
        return tools.answer("Is my model good?", run)

    assert compared([0.2, -0.4, 0.1, 0.1, 2.0]).text.startswith("This river model is validated against FEMA.") and compared([0.2, -0.4, 0.1, 0.1, 2.0]).offer is None
    assert compared([0.2, 1.4, 0.1, 0.1, 1.0]).text.startswith("This river model is not validated.") and compared([]).text.startswith("This river model is not validated.")
    old = compared([0.2] * 5, "then")
    assert old.text.startswith("This river model is not validated. The model has changed") and old.offer
    tools.start(old.offer, dam.path, run.outdir)
    assert began == [(dam.path, run.outdir)]
    r = tools.answer("Which input matters most?", run)
    assert "times in 1D" in r.offer.ahead and "only a measured flood" in r.text and not (ras_model.folder(run) / input_tests.DONE).exists()


def test_the_draft_is_quoted_and_nothing_else(tmp_path):
    class Run:
        outdir = tmp_path

    say = lambda q: tools.answer(q, Run()).text  # noqa: E731
    assert "no draft EAP" in say("What does the EAP say about Mill Road?")
    (tmp_path / tools.DRAFT).write_text(DRAFT)
    assert say("What does the EAP say about Mill Road?") == "The draft EAP says:\n\nRoads that flood: Road: Mill Road; Mile: 1.2; Depth: 6.5 ft\n\nNotes: Close Mill Road first."
    assert "has nothing with the words: bridge, oak" in say("What does the EAP say about Oak Bridge?")
