"""Agent loop tests with a fake Anthropic client (no network, no API key)."""

from types import SimpleNamespace as NS

from openeap.agent import EAPAgent, TOOLS
from openeap.pipeline import Run
from openeap.project import Project


class FakeMessages:
    def __init__(self, script):
        self.script = script
        self.calls = []

    def create(self, **kw):
        kw = dict(kw, messages=list(kw["messages"]))  # snapshot: the agent appends to the same list
        self.calls.append(kw)
        return self.script[len(self.calls) - 1]


def tool_use(i, name, inp):
    return NS(type="tool_use", id=f"t{i}", name=name, input=inp)


def text(t):
    return NS(type="text", text=t)


def test_agent_cannot_bypass_gates_and_signoff_goes_through_callback(example):
    run = Run(Project.load(example / "project.yaml"), example / "out", offline=True)
    script = [
        NS(stop_reason="tool_use", content=[tool_use(1, "run_stage", {"stage": "intake"})]),
        NS(stop_reason="tool_use", content=[tool_use(2, "run_stage", {"stage": "research"})]),
        NS(stop_reason="tool_use", content=[tool_use(3, "request_signoff", {"check_id": "research.not_run", "explanation": "Manual data."})]),
        NS(stop_reason="tool_use", content=[tool_use(4, "run_stage", {"stage": "intake"})]),
        NS(stop_reason="tool_use", content=[tool_use(5, "request_signoff", {"check_id": "intake.hazard_class", "explanation": "NID lists High."})]),
        NS(stop_reason="tool_use", content=[tool_use(6, "write_section", {"section_id": "purpose", "text": "Flow of 123,456 cfs."})]),
        NS(stop_reason="end_turn", content=[text("Summary: intake gate still closed.")]),
    ]
    fm = FakeMessages(script)
    asked = []

    def cb(run_, check, expl):
        asked.append(check.id)
        run_.signoffs.record(check.id, "approve", "Test PE", "", check.value)
        return {"decision": "approve"}

    ag = EAPAgent(run, cb, client=NS(beta=NS(messages=fm)))
    out = ag.run(printer=lambda s: None)
    assert out.startswith("Summary")
    # first call: hydrology refused because intake has not run
    first_result = fm.calls[1]["messages"][-1]["content"][0]["content"]
    assert "not open" in first_result
    assert asked == ["research.not_run", "intake.hazard_class"]
    assert run.signoffs.approved("intake.hazard_class")
    # untraced number rejected
    wr = fm.calls[6]["messages"][-1]["content"][0]["content"]
    assert '"accepted": false' in wr and "123,456" in wr
    # request shape
    kw = fm.calls[0]
    assert kw["model"] == "claude-opus-5-5"
    assert kw["thinking"] == {"type": "adaptive"}
    assert kw["fallbacks"] == "default"
    assert all(t["strict"] and t["input_schema"]["additionalProperties"] is False for t in kw["tools"])


def test_refusal_is_handled(example):
    run = Run(Project.load(example / "project.yaml"), example / "out", offline=True)
    fm = FakeMessages([NS(stop_reason="refusal", content=[])])
    ag = EAPAgent(run, lambda *a: {}, client=NS(beta=NS(messages=fm)))
    assert "declined" in ag.run(printer=lambda s: None)


def test_a_call_that_was_cut_off_or_does_not_fit_its_form_never_runs(example):
    run = Run(Project.load(example / "project.yaml"), example / "out", offline=True)
    fm = FakeMessages([NS(stop_reason="max_tokens", content=[text("Now the text."), tool_use(1, "write_section", {"section_id": "purpose"})]),
                       NS(stop_reason="schema_enforcement_failed", content=[tool_use(2, "write_section", {"section": 1})]),
                       NS(stop_reason="max_tokens", content=[text("A long")]),
                       NS(stop_reason="end_turn", content=[text("Done.")])])
    ag = EAPAgent(run, lambda *a: {}, client=NS(beta=NS(messages=fm)))
    ag.dispatch = lambda *a: 1 / 0
    assert ag.run(printer=lambda s: None) == "Done." and len(fm.calls) == 4
    answer = fm.calls[1]["messages"][-1]["content"]
    assert [(x["type"], x["tool_use_id"], x["is_error"]) for x in answer] == [("tool_result", "t1", True)] and "did not run" in answer[0]["content"]
    assert fm.calls[2]["messages"] == fm.calls[1]["messages"]  # nothing of the one that did not fit goes back
    assert fm.calls[3]["messages"][-1]["content"] == "Continue."


def test_tool_names_unique():
    names = [t["name"] for t in TOOLS]
    assert len(names) == len(set(names))
