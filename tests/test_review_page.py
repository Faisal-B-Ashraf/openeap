"""The page Run and review: it says in words what is left to mend and to decide, takes the decisions, and never shows an old state of the project."""

import os

import pytest
import yaml

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from openeap import web_review  # noqa: E402
from openeap.gates import GateReport, Status  # noqa: E402
from test_research import make_project  # noqa: E402

SCRIPT = """
from pathlib import Path
import streamlit as st
from openeap import web_review
web_review.page(Path(st.session_state["file"]), st.session_state["who"], lambda place: None)
"""
PNG = bytes.fromhex("89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4890000000d49444154789c6360000002000001e221bc330000000049454e44ae426082")


class Review:
    """The page over made-up reports, so that no test has to run the stages."""

    def __init__(self, path, monkeypatch):
        self.path, self.offset, self.mended, self.runs, self.more = path, 960.0, False, [], lambda run: None
        monkeypatch.setattr(web_review, "run_stages", self.run_stages)

    def run_stages(self, run, stages, narrative=None, watch=None):
        self.runs.append(run)
        reps = {s: GateReport(s) for s in stages}
        reps["research"].add("research.auto.datum_offset_ft", "research", Status.SIGNOFF, f"Datum offset: {self.offset:g} ft was filled in from official data (USGS 3DEP). Confirm it.",
                             "https://epqs.nationalmap.gov", value=self.offset)
        reps["research"].add("research.crest_low_point", "research", Status.WARN, "The crest has a low spot. It costs $5 to look.", value=2.0)
        if not self.mended:
            reps["intake"].add("intake.height", "intake", Status.FAIL, "The dam is higher than its crest. One of the two is wrong.")
        reps["hydrology"].add("hydrology.peak", "hydrology", Status.PASS, "The peak fits.", "USGS")
        reps["hydraulics"].add("expert.flood_stopped", "hydraulics", Status.WARN, "Something across the valley stops the flood (design flood): Mile 0.85", value="x")
        for s in stages[:-1]:
            if not reps[s].is_open(run.signoffs):
                reps["eap"].add(f"eap.upstream.{s}", "eap", Status.FAIL, f"The {s} gate is not open; the EAP is built on unapproved inputs.")
        run.reports.update(reps)
        run.record.put("dam.height_ft", 41.0, "ft", "crest less toe", "NID")
        self.more(run)

    def __call__(self, who="Jane Doe, PE"):
        at = AppTest.from_string(SCRIPT, default_timeout=60)
        at.session_state["file"], at.session_state["who"] = str(self.path), who
        return at.run()


@pytest.fixture
def review(tmp_path, monkeypatch):
    make_project(tmp_path)
    return Review(tmp_path / "project.yaml", monkeypatch)


words = lambda at: "\n".join(x.value for kind in (at.markdown, at.caption, at.info, at.warning, at.success) for x in kind)  # noqa: E731
button = lambda at, key: next(b for b in at.button if b.key == key)  # noqa: E731


def test_two_questions_of_one_kind_are_answered_one_by_one(review):
    """Two typed values that look wrong in the same way: the page broke, because Streamlit takes no two fields of one name."""
    from openeap.expert import doctor
    from openeap.expert.finding import Finding

    values = [Finding("entry_far", "check", f"{x:g} is far from what OpenEAP suggests.", numbers={"has": x, "expected": 1.0}, about=key) for key, x in (("cell_ft", 5000.0), ("step_s", 900.0))]
    review.more = lambda run: doctor._lines(run.reports["hydraulics"], values)
    review.mended = True
    at = review()
    assert not at.exception, at.exception
    asked = [e.label for e in at.expander if e.label.startswith("🟡")]
    keys = lambda start: {b.key for b in at.button if (b.key or "").startswith(start)}  # noqa: E731
    assert len(asked) == 4 and keys("a-expert.entry") == {"a-expert.entry_far.cell_ft", "a-expert.entry_far.step_s"}
    button(at, "a-expert.entry_far.cell_ft").click().run()
    button(at, "a-expert.entry_far.step_s").click().run()
    assert not at.exception, at.exception
    assert not keys("a-expert.entry") and keys("t-expert.entry") == {"t-expert.entry_far.cell_ft", "t-expert.entry_far.step_s"}  # both are approved, and can be taken back


def test_the_page_says_in_words_what_is_left_and_where(review):
    at = review(who="")
    assert not at.exception, at.exception
    assert "Before this EAP can be final: 1 thing to mend and 3 decisions of the engineer." in words(at)
    assert [t.label for t in at.tabs] == ["Research", "Intake", "Hydrology", "Breach", "Hydraulics", "EAP", "Draft EAP", "Maps", "Calculation record"]
    assert "**Research**  \n🔵 2 to decide" in words(at) and "**Intake**  \n🔴 1 to mend" in words(at) and "**Hydrology**  \n🟢 open" in words(at) and "**EAP**  \n⚪ waits" in words(at)
    titles = [e.label for e in at.expander]
    assert "🔵 Datum offset: 960 ft was filled in from official data (USGS 3DEP)" in titles and "🔴 The dam is higher than its crest" in titles
    assert "🟡 Something across the valley stops the flood (design flood)" in titles and not any("research.auto" in t or "expert." in t for t in titles)
    assert "It costs \\$5 to look" in words(at)  # Streamlit would make a formula of it
    assert "This stage waits until Research, Intake and Hydraulics are open" in words(at) and "gate is not open" not in words(at)
    assert "If it is right for this dam as it is, approve it here." in words(at)
    assert button(at, "a-research.crest_low_point").disabled and "Type your name on the left to sign off." in words(at)


def test_a_decision_is_written_down_and_a_changed_value_asks_again(review):
    at = review()
    names = [t.label for t in at.tabs]
    at.text_input(key="n-research.auto.datum_offset_ft").set_value("Checked against the drawings")
    button(at, "a-research.auto.datum_offset_ft").click().run()
    said, = yaml.safe_load((review.path.parent / "signoffs.yaml").read_text())
    assert (said["check_id"], said["decision"], said["engineer"], said["note"], said["value"]) == ("research.auto.datum_offset_ft", "approve", "Jane Doe, PE", "Checked against the drawings", 960.0)
    assert "1 thing to mend and 2 decisions" in words(at) and [t.label for t in at.tabs] == names  # other names would open the first tab again
    assert len(review.runs) == 1
    button(at, "r-research.crest_low_point").click().run()
    assert "Rejected by Jane Doe, PE" in words(at) and "1 thing to mend and 2 decisions" in words(at)
    review.offset = 962.0  # less than a thousandth of a height above the sea in the mountains, and 2 ft all the same
    button(at, "a-research.crest_low_point").click().run()
    at.sidebar.button[0].click().run()
    assert "Approved by Jane Doe, PE" in words(at) and "Since then the value went from 960 to 962, so it needs a new look." in words(at)


def test_an_approval_can_be_taken_back_and_stays_in_the_record(review):
    at = review()
    button(at, "a-research.crest_low_point").click().run()
    assert "Approved: 1" in [e.label for e in at.expander] and "Jane Doe, PE, 20" in words(at) and "2 decisions of the engineer" in words(at)
    button(at, "t-research.crest_low_point").click().run()
    assert "3 decisions of the engineer" in words(at) and "Rejected by Jane Doe, PE" in words(at) and "Approval taken back" in words(at)
    assert not any(e.label.startswith("Approved") for e in at.expander)
    kept = yaml.safe_load((review.path.parent / "signoffs.yaml").read_text())
    assert [(r["check_id"], r["decision"]) for r in kept] == [("research.crest_low_point", "approve"), ("research.crest_low_point", "reject")]


def test_the_eap_is_built_again_once_the_stages_before_it_are_open(review):
    review.mended = True
    at = review()
    for key in ("a-research.auto.datum_offset_ft", "a-research.crest_low_point", "a-expert.flood_stopped"):
        button(at, key).click().run()
    assert "The stages before this one are open now. Press Run pipeline" in words(at) and "Press Run pipeline to build the EAP on them" in words(at)
    at.sidebar.button[0].click().run()
    assert "Nothing is left to mend or to decide." in words(at) and "waits" not in words(at) and len(review.runs) == 2


def test_the_page_never_shows_an_older_state_of_the_project(review):
    at = review()
    at.run()
    assert len(review.runs) == 1
    os.utime(review.path, ns=(1, 1))  # as after an answer in the guided setup
    at.run()
    assert len(review.runs) == 2
    hec = review.path.parent / "out" / "hec" / "ras"
    hec.mkdir(parents=True)
    (hec / "openeap_run.json").write_text("{}")  # HEC-RAS has finished
    at.run()
    assert len(review.runs) == 3
    at.run()
    assert len(review.runs) == 3


def test_the_draft_the_maps_and_the_numbers_are_readable(review):
    def more(run):
        (run.outdir / "figures").mkdir(exist_ok=True)
        for f in ("figures/flowchart_level1.png", "EAP_draft.docx"):
            (run.outdir / f).write_bytes(PNG)
        run.cache["eap_files"] = {"docx": run.outdir / "EAP_draft.docx"}
        run.cache["maps"] = {"sheets": [], "problems": ["USDA NAIP: this network does not let OpenEAP reach imagery.nationalmap.gov"]}

    review.more = more
    at = review()
    assert not at.exception, at.exception
    assert "The notification flowcharts are empty, because nobody to call has been entered yet" in words(at)
    assert "- USDA NAIP: this network does not let OpenEAP reach imagery.nationalmap.gov" in words(at)
    table = next(d.value for d in at.dataframe if "what" in d.value.columns)
    assert table.iloc[0].tolist() == ["dam.height_ft", "41", "ft", "crest less toe", "NID"]
    button(at, "a-research.crest_low_point").click().run()
    assert "Decisions were made since this draft was built" in words(at)


def test_the_eap_writer_has_a_button_only_where_its_model_is(review, monkeypatch):
    from openeap.eap import writer

    label = "Let the EAP writer write the plan's text"
    monkeypatch.setattr(writer, "there", lambda base_url=None: "")
    assert label not in [b.label for b in review().button]
    monkeypatch.setattr(writer, "there", lambda base_url=None: writer.MODEL)
    said = []
    monkeypatch.setattr(writer, "write", lambda run, say: (said.append(1), say(0.5, "Statement of purpose")) and [("Project description", "why")])
    at = review()
    built = []
    monkeypatch.setattr(web_review, "run_stages", lambda run, stages, narrative=None, watch=None: built.append(stages))
    at = next(b for b in at.button if b.label == label).click().run()
    assert not at.exception and said == [1] and ["eap"] in built and "own wording stays for: Project description" in words(at)
