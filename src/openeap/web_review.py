"""The page Run and review: OpenEAP works everything out, says what is left to mend and to decide, takes the engineer's decisions, and shows the draft EAP, its maps and every number behind it."""

from __future__ import annotations

import io
import os
import re
import zipfile
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import streamlit as st

from openeap import web_fema, web_inputs, web_longer
from openeap.gates import Check, GateReport, SignoffLog, Status, who
from openeap.hec import by_hand
from openeap.pipeline import STAGES, Run, map_steps, run_stages
from openeap.progress import Progress
from openeap.project import Project

NAMES = {**{s: s.capitalize() for s in STAGES}, "eap": "EAP"}
ABOUT = {
    "research": "What the official sources say about the dam, its valley and its river, held against what stands in the project.",
    "intake": "The dam's own numbers: are they complete, and do they fit together?",
    "hydrology": "The design storm, and the flood that it brings to the dam.",
    "breach": "How the dam fails, on a sunny day and in the design flood, and how fast.",
    "hydraulics": "HEC-RAS: how the floods run down the valley.",
    "eap": "The draft Emergency Action Plan: its parts, its maps, and the people who have to be called.",
}
DOT = {"PASS": "🟢", "WARN": "🟡", "FAIL": "🔴", "SIGNOFF": "🔵", "INFO": "⚪"}
LEGEND = "🔴 has to be mended · 🔵 a judgment that only the engineer can make · 🟡 unusual, so somebody has to look at it · 🟢 fine · ⚪ good to know"
WAITS = "eap.upstream."  # the checks that only say that an earlier stage is not open yet
END = "hydraulics.model_end"


def page(path: Path, engineer: str, bar_in: Callable, job: Callable[..., bool] = lambda *a, **k: False) -> None:
    """job: shows the HEC programs' run that goes on in the background, if there is one, and says whether there is."""
    if not path.exists():
        st.info("No project file yet. Use Guided setup to create one, or `openeap init --nid <NID ID>`.")
        return
    ss, p = st.session_state, Project.load(path)
    with st.sidebar:
        offline = st.checkbox("Offline (no web services)", value=bool(os.environ.get("OPENEAP_OFFLINE")))
        pressed = st.button("Run pipeline", type="primary", help="Works out every stage again, and builds the draft EAP and its maps on them. When something in the project or in the HEC runs has "
                            "changed, OpenEAP does that by itself as soon as you open this page.")
    shown = st.empty()  # its place stays, so that the tabs below keep theirs
    if pressed or "run" not in ss or ss.get("path") != str(path) or ss.get("rests_on") != rests_on(p, path):
        r = Run(p, Path(p.root) / "out", offline=offline)
        run_stages(r, STAGES, narrative=ss.get("narrative", {}), watch=bar_in(shown))
        shown.empty()
        ss.update(run=r, path=str(path), rests_on=rests_on(p, path), signed=len(r.signoffs.records))
    r = ss["run"]
    with st.container():
        busy = job(path, Path(r.outdir), done=False)
    with st.container():
        _left(r, engineer)
    tabs = st.tabs([*NAMES.values(), "Draft EAP", "Maps", "Calculation record"])  # the names stay as they are: Streamlit opens the first tab again when the open one is called something else
    for tab, s in zip(tabs, STAGES):
        with tab:
            _stage(r, s, engineer, lambda: web_longer.box(path, r, busy))
            if s == "hydraulics":
                web_fema.box(path, r, busy)
                web_inputs.box(path, r, busy)
    with tabs[len(STAGES)]:
        _draft(r, bar_in)
    with tabs[len(STAGES) + 1]:
        _maps(r, bar_in)
    with tabs[len(STAGES) + 2]:
        _record(r)


def rests_on(p: Project, path: Path) -> list[tuple[str, int]]:
    """The files that the stages read and that other pages and programs write, with their times. The sign-offs are not among them: this page writes them, and they change no number."""
    root, hec = Path(p.root), Path(p.root) / "out" / "hec"
    models = [x for m in (hec / "hms", hec / "ras" / "model", hec / "ras" / "model_1d") for x in by_hand.mark(m)]  # somebody may change them in HEC's programs
    return [(f.name, f.stat().st_mtime_ns) for f in (path, root / p.research_dir / "facts.json", hec / "hms" / "results.json", hec / "ras" / "openeap_run.json") if f.exists()] + [(n, t) for n, _, t in models]


# ------------------------------------------------------------------ what is left to do


def left(rep: GateReport, log: SignoffLog) -> tuple[list[Check], list[Check], list[str]]:
    """What has to be mended, what somebody has to decide, and the stages it waits for."""
    waits = [c.id.removeprefix(WAITS) for c in rep.failures if c.id.startswith(WAITS)]
    return [c for c in rep.failures if not c.id.startswith(WAITS)], [c for c in rep.needs_signoff() if not log.approved(c.id, c.value)], waits


def _left(r: Run, engineer: str) -> None:
    mend, decide = 0, 0
    top = st.container()
    for col, s in zip(st.columns(len(STAGES)), STAGES):
        rep = r.reports.get(s)
        a, b, waits = left(rep, r.signoffs) if rep else ([], [], [])
        mend, decide = mend + len(a), decide + len(b)
        said = [f"🔴 {len(a)} to mend"] * bool(a) + [f"🔵 {len(b)} to decide"] * bool(b)
        with col.container(border=True):
            st.markdown(f"**{NAMES[s]}**  \n" + ("  \n".join(said) if said else "⚪ not worked out" if rep is None else "⚪ waits" if waits else "🟢 open"))
    with top:
        if not mend and not decide:
            st.success("Nothing is left to mend or to decide." if all(r.gate_open(s) for s in STAGES) else "Nothing is left to mend or to decide in the stages. Press Run pipeline to build the EAP on them.")
            return
        said = [f"{mend} thing{'s' if mend > 1 else ''} to mend"] * bool(mend) + [f"{decide} decision{'s' if decide > 1 else ''} of the engineer"] * bool(decide)
        st.markdown(f"**Before this EAP can be final: {' and '.join(said)}.** The tabs below say which, stage by stage.")
        if decide and not engineer:
            st.caption("Type your name on the left to sign off. OpenEAP writes each decision with your name, the time and your reason into `signoffs.yaml` beside the project.")


# ------------------------------------------------------------------ one stage


def _md(text: str) -> str:
    """A message as it stands: Streamlit would take a dollar sign for a formula and two tildes for a line through the words."""
    return re.sub(r"([$~*])", r"\\\1", text)


def _stage(r: Run, s: str, engineer: str, length: Callable[[], None]) -> None:
    """length: shows how far the study goes, and offers the longer run where the model ends too early."""
    rep, log = r.reports.get(s), r.signoffs
    st.caption(ABOUT[s])
    if rep is None:
        st.write("Not worked out yet.")
        return
    mend, decide, waits = left(rep, log)
    if waits:
        still = [NAMES[x] for x in waits if not r.gate_open(x)]
        st.info(f"This stage waits until {' and '.join([', '.join(still[:-1])] * (len(still) > 1) + still[-1:])} {'are' if len(still) > 1 else 'is'} open: the EAP rests on what is decided there."
                if still else "The stages before this one are open now. Press Run pipeline, and OpenEAP builds the EAP on them.")
    if mend:
        st.subheader("Has to be mended")
        for c in mend:
            with st.expander(f"{DOT[c.status.value]} {_md(c.headline)}", expanded=len(mend) < 3):
                _words(c)
    if decide:
        st.subheader("Needs your decision")
        for c in sorted(decide, key=lambda c: c.status != Status.SIGNOFF):
            with st.expander(f"{DOT[c.status.value]} {_md(c.headline)}"):
                _words(c)
                if c.id == END:
                    length()
                _decision(c, log, engineer)
    if not (mend or decide or waits):
        st.success("This stage is open.")
    _approved([c for c in rep.needs_signoff() if log.approved(c.id, c.value)], log, engineer)
    if any(c.id == END for c in rep.checks) and not any(c.id == END for c in decide):
        with st.expander("How far the study goes down the river"):
            length()
    if rep.checks:
        with st.expander(f"All {len(rep.checks)} checks of this stage"):
            st.caption(LEGEND)
            st.table(pd.DataFrame([{"": DOT[c.status.value], "What OpenEAP found": _md(c.message), "Reference": c.reference, "Signed off by": _by(c, log)} for c in rep.checks]).set_index(""))


def _words(c: Check) -> None:
    text = " ".join(c.message.split())
    st.write(_md(text.removeprefix(c.headline).lstrip(".: ") or text))  # its title stands right above
    if c.reference:
        st.caption(c.reference)
    if c.id.startswith("expert."):
        st.caption("OpenEAP can change this and run the HEC program again: page 2, HEC models." + ("" if c.status == Status.FAIL else " If it is right for this dam as it is, approve it here."))


def _by(c: Check, log: SignoffLog) -> str:
    return (log.get(c.id) or {}).get("engineer", "") if log.approved(c.id, c.value) else ""


def _decision(c: Check, log: SignoffLog, engineer: str) -> None:
    was = log.get(c.id)
    if was and was["decision"] == "reject":
        st.warning(f"Rejected by {_md(who(was))}{': ' + _md(str(was['note'])) if was.get('note') else ''}. It stays open until the project is changed, or somebody approves it.")
    elif was:
        st.info(_md(log.lapsed(c)))
    note = st.text_input("Why (goes into the sign-off)", key=f"n-{c.id}")
    a, b = st.columns(2)
    for col, label, decision in ((a, "Approve", "approve"), (b, "Reject", "reject")):
        if col.button(label, key=f"{decision[0]}-{c.id}", disabled=not engineer):
            log.record(c.id, decision, engineer, note, c.value)
            st.rerun()
    if not engineer:
        st.caption("Type your name on the left to sign off.")


def _approved(done: list[Check], log: SignoffLog, engineer: str) -> None:
    """What was approved, with a way back for a wrong click. Nothing is ever taken out of the record: the withdrawal is one more line in it."""
    if not done:
        return
    with st.expander(f"Approved: {len(done)}"):
        for c in done:
            was, (a, b) = log.get(c.id) or {}, st.columns([5, 1])
            a.markdown(f"{_md(c.headline)}  \n:gray[{_md(who(was))}{': ' + _md(str(was['note'])) if was.get('note') else ''}]")
            if b.button("Take back", key=f"t-{c.id}", disabled=not engineer):
                log.record(c.id, "reject", engineer, "Approval taken back", c.value)
                st.rerun()


# ------------------------------------------------------------------ the draft, its maps and its numbers


def _draft(r: Run, bar_in: Callable) -> None:
    ss, files = st.session_state, r.cache.get("eap_files", {})
    if not files:
        st.write("There is no draft yet.")
    else:
        st.download_button("Download draft EAP (.docx)", Path(files["docx"]).read_bytes(), file_name=Path(files["docx"]).name, type="primary")
        st.caption(f"It lies in {files['docx']}, too. In Word, click into the contents and press F9 to fill in the page numbers. It stays a draft until a Professional Engineer has reviewed and sealed it.")
        if r.cache.get("eap_said"):
            st.info(r.cache["eap_said"])
        if len(r.signoffs.records) != ss.get("signed"):
            st.info("Decisions were made since this draft was built. Press Run pipeline, and its Appendix B lists them.")
        if not r.project.contacts:
            st.info("The notification flowcharts are empty, because nobody to call has been entered yet: Guided setup, Notification contacts.")
        else:
            for f in sorted((r.outdir / "figures").glob("*.png")):
                st.image(str(f), caption=f.stem.replace("flowchart_level", "Notification flowchart, emergency level ").replace("_", " "))
    _writer(r, bar_in)
    from openeap.guide.assistant import claude_status

    if claude_status()[0] and st.button("Ask Claude to draft narrative (purpose, project, response)", help="Not needed: the draft has text of its own in these three sections. Claude needs an account. "
                                        "Every number it writes is held against the calculation record."):
        from openeap.agent import EAPAgent

        with st.spinner("Claude is writing; every number is checked against the calculation record"):
            ag = EAPAgent(r, signoff_callback=lambda *a: {"decision": "deferred"}, project_file=r.project.root and Path(r.project.root) / "project.yaml")
            ss["narrative"] = ag.draft_narrative(printer=lambda s: None)
        st.success("Narrative drafted. Press 'Run pipeline' to rebuild the EAP.")


def _writer(r: Run, bar_in: Callable) -> None:
    """The button for the EAP writer. Nobody sees it who does not have the model."""
    from openeap.eap import writer

    ss = st.session_state
    if said := ss.pop("writer_said", ""):
        st.success(said)
    if not writer.there() or not st.button("Let the EAP writer write the plan's text", help="A small open AI model on this computer. It writes the purpose, the description of the dam, what a failure does downstream, two phone "
                                           "calls and the steps at each problem. Every text is held against the project's numbers, and OpenEAP's own wording stays where a check finds something. 10 to 20 minutes without a graphics card."):
        return
    shown = st.progress(0.0)
    try:
        out = writer.write(r, lambda share, words: shown.progress(share, words))
    except (RuntimeError, OSError) as e:
        st.error(f"The EAP writer stopped: {e}. What it had written is kept, and the button goes on from there.")
        return
    shown.empty()
    room = st.empty()
    run_stages(r, STAGES[-1:], narrative=ss.get("narrative", {}), watch=bar_in(room))
    ss["writer_said"] = "The draft has the new texts. Read them before you approve it." + (f" OpenEAP's own wording stays for: {'; '.join(x for x, _ in out)}." if out else "")
    st.rerun()


def _maps(r: Run, bar_in: Callable) -> None:
    ms, mdir = r.cache.get("maps"), r.outdir / "maps"
    if st.button("Build map sheets now" if not ms else "Rebuild map sheets", help="Uses the HEC-RAS flood limits once HEC-RAS has run, else the screening corridor."):
        from openeap.eap import mapset

        shown = st.empty()
        r.say = Progress(map_steps(r), watch=bar_in(shown))
        try:
            ms = mapset.build_maps(r)
            r.say.end()
        finally:
            r.say = None
        shown.empty()
        r.cache["maps"] = ms
    if not ms or not ms.get("sheets"):
        st.info("No map sheets yet. They are built with the draft EAP, or press the button above.")
        _problems(ms)
        return
    if ms.get("is_screening"):
        st.warning("HEC-RAS has not run yet: the sheets show the screening corridor, not an inundation map.")
    cols, pdfs = st.columns(3), sorted(mdir.glob("inundation_*.pdf"))
    for i, pdf in enumerate(pdfs):
        cols[i % 3].download_button(f"Map sheets: {pdf.stem.removeprefix('inundation_')} (PDF)", pdf.read_bytes(), file_name=pdf.name, key=f"dl-{pdf.name}")
    cols[len(pdfs) % 3].download_button("QGIS project and GIS layers (.zip)", _layers(mdir), file_name="openeap_maps.zip", key="dl-qgis")
    _problems(ms)
    if (web := mdir / "interactive_map.html").exists():
        if hasattr(st, "iframe"):  # Streamlit takes the older way out some day after June 2026
            st.iframe(web, height=720)
        else:
            import streamlit.components.v1 as components

            components.html(web.read_text(encoding="utf-8"), height=720, scrolling=False)
    _impacts(ms.get("impacts"))
    det = [x for x in ms["sheets"] if x.kind == "detail"]
    with st.expander("The map sheet and its scale" if len(det) == 1 else f"The {len(det)} map sheets and their scales"):
        st.dataframe(pd.DataFrame([{"sheet": x.number, "river miles": x.miles, "scale (1 in =)": f"{x.scale:,} ft", "orientation": x.orient, "labeled places": x.labels,
                                    "why this scale": x.why} for x in det]), width="stretch", hide_index=True)
        st.caption("Fix any stretch's scale in project.yaml: mapping: overrides: [{from_rm: 2, to_rm: 4, scale: 200}]")


def _problems(ms: Any) -> None:
    """What did not work, each thing once."""
    if said := (ms or {}).get("problems", []):
        st.warning("  \n".join(["Not everything could be drawn. The flood itself is not touched by this.", *(f"- {_md(x)}" for x in said)]))


def _layers(mdir: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in [mdir / "openeap_maps.qgs", mdir / "interactive_map.html", mdir / "impacted_properties.csv", *sorted((mdir / "layers").glob("*.geojson"))]:
            if f.exists():
                z.write(f, f.relative_to(mdir).as_posix())
    return buf.getvalue()


def _impacts(imp: Any) -> None:
    if imp is None:
        return
    st.markdown(("**In the screening corridor:** " if imp.screening else "**Impacts:** ") + imp.summary() + (f"; {len(imp.review)} long driveways to check" if imp.review else ""))
    if imp.properties:
        from openeap.eap.impacts import where
        from openeap.eap.mapset import case_names

        with st.expander(f"The {len(imp.properties)} numbered properties"):
            st.dataframe(pd.DataFrame([{"no.": x["no"], "property": where(x), "parcel": "; ".join(x["parcels"]),
                                        "effect": "impacted" if x["status"] == "impacted" else "access " + " / ".join(x["why"]),
                                        "which flood": case_names(x["cases"]), "buildings": x["buildings"], "river mile": x["river_mile"], "sheet": x.get("sheets", "")}
                                       for x in imp.properties]), width="stretch", hide_index=True)


def _record(r: Run) -> None:
    short = lambda x: f"{x:,.6g}" if isinstance(x, float) else str(x) if len(str(x)) < 200 else str(x)[:200] + " …"  # noqa: E731
    rows = [{"what": k, "value": short(v["value"]), "unit": v["units"], "how": v["method"], "reference": v["reference"]} for k, v in r.record.values.items()]
    st.caption(f"{len(rows)} numbers that OpenEAP worked out, each with its way and its reference. The whole record is {r.outdir / 'calc_record.json'}. Every number in the draft EAP is held against it.")
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, height=640)


__all__ = ["left", "page", "rests_on"]
