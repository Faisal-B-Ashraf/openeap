"""OpenEAP web UI (Streamlit). Launch with `openeap ui`."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from openeap import DISCLAIMER, __version__
from openeap.pipeline import STAGE_FUNCS, STAGES, Run
from openeap.project import Project

st.set_page_config(page_title="OpenEAP", layout="wide")
st.title("OpenEAP: dam Emergency Action Plan drafting with validation gates")
st.caption(f"v{__version__}. {DISCLAIMER}")

default = os.environ.get("OPENEAP_PROJECT", str(Path.cwd() / "examples" / "lake_needwood" / "project.yaml"))
with st.sidebar:
    path = st.text_input("Project file", default)
    offline = st.checkbox("Offline (no web services)", value=True)
    engineer = st.text_input("Your name for sign-offs (e.g. Jane Doe, PE)")
    run_btn = st.button("Run pipeline", type="primary")
    research_btn = st.button("Research official sources", help="NID, USGS flow path and basin, 3DEP lidar, FEMA flood maps")

if not Path(path).exists():
    st.info("Enter the path to a project.yaml. `openeap init --nid <NID ID>` creates one.")
    st.stop()

if research_btn:
    from openeap.research.collect import collect, derive_proposals

    p = Project.load(path)
    r0 = Run(p, Path(p.root) / "out", offline=False)
    with st.spinner("Querying official sources"):
        msgs: list[str] = []
        collect(p, r0.evidence(), printer=msgs.append)
        derive_proposals(p, r0.evidence())
        r0.evidence().save()
    st.sidebar.write("\n".join(msgs))
    run_btn = True

if run_btn or "run" not in st.session_state or st.session_state.get("path") != path:
    p = Project.load(path)
    r = Run(p, Path(p.root) / "out", offline=offline)
    narrative = st.session_state.get("narrative", {})
    for s in STAGES:
        STAGE_FUNCS[s](r, narrative) if s == "eap" else STAGE_FUNCS[s](r)
    r.save()
    st.session_state.update(run=r, path=path)

r: Run = st.session_state["run"]
log = r.signoffs

cols = st.columns(len(STAGES))
for col, s in zip(cols, STAGES):
    rep = r.reports.get(s)
    ok = rep and rep.is_open(log)
    col.metric(s.capitalize(), "OPEN" if ok else "CLOSED", rep.summary().split(": ")[1] if rep else "")

tabs = st.tabs([s.capitalize() for s in STAGES] + ["Draft EAP", "Calculation record"])
COLORS = {"PASS": "🟢", "WARN": "🟡", "FAIL": "🔴", "SIGNOFF": "🔵", "INFO": "⚪"}

for tab, s in zip(tabs, STAGES):
    with tab:
        rep = r.reports.get(s)
        if not rep:
            st.write("Not run.")
            continue
        df = pd.DataFrame([{"": COLORS[c.status.value], "status": c.status.value, "check": c.id, "finding": c.message,
                            "reference": c.reference,
                            "signed off": (log.get(c.id) or {}).get("engineer", "") if log.approved(c.id, c.value) else ""}
                           for c in rep.checks])
        st.dataframe(df, width="stretch", hide_index=True)
        pending = [c for c in rep.needs_signoff() if not log.approved(c.id, c.value)]
        if pending:
            st.subheader("Needs your decision")
        for c in pending:
            with st.expander(f"{c.status.value}: {c.id}"):
                st.write(c.message)
                if c.reference:
                    st.caption(c.reference)
                note = st.text_input("Note", key=f"n-{c.id}")
                a, b = st.columns(2)
                if a.button("Approve", key=f"a-{c.id}", disabled=not engineer):
                    log.record(c.id, "approve", engineer, note, c.value)
                    st.rerun()
                if b.button("Reject", key=f"r-{c.id}", disabled=not engineer):
                    log.record(c.id, "reject", engineer, note, c.value)
                    st.rerun()
                if not engineer:
                    st.caption("Enter your name in the sidebar to sign off.")

with tabs[len(STAGES)]:
    files = r.cache.get("eap_files", {})
    if files:
        st.download_button("Download draft EAP (.docx)", Path(files["docx"]).read_bytes(), file_name=Path(files["docx"]).name)
        for f in sorted((r.outdir / "figures").glob("*.png")):
            st.image(str(f), caption=f.stem)
    if st.button("Ask Claude to draft narrative (purpose, project, response)"):
        from openeap.agent import EAPAgent

        with st.spinner("Claude is writing; every number is checked against the calculation record"):
            ag = EAPAgent(r, signoff_callback=lambda *a: {"decision": "deferred"})
            st.session_state["narrative"] = ag.draft_narrative(printer=lambda s: None)
        st.success("Narrative drafted. Press 'Run pipeline' to rebuild the EAP.")

with tabs[len(STAGES) + 1]:
    st.json(r.record.values, expanded=False)
