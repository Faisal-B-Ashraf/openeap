"""OpenEAP web UI (Streamlit). Launch with `openeap ui`.

Two pages:
  Guided setup     asks for each input OpenEAP needs, explains why and where it goes, reads the
                   files you have, and says what it will assume or calculate for anything you don't.
  Run and review   runs the gates, takes sign-offs, and builds the draft EAP.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from openeap import DISCLAIMER, __version__
from openeap.guide import engine as E
from openeap.guide.catalog import load_catalog
from openeap.guide.files import FILE_KINDS, extract_text, read_file
from openeap.pipeline import STAGE_FUNCS, STAGES, Run
from openeap.project import Project

st.set_page_config(page_title="OpenEAP", layout="wide")
st.title("OpenEAP: dam Emergency Action Plan drafting with validation gates")
st.caption(f"v{__version__}. {DISCLAIMER}")

default = os.environ.get("OPENEAP_PROJECT", str(Path.cwd() / "mydam" / "project.yaml"))
ss = st.session_state
ss.setdefault("skipped", [])
ss.setdefault("focus", None)
ss.setdefault("chat", [])
ss.setdefault("doc_sugg", [])
ss.setdefault("flash", [])

with st.sidebar:
    page = st.radio("Page", ["1. Guided setup", "2. Run and review"], label_visibility="collapsed")
    path = st.text_input("Project file", default, help="A project.yaml. Guided setup creates one if it does not exist.")
    engineer = st.text_input("Your name for sign-offs (e.g. Jane Doe, PE)")

UPLOAD_TYPES = {"stage_storage": ["csv", "txt", "xlsx"], "outlets": ["csv", "txt", "xlsx"], "downstream": ["csv", "txt", "xlsx"],
                "contacts": ["csv", "txt", "xlsx"], "atlas14": ["csv"], "ras_results": ["zip"],
                "parcels": ["zip", "gpkg", "geojson", "json"]}


def flash(msg: str, kind: str = "success") -> None:
    ss.flash.append((kind, msg))


def show_flash() -> None:
    for kind, msg in ss.flash:
        getattr(st, kind)(msg)
    ss.flash = []


# =============================================================================
# Guided setup
# =============================================================================


def start_new(path: Path) -> None:
    st.subheader("Start a new dam")
    st.write("Tell OpenEAP which dam this is. Everything else is asked for one item at a time.")
    a, b = st.tabs(["I have the NID ID", "The dam has no NID ID"])
    with a:
        nid_id = st.text_input("National Inventory of Dams ID", placeholder="e.g. MD00046",
                               help="Find it by searching the dam name at nid.sec.usace.army.mil")
        if st.button("Start from the NID record", type="primary", disabled=not nid_id):
            try:
                E.Draft.from_nid(path, nid_id.strip().upper()).save()
                flash(f"Started from NID {nid_id}. Values NID provides are recorded with their source.")
                st.rerun()
            except Exception as e:
                st.error(f"Could not read NID {nid_id}: {e}")
    with b:
        name = st.text_input("Dam name")
        c1, c2 = st.columns(2)
        lat = c1.number_input("Latitude of the crest center", value=None, format="%.5f")
        lon = c2.number_input("Longitude (negative in the U.S.)", value=None, format="%.5f")
        if st.button("Start", disabled=not (name and lat is not None and lon is not None)):
            E.Draft.new(path, name, lat, lon).save()
            st.rerun()


def editor_frame(req, value) -> pd.DataFrame:
    if req.kind == "table":
        rows = value or []
        return pd.DataFrame(rows or [[None, None]], columns=["elevation_ft", "storage_acft"])
    rows = []
    for r in value or []:
        rows.append({c: (";".join(map(str, r.get(c))) if isinstance(r.get(c), list) else r.get(c)) for c in req.columns})
    return pd.DataFrame(rows or [{c: None for c in req.columns}], columns=req.columns)


def frame_value(req, df: pd.DataFrame):
    from openeap.guide.terminal import _typed_row

    df = df.dropna(how="all")
    if req.kind == "table":
        return [[float(a), float(b)] for a, b in df[["elevation_ft", "storage_acft"]].itertuples(index=False)]
    out = []
    for rec in df.to_dict("records"):
        row = {k: str(v).strip() for k, v in rec.items() if v is not None and str(v).strip() not in ("", "nan", "None")}
        if row:
            out.append(_typed_row(req.path, row))
    return out


def yes_no_card(draft: E.Draft, q: E.ItemState) -> None:
    """Whether another dam fails too: what the screen found, then two buttons."""
    r = q.req
    with st.container(border=True):
        st.subheader(f"{q.icon} {r.label}")
        st.markdown(r.why)
        (st.warning if q.status == "missing" else st.info)(q.message)
        st.caption(f"What to weigh: {r.get} Screened with NID numbers only; HEC-RAS confirms it. "
                   f"Goes in `{r.path}` in project.yaml.")
        note = st.text_input("Why (goes in the report)", key=f"why-{r.path}")
        a, b, c = st.columns([2, 2, 1])
        for col, label, yes in ((a, "Yes, it fails too", True), (b, "No, it holds", False)):
            kind = "primary" if q.value is yes else "secondary"
            if col.button(label, key=f"{r.path}-{yes}", type=kind, width="stretch"):
                E.answer_cascade(draft, r, yes, note)
                done(draft, f"{r.label} {'Yes' if yes else 'No'}.")
        if c.button("Skip", key=f"skip-{r.path}"):
            ss.skipped.append(r.path)
            ss.focus = None
            st.rerun()


def refresh_flood(draft: E.Draft, states: list[E.ItemState]) -> None:
    """Compute the flood corridor again once every cascade question is answered or skipped, if an answer changes it."""
    if any(s.ask and s.req.kind == "yesno" and s.req.path not in ss.skipped for s in states) or not E.flood_is_stale(draft):
        return
    key = "flood:" + str({k: v.get("include") for k, v in (draft.data.get("cascade_dams") or {}).items()})
    if ss.get(key):  # tried already with these answers
        return
    ss[key] = True
    from openeap.guide.lookup import run_research
    from openeap.research.collect import FLOOD_STEPS

    msgs: list[str] = []
    with st.spinner("Computing the flood corridor again with your cascade decisions, and the places and homes in it"):
        try:
            run_research(draft, printer=msgs.append, only=FLOOD_STEPS)
            flash("The flood corridor now follows your cascade decisions:\n" + "\n".join(msgs), "info")
        except Exception as e:
            flash(f"The flood corridor was not updated ({e}). Click Refresh research when you are online.", "warning")
    st.rerun()


def question_card(draft: E.Draft, q: E.ItemState) -> None:
    r = q.req
    if r.kind == "yesno":
        yes_no_card(draft, q)
        return
    with st.container(border=True):
        st.subheader(f"{q.icon} {r.label}" + (f" ({r.units})" if r.units else ""))
        st.markdown(f"**Why OpenEAP needs it:** {r.why}  \n**Where it goes:** `{r.path}` in project.yaml, used by the "
                    f"{', '.join(r.used_by)} stage{'s' if len(r.used_by) > 1 else ''}.  \n**Where to find it:** {r.get}")
        box = st.warning if q.status in ("missing", "conflict") else st.info
        box(q.message)
        if q.value is not None:
            st.markdown(f"Current value: **{E.fmt(q.value)}**" + (f"  \nSource: {q.source}" if q.source else ""))

        names = []
        if q.suggestions:
            names.append("From official sources")
        if q.value is not None:
            names.append("Keep it")
        if r.kind != "file":
            names.append("Type it")
        if r.files:
            names.append("Upload a file")
        names.append("I don't have it")
        tabs = dict(zip(names, st.tabs(names)))
        key = r.path

        if "From official sources" in tabs:
            with tabs["From official sources"]:
                for i, sg in enumerate(q.suggestions):
                    c1, c2 = st.columns([4, 1])
                    c1.markdown(f"**{E.fmt(sg.value)}** from {sg.source}" + (f"  \n{sg.note}" if sg.note else "")
                                + (f"  \n[{sg.url}]({sg.url})" if sg.url.startswith("http") else ""))
                    if c2.button("Use this", key=f"use-{key}-{i}"):
                        E.accept_suggestion(draft, r, sg)
                        done(draft, f"{r.label} set to {E.fmt(sg.value)} from {sg.source}.")

        if "Keep it" in tabs:
            with tabs["Keep it"]:
                note = st.text_input("Where did it come from? (recorded in the project)", key=f"note-{key}")
                if st.button("Keep the current value", key=f"keep-{key}"):
                    E.keep_value(draft, r, note)
                    done(draft, f"Kept {r.label}.")

        if "Type it" in tabs:
            with tabs["Type it"]:
                raw = None
                if r.kind in ("table", "list"):
                    df = st.data_editor(editor_frame(r, q.value), num_rows="dynamic", key=f"ed-{key}", width="stretch")
                    if r.path == "contacts":
                        st.caption("levels: emergency levels the contact is called for, e.g. 1;2;3. notifies: roles this contact calls, separated by ;")
                elif r.kind == "choice":
                    opts = r.options() or []
                    raw = st.selectbox("Choose", opts, index=opts.index(q.value) if q.value in opts else None, key=f"in-{key}")
                elif r.kind == "multichoice":
                    raw = st.multiselect("Choose", r.options() or [], default=q.value or [], key=f"in-{key}")
                else:
                    raw = st.text_input("Value" + (f" in {r.units}" if r.units else ""), value="" if q.value is None else E.fmt(q.value),
                                        key=f"in-{key}")
                src = st.text_input("Source (optional, e.g. record drawings sheet C-3)", key=f"src-{key}")
                if st.button("Save", key=f"save-{key}", type="primary"):
                    try:
                        v = frame_value(r, df) if r.kind in ("table", "list") else raw
                        E.set_value(draft, r, v, "user: " + (src or "entered in guided setup") + f" ({E.today()})")
                        done(draft, f"Saved {r.label}.")
                    except (ValueError, TypeError) as e:
                        st.error(str(e))

        if "Upload a file" in tabs:
            with tabs["Upload a file"]:
                kind = r.files[0]
                st.caption(FILE_KINDS[kind])
                up = st.file_uploader("File", type=UPLOAD_TYPES.get(kind), key=f"up-{key}")
                if up is not None:
                    res = read_file(kind, up.getvalue(), up.name, draft.root, draft.data.get("dam"))
                    for n in res.notes:
                        st.write("• " + n)
                    for pr in res.problems:
                        st.error(pr)
                    if res.ok:
                        if isinstance(res.value, list):
                            st.dataframe(pd.DataFrame(res.value), width="stretch", hide_index=True)
                        if st.button("Use this file", key=f"usefile-{key}", type="primary"):
                            E.set_value(draft, r, res.value, f"file: {up.name} ({E.today()})")
                            done(draft, f"{r.label} read from {up.name}.")

        with tabs["I don't have it"]:
            fb = r.fallback
            if fb.kind == "none":
                st.error(f"Nothing can stand in for this. {fb.text}".strip())
                if r.get:
                    st.write(f"How to get it: {r.get}")
            elif fb.kind == "compute" and any(draft.get(x) is None for x in fb.requires):
                st.warning(q.message)
            else:
                verb = {"default": "OpenEAP will use", "assume": "OpenEAP will assume", "compute": "OpenEAP will calculate it",
                        "fetch": "OpenEAP will download it"}[fb.kind]
                st.write(f"{verb}: {fb.text}")
                if fb.flagged_by:
                    st.caption(f"The gate report shows this as `{fb.flagged_by}` so the reviewer sees it.")
                if st.button("Go with that", key=f"fb-{key}"):
                    E.accept_fallback(draft, r)
                    done(draft, f"{r.label}: {fb.text}")

        if st.button("Skip for now", key=f"skip-{key}"):
            ss.skipped.append(r.path)
            ss.focus = None
            st.rerun()


def _online(timeout: float = 5.0) -> bool:
    if os.environ.get("OPENEAP_OFFLINE"):
        return False
    import requests

    try:
        requests.head("https://nid.sec.usace.army.mil/", timeout=timeout)
        return True
    except requests.exceptions.SSLError:
        return True  # the server answered; the research client retries with the OS trust store or TLS 1.2
    except Exception:
        return False


def refresh_if_old(draft: E.Draft) -> None:
    """Research logs written by an older OpenEAP miss newer steps (or used the lidar differently):
    refresh them once per session, if the official services can be reached."""
    from openeap.research.collect import COLLECTOR_VERSION

    ev = draft.evidence()
    key = f"refreshed:{draft.path}"
    if ev is None or ev.collector >= COLLECTOR_VERSION or ss.get(key):
        return
    ss[key] = True
    if not _online():
        flash("This research was gathered by an older OpenEAP version. Click Refresh research when you are online.", "warning")
        return
    from openeap.guide.lookup import run_research

    msgs: list[str] = []
    with st.spinner("This research was gathered by an older OpenEAP version; refreshing it from NID, USGS, 3DEP, "
                    "NRCS, MRLC and FEMA"):
        try:
            run_research(draft, printer=msgs.append)
            flash("Research refreshed automatically:\n" + "\n".join(msgs), "info")
        except Exception as e:
            flash(f"Automatic research refresh failed: {e}", "error")


def done(draft: E.Draft, msg: str) -> None:
    draft.save()
    ss.focus = None
    flash(msg)
    st.rerun()


def ai_panel(draft: E.Draft, states: list[E.ItemState], q) -> None:
    from openeap.guide import assistant as A

    st.subheader("AI helper (optional)")
    kind = st.radio("Helper", ["None", "Local open-source model (Ollama)", "Claude"], key="ai_kind",
                    help="Everything works without a helper. A helper reads reports for you and answers questions.")
    provider = None
    if kind.startswith("Local"):
        running, models, msg = A.ollama_status()
        st.caption(msg + " Nothing leaves your computer.")
        if models:
            m = st.selectbox("Model", models, key="ai_model")
            provider = A.OllamaProvider(model=m)
    elif kind == "Claude":
        ok, msg = A.claude_status()
        st.caption(msg)
        if ok:
            try:
                provider = A.ClaudeProvider()
            except Exception as e:
                st.error(str(e))
    else:
        st.caption("Without a helper, use the forms and file uploads. With one, you can drop in an inspection report or "
                   "design report and it pulls out the values, each with the sentence it came from.")
    if provider is None:
        return

    with st.expander("Read values from a document", expanded=True):
        doc = st.file_uploader("Report, drawing notes or letter", type=["pdf", "docx", "txt", "md"], key="doc")
        if doc is not None and st.button("Read it"):
            with st.spinner(f"{provider.name} is reading {doc.name}"):
                try:
                    text = extract_text(doc.getvalue(), doc.name)
                    ex = A.extract_from_document(provider, text, doc.name)
                    ss.doc_sugg = ex.accepted
                    flash(f"Found {len(ex.accepted)} value(s) with matching quotes; {len(ex.rejected)} rejected.", "info")
                except Exception as e:
                    flash(f"Could not read the document: {e}", "error")
            st.rerun()
        cat = load_catalog()
        for i, sg in enumerate(list(ss.doc_sugg)):
            r = cat.get(sg.path)
            st.markdown(f"**{r.label}: {E.fmt(sg.value)}** {r.units}  \n_\"{sg.quote}\"_ ({sg.source})")
            c1, c2 = st.columns(2)
            if c1.button("Use", key=f"dsu-{i}"):
                E.accept_suggestion(draft, r, sg)
                ss.doc_sugg.pop(i)
                done(draft, f"{r.label} set from {sg.source}.")
            if c2.button("Ignore", key=f"dsi-{i}"):
                ss.doc_sugg.pop(i)
                st.rerun()

    st.markdown("**Ask about any input**")
    for who, txt in ss.chat[-8:]:
        st.chat_message("user" if who == "Engineer" else "assistant").write(txt)
    msg = st.chat_input("e.g. Where do I find the PMP depth? / The spillway crest is at 352.0 ft")
    if msg:
        try:
            rep = A.chat(provider, msg, states, q, ss.chat)
            ss.chat += [("Engineer", msg), ("Helper", rep.reply)]
            ss.chat_sugg = rep.suggestions
        except Exception as e:
            ss.chat += [("Engineer", msg), ("Helper", f"(helper error: {e})")]
        st.rerun()
    cat = load_catalog()
    for i, sg in enumerate(ss.get("chat_sugg", [])):
        r = cat.get(sg.path)
        if st.button(f"Set {r.label} = {E.fmt(sg.value)}", key=f"cs-{i}"):
            E.accept_suggestion(draft, r, sg)
            ss.chat_sugg = []
            done(draft, f"{r.label} set from your message.")


def setup_page(path: Path) -> None:
    st.header("Guided setup")
    st.write("OpenEAP asks for each input it needs, says why and where it goes, reads the files you have, and tells you "
             "what it will assume or calculate for anything you don't have. Every answer is saved with its source.")
    show_flash()
    if not path.exists():
        start_new(path)
        return
    draft = E.Draft.load(path)
    cat = load_catalog()
    refresh_if_old(draft)
    before = copy.deepcopy(draft.data)
    filled = E.autofill(draft, cat)
    if draft.data != before:
        draft.save()
    if filled:
        flash("Filled in automatically from official sources (each recorded with its source; change any of them "
              "under All inputs):\n" + "\n".join(f"- {x}" for x in filled), "info")
        st.rerun()
    states = E.assess(draft, cat)
    refresh_flood(draft, states)
    n, m = E.progress(states)
    st.progress(n / max(m, 1), text=f"{n} of {m} required and recommended inputs settled")
    ready = E.readiness(states)
    stop = next((s for s in E.STAGE_ORDER if ready[s]), None)
    if stop is None:
        st.success("Everything needed to run is in. Go to Run and review.")
    else:
        st.info(f"The pipeline would stop at the {stop} stage until these are provided: "
                + ", ".join(s.req.label for s in ready[stop]))

    ev = draft.evidence()
    c1, c2 = st.columns([3, 1])
    if ev is None:
        c1.write("**Look the dam up first.** OpenEAP queries the National Inventory of Dams, USGS flow paths and basin, "
                 "3DEP lidar and FEMA flood maps for this location and offers what it finds, each with its source.")
    else:
        c1.caption(f"Official-source research: {len(ev.facts)} cited facts in {ev.path}.")
    if c2.button("Look up official sources" if ev is None else "Refresh research", type="primary" if ev is None else "secondary"):
        from openeap.guide.lookup import run_research

        msgs: list[str] = []
        with st.spinner("Querying NID, USGS NLDI, USGS 3DEP and FEMA NFHL"):
            try:
                run_research(draft, printer=msgs.append)
                flash("Research done:\n" + "\n".join(msgs), "info")
            except Exception as e:
                flash(f"Research failed: {e}", "error")
        st.rerun()

    left, right = st.columns([3, 2], gap="large")
    with left:
        q = None
        if ss.focus:
            q = next((s for s in states if s.req.path == ss.focus), None)
        q = q or E.next_question(states, tuple(ss.skipped))
        if q is None:
            st.success("Nothing left to ask." + (" Some items were skipped; open them below." if ss.skipped else ""))
        else:
            question_card(draft, q)

        st.markdown("#### All inputs")
        for g in cat.groups:
            items = [s for s in states if s.req.group == g and s.status != "not_needed"]
            if not items:
                continue
            with st.expander(f"{g}  " + "".join(s.icon for s in items)):
                for s in items:
                    a, b = st.columns([5, 1])
                    val = E.fmt(s.value) if s.value is not None else s.message
                    a.markdown(f"{s.icon} **{s.req.label}**: {val}" + (f"  \n<small>{s.source}</small>" if s.source else ""),
                               unsafe_allow_html=True)
                    if b.button("Change", key=f"chg-{s.req.path}"):
                        ss.focus = s.req.path
                        st.rerun()
        st.caption(" ".join(f"{v} {k.replace('_', ' ')}" for k, v in E.ICONS.items()))
    with right:
        ai_panel(draft, states, q)


# =============================================================================
# Run and review
# =============================================================================


def review_page(path: Path) -> None:
    if not path.exists():
        st.info("No project file yet. Use Guided setup to create one, or `openeap init --nid <NID ID>`.")
        return
    try:
        Project.load(path)
    except Exception as e:
        st.warning(f"The project is not complete yet; finish Guided setup first.\n\n{e}")
        return
    with st.sidebar:
        offline = st.checkbox("Offline (no web services)", value=False)
        run_btn = st.button("Run pipeline", type="primary")

    if run_btn or "run" not in ss or ss.get("path") != str(path):
        p = Project.load(path)
        r = Run(p, Path(p.root) / "out", offline=offline)
        narrative = ss.get("narrative", {})
        for s in STAGES:
            STAGE_FUNCS[s](r, narrative) if s == "eap" else STAGE_FUNCS[s](r)
        r.save()
        ss.update(run=r, path=str(path))

    r: Run = ss["run"]
    log = r.signoffs
    cols = st.columns(len(STAGES))
    for col, s in zip(cols, STAGES):
        rep = r.reports.get(s)
        ok = rep and rep.is_open(log)
        col.metric(s.capitalize(), "OPEN" if ok else "CLOSED", rep.summary().split(": ")[1] if rep else "")

    tabs = st.tabs([s.capitalize() for s in STAGES] + ["Draft EAP", "Maps", "Calculation record"])
    colors = {"PASS": "🟢", "WARN": "🟡", "FAIL": "🔴", "SIGNOFF": "🔵", "INFO": "⚪"}
    for tab, s in zip(tabs, STAGES):
        with tab:
            rep = r.reports.get(s)
            if not rep:
                st.write("Not run.")
                continue
            df = pd.DataFrame([{"": colors[c.status.value], "status": c.status.value, "check": c.id, "finding": c.message,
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
                ss["narrative"] = ag.draft_narrative(printer=lambda s: None)
            st.success("Narrative drafted. Press 'Run pipeline' to rebuild the EAP.")

    with tabs[len(STAGES) + 1]:
        maps_tab(r)

    with tabs[len(STAGES) + 2]:
        st.json(r.record.values, expanded=False)


def maps_tab(r: Run) -> None:
    import io
    import zipfile

    import streamlit.components.v1 as components

    ms = r.cache.get("maps")
    mdir = r.outdir / "maps"
    if st.button("Build map sheets now" if not ms else "Rebuild map sheets",
                 help="Uses the HEC-RAS inundation boundaries when imported, else the screening corridor."):
        from openeap.eap import mapset

        with st.spinner("Drawing the sheets on aerial imagery (the first build downloads the imagery)"):
            ms = mapset.build_maps(r)
        r.cache["maps"] = ms
    if not ms or not ms.get("sheets"):
        st.info("No map sheets yet. They are built with the draft EAP, or press the button above.")
        for pr in (ms or {}).get("problems", []):
            st.warning(pr)
        return
    if ms.get("is_screening"):
        st.warning("HEC-RAS results are not imported yet: the sheets show the screening corridor, not an inundation map.")
    det = [x for x in ms["sheets"] if x.kind == "detail"]
    st.dataframe(pd.DataFrame([{"sheet": x.number, "river miles": f"{x.rm_from:g} to {x.rm_to:g}",
                                "scale (1 in =)": f"{x.scale:,} ft", "orientation": x.orient, "labeled places": x.labels,
                                "why this scale": x.why} for x in det]), width="stretch", hide_index=True)
    st.caption("Fix any stretch's scale in project.yaml: mapping: overrides: [{from_rm: 2, to_rm: 4, scale: 200}]")
    imp = ms.get("impacts")
    if imp is not None:
        st.markdown(("**In the screening corridor:** " if imp.screening else "**Impacts:** ") + imp.summary()
                    + (f"; {len(imp.review)} long driveways to check" if imp.review else ""))
        if imp.properties:
            from openeap.eap.impacts import where
            from openeap.eap.mapset import case_names

            with st.expander(f"The {len(imp.properties)} numbered properties"):
                st.dataframe(pd.DataFrame([{"no.": x["no"], "property": where(x), "parcel": "; ".join(x["parcels"]),
                                            "effect": "impacted" if x["status"] == "impacted" else "access " + " / ".join(x["why"]),
                                            "which flood": case_names(x["cases"]), "buildings": x["buildings"],
                                            "river mile": x["river_mile"], "sheet": x.get("sheets", "")}
                                           for x in imp.properties]), width="stretch", hide_index=True)
    cols = st.columns(3)
    for i, pdf in enumerate(sorted(mdir.glob("inundation_*.pdf"))):
        cols[i % 3].download_button(f"Map sheets: {pdf.stem.removeprefix('inundation_')} (PDF)", pdf.read_bytes(),
                                    file_name=pdf.name, key=f"dl-{pdf.name}")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in [mdir / "openeap_maps.qgs", mdir / "interactive_map.html", mdir / "impacted_properties.csv", *sorted((mdir / "layers").glob("*.geojson"))]:
            if f.exists():
                z.write(f, f.relative_to(mdir).as_posix())
    cols[2].download_button("QGIS project and GIS layers (.zip)", buf.getvalue(), file_name="openeap_maps.zip", key="dl-qgis")
    for pr in ms.get("problems", []):
        st.caption(f"Note: {pr}")
    web = mdir / "interactive_map.html"
    if web.exists():
        components.html(web.read_text(encoding="utf-8"), height=720, scrolling=False)


if page.startswith("1"):
    setup_page(Path(path))
else:
    review_page(Path(path))
