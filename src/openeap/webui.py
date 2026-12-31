"""OpenEAP web UI (Streamlit). Launch with `openeap ui`.

Three pages, and one beside them:
  Guided setup     asks for each input OpenEAP needs, explains why and where it goes, reads the
                   files you have, and says what it will assume or calculate for anything you don't.
  HEC models       every HEC-HMS and HEC-RAS variable with OpenEAP's suggestion and its reason; change
                   any of them, then OpenEAP runs both programs.
  Run and review   runs the gates, takes sign-offs, and builds the draft EAP.
  Check a model made elsewhere   looks over a HEC-HMS project or a HEC-RAS result that OpenEAP did not make.
"""

from __future__ import annotations

import contextlib
import copy
import itertools
import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Optional

import streamlit as st

from openeap import DISCLAIMER, __version__

st.set_page_config(page_title="OpenEAP", layout="wide")
st.title("OpenEAP: dam Emergency Action Plan drafting, checked at every stage")
st.caption(f"v{__version__}. {DISCLAIMER}")
with st.spinner("OpenEAP is starting. Loading its parts takes a while the first time."):  # else the page stays white meanwhile
    import pandas as pd

    from openeap import mistakes, net, web_advisor, web_dams, web_doctor, web_longer, web_others, web_review, web_roads
    from openeap.guide import engine as E
    from openeap.guide import lookup
    from openeap.guide import place as P
    from openeap.guide.catalog import load_catalog
    from openeap.guide.files import FILE_KINDS, extract_text, read_file
    from openeap.hec import selftest, timing
    from openeap.hec import session as HS
    from openeap.hec import settings as HV
    from openeap.hec.hms_model import HecError
    from openeap.hec.programs import find_hms, find_ras
    from openeap.hec.roads import GROUP as ROADS
    from openeap.pipeline import Run
    from openeap.plain import Said, Unreadable, read_typed, slip_of_place
    from openeap.progress import about, spent, total, words
    from openeap.project import Project
    from openeap.research import gaps
    from openeap.states import beyond

OWN = Path(os.environ.get("OPENEAP_PROJECT") or Path.cwd() / "mydam" / "project.yaml").absolute()
DAMS = OWN.parent.parent  # each dam has a folder of its own in it
NEW, ELSEWHERE = "A new dam", "A project file somewhere else"
ss = st.session_state


@st.cache_data(show_spinner=False, max_entries=1000)
def dam_in(file: str, changed: float) -> str:
    """What the list calls this project: the name of its dam, and its folder where that says something else. Nothing when the file is no project of OpenEAP. changed: read it again when that is new."""
    folder = Path(file).parent.name
    try:
        p = read_typed(file)
        if (p.get("project") or {}).get("name") == selftest.NAME or "dam" not in p:
            return ""
        name = str(p["dam"]["name"] or folder)
    except (Unreadable, KeyError, TypeError):  # a slip in the file, which the page names once it is chosen
        return folder
    except (OSError, AttributeError, ValueError):
        return ""
    return name if name == folder else f"{name} ({folder})"


def dams_here() -> dict[str, tuple[str, float]]:
    """{project file: (what to call it, when it was changed)} of the project OpenEAP was started with and of those in the folders beside it."""
    files, seen, out = [OWN], set(), {}
    with contextlib.suppress(OSError), os.scandir(DAMS) as folders:
        files += [Path(f.path) / "project.yaml" for f in itertools.islice(folders, 1000)]
    for f in files:
        with contextlib.suppress(OSError):
            s = f.stat()
            if (s.st_dev, s.st_ino) not in seen and (name := dam_in(str(f), s.st_mtime)):  # on Windows the same file can be written in two ways
                seen.add((s.st_dev, s.st_ino))
                out[str(f)] = name, s.st_mtime
    return out


def choose_dam() -> Path:
    """The dams to choose from, and a way to begin another one. Returns the project file, which a new dam does not have yet."""
    dams, given = dams_here(), "OPENEAP_PROJECT" in os.environ
    if "go_to" in ss:  # a dam that was just begun
        ss["dam"] = ss.pop("go_to")
    if ss.get("dam") not in (*dams, NEW, ELSEWHERE):
        ss["dam"] = str(OWN) if str(OWN) in dams and given else ELSEWHERE if given else max(dams, key=lambda f: dams[f][1]) if dams else NEW
    which = st.selectbox("Dam", [*sorted(dams, key=lambda f: dams[f][0].lower()), NEW, ELSEWHERE], key="dam", format_func=lambda f: dams[f][0] if f in dams else f)
    if which == ELSEWHERE:
        file = Path(st.text_input("Project file", str(OWN), help="A project.yaml. Guided setup creates one if it does not exist."))
    else:
        file = DAMS / NEW / "project.yaml" if which == NEW else Path(which)
        st.caption(f"Kept in {file.parent}" if which != NEW else f"It gets a folder of its own in {DAMS}")
    if ss.get("at") not in (None, str(file)):  # what was typed, found or drafted for one dam is not for the next one
        for k in [k for k in ss if k not in ("dam", "flash", "page_shown")]:
            del ss[k]
    ss["at"] = str(file)
    return file


def folder_for(name: str) -> str:
    """The name of a dam's folder, in plain letters: HEC-RAS can't read every other one."""
    return re.sub(r"[^A-Za-z0-9]+", "-", unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()).strip("-")[:40] or "dam"


def begun(file: Path) -> None:
    """Go on with the project that was just begun or found."""
    if ss.get("dam") == NEW:
        ss["go_to"] = str(file)
    st.rerun()


with st.sidebar:
    page = st.radio("Page", ["1. Guided setup", "2. HEC models", "3. Run and review", "Check a model made elsewhere"], label_visibility="collapsed")
    path = choose_dam()
    engineer = st.text_input("Your name for sign-offs (e.g. Jane Doe, PE)")

ss.setdefault("skipped", [])
ss.setdefault("focus", None)  # the input opened with Back or Change; else the first open question
ss.setdefault("typed", {})  # what stands in a question's boxes and is not saved yet, by input
ss.setdefault("card", None)  # the question on the page
ss.setdefault("chat", [])
ss.setdefault("doc_sugg", [])
ss.setdefault("flash", [])

UPLOAD_TYPES = {"stage_storage": ["csv", "txt", "xlsx"], "outlets": ["csv", "txt", "xlsx"], "downstream": ["csv", "txt", "xlsx"],
                "contacts": ["csv", "txt", "xlsx"], "atlas14": ["csv"], "ras_results": ["zip"],
                "parcels": ["zip", "gpkg", "geojson", "json"]}


def flash(msg: str, kind: str = "success") -> None:
    ss.flash.append((kind, msg))


def show_flash() -> None:
    """What the last action said. It has one place on the page, also when there is nothing to say: Streamlit knows a row of tabs by its place, and opens the first one again when something above it
    comes or goes. An answer in step 2 then threw its user back to step 1."""
    with st.container():
        for kind, msg in ss.flash:
            getattr(st, kind)(msg)
    ss.flash = []


# =============================================================================
# Guided setup
# =============================================================================


def programs_box(short: bool = False) -> dict:
    """Whether HEC-HMS and HEC-RAS are on this computer, and where to get them."""
    progs = {"hms": find_hms(), "ras": find_ras()}
    ok = all(p.usable for p in progs.values())
    if short and ok:
        st.caption("Installed on this computer: " + ", ".join(f"{p.name} {p.version}" for p in progs.values()) + ".")
        with st.container():  # it has its own place, whether there is something in it or not (show_flash)
            test_box(progs)
        return progs
    with st.container(border=True):
        st.markdown(f"**You need HEC-HMS and HEC-RAS on this computer.** {HS.INTRO}")
        for col, p in zip(st.columns(2), progs.values()):
            if p.usable:
                col.success(p.message())
            else:
                col.error(p.message())
                col.link_button(f"Download {p.name} (official USACE page)", p.url)
        if not ok:
            st.caption("Install what is missing, then reload this page. You can fill in Guided setup meanwhile.")
        else:
            test_box(progs)
    return progs


def test_box(progs: dict) -> None:
    """The self-test for somebody without a terminal: offered as long as OpenEAP has not run both programs here, then how far it is, and what came of it."""
    folder, both = selftest.here(), list(progs.values())
    now = HS.state(folder / "out")
    if now["running"]:
        follow(folder / "out", "The test of HEC-HMS and HEC-RAS")
        return
    if now["ok"] is False:
        st.error(f"The test of HEC-HMS and HEC-RAS did not finish. {now['error']}")
    elif why := selftest.untried(both, ""):
        st.write(f"{why} Try both at a small dam whose floods are known, before a study depends on them. That takes 10 to 25 minutes on most computers. You can go on with the setup meanwhile.")
    else:
        ran = selftest.outcome(folder, both)
        if ran and all(x["same"] for x in ran):
            st.caption("The test gave the floods of OpenEAP's lab, in " + " and in ".join(x["name"] for x in ran) + ". Both programs do what they should.")
        elif ran:
            st.warning("The test gave other floods than OpenEAP's lab.  \n" + "  \n".join(x["said"] for x in ran))
            with st.expander("The floods of the test"):
                st.code("\n\n".join(f"{x['name']}\n{x['table']}" for x in ran), language=None)
                st.write(f"Open an issue at {mistakes.ISSUES} with the file `{folder / selftest.RESULT}`. It holds the versions, the times and the floods, and nothing about you or your projects.")
        return
    a, b, _ = st.columns([2, 1, 3])
    if a.button("Try HEC-HMS and HEC-RAS", key="test-go"):
        HS.start_test(folder)
        st.rerun()
    if now["ok"] is False and b.button("Not now", key="test-away"):
        HS.forget(folder / "out")
        st.rerun()


def start_new(path: Path) -> None:
    """Which dam it is. path: where its project file goes. A new one from the list gets a folder named after the dam."""
    new = ss.get("dam") == NEW
    programs_box()
    st.subheader("Start a new dam")
    st.write("Tell OpenEAP which dam this is. Everything else is asked for one item at a time.")
    a, b = st.tabs(["I have the NID ID", "The dam has no NID ID"])
    with a:
        nid_id = st.text_input("National Inventory of Dams ID", placeholder="e.g. MD00046",
                               help="Find it by searching the dam name at nid.sec.usace.army.mil")
        if st.button("Start from the NID record", type="primary", disabled=not nid_id):
            nid_id = nid_id.strip().upper()
            file = DAMS / folder_for(nid_id) / "project.yaml" if new else path
            if file.exists():
                flash(f"{nid_id} is on your list already. Here it is.")
                begun(file)
            try:
                E.Draft.from_nid(file, nid_id).save()
                flash(f"Started from NID {nid_id}. Values NID provides are recorded with their source.")
                begun(file)
            except Exception as e:
                st.error(net.in_words(e))
    with b:
        name = st.text_input("Dam name")
        c1, c2 = st.columns(2)
        lat = c1.number_input("Latitude of the crest center", value=None, format="%.5f")
        lon = c2.number_input("Longitude (negative in the U.S.)", value=None, format="%.5f")
        if st.button("Start", disabled=not (name and lat is not None and lon is not None)):
            if says := slip_of_place(lat, lon):
                st.error(f"{says}.")
                return
            names = (folder_for(name) + (f"-{n}" if n > 1 else "") for n in itertools.count(1))
            file = next(f for x in names if not (f := DAMS / x / "project.yaml").exists()) if new else path  # two dams can have the same name
            E.Draft.new(file, name, lat, lon).save()
            begun(file)


# what stands over the columns of the spillways, and what a touch of it shows
SPILLWAY_COLUMNS = {
    "name": ("Name", "For example principal spillway, emergency spillway or gated spillway"),
    "crest_elev_ft": ("Crest (ft)", "The level at which water begins to run out, on the project's datum. For gates the level that they hold, mostly the normal pool, not their sill"),
    "length_ft": ("Length (ft)", "Along the crest of an open weir or channel. Leave it empty for a pipe and for gates"),
    "coefficient": ("Weir coefficient", "3.0 for a broad earth or concrete spillway, about 3.9 for an ogee crest"),
    "flow_at_top_cfs": ("Flow at the top of the dam (cfs)", "Only for a pipe and for gates: what they let out with the water at the top of the dam. The length follows from it"),
}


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


def trail(draft: E.Draft, states: list[E.ItemState]) -> E.Trail:
    """The questions answered so far, for Back. A new window starts from the answers in the project file."""
    if ss.get("trail_of") != str(draft.path):
        ss.trail_of, ss.trail = str(draft.path), E.Trail(E.answered(states))
        ss.skipped, ss.typed, ss.card, ss.focus = [], {}, None, None
    return ss.trail


def typed_before(q: E.ItemState) -> dict:
    """What was typed for this question when it was last on the page, unless its value has changed since. It is read once
    each time the question comes up: new starting values would reset the boxes while someone types."""
    if ss.card != q.req.path:
        old = ss.typed.get(q.req.path)
        ss.card, ss.start = q.req.path, old[1] if old and old[0] == E.fmt(q.value) else {}
    return ss.start


def keep_typed(q: E.ItemState, **boxes) -> None:
    ss.typed[q.req.path] = (E.fmt(q.value), {k: v for k, v in boxes.items() if v is not None})


def leave_card(path: str = "", passed: bool = False) -> None:
    """The question goes off the page. When it was answered, skipped or left as it is, the first open question comes next."""
    if passed and "trail" in ss:
        ss.trail.passed(path)
    ss.focus = ss.card = None


def from_list() -> bool:
    """The question was opened with Change under All inputs, not with Back."""
    return bool(ss.focus) and ss.trail.at is None


def back_button(draft: E.Draft, states: list[E.ItemState], shown: str = "") -> None:
    t = trail(draft, states)
    before = None if from_list() else t.previous(states, shown)
    tip = "Back to the question you were at" if from_list() else f"Back to: {before.req.label}" if before else "This is the first question"
    if st.button("← Back", key=f"back-{shown}", disabled=not (from_list() or before), help=tip):
        leave_card()
        if before:
            ss.focus = t.back(states, shown)
        st.rerun()


def onward_button(q: E.ItemState) -> None:
    """Go on without an answer (it is asked again another day), or without changing the one there is."""
    if q.ask:
        if st.button("Skip for now", key=f"skip-{q.req.path}"):
            if q.req.path not in ss.skipped:
                ss.skipped.append(q.req.path)
            leave_card(q.req.path, passed=True)
            st.rerun()
    elif st.button("Leave it as it is", key=f"leave-{q.req.path}"):
        ss.typed.pop(q.req.path, None)
        leave_card(q.req.path, passed=not from_list())
        st.rerun()


def buttons_card(draft: E.Draft, q: E.ItemState, states: list[E.ItemState]) -> None:
    """A question with one button per answer: whether another dam fails too, or which place is the dam."""
    r = q.req
    was = typed_before(q)
    with st.container(border=True):
        back_button(draft, states, r.path)
        st.subheader(f"{q.icon} {r.label}")
        st.markdown(r.why)
        photo = draft.root / draft.data.get("research_dir", "research") / P.PICTURE
        if r.path == P.PATH and photo.exists():
            st.image(str(photo), width=640)
        (st.warning if q.ask else st.info)(q.message)
        more = " Screened with NID numbers only; HEC-RAS confirms it." if r.kind == "yesno" else ""
        st.caption(f"What to weigh: {r.get}{more} Goes in `{r.path}` in project.yaml.")
        note = st.text_input("Why (goes in the report)", value=was.get("why", E.note_of(draft, r)), key=f"why-{r.path}")
        keep_typed(q, why=note)
        now = {True: 0, False: 1}.get(q.value) if r.kind == "yesno" else r.choices.index(q.value) if q.value in r.choices else None
        for i, (col, label) in enumerate(zip(st.columns(len(r.choices)), r.choices)):
            if col.button(label, key=f"{r.path}-{i}", type="primary" if i == now else "secondary", width="stretch"):
                E.answer_pick(draft, r, i, note)
                done(draft, f"{r.label} {label}.", r.path)
        onward_button(q)


def refresh_place(draft: E.Draft) -> None:
    """Look everything up again when another place was chosen for the dam than the one the research went by."""
    at = f"place:{draft.path}:{draft.get('dam.latitude')}:{draft.get('dam.longitude')}"
    if ss.get("place_tried") == at or not P.stale(draft):
        return
    ss.place_tried = at
    look_up(draft, "Looking everything up again at the place you chose for the dam", "Everything is looked up again at the place that you chose.", "Not looked up again")


def refresh_flood(draft: E.Draft, states: list[E.ItemState]) -> None:
    """Compute the flood corridor again once every cascade question is answered or skipped, if an answer changes it."""
    if E.flood_waits(states, ss.skipped) or not E.flood_is_stale(draft):
        return
    key = "flood:" + str(({k: {x: y for x, y in v.items() if x != "note"} for k, v in (draft.data.get("cascade_dams") or {}).items()}, *(draft.get(f"dam.{k}") for k in ("height_ft", "max_storage_acft", "normal_storage_acft"))))
    if ss.get("flood_tried") == key:  # tried just now with these answers
        return
    ss.flood_tried = key
    from openeap.research.collect import FLOOD_STEPS

    look_up(draft, "Computing the flood corridor with your answers, and the places and homes in it", "The flood corridor follows your answers now.", "The flood corridor was not updated", FLOOD_STEPS)


def question_card(draft: E.Draft, q: E.ItemState, states: list[E.ItemState]) -> None:
    r = q.req
    if r.kind in ("yesno", "pick"):
        buttons_card(draft, q, states)
        return
    was = typed_before(q)
    with st.container(border=True):
        back_button(draft, states, r.path)
        st.subheader(f"{q.icon} {r.label}" + (f" ({r.units})" if r.units else ""))
        st.markdown(f"**Why OpenEAP needs it:** {r.why}  \n**Where it goes:** `{r.path}` in project.yaml, used by the "
                    f"{', '.join(r.used_by)} stage{'s' if len(r.used_by) > 1 else ''}.  \n**Where to find it:** {r.get}")
        box = st.warning if q.status in ("missing", "conflict") else st.info
        box(q.message)
        if q.value is not None:
            st.markdown(f"Current value: **{E.fmt(q.value)}**" + (f"  \nSource: {q.source}" if q.source else ""))

        names, offered = [], {"computed": "What the other numbers give", "measured": "What the lidar shows"}.get(q.suggestions[0].origin if q.suggestions else "", "From official sources")
        if q.suggestions:
            names.append(offered)
        if q.value is not None:
            names.append("Keep it")
        if r.kind != "file":
            names.append("Type it")
        if r.files:
            names.append("Upload a file")
        names.append("I don't have it")
        if q.status == "done" and "Type it" in names:  # answered before: the answer first, in its box
            names = ["Type it"] + [n for n in names if n not in ("Type it", "Keep it")]
        tabs = dict(zip(names, st.tabs(names)))
        key = r.path

        if offered in tabs:
            with tabs[offered]:
                for i, sg in enumerate(q.suggestions):
                    c1, c2 = st.columns([4, 1])
                    c1.markdown(f"**{E.fmt(sg.value)}** from {sg.source}" + (f"  \n{sg.note}" if sg.note else "")
                                + (f"  \n[{'The place on an aerial photo' if sg.origin == 'measured' else sg.url}]({sg.url})" if sg.url.startswith("http") else ""))
                    if c2.button("Use this", key=f"use-{key}-{i}"):
                        E.accept_suggestion(draft, r, sg)
                        done(draft, f"{r.label} set to {E.fmt(sg.value)} from {sg.source}.", r.path)

        if "Keep it" in tabs:
            with tabs["Keep it"]:
                note = st.text_input("Where did it come from? (recorded in the project)", key=f"note-{key}")
                if st.button("Keep the current value", key=f"keep-{key}"):
                    E.keep_value(draft, r, note)
                    done(draft, f"Kept {r.label}.", r.path)

        if "Type it" in tabs:
            with tabs["Type it"]:
                raw = df = None
                if r.kind in ("table", "list"):
                    heads = {k: st.column_config.Column(label, help=says) for k, (label, says) in SPILLWAY_COLUMNS.items()} if r.path == "dam.outlets" else None
                    df = st.data_editor(was.get("rows", editor_frame(r, q.value)), num_rows="dynamic", key=f"ed-{key}", width="stretch", column_config=heads)
                    if r.path == "contacts":
                        st.caption("levels: emergency levels the contact is called for, e.g. 1;2;3. notifies: roles this contact calls, separated by ;")
                elif r.kind == "choice":
                    opts = r.options() or []
                    first = was.get("value", q.value)
                    raw = st.selectbox("Choose", opts, index=opts.index(first) if first in opts else None, key=f"in-{key}")
                elif r.kind == "multichoice":
                    raw = st.multiselect("Choose", r.options() or [], default=was.get("value", q.value or []), key=f"in-{key}")
                else:
                    raw = st.text_input(f"Value{E.in_units(r)}", value=was.get("value", "" if q.value is None else E.fmt(q.value)), key=f"in-{key}")
                src = st.text_input("Source (optional, e.g. record drawings sheet C-3)", value=was.get("source", E.typed_source(q.source)),
                                    key=f"src-{key}")
                keep_typed(q, value=raw, rows=df, source=src)
                if st.button("Save", key=f"save-{key}", type="primary"):
                    try:
                        v = frame_value(r, df) if r.kind in ("table", "list") else raw
                        E.set_value(draft, r, v, "user: " + (src or "entered in guided setup") + f" ({E.today()})")
                        done(draft, f"Saved {r.label}.", r.path)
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
                            done(draft, f"{r.label} read from {up.name}.", r.path)

        with tabs["I don't have it"]:
            fb = r.fallback
            if not E.stand_in(q, draft):
                st.error(f"Nothing can stand in for this. {fb.text if fb.kind == 'none' else ''}".strip())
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
                    done(draft, f"{r.label}: {fb.text}", r.path)

        onward_button(q)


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
    look_up(draft, "This research was gathered by an older OpenEAP version; refreshing it from NID, USGS, 3DEP, NRCS, MRLC and FEMA", "The research of the older version is brought up to date.", "The research was not refreshed")


def done(draft: E.Draft, msg: str, path: str) -> None:
    """Save the answer to an input, and go on when it is the question on the page."""
    draft.save()
    ss.typed.pop(path, None)
    ss.skipped = [p for p in ss.skipped if p != path]
    if path == ss.card:
        leave_card(path, passed=True)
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
                done(draft, f"{r.label} set from {sg.source}.", r.path)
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
            done(draft, f"{r.label} set from your message.", r.path)


def setup_page(path: Path) -> None:
    st.header("Guided setup")
    st.write("OpenEAP asks for each input it needs, says why and where it goes, reads the files you have, and tells you "
             "what it will assume or calculate for anything you don't have. Every answer is saved with its source.")
    top = st.container()  # what the last action said stands here. It is written further down, because each of the next steps can start the page anew, and it would be gone
    if not path.exists():
        with top:
            show_flash()
        start_new(path)
        return
    programs_box(short=True)
    looking_up(path)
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
    if beyond(draft.get("dam.state")):
        st.warning(beyond(draft.get("dam.state")))
    states = E.assess(draft, cat)
    refresh_place(draft)
    refresh_flood(draft, states)
    with top:
        show_flash()
    n, m = E.progress(states)
    st.progress(n / max(m, 1), text=f"{n} of {m} required and recommended inputs settled")
    ready = E.readiness(states)
    stop = next((s for s in E.STAGE_ORDER if ready[s]), None)
    if stop is None:
        st.success("Everything needed is in. Go to HEC models to look over and run HEC-HMS and HEC-RAS.")
    else:
        st.info(f"The pipeline would stop at the {stop} stage until these are provided: "
                + ", ".join(s.req.label for s in ready[stop]))

    ev, takes = draft.evidence(), total(lookup.ahead())
    c1, c2 = st.columns([3, 1])
    if ev is None:
        c1.write("**Look the dam up first.** OpenEAP queries the National Inventory of Dams, USGS flow paths and basin, "
                 f"3DEP lidar and FEMA flood maps for this location and offers what it finds, each with its source. That takes {takes}.")
    else:
        c1.caption(f"Official-source research: {len(ev.facts)} cited facts in {ev.path}. Looking everything up again takes {takes}.")
    if c2.button("Look up official sources" if ev is None else "Refresh research", type="primary" if ev is None else "secondary"):
        look_up(draft, "Looking the dam up in the official sources", "The dam is looked up.", "The dam was not looked up")
    if missing := gaps.unanswered(ev):  # until a look-up goes through
        st.warning(missing)
    if ev is not None:
        look_further(draft)

    left, right = st.columns([3, 2], gap="large")
    with left:
        q = None
        trail(draft, states)
        if ss.focus:
            q = next((s for s in states if s.req.path == ss.focus), None)
        q = q or E.next_question(states, tuple(ss.skipped))
        waits = {s.req.path for s in ready["hydraulics"]}
        if q is None and waits:
            st.warning("**Nothing left to ask, but the models can't run yet.** What the line at the top names was skipped. Everything else is saved, so you can come back when you have it.")
            if st.button("Ask me for it again", type="primary"):
                ss.skipped = [p for p in ss.skipped if p not in waits]
                st.rerun()
        elif q is None:
            st.success("Nothing left to ask." + (" Some items were skipped; open them below." if ss.skipped else "") + "  \n**Next comes the modeling:** open "
                       "*2. HEC models* on the left. It shows every variable, and says what the runs do and how long they take before anything starts.")
        if q is None:
            ss.card = None
            back_button(draft, states)
        else:
            question_card(draft, q, states)

        st.markdown("#### All inputs")
        for g in cat.groups:
            items = [s for s in states if s.req.group == g and s.status != "not_needed"]
            if not items:
                continue
            with st.expander(f"{g}  " + "".join(s.icon for s in items)):
                for s in items:
                    a, b = st.columns([7, 2])
                    val = E.fmt(s.value) if s.value is not None else s.message
                    a.markdown(f"{s.icon} **{E.titled(s.req.label)}** {val}" + (f"  \n<small>{s.source}</small>" if s.source else ""),
                               unsafe_allow_html=True)
                    if b.button("Change", key=f"chg-{s.req.path}"):
                        leave_card()
                        ss.focus, ss.trail.at = s.req.path, None
                        st.rerun()
        st.caption(" ".join(f"{v} {k.replace('_', ' ')}" for k, v in E.ICONS.items()))
        next_up = web_dams.box(draft, flash)
        if next_up is not None:
            if next_up:
                leave_card()
                ss.focus, ss.trail.at = next_up, None
            st.rerun()
    with right:
        ai_panel(draft, states, q)


# =============================================================================
# HEC models
# =============================================================================


def variable_row(path: Path, r: Run, program: str, v: HV.Var, n: int) -> None:
    """One variable: what it is and why, the value in use, and a way back to the suggestion."""
    key = f"v-{program}-{v.key}"
    a, b, c = st.columns([6, 3, 1], vertical_alignment="center")
    units = f" {v.units}" if v.units else ""
    a.markdown(f"**{v.label}**{' (' + v.units + ')' if v.units else ''}" + (" 🔵" if v.changed else "") + f"  \n<small>{v.why}</small>"
               + (f"  \n<small>{v.besides}</small>" if v.changed else ""), unsafe_allow_html=True)
    if v.kind == "note":
        b.markdown(v.shown)
        return
    now = v.shown
    wkey = f"{key}-{now}"  # a new widget when the value changes from elsewhere

    def save(raw) -> None:
        try:
            for x in HS.edit(path, r, program, {v.key: raw}):
                flash(x)
        except ValueError as e:
            flash(str(e), "error")
        ss.pop("hec", None)

    def typed() -> None:
        save(ss[wkey])

    if v.kind == "choice":
        opts = [str(x) for x in v.choices.values()]
        b.selectbox(v.label, opts, index=opts.index(now) if now in opts else None, key=wkey, on_change=typed, label_visibility="collapsed")
    elif v.kind == "yesno":
        b.selectbox(v.label, ["yes", "no"], index=0 if v.value else 1, key=wkey, on_change=typed, label_visibility="collapsed")
    else:
        b.text_input(v.label, now, key=wkey, on_change=typed, label_visibility="collapsed", placeholder="enter a value")
    if v.changed:
        c.button("Undo", key=f"{key}-undo", on_click=save, args=(None,), help=f"Back to OpenEAP's suggestion: {v.shown_suggestion}{units}")


def variable_list(path: Path, r: Run, s: HV.Sheet) -> None:
    n = len(s.changed)
    st.caption(f"{len(s.vars)} variables, all filled in. Change any of them; it is saved at once in project.yaml."
               + (f" You changed {n} (🔵)." if n else ""))
    for i, g in enumerate(s.groups):
        rows = [v for v in s.vars if v.group == g and not v.advanced]
        if rows:
            mine = sum(v.changed for v in rows)
            with st.expander(f"{g} ({len(rows)})" + (f"  🔵 {mine} changed" if mine else ""), expanded=i < 2 or bool(mine)):
                if g == ROADS and web_roads.short(s):
                    rows = [v for v in rows if not v.key.startswith("road_")]
                for k, v in enumerate(rows):
                    variable_row(path, r, s.program, v, k)
    rest = [v for v in s.vars if v.advanced and not v.key.startswith("road_")]  # those are on the page of the roads
    if rest:
        with st.expander(f"Settings the program itself has a default for ({len(rest)})", expanded=any(v.changed for v in rest)):
            for k, v in enumerate(rest):
                variable_row(path, r, s.program, v, 1000 + k)


def question(path: Path, r: Run, v: HV.Var) -> None:
    """A choice that OpenEAP does not make for the user. The rest of the list depends on it, so it comes first."""
    st.subheader(v.label)
    keys, times = list(v.choices), HS.answer_times(r, v)
    pick = st.radio(v.label, keys, index=None, captions=[f"Takes {times[k]} on this computer." if k in times else "" for k in keys], format_func=lambda k: str(v.choices[k]) + ("  (OpenEAP suggests this one)" if k == v.suggested else ""),
                    label_visibility="collapsed", key=f"ask-{v.key}")
    st.caption(v.why)
    st.caption("You can change your answer later; it is the first line of the list.")
    if st.button("Go on", type="primary", disabled=pick is None, key=f"answer-{v.key}"):
        try:
            flash(" ".join(HS.edit(path, r, v.program, {v.key: pick})))
        except ValueError as e:
            flash(str(e), "error")
        st.rerun()


def bar_in(place):
    """A `watch` for progress.Progress that keeps a bar in one place on the page."""
    def show(v: dict) -> None:
        place.progress(v["percent"] / 100, text=f"{v['label'] or 'Starting'}: {words(v)}")

    return show


def look_up(draft: E.Draft, doing: str, done: str, failed: str, only: Optional[tuple[str, ...]] = None) -> None:
    """Look the dam up in the official sources, or go through the named steps, in the background. The setup page shows it from here on."""
    draft.save()
    lookup.start(draft.path, doing, done, failed, only)
    st.rerun()


def look_further(draft: E.Draft) -> None:
    """How many miles of the river OpenEAP looks at. The model can't be longer than that, and at some dams the flood still matters there."""
    now = float(draft.get("reach_mi") or Project.model_fields["reach_mi"].default)
    with st.expander(f"How far down the river to look ({now:g} miles)"):
        st.caption("HEC-RAS and the maps can go as far as OpenEAP has looked. If the flood still matters there, the review page says so after the run. Then look further. It takes longer the further it goes.")
        miles = st.number_input("Miles of river below the dam", 1.0, 100.0, now, 1.0, format="%g", key=f"reach-{now:g}")
        if st.button("Look the dam up again, this far", disabled=miles == now):
            draft.record("reach_mi", miles, "user: entered in guided setup")
            look_up(draft, f"Looking {miles:g} miles down the river", "The dam is looked up.", "The dam was not looked up")


def looking_up(path: Path) -> None:
    """While the look-up of this project runs: a bar with its step and the time left, in place of the questions. Afterwards what each step found."""
    job = lookup.job(path)
    if job is None:
        return
    show = bar_in(st.empty())
    with st.spinner(f"{job.doing}. You can open another page meanwhile, and it goes on"):
        while job.runs():  # a click ends the script inside of show(), and not the look-up, which has a thread of its own
            if now := job.look():
                show(now)
            job.thread.join(0.5)
    flash(*job.says())
    lookup.told(path)
    st.rerun()


def ahead_box(r: Run, what: str, to_mile: Optional[float] = None) -> None:
    """What the user is getting into: the steps of the run and how long they take, before the button. to_mile: with a look further down the river first."""
    a = HS.ahead(r, what, to_mile=to_mile)
    with st.container(border=True):
        st.markdown(f"**What happens when you run {HS.PROGRAMS[what]}**: it takes **{a['total']}** on this computer.")
        if len(a["steps"]) > 1:
            st.markdown("\n".join(f"{i}. {x} ({t})" for i, (x, t) in enumerate(a["steps"], 1)))
        st.caption(a["note"])
        for x in [a["room"]] * bool(a["room"]) + (a.get("ours") or []):
            st.warning(x)
        if a.get("known"):
            with st.expander(f"What HEC lists about {a['known_for']} that touches this model ({len(a['known'])})"):
                st.markdown("\n".join(f"- {x}" for x in a["known"]) + f"\n\n[HEC's list of known problems of this version]({a['known_page']})")


def going(names: str, now: dict) -> None:
    """How far the run is: a bar, the time left, and the steps done and to come."""
    p = now["progress"]
    with st.container(border=True):
        if p is None:
            st.markdown(f"**{names} is starting**")
            st.progress(0, text=f"{now['minutes']:.0f} min so far")
        else:
            st.markdown(f"**{names} is running**, step {p['number']} of {p['of']}: {p['label']}" if p["number"] else f"**{names} is running**")
            st.progress(p["percent"] / 100, text=words(p))
            icon = {"done": "✅", "now": "⏳", "next": "▫️"}
            st.markdown("  \n".join(f"{icon[x['state']]} {x['label']}" + (f" ({spent(x['took'])})" if x["state"] == "done" else f" ({about(x['est'])})" if x["state"] == "next" else "")
                                    for x in p["steps"] if x["state"] in icon))
        st.caption("You can leave this page or go on working; the run goes on. OpenEAP keeps the computer from falling asleep. Leave it switched on, and a laptop open and plugged in.")
        with st.expander("What the programs say"):
            st.text("\n".join(now["lines"][-15:]))


def found_out(lines: list[str]) -> list[str]:
    """What a finished run has to say. What stood before it, how long it would take and how far it was, is of no use any more."""
    began = next((i for i, x in enumerate(lines) if x.startswith(timing.NOTE)), -1)
    return [x for x in lines[began + 1:] if x != "Done." and not re.match(r"\[\d+/\d+\]|  |HEC lists this about", x)][-6:]


def follow(outdir: Path, names: str) -> None:
    """A run that goes on beside the page, looked at every three seconds until it ends."""
    @st.fragment(run_every=3)
    def watch() -> None:
        now = HS.state(outdir)
        if not now["running"]:
            ss.pop("hec", None)
            ss.pop("run", None)
            st.rerun()
        going(names, now)
        if st.button("Stop the run", key=f"stop-{outdir}"):
            HS.stop(outdir)
            st.rerun()

    watch()


def job_box(path: Path, outdir: Path, done: bool = True) -> bool:
    """The run that goes on in the background. True while it runs. done: say also that one is through."""
    s = HS.state(outdir)
    if not s["what"]:
        return False
    names = {"hms": "HEC-HMS", "ras": "HEC-RAS", "all": "HEC-HMS and HEC-RAS", "fema": "The comparison with FEMA", "inputs": "The input tests"}[s["what"]]
    if s["running"]:
        follow(outdir, names)
        return True
    if s["asks"]:
        if path.stat().st_mtime <= s["asks"]:  # nobody has changed anything in the project since
            st.warning(f"The run waits for your answer. {s['error']}")
    elif not s["ok"]:
        st.error(f"{names} did not finish. {s['error']}")
    elif done:
        st.success(f"{names} finished in {max(s['minutes'], 0.1):.1f} min.  \n" + "  \n".join(found_out(s["lines"])))
    return False


def models_page(path: Path) -> None:
    st.header("HEC models")
    st.write("OpenEAP builds the HEC-HMS and HEC-RAS models, runs them, and passes the flows from HEC-HMS to HEC-RAS. Below is every variable it "
             "will use, with the value it suggests and why. Look them over, change what you want, then run.")
    show_flash()
    progs = programs_box(short=True)
    if not path.exists():
        st.info("No project file yet. Start with Guided setup.")
        return
    p = Project.load(path)
    outdir = Path(p.root) / "out"
    with st.container():  # each of these has its own place, whether there is something in it or not (show_flash)
        busy = job_box(path, outdir)
    helper, wait = st.container(), st.container()
    stamp = (str(path), path.stat().st_mtime)
    if (ss.get("hec") or {}).get("stamp") != stamp:
        with wait, st.spinner("Working out the suggested values"):
            r = Run(p, outdir, offline=bool(os.environ.get("OPENEAP_OFFLINE")))
            why = HS.prepare(r)
            h: dict = {"stamp": stamp, "run": r, "why": why}
            for k in ("hms", "ras") if not why else ():
                try:
                    h[k] = HS.sheet(r, k)
                except (HecError, ValueError) as e:
                    h[f"{k}_why"] = str(e)
            ss["hec"] = h
    h = ss["hec"]
    if h["why"]:
        st.warning(h["why"] + " Finish Guided setup first.")
        return
    r = h["run"]
    from openeap.hec import brought_in, hms_model, ras_model

    with helper:
        web_advisor.panel(path, r, outdir, busy, flash)
    hms_now, hms_old = hms_model.current(r)
    t1, t2 = st.tabs(["Step 1: HEC-HMS, the flood at the dam", "Step 2: HEC-RAS, the flood below the dam"])

    def run_button(what: str, label: str, off: str, to_mile: Optional[float] = None) -> None:
        if st.button(label, type="primary", key=f"go-{what}", disabled=bool(off) or busy, help=off or None):
            again, ss["all-floods"] = what == "ras" and ss.get("all-floods", False), False  # for this one time
            try:
                HS.start(path, what, outdir, again, to_mile)
            except HecError as e:
                flash(str(e), "error")
            st.rerun()
        if off:
            st.caption(off)

    with t1:
        with st.container():
            web_doctor.typed(path, r, "hms", flash)
            if hms_now is None and not busy:
                ahead_box(r, "hms")
            run_button("hms", "Run HEC-HMS", "" if progs["hms"].usable else progs["hms"].message())
            if hms_now is not None:
                c = st.columns(3)
                c[0].metric("Peak inflow", f"{hms_now.inflow.max():,.0f} cfs")
                c[1].metric("Peak outflow", f"{hms_now.outflow.max():,.0f} cfs")
                c[2].metric("Highest pool", f"{hms_now.elev.max():.2f} ft")
            elif hms_old:
                st.warning(hms_old)
            for ch in r.reports["hydrology"].checks:
                if ch.id == "hydrology.hms" and hms_now is not None:
                    st.caption(ch.message)
        variable_list(path, r, h["hms"])
    with t2:
        if "ras" not in h:
            st.warning(h.get("ras_why", ""))
            return
        first = next((v for v in h["ras"].open if not v.key.startswith("road_")), None)
        if first is not None:
            question(path, r, first)
            return
        if web_roads.page(path, r, h["ras"], flash, variable_row, bar_in):
            return
        off = progs["ras"].message() if not progs["ras"].usable else "" if hms_now is not None else (
            "Run HEC-HMS first: HEC-RAS takes its flows from it.")
        meta, old = ras_model.current(r)
        with st.container():
            web_doctor.typed(path, r, "ras", flash)
            to = None
            if meta is None and not busy:
                to = None if old else web_longer.first(r, float(h["ras"].get("length_mi")))
                ahead_box(r, "ras", to)
            run_button("ras", "Run HEC-RAS", off, to)
            if ras_model.keeps_floods(r) and not off and not busy:
                st.checkbox("Compute all floods again", key="all-floods", help="OpenEAP keeps every flood that HEC-RAS has finished. HEC-RAS computes only the floods that a change touches, and goes on where a "
                            "run was cut off. Tick this to have all of them computed.")
            if meta is not None:
                st.dataframe(pd.DataFrame([{"run": ras_model.RUNS.get(k, k), "peak flow at the dam (cfs)": x["peak_dam_flow_cfs"], "highest pool (ft)": x["peak_pool_ft"],
                                            "flooded (acres)": x["flooded_acres"], "volume error (%)": x["volume_error_pct"], "computed in": x["compute_time"]}
                                           for k, x in meta["summary"].items()]), width="stretch", hide_index=True)
                for x in meta.get("look", []):
                    st.warning(x)
                if (both := brought_in.beside(r)) is not None:
                    st.warning(both.says())
                    if st.button(brought_in.BUTTON, key="own-floods", disabled=bool(busy)):
                        flash(brought_in.take_own(path))
                        st.rerun()
            elif old:
                st.warning(old)
        with st.container():
            web_doctor.panel(path, r, outdir, busy, flash)
        with st.container():
            if meta is not None:
                notes = [x for x in meta["notes"] if x not in meta.get("look", [])]
                if notes:
                    with st.expander(f"How the model was made ({len(notes)} note{'s' if len(notes) != 1 else ''})"):
                        for x in notes:
                            st.markdown(x)
                st.caption(f"The HEC-RAS project is {meta['project']}; open it in HEC-RAS to look at the model and the results. Go to Run and review for the maps and the EAP.")
        variable_list(path, r, h["ras"])


def place_of(page: str):
    """Where the chosen page stands. Streamlit leaves the page before it there, greyed out, until the new one is through, and Run and review computes for minutes. Something empty in between takes the
    old page away. It has to reach the browser by itself, or Streamlit leaves it out. While the page stays the same its place does, too, and with it every open tab."""
    before, ss.page_shown = ss.get("page_shown", page), page
    if before == page:
        return st.container()
    place = st.empty()
    time.sleep(0.1)
    return place.container()


if not page.startswith("1"):
    ss.card = None  # its boxes are gone; what was typed comes back with the question
try:
    with place_of(page):
        if step := {"1": setup_page, "2": models_page}.get(page[:1]):
            step(Path(path))
        elif page.startswith("3"):
            web_review.page(Path(path), engineer, bar_in, job_box)
        else:
            web_others.page(Path(path), bar_in)
except Said as e:  # the project file, which is perhaps not complete yet, or the sign-offs
    st.error(str(e))
except Exception as e:
    st.error(mistakes.own(e, f"page {page}", path))
    with st.expander("The lines of the program where it happened"):
        st.exception(e)
