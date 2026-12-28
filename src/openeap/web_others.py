"""The web page that looks over a model which OpenEAP did not make: a HEC-HMS project or a HEC-RAS result."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import streamlit as st

from openeap import web_doctor
from openeap.expert import cards
from openeap.expert.others import ENDS, Seen, look_over
from openeap.hec import hms_read
from openeap.hec.hms_model import HecError

ss = st.session_state
FLOODS = {"sunny_day": "The sunny-day breach", "sdf": "The design flood with the breach", "sdf_no_breach": "The design flood, dam intact"}


def page(project: Path, bar_in: Callable) -> None:
    st.subheader("Check a model made elsewhere")
    st.write("OpenEAP looks over a finished HEC-RAS run or a HEC-HMS project that somebody else made, with the same checks as its own. It says what looks wrong, why, and how to mend it. Your files stay as they are.")
    typed = st.text_input("The file on this computer", key="others-file", placeholder=r"C:\Models\Mill Creek\mill_creek.hms", help=f"OpenEAP takes {ENDS}.").strip().strip('"')
    if not typed:
        st.caption(f"It takes {ENDS}. In Windows, right-click the file, choose Copy as path, and paste it here.")
        return
    file = Path(typed).expanduser()
    if not file.exists():
        st.error(f"There is no file {file}.")
        return
    run, dam, flood = "", "", ""
    if file.suffix.lower() == ".hms":
        try:
            m = hms_read.read(file)
        except ValueError as e:
            st.error(str(e))
            return
        run = st.selectbox("Which simulation run?", m.runs, index=m.runs.index(m.run), help="OpenEAP starts with the one that HEC-HMS computed last.")
        lakes = [e.name for e in hms_read.read(file, run).of("Reservoir")]
        dam = st.selectbox("Which reservoir is the dam?", lakes) if len(lakes) > 1 else ""
    same = project.exists() and st.checkbox(f"It is the same dam as in {project.name} ({project.parent.name}): compare the two", key="others-same")
    if same and file.suffix.lower() == ".hdf":
        flood = st.selectbox("Which flood of the project is this run?", list(FLOODS), format_func=FLOODS.get)
    if st.button("Look it over", type="primary"):
        shown = st.empty()
        with st.spinner("HEC-HMS computes a copy, and OpenEAP looks at the results" if file.suffix.lower() == ".hms" else "Looking the run over"):
            try:
                ss["others"] = (typed, run, dam, look_over(file, run, dam, project if same else None, flood, watch=bar_in(shown)))
            except (HecError, ValueError) as e:
                ss.pop("others", None)
                st.error(str(e))
                return
            finally:
                shown.empty()
    kept = ss.get("others")
    if kept and kept[:3] == (typed, run, dam):
        show(kept[3])


def show(seen: Seen) -> None:
    for x in seen.head:
        st.write(x)
    wait = cards.open_ones(seen.found)
    (st.success if seen.finished and not wait else st.warning if seen.finished else st.error)(seen.verdict)
    for i, f in enumerate(wait, 1):
        with st.container(border=True):
            web_doctor.body(f, f"{i} of {len(wait)}: ")
            for x in cards.card(f)["by_hand"][:1]:
                st.markdown(f"**What to do.** {x}")
    rest = [f for f in seen.found if f not in wait]
    if rest:
        with st.expander(f"Good to know ({len(rest)})"):
            for f in rest:
                st.markdown(f"{cards.MARK[f.severity]} **{f.title}.** {f.says}")
    if seen.more:
        st.caption(seen.more)
