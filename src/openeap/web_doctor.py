"""The troubleshooter on the web page: values that look mistyped, what the checks found in the HEC runs, the ways out to choose from, and what a change did
to the flood."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd
import streamlit as st

from openeap import web_advisor
from openeap.expert import cards, doctor
from openeap.hec import session as HS
from openeap.hec.hms_model import HecError

ss = st.session_state


def panel(path: Path, run, outdir: Path, busy: bool, flash: Callable[..., None]) -> None:
    """Everything the troubleshooter has to say about the project's runs, and what was changed so far. Nothing while a run goes on, or before the first."""
    if busy:
        return
    with st.spinner("Looking the runs over"):
        d = doctor.state(run)
    if d["state"] == "none":
        _log(run)
        return
    d["findings"] = [f for f in d["findings"] if f.source != "entry" or f.kept]  # those stand above the list they were typed on
    wait = cards.open_ones(d["findings"])
    say = st.error if d["state"] == "stopped" else st.warning if wait else st.success
    say(cards.headline(d))
    for i, f in enumerate(wait, 1):
        _open(path, run, outdir, f, f"{i} of {len(wait)}: ", flash)
    rest = [f for f in d["findings"] if f not in wait]
    if rest:
        with st.expander(f"Good to know, and what you decided to keep ({len(rest)})"):
            for f in rest:
                c = cards.card(f)
                st.markdown(f"{c['mark']} **{c['title']}.** {c['says']}" + (f"  \nYou keep it: {c['kept']}" if c["kept"] else ""))
    _log(run)


def typed(path: Path, run, program: str, flash: Callable[..., None]) -> None:
    """Values on the list of one program that look like a slip, asked about before the program runs."""
    for f in doctor.entered(run):
        if f.kept or program not in f.fixes[0].changes:
            continue
        c = cards.card(f)
        with st.container(border=True):
            st.markdown(f"{c['mark']} **{c['title']}.** {c['says']}")
            opts, k = c["options"], f"{program}-{f.about}"
            pick = st.radio(c["question"], range(len(opts)), index=None, captions=[o.means for o in opts], key=f"slip-{k}", format_func=lambda i, opts=opts: opts[i].label)
            if pick is None:
                continue
            o = opts[pick]
            reason = st.text_input("Why is it right as it is? The report carries your words.", key=f"slip-why-{k}") if not o.changes else ""
            if st.button("Change it" if o.changes else "Keep it", type="primary", key=f"slip-go-{k}", disabled=not o.changes and len(reason.strip()) < 3):
                for x in cards.answer(path, run, f, o, reason)[0]:
                    flash(x)
                ss.pop("hec", None)
                st.rerun()


def body(f, head: str = "") -> None:
    """What was found, where, what it means, and HEC's pages about it."""
    c = cards.card(f)
    st.markdown(f"{c['mark']} **{head}{c['title']}**" + (f"  \n<small>{', '.join(c['floods'])}</small>" if c["floods"] else ""), unsafe_allow_html=True)
    st.write(c["says"])
    for x in c["evidence"][:4]:
        st.caption(x)
    if c["where"]:
        st.caption("Where: " + "; ".join(c["where"][:4]))
    with st.expander("What it means, where it comes from, and HEC's page about it"):
        st.write(c["means"])
        if c["causes"]:
            st.markdown("**Usual causes**\n" + "\n".join(f"- {x}" for x in c["causes"]))
        if c["look"]:
            st.markdown(f"**See it yourself.** {c['look']}")
        for book, url in c["pages"][:3]:
            st.markdown(f"[{book}]({url})")


def _open(path: Path, run, outdir: Path, f, head: str, flash) -> None:
    c, name = cards.card(f), doctor.name_of(f)
    with st.container(border=True):
        body(f, head)
        if st.button("Ask about this", key=f"doc-ask-{name}"):
            ss["ask_next"] = web_advisor.about(f)
            st.rerun()
        for x in c["by_hand"][:1]:
            st.markdown(f"**What to do.** {x}")
        opts = c["options"]
        if not opts:
            return
        st.markdown(f"**{c['question'] or 'Is this right for your dam?'}**")
        first = c["recommended"] if c["question"] else None
        pick = st.radio("Your answer", range(len(opts)), index=first, captions=[o.means for o in opts], key=f"doc-{name}", label_visibility="collapsed",
                        format_func=lambda k: opts[k].label + ("  (OpenEAP suggests this one)" if k == first and "OpenEAP's" not in opts[k].label else ""))
        if pick is None:
            return
        o = opts[pick]
        reason = st.text_input("Why is it right as it is? The report carries your words.", key=f"doc-why-{name}") if not o.changes else ""
        program = "HEC-HMS and HEC-RAS" if o.changes.get("hms") else "HEC-RAS"
        takes, mile = bool(o.changes.get("run", {}).get("take")), cards.to_mile(o)
        if st.button("Take that run" if takes else "Look further, then run again" if mile else f"Change it and run {program} again" if o.changes else "Keep it", type="primary", key=f"doc-go-{name}", disabled=not o.changes and len(reason.strip()) < 3):
            try:
                with st.spinner("Reading that run's floods, about a minute"):
                    said, need = cards.answer(path, run, f, o, reason)
                for x in said:
                    flash(x)
                if need:
                    HS.start(path, need, outdir, to_mile=mile)
            except (HecError, ValueError) as e:
                flash(str(e), "error")
            ss.pop("hec", None)
            ss.pop("run", None)
            st.rerun()
        if o.changes and not takes:
            st.caption("The numbers before and after stand here when the run is over. You can change more than one thing first: use the list below, then run.")


def _log(run) -> None:
    rows = doctor.log(run)
    if not rows:
        return
    done = [r for r in rows if r["did"] == "changed" and r.get("after")]
    if done:
        table = doctor.compare(done[-1].get("before") or {}, done[-1]["after"])
        if table:
            st.markdown("**What the last change did.** " + doctor.what_it_did(done[-1]))
    with st.expander(f"Everything that was changed or kept ({len(rows)})"):
        for r in reversed(rows):
            who = "OpenEAP by itself" if r["who"] == "OpenEAP" else "you"
            did = f"kept as it is: {r['why']}" if r["did"] == "kept" else "; ".join(f"{c['label']}: from {c['from']} to {c['to']}" for c in r.get("changes") or [])
            st.markdown(f"{r['at'].replace('T', ' ')[:16]}, {who}. **{r['title']}**: {did}")
            table = doctor.compare(r.get("before") or {}, r.get("after") or {}) if r["did"] == "changed" else []
            if table:
                st.dataframe(pd.DataFrame(table).rename(columns=lambda c: c.replace("_", " ")), hide_index=True, width="stretch")
        st.caption(f"The same as a text file: {doctor.folder(run) / doctor.LOG_TEXT}")
