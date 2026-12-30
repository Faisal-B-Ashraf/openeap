"""The helper on the web page: a question in plain words, the answer with the pages it rests on, and the change it asks for."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import streamlit as st

from openeap.expert import advisor, doctor, talk, tools
from openeap.expert.library import Online
from openeap.guide import assistant as A
from openeap.hec import session as HS
from openeap.hec.hms_model import HecError

ss = st.session_state
KINDS = {"ollama": "A free AI model on this computer (Ollama)", "none": "No AI: OpenEAP looks it up and does the sums", "claude": "Claude (needs an account)"}
EXAMPLES = ["Why is the peak at the dam so high?", "Which time step do I need for 60 ft cells?", "What does theta do?", "How wide would a breach of my dam be?"]


def helper() -> Optional[A.Provider]:
    """Who puts the answers into words. The choice holds on every page."""
    running, models, said = A.ollama_status()
    if "helper_kind" not in ss:
        ss["helper_kind"] = "ollama" if running and models else "none"
    kind = st.radio("Who writes the answer", list(KINDS), index=list(KINDS).index(ss["helper_kind"]), format_func=KINDS.get, key="helper_pick", horizontal=True)
    ss["helper_kind"] = kind
    if kind == "none":
        return None
    if kind == "claude":
        ok, why = A.claude_status()
        st.caption(why + " Your question, and what OpenEAP finds for it in your project, then go to Anthropic.")
        try:
            return A.ClaudeProvider() if ok else None
        except Exception as e:  # noqa: BLE001 - no account, no key
            st.warning(str(e))
            return None
    st.caption(said + " Nothing leaves your computer.")
    if not running:
        st.markdown("1. Install [Ollama](https://ollama.com/download), a free program that runs open AI models, and start it.\n2. Come back here: OpenEAP then offers the model that fits this computer.")
        return None
    best = A.suggested_model()
    if best.name not in models and st.button(f"Download {best.name} ({best.gb:g} GB): {best.says}", type="primary" if not models else "secondary"):
        bar = st.progress(0.0, text=f"Downloading {best.name}")
        try:
            A.pull(best.name, lambda share, words: bar.progress(min(share, 1.0), text=f"Downloading {best.name}, {words}"))
        except (RuntimeError, OSError) as e:
            st.error(str(e))
            return None
        st.rerun()
    if not models:
        return None
    first = best.name if best.name in models else ss.get("helper_model")
    name = st.selectbox("Model", models, index=models.index(first) if first in models else 0) if len(models) > 1 else models[0]
    ss["helper_model"] = name
    return A.OllamaProvider(model=name, num_ctx=8192, most=900)


def about(f) -> str:
    """The question behind the button "Ask about this" of a finding."""
    return f"The check says: {f.title}. What does that mean for my flood, and what should I do?"


def panel(path: Path, run, outdir: Path, busy: bool, flash: Callable[..., None]) -> None:
    said = ss.setdefault("asked", [])  # [{question, reply}]
    waiting = ss.pop("ask_next", "")
    with st.expander("Ask OpenEAP: what a setting does, what a message means, why a flood looks odd, a sum", expanded=bool(said or waiting or ss.get("ask_box"))):
        for i, x in enumerate(said[-6:]):
            _one(i, x, path, run, outdir, busy, flash)
        text = st.chat_input("Your question, or an error message pasted in", key="ask_box") or waiting
        if not said and not text:
            st.caption("For example: " + "  ·  ".join(EXAMPLES))
        with st.popover("Who answers, and where it looks"):
            who = helper()
            online = st.checkbox("Also look on HEC's site, at the USGS and in Wikipedia", key="ask_online", help="Your question goes there, without the names in your project. Everything else stays on this computer.")
            st.caption(f"Other users of HEC-RAS and HEC-HMS answer questions in [HEC's forum]({talk.FORUM}). OpenEAP does not search it: HEC does not want programs to.")
        if not text:
            return
        st.chat_message("user").write(text)
        sent: list[str] = []
        with st.spinner("Looking it up" if who is None else f"{who.name} reads what OpenEAP found and writes the answer", show_time=True):
            first = st.empty()
            net = Online(private=talk.private(run), log=sent.append) if online else None
            r = advisor.ask(text, who, run, doctor.state(run)["findings"], None, net, [(x["question"], x["reply"].text) for x in said], seen=lambda found: first.caption(_links(found)) if who else None)
        said.append({"question": text, "reply": r, "sent": sent})
        st.rerun()


def _links(found: list) -> str:
    """What was found, to read while the model writes."""
    seen: dict[str, str] = {}
    for s in found:
        if s.url:
            seen.setdefault(s.url, s.title.partition(" [")[0])
    return "Found: " + "  ·  ".join(f"[{t}]({u})" for u, t in list(seen.items())[:5]) if seen else ""


def _one(i: int, x: dict, path: Path, run, outdir: Path, busy: bool, flash) -> None:
    r: advisor.Reply = x["reply"]
    st.chat_message("user").write(x["question"])
    with st.chat_message("assistant"):
        st.markdown(r.text.replace("$", "\\$").replace("\n", "  \n"))
        if r.sure in talk.SURE and r.sources:
            st.caption(talk.SURE[r.sure])
        for s in r.sources[:4]:
            title = s.title.partition(" [")[0]
            st.caption(f"{s.name + ': ' if s.name else ''}" + (f"[{title}]({s.url})" if s.url else title))
        if r.refused and not r.by:
            st.caption("The model's own answer is not shown. " + " ".join(r.refused[:2]))
        elif r.by:
            st.caption(f"Put into words by {r.by}. Every number in it stands in the sources.")
        if r.also:
            st.caption(talk.OR[r.sure])
        for j, q in enumerate(r.also[:talk.CHOICES]):
            if st.button(q, key=f"ask-also-{i}-{j}", type="tertiary"):
                ss["ask_next"] = q
                st.rerun()
        if x.get("sent"):
            st.caption("Asked on the web: " + "; ".join(x["sent"]))
        if r.offer:
            st.markdown(r.offer.ahead)
            if st.button(r.offer.button, key=f"ask-start-{i}", disabled=busy, help="HEC-RAS computes for this project just now." if busy else None):
                try:
                    tools.start(r.offer, path, outdir)
                    r.offer = None
                except (HecError, ValueError) as e:
                    flash(str(e), "error")
                st.rerun()
        for j, g in enumerate(r.changes):
            c = g[0] if len(g) == 1 else st.radio("Which one do you mean?", g, format_func=lambda c: f"{c.label}: from {c.was} to {c.shown}", key=f"ask-which-{i}-{j}")
            st.markdown(f"**{c.label}**: from {c.was} to **{c.shown}**")
            a, b = st.columns(2)
            only = a.button("Change it", key=f"ask-set-{i}-{j}", disabled=busy)
            both = b.button(f"Change it and run {'HEC-HMS and HEC-RAS' if c.program == 'hms' else 'HEC-RAS'}", key=f"ask-run-{i}-{j}", disabled=busy)
            if only or both:
                try:
                    for t in doctor.asked(path, run, c.program, c.key, c.to, x["question"]):
                        flash(t)
                    r.changes.remove(g)
                    if both:
                        HS.start(path, "all" if c.program == "hms" else "ras", outdir)
                except (HecError, ValueError) as e:
                    flash(str(e), "error")
                ss.pop("hec", None)
                ss.pop("run", None)
                st.rerun()
