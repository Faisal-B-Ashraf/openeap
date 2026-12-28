"""The roads below the dam on the web page: all of them at once, each with what is known about it, open or blocked, and the culvert, bridge or gate that the
engineer enters."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Callable

import pandas as pd
import streamlit as st

from openeap.hec import roads
from openeap.hec import session as HS
from openeap.hec import settings as HV
from openeap.hec.hms_model import HecError
from openeap.progress import about

ss = st.session_state
OPEN = "roads_open"  # the page stays until the engineer says to go on, also when every road has an answer


def page(path: Path, run, s: HV.Sheet, flash: Callable[..., None], row: Callable[..., None], bar_in: Callable) -> bool:
    """The roads one by one, while one has no answer yet or the engineer came back to them. row: shows one variable, see webui.variable_row. True when shown."""
    if roads.waiting(s):
        _measure(run, s, flash, bar_in)
        return True
    each = roads.one_by_one(s)
    left = {v.key for v in s.open}
    if not each or not (left or ss.get(OPEN)):
        ss.pop(OPEN, None)
        return False
    ss[OPEN] = True
    st.subheader("What does the flood find at each road?")
    st.caption("OpenEAP assumes that debris blocks them all. Where you know the culvert, bridge or gate, or want a road open, say so here. Everything is saved at once in project.yaml.")
    for i, (v, more) in enumerate(each):
        _road(path, run, i, v, more, flash, row)
    missing = [x.label for _, more in each for x in more if x.key in left]
    same = [v for v, _ in each if v.key in left]
    if missing:
        st.caption("Still to enter: " + "; ".join(missing) + ".")
    if st.button("Go on" + (f" with {len(same)} blocked road{'s' if len(same) > 1 else ''}" if same else ""), type="primary", disabled=bool(missing), key="roads-go"):
        if same:
            HS.edit(path, run, "ras", {v.key: v.value for v in same})
        ss.pop(OPEN, None)
        ss.pop("hec", None)
        st.rerun()
    return True


def _measure(run, s: HV.Sheet, flash, bar_in) -> None:
    from openeap.hec.timing import road_steps

    wait, each = s.var("roads_wait"), s.values().get("roads") == "each"
    st.subheader("The roads below the dam, one by one" if each else wait.label)
    step, = road_steps(run)
    st.write(("OpenEAP first measures the bank of each road in the lidar, so that it only asks about the ones that can hold the flood back." if each else wait.why) + f" That takes {about(step.base_s)}.")
    if st.button("Measure the roads" if each else "Look in the lidar", type="primary", key="roads-measure"):
        shown = st.empty()
        try:
            HS.measure_roads(run, lambda t: None, watch=bar_in(shown))
        except (HecError, ValueError) as e:
            flash(str(e), "error")
        ss.pop("hec", None)
        st.rerun()


def _road(path: Path, run, i: int, v: HV.Var, more: list[HV.Var], flash, row) -> None:
    name = v.label.split(": ")[0]
    keys = list(v.choices)
    wkey = f"road-{v.key}-{v.value}"  # a new widget when the answer changes from elsewhere

    def save() -> None:
        try:
            HS.edit(path, run, "ras", {v.key: ss[wkey]})
        except ValueError as e:
            flash(str(e), "error")
        ss.pop("hec", None)

    with st.container(border=True):
        st.markdown(f"**{i + 1}. {name}** &nbsp; [see it from above]({v.link})  \n<small>{v.why}</small>", unsafe_allow_html=True)
        st.radio(name, keys, index=keys.index(v.value), key=wkey, on_change=save, format_func=lambda k: v.choices[k] + (" (assumed)" if k == v.suggested else ""), label_visibility="collapsed")
        shown = [replace(x, label=x.label.split(": ", 1)[-1].capitalize()) for x in more]
        for n, x in enumerate(x for x in shown if not x.advanced):
            row(path, run, "ras", x, 5000 + 100 * i + n)
        rest = [x for x in shown if x.advanced]
        if rest and st.toggle("Roughness and losses", key=f"road-more-{v.key}"):
            for n, x in enumerate(rest):
                row(path, run, "ras", x, 5050 + 100 * i + n)


def short(s: HV.Sheet) -> bool:
    """The answers in a table, in the place of the many variables behind them. False when the roads were not asked about one by one."""
    each = roads.one_by_one(s)
    if not each:
        return False
    ways = {f"{w.road.name}, river mile {w.road.mile:g}": w for w in roads.answered(s)}
    said = []
    for v, _ in each:
        name = v.label.split(": ")[0]
        w = ways.get(name)
        said.append({"road": name, "your answer": v.shown.split(":")[0], "what the flood finds": w.said if w else "", "guessed by OpenEAP": ", ".join(w.guesses) if w else ""})
    st.dataframe(pd.DataFrame(said), width="stretch", hide_index=True)
    if st.button("Change the roads", key="roads-again"):
        ss[OPEN] = True
        st.rerun()
    return True


__all__ = ["page", "short"]
