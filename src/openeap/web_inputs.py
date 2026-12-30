"""Which input moves the flood most, on the page Run and review: the ranking of the last input tests, the range at every place, and the button that starts them."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from .hec import input_tests as IT
from .hec import session as HS
from .hec.hms_model import HecError


def box(path: Path, run, busy: bool = False) -> None:
    """run: worked out, with HEC-RAS results of OpenEAP's own. busy: one of the HEC programs computes already."""
    R = run.cache.get("ras")
    if R is None or R.meta.get("run_by") != "OpenEAP":
        return
    done = IT.done(run)
    with st.expander("Which input matters most?", expanded=bool(done)):
        st.write("OpenEAP can change one input at a time to a low and a high value, and run the breach floods again. You then see which input moves the water most, so you know where better data is worth the work. "
                 "This does not say whether the model is right.")
        if done:
            if done["old"]:
                st.write("**These tests are of an older version of the model.**")
            _found(done)
        try:
            ahead = HS.ahead_of_inputs(run)
        except (HecError, ValueError) as e:
            st.write(str(e))
            return
        st.caption(ahead + " You can close this page meanwhile.")
        if st.button("Test the inputs", key="inputs-go", disabled=busy, help="HEC-RAS computes for this project just now." if busy else None):
            try:
                HS.start_inputs(path, Path(run.outdir))
                st.rerun()
            except (HecError, ValueError) as e:
                st.error(str(e))


def _found(d: dict) -> None:
    name = {t["key"]: t for t in d["tests"]}
    for flood, x in d["floods"].items():
        st.write(f"**{IT.FLOODS[flood].capitalize()}**")
        st.dataframe(pd.DataFrame([{"Input": name[r["key"]]["name"], "Low value": IT.values(name[r["key"]], flood)[0], "High value": IT.values(name[r["key"]], flood)[1], "Change at the middle section, ft": r["middle_ft"],
                                    "Largest change, ft": r["most_ft"], "Range from": name[r["key"]]["basis"]} for r in x["rank"]]), hide_index=True, width="stretch")
        rows = [p for p in x["places"] if p["place"].startswith("place") and p["high_ft"] > 0]
        if rows:
            st.dataframe(pd.DataFrame([{"Place": p["place"].partition(": ")[2], "Mile": p["mile"], "Depth, ft": p["ft"], "Lowest, ft": p["low_ft"], "Highest, ft": p["high_ft"],
                                        "Moved most by": name[p["most"]]["name"] if p["most"] else "", "Water arrives, hours": p["hr"], "Earliest": p["first_hr"], "Latest": p["last_hr"]} for p in rows]),
                         hide_index=True, width="stretch")
    st.caption("  \n".join(line for line in IT.in_words({**d, "floods": {}}).splitlines()))
