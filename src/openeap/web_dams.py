"""The form for another dam on the stream that the research did not find, and for better numbers for one that it found."""

from __future__ import annotations

from typing import Callable, Optional

import streamlit as st

from openeap import cascade as C
from openeap.guide import other_dam as O
from openeap.guide.engine import Draft

ss = st.session_state
NEW = "new"
ADDED = "other-dams-added"  # how many so far: the form for the next one is empty again
WHERE = {"downstream": "Below my dam, where the flood goes", "upstream": "Above my dam"}
UNKNOWN = "I don't know"


def box(draft: Draft, flash: Callable[..., None]) -> Optional[str]:
    """Shows the form. Returns the question to go to when a dam was added, "" after another change, None when nothing was sent."""
    with st.expander("Another dam on the stream: add one that is missing, or change its numbers"):
        if draft.evidence() is None:
            st.caption("Look up official sources first. OpenEAP then finds the dams above and below yours by itself, and asks about each that matters.")
            return None
        rows = {r["key"]: r for r in O.listed(draft)}
        pick = st.selectbox("Which dam?", [NEW, *rows], key="other-dam",
                            format_func=lambda k: "One that is not on the list" if k == NEW else f"{C.title(rows[k])}, {C.where(rows[k])}")
        return _one(draft, rows.get(pick), flash)


def _one(draft: Draft, row: Optional[dict], flash) -> Optional[str]:
    r = row or {}
    n = ss.get(ADDED, 0)
    k = r.get("key") or f"{NEW}{n or ''}"
    with st.form(f"other-dam-{k}", border=False):
        if row is None:
            st.caption("OpenEAP found the other dams in the National Inventory of Dams and on the USGS map. Smaller or older ones can be missing there. With its ID in the inventory the ID alone is enough.")
            name = st.text_input("Its name, or its ID in the National Inventory of Dams", key=f"other-dam-name-{k}", placeholder="Old Mill Dam, or NY00123")
            position = st.radio("Where does it stand?", list(WHERE), format_func=WHERE.get, horizontal=True, key=f"other-dam-position-{k}")
        else:
            name, position = C.title(r), r["position"]
            st.caption(f"{C.sentence(r)}. What you enter here goes before the inventory's number.")
        a, b = st.columns(2, vertical_alignment="bottom")
        far = a.number_input("Miles from my dam along the stream", min_value=0.0, value=r.get("river_mile") if position == "downstream" else r.get("distance_mi"), step=0.1, format="%.2f", key=f"other-dam-miles-{k}")
        at = b.text_input("or its latitude, longitude", key=f"other-dam-point-{k}", placeholder="41.61234, -73.98765")
        got = {}
        cols = []
        for i, (f, (label, units, _)) in enumerate(O.NUMBERS.items()):
            if i % 2 == 0:
                cols = st.columns(2, vertical_alignment="bottom")  # row by row, so that the fields stand side by side under labels of any length
            got[f] = cols[i % 2].number_input(f"{label} ({units})" + ("" if f in O.NEEDED else ", if you know it"), min_value=0.0, value=None if r.get(f) is None else float(r[f]), format="%g", key=f"other-dam-{f}-{k}")
        st.caption("If nobody knows how much water it holds, enter the surface of its pond. OpenEAP then takes 0.4 x height x surface, a rough number, and says so in the report.")
        kinds = [UNKNOWN, *dict.fromkeys([*([str(r["dam_type"])] if r.get("dam_type") else []), *O.TYPES])]
        kind = st.selectbox("What it is built of", kinds, index=1 if r.get("dam_type") else 0, key=f"other-dam-type-{k}")
        got["dam_type"] = None if kind == UNKNOWN else kind
        sent = st.form_submit_button("Add this dam" if row is None else "Save", type="primary")
    out = st.button("Take it off the list", key=f"other-dam-out-{k}") if r.get("by_hand") else False
    if not (sent or out):
        return None
    try:
        if out:
            O.take_out(draft, k)
            flash(f"{name} is off the list.")
            answer = ""
        elif row is None:
            point = O.point_of(at) if at.strip() else None
            key = O.enter(draft, name, position, got, far or None, point)
            flash("Added. Now say whether it fails too.")
            ss[ADDED] = n + 1
            answer = f"cascade_dams.{key}.include"
        else:
            new = O.change(draft, k, got, far or None, O.point_of(at) if at.strip() else None)
            flash(f"{name}: " + (", ".join(new) if new else "nothing changed") + ".")
            answer = ""
    except ValueError as e:
        st.error(str(e))
        return None
    draft.save()
    return answer
