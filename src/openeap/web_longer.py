"""How far the study goes, on the page Run and review: how much the dam's failure still adds to the design flood down the river (the incremental rise), how little of it is enough to end the study, and the longer run,
started right there. Nothing runs before the user says so."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from .gates import Status
from .guide import Draft
from .hec import lengthen, longer, timing
from .hec import session as HS
from .hec.hms_model import HecError

SAYS = {longer.OPEN_FT: "2 ft, for open country", longer.TIGHT_FT: "1 ft, near towns and where people cannot be warned in time"}
GUESS = "The length is OpenEAP's guess from its quick flood down the river. In trials at real dams about 9 of 10 such guesses were long enough. Where one is not, OpenEAP says so after the run."
INK = {"light": ("#257de0", "#666666", "#ffffff"), "dark": ("#338ced", "#9c9c9c", "#0e1117")}  # the line, the text and the ground it stands on


def box(path: Path, run, busy: bool = False) -> None:
    """run: worked out, with HEC-RAS results. busy: one of the HEC programs computes already."""
    R = run.cache["ras"]
    own = R.meta.get("run_by") == "OpenEAP"
    was = longer.of(run, R.scenarios, own)
    if was is None:
        return
    short = next((c.status == Status.WARN for c in run.reports["hydraulics"].checks if c.id == "hydraulics.model_end"), False) and bool(was.still)
    asks = _matters(was) and (short or not was.at_water)
    with st.container(border=True):
        chart = st.container()  # above the question, with the line that the answer draws
        ft = _limit(was) if asks else was.limit.ft
        far = was if ft == was.limit.ft else longer.of(run, R.scenarios, own, ft)
        with chart:
            _down_the_river(run.project, R.scenarios, far.end, ft)
        if not (short or asks):
            return
        miles = _miles(run, far) if far.offer else None
        a, b = st.columns(2)
        if miles and a.button("Run the longer model", type="primary", key="longer-go", disabled=busy):
            try:
                if ft != was.limit.ft:
                    _keep(path, ft)
                HS.start(path, "ras", Path(run.outdir), to_mile=miles)
                st.rerun()
            except (HecError, ValueError) as e:
                st.error(str(e))
        if ft != was.limit.ft and b.button(f"Only go by {ft:g} ft from now on", key="longer-ft"):
            _keep(path, ft)
            st.rerun()
        if busy:
            st.caption("One of the HEC programs computes for this project just now. Its bar stands at the top of this page.")
        elif not far.offer:
            st.caption(far.stuck if far.still else f"The dam's failure adds {far.end.adds_ft:.1f} ft where the model ends, so with this number the study may end there.")
    if short and far.still:
        st.caption("Or let the study end here: say below why that is right, and approve it.")


# ------------------------------------------------------------------ the incremental rise


def _down_the_river(project, scenarios: dict[str, list[dict]], end: longer.End, ft: float) -> None:
    lines = _lines(scenarios, end, ft)
    drawn = any(len(x[2]) > 2 for x in lines)
    for title, says, rows, *how in lines:
        st.markdown(f"**{title}**")
        st.caption(says)
        if len(rows) > 2:
            st.altair_chart(_chart(rows, *how))
    if lines and (not drawn or st.toggle("Show the numbers", key="longer-table")):
        t = _numbers(scenarios, project.datum_offset_ft)
        st.dataframe(t, hide_index=True, height=min(38 + 35 * len(t), 320))


def _lines(scenarios: dict[str, list[dict]], end: longer.End, ft: float) -> list[tuple]:
    """What to draw: [(title, what it says, [(river mile, ft)], the limit, the words beside the limit, the axis)]. The sunny-day flood is there only where it keeps the study from ending, and first where it alone does."""
    rise, sunny = longer.rises(scenarios), longer.sunny_rises(scenarios) if end.sunny else []
    a = [("The incremental rise down the river", f"How much higher the design flood gets because the dam fails. {longer.falls(rise)}", rise, ft, f"{ft:g} ft: with this or less the study may end", "Incremental rise (ft)")] if rise else []
    b = [("The sunny-day flood down the river", longer.sunny_falls(sunny), sunny, longer.SUNNY_FT, f"{longer.SUNNY_FT:g} ft: with less the study may end", "Rise of the river (ft)")] if sunny else []
    return b + a if (end.adds_ft or 0.0) <= ft else a + b


def _numbers(scenarios: dict[str, list[dict]], offset: Optional[float]) -> pd.DataFrame:
    """offset: from the project's own zero to NAVD88. None: not known."""
    top = {sid: {round(float(r["river_mile"]), 2): r.get("peak_wse_ft") for r in scenarios.get(sid, [])} for sid in ("sdf", "sdf_no_breach")}
    level = lambda sid, mile: None if top[sid].get(mile) is None else round(top[sid][mile] + (offset or 0.0), 1)  # noqa: E731
    datum = "project's datum" if offset is None else "NAVD88"
    rise, sunny = ({round(m, 2): x for m, x in y} for y in (longer.rises(scenarios), longer.sunny_rises(scenarios)))
    design = lambda m: {f"Dam holds: highest water (ft, {datum})": level("sdf_no_breach", m), f"Dam fails: highest water (ft, {datum})": level("sdf", m), "Incremental rise (ft)": round(rise[m], 1)}  # noqa: E731
    return pd.DataFrame([{"River mile": m, **(design(m) if rise else {}), **({"Sunny-day failure: rise of the river (ft)": sunny.get(m)} if sunny else {})} for m in sorted(rise or sunny)])


def _chart(rise: list[tuple[float, float]], ft: float, says: str, axis: str):
    import altair as alt

    line, ink, ground = INK["dark" if getattr(getattr(st.context, "theme", None), "type", None) == "dark" else "light"]
    rows = pd.DataFrame({"mile": [m for m, _ in rise], "ft": [x for _, x in rise]})
    end = rows.tail(1).assign(says=lambda d: d["ft"].map(lambda x: f"{max(x, 0.0):.1f} ft"))
    limit = pd.DataFrame([{"mile": float(rows["mile"].min()), "ft": ft, "says": says}])
    x = alt.X("mile:Q", title="River mile below the dam", scale=alt.Scale(domain=[float(rows["mile"].min()), float(rows["mile"].max())], nice=False), axis=alt.Axis(grid=False, tickCount=8))
    y = alt.Y("ft:Q", title=axis, scale=alt.Scale(domain=[0.0, 1.08 * max(float(rows["ft"].max()), ft)], nice=True, clamp=True), axis=alt.Axis(tickCount=5))
    near = alt.selection_point(nearest=True, on="pointerover", fields=["mile"], empty=False)
    tip = [alt.Tooltip("ft:Q", title=axis, format=".1f"), alt.Tooltip("mile:Q", title="River mile", format=".1f")]
    base = alt.Chart(rows).encode(x=x)
    return alt.layer(
        alt.Chart(limit).mark_rule(strokeDash=[6, 4], strokeWidth=1.5, color=ink).encode(y=y),
        alt.Chart(limit).mark_text(align="left", baseline="bottom", dx=6, dy=-4, color=ink, fontSize=12).encode(x=x, y=y, text="says:N"),
        base.mark_line(strokeWidth=2, color=line, strokeJoin="round", strokeCap="round").encode(y=y),
        base.mark_rule(strokeWidth=1, color=ink).encode(opacity=alt.condition(near, alt.value(0.6), alt.value(0.0)), tooltip=tip).add_params(near),
        base.mark_point(filled=True, size=70, color=line, stroke=ground, strokeWidth=2).encode(y=y, opacity=alt.condition(near, alt.value(1.0), alt.value(0.0))),
        alt.Chart(end).mark_point(filled=True, size=90, color=line, stroke=ground, strokeWidth=2, opacity=1).encode(x=x, y=y),
        alt.Chart(end).mark_text(align="right", baseline="bottom", dx=-2, dy=-9, color=ink, fontSize=12, fontWeight="bold").encode(x=x, y=y, text="says:N"),
    ).properties(height=230)


# ------------------------------------------------------------------ how little is enough, and how far to go


def _matters(far: longer.Longer) -> bool:
    """Whether it makes a difference here which number the study goes by."""
    return (far.end.adds_ft or 0.0) > longer.TIGHT_FT or far.limit.users


def _limit(far: longer.Longer) -> float:
    """What the user picks. OpenEAP's own number is marked, with its reason."""
    now, best = far.limit.ft, far.limit.own if far.limit.users else far.limit.ft
    all_ = sorted({*SAYS, now, best}, reverse=True)
    pick = st.radio("How much may the dam's failure still add to the design flood where the study ends? (FEMA P-946, 8.1.2)", all_, index=all_.index(now), key="longer-limit",
                    format_func=lambda x: SAYS.get(x, f"{x:g} ft, your own number") + ("  (OpenEAP suggests this one)" if x == best else ""))
    st.caption(far.limit.why)
    return pick


def _miles(run, far: longer.Longer) -> float:
    """How far the user wants the model to go, with what will happen and how long that takes."""
    o = far.offer
    most = far.seen_mi if far.no_further else longer.FAR_MI
    miles = st.number_input("Model the river down to mile", min_value=min(round(far.end.mile + 0.25, 2), most), max_value=most, value=o.to_mi, step=0.5, format="%g", key=f"longer-mi-{o.to_mi:g}")
    look = miles > far.seen_mi + 0.05
    takes, ours = _takes(run, miles, look), miles == o.to_mi
    st.caption(" ".join(x for x in (
        (f"OpenEAP has looked {far.seen_mi:.3g} miles down the river so far. It looks {longer.further(miles):g} miles down first, which brings the roads, homes and side streams there into the plan. Then it makes the model longer "
         "and runs HEC-HMS and HEC-RAS again. If something further down needs your decision, it stops and asks.") if look else "OpenEAP makes the model longer and runs HEC-RAS again.",
        f"All of it takes {takes} on this computer, and you can close this page meanwhile." if takes else "",
        "It is OpenEAP's own model again. The one that somebody changed in HEC-RAS stays in a folder of its own." if far.changed else "",
        f"River mile {o.to_mi:g} is {o.until}, and there the study may end." if ours and o.until else f"This is a first step. OpenEAP's rough guess for the whole way is mile {o.guess_mi:g}, and you can type that right away."
        if ours and o.guess_mi else GUESS if ours else "") if x))
    return miles


def _takes(run, miles: float, look: bool) -> str:
    seen = st.session_state.setdefault("longer_takes", {})
    key = (str(run.outdir), run.project.reach_mi, round(miles, 2))
    if key not in seen:
        try:
            seen[key] = (timing.ahead(run, "all" if lengthen.hms_ran(run) else "ras", to_mile=miles) if look else timing.ahead(run, "ras", {"length_mi": miles}))["total"]
        except (HecError, ValueError):
            seen[key] = ""
    return seen[key]


def _keep(path: Path, ft: float) -> None:
    draft = Draft.load(path)
    draft.record("end_rise_ft", ft, "user: chosen on the page Run and review")
    draft.save()


# ------------------------------------------------------------------ before the first run


def first(run, mile: float) -> Optional[float]:
    """Where the quick flood says already that a model down to this mile ends too early: say so, and take the user's yes to a longer one. Returns the mile to run it to."""
    far = longer.before(run, mile)
    if far is None:
        return None
    o = far.offer
    st.info(f"**The model may end too early.** On paper, the dam's failure still adds about {far.end.adds_ft:.0f} ft to the design flood at river mile {mile:.3g}, where the model is to end. HEC-RAS found the same at 3 of 4 dams. "
            f"{longer.RULE} HEC-RAS will show it, and OpenEAP then offers a longer run. Or start with the longer one."
            + (f" In the end it may have to go down to about river mile {o.guess_mi:g}." if o.guess_mi else ""))
    look = f"Look {o.look_mi:g} miles down the river first, and model it" if o.look_mi else "Model the river"
    return o.to_mi if st.checkbox(f"{look} down to mile {o.to_mi:g}", key=f"longer-first-{mile:g}") else None
