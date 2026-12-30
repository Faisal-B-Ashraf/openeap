"""The river of the HEC-RAS model against FEMA's levels, on the page Run and review: what the last comparison has found, section by section, the button that starts one, and the place for FEMA's own model."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from .hec import fema_check, fema_model, level, their_model
from .hec import session as HS
from .hec.hms_model import HecError

TAKES = {"1d": "It takes a few minutes.", "2d": "The 1D model runs first, then the 2D one: together half an hour to two hours. You can close this page meanwhile."}


def box(path: Path, run, busy: bool = False) -> None:
    """run: worked out, with HEC-RAS results of OpenEAP's own. busy: one of the HEC programs computes already."""
    R = run.cache.get("ras")
    if R is None or R.meta.get("run_by") != "OpenEAP":
        return
    limits = run.limits["fema_validation"]
    done = fema_check.done(run)
    now = run.record.get("ras.model_level")
    if now:
        st.write(f"**{now}.** {next(level.MEANS[k] for k, x in level.NAMES.items() if now.startswith(x))}{' That holds for those miles. Elsewhere no official source confirms the levels.' if level.ONLY in now else ''}")
        with st.expander("What the three levels mean"):
            st.markdown("\n".join(f"- **{level.NAMES[k]}**: {level.MEANS[k]}" for k in level.NAMES))
    with st.expander("Does the river in this model match FEMA's?", expanded=done is None or done["old"]):
        st.write(f"OpenEAP can send FEMA's 100-year flow through the river of this model, with the dam intact and the roads open, and compare the levels at FEMA's cross sections. "
                 f"{fema_check.rule(limits)} The size and the time of the breach stay estimates.")
        if done:
            st.write(("**This comparison is of an older version of the model.** " if done["old"] else "") + fema_check.in_words(done, limits))
            if done["table"]:
                st.dataframe(pd.DataFrame([{"Model": x["way"].upper(), "Mile": x["river_mile"], "FEMA's section": x["xs"], "FEMA, ft": x["fema_ft"], "This model, ft": x["model_ft"], "Difference, ft": x["diff_ft"]} for x in done["table"]]),
                             hide_index=True, width="stretch")
        st.caption("In trials at 74 dams, the models that OpenEAP makes from lidar alone matched within 0.5 ft at 423 of 2,222 sections, and no dam reached 80%. Where FEMA publishes a HEC-RAS model of the river and levels at five or more sections, 79 of 91 dams did in 1D with FEMA's sections and bridges, and 2,476 of 2,544 sections matched there. In the solver of a dam failure 74 of those 79 did, too. "
                   "Many counties' models are free in [FEMA's Engineering Library](https://hazards.fema.gov/wps/portal/frisel).")
        _search(path, run, limits, busy)
        has = level.whose(run)
        at = "Your own" if has == level.YOURS else "FEMA's own"
        st.write("**A model of the river that you have**, FEMA's or your own. " + (f"{at} model is part of this project already. A new one takes its place." if has else
                 "A 1D model then takes its sections, bridges and roughness, from its first section on, and a 2D model its channel and its bridges. HEC-RAS has to run again.") + " A table of surveyed cross sections goes on the HEC-RAS list instead.")
        mine = st.radio("Whose HEC-RAS model is it?", [level.FEMAS, level.YOURS], format_func={level.FEMAS: "FEMA's", level.YOURS: "Mine, or another engineer's"}.get, horizontal=True, key="fema-whose") == level.YOURS
        a, b = st.columns(2)
        geometry = a.file_uploader("Geometry file (.g01, .g02 …)", key="fema-g")
        flows = b.file_uploader("Steady flow file (.f01, .f02 …)", key="fema-f")
        short = bool(flows) and not geometry or bool(geometry) and not flows and not mine
        if short:
            st.caption("The geometry file is needed, too." if mine else "Both files are needed.")
        elif mine and geometry and not flows:
            st.caption("Without a flow file, FEMA's published 100-year flow goes through your model.")
        if st.button("Compare with FEMA", type="primary", key="fema-go", disabled=busy or short, help="HEC-RAS computes for this project just now." if busy else None):
            try:
                HS.start_fema(path, Path(run.outdir), *((_kept(run, geometry, flows), level.YOURS if mine else level.FEMAS) if geometry else (None,)))
                st.rerun()
            except (HecError, ValueError) as e:
                st.error(str(e))
        st.caption(TAKES[R.meta.get("method", "1d")] if R.meta.get("method", "1d") in TAKES else TAKES["1d"])


def _search(path: Path, run, limits: dict, busy: bool) -> None:
    """OpenEAP looks for FEMA's own model of the river, says what it has found, and takes it into the project after a yes. The first HEC-RAS run does it by itself (fema_model.first): here it can be done again, or after a no."""
    if level.whose(run) == level.FEMAS and fema_model.source(run):
        return
    found = fema_model.last(run)
    best = fema_model.best(found) if found else None
    good = best is not None and best["validated"]
    st.write("**FEMA's own model of this river.** " + (fema_model.in_words(found, limits) + (" The next HEC-RAS run does that by itself." if good and their_model.let_in(run) else "") if found else
             "OpenEAP can look for it in FEMA's Engineering Library and send FEMA's 100-year flow through it. That usually takes 3 to 10 minutes. The next HEC-RAS run "
             + ("does it by itself, and takes the model where it gives FEMA's levels." if their_model.let_in(run) else "does not use it, because the HEC-RAS list says so. **Use FEMA's model in mine** changes that.")))
    a, b = st.columns(2)
    take = good and a.button("Use FEMA's model in mine", type="primary", key="fema-take", disabled=busy, help="Its sections, bridges and roughness (in 2D its channel and its bridges) take the place of those from the lidar, and OpenEAP compares "
                                                               "again. Afterwards HEC-RAS has to run again for the floods of the dam failure.")
    find = (b if good else a).button("Look again" if found else "Look for FEMA's model", type="secondary" if found else "primary", key="fema-find", disabled=busy)
    if take or find:
        try:
            HS.start_fema(path, Path(run.outdir), way="take" if take else "find")
            st.rerun()
        except (HecError, ValueError) as e:
            st.error(str(e))


def _kept(run, geometry, flows) -> tuple[Path, Optional[Path]]:
    """The two files on disk, for the run beside the page."""
    to = Path(run.outdir) / "hec" / "given"
    to.mkdir(parents=True, exist_ok=True)
    out = to / "fema.g01", to / "fema.f01"
    for f, up in zip(out, (geometry, flows)):
        if up is not None:
            f.write_bytes(up.getvalue())
    return out[0], out[1] if flows is not None else None
