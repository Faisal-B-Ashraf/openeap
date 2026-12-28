"""Coincident inflows from the side streams below the dam: the dam's design storm over each side-stream basin
at the same time, scaled by the same ratio (PMF fraction or percentage of the frequency flood).

One storm covers the dam's watershed and the side stream together, so for a PMF-based rule the side stream gets
the HMR-51 depth for the combined area at its confluence (smaller than the dam's own, since PMP falls with
area), read at the confluence, and the dam's own PMP where the maps of HMR-51 do not reach, as in the West. A
frequency-based storm keeps the Atlas 14 point depth (no areal reduction: conservative up to the 100 sq mi
limit). The hydrology stage (HEC-RAS lateral inflows) and the research
stage's flood-day screening corridor both use this, so one stream has one number.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from . import pmp as pmp_maps
from .hydrology import Hyetograph, runoff_hydrograph, scs_excess, scs_lag_hr, scs_unit_hydrograph


NO_MAP = "the dam's PMP depth (HMR-51 does not cover the confluence)"


def rain_in_words(rows: list[dict], pmf: bool) -> str:
    """Which rain the side streams got, for the engineer who has to approve it."""
    if not pmf:
        return "each gets the dam's point depth (no areal reduction, conservative)"
    got = [r["storm_basis"] for r in rows if r.get("storm_basis")]
    if bare := got.count(NO_MAP):
        if bare == len(got):
            return "each gets the dam's own PMP depth (one storm over the dam's watershed and the stream brings less, but the maps of HMR-51, which tell by how much, do not reach here: conservative)"
    return ("each gets the HMR-51 PMP for the combined area at its confluence (one storm over the dam's watershed and the stream, so less than the dam's own depth)"
            + (f", and {bare} of them, where those maps do not reach, the dam's own depth" if bare else ""))


def coincident_inflows(streams: list[dict], dam, storm_incr_in, storm_label: str, rain_in: float, ratio: float,
                       pmf: bool, dt: float) -> tuple[list[dict], dict[str, np.ndarray], list[str]]:
    """(rows, hydrographs by "name (RM x)", streams listed but not modeled)."""
    from .research import sources as S
    from .research import tributaries as TR

    base = np.asarray(storm_incr_in, float)
    p_dam = None
    if pmf:
        try:
            p_dam = pmp_maps.hmr51_24hr(dam.latitude, dam.longitude, dam.drainage_area_sqmi).depth_in
        except pmp_maps.OutsideHMR51:
            p_dam = None

    def storm_for(t: dict) -> tuple[Hyetograph, float, Optional[float], str]:
        """The side stream's share of the design storm: (hyetograph, 24-hr depth, storm area, how)."""
        total = float(rain_in)
        if not pmf:
            return (Hyetograph(dt, base, storm_label), total, None,
                    "the dam's storm, point depth (no areal reduction)")
        above = t.get("mainstem_area_above_sqmi") or dam.drainage_area_sqmi
        area = float(above) + float(t["drainage_area_sqmi"])
        lon, lat = (t.get("mouth") or [dam.longitude, dam.latitude])[:2]
        try:
            p_here = pmp_maps.hmr51_24hr(float(lat), float(lon), area).depth_in
        except pmp_maps.OutsideHMR51:
            p_here = None
        if p_dam is None or p_here is None:
            return (Hyetograph(dt, base, storm_label), total, area,
                    NO_MAP)
        f = p_here / p_dam
        return (Hyetograph(dt, base * f, f"PMP {total * f:.1f} in for {area:,.0f} sq mi at the confluence"),
                total * f, area, f"HMR-51 at the confluence for {area:,.0f} sq mi (dam's watershed and this stream)")

    want = {t["comid"] for t in TR.modeled(streams)}
    rows, hydro, skipped = [], {}, []
    for t in streams:
        row = {k: t.get(k) for k in ("name", "comid", "river_mile", "drainage_area_sqmi", "receiving_river", "mean_flow_cfs",
                                     "curve_number", "hydraulic_length_ft", "watershed_slope_pct")}
        L, cn, slope = t.get("hydraulic_length_ft"), t.get("curve_number"), t.get("watershed_slope_pct")
        if t["comid"] in want and L and cn and slope:
            storm, depth, area, how = storm_for(t)
            lag = float(t["lag_hr"]) if t.get("lag_hr") else scs_lag_hr(float(L), float(cn), float(slope))
            row["suggested_lag_hr"] = round(scs_lag_hr(float(L), float(cn), float(slope)), 2)
            row["suggested_cn"] = t.get("suggested_cn", cn)
            uh = scs_unit_hydrograph(float(t["drainage_area_sqmi"]), lag, dt)
            q = runoff_hydrograph(scs_excess(storm, float(cn)), uh) * ratio
            a = float(t["drainage_area_sqmi"])
            row.update(lag_hr=round(lag, 2), storm_in=round(depth, 1), storm_area_sqmi=round(area, 1) if area else None,
                       storm_factor=round(storm.total_in / float(base.sum()), 6) if base.sum() > 0 else 1.0,
                       storm_basis=how, peak_cfs=round(float(q.max())), time_to_peak_hr=round(float(q.argmax() * dt), 2),
                       peak_cfs_per_sqmi=round(float(q.max()) / a), neh_length_ft=round(S.neh_flow_length_ft(a), -1))
            here = f"{t['name']} (RM {t['river_mile']:g})"
            row["label"] = next(x for x in (here, *(f"{here[:-1]}, no. {k})" for k in range(2, 99))) if x not in hydro)  # two unnamed streams can meet the river at one place
            hydro[row["label"]] = q
        elif not (t.get("receiving_river") and t["drainage_area_sqmi"] > TR.MAX_STORM_SQMI):
            why = ("under 0.1 sq mi" if t["drainage_area_sqmi"] < TR.MIN_SQMI else "a side channel of the river that comes back; only the land between the two counts"
                   if t.get("side_channel") else t.get("error") or
                   ("over 100 sq mi" if t["drainage_area_sqmi"] > TR.MAX_STORM_SQMI else
                    "not among the largest 12" if t["comid"] not in want else "basin data missing"))
            skipped.append(f"{t['name']} at RM {t['river_mile']:g} ({t['drainage_area_sqmi']:g} sq mi, {why})")
        rows.append(row)
    return rows, hydro, skipped
