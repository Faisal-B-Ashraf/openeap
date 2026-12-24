"""What is known about a dam and its valley apart from the model that is being checked: the other half of every comparison.

One plain dictionary, every part of it optional, elevations on the model's own datum:

    flood      sunny_day | sdf | sdf_no_breach
    dam        height_ft, crest_ft, bed_ft, pool_ft (normal), spillway_ft, crest_length_ft, normal_acft, max_acft, acres, sqmi
    curve      [[elevation, acre-feet], ...] the storage curve of the project
    breach     width_ft, slope, hours, mode, pool_ft, volume_acft, peak_cfs, peak_hr, regressions {name: cfs}; None: this flood has no breach
    storm      t, inflow, outflow, pool from HEC-HMS (hours, cfs, ft), start_hr where this run begins in it, sides [{mile, mean_cfs, q}] the side streams
    reach      modeled_mi, sections [{mile, ground_ft, slope, q_cfs, depth_ft, width_ft}] from lidar, mean_cfs, streams [{mile, sqmi, mean_cfs, river, storm}], roads [mile, ...],
               large_river {name, mile, end_mi, holds_cfs}: one with room for the flood, where the model may end
    suggested  cell_ft, step_s, n, outlet_slope, ...: what OpenEAP suggests for the model
"""

from __future__ import annotations

import json
from typing import Any, Optional

import numpy as np

from ..hec import large_river

FLOODS = ("sunny_day", "sdf", "sdf_no_breach")
REGRESSIONS = ("froehlich_1995a", "macdonald_1984", "usbr_1982")


def known(flood: str, dam: dict, record: dict, datum: float, curve=None, storm: Optional[dict] = None, values: Optional[dict] = None, suggested: Optional[dict] = None,
          sections=(), streams=(), roads=(), mean_cfs: Optional[float] = None, foot_ft: Optional[float] = None, bottom_ft: Optional[float] = None, river=()) -> dict[str, Any]:
    """Put the dictionary together from OpenEAP's project, its record of computed values and what research found. dam: the project's dam, on the project's datum.
    foot_ft: the lidar's ground at the foot of the dam, NAVD88; bottom_ft: the bottom of the breach where the user has set one, project datum.
    river: the stream map's line below the dam, [x, y, river mile] in the model's own feet."""
    up = lambda z: None if z is None else float(z) + datum  # noqa: E731
    bed = float(dam.get("streambed_elev_ft") or 0.0)
    crest = dam.get("crest_elev_ft") if dam.get("crest_elev_ft") is not None else bed + float(dam["height_ft"])
    v, s = values or {}, suggested or {}
    out: dict[str, Any] = {
        "flood": flood,
        "dam": {"height_ft": float(crest) - bed, "crest_ft": up(crest), "bed_ft": up(bed), "pool_ft": up(dam.get("normal_pool_elev_ft")), "crest_length_ft": dam.get("crest_length_ft"),
                "spillway_ft": up(min((o["crest_elev_ft"] for o in dam.get("outlets") or []), default=None)), "normal_acft": dam.get("normal_storage_acft"),
                "max_acft": dam.get("max_storage_acft"), "acres": dam.get("surface_area_acres"), "sqmi": dam.get("drainage_area_sqmi"),
                "foot_ft": foot_ft, "bottom_ft": up(bottom_ft)},
        "curve": [list(map(float, x)) for x in curve] if curve else None,
        "suggested": {"cell_ft": s.get("cell_ft"), "step_s": s.get("step_s"), "n": s.get("manning_n"), "channel_n": s.get("channel_n"), "outlet_slope": s.get("outlet_slope"),
                      "spacing_ft": s.get("xs_spacing_ft"), "dam_coef": s.get("dam.crest_coefficient")},
        "reach": {"modeled_mi": v.get("length_mi"), "mean_cfs": mean_cfs, "roads": [float(x["river_mile"]) for x in roads if x.get("river_mile") is not None],
                  "streams": [{"mile": float(t["river_mile"]), "sqmi": t.get("drainage_area_sqmi"), "mean_cfs": large_river.own_flow(t), "river": bool(t.get("receiving_river")),
                               "storm": t.get("curve_number") is not None} for t in streams],  # storm: HEC-HMS gives it a flood of its own
                  "sections": [{"mile": float(x["river_mile"]), "ground_ft": x["ground_ft"], "slope": x.get("slope"), "q_cfs": x["q_cfs"], "depth_ft": x["depth_ft"],
                                "width_ft": float(x["left_ft"]) + float(x["right_ft"])} for x in sections],
                  "river": [list(map(float, p)) for p in river]},
    }
    big = large_river.find(sections, streams) if sections and streams else None
    if big is not None:
        out["reach"]["large_river"] = {"name": big.name, "mile": big.mile, "end_mi": big.end_mi, "holds_cfs": big.holds_cfs}
    get = lambda q: record.get(f"breach.{flood}.{q}")  # noqa: E731
    own = lambda k, q: s[f"{flood}_{k}"] if s.get(f"{flood}_{k}") is not None else get(q)  # noqa: E731 - by the breach formula, also when the user has changed it
    if flood in ("sunny_day", "sdf") and get("selected_method"):
        out["breach"] = {"width_ft": own("bottom_width_ft", "selected_bottom_width_ft"), "slope": own("side_slope", "selected_z"), "hours": own("formation_hr", "selected_tf_hr"), "mode": get("mode"), "pool_ft": up(get("failure_pool_elev_ft")),
                         "volume_acft": get("vw_acft"), "peak_cfs": get("peak_outflow_cfs"), "peak_hr": get("time_to_peak_hr"), "regressions": {k: get(f"qp_{k}_cfs") for k in REGRESSIONS}}
    if storm and flood != "sunny_day":
        out["storm"] = {**{k: np.asarray(storm[k], float).tolist() for k in ("t", "inflow", "outflow")}, "pool": (np.asarray(storm["elev"], float) + datum).tolist(),
                        "start_hr": float(v.get("sdf_start_hr") or 0.0),
                        "sides": [{"mile": float(t["river_mile"]), "mean_cfs": large_river.own_flow(t), "q": np.asarray(q, float).tolist() if q is not None else None} for t in streams
                                  for q in [(storm.get("side") or {}).get(str(t.get("comid")))]] if storm.get("side") is not None else None}
    return out


def from_run(run, flood: str) -> dict[str, Any]:
    """The same from an OpenEAP project that has been through hydrology and breach."""
    from ..hec import hms_model, ras_model, ras_settings
    from ..hec.hms_model import HecError
    from ..hec.ras_scene import Reach, _storage

    d = run.project.dam
    try:
        reach, sheet = Reach.of(run), ras_settings.ras(run)
        values, suggested = sheet.values(), {x.key: x.suggested for x in sheet.vars}
    except HecError:
        reach, values, suggested = None, {}, {}
    datum = values.get("datum_offset_ft")
    datum = float(datum) if datum is not None else float(run.project.datum_offset_ft or 0.0)
    hms, _ = hms_model.current(run)
    storm = {"t": hms.t_hr, "inflow": hms.inflow, "outflow": hms.outflow, "elev": hms.elev, "side": hms.side} if hms is not None else None
    record = {k: x["value"] for k, x in run.record.values.items()}
    try:
        curve = _storage(run, datum)
    except (HecError, KeyError, ValueError, TypeError):
        curve = None
    try:
        foot = json.loads((ras_model.folder(run) / "openeap_run.json").read_text(encoding="utf-8")).get("foot_ft")
    except (OSError, ValueError):
        foot = None
    return known(flood, d.model_dump(mode="json"), record, datum, curve, storm, values, suggested, *((reach.sections, reach.side_streams, reach.crossings, reach.mean_flow) if reach else ()),
                 foot_ft=foot, bottom_ft=run.project.breach.bottom_elev_ft, river=_river(run, reach, values) if reach else ())


def _river(run, reach, v: dict) -> list[list[float]]:
    """The stream map's line below the dam on the model's map projection, with the river miles that all of OpenEAP's lists count along it."""
    from ..hec.hms_model import HecError
    from ..hec.ras_scene import projection
    from ..research import downstream as DS

    d = run.project.dam
    try:
        to = projection(int(v["epsg"]))
    except (HecError, KeyError, TypeError, ValueError):
        return []
    fr, at = DS.Frame(d.longitude, d.latitude), (d.longitude, d.latitude)
    xy = fr.xy(reach.line)
    s = DS._stations(xy)
    s0 = float(DS.project(fr.xy([at]), xy, s)[0][0])
    s1 = min(s0 + 5280.0 * (float(v.get("length_mi") or reach.length_mi) + 1.0), s[-1])
    on = np.r_[s0, s[(s > s0) & (s < s1)], s1]
    x, y = to.transform(*fr.lonlat(np.column_stack([np.interp(on, s, xy[:, k]) for k in (0, 1)])).T)
    return np.column_stack((x, y, (on - s0) / 5280.0)).round(4).tolist()
