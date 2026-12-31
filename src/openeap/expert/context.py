"""What is known about a dam and its valley apart from the model that is being checked: the other half of every comparison.

One plain dictionary, every part of it optional, elevations on the model's own datum:

    flood      sunny_day | sdf | sdf_no_breach
    dam        height_ft, crest_ft, bed_ft, pool_ft (normal), spillway_ft, crest_length_ft, normal_acft, max_acft, acft_by (record|lidar|estimate), acres, sqmi
    curve      [[elevation, acre-feet], ...] the storage curve of the project
    breach     width_ft, slope, hours, mode, pool_ft, volume_acft, peak_cfs, peak_hr, regressions {name: cfs}; None: this flood has no breach
    storm      t, inflow, outflow, pool from HEC-HMS (hours, cfs, ft), begins: the date and time of its first hour, start_hr where the runs begin in it by the list, sides [{mile, mean_cfs, q}] the side streams
    reach      modeled_mi, sections [{mile, ground_ft, slope, q_cfs, depth_ft, width_ft}] from lidar, mean_cfs, streams [{mile, sqmi, mean_cfs, river, storm}], roads [mile, ...],
               large_river {name, mile, end_mi, holds_cfs}: one with room for the flood, where the model may end
               river_end {mile, tidal_from}: where the river itself ends, in the sea (tidal_from: how far up the tide comes) or in a lake, or where the stream has come out into open tidal water
    suggested  cell_ft, step_s, n, outlet_slope, ...: what OpenEAP suggests for the model
"""

from __future__ import annotations

import json
from typing import Any, Optional

import numpy as np

from .. import sunny_day
from ..hec import large_river
from ..hec.ras_cover import near_dam
from ..hec.ras_settings import manning_table

FLOODS = ("sunny_day", "sdf", "sdf_no_breach")
REGRESSIONS = ("froehlich_1995a", "macdonald_1984", "usbr_1982")


def known(flood: str, dam: dict, record: dict, datum: float, curve=None, storm: Optional[dict] = None, values: Optional[dict] = None, suggested: Optional[dict] = None,
          sections=(), streams=(), roads=(), mean_cfs: Optional[float] = None, foot_ft: Optional[float] = None, bottom_ft: Optional[float] = None, river=(), end=None) -> dict[str, Any]:
    """Put the dictionary together from OpenEAP's project, its record of computed values and what research found. dam: the project's dam, on the project's datum.
    foot_ft: the lidar's ground at the foot of the dam, NAVD88; bottom_ft: the bottom of the breach where the user has set one, project datum.
    river: the stream map's line below the dam, [x, y, river mile] in the model's own feet. end: where that river ends (hec.river_end.RiverEnd), if it does."""
    up = lambda z: None if z is None else float(z) + datum  # noqa: E731
    bed = float(dam.get("streambed_elev_ft") or 0.0)
    crest = dam.get("crest_elev_ft") if dam.get("crest_elev_ft") is not None else bed + float(dam["height_ft"])
    v, s = values or {}, suggested or {}
    out: dict[str, Any] = {
        "flood": flood,
        "dam": {"kind": dam.get("dam_type"), "height_ft": float(crest) - bed, "crest_ft": up(crest), "bed_ft": up(bed), "pool_ft": up(dam.get("normal_pool_elev_ft")), "crest_length_ft": dam.get("crest_length_ft"),
                "fails_from_ft": up(sunny_day.calm(record)[0]),  # on a sunny day: the normal pool, or the level that the engineer has chosen
                "spillway_ft": up(min((o["crest_elev_ft"] for o in dam.get("outlets") or []), default=None)), "normal_acft": dam.get("normal_storage_acft"),
                "max_acft": dam.get("max_storage_acft"), "acft_by": dam.get("acft_by"), "acres": dam.get("surface_area_acres"), "sqmi": dam.get("drainage_area_sqmi"),
                "foot_ft": foot_ft, "bottom_ft": up(bottom_ft)},
        "curve": [list(map(float, x)) for x in curve] if curve else None,
        "suggested": {"cell_ft": s.get("cell_ft"), "step_s": s.get("step_s"), "n": s.get("manning_n"), "n_table": _by_class(v, s), "channel_n": s.get("channel_n"), "outlet_slope": s.get("outlet_slope"),
                      "spacing_ft": s.get("xs_spacing_ft"), "dam_coef": s.get("dam.crest_coefficient")},
        "chosen": {k: v.get(k) for k in ("n_by", "pilot_cfs")},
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
    if end is not None and end.in_reach:
        out["reach"]["river_end"] = {"mile": end.mile, "tidal_from": end.tidal_from}
    get = lambda q: record.get(f"breach.{flood}.{q}")  # noqa: E731
    own = lambda k, q: s[f"{flood}_{k}"] if s.get(f"{flood}_{k}") is not None else get(q)  # noqa: E731 - by the breach formula, also when the user has changed it
    if flood in ("sunny_day", "sdf") and get("selected_method"):
        out["breach"] = {"width_ft": own("bottom_width_ft", "selected_bottom_width_ft"), "slope": own("side_slope", "selected_z"), "hours": own("formation_hr", "selected_tf_hr"), "mode": get("mode"), "pool_ft": up(get("failure_pool_elev_ft")),
                         "volume_acft": get("vw_acft"), "peak_cfs": get("peak_outflow_cfs"), "peak_hr": get("time_to_peak_hr"), "regressions": {k: get(f"qp_{k}_cfs") for k in REGRESSIONS}}
    if storm and flood != "sunny_day":
        out["storm"] = {**{k: np.asarray(storm[k], float).tolist() for k in ("t", "inflow", "outflow")}, "pool": (np.asarray(storm["elev"], float) + datum).tolist(),
                        "start_hr": float(v.get("sdf_start_hr") or 0.0), "begins": storm.get("begins"),
                        "sides": [{"mile": float(t["river_mile"]), "mean_cfs": large_river.own_flow(t), "q": np.asarray(q, float).tolist() if q is not None else None} for t in streams
                                  for q in [(storm.get("side") or {}).get(str(t.get("comid")))]] if storm.get("side") is not None else None}
    return out


def _by_class(values: dict, suggested: dict) -> list[list[float]]:
    """Manning's n of the stream channel and of each class of land cover, also in the steps right below the dam: [what the project has, what OpenEAP suggests]."""
    t = manning_table()
    ours = {"channel_n": t["channel"]["normal"], **{f"n_{c}": round((x["low"] + x["high"]) / 2, 3) for c, x in t["classes"].items()}}
    pick = lambda k, n: (float(values.get(k) or suggested.get(k) or n), float(suggested.get(k) or n))  # noqa: E731
    steps = [(1.0, 1.0), *zip(*(near_dam(x) for x in pick("near_dam_n", 1.0)))]
    return [[round(a * f, 4), round(b * g, 4)] for f, g in steps for a, b in (pick(k, n) for k, n in ours.items())]  # the classes themselves first: a step of one can have the n of another


def from_run(run, flood: str) -> dict[str, Any]:
    """The same from an OpenEAP project that has been through hydrology and breach."""
    from ..hec import hms_model, ras_model, ras_settings, settings, their_model
    from ..hec.hms_model import HecError
    from ..hec.ras_scene import Reach, _storage
    from ..research import reservoir

    d = run.project.dam
    try:
        reach, sheet = Reach.of(run), ras_settings.ras(run)
        values, suggested = sheet.values(), {x.key: x.suggested for x in sheet.vars}
    except HecError:
        reach, values, suggested = None, {}, {}
    if their_model.mark(run):
        suggested["xs_spacing_ft"] = None  # the cross sections are the study's, and so is how far apart they stand
    datum = values.get("datum_offset_ft")
    datum = float(datum) if datum is not None else float(run.project.datum_offset_ft or 0.0)
    hms, _ = hms_model.current(run)
    storm = {"t": hms.t_hr, "inflow": hms.inflow, "outflow": hms.outflow, "elev": hms.elev, "side": hms.side, "begins": hms_model._start(settings.hms(run)).isoformat()} if hms is not None else None
    record = {k: x["value"] for k, x in run.record.values.items()}
    try:
        curve = _storage(run, datum)
    except (HecError, KeyError, ValueError, TypeError):
        curve = None
    try:
        meta = json.loads((ras_model.folder(run) / "openeap_run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    dam = d.model_dump(mode="json")
    dam["normal_storage_acft"], dam["max_storage_acft"], dam["acft_by"] = reservoir.to_check_with(run)
    dam["surface_area_acres"] = reservoir.acres(run.evidence(), d, run.project.datum_offset_ft) or d.surface_area_acres
    out = known(flood, dam, record, datum, curve, storm, values, suggested, *((reach.sections, reach.side_streams, reach.crossings, reach.mean_flow) if reach else ()),
                foot_ft=meta.get("foot_ft"), bottom_ft=run.project.breach.bottom_elev_ft, river=_river(run, reach, values) if reach else (), end=reach.river_end if reach else None)
    if meta.get("fema_sections"):
        out["fema"] = meta["fema_sections"]
    if flood == "sunny_day" and values:
        out["reach"]["held_cfs"] = ras_settings.runs_off(run, values)  # comes in all the time so that the lake stays at the level from which the dam fails
    return _above(run, out, values, d.crest + datum)


def _above(run, out: dict[str, Any], values: dict, crest: float) -> dict[str, Any]:
    """The same with the floods of the dams above that fail too: more water, and on a sunny day a dam that fails when they have filled its reservoir."""
    from ..hec import dams_above

    b = out.get("breach")
    ws = dams_above.waves(run, values) if b else []
    if ws:
        out["above"] = {"acft": sum(w.acft for w in ws)}
        start, held = sunny_day.calm(run.record)
        start = float(start or 0.0)
        b["volume_acft"] = float((held if out["flood"] == "sunny_day" else b["volume_acft"]) or 0.0) + sum(w.acft for w in ws)  # before the flood from above comes, which is counted by itself
        b.update(peak_cfs=None, peak_hr=None, regressions={})
        wave = dams_above.sunny(run, values, start, 1.0)
        late = wave.fails(values)
        if out["flood"] == "sunny_day":
            out["above"]["peak_cfs"] = float(wave.inflow.max())
        if out["flood"] == "sunny_day" and late is not None:
            b.update(pool_ft=late[0] - run.project.dam.crest + crest, **({"mode": "overtopping"} if wave.tops_hr is not None else {}))
        storm = out.get("storm")
        if out["flood"] == "sdf" and storm:  # the reservoir gets the storm's flood and theirs
            t, first = np.asarray(storm["t"], float), storm["start_hr"]
            fails = t[dams_above.fails_at(np.asarray(storm["pool"], float) - crest + run.project.dam.crest, float(values["sdf_trigger_ft"]))]
            storm["inflow"] = dams_above.with_storm(ws, t - first, np.asarray(storm["inflow"], float), max(float(fails) - first, 0.0)).tolist()
    return out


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
