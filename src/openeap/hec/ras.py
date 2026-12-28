"""HEC-RAS setup sheet, for an engineer who builds the model by hand, and results import.

OpenEAP builds and runs HEC-RAS itself (ras_model.py). This module writes the same inputs as
a sheet: the breach data for the RAS "Dam Breach (Plan Data)" editor, plus the reservoir and
boundary tables. It also reads results in the exchange format, whether OpenEAP's own runs or
the engineer's export, for the hydraulics gate. Format: docs/ras_results_format.md
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..breach import NAMES
from ..plain import Unreadable, number, read_rows, read_text, read_typed, write_text
from . import other_dams_results, road_report


def write_setup(run, outdir: Path) -> list[Path]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    d, rec = run.project.dam, run.record
    res = run.reservoir()
    files = []

    # 0. the plans to run: one per limit the regulator requires on the maps
    from ..eap.scenarios import rule_for, scenario

    rule = rule_for(run.project)
    lines = [
        f"# HEC-RAS plans for {d.name} (OpenEAP setup sheet)",
        "",
        f"Limits the EAP must map: {rule.name}, {rule.class_name} ({rule.source}).",
        f"{' '.join(rule.ref.split())}",
        "" if not rule.merge else f"{rule.merge}",
        "",
        "| Plan (scenario id) | Required on the maps | What to run |",
        "|---|---|---|",
    ]
    for sid in rule.all + [x for x in ("sdf_no_breach",) if x not in rule.all]:
        sc = scenario(sid)
        lines.append(f"| {sc['label']} (`{sid}`) | {'yes' if sid in rule.required else 'no (GIS files, arrival reference)'} "
                     f"| {' '.join(sc['plan'].split())} |")
    lines += [
        "",
        "Export for each plan (docs/ras_results_format.md):",
        "- `inundation_<scenario id>.geojson`: the limit, the ground where the maximum depth is over 0.1 ft",
        "  (RAS Mapper Depth (Max), exported as polygons in WGS84). OpenEAP drops separate ponds, closes dry gaps",
        "  under 25 ft and fills small dry islands, and says so on the maps.",
        "- `profiles.csv` and `structures.csv` rows for the plan. Arrival time is when the water is 1 ft above the",
        "  dam-intact run's water surface (FEMA P-946 Section 11.3.2.5), measured from the start of the breach;",
        "  OpenEAP rounds arrival and peak times to 5 minutes on the maps.",
    ]
    dams = rec.get("cascade.dams") or []
    if dams:
        lines += _cascade_plan(d, dams)
    if rule.gis:
        lines += ["", f"GIS deliverable: {rule.gis.get('note', '')}. OpenEAP writes these to out/maps/gis/."]
    p = outdir / "ras_plans.md"
    write_text(p, "\n".join(lines) + "\n")
    files.append(p)

    # 1. breach data per scenario, named as in the RAS Breach Data editor
    lines = [
        f"# HEC-RAS breach data for {d.name} (OpenEAP setup sheet)",
        "",
        "Enter these in Plan Data > Dam Breach > Breach Data (User Entered Data, Linear progression).",
        "Elevations are on the project datum; convert to the RAS terrain datum before entry.",
        "",
    ]
    for sid in ("sunny_day", "sdf"):
        m = rec.get(f"breach.{sid}.selected_method")
        if not m:
            continue
        mode = rec.get(f"breach.{sid}.mode")
        hw = rec.get(f"breach.{sid}.hw_ft")
        z = rec.get(f"breach.{sid}.selected_z")
        lines += [
            f"## Scenario: {rec.get(f'breach.{sid}.label')}",
            "",
            "| RAS field | Value |",
            "|---|---|",
            "| Breach Method | User Entered Data |",
            "| Center Station | (dam centerline at the maximum section; set from geometry) |",
            f"| Final Bottom Width | {rec.get(f'breach.{sid}.selected_bottom_width_ft')} ft |",
            f"| Final Bottom Elevation | {run.project.breach_bottom:g} ft |",
            f"| Left Side Slope | {z} |",
            f"| Right Side Slope | {z} |",
            f"| Breach Weir Coef | {'3.1 (the RAS manual gives 3.1 to 3.3 for concrete arch dams)' if d.dam_type == 'concrete_arch' else '2.6 (overtopping) / 3.0 (piping), adjust per RAS manual'} |",
            f"| Full Formation Time | {rec.get(f'breach.{sid}.selected_tf_hr')} hr |",
            f"| Failure Mode | {'Overtop' if mode == 'overtopping' else 'Piping'} |",
        ]
        if mode == "piping":
            lines += [
                "| Piping Coefficient | 0.5 |",
                f"| Initial Piping Elev | {run.project.breach_bottom + 0.5 * hw:.1f} ft |",
            ]
        lines += [
            f"| Trigger | WS Elev = {rec.get(f'breach.{sid}.failure_pool_elev_ft')} ft |",
            "| Breach Progression | Linear |",
            "",
            f"Method: {NAMES.get(m, m)}. Screening peak outflow {rec.get(f'breach.{sid}.peak_outflow_cfs'):,} cfs "
            f"at {rec.get(f'breach.{sid}.time_to_peak_hr')} hr after breach initiation (use to check the RAS result).",
            "",
        ]
    for c in dams:
        lines += _cascade_breach_data(c)
    p = outdir / "ras_breach_data.md"
    write_text(p, "\n".join(lines))
    files.append(p)

    # 2. elevation-storage for the RAS storage area
    p = outdir / "ras_storage_area_elev_volume.csv"
    top = d.crest + 10.0
    elevs = np.linspace(d.streambed_elev_ft, top, 41)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["elevation_ft", "volume_acft"])
        for e in elevs:
            w.writerow([f"{e:.2f}", f"{res.elev_storage(float(e)):.1f}"])
    files.append(p)

    # 3. SDF inflow hydrograph for the storage-area upstream boundary, and the dam-intact outflow
    src = run.outdir / "sdf_routing.csv"
    if src.exists():
        for name, col in (("ras_sdf_inflow.csv", "inflow_cfs"), ("ras_sdf_outflow_dam_intact.csv", "outflow_cfs")):
            p = outdir / name
            with open(src, encoding="utf-8") as fi, open(p, "w", newline="", encoding="utf-8") as fo:
                r = csv.DictReader(fi)
                if col not in (r.fieldnames or []):
                    continue
                w = csv.writer(fo)
                w.writerow(["time_hr", "flow_cfs"])
                for row in r:
                    w.writerow([row["time_hr"], row[col]])
            files.append(p)

    # 4. side streams below the dam: lateral inflows
    rows = rec.get("side_streams") or []
    if rows:
        lines = [
            f"# Side streams below {d.name} (OpenEAP setup sheet)",
            "",
            "Side streams that join the mainstem below the dam (NHDPlus V2). River miles are measured down the NHDPlus",
            "flow line from the dam. For the breach during the design flood, enter each modeled stream as a Lateral Inflow",
            "Hydrograph at the first cross section below its confluence (time 0 = start of the design storm, the same",
            "clock as ras_sdf_inflow.csv): columns of ras_side_stream_inflows.csv. One storm covers the dam's watershed and",
            "the side streams, so for a PMF-based design flood each stream gets the HMR-51 depth for the combined drainage",
            "area at its confluence (the Storm column), or the dam's own PMP where the maps of HMR-51 do not reach, as in",
            "the West; a frequency-based storm keeps the dam's point depth.",
            "The dam's own inflow keeps the PMP for its drainage area alone (the most severe storm for the dam), so the",
            "dam's depth is no lower than its side streams'. The hydrographs already carry the design-flood ratio.",
            "",
            "Run the design flood twice with the same side-stream inflows, with and without the breach. Below a large side",
            "stream its own flood can be bigger than the breach flood; the difference between the two runs (depth and",
            "arrival time) is what the breach adds, and that incremental effect is what the inundation maps must show",
            "(FEMA P-946). For the sunny-day breach use a normal flow: the NHDPlus EROM mean annual flow where shown.",
            "A receiving river (larger than the stream it receives) can back water up the dam's stream; carry it as its",
            "own reach or a stage boundary if HEC-RAS shows the tailwater rising at the confluence.",
            "",
            "| Side stream | River mile | Drainage area (sq mi) | CN | Lag (hr) | Storm (in) | Design-storm peak (cfs) | Mean annual flow (cfs) | Note |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for r in rows:
            note = ("receiving river" + ("" if r.get("peak_cfs") else ": set its flow") if r.get("receiving_river")
                    else ("" if r.get("peak_cfs") else "not modeled"))
            cells = [r["name"], f"{r['river_mile']:g}", f"{r['drainage_area_sqmi']:g}", _cell(r.get("curve_number")),
                     _cell(r.get("lag_hr")), _cell(r.get("storm_in")), f"{r['peak_cfs']:,}" if r.get("peak_cfs") else "",
                     _cell(r.get("mean_flow_cfs")), note]
            lines.append("| " + " | ".join(cells) + " |")
        p = outdir / "ras_side_streams.md"
        write_text(p, "\n".join(lines) + "\n")
        files.append(p)
        src = run.outdir / "side_stream_inflows.csv"
        if src.exists():
            p = outdir / "ras_side_stream_inflows.csv"
            write_text(p, read_text(src))
            files.append(p)

    # 5. downstream locations as RAS Mapper reference points, and the screening corridor they were found in
    locs = run.project.downstream
    if locs:
        feats = [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [s.longitude, s.latitude]},
                  "properties": {"name": s.name, "kind": s.kind, "river_mile": s.river_mile, "count": s.count,
                                 "population": s.population, "note": s.note}} for s in locs]
        p = outdir / "ras_downstream_locations.geojson"
        write_text(p, json.dumps({"type": "FeatureCollection", "features": feats}, indent=1))
        files.append(p)
    ev = run.evidence()
    fl = ev.get("downstream.screening_flood") if ev is not None else []
    if fl and fl[-1].value and fl[-1].value.get("sections"):
        from ..research.downstream import corridor_polygon

        f = fl[-1]
        p = outdir / "screening_corridor.geojson"
        write_text(p, json.dumps({"type": "FeatureCollection", "features": [{
            "type": "Feature", "geometry": corridor_polygon(f.value),
            "properties": {"what": "OpenEAP screening corridor (not an inundation map)", "q_cfs": f.value["q_cfs"],
                           "method": f.method}}]}, indent=1))
        files.append(p)
    return files


def _place(c: dict) -> str:
    if c["position"] == "upstream":
        return "upstream" + (f", about {c['distance_mi']:g} miles" if c.get("distance_mi") else "")
    return f"river mile {c['river_mile']:g}" if c.get("river_mile") is not None else "downstream"


def _cascade_plan(d, dams: list[dict]) -> list[str]:
    """What to add to the plans for the dams the engineer said fail too."""
    lines = ["", "## Cascade failure", "",
             "The HEC-RAS model that OpenEAP builds has these dams in it already. What follows is for a model of your own.", "",
             "These dams fail too, by the engineer's decision (cascade_dams in project.yaml). Put each one in the model as an",
             "inline structure (1D) or a 2D area connection with its own breach data (ras_breach_data.md), in both breach",
             "plans. The dam-intact plan has no breach at any dam.", "",
             "| Dam | Where | Height (ft) | Storage at top of dam (ac-ft) | Trigger |", "|---|---|---|---|---|"]
    for c in dams:
        trig = ("sunny-day plan: piping at its normal pool; SDF plan: its pool at the top of dam" if c["position"] == "upstream"
                else "its pool reaches the top of dam")
        lines.append(f"| {c['name']}{' (' + c['nid_id'] + ')' if c.get('nid_id') else ''} | {_place(c)} | {c['height_ft']:g} | "
                     f"{c['storage_acft']:,} | {trig} |")
    lines.append("")
    if any(c["position"] == "downstream" for c in dams):
        lines += ["Start each downstream reservoir at its normal pool in the sunny-day plan. In the SDF plan let the storm flow fill",
                  "it before the breach flood arrives. Because the breach starts only when the water reaches the crest, the run also",
                  "tests the decision: if the dam is never overtopped its breach does not start, so tell the engineer.", ""]
    if any(c["position"] == "upstream" for c in dams):
        lines += [f"When an upstream dam fails, {d.name} fails when the wave brings its pool to the top of dam: use that trigger",
                  "in place of the one in ras_breach_data.md, and keep the breach dimensions.", ""]
    return lines + ["List the dams in the exported model.yaml (`cascade_dams: ["
                    + ", ".join(c["key"] for c in dams) + "]`), so that OpenEAP knows the runs include them.",
                    "Reference: FERC Engineering Guidelines Ch. 6, Section 6-3.2.2 H; FEMA P-946 (2013), Section 4.5."]


def _cascade_breach_data(c: dict) -> list[str]:
    return [f"## Cascade failure: {c['name']}, {_place(c)}", "",
            "Heights are above its streambed; add its bed elevation from the RAS terrain.", "",
            "| RAS field | Value |", "|---|---|", "| Breach Method | User Entered Data |",
            f"| Final Bottom Width | {c['bottom_width_ft']:g} ft |", "| Final Bottom Elevation | its streambed |",
            f"| Left Side Slope | {c['z']:g} |", f"| Right Side Slope | {c['z']:g} |",
            "| Breach Weir Coef | 2.6 (overtopping), adjust per RAS manual |",
            f"| Full Formation Time | {c['tf_hr']:g} hr |", "| Failure Mode | Overtop |",
            f"| Trigger | WS Elev = its streambed + {c['height_ft']:g} ft (top of dam) |", "| Breach Progression | Linear |", "",
            f"Method: {NAMES.get(c['method'], c['method'])} ({c['reference']}){'; ' + c['notes'] if c['notes'] else ''}. Height {c['height_ft']:g} ft, storage "
            f"{c['storage_acft']:,} ac-ft at the top of dam" + (f", {c['normal_storage_acft']:,.0f} ac-ft at normal pool"
                                                              if c.get("normal_storage_acft") else "")
            + (f", spillway {c['max_discharge_cfs']:,.0f} cfs" if c.get("max_discharge_cfs") else "")
            + f" (NID). Screening peak outflow {c['peak_cfs']:,} cfs.", ""]


def _cell(v) -> str:
    return "" if v is None else f"{v:g}" if isinstance(v, (int, float)) else str(v)


@dataclass
class RasResults:
    meta: dict
    scenarios: dict[str, list[dict]] = field(default_factory=dict)
    structures: list[dict] = field(default_factory=list)
    hydrographs: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    inundation: dict[str, dict] = field(default_factory=dict)
    goes_on: dict[str, list[dict]] = field(default_factory=dict)  # where a limit is no shore: the model ends there and the flood goes on (GeoJSON lines)
    roads: list[dict] = field(default_factory=list)  # what stood at each road, and what the flood did there: see road_report.py
    other_dams: list[dict] = field(default_factory=list)  # what each other dam on the stream did: see other_dams_results.py


def _rows(path: Path, words: tuple[str, ...], needs: tuple[str, ...]) -> list[dict]:
    """The rows of a table of results, as numbers but for the columns that hold words. Unreadable, with the place, where a user's own table has something else."""
    out = []
    for n, row in enumerate(read_rows(path), 2):
        gone = [k for k in needs if k not in row]
        if gone:
            raise Unreadable(f"{path.name} has no column {' and none '.join(gone)}. docs/ras_results_format.md lists the columns.")
        r = {}
        if None in row:
            raise Unreadable(f"{path.name}, line {n} has more cells than the first line has names.")
        for k, v in row.items():
            try:
                r[k] = v if k in words else None if str(v or "").strip().lower() in ("", "nan") else number(v)
            except ValueError as e:
                raise Unreadable(f"{path.name}, line {n}, column {k}: {e}.") from None
        out.append(r)
    return out


def profiles(rdir: Path) -> dict[str, list[dict]]:
    """What each flood does at the cross sections down the river: {scenario: rows}. Unreadable without the file."""
    path, out = Path(rdir) / "profiles.csv", {}
    if not path.exists():
        raise Unreadable(f"There is no profiles.csv in {rdir}.")
    for r in _rows(path, ("scenario", "xs"), ("scenario", "river_mile", "peak_flow_cfs", "peak_wse_ft", "max_depth_ft", "arrival_hr", "peak_hr")):
        out.setdefault(r["scenario"], []).append(r)
    return out


def load_results(rdir: Path) -> RasResults:
    """Unreadable where a file that belongs to them is missing or holds something else."""
    rdir = Path(rdir)
    R = RasResults((read_typed(rdir / "model.yaml") if (rdir / "model.yaml").exists() else {}) or {})
    R.scenarios.update(profiles(rdir))
    sp = rdir / "structures.csv"
    if sp.exists():
        R.structures = _rows(sp, ("scenario", "structure", "over"), ("scenario", "structure", "max_depth_ft", "arrival_hr"))
    for hp in rdir.glob("hydrograph_*.csv"):
        sid = hp.stem.removeprefix("hydrograph_")
        rows = [r for r in _rows(hp, (), ("time_hr", "flow_cfs")) if r["time_hr"] is not None and r["flow_cfs"] is not None]
        R.hydrographs[sid] = (np.array([r["time_hr"] for r in rows]), np.array([r["flow_cfs"] for r in rows]))
    for gp in rdir.glob("inundation_*.geojson"):
        R.inundation[gp.stem.removeprefix("inundation_")] = json.loads(gp.read_text(encoding="utf-8"))
    for gp in rdir.glob("goes_on_*.geojson"):
        R.goes_on[gp.stem.removeprefix("goes_on_")] = json.loads(gp.read_text(encoding="utf-8"))["features"]
    R.roads, R.other_dams = road_report.read(rdir), other_dams_results.read(rdir)
    return R
