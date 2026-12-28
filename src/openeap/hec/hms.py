"""HEC-HMS setup package.

Writes the parameters an engineer enters in HEC-HMS for the SDF run, the design
hyetograph as a paste-ready table (Time-Series Data > Precipitation Gage > Manual
Entry), and the reservoir elevation-storage-discharge table. The HMS run is then a
check on OpenEAP's screening routing, and vice versa.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from ..plain import take_away, write_text

SHEETS = ("hms_setup.md", "hms_hyetograph.csv", "hms_elev_storage_discharge.csv")


def write_setup(run, outdir: Path) -> list[Path]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    d, h, rec = run.project.dam, run.project.hydrology, run.record
    if rec.get("sdf.peak_inflow_cfs") is None:  # the hydrology gate says what the design flood still needs. Without it there is no storm to set up, and the sheets of an earlier one would be taken for today's
        for name in SHEETS:
            take_away(outdir / name)
        return []
    res = run.reservoir()
    md = [
        f"# HEC-HMS setup for {d.name} (OpenEAP)",
        "",
        "## Basin model",
        "",
        "| Element | Field | Value |",
        "|---|---|---|",
        f"| Subbasin | Area | {d.drainage_area_sqmi} sq mi |",
        "| Subbasin | Loss Method | SCS Curve Number |",
        f"| Subbasin | Curve Number | {h.curve_number:g} |",
        f"| Subbasin | Initial Abstraction | {0.2 * (1000 / h.curve_number - 10):.2f} in (0.2 S) |",
        "| Subbasin | Transform Method | SCS Unit Hydrograph, Standard (PRF 484) |",
        f"| Subbasin | Lag Time | {rec.get('sdf.lag_hr', 0) * 60:.1f} min |",
        "| Reservoir | Method | Outflow Structures, or Outflow Curve: Elevation-Storage-Discharge (table below) |",
        f"| Reservoir | Initial Condition | Elevation {rec.get('sdf.start_pool_elev_ft')} ft |",
        f"| Reservoir | Dam Top | Elevation {d.crest:g} ft, length {d.crest_length_ft:g} ft, coefficient 2.6 |",
        "",
        "## Meteorologic model",
        "",
        f"Design storm: {rec.get('sdf.storm')}. Enter `hms_hyetograph.csv` as a precipitation gage "
        f"({h.timestep_min:g}-minute incremental depths) and use the Specified Hyetograph method.",
        f"Ratio applied to the flood hydrograph: {run.cache.get('flow_ratio', 1.0):g} ({f'brings it to the peak of {h.sdf_peak_cfs:,.0f} cfs from a study' if h.sdf_peak_cfs else rec.get('sdf.requirement')}). "
        "Enter it as the Ratio in the Simulation Run when it is not 1; the regulator's percentages apply to the flow, "
        "not to the rainfall.",
        "",
        "## Control specifications",
        "",
        f"Time interval {h.timestep_min:g} minutes; duration at least 48 hours.",
        "",
        "## Expected results (OpenEAP screening)",
        "",
        f"- Peak inflow: {rec.get('sdf.peak_inflow_cfs'):,} cfs",
        f"- Peak outflow: {rec.get('sdf.peak_outflow_cfs'):,} cfs",
        f"- Peak pool: {rec.get('sdf.peak_pool_elev_ft')} ft (dam crest {d.crest:g} ft)",
        "",
        "Differences larger than about 10% in peak outflow usually mean a different lag, storage curve, or outlet rating.",
    ]
    setup, hyetograph, curve = (outdir / name for name in SHEETS)
    write_text(setup, "\n".join(md))
    files = [setup]

    storm = run.cache.get("sdf_storm_increments")
    if storm is not None:
        dt = h.timestep_min
        with open(hyetograph, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["time_min", "incremental_precip_in"])
            for i, v in enumerate(storm, start=1):
                w.writerow([f"{i * dt:g}", f"{v:.4f}"])
        files.append(hyetograph)

    with open(curve, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["elevation_ft", "storage_acft", "discharge_cfs"])
        for e in np.linspace(d.normal_pool_elev_ft or d.streambed_elev_ft, d.crest + 8.0, 40):
            w.writerow([f"{e:.2f}", f"{res.elev_storage(float(e)):.1f}", f"{res.outflow(float(e)):.0f}"])
    files.append(curve)
    return files
