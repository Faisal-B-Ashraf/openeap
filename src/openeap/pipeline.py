"""The OpenEAP pipeline: fixed stages, each closed by a validation gate.

    intake -> hydrology -> breach -> hydraulics -> eap

Each stage reads the project and the calculation record, adds computed values with
their method and reference, and returns a GateReport. The next stage starts only
when the previous gate is open (no FAIL, every WARN/SIGNOFF approved by a person).
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import breach as br
from .data import atlas14
from .gates import GateReport, SignoffLog, Status, load_limits, range_check
from .hydrology import Reservoir, design_inflow, route, sdf_requirement
from .project import CalcRecord, HazardClass, Project

STAGES = ["intake", "hydrology", "breach", "hydraulics", "eap"]


@dataclass
class Run:
    project: Project
    outdir: Path
    limits: dict = field(default_factory=load_limits)
    record: CalcRecord = field(default_factory=CalcRecord)
    signoffs: SignoffLog = field(init=False)
    reports: dict[str, GateReport] = field(default_factory=dict)
    cache: dict[str, Any] = field(default_factory=dict)
    offline: bool = False

    def __post_init__(self) -> None:
        self.outdir = Path(self.outdir)
        self.outdir.mkdir(parents=True, exist_ok=True)
        root = Path(self.project.root or ".")
        self.signoffs = SignoffLog(root / "signoffs.yaml")

    # -- helpers -------------------------------------------------------------
    def reservoir(self) -> Reservoir:
        if "reservoir" not in self.cache:
            self.cache["reservoir"] = Reservoir(self.project.dam)
        return self.cache["reservoir"]

    def ddf(self) -> Optional[atlas14.DDF]:
        if "ddf" in self.cache:
            return self.cache["ddf"]
        h = self.project.hydrology
        path = self.project.path(h.atlas14_csv)
        ddf = None
        if path and path.exists():
            ddf = atlas14.parse_csv(path.read_text())
        elif not self.offline:
            cache = path or (self.outdir / "atlas14.csv")
            ddf = atlas14.fetch(self.project.dam.latitude, self.project.dam.longitude, cache)
        self.cache["ddf"] = ddf
        return ddf

    def save(self) -> None:
        self.record.save(self.outdir / "calc_record.json")
        (self.outdir / "gate_report.json").write_text(
            json.dumps({k: v.as_dict() for k, v in self.reports.items()}, indent=2, default=float)
        )

    def gate_open(self, stage: str) -> bool:
        r = self.reports.get(stage)
        return bool(r and r.is_open(self.signoffs))


# =============================================================================
# Stage 1: intake
# =============================================================================


def stage_intake(run: Run) -> GateReport:
    p, d = run.project, run.project.dam
    rep = GateReport("intake")
    rec = run.record

    if p.project.demo:
        rep.add("intake.demo_data", "intake", Status.WARN,
                "Project is flagged as a demonstration; some inputs are assumed and marked as such.",
                value="demo")

    rec.put("dam.name", d.name)
    rec.put("dam.nid_id", d.nid_id, method="NID")
    rec.put("dam.height_ft", d.height_ft, "ft", "NID / user")
    rec.put("dam.crest_length_ft", d.crest_length_ft, "ft", "NID / user")
    rec.put("dam.crest_elev_ft", d.crest, "ft", "project datum")
    rec.put("dam.max_storage_acft", d.max_storage_acft, "ac-ft", "NID / user")
    rec.put("dam.normal_storage_acft", d.normal_storage_acft, "ac-ft", "NID / user")
    rec.put("dam.surface_area_acres", d.surface_area_acres, "acres", "NID / user")
    rec.put("dam.drainage_area_sqmi", d.drainage_area_sqmi, "sq mi", "NID / user")
    rec.put("dam.year_completed", d.year_completed)
    rec.put("dam.latitude", d.latitude)
    rec.put("dam.longitude", d.longitude)

    if d.hazard_class == HazardClass.UNDETERMINED:
        rep.add("intake.hazard_class", "intake", Status.FAIL,
                "Hazard class is Undetermined. Classify the dam (FEMA P-333) before preparing an EAP.",
                "FEMA P-333 (2004)")
    else:
        rep.add("intake.hazard_class", "intake", Status.SIGNOFF,
                f"Confirm hazard potential classification: {d.hazard_class.value}. "
                "This is an engineering and regulatory determination the agent cannot make.",
                "FEMA P-333 (2004)", d.hazard_class.value)

    in_us = (-15 <= d.latitude <= 72) and (-180 <= d.longitude <= -64 or 140 <= d.longitude <= 150)
    rep.add("intake.coordinates", "intake", Status.PASS if in_us else Status.FAIL,
            f"Dam location {d.latitude:.4f}, {d.longitude:.4f} " + ("is inside the U.S. and territories" if in_us else "is outside the U.S.; check sign of longitude"),
            value=f"{d.latitude},{d.longitude}")

    if d.normal_storage_acft > d.max_storage_acft:
        rep.add("intake.storage_order", "intake", Status.FAIL,
                f"Normal storage ({d.normal_storage_acft:,.0f} ac-ft) exceeds max storage ({d.max_storage_acft:,.0f} ac-ft).")
    else:
        rep.add("intake.storage_order", "intake", Status.PASS, "Normal storage is less than or equal to max storage.")

    if d.normal_storage_acft > 0:
        mean_depth = d.normal_storage_acft / d.surface_area_acres
        rec.put("reservoir.mean_depth_normal_ft", round(mean_depth, 2), "ft", "normal storage / surface area")
        ok = 0.5 <= mean_depth <= d.height_ft
        rep.add("intake.mean_depth", "intake", Status.PASS if ok else Status.WARN,
                f"Mean depth at normal pool = {mean_depth:.1f} ft "
                + ("is plausible" if ok else f"is implausible for a {d.height_ft:g} ft dam; check storage and surface area units"),
                value=round(mean_depth, 2), expected=f"0.5 to {d.height_ft:g} ft")

    res = run.reservoir()
    rec.put("reservoir.stage_storage_method", res.fit_note)
    rec.put("dam.normal_pool_elev_ft", round(d.normal_pool_elev_ft, 2) if d.normal_pool_elev_ft is not None else None, "ft", res.fit_note)
    if not d.stage_storage and not res.area_matched:
        rep.add("intake.stage_storage_area", "intake", Status.WARN,
                "The power-law storage curve cannot match both the normal-pool surface area and the storages; "
                "a stage-storage table is needed.", value=res.fit_note)
    if not d.stage_storage:
        rep.add("intake.stage_storage", "intake", Status.WARN,
                "No stage-storage table; using " + res.fit_note + ". Replace with a survey-based curve for final work.",
                value=res.fit_note)

    if not d.outlets:
        rep.add("intake.spillway", "intake", Status.WARN,
                "No spillway defined; all outflow will pass over the dam crest in routing.")
    for o in d.outlets:
        if o.source != "user":
            rep.add(f"intake.outlet.{o.name}", "intake", Status.WARN,
                    f"Outlet '{o.name}' crest {o.crest_elev_ft:.1f} ft, length {o.length_ft:.0f} ft is {o.source}. Verify against record drawings.",
                    value=f"{o.crest_elev_ft:.2f}/{o.length_ft:.1f}")
        if not (d.streambed_elev_ft <= o.crest_elev_ft <= d.crest):
            rep.add(f"intake.outlet_elev.{o.name}", "intake", Status.FAIL,
                    f"Outlet '{o.name}' crest {o.crest_elev_ft} ft is outside streambed-to-crest range.")

    if d.nid_max_discharge_cfs:
        q_crest = res.outflow(d.crest)
        ratio = q_crest / d.nid_max_discharge_cfs
        rec.put("spillway.capacity_at_crest_cfs", round(q_crest), "cfs", "weir equations at top of dam")
        lim = {"warn_below": 0.7, "warn_above": 1.3}
        range_check(rep, "intake.spillway_vs_nid", ratio, lim, "Spillway capacity at crest / NID max discharge", "",
                    "NID maxDischarge field")

    # downstream review
    near = run.cache.get("nearby_dams") or _load_json(p.path("inputs/nearby_dams.json"))
    if near is not None:
        names = [f"{x.get('name')} ({x.get('nidId')})" for x in near if x.get("nidId") != d.nid_id]
        rec.put("downstream.nearby_nid_dams", names, method="NID radius query")
    reviewed = p.downstream_dams_reviewed
    rep.add("intake.downstream_dams", "intake", Status.SIGNOFF,
            "Confirm which NID dams lie downstream within the study reach: "
            + (", ".join(reviewed) if reviewed else "none listed")
            + ". Nearby dams are not necessarily downstream; this needs a map review.",
            value=";".join(reviewed or []))
    if not p.downstream:
        rep.add("intake.downstream_structures", "intake", Status.WARN,
                "No downstream structures listed. Add roads, homes and facilities to report arrival times and depths.")
    else:
        rep.add("intake.downstream_structures", "intake", Status.PASS, f"{len(p.downstream)} downstream locations listed.")
    run.reports["intake"] = rep
    return rep


def _load_json(path: Optional[Path]) -> Any:
    if path and path.exists():
        return json.loads(path.read_text())
    return None


# =============================================================================
# Stage 2: hydrology (SDF)
# =============================================================================


def stage_hydrology(run: Run) -> GateReport:
    d, h = run.project.dam, run.project.hydrology
    rep = GateReport("hydrology")
    rec, lim = run.record, run.limits["hydrology"]

    req = sdf_requirement(d.hazard_class, h.hazard_profile)
    rec.put("sdf.requirement", req.label, method=f"profile '{req.profile}'", reference=req.reference)
    rep.add("hydrology.sdf_requirement", "hydrology", Status.SIGNOFF if req.verify else Status.PASS,
            f"Spillway design flood for a {req.hazard_class} hazard dam under profile '{req.profile}': {req.label}. "
            + ("Profile is a default; confirm against the governing regulation." if req.verify else ""),
            req.reference, req.label)

    ddf = run.ddf()
    if ddf is None:
        rep.add("hydrology.atlas14", "hydrology", Status.FAIL, "No NOAA Atlas 14 table available (offline and no CSV).")
        run.reports["hydrology"] = rep
        return rep
    rec.put("atlas14.source", ddf.meta.get("volume", "NOAA Atlas 14"), reference="NOAA HDSC PFDS")
    for ari in (2, 10, 25, 50, 100, 500, 1000):
        if ari in ddf.depths:
            rec.put(f"atlas14.p24_{ari}yr_in", ddf.depth(ari, 24.0), "in", "NOAA Atlas 14, 24-hr PDS")
    mono = all(
        all(np.diff([ddf.depths[a][k] for k in sorted(ddf.depths[a])]) >= 0) for a in ddf.aris
    ) and all(
        ddf.depths[a2][k] >= ddf.depths[a1][k] for a1, a2 in zip(ddf.aris, ddf.aris[1:]) for k in ddf.depths[a1] if k in ddf.depths[a2]
    )
    rep.add("hydrology.atlas14_monotonic", "hydrology", Status.PASS if mono else Status.FAIL,
            "Atlas 14 depths increase with duration and recurrence interval" if mono else
            "Atlas 14 table is not monotonic; the file may be corrupt or mis-parsed", "NOAA Atlas 14")

    range_check(rep, "hydrology.curve_number", h.curve_number, lim["curve_number"], "Curve number", "", "NRCS NEH 630 Ch. 9")

    if req.kind == "pmf_fraction":
        if h.pmp_24hr_in is None:
            rep.add("hydrology.pmp", "hydrology", Status.FAIL,
                    "SDF is PMF-based but no 24-hr PMP depth was given (HMR-51/52 or a state site-specific PMP study).")
            run.reports["hydrology"] = rep
            return rep
        p1000 = ddf.depth(max(ddf.aris), 24.0)
        ratio = h.pmp_24hr_in / p1000
        rec.put("pmp.p24_in", h.pmp_24hr_in, "in", h.pmp_source or "user-supplied")
        rec.put("pmp.ratio_to_1000yr", round(ratio, 2), "", "PMP / Atlas 14 1000-yr 24-hr")
        if ratio <= 1.0:
            rep.add("hydrology.pmp_vs_atlas14", "hydrology", Status.FAIL,
                    f"PMP ({h.pmp_24hr_in:.1f} in) does not exceed the 1000-yr 24-hr depth ({p1000:.1f} in).", value=round(ratio, 2))
        else:
            range_check(rep, "hydrology.pmp_vs_atlas14", ratio, {"warn_below": 1.5, "warn_above": 5.0},
                        "PMP / 1000-yr 24-hr rainfall", "", "typical CONUS range, HMR-51 vs NOAA Atlas 14")
        if not h.pmp_source:
            rep.add("hydrology.pmp_source", "hydrology", Status.WARN, "PMP depth has no source. Cite HMR-51/52 or the state PMP study.",
                    value=h.pmp_24hr_in)
        else:
            rep.add("hydrology.pmp_source", "hydrology", Status.SIGNOFF, f"Confirm PMP depth {h.pmp_24hr_in} in from: {h.pmp_source}",
                    value=h.pmp_24hr_in)

    try:
        q_in, info = design_inflow(d, h, ddf, req)
    except ValueError as e:
        rep.add("hydrology.inflow", "hydrology", Status.FAIL, str(e))
        run.reports["hydrology"] = rep
        return rep
    dt = h.timestep_min / 60.0
    run.cache["sdf_storm_increments"] = info["storm_increments_in"]
    run.cache["pmf_ratio"] = info["pmf_ratio"]
    err_uh = abs(info["uh_raw_volume_in"] - 1.0) * 100
    rep.add("hydrology.uh_volume", "hydrology", Status.PASS if err_uh <= lim["uh_volume_tolerance_pct"] else Status.WARN,
            f"Discretized SCS unit hydrograph holds {info['uh_raw_volume_in']:.3f} in before normalization ({err_uh:.1f}% error).",
            "NRCS NEH 630 Ch. 16", round(err_uh, 3), f"<= {lim['uh_volume_tolerance_pct']}%")
    if info["runoff_in"] > info["rain_in"] + 1e-9:
        rep.add("hydrology.runoff_le_rain", "hydrology", Status.FAIL, "Runoff exceeds rainfall.")
    else:
        rep.add("hydrology.runoff_le_rain", "hydrology", Status.PASS,
                f"Runoff {info['runoff_in']:.2f} in <= rainfall {info['rain_in']:.2f} in.", value=round(info["runoff_in"], 3))

    res = run.reservoir()
    start = d.normal_pool_elev_ft if h.starting_pool == "normal" else min(o.crest_elev_ft for o in d.outlets)
    rr = route(res, q_in, dt, start)
    run.cache["sdf_routing"] = rr
    rec.put("sdf.storm", info["storm"], method=h.storm_method)
    rec.put("sdf.rain_in", round(info["rain_in"], 2), "in")
    rec.put("sdf.runoff_in", round(info["runoff_in"], 2), "in", f"SCS CN = {h.curve_number:g}", "NRCS NEH 630 Ch. 10")
    rec.put("sdf.lag_hr", round(info["lag_hr"], 2), "hr", info.get("lag_method", "user"))
    rec.put("sdf.peak_inflow_cfs", round(rr.peak_inflow), "cfs", "SCS unit hydrograph", "NRCS NEH 630 Ch. 16")
    rec.put("sdf.peak_outflow_cfs", round(rr.peak_outflow), "cfs", "level-pool routing", "HEC-HMS Tech. Ref.")
    rec.put("sdf.peak_pool_elev_ft", round(rr.peak_elev, 2), "ft", "level-pool routing")
    rec.put("sdf.start_pool_elev_ft", round(start, 2), "ft")
    rec.put("sdf.time_of_peak_pool_hr", round(float(rr.t_hr[rr.elev.argmax()]), 2), "hr")
    rec.put("sdf.mass_balance_error_pct", round(rr.mass_balance_error_pct, 4), "%")

    mb = abs(rr.mass_balance_error_pct)
    rep.add("hydrology.mass_balance", "hydrology", Status.PASS if mb <= lim["routing_mass_balance_pct"] else Status.FAIL,
            f"Routing volume balance error {rr.mass_balance_error_pct:.3f}% (inflow - outflow - change in storage).",
            value=round(mb, 4), expected=f"<= {lim['routing_mass_balance_pct']}%")
    if rr.peak_outflow > rr.peak_inflow * 1.001:
        rep.add("hydrology.attenuation", "hydrology", Status.FAIL, "Routed peak outflow exceeds peak inflow; routing is unstable.")
    else:
        rep.add("hydrology.attenuation", "hydrology", Status.PASS,
                f"Peak outflow {rr.peak_outflow:,.0f} cfs <= peak inflow {rr.peak_inflow:,.0f} cfs.")
    over = rr.peak_elev - d.crest
    rec.put("sdf.overtopping_depth_ft", round(max(over, 0.0), 2), "ft")
    rec.put("sdf.freeboard_ft", round(max(-over, 0.0), 2), "ft")
    if over > 0:
        rep.add("hydrology.overtopping", "hydrology", Status.WARN,
                f"The SDF ({req.label}) overtops the dam by {over:.2f} ft. Spillway capacity is inadequate for the SDF; "
                "the hydrologic breach is modeled as overtopping.", value=round(over, 2))
    else:
        rep.add("hydrology.overtopping", "hydrology", Status.PASS,
                f"The SDF passes with {-over:.2f} ft of freeboard; the hydrologic breach is modeled as piping at peak pool.",
                value=round(-over, 2))
    _write_hydrograph(run.outdir / "sdf_routing.csv", rr)
    run.reports["hydrology"] = rep
    return rep


def _write_hydrograph(path: Path, rr) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_hr", "inflow_cfs", "outflow_cfs", "pool_elev_ft", "storage_acft"])
        for row in zip(rr.t_hr, rr.inflow, rr.outflow, rr.elev, rr.storage_acft):
            w.writerow([f"{row[0]:.4f}", f"{row[1]:.1f}", f"{row[2]:.1f}", f"{row[3]:.3f}", f"{row[4]:.2f}"])


# =============================================================================
# Stage 3: breach
# =============================================================================


def breach_scenarios(run: Run) -> list[dict]:
    d = run.project.dam
    rr = run.cache.get("sdf_routing")
    pool_sunny = run.project.breach.piping_pool_elev_ft or d.normal_pool_elev_ft
    scen = [{
        "id": "sunny_day",
        "label": "Sunny-day (fair weather) piping failure at normal pool",
        "mode": "piping",
        "failure_elev": pool_sunny,
        "inflow_cfs": 0.0,
    }]
    if rr is not None:
        overtop = rr.peak_elev > d.crest
        scen.append({
            "id": "sdf",
            "label": ("Hydrologic overtopping failure during the SDF" if overtop else "Hydrologic piping failure at SDF peak pool"),
            "mode": "overtopping" if overtop else "piping",
            "failure_elev": rr.peak_elev,
            "inflow_cfs": rr.peak_inflow,
        })
    return scen


def stage_breach(run: Run) -> GateReport:
    d = run.project.dam
    rep = GateReport("breach")
    rec = run.record
    key = "breach_earthen_engineered" if d.construction == "engineered" else "breach_earthen_non_engineered"
    L, spread, pk = run.limits[key], run.limits["breach_method_spread"], run.limits["peak_flow"]
    res = run.reservoir()
    if d.dam_type not in ("earthen", "rockfill"):
        rep.add("breach.dam_type", "breach", Status.FAIL,
                f"Breach regressions in OpenEAP apply to embankment dams; '{d.dam_type}' needs a structure-specific failure mode.")
        run.reports["breach"] = rep
        return rep

    results = {}
    for sc in breach_scenarios(run):
        sid = sc["id"]
        hw = sc["failure_elev"] - d.streambed_elev_ft
        hb = d.height_ft
        vw = res.elev_storage(sc["failure_elev"])
        x = br.BreachInputs(sc["mode"], hw, hb, vw, d.crest_length_ft)
        ens = br.ensemble(x)
        rec.put(f"breach.{sid}.label", sc["label"])
        rec.put(f"breach.{sid}.mode", sc["mode"])
        rec.put(f"breach.{sid}.hw_ft", round(hw, 2), "ft", "failure pool - streambed")
        rec.put(f"breach.{sid}.vw_acft", round(vw), "ac-ft", run.reservoir().fit_note)
        rec.put(f"breach.{sid}.failure_pool_elev_ft", round(sc["failure_elev"], 2), "ft")

        if hw <= 0:
            rep.add(f"breach.{sid}.head", "breach", Status.FAIL, f"{sc['label']}: no head on the breach (hw = {hw:.2f} ft).")
            continue
        if hw > hb + 15:
            rep.add(f"breach.{sid}.head", "breach", Status.WARN,
                    f"{sc['label']}: pool is {hw - hb:.1f} ft above the crest at failure; check routing and dam crest elevation.", value=round(hw, 2))

        sims = {}
        selected = run.project.breach.selected_method or "froehlich_2008"
        for e in ens["objects"]:
            m = e.method
            n_before = len(rep.checks)
            rec.put(f"breach.{sid}.{m}", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.as_dict().items()},
                    method=m, reference=e.reference)
            if e.bavg_ft is not None:
                range_check(rep, f"breach.{sid}.{m}.width", e.bavg_ft / hb, L["width_over_height"],
                            f"{sc['label']} / {m}: average breach width / dam height", "", L["source"])
                if e.bavg_ft > d.crest_length_ft:
                    rep.add(f"breach.{sid}.{m}.width_vs_crest", "breach", Status.FAIL,
                            f"{m}: average breach width {e.bavg_ft:.0f} ft exceeds the crest length {d.crest_length_ft:.0f} ft.")
                bw = e.bottom_width_ft
                if bw is not None and bw < 0:
                    rep.add(f"breach.{sid}.{m}.bottom_width", "breach", Status.FAIL,
                            f"{m}: negative breach bottom width ({bw:.1f} ft); side slope too flat for this width.")
            if e.z is not None:
                range_check(rep, f"breach.{sid}.{m}.z", e.z, L["side_slope_z"], f"{m}: breach side slope (H:1V)", "", L["source"])
            if e.tf_hr is not None:
                range_check(rep, f"breach.{sid}.{m}.tf", e.tf_hr, L["failure_time_hr"], f"{m}: breach formation time", "hr", L["source"])
            if e.bavg_ft is not None and e.tf_hr is not None:
                init = d.crest if sc["mode"] == "overtopping" else d.streambed_elev_ft + 0.5 * hw
                h = br.simulate_breach(e, res, sc["failure_elev"], d.streambed_elev_ft, init, sc["inflow_cfs"])
                sims[m] = h
                rec.put(f"breach.{sid}.{m}.sim_peak_cfs", round(h.peak_cfs), "cfs", "DAMBRK breach weir + level pool", "Fread (1988)")
                rec.put(f"breach.{sid}.{m}.sim_time_to_peak_hr", round(h.time_to_peak_hr, 2), "hr")
            if m != selected:  # alternatives are context for the PE, not gate items
                for c in rep.checks[n_before:]:
                    if c.status != Status.PASS:
                        c.status = Status.INFO
                        c.message += " (alternative method, not selected)"

        w_spread, t_spread = ens["width_spread"], ens["tf_spread"]
        rep.add(f"breach.{sid}.width_spread", "breach",
                Status.PASS if w_spread <= spread["width_ratio_warn"] else Status.WARN,
                f"{sc['label']}: breach widths differ by a factor of {w_spread:.2f} across methods.",
                spread["source"], round(w_spread, 3), f"<= {spread['width_ratio_warn']}")
        rep.add(f"breach.{sid}.tf_spread", "breach",
                Status.PASS if t_spread <= spread["tf_ratio_warn"] else Status.WARN,
                f"{sc['label']}: failure times differ by a factor of {t_spread:.2f} across methods.",
                spread["source"], round(t_spread, 3), f"<= {spread['tf_ratio_warn']}")

        regs = ens["peak_regressions"]
        for k, v in regs.items():
            rec.put(f"breach.{sid}.qp_{k}_cfs", round(v["qp_cfs"]), "cfs", k, v["reference"])
        reg_median = float(np.median([v["qp_cfs"] for v in regs.values()]))
        rec.put(f"breach.{sid}.qp_regression_median_cfs", round(reg_median), "cfs", "median of peak-flow regressions")

        if selected not in sims:
            rep.add(f"breach.{sid}.selection", "breach", Status.FAIL,
                    f"Selected method '{selected}' has no full geometry; choose froehlich_2008, froehlich_1995 or von_thun_1990.")
            continue
        hsel = sims[selected]
        ratio = hsel.peak_cfs / reg_median
        range_check(rep, f"breach.{sid}.peak_vs_regression", ratio, pk["sim_vs_regression_median"],
                    f"{sc['label']}: simulated peak ({selected}) / regression median", "", pk["source"])
        est = next(e for e in ens["objects"] if e.method == selected)
        rec.put(f"breach.{sid}.selected_method", selected)
        rec.put(f"breach.{sid}.selected_bavg_ft", round(est.bavg_ft, 1), "ft", selected, est.reference)
        rec.put(f"breach.{sid}.selected_bottom_width_ft", round(est.bottom_width_ft, 1), "ft", selected)
        rec.put(f"breach.{sid}.selected_z", est.z, "H:1V", selected)
        rec.put(f"breach.{sid}.selected_tf_hr", round(est.tf_hr, 2), "hr", selected, est.reference)
        rec.put(f"breach.{sid}.peak_outflow_cfs", round(hsel.peak_cfs), "cfs", f"{selected} geometry, DAMBRK weir", "Fread (1988)")
        rec.put(f"breach.{sid}.time_to_peak_hr", round(hsel.time_to_peak_hr, 2), "hr")
        rep.add(f"breach.{sid}.selection", "breach", Status.SIGNOFF,
                f"{sc['label']}: approve breach parameters from {selected}: average width {est.bavg_ft:.0f} ft, "
                f"bottom width {est.bottom_width_ft:.0f} ft, side slope {est.z}:1, formation time {est.tf_hr:.2f} hr, "
                f"screening peak outflow {hsel.peak_cfs:,.0f} cfs.",
                est.reference, f"{selected}:{est.bavg_ft:.1f}:{est.tf_hr:.3f}")
        results[sid] = {"scenario": sc, "ensemble": ens, "sims": sims, "selected": selected}
        _write_breach_hydrograph(run.outdir / f"breach_{sid}.csv", hsel)
    run.cache["breach"] = results
    run.reports["breach"] = rep
    return rep


def _write_breach_hydrograph(path: Path, h) -> None:
    step = max(1, int(len(h.t_hr) / 2000))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_hr", "outflow_cfs", "pool_elev_ft"])
        for t, q, e in zip(h.t_hr[::step], h.q_cfs[::step], h.pool_elev[::step]):
            w.writerow([f"{t:.4f}", f"{q:.1f}", f"{e:.3f}"])


# =============================================================================
# Stage 4: hydraulics (import HEC-RAS results and check them)
# =============================================================================

REQUIRED_SCENARIOS = {"sunny_day": Status.FAIL, "sdf": Status.FAIL, "sdf_no_breach": Status.WARN}


def stage_hydraulics(run: Run) -> GateReport:
    from .hec.ras import load_results

    p, d = run.project, run.project.dam
    rep = GateReport("hydraulics")
    rec, lim = run.record, run.limits
    rdir = p.path(p.ras_results_dir) if p.ras_results_dir else None
    if not rdir or not rdir.exists():
        rep.add("hydraulics.results", "hydraulics", Status.FAIL,
                "No HEC-RAS results imported. Run the breach models with the generated inputs, export results "
                "in the OpenEAP CSV format (see docs/ras_results_format.md), and set ras_results_dir.")
        run.reports["hydraulics"] = rep
        return rep
    R = load_results(rdir)
    run.cache["ras"] = R
    meta = R.meta
    rec.put("ras.software", meta.get("software", "unknown"), reference="engineer-supplied results")
    if meta.get("synthetic"):
        rep.add("hydraulics.synthetic", "hydraulics", Status.WARN,
                "These hydraulic results are SYNTHETIC demonstration data, not a HEC-RAS model. Do not use for an actual EAP.",
                value="synthetic")
    for sid, sev in REQUIRED_SCENARIOS.items():
        if sid not in R.scenarios:
            rep.add(f"hydraulics.scenario.{sid}", "hydraulics", sev, f"Results for scenario '{sid}' are missing.",
                    "FEMA P-946 (2013), Ch. 4")
    for sid, rows in R.scenarios.items():
        rows = sorted(rows, key=lambda r: r["river_mile"])
        peaks = [r["peak_flow_cfs"] for r in rows]
        arr = [r["arrival_hr"] for r in rows if r.get("arrival_hr") is not None]
        rec.put(f"ras.{sid}.peak_at_dam_cfs", round(peaks[0]), "cfs", "HEC-RAS")
        rec.put(f"ras.{sid}.reach_length_mi", round(rows[-1]["river_mile"] - rows[0]["river_mile"], 2), "mi", "HEC-RAS")
        if any(b < a - 1e-6 for a, b in zip(arr, arr[1:])):
            rep.add(f"hydraulics.{sid}.arrival_order", "hydraulics", Status.FAIL,
                    f"{sid}: flood-wave arrival time decreases downstream; check the time reference and cross-section order.")
        else:
            rep.add(f"hydraulics.{sid}.arrival_order", "hydraulics", Status.PASS, f"{sid}: arrival times increase downstream.")
        inc = max((b / a - 1) * 100 for a, b in zip(peaks, peaks[1:])) if len(peaks) > 1 else 0.0
        wl = lim["hydraulics"]["peak_increase_downstream_warn_pct"]
        rep.add(f"hydraulics.{sid}.attenuation", "hydraulics", Status.PASS if inc <= wl else Status.WARN,
                f"{sid}: largest downstream increase in peak flow is {max(inc, 0):.1f}%"
                + ("" if inc <= wl else " (confirm a tributary or lateral inflow explains it)"),
                value=round(inc, 2), expected=f"<= {wl}%")
        sc = run.record.get(f"breach.{sid}.peak_outflow_cfs")
        if sc and sid != "sdf_no_breach":
            range_check(rep, f"hydraulics.{sid}.peak_vs_screening", peaks[0] / sc, lim["peak_flow"]["ras_vs_screening"],
                        f"{sid}: HEC-RAS peak at dam / OpenEAP screening peak", "", lim["peak_flow"]["source"])
        if sid in R.hydrographs:
            t, q = R.hydrographs[sid]
            vol = float(np.trapezoid(q, t) * 3600 / 43560)
            avail = run.record.get(f"breach.{sid}.vw_acft")
            if avail:
                inflow_vol = 0.0
                rr = run.cache.get("sdf_routing")
                if sid == "sdf" and rr is not None:
                    inflow_vol = float(np.trapezoid(rr.inflow, rr.t_hr) * 3600 / 43560)
                ratio = vol / (avail + inflow_vol)
                rec.put(f"ras.{sid}.outflow_volume_acft", round(vol), "ac-ft", "integrated HEC-RAS breach hydrograph")
                rep.add(f"hydraulics.{sid}.volume", "hydraulics", Status.PASS if ratio <= 1.05 else Status.FAIL,
                        f"{sid}: breach outflow volume {vol:,.0f} ac-ft vs available {avail + inflow_vol:,.0f} ac-ft "
                        f"(storage plus inflow), ratio {ratio:.2f}.", value=round(ratio, 3), expected="<= 1.05")
        if sid != "sdf_no_breach" and sid not in R.inundation:
            rep.add(f"hydraulics.{sid}.inundation_map", "hydraulics", Status.FAIL,
                    f"No inundation boundary for '{sid}' (expected inundation_{sid}.geojson exported from RAS Mapper).")
    # structures
    names = {s.name for s in p.downstream}
    covered = {r["structure"] for r in R.structures}
    missing = sorted(names - covered)
    if missing:
        rep.add("hydraulics.structures_covered", "hydraulics", Status.WARN,
                "No modeled depth or arrival time for: " + ", ".join(missing), value=";".join(missing))
    elif names:
        rep.add("hydraulics.structures_covered", "hydraulics", Status.PASS, f"All {len(names)} downstream locations have results.")
    by = {}
    for r in R.structures:
        by.setdefault(r["structure"], {})[r["scenario"]] = r
        rec.put(f"ras.structure.{r['structure']}.{r['scenario']}",
                {k: r[k] for k in ("river_mile", "max_depth_ft", "arrival_hr", "peak_hr") if k in r}, method="HEC-RAS")
    thr = lim["hydraulics"]["incremental_rise_ft_significant"]
    worst = 0.0
    for s, sc in by.items():
        if "sdf" in sc and "sdf_no_breach" in sc:
            inc = sc["sdf"]["max_depth_ft"] - sc["sdf_no_breach"]["max_depth_ft"]
            worst = max(worst, inc)
            rec.put(f"ras.structure.{s}.incremental_depth_ft", round(inc, 2), "ft", "SDF breach minus SDF no-breach")
    if worst:
        rec.put("ras.max_incremental_depth_ft", round(worst, 2), "ft")
        flag = worst >= thr and d.hazard_class == HazardClass.LOW
        rep.add("hydraulics.incremental_consequence", "hydraulics", Status.WARN if flag else Status.PASS,
                f"Largest incremental depth at a listed structure is {worst:.1f} ft"
                + (f"; with a Low hazard class this suggests the classification should be revisited" if flag else "."),
                "FEMA P-333; FEMA P-94 incremental consequence", round(worst, 2))
    rep.add("hydraulics.model_review", "hydraulics", Status.SIGNOFF,
            "Confirm the HEC-RAS model (terrain, Manning's n, boundary conditions, breach inputs) was reviewed and matches the approved breach parameters.",
            value=meta.get("software", "unknown"))
    run.reports["hydraulics"] = rep
    return rep


# =============================================================================
# Stage 5: EAP assembly
# =============================================================================


def stage_eap(run: Run, narrative: Optional[dict[str, str]] = None) -> GateReport:
    from .eap.build import build_eap

    rep = GateReport("eap")
    build_eap(run, rep, narrative or {})
    run.reports["eap"] = rep
    return rep


STAGE_FUNCS = {
    "intake": stage_intake,
    "hydrology": stage_hydrology,
    "breach": stage_breach,
    "hydraulics": stage_hydraulics,
    "eap": stage_eap,
}


def run_all(run: Run, stop_at_closed_gate: bool = True, narrative: Optional[dict[str, str]] = None) -> list[GateReport]:
    """Run stages in order. With stop_at_closed_gate, stop after the first gate that is not open,
    so nothing downstream is built on unapproved inputs."""
    out = []
    for s in STAGES:
        rep = stage_eap(run, narrative) if s == "eap" else STAGE_FUNCS[s](run)
        out.append(rep)
        run.save()
        if stop_at_closed_gate and not rep.is_open(run.signoffs):
            break
    return out
