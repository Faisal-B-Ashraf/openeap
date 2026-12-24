"""The OpenEAP pipeline: fixed stages, each closed by a validation gate.

    research -> intake -> hydrology -> breach -> hydraulics -> eap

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
from . import pmp as pmp_maps
from . import progress, volumes
from .data import atlas14
from .gates import GateReport, SignoffLog, Status, load_limits, range_check
from .hec import large_river
from .hydrology import Reservoir, design_inflow, route, sdf_requirement
from .plain import read_text
from .project import CalcRecord, HazardClass, Project

STAGES = ["research", "intake", "hydrology", "breach", "hydraulics", "eap"]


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
    say: Any = None  # a progress.Progress while run_stages goes on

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
            ddf = atlas14.parse_csv(read_text(path))
        elif not self.offline:
            cache = path or (self.outdir / "atlas14.csv")
            ddf = atlas14.fetch(self.project.dam.latitude, self.project.dam.longitude, cache)
        self.cache["ddf"] = ddf
        return ddf

    def evidence(self):
        from .research.evidence import EvidenceLog

        if "evidence" not in self.cache:
            root = Path(self.project.root or ".")
            self.cache["evidence"] = EvidenceLog.load(root / self.project.research_dir / "facts.json")
        return self.cache["evidence"]

    def save(self) -> None:
        self.record.save(self.outdir / "calc_record.json")
        (self.outdir / "gate_report.json").write_text(
            json.dumps({k: v.as_dict() for k, v in self.reports.items()}, indent=2, default=float)
        )

    def gate_open(self, stage: str) -> bool:
        r = self.reports.get(stage)
        return bool(r and r.is_open(self.signoffs))



# =============================================================================
# Stage 0: research (facts from official sources and the web, each cited)
# =============================================================================


def _fact_line(f) -> str:
    v = f.value if not isinstance(f.value, float) else f"{f.value:,.1f}"
    return f"{v} {f.units} ({f.source}, {f.url})".replace("  ", " ")


def stage_research(run: Run) -> GateReport:
    from datetime import date

    p, d = run.project, run.project.dam
    rep = GateReport("research")
    rec, L = run.record, run.limits.get("research", {})
    ev = run.evidence()
    if not ev.facts:
        rep.add("research.not_run", "research", Status.WARN,
                "No research log. Every input in project.yaml is unverified. Run `openeap research` (official sources) "
                "or `openeap research --agent` (official sources plus a web search by Claude), or sign off to proceed "
                "with manually entered data.", value="manual")
        run.reports["research"] = rep
        return rep

    uncited = [f.key for f in ev.facts if not f.cited]
    rep.add("research.provenance", "research", Status.FAIL if uncited else Status.PASS,
            ("Facts without a source link and date: " + ", ".join(uncited)) if uncited else
            f"All {len(ev.facts)} facts have a source link and retrieval date.")
    # a step counts as a gap only if its latest attempt failed (re-running research clears it)
    latest: dict[str, str] = {}
    for m in ev.log:
        msg = m.split(" ", 1)[-1]
        for tag in (" failed: ", " ok"):
            if tag in msg and (tag == " failed: " or msg.endswith(tag)):
                latest[msg.split(tag)[0]] = m
                break
    gaps = [m for m in latest.values() if " failed: " in m]
    if gaps:
        rep.add("research.gaps", "research", Status.WARN,
                f"{len(gaps)} research step(s) failed: " + " | ".join(g.split(' ', 1)[1] for g in gaps), value=len(gaps))

    def compare(cid, key, proj_val, tol, label, units, pct=False):
        fs = [f for f in ev.get(key) if isinstance(f.value, (int, float))]
        if not fs or proj_val is None:
            return
        bad = []
        for f in fs:
            diff = (abs(f.value - proj_val) / max(abs(proj_val), 1e-9) * 100) if pct else abs(f.value - proj_val)
            if diff > tol:
                bad.append(f)
        if bad:
            rep.add(cid, "research", Status.WARN,
                    f"{label}: project uses {proj_val:,.1f} {units}, but " + "; ".join(_fact_line(f) for f in bad)
                    + f". Tolerance {tol:g}{'%' if pct else ' ' + units}. Decide which value governs.",
                    value=f"{proj_val}:" + ",".join(str(f.value) for f in bad))
        else:
            rep.add(cid, "research", Status.PASS,
                    f"{label}: project value {proj_val:,.1f} {units} agrees with " + "; ".join(f"{f.value} ({f.source})" for f in fs) + ".")

    compare("research.drainage_area", "dam.drainage_area_sqmi", d.drainage_area_sqmi, L.get("drainage_area_tolerance_pct", 10), "Drainage area", "sq mi", pct=True)
    compare("research.height", "dam.height_ft", d.height_ft, L.get("height_tolerance_ft", 5), "Dam height", "ft")

    # Lidar sees ground and water surfaces only. Crest minus the lowest return downstream is a lower bound on the height.
    chk = ev.first("dam.lidar_crest_check")
    if isinstance(chk, str) and chk.startswith("not resolved"):
        rep.add("research.lidar_crest", "research", Status.WARN,
                "Lidar did not find the dam crest near the NID point (" + chk[len("not resolved: "):] + "). Crest, crest low "
                "point and datum offset are not available from lidar; check the NID coordinates against aerial imagery "
                "and use record drawings or a survey.", ev.get("dam.lidar_crest_check")[0].url, chk)
    cat = ev.first("dam.crest_above_toe_ft")
    if cat is not None:
        f = ev.get("dam.crest_above_toe_ft")[0]
        toe = ev.get("dam.toe_surface_navd88_ft")
        low_by = cat - d.height_ft
        if low_by > L.get("height_tolerance_ft", 5):
            rep.add("research.height_lower_bound", "research", Status.WARN,
                    f"Lidar shows the crest {cat:.1f} ft above the lowest surface downstream, more than the project's "
                    f"{d.height_ft:g} ft dam height. The height must be at least that; check the height and the NID point.",
                    f.url, f"{d.height_ft}:{cat}")
        elif -low_by > max(6.0, 0.3 * d.height_ft):
            rep.add("research.height_lower_bound", "research", Status.WARN,
                    f"Lidar shows the crest only {cat:.1f} ft above the lowest surface downstream, and the project has a {d.height_ft:g} ft dam. Either the height on paper counts a part below "
                    "the ground (the structural height goes down to the foundation), or lidar sees deep water below the dam. The breach is worked out for the project's height, and HEC-RAS can't "
                    "breach below the ground. Compare it with the drawings.", f.url, f"{d.height_ft}:{cat}")
        else:
            rep.add("research.height_lower_bound", "research", Status.PASS,
                    f"Lidar shows the crest {cat:.1f} ft above the lowest surface downstream ({toe[0].note if toe else ''}). "
                    f"Lidar cannot see the streambed under water or the foundation, so this is only a lower bound; it is "
                    f"consistent with the project's {d.height_ft:g} ft height.", f.url)

    # inputs the guided setup filled in automatically from official services: reviewed here, not asked in setup
    review = {"datum_offset_ft": Status.SIGNOFF, "dam.normal_pool_elev_ft": Status.SIGNOFF,
              "hydrology.curve_number": Status.SIGNOFF}
    for key, src in sorted(p.input_sources.items()):
        if "#" in key or "filled in automatically" not in src:
            continue
        val = p.model_dump()
        for part in key.split("."):
            val = val.get(part) if isinstance(val, dict) else None
        if src.startswith("research:"):
            where = src[9:].split(" (filled in automatically")[0].strip()
            rep.add(f"research.auto.{key}", "research", review.get(key, Status.INFO),
                    f"{key} = {val} was filled in automatically from official data ({where}). "
                    + ("Confirm it, or replace it with record drawings, a survey or a calibrated model." if key in review else ""),
                    value=val)
        elif src.startswith("assumed:") and key in review:
            rep.add(f"research.auto.{key}", "research", Status.SIGNOFF,
                    f"{key} is a default ({src[8:].strip()}). Confirm it or replace it.", value=val)

    if d.normal_pool_elev_ft is None:
        run.reservoir()  # derives the normal pool from the storage curve, as intake does
    if d.normal_pool_elev_ft is not None:
        compare("research.normal_pool", "reservoir.water_surface_project_datum_ft", d.normal_pool_elev_ft,
                L.get("pool_tolerance_ft", 3),
                "Normal pool (project datum) vs the lidar pool on the flight date, tied to the project datum through the dam crest",
                "ft")

    crest, low = ev.first("dam.crest_elev_navd88_ft"), ev.first("dam.crest_low_point_navd88_ft")
    if crest is not None and low is not None:
        dz = crest - low
        f = ev.get("dam.crest_low_point_navd88_ft")[0]
        rep.add("research.crest_low_point", "research", Status.WARN if dz > L.get("crest_low_spot_ft", 1.0) else Status.PASS,
                f"Lidar crest profile: lowest point {low:.1f} ft NAVD88 is {dz:.1f} ft below the crest at the valley centerline "
                f"({crest:.1f} ft), {f.note}. " + ("Overtopping would start there; confirm with a crest survey and use the low "
                                                    "point as the overtopping elevation if it is not the spillway." if dz > 1 else ""),
                f.url, round(dz, 1))

    up = ev.first("watershed.upstream_dams")
    if up is not None:
        if up and ev.get("watershed.cascade_upstream"):
            rep.add("research.upstream_dams", "research", Status.INFO,
                    "Dams upstream on the mainstem: " + ", ".join(x.get("name") or str(x.get("id")) for x in up)
                    + ". Each is screened for a cascade failure below.", ev.get("watershed.upstream_dams")[0].url,
                    ";".join(sorted(x.get("name") or "" for x in up)))
        elif up:
            rep.add("research.upstream_dams", "research", Status.SIGNOFF,
                    "Dams upstream on the mainstem: " + ", ".join(x.get("name") or str(x.get("id")) for x in up)
                    + ". Decide whether a cascade failure scenario is needed.", ev.get("watershed.upstream_dams")[0].url,
                    ";".join(sorted(x.get("name") or "" for x in up)))
        else:
            rep.add("research.upstream_dams", "research", Status.PASS, "No dams found upstream on the mainstem (USGS NLDI).")
    dn = ev.first("watershed.downstream_dams")
    if dn is not None:
        names = sorted(x.get("name") or "" for x in dn)
        reviewed = sorted(p.downstream_dams_reviewed or [])
        same = names == reviewed
        rep.add("research.downstream_dams", "research", Status.PASS if same else Status.WARN,
                "Dams on the downstream flow path (USGS NLDI): " + (", ".join(f"{x.get('name')} (RM {x.get('river_mile', '?')})" for x in dn) or "none")
                + ("" if same else f". Project lists: {', '.join(reviewed) or 'none'}."), ev.get("watershed.downstream_dams")[0].url,
                ";".join(names))

    _cascade_gates(run, rep)

    fl = ev.first("downstream.screening_flood") or {}
    if fl.get("hill"):
        h = fl["hill"]
        rep.add("research.stream_into_hill", "research", Status.SIGNOFF,
                f"At river mile {h['river_mile']:g} the stream on the national map runs into a hill: the lowest ground on its line rises from {h['floor_ft']:,.0f} to {h['top_ft']:,.0f} ft. It sinks into the ground "
                "there, goes through a tunnel, or was moved after the map was made. No flood follows it through the hill, so OpenEAP ends the flood's way there. With the whole reservoir in the valley "
                f"the water would stand at about {h['lake_ft']:,.0f} ft{', and run over the hill' if h['lake_ft'] > h['top_ft'] else ''}, higher in a storm that brings water of its own. What a cave or a tunnel lets "
                "through is not counted, so these levels are rather too high than too low. Look at the place on a topographic map. If the valley has another way out, the places along that way are missing here.", ev.get("downstream.screening_flood")[0].url, h["river_mile"])

    st = ev.first("fema.effective_study", "missing")
    xs = ev.first("fema.lettered_xs") or []
    if st == "missing":
        pass
    elif st is None:
        rep.add("research.fema_study", "research", Status.WARN,
                "No FEMA effective flood study at the dam (NFHL). Validate the hydraulic model with gages or high-water marks instead.")
    else:
        rep.add("research.fema_study", "research", Status.PASS,
                f"FEMA effective study {st.get('study_id')}, FIRM panel {st.get('firm_panel')} effective {st.get('panel_effective')}; "
                f"{len(xs)} lettered cross sections with 1% water-surface elevations on the flow path. The hydraulics gate compares "
                "your 100-yr no-breach run against them. The effective HEC-RAS model can be requested from FEMA (Engineering Library).",
                ev.get("fema.effective_study")[0].url, len(xs))

    surveys = ev.get("reservoir.storage_survey")
    if surveys:
        rep.add("research.storage_survey", "research", Status.SIGNOFF,
                "Reservoir survey found: " + "; ".join(_fact_line(f) for f in surveys)
                + ". Decide whether to update the stage-storage curve from it.", value=";".join(str(f.value) for f in surveys))
    elif not d.stage_storage and d.year_completed and date.today().year - d.year_completed > L.get("storage_curve_age_years", 30):
        rep.add("research.storage_survey", "research", Status.WARN,
                f"No stage-storage table and no reservoir survey found for a dam completed in {d.year_completed}. Sediment may "
                "have reduced storage; consider a bathymetric survey or the latest owner/state survey.", value=d.year_completed)

    try:
        pmf_based = sdf_requirement(d.hazard_class, run.project.hydrology.hazard_profile, d).kind == "pmf_fraction"
    except KeyError:
        pmf_based = d.hazard_class.value in ("High", "Significant")
    if pmf_based:
        pmp = ev.get("hydrology.pmp_study")
        rep.add("research.pmp_study", "research", Status.PASS if pmp else Status.INFO,
                ("PMP study: " + "; ".join(_fact_line(f) for f in pmp)) if pmp else
                "No state or site-specific PMP study recorded. OpenEAP reads HMR-51 at the dam (the hydrology gate shows "
                "the depth and figures); a state or site-specific study, where one exists, governs.")

    web = [f for f in ev.facts if f.origin == "web"]
    if web:
        rep.add("research.web_facts", "research", Status.SIGNOFF,
                f"Review {len(web)} fact(s) found on the web before they are used: "
                + "; ".join(f"{f.key} = {f.value} [{f.url}]" for f in web),
                value=";".join(f"{f.key}={f.value}" for f in web))
    for pr in ev.proposals:
        rep.add(pr.id, "research", Status.SIGNOFF,
                f"Proposed project update: {pr.field} = {pr.value}. {pr.reason} Approve, then run `openeap apply-research`.",
                value=pr.value if not isinstance(pr.value, list) else ";".join(map(str, pr.value)))

    for f in ev.facts:
        if isinstance(f.value, (int, float)) and not isinstance(f.value, bool):
            rec.put(f"research.{f.key}.{f.source.split(' ')[0].lower()}", f.value, f.units, f.method, f.url)
    run.reports["research"] = rep
    return rep


def _cascade_gates(run: Run, rep: GateReport) -> None:
    """The other dams on the river: which are asked about, what the engineer decided, and whether the flood
    corridor follows the decisions (cascade.py)."""
    from . import cascade as C

    p, ev = run.project, run.evidence()
    rows = C.rows(p, ev)
    small = [r for r in rows if r["state"] == "small"]
    if small:
        rep.add("research.cascade_small", "research", Status.INFO,
                f"{len(small)} dams on the river are under {C.MIN_HEIGHT_FT:g} ft and {C.MIN_STORAGE_ACFT:g} ac-ft and are left "
                "out of the cascade screen: " + ", ".join(f"{C.title(r)}, {C.where(r)}" for r in small[:8])
                + ("; ..." if len(small) > 8 else "") + ".", C.SIZE_REF, len(small))
    for r in rows:
        if r["state"] == "small":
            continue
        cid, who = f"research.cascade.{r['key']}", f"{C.title(r)}, {C.where(r)} ({C.describe(r)})"
        why = C.finding(r, p.dam.name)
        why = why[0].upper() + why[1:] + "."
        if r["state"] == "no_data":
            rep.add(cid, "research", Status.WARN, f"{who}: {why} If it is a real dam that the breach flood could take along, "
                    f"enter its height and storage in project.yaml under cascade_dams.{r['key']}.", C.REF, "no data")
        elif r["include"] is None and r["state"] == "ask":
            rep.add(cid, "research", Status.WARN, f"Decide whether {who} fails too. {why} Answer it in guided setup "
                    f"(cascade_dams.{r['key']}.include). Until then the flood is computed without its failure.", C.REF, "undecided")
        elif r["include"] is None:
            rep.add(cid, "research", Status.INFO, f"{who}: taken to hold. {why}", C.REF, "holds")
        else:
            rep.add(cid, "research", Status.SIGNOFF,
                    f"{who}: the engineer decided that it {'fails too' if r['include'] else 'holds'}"
                    + (f" ({r['note']})" if r.get("note") else "") + f". {why}"
                    + (" Tell its owner, who has to be in the notification chart." if r["include"] else ""),
                    C.REF, "fails" if r["include"] else "holds")
    if C.stale(p, ev):
        rep.add("research.cascade_corridor", "research", Status.WARN,
                "The screening corridor was computed with other cascade decisions than the project has now. Look up official "
                "sources again (openeap research) so that the corridor, the places in it and the maps follow them.",
                value=",".join(r["key"] for r in C.failing(p, ev)) or "none")


# =============================================================================
# Stage 1: intake
# =============================================================================


def _place_check(run: Run, rep: GateReport) -> None:
    """Whether the dam stands where the lidar shows it."""
    from .research import place as PL

    d, seen = run.project.dam, PL.known(run.evidence())
    if seen is None:
        return
    off = round(PL.off_line_ft(seen, d.longitude, d.latitude))
    lat, lon = seen["middle"][1], seen["middle"][0]
    there = PL.far_ft(seen["middle"] if seen.get("used") == "lidar" else seen["point"], (d.longitude, d.latitude))
    if there > PL.SAME_FT:
        rep.add("intake.dam_place", "intake", Status.WARN, f"The research looked everything up {there:,.0f} ft from where the dam stands in the project now: the watershed, the river below the dam, the "
                "roads and the houses. Look up official sources again.", value=round(there), expected=f"within {PL.SAME_FT:g} ft")
    elif not seen.get("clear"):
        rep.add("intake.dam_place", "intake", Status.INFO, "The lidar does not show clearly where the dam stands near its point. Check the point on the map.")
    elif off <= PL.OFF_FT:
        far = f" The point given before lay {seen['off_ft']:,} ft from it." if seen.get("used") == "lidar" else ""
        rep.add("intake.dam_place", "intake", Status.PASS, f"The dam's point lies {'on' if off < 50 else f'{off:,} ft from'} the crest that the lidar shows.{far}", value=off, expected=f"within {PL.OFF_FT:g} ft")
    elif d.place == "given":
        rep.add("intake.dam_place", "intake", Status.INFO, f"The engineer keeps the dam at the point given; the lidar shows a crest of its length {off:,} ft away, at {lat:.5f}, {lon:.5f}.", value=off)
    else:
        rep.add("intake.dam_place", "intake", Status.WARN,
                f"The point given for the dam lies {off:,} ft from the crest that the lidar shows at {lat:.5f}, {lon:.5f}. The watershed, the river below the dam, the breach and the maps start from the point given. "
                "Look at both on the map. If the lidar is right, put its place in (guided setup asks for it, or change dam.latitude and dam.longitude) and look everything up again. "
                "If the point is right, enter dam.place: given.", value=off, expected=f"within {PL.OFF_FT:g} ft")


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

    _place_check(run, rep)

    if d.normal_storage_acft > d.max_storage_acft:
        rep.add("intake.storage_order", "intake", Status.FAIL,
                f"Normal storage ({d.normal_storage_acft:,.0f} ac-ft) exceeds max storage ({d.max_storage_acft:,.0f} ac-ft).")
    else:
        rep.add("intake.storage_order", "intake", Status.PASS, "Normal storage is less than or equal to max storage.")
    for q in volumes.look(d):  # two numbers on the record that cannot both be true
        kept = p.input_sources.get(f"{q.path}#reviewed", "")
        then = {"intake.pool_and_volumes": f"The volumes fit a normal pool at about {q.value:,.1f} ft. The sunny-day flood starts from that level, so take it from the dam's papers, or confirm the one you have.",
                "intake.same_volumes": f"Until you enter the real one, OpenEAP takes {q.value:,.0f} ac-ft for the top of the dam, {q.basis}.",
                "intake.pool_and_spillway": "The sunny-day flood starts from the pool, and usually the design flood too: take both levels from the dam's papers, or confirm the ones you have."}[q.id]
        rep.add(q.id, "intake", Status.INFO if kept else Status.SIGNOFF, f"{q.says} " + (f"You decided: {kept}." if kept else then), value=q.value)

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
    if res.normal_pool_assumed:
        rep.add("intake.normal_pool_assumed", "intake", Status.SIGNOFF,
                f"{res.normal_pool_unknown}, so it is assumed {res.normal_pool_assumed} ({d.normal_pool_elev_ft:.1f} ft). "
                "The sunny-day failure starts from it: enter the real one.", value=round(d.normal_pool_elev_ft, 2))
    if d.stage_storage and res.normal_pool_given and d.normal_storage_acft > 0:
        s_at = res.elev_storage(d.normal_pool_elev_ft)
        err = (s_at - d.normal_storage_acft) / d.normal_storage_acft * 100
        tol = run.limits.get("intake", {}).get("normal_pool_storage_tolerance_pct", 20)
        rec.put("reservoir.storage_at_normal_pool_acft", round(s_at, 0), "ac-ft", "storage curve at the normal pool elevation")
        rep.add("intake.normal_pool_storage", "intake", Status.PASS if abs(err) <= tol else Status.WARN,
                f"The storage curve gives {s_at:,.0f} ac-ft at the normal pool ({d.normal_pool_elev_ft:.1f} ft) versus "
                f"{d.normal_storage_acft:,.0f} ac-ft normal storage ({err:+.0f}%). "
                + ("" if abs(err) <= tol else "The normal pool, normal storage and storage curve disagree; a stage-storage "
                   "table from record drawings or a bathymetric survey is needed before routing."),
                value=round(err, 1), expected=f"within {tol:g}%")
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
                "No downstream locations listed. Look up official sources finds road and rail crossings, buildings and "
                "critical facilities below the dam; or add them yourself.")
    elif (p.input_sources or {}).get("downstream", "").startswith("research:"):
        kinds: dict[str, int] = {}
        for s in p.downstream:
            kinds[s.kind] = kinds.get(s.kind, 0) + (s.count or 1 if s.kind == "buildings" else 1)
        people = sum(s.population or 0 for s in p.downstream)
        rep.add("intake.downstream_structures", "intake", Status.SIGNOFF,
                f"{len(p.downstream)} downstream locations found from official data in a screening flood corridor: "
                + ", ".join(f"{n} {k}" for k, n in sorted(kinds.items(), key=lambda kv: -kv[1]))
                + (f" (about {people:,} people in the buildings)" if people else "")
                + ". Review them on a map and add what public data misses (campgrounds in use, new homes, recreation "
                "areas, businesses with many people). The corridor is a screening one, wider than the breach flood; "
                "the HEC-RAS inundation boundary decides which of these flood.",
                "Census TIGER/Line; FEMA USA Structures; USGS National Structures Dataset; FHWA NBI",
                value=len(p.downstream))
    else:
        rep.add("intake.downstream_structures", "intake", Status.PASS, f"{len(p.downstream)} downstream locations listed.")
    run.reports["intake"] = rep
    return rep


def _load_json(path: Optional[Path]) -> Any:
    if path and path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


# =============================================================================
# Stage 2: hydrology (SDF)
# =============================================================================


def stage_hydrology(run: Run) -> GateReport:
    d, h = run.project.dam, run.project.hydrology
    rep = GateReport("hydrology")
    rec, lim = run.record, run.limits["hydrology"]

    req = sdf_requirement(d.hazard_class, h.hazard_profile, d)
    rec.put("sdf.requirement", req.label, method=f"profile '{req.profile}'" + (f", {req.size_reason}" if req.size else ""),
            reference=req.reference)
    size = f" ({req.size_reason})" if req.size else ""
    rep.add("hydrology.sdf_requirement", "hydrology", Status.SIGNOFF if req.verify else Status.PASS,
            f"Spillway design flood for a {req.hazard_class} hazard dam{size} under profile '{req.profile}': {req.label}"
            + (" (the percentage is applied to the flow, not the rainfall)" if req.flow_ratio != 1.0 else "") + ". "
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
        try:
            maps = pmp_maps.hmr51_24hr(d.latitude, d.longitude, d.drainage_area_sqmi)
        except pmp_maps.OutsideHMR51 as e:
            maps, outside = None, str(e)
        if h.pmp_24hr_in is None:
            if maps is None:
                rep.add("hydrology.pmp", "hydrology", Status.FAIL,
                        f"SDF is PMF-based and OpenEAP cannot read the PMP here ({outside}). Enter the 24-hr PMP depth "
                        "and its source (HMR-55A/57/59 or the state's PMP study).")
                run.reports["hydrology"] = rep
                return rep
            h = h.model_copy(update={"pmp_24hr_in": maps.depth_in, "pmp_source": maps.source})
            rec.put("pmp.hmr51_by_area_in", {f"{a:g}": v for a, v in maps.by_area_in.items()}, "in",
                    "HMR-51 24-hr maps read at the dam", reference=pmp_maps.URL)
            for i, c in enumerate(maps.caveats()):
                rep.add(f"hydrology.pmp_caveat_{i + 1}", "hydrology", Status.WARN, c, pmp_maps.REPORT)
        elif maps is not None and abs(h.pmp_24hr_in - maps.depth_in) > 0.1 * maps.depth_in:
            rep.add("hydrology.pmp_vs_hmr51", "hydrology", Status.WARN,
                    f"The PMP entered ({h.pmp_24hr_in:g} in) differs by more than 10% from HMR-51 at the dam "
                    f"({maps.depth_in:g} in: {maps.source}). Fine if a state or site-specific study governs; say so in "
                    "the source.", pmp_maps.REPORT, value=h.pmp_24hr_in)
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
    run.cache["flow_ratio"] = info["flow_ratio"]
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
    if info.get("lag_method", "").startswith("NRCS lag equation") and d.drainage_area_sqmi > LAG_EQ_MAX_SQMI:
        rep.add("hydrology.lag_range", "hydrology", Status.WARN,
                f"The lag ({info['lag_hr']:.2f} hr) comes from the NRCS lag equation, developed on watersheds up to 9.2 sq "
                f"mi (a reasonable upper limit may be about {LAG_EQ_MAX_SQMI:g} sq mi); this basin is "
                f"{d.drainage_area_sqmi:g} sq mi. Check it with the velocity method (TR-55 travel time) or a calibrated "
                "HEC-HMS model.", "NRCS NEH 630 Ch. 15", value=d.drainage_area_sqmi)
    _side_streams(run, rep, info, dt, req)
    rr = _hms_results(run, rep, rr)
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


def _hms_results(run: Run, rep: GateReport, own):
    """HEC-HMS's design flood in place of OpenEAP's own routing, once HEC-HMS has run with today's inputs; OpenEAP's
    stays as the check. Returns the routing that governs."""
    from .hec import hms_model
    from .hydrology import RoutingResult

    rec = run.record
    rec.put("sdf.screening", {"peak_inflow_cfs": round(own.peak_inflow), "peak_outflow_cfs": round(own.peak_outflow),
                              "peak_pool_elev_ft": round(own.peak_elev, 2)}, "", "OpenEAP's own SCS runoff and level-pool routing")
    res, why = hms_model.current(run)
    run.cache["hms"] = res
    if res is None:
        rep.add("hydrology.hms", "hydrology", Status.WARN,
                (why or "HEC-HMS has not run yet.") + " Until it does, OpenEAP's own calculation of the design flood stands in: peak "
                f"inflow {own.peak_inflow:,.0f} cfs, peak pool {own.peak_elev:.2f} ft. Look over the HEC-HMS list and run it "
                "(HEC models page, or `openeap models`).", value="stale" if why else "not run")
        return own
    dq, dz = 100 * (res.outflow.max() / max(own.peak_outflow, 1e-9) - 1), res.elev.max() - own.peak_elev
    version = res.meta.get("version") or ""
    vin, vout = (float(np.trapezoid(q, res.t_hr)) * 3600 / 43560 for q in (res.inflow, res.outflow))
    err = 100 * (vin - vout - (res.storage_acft[-1] - res.storage_acft[0])) / max(vin, 1e-9)
    rr = RoutingResult(res.t_hr, res.inflow, res.outflow, res.elev, res.storage_acft, float(err))
    run.cache["sdf_routing"] = rr
    by = f"HEC-HMS {version}".strip()
    rec.put("sdf.peak_inflow_cfs", round(rr.peak_inflow), "cfs", by, "USACE HEC-HMS")
    rec.put("sdf.peak_outflow_cfs", round(rr.peak_outflow), "cfs", by, "USACE HEC-HMS")
    rec.put("sdf.peak_pool_elev_ft", round(rr.peak_elev, 2), "ft", by, "USACE HEC-HMS")
    rec.put("sdf.time_of_peak_pool_hr", round(float(rr.t_hr[rr.elev.argmax()]), 2), "hr", by)
    ss = run.cache.get("side_streams")
    if ss and res.side:
        for r in ss["rows"]:
            q = res.side.get(str(r["comid"]))
            if q is not None:
                r["peak_cfs"], r["time_to_peak_hr"] = round(float(q.max())), round(float(res.t_hr[q.argmax()]), 2)
                ss["hydrographs"][r.get("label") or f"{r['name']} (RM {r['river_mile']:g})"] = q
        _write_side_streams(run.outdir / "side_stream_inflows.csv", ss["hydrographs"], ss["dt_hr"])
    ok = abs(dq) <= 10 and abs(dz) <= 1.0
    other = [t for k, t in (("loss_method", "loss"), ("transform_method", "transform")) if run.project.models.hms.get(k, "scs") != "scs"]
    rep.add("hydrology.hms", "hydrology", Status.PASS if ok else Status.WARN,
            f"{by} computed the design flood: peak inflow {rr.peak_inflow:,.0f} cfs, peak outflow {rr.peak_outflow:,.0f} cfs, peak pool "
            f"{rr.peak_elev:.2f} ft. OpenEAP's own check gives {own.peak_outflow:,.0f} cfs and {own.peak_elev:.2f} ft"
            + (" (the two agree)." if ok else f", so they differ by {dq:+.0f}% and {dz:+.2f} ft. "
               + (f"HEC-HMS uses another {' and '.join(other)} method than the check, which keeps the SCS ones: a difference is expected, "
                  "confirm that it makes sense." if other else "Look for the reason before going on.")),
            "USACE HEC-HMS", value=f"{rr.peak_outflow:.0f}:{rr.peak_elev:.2f}")
    from .expert import doctor

    doctor.gates(rep, run)
    return rr


LAG_EQ_MAX_SQMI = 19.0  # NEH 630 Ch. 15: lag equation data 1.3 ac to 9.2 sq mi; upper limit perhaps 19 sq mi


def _side_streams(run: Run, rep: GateReport, info: dict, dt: float, req) -> None:
    """Coincident inflows from the side streams below the dam: the dam's design storm over each side-stream
    basin at the same time, scaled by the same ratio (PMF fraction or percentage of the frequency flood).

    One storm covers the dam's watershed and the side stream together, so for a PMF-based rule the side stream
    gets the HMR-51 depth for the combined area at its confluence (smaller than the dam's own, since PMP falls
    with area), read at the confluence. A frequency-based storm keeps the Atlas 14 point depth (no areal
    reduction: conservative up to the 100 sq mi limit)."""
    from .side_inflows import coincident_inflows

    rec, ev, d = run.record, run.evidence(), run.project.dam
    facts = ev.get("downstream.side_streams") if ev is not None else []
    if not facts:
        rep.add("hydrology.side_streams", "hydrology", Status.INFO,
                "Side streams below the dam were not identified (Look up official sources finds them from NHDPlus). "
                "Add their inflows in HEC-RAS yourself.")
        return
    streams = facts[-1].value or []
    if not streams:
        rep.add("hydrology.side_streams", "hydrology", Status.PASS,
                "No side streams join the mainstem in the reach searched below the dam (NHDPlus).")
        return
    ratio = float(info["flow_ratio"])
    pmf = req.kind == "pmf_fraction"
    own = run.project.models.hms  # curve numbers and lags the engineer changed on the HEC-HMS list
    streams = [{**t, "curve_number": own.get(f"side_{t['comid']}_cn", t.get("curve_number")),
                "suggested_cn": t.get("curve_number"),
                "lag_hr": own.get(f"side_{t['comid']}_lag_hr", t.get("lag_hr"))} for t in streams]
    rows, hydro, skipped = coincident_inflows(streams, d, info["storm_increments_in"], info["storm"], info["rain_in"],
                                              ratio, pmf, dt)
    run.cache["side_streams"] = {"rows": rows, "hydrographs": hydro, "dt_hr": dt}
    path = run.outdir / "side_stream_inflows.csv"
    if hydro:
        _write_side_streams(path, hydro, dt)
    elif path.exists():
        path.unlink()
    rec.put("side_streams", rows, "", "NHDPlus side streams; coincident design storm, SCS CN, SCS lag and unit hydrograph",
            "NRCS NEH 630 Ch. 10, 15, 16")
    if hydro:
        big = max((r for r in rows if r.get("peak_cfs")), key=lambda r: r["peak_cfs"])
        rr = run.cache.get("sdf_routing")
        q_dam = float(rr.peak_outflow) if rr is not None else None
        over = [r for r in rows if q_dam and (r.get("peak_cfs") or 0) > q_dam]
        depth = ("each gets the HMR-51 PMP for the combined area at its confluence (one storm over the dam's watershed "
                 "and the stream, so less than the dam's own depth), " if pmf else
                 "each gets the dam's Atlas 14 point depth (no areal reduction, conservative), ")
        bigger = ""
        if over:
            bigger = (f" {len(over)} of them peak higher than the dam's design-flood outflow ({q_dam:,.0f} cfs): "
                      + ", ".join(f"{r['name']} at RM {r['river_mile']:g} ({r['peak_cfs'] / q_dam:.1f} times)" for r in over)
                      + ". Below those confluences the side stream's flood, not the dam's, sets the water level.")
        rep.add("hydrology.side_streams", "hydrology", Status.SIGNOFF,
                f"{len(hydro)} side streams below the dam get the design storm ({info['storm']}) at the same time as the "
                f"dam's watershed: {depth}scaled like the dam's flood (x{ratio:g}). Largest: {big['name']} at RM "
                f"{big['river_mile']:g}, {big['drainage_area_sqmi']:g} sq mi, {big.get('storm_in', 0):g} in, peak "
                f"{big['peak_cfs']:,} cfs.{bigger} They go into the HEC-RAS model where each "
                "stream meets the valley (hec/ras_side_streams.md); their peaks come at different times, so they are not "
                "added here. The design flood runs twice with the same side-stream inflows, with and without the breach: "
                "the difference in depth and arrival time is what the breach adds (incremental hazard), and that is what "
                "the inundation maps must show.",
                "FEMA P-946 (2013); NRCS NEH 630", value=len(hydro))
        wide = [r for r in rows if r.get("peak_cfs") and r["drainage_area_sqmi"] > LAG_EQ_MAX_SQMI]
        if wide:
            rep.add("hydrology.side_streams_lag_range", "hydrology", Status.WARN,
                    "The NRCS lag equation was developed on watersheds up to 9.2 sq mi (a reasonable upper limit may be "
                    f"about {LAG_EQ_MAX_SQMI:g} sq mi), and these side streams are larger: "
                    + ", ".join(f"{r['name']} ({r['drainage_area_sqmi']:g} sq mi, lag {r['lag_hr']:g} hr)" for r in wide)
                    + ". Check their lag with the velocity method (TR-55 travel time) or a calibrated HEC-HMS model; a "
                    "longer lag lowers and delays the peak.", "NRCS NEH 630 Ch. 15", value=len(wide))
        short = [r for r in rows if r.get("peak_cfs") and r.get("hydraulic_length_ft")
                 and r["hydraulic_length_ft"] < 0.5 * r["neh_length_ft"]]
        if short:
            rep.add("hydrology.side_streams_short_length", "hydrology", Status.WARN,
                    "Flow length well under the NEH 630 relation for the basin's size (l = 209 A^0.6, eq. 15-5), so the "
                    "lag is short and the peak high: "
                    + ", ".join(f"{r['name']} at RM {r['river_mile']:g} ({r['hydraulic_length_ft']:,.0f} ft measured, "
                                f"{r['neh_length_ft']:,.0f} ft by eq. 15-5; {r['peak_cfs_per_sqmi']:,} cfs/sq mi)" for r in short)
                    + ". Check the longest flow path on a map (a basin wider than it is long is fine).",
                    "NRCS NEH 630 Ch. 15", value=len(short))
    for r in rows:
        if r.get("receiving_river"):
            mf = f" Its mean annual flow is about {r['mean_flow_cfs']:,.0f} cfs (NHDPlus EROM)." if r.get("mean_flow_cfs") else ""
            if r.get("peak_cfs"):
                flow = (f"OpenEAP gives it the design storm like the other side streams (peak {r['peak_cfs']:,} cfs), "
                        "but its backwater can control depths at and above the confluence: carry it as its own reach "
                        "(or a stage boundary) rather than a lateral inflow if HEC-RAS shows the tailwater rising there.")
            else:
                flow = ("OpenEAP does not run the dam's storm over a basin that size, and it adds no flow of that river to HEC-RAS: "
                        "the lidar shows the river's water and not its bed, so its usual flow is in the ground already. If the state's "
                        "guidance wants that river in flood together with the breach, the water at its mouth stands higher than in "
                        "this model.")
            rep.add(f"hydrology.receiving_river.{r['comid']}", "hydrology", Status.WARN,
                    f"The dam's stream joins {r['name']} ({r['drainage_area_sqmi']:,.1f} sq mi, larger than the stream it "
                    f"receives) at RM {r['river_mile']:g}. {flow}{mf}", "FEMA P-946", value=r["drainage_area_sqmi"])
    if skipped:
        rep.add("hydrology.side_streams_not_modeled", "hydrology", Status.INFO,
                "Listed but not given a storm: " + "; ".join(skipped) + ".")


def _write_side_streams(path: Path, hydro: dict, dt: float) -> None:
    n = max(len(q) for q in hydro.values())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time_hr"] + [f"{k} cfs" for k in hydro])
        for i in range(n):
            w.writerow([f"{i * dt:.4f}"] + [f"{q[i]:.1f}" if i < len(q) else "0.0" for q in hydro.values()])


def _write_hydrograph(path: Path, rr) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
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
    for sc in scen:  # how the dam fails can be changed on the HEC-RAS variable list
        sc["suggested_mode"] = sc["mode"]
        sc["mode"] = run.project.models.ras.get(f"{sc['id']}_mode", sc["mode"])
    return scen


def _own_breach(run: Run, sid: str, est, hb: float):
    """The breach with the engineer's width, slope or time from the HEC-RAS variable list, or None when none was changed."""
    own = {k: run.project.models.ras.get(f"{sid}_{k}") for k in ("bottom_width_ft", "side_slope", "formation_hr")}
    if all(v is None for v in own.values()):
        return None
    z = float(est.z if own["side_slope"] is None else own["side_slope"])
    w = float(est.bottom_width_ft if own["bottom_width_ft"] is None else own["bottom_width_ft"])
    tf = float(est.tf_hr if own["formation_hr"] is None else own["formation_hr"])
    return br.BreachEstimate(est.method, w + z * hb, z, tf, "changed by the engineer on the HEC-RAS variable list; suggested by " + est.reference, _hb=hb)


def _shape_checks(rep: GateReport, cid: str, est, hb: float, L: dict, label: str) -> None:
    """The width, side slope and time of one breach against FERC's ranges."""
    c = range_check(rep, f"{cid}.width", est.bavg_ft / hb, L["width_over_height"], f"{label}: average breach width / dam height", "", L["source"])
    lo, hi = L["width_over_height"].get("guide_below"), L["width_over_height"].get("guide_above")
    edge = lo if lo is not None and est.bavg_ft < lo * hb else hi if hi is not None and est.bavg_ft > hi * hb else None
    if edge is not None and c.status == Status.WARN:
        c.message += f" on the HEC-RAS list. {edge:g} times the height would be {edge * hb:.0f} ft on average; this is {est.bavg_ft:.0f} ft."
    range_check(rep, f"{cid}.z", est.z, L["side_slope_z"], f"{label}: breach side slope (H:1V)", "", L["source"])


def stage_breach(run: Run) -> GateReport:
    d = run.project.dam
    rep = GateReport("breach")
    rec = run.record
    key = "breach_earthen_engineered" if d.construction == "engineered" else "breach_earthen_non_engineered"
    L, spread, pk = run.limits[key], run.limits["breach_method_spread"], run.limits["peak_flow"]
    res = run.reservoir()
    _cascade_breach(run, rep)
    if d.dam_type not in ("earthen", "rockfill"):
        rep.add("breach.dam_type", "breach", Status.FAIL,
                f"Breach regressions in OpenEAP apply to embankment dams; '{d.dam_type}' needs a structure-specific failure mode.")
        run.reports["breach"] = rep
        return rep

    results = {}
    bottom = run.project.breach_bottom
    hb = d.height_ft if run.project.breach.bottom_elev_ft is None else d.crest - bottom
    if hb <= 0:
        rep.add("breach.bottom", "breach", Status.FAIL, f"The bottom of the breach ({bottom:g} ft) is not below the top of the dam ({d.crest:g} ft).")
        run.reports["breach"] = rep
        return rep
    for sc in breach_scenarios(run):
        sid = sc["id"]
        hw = sc["failure_elev"] - bottom
        vw = res.elev_storage(sc["failure_elev"])
        x = br.BreachInputs(sc["mode"], hw, hb, vw, d.crest_length_ft)
        ens = br.ensemble(x)
        rec.put(f"breach.{sid}.label", sc["label"])
        rec.put(f"breach.{sid}.mode", sc["mode"])
        rec.put(f"breach.{sid}.suggested_mode", sc["suggested_mode"])
        rec.put(f"breach.{sid}.hw_ft", round(hw, 2), "ft", "failure pool - bottom of the breach")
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
                _shape_checks(rep, f"breach.{sid}.{m}", e, hb, L, f"{sc['label']} / {m}")
                if e.fitted:
                    rep.add(f"breach.{sid}.{m}.shape", "breach", Status.WARN, f"{sc['label']} / {m}: {e.fitted}", e.reference, round(e.bavg_ft, 1))
                beyond = br.beyond_data(x, m)
                if beyond:
                    rep.add(f"breach.{sid}.{m}.data", "breach", Status.WARN, f"{sc['label']} / {m}: outside the failed dams this formula was made from: {beyond}. Take its width and "
                            "time as a rough guess, and compare them with the other formulas and FERC's ranges.", br.FITTED_TO_REF, round(vw, 1))
            elif e.z is not None:
                range_check(rep, f"breach.{sid}.{m}.z", e.z, L["side_slope_z"], f"{m}: breach side slope (H:1V)", "", L["source"])
            if e.tf_hr is not None:
                range_check(rep, f"breach.{sid}.{m}.tf", e.tf_hr, L["failure_time_hr"], f"{m}: breach formation time", "hr", L["source"])
            if e.bavg_ft is not None and e.tf_hr is not None:
                init = d.crest if sc["mode"] == "overtopping" else bottom + 0.5 * hw
                h = br.simulate_breach(e, res, sc["failure_elev"], bottom, init, sc["inflow_cfs"])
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
        est = next(e for e in ens["objects"] if e.method == selected)
        rec.put(f"breach.{sid}.suggested", {"bottom_width_ft": round(est.bottom_width_ft, 1), "z": est.z, "tf_hr": round(est.tf_hr, 2), "fitted": est.fitted}, "", selected,
                est.reference)
        own = _own_breach(run, sid, est, hb)
        if own is not None:
            for c in rep.checks:  # the engineer's values stand in for the formula's, and are checked below
                if c.id in {f"breach.{sid}.{selected}.{k}" for k in ("width", "z", "tf", "shape", "data")} and c.status != Status.PASS:
                    c.status = Status.INFO
                    c.message += " (your values are used instead)"
            est = own
            init = d.crest if sc["mode"] == "overtopping" else bottom + 0.5 * hw
            hsel = br.simulate_breach(est, res, sc["failure_elev"], bottom, init, sc["inflow_cfs"])
            _shape_checks(rep, f"breach.{sid}.own", est, hb, L, f"{sc['label']} / your values")
            top = est.bavg_ft + est.z * hb
            if top > d.crest_length_ft + 0.5:
                rep.add(f"breach.{sid}.own.width_vs_crest", "breach", Status.FAIL,
                        f"{sc['label']} / your values: the breach is {top:.0f} ft wide at the top, and the dam is {d.crest_length_ft:.0f} ft long.")
            range_check(rep, f"breach.{sid}.own.tf", est.tf_hr, L["failure_time_hr"], "Your values: breach formation time", "hr", L["source"])
        ratio = hsel.peak_cfs / reg_median
        range_check(rep, f"breach.{sid}.peak_vs_regression", ratio, pk["sim_vs_regression_median"],
                    f"{sc['label']}: simulated peak ({selected}) / regression median", "", pk["source"])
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


def _cascade_breach(run: Run, rep: GateReport) -> None:
    """Breach parameters of the other dams the engineer said fail too, for the HEC-RAS plans."""
    from . import cascade as C

    out = []
    for r in C.rows(run.project, run.evidence()):
        if not r["include"]:
            continue
        cid = f"breach.cascade.{r['key']}"
        if not C.usable(r):
            rep.add(cid, "breach", Status.FAIL, f"{C.title(r)} is set to fail too, but its height or storage is not known. Enter "
                    f"them in project.yaml under cascade_dams.{r['key']} (height_ft, max_storage_acft, crest_length_ft).")
            continue
        e, h = C.geometry(r), C.simulate(r)
        row = {"key": r["key"], "name": r.get("name") or r["key"], "nid_id": r.get("nid_id"), "position": r["position"],
               "river_mile": r.get("river_mile"), "distance_mi": r.get("distance_mi"), "dam_type": r.get("dam_type"),
               "height_ft": r["height_ft"], "crest_length_ft": r.get("crest_length_ft"), "storage_acft": round(C.storage(r)),
               "normal_storage_acft": r.get("normal_storage_acft"), "max_discharge_cfs": r.get("max_discharge_cfs"),
               "bavg_ft": round(e.bavg_ft, 1), "bottom_width_ft": round(e.bottom_width_ft, 1), "z": e.z,
               "tf_hr": round(e.tf_hr, 2), "peak_cfs": round(h.peak_cfs), "method": e.method, "reference": e.reference,
               "notes": e.notes, "note": r.get("note")}
        out.append(row)
        rep.add(cid, "breach", Status.SIGNOFF,
                f"Cascade failure of {C.title(r)}, {C.where(r)}: approve its breach from {e.method}: average width "
                f"{e.bavg_ft:.0f} ft, bottom width {e.bottom_width_ft:.0f} ft, side slope {e.z:g}:1, formation time {e.tf_hr:.2f} "
                f"hr, pool at the top of dam, screening peak outflow {h.peak_cfs:,.0f} cfs"
                + (f" ({e.notes})" if e.notes else "") + ". From NID numbers: replace them with its drawings where you have them.",
                e.reference, f"{e.method}:{e.bavg_ft:.1f}:{e.tf_hr:.3f}")
    run.record.put("cascade.dams", out, method="breach of the other dams the engineer included, overtopped with the pool at "
                                               "the top of dam", reference=C.REF)


def _write_breach_hydrograph(path: Path, h) -> None:
    step = max(1, int(len(h.t_hr) / 2000))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time_hr", "outflow_cfs", "pool_elev_ft"])
        for t, q, e in zip(h.t_hr[::step], h.q_cfs[::step], h.pool_elev[::step]):
            w.writerow([f"{t:.4f}", f"{q:.1f}", f"{e:.3f}"])


# =============================================================================
# Stage 4: hydraulics (import HEC-RAS results and check them)
# =============================================================================

def required_scenarios(project) -> dict:
    """Scenario id -> status when its results are missing: FAIL for the limits the regulator requires on the
    maps (config/map_scenarios.yaml), WARN for the optional ones (the dam-intact SDF also gives arrival times
    and the incremental effect)."""
    from .eap.scenarios import rule_for

    rule = rule_for(project)
    out = {sid: Status.FAIL for sid in rule.required}
    for sid in ("sdf_no_breach", *rule.optional):
        out.setdefault(sid, Status.WARN)
    return out


def stage_hydraulics(run: Run) -> GateReport:
    from .hec import road_report
    from .hec.ras import load_results

    p, d = run.project, run.project.dam
    rep = GateReport("hydraulics")
    rec, lim = run.record, run.limits
    from .eap.scenarios import rule_for, scenario

    # which limits the regulator requires: shown before any results, so the engineer knows which plans to run
    rule = rule_for(p)
    need = required_scenarios(p)
    rep.add("hydraulics.map_rule", "hydraulics", Status.SIGNOFF if rule.overridden else Status.INFO,
            ("The project lists its own limits to map: " if rule.overridden else "Limits the EAP must map, from ")
            + rule.describe() + f" Rule picked by {rule.picked_by}.", rule.source,
            value=",".join(rule.required))
    rdir, stale = _ras_results(run)
    if rdir is None:
        plans = ", ".join(scenario(x)["label"] for x in rule.required)
        rep.add("hydraulics.results", "hydraulics", Status.FAIL,
                (stale or "HEC-RAS has not run yet.") + f" The EAP needs these runs: {plans}. Look over the HEC-RAS list and run it (HEC models "
                "page, or `openeap models`). To use a HEC-RAS model of your own instead, export its results (docs/ras_results_format.md) "
                "and set ras_results_dir.", value="stale" if stale else "not run")
        run.reports["hydraulics"] = rep
        return rep

    R = load_results(rdir)
    run.cache["ras"] = R
    meta = R.meta
    own = meta.get("run_by") == "OpenEAP"
    rec.put("ras.software", meta.get("software", "unknown"), reference="run by OpenEAP" if own else "engineer-supplied results")
    if stale:
        rep.add("hydraulics.stale", "hydraulics", Status.WARN, stale, value="stale")
    if own:
        _ras_run_checks(rep, meta)
        road_report.gate(rep, R.roads)
    if meta.get("synthetic"):
        rep.add("hydraulics.synthetic", "hydraulics", Status.WARN,
                "These hydraulic results are SYNTHETIC demonstration data, not a HEC-RAS model. Do not use for an actual EAP.",
                value="synthetic")
    _cascade_results(run, rep, meta)
    for sid, sev in need.items():
        if sid not in R.scenarios:
            rep.add(f"hydraulics.scenario.{sid}", "hydraulics", sev,
                    f"Results for '{sid}' ({scenario(sid)['label']}) are missing"
                    + (f": {rule.source} requires this limit." if sev == Status.FAIL else "."),
                    rule.source if sev == Status.FAIL else "FEMA P-946 (2013), Section 6.1")
    for sid, rows in R.scenarios.items():
        rows = sorted(rows, key=lambda r: r["river_mile"])
        peaks = [r["peak_flow_cfs"] for r in rows]
        arr = [r["arrival_hr"] for r in rows if r.get("arrival_hr") is not None]
        rec.put(f"ras.{sid}.peak_at_dam_cfs", round(peaks[0]), "cfs", "HEC-RAS")
        rec.put(f"ras.{sid}.reach_length_mi", round(rows[-1]["river_mile"] - rows[0]["river_mile"], 2), "mi", "HEC-RAS")
        if any(b < a - 5 / 60 for a, b in zip(arr, arr[1:])):  # the maps show arrival to 5 minutes
            rep.add(f"hydraulics.{sid}.arrival_order", "hydraulics", Status.FAIL,
                    f"{sid}: flood-wave arrival time decreases downstream; check the time reference and cross-section order.")
        else:
            rep.add(f"hydraulics.{sid}.arrival_order", "hydraulics", Status.PASS, f"{sid}: arrival times increase downstream.")
        wl = lim["hydraulics"]["peak_increase_downstream_warn_pct"]
        inc, more, streams = _grows(rows, (rec.get("side_streams") or []) if own else [], "mean_flow_cfs" if sid == "sunny_day" else "peak_cfs", wl)
        rep.add(f"hydraulics.{sid}.attenuation", "hydraulics", Status.PASS if more is None else Status.WARN,
                f"{sid}: largest downstream increase in peak flow is {max(inc, 0):.1f}%"
                + (f" between river mile {more[0]:g} and {more[1]:g} (confirm that a tributary, a lateral inflow or a cascade failure explains it)" if more else
                   f". The side streams that come in there bring it: {', '.join(streams)}" if streams else ""),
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
                inflow_vol = float(((meta.get("summary") or {}).get(sid) or {}).get("inflow_acft") or 0.0)  # OpenEAP's own runs say it
                rr = run.cache.get("sdf_routing")
                if sid == "sdf" and rr is not None:
                    inflow_vol = float(np.trapezoid(rr.inflow, rr.t_hr) * 3600 / 43560)
                if meta.get("cascade_dams"):  # reservoirs upstream that fail into this one
                    from . import cascade as C

                    inflow_vol += sum(C.storage(r) for r in C.failing(p, run.evidence(), "upstream")
                                      if r["key"] in meta["cascade_dams"])
                ratio = vol / (avail + inflow_vol)
                rec.put(f"ras.{sid}.outflow_volume_acft", round(vol), "ac-ft", "integrated HEC-RAS breach hydrograph")
                rep.add(f"hydraulics.{sid}.volume", "hydraulics", Status.PASS if ratio <= 1.05 else Status.FAIL,
                        f"{sid}: breach outflow volume {vol:,.0f} ac-ft vs available {avail + inflow_vol:,.0f} ac-ft "
                        f"(storage plus inflow), ratio {ratio:.2f}.", value=round(ratio, 3), expected="<= 1.05")
        if need.get(sid) == Status.FAIL and sid not in R.inundation:
            rep.add(f"hydraulics.{sid}.inundation_map", "hydraulics", Status.FAIL,
                    f"No inundation limit for '{sid}' (expected inundation_{sid}.geojson exported from RAS Mapper: "
                    "the area where the maximum depth is over 0.1 ft).", rule.source)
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
                + ("; with a Low hazard class this suggests the classification should be revisited" if flag else "."),
                "FEMA P-333; FEMA P-94 incremental consequence", round(worst, 2))
    _model_end(rep, R, thr, p.reach_mi, large_river.of(run))
    _goes_on(rep, R, thr)
    _fema_validation(run, rep, R)
    if own and not stale:
        from .expert import doctor

        doctor.gates(rep, run)  # after the others: what they already say is not said twice
    rep.add("hydraulics.model_review", "hydraulics", Status.SIGNOFF,
            "Confirm the HEC-RAS model (terrain, Manning's n, boundary conditions, breach inputs) was reviewed and matches the approved breach parameters.",
            value=meta.get("software", "unknown"))
    run.reports["hydraulics"] = rep
    return rep


def _ras_results(run: Run) -> tuple[Optional[Path], str]:
    """(folder of the HEC-RAS results in use, a warning). A folder the engineer set wins over the runs OpenEAP made."""
    p = run.project
    if p.ras_results_dir:
        d = p.path(p.ras_results_dir)
        if d.exists():
            return d, ""
        return None, f"The results folder {p.ras_results_dir} is not there."
    from .hec import ras_model

    meta, why = ras_model.current(run)
    return (ras_model.results(run), "") if meta is not None else (None, why)


def _model_end(rep: GateReport, R, thr: float, reach_mi: float, river: Optional[large_river.LargeRiver] = None) -> None:
    """Whether the runs go far enough down the river: to where the breach adds little to the flood, or to a large river with room for it."""
    last = {sid: max(rows, key=lambda r: r["river_mile"]) for sid, rows in R.scenarios.items() if rows}
    if not any(sid in last for sid in ("sdf", "sunny_day")):
        return
    rm, still, worst = max(r["river_mile"] for r in last.values()), [], 0.0
    a, b = last.get("sdf"), last.get("sdf_no_breach")
    if a and b and abs(a["river_mile"] - b["river_mile"]) < 0.05:
        rise = a["peak_wse_ft"] - b["peak_wse_ft"]
        worst = max(worst, rise)
        if rise > thr:
            still.append(f"the dam's failure still raises the design flood by {rise:.1f} ft")
    if last.get("sunny_day", {}).get("arrival_hr") is not None:
        still.append("the sunny-day breach flood still raises the river by 1 ft or more")
    more = ""
    if still and river is not None and river.ends(rm):
        held = b["peak_flow_cfs"] if a and b and abs(a["river_mile"] - b["river_mile"]) < 0.05 else 0.0
        brings = max((a["peak_flow_cfs"] - held) if a else 0.0, last["sunny_day"]["peak_flow_cfs"] if "sunny_day" in last else 0.0)
        room = f"That river carries {river.mean_cfs:,.0f} cfs on average, and a river that size several times as much in most years"
        if brings <= river.holds_cfs:
            rep.add("hydraulics.model_end", "hydraulics", Status.PASS, f"The model ends at river mile {rm:.1f}, where the stream runs into {river.name} ({river.sqmi:,.0f} sq mi). The failure brings at most "
                    f"{brings:,.0f} cfs there. {room}, so it has room for the flood. FEMA P-946 ends the study at such a river. A longer river can be modeled with Length of river modeled on the "
                    "HEC-RAS list.", "FEMA P-946 (2013), 6.3 and 8.1.1", round(brings), f"<= {river.holds_cfs:,.0f} cfs")
            return
        more = f" The model was to end here because the stream runs into {river.name}. {room}. But the failure brings {brings:,.0f} cfs, more than {river.name} is sure to hold."
    rep.add("hydraulics.model_end", "hydraulics", Status.WARN if still else Status.PASS,
            f"At the last cross section with results, river mile {rm:.1f}, " + (" and ".join(still) + ". People further down the river are not on these maps. "
            + ("Extend the HEC-RAS model further down." if R.meta.get("run_by") != "OpenEAP" else "To go on, raise Length of river modeled on the HEC-RAS list and run HEC-RAS again."
               if rm < 0.95 * reach_mi - 0.5 else f"To go on, set reach_mi in project.yaml (now {reach_mi:g} miles), look up official sources again and run the models.") + more
               if still else "the breach adds little to the flood."),
            "FEMA P-946 (2013): map down to where the breach flood no longer matters", round(worst, 2), f"<= {thr:g} ft")


def _goes_on(rep: GateReport, R, thr: float) -> None:
    """Where a drawn flood ends beside the river although no ground stops it: whether the dam's failure still matters there."""
    from .eap.scenarios import scenario
    from .eap.sheets import open_ends

    ends = open_ends(R.goes_on, [sid for sid in R.scenarios if not sid.endswith("no_breach")])
    if not ends:
        return
    ends.sort(key=lambda x: (-x["adds_ft"], x["river_mile"]))
    bad = [x for x in ends if x["adds_ft"] > thr]
    x, way = ends[0], R.meta.get("method")
    more = {"1d": "A 1D model follows the flood up a side valley for at most 5,000 ft, and holds it at the ends of its cross sections. A 2D model follows it all the way (Method on the HEC-RAS list).",
            "2d": "Give the model more room on the HEC-RAS list."}.get(way, "Extend the HEC-RAS model there.")
    said = (f"At {len(ends)} place{'s' * (len(ends) > 1)} beside the river the model ends and the flood goes on; the maps show a dark dashed line there. "
            f"The most that the dam's failure adds at {'one of them' if len(ends) > 1 else 'it'} is {x['adds_ft']:.1f} ft, near river mile {x['river_mile']:.1f} "
            f"({' and '.join(scenario(s)['label'].lower() for s in x['limits'])}, {x['depth_ft']:.0f} ft deep there)")
    rep.add("hydraulics.flood_goes_on", "hydraulics", Status.WARN if bad else Status.PASS,
            said + (f". People past {'these lines' if len(bad) > 1 else 'this line'} are not on the maps. {more}" if bad else ", which matters little to the plan."),
            "FEMA P-946 (2013): map as far as the breach flood matters", round(x["adds_ft"], 2), f"<= {thr:g} ft")


TOO_MUCH = 1.2  # times critical flow through a bank's opening: over it the check of HEC-RAS's flow warns. The levels are read some way from the bank


def _grows(rows: list[dict], streams: list[dict], flow: str, most_pct: float) -> tuple[float, Optional[tuple[float, float]], list[str]]:
    """(the largest growth of the peak flow from one place to the next in percent, from and to which river mile where no side stream explains it, the side streams that explain the others).
    streams: the side streams of the model, `flow`: the key of the flow they bring in this flood."""
    most, worst, more, names = 0.0, 0.0, None, []
    for a, b in zip(rows, rows[1:]):
        was, now = a["peak_flow_cfs"], b["peak_flow_cfs"]
        pct = (now / was - 1) * 100
        most = max(most, pct)
        if pct <= most_pct:
            continue
        here = [t for t in streams if a["river_mile"] - 0.1 <= t["river_mile"] <= b["river_mile"] + 0.5 and t.get(flow)]  # a wide flood meets it above its mouth
        if now <= was * (1 + most_pct / 100) + 1.1 * sum(t[flow] for t in here):
            names += [n for t in here if (n := f"{t.get('name') or 'an unnamed stream'} at mile {t['river_mile']:g}") not in names]
        elif pct > worst:
            worst, more = pct, (a["river_mile"], b["river_mile"])
    return most, more, names


def _ras_run_checks(rep: GateReport, meta: dict) -> None:
    """How well HEC-RAS closed its own books in the runs OpenEAP made, and what OpenEAP had to adjust."""
    one = meta.get("method") == "1d"
    guide = "HEC-RAS User's Manual, Performing a 1D Unsteady Flow Analysis" if one else "HEC-RAS 2D Modeling User's Manual"
    rep.add("hydraulics.method", "hydraulics", Status.INFO, "The HEC-RAS model is 1D: one water level per cross section, and flow only along the river. Where the flood "
            "spreads over flat ground, runs up a side valley or takes another way, a 2D model shows it better." if one else
            "The HEC-RAS model is 2D: a mesh of cells over the valley.", guide, value="1D" if one else "2D")
    runs = meta.get("summary") or {}
    vol = {k: abs(v["volume_error_pct"]) for k, v in runs.items() if v.get("volume_error_pct") is not None}
    if vol:
        early = {k: abs(v["volume_error_early_pct"]) for k, v in runs.items() if v.get("volume_error_early_pct") is not None}
        late = [k for k in vol if vol[k] <= 5.0 and early.get(k, 9.9) <= 1.0]  # made after the flood had left the dam: that changes neither the peaks nor the depths
        k = max(vol, key=lambda i: (vol[i] > 1.0 and i not in late, vol[i]))
        ok = vol[k] <= 1.0 or k in late
        said = {j: v["volume_error_hec_pct"] for j, v in runs.items() if v.get("volume_error_hec_pct", 0.0) > 1.0}
        j = max(said, key=said.get) if said else ""
        rep.add("hydraulics.volume_error", "hydraulics", Status.PASS if ok else Status.WARN,
                f"Largest volume error in the HEC-RAS runs: {vol[k]:.2f}% ({k})." + ("" if vol[k] <= 1.0 else f" It was {early[k]:.2f}% when the flood had left the dam. HEC-RAS made the rest later, while the last "
                "water ran out between two levels that are almost the same, and that changes neither the peaks nor the depths." if ok else " Shorten the computation interval and run again.") +
                (f" HEC-RAS's own log names {said[j]:.1f}% for {j}. It adds the river up from the cross sections, while its finite volume solver keeps the water in cells between them, and by these OpenEAP counts." if said else ""),
                guide, round(vol[k], 3), "<= 1% while the flood leaves the dam" if ok and vol[k] > 1.0 else "<= 1%")
    ws = {k: v["ws_error_ft"] for k, v in runs.items() if v.get("ws_error_ft") is not None}
    if ws:
        k = max(ws, key=ws.get)
        rep.add("hydraulics.ws_error", "hydraulics", Status.PASS if ws[k] <= 0.5 else Status.WARN,
                f"Largest water surface error at any step: {ws[k]:.3f} ft ({k})." + ("" if ws[k] <= 0.5 else " Shorten the computation interval and run again."),
                guide, round(ws[k], 4), "<= 0.5 ft")
    rows = [(k, b) for k, v in runs.items() for b in v.get("banks") or [] if b["can_pass_cfs"] > 0]
    if rows:
        over: dict[float, tuple] = {}  # the worst run at each bank
        for k, b in rows:
            r = b["peak_flow_cfs"] / b["can_pass_cfs"]
            if r > TOO_MUCH and r > over.get(b["river_mile"], (0.0,))[0]:
                over[b["river_mile"]] = (r, k, b)
        n = len({b["river_mile"] for _, b in rows})
        most = max(b["peak_flow_cfs"] / b["can_pass_cfs"] for _, b in rows)
        said = [f"river mile {m:g} ({k}): {b['peak_flow_cfs']:,} cfs, where at most about {round(b['can_pass_cfs'], -3):,} can pass with the water above it at "
                f"{b['level_above_ft']:g} ft; to pass that flow it would have to stand up to {b['higher_ft']:.0f} ft higher" for m, (_, k, b) in sorted(over.items())]
        text = (f"HEC-RAS sends more water through {len(over)} of {n} road and railroad banks than openings of their size can pass at critical flow: "
                + "; ".join(said) + ". So the flood above these banks can be higher than the maps show, and lower below them. "
                + ("Enter" if one else "The mesh cells are wider than the openings. Compare with the 1D model, and enter")
                + " the real bridge or culvert in HEC-RAS where homes stand above the bank.") if over else (
                f"The water HEC-RAS sends through the openings of {n} road and railroad bank{'s' if n > 1 else ''} is no more than openings of their size can pass "
                f"(at most {100 * most:.0f}% of critical flow).")
        rep.add("hydraulics.bank_openings", "hydraulics", Status.WARN if over else Status.PASS, text,
                "Chow, Open-Channel Hydraulics (1959), critical flow", round(most, 2), f"<= {TOO_MUCH:g}")
    if meta.get("notes"):
        rep.add("hydraulics.run_notes", "hydraulics", Status.INFO, "From the runs: " + meta["notes"])


def _cascade_results(run: Run, rep: GateReport, meta: dict) -> None:
    """Whether the imported runs carry the cascade failures the engineer decided on (model.yaml: cascade_dams)."""
    from . import cascade as C

    want = {r["key"]: C.title(r) for r in C.failing(run.project, run.evidence())}
    has = {str(k) for k in meta.get("cascade_dams") or []}
    if not want and not has:
        return
    if want.keys() == has:
        rep.add("hydraulics.cascade", "hydraulics", Status.PASS, "The HEC-RAS runs include the failure of "
                + ", ".join(want.values()) + ".", C.REF, ",".join(sorted(has)))
        return
    lacking, extra = [want[k] for k in sorted(want.keys() - has)], sorted(has - want.keys())
    says = ([f"The imported runs do not say that they include the failure of {', '.join(lacking)}."] if lacking else []) + (
        [f"The imported runs include the failure of {', '.join(extra)}, which the project does not."] if extra else [])
    rep.add("hydraulics.cascade", "hydraulics", Status.WARN,
            " ".join(says) + " List the dams whose breach is in the runs in model.yaml (cascade_dams: [NID IDs]).",
            C.REF, ",".join(sorted(has)) or "not stated")


def _fema_validation(run: Run, rep: GateReport, R) -> None:
    """Compare the 100-yr no-breach HEC-RAS run with FEMA's effective 1% profile."""
    ev = run.evidence()
    xs = [x for x in (ev.first("fema.lettered_xs") or []) if x.get("wsel_1pct_ft") is not None]
    if not xs:
        return
    L = run.limits.get("fema_validation", {"wsel_diff_warn_ft": 1.0, "wsel_diff_fail_ft": 3.0})
    src = ev.get("fema.lettered_xs")[0].url
    rows = R.scenarios.get("q100_no_breach")
    if not rows:
        rep.add("hydraulics.fema_validation", "hydraulics", Status.WARN,
                f"FEMA has an effective 1% profile on this reach ({len(xs)} lettered cross sections) but no 100-yr no-breach "
                "run was imported. Add scenario 'q100_no_breach' to validate the model's terrain, roughness and geometry.",
                src, len(xs))
        return
    off = run.project.datum_offset_ft if run.project.datum_offset_ft is not None else ev.first("project.datum_offset_ft")
    if off is None:
        rep.add("hydraulics.fema_validation", "hydraulics", Status.WARN,
                "Cannot compare with FEMA: the NAVD88 offset of the project datum is unknown (set datum_offset_ft).")
        return
    rows = sorted(rows, key=lambda r: r["river_mile"])
    rm = np.array([r["river_mile"] for r in rows])
    wse = np.array([r["peak_wse_ft"] for r in rows]) + off
    comp = []
    for x in xs:
        if rm[0] <= x["river_mile"] <= rm[-1]:
            model = float(np.interp(x["river_mile"], rm, wse))
            comp.append({"xs": x["xs"], "river_mile": x["river_mile"], "fema_ft": x["wsel_1pct_ft"],
                         "model_ft": round(model, 2), "diff_ft": round(model - x["wsel_1pct_ft"], 2)})
    if not comp:
        rep.add("hydraulics.fema_validation", "hydraulics", Status.WARN,
                "No FEMA lettered cross section falls inside the modeled reach; extend the model or check river miles.")
        return
    run.record.put("ras.fema_comparison", comp, "ft NAVD88", "q100_no_breach vs FEMA effective 1% WSEL", src)
    worst = max(comp, key=lambda c: abs(c["diff_ft"]))
    mean = float(np.mean([c["diff_ft"] for c in comp]))
    a = abs(worst["diff_ft"])
    stt = Status.FAIL if a > L["wsel_diff_fail_ft"] else Status.WARN if a > L["wsel_diff_warn_ft"] else Status.PASS
    rep.add("hydraulics.fema_validation", "hydraulics", stt,
            f"100-yr no-breach run vs FEMA effective 1% profile at {len(comp)} lettered cross sections: mean difference "
            f"{mean:+.2f} ft, largest {worst['diff_ft']:+.2f} ft at XS {worst['xs']} (RM {worst['river_mile']}). "
            + ("" if stt == Status.PASS else "Check terrain datum, Manning's n, structures and flow before using the model for breach runs."),
            src, round(a, 2), f"<= {L['wsel_diff_warn_ft']} ft")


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
    "research": stage_research,
    "intake": stage_intake,
    "hydrology": stage_hydrology,
    "breach": stage_breach,
    "hydraulics": stage_hydraulics,
    "eap": stage_eap,
}


def run_all(run: Run, stop_at_closed_gate: bool = True, narrative: Optional[dict[str, str]] = None) -> list[GateReport]:
    """Run stages in order. With stop_at_closed_gate, stop after the first gate that is not open,
    so nothing downstream is built on unapproved inputs."""
    return run_stages(run, STAGES, stop_at_closed_gate, narrative)


def map_steps(run: Optional[Run] = None) -> list[progress.Step]:
    """What build_maps goes through. It corrects the sizes once it knows how many sheets there are."""
    from .eap.mapset import flood_outside_ac

    more = run is not None and not run.offline and flood_outside_ac(run) >= 1.0
    return [progress.Step("map_layers", "Roads, buildings and properties in the flood", 40.0, "maps"),
            *([progress.Step("map_buildings", "Buildings and roads where the flood goes further than they were looked up", 300.0, "web")] if more else []),
            progress.Step("map_imagery", "Aerial imagery for the map sheets", 60.0, "web"),
            progress.Step("map_sheets", "Drawing the map sheets", 70.0, "maps")]


def stage_steps(run: Run, stages: list[str]) -> list[progress.Step]:
    out = [progress.Step(s, f"{s.capitalize()} stage and its checks", 2.0) for s in stages if s != "eap"]
    if "eap" in stages:
        out += [progress.Step("eap", "The text of the EAP", 2.0)] + (map_steps(run) if "maps" not in run.cache else [])
        out.append(progress.Step("eap_document", "The EAP document", 10.0, "maps"))
    return out


def run_stages(run: Run, stages: list[str], stop_at_closed_gate: bool = False, narrative: Optional[dict[str, str]] = None, say: Any = None,
               watch: Any = None) -> list[GateReport]:
    """The stages one after the other. say, watch: see progress.Progress."""
    out: list[GateReport] = []
    run.say = p = progress.Progress(stage_steps(run, stages), say or (lambda s: None), watch=watch)
    if isinstance(say, progress.Bar):
        say.follow(p)
    try:
        for s in stages:
            p.start(s)
            rep = stage_eap(run, narrative) if s == "eap" else STAGE_FUNCS[s](run)
            out.append(rep)
            run.save()
            if stop_at_closed_gate and not rep.is_open(run.signoffs):
                break
        p.end()
    finally:
        run.say = None
    return out
