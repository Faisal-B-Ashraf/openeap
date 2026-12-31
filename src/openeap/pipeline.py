"""The OpenEAP pipeline: fixed stages, each closed by a gate of checks.

    research -> intake -> hydrology -> breach -> hydraulics -> eap

Each stage reads the project and the calculation record, adds computed values with
their method and reference, and returns a GateReport. The next stage starts only
when the previous gate is open (no FAIL, every WARN/SIGNOFF approved by a person).
"""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import requests

from . import breach as br
from . import net
from . import pmp as pmp_maps
from . import progress, states, sunny_day, volumes
from .computer import awake
from .data import atlas14
from .gates import GateReport, SignoffLog, Status, load_limits, mark, range_check, same_value
from .hec import dams_above, large_river, longer, ras_read, river_end
from .hec import level as model_level
from .hydrology import LAG_CN, ONE_STORM_SQMI, SCS_TYPES, Reservoir, design_inflow, lag_cn, route, sdf_requirement, storm_without_atlas14
from .plain import Unreadable, in_a_row, read_text, take_away, write_text
from .project import CalcRecord, HazardClass, Project
from .research import flow_length, gaps, low_places, overland, own_stream, record_area, same_reservoir, sources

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
            self.cache["reservoir"] = r = Reservoir(self.project.dam, keep_top=bool((self.project.input_sources or {}).get("dam.max_storage_acft#reviewed")),
                                                         guessed=volumes.guessed(self.project.input_sources, "normal_storage_acft"))
            if self.measured_volumes:
                r.fit_note = "stage-storage table from the ground above the lake in the USGS 3DEP lidar" + self.project.input_sources["dam.stage_storage"].partition("above the lake")[2].partition(", https")[0]
        return self.cache["reservoir"]

    @property
    def measured_volumes(self) -> bool:
        """Whether the storage table of the project is the one that research measured in the lidar."""
        return bool(self.project.dam.stage_storage) and "3DEP lidar" in (self.project.input_sources or {}).get("dam.stage_storage", "")

    def ddf(self) -> Optional[atlas14.DDF]:
        """The rain depths of NOAA Atlas 14 at the dam. None where there are none: `no_ddf` says why."""
        if "ddf" not in self.cache:
            self.cache["ddf"], self.cache["no_ddf"] = self._ddf()
        return self.cache["ddf"]

    def _ddf(self) -> tuple[Optional[atlas14.DDF], str]:
        d = self.project.dam
        path = self.project.path(self.project.hydrology.atlas14_csv)
        if path and path.exists():
            try:
                return atlas14.parse_csv(read_text(path)), ""
            except ValueError as e:
                return None, (f"{path.name} can't be used: {e}. Save the table of precipitation depth in English units from {atlas14.PAGE} as CSV, or take "
                              "hydrology.atlas14_csv out of the project and OpenEAP gets the table itself")
        if atlas14.missing(d.state):
            return None, f"NOAA Atlas 14 does not cover {states.name(d.state)}"
        own = path or (self.outdir / "atlas14.csv")
        if self.offline:
            before = atlas14.kept(own, d.latitude, d.longitude)
            return before, "" if before else f"there is no table for this place in the project, and OpenEAP runs without the internet here. The table comes from {atlas14.PAGE}"
        try:
            return atlas14.fetch(d.latitude, d.longitude, own), ""
        except (requests.RequestException, ValueError) as e:
            return None, net.in_words(e)

    def evidence(self):
        from .research.evidence import EvidenceLog

        if "evidence" not in self.cache:
            root = Path(self.project.root or ".")
            self.cache["evidence"] = EvidenceLog.load(root / self.project.research_dir / "facts.json")
        return self.cache["evidence"]

    def save(self) -> None:
        self.record.save(self.outdir / "calc_record.json")
        write_text(self.outdir / "gate_report.json", json.dumps({k: v.as_dict() for k, v in self.reports.items()}, indent=2, default=float))

    def gate_open(self, stage: str) -> bool:
        r = self.reports.get(stage)
        return bool(r and r.is_open(self.signoffs))



# =============================================================================
# Stage 0: research (facts from official sources and the web, each cited)
# =============================================================================


def _fact_line(f, show=lambda v: f"{v:,.1f}") -> str:
    v = f.value if not isinstance(f.value, float) else show(f.value)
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
    from .research.collect import COLLECTOR_VERSION

    if 0 < ev.collector < COLLECTOR_VERSION:
        rep.add("research.older", "research", Status.WARN, "An older OpenEAP looked this dam up. This one finds more in the same sources, and reads some of them in another way: open the guided setup, which looks everything up again, "
                "or run `openeap research`.", value=ev.collector)
    if ev.failed():
        rep.add("research.gaps", "research", Status.WARN, gaps.text(ev), value=len(ev.failed()))

    def compare(cid, key, proj_val, tol, label, units, pct=False, show=lambda v: f"{v:,.1f}"):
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
                    f"{label}: the project uses {show(proj_val)} {units}, and the research found " + "; ".join(_fact_line(f, show) for f in bad)
                    + f". Tolerance {tol:g}{'%' if pct else ' ' + units}. Decide which value governs.",
                    value=f"{proj_val}:" + ",".join(str(f.value) for f in bad))
        else:
            rep.add(cid, "research", Status.PASS,
                    f"{label}: project value {show(proj_val)} {units} agrees with " + "; ".join(f"{f.value} ({f.source})" for f in fs) + ".")

    apart = _far_apart(ev, d) if own_stream.on_record(p) is not None else None
    if apart:
        rep.add("research.drainage_area", "research", Status.WARN if p.input_sources.get(f"{record_area.PATH}#reviewed") else Status.SIGNOFF, *apart)
    else:
        compare("research.drainage_area", record_area.PATH, d.drainage_area_sqmi, L.get("drainage_area_tolerance_pct", 10), "Drainage area", "sq mi", pct=True, show=record_area.number)
    compare("research.height", "dam.height_ft", d.height_ft, L.get("height_tolerance_ft", 5), "Dam height", "ft")

    # Lidar sees ground and water surfaces only. Crest minus the lowest return downstream is a lower bound on the height.
    from .research.reservoir import tie

    by_the_lake = (tie(ev, d) or (None, ""))[1]  # then the crest in the lidar is not the top of the dam, and neither its height nor its low point says anything about the dam's
    chk = ev.first("dam.lidar_crest_check")
    if isinstance(chk, str) and chk.startswith("not resolved"):
        rep.add("research.lidar_crest", "research", Status.WARN,
                "Lidar did not find the dam crest near the NID point (" + chk[len("not resolved: "):] + "). "
                + (f"The levels are tied to NAVD88 another way: {by_the_lake}. The top of the dam and its low point are not available from lidar; use record drawings or a survey." if by_the_lake else
                   "Crest, crest low point and datum offset are not available from lidar; check the NID coordinates against aerial imagery and use record drawings or a survey."),
                ev.get("dam.lidar_crest_check")[0].url, chk)
    cat = ev.first("dam.crest_above_toe_ft")
    if cat is not None and not by_the_lake:
        f = ev.get("dam.crest_above_toe_ft")[0]
        toe = ev.get("dam.toe_surface_navd88_ft")
        foot, much = ev.first("dam.crest_above_foot_ft"), L.get("height_tolerance_ft", 5)  # the first is not known in older research, nor where the lidar shows no face
        least, low_by = cat if foot is None else min(cat, foot), cat - d.height_ft
        if least - d.height_ft > much:
            rep.add("research.height_lower_bound", "research", Status.WARN,
                    f"Lidar shows the crest {least:.1f} ft above the {'lowest surface within 600 ft downstream' if foot is None else 'foot of the dam'}, more than the project's {d.height_ft:g} ft dam height. "
                    + ("Either the dam is higher than that, or the stream falls steeply right below it" if foot is None else "The height must be at least that") + "; check the height and the NID point.",
                    f.url, f"{d.height_ft}:{least}")
        elif -low_by > max(6.0, 0.3 * d.height_ft):
            rep.add("research.height_lower_bound", "research", Status.WARN,
                    f"Lidar shows the crest only {cat:.1f} ft above the lowest surface downstream, and the project has a {d.height_ft:g} ft dam. Either the height on paper counts a part below "
                    "the ground (the structural height goes down to the foundation), or lidar sees deep water below the dam. The breach is worked out for the project's height, and HEC-RAS can't "
                    "breach below the ground. Compare it with the drawings.", f.url, f"{d.height_ft}:{cat}")
        else:
            rep.add("research.height_lower_bound", "research", Status.PASS,
                    f"Lidar shows the crest {cat:.1f} ft above the lowest surface downstream ({toe[0].note if toe else ''}). "
                    + (f"The ground goes on falling below the dam, whose foot lies {foot:.1f} ft under the crest. " if low_by > much else "") +
                    f"Lidar cannot see the streambed under water or the foundation, so this is only a lower bound; it is "
                    f"consistent with the project's {d.height_ft:g} ft height.", f.url)

    # inputs the guided setup filled in automatically from official services: reviewed here, not asked in setup
    review = {"datum_offset_ft": Status.SIGNOFF, "dam.normal_pool_elev_ft": Status.SIGNOFF, "dam.stage_storage": Status.SIGNOFF,
              "hydrology.curve_number": Status.SIGNOFF, "dam.crest_length_ft": Status.SIGNOFF}
    for key, src in sorted(p.input_sources.items()):
        if "#" in key or "filled in automatically" not in src:
            continue
        val = _in_project(p, key)
        if src.startswith("research:"):
            where = src[9:].split(" (filled in automatically")[0].strip()
            links = re.findall(r"https?://\S+", where)
            named, *how = re.split(r"(?<=\)): ", re.sub(r",? *https?://[^ ;]+", "", where).strip(), maxsplit=1)
            asks = key in review and (key != "dam.crest_length_ft" or "3DEP lidar" in where)  # a length on record needs no approval
            rep.add(f"research.auto.{key}", "research", review[key] if asks else Status.INFO,
                    f"{_said(key, val)} was filled in from official data ({named}). " + "".join(f"{x[0].upper()}{x[1:]}. " for x in how)
                    + ("Confirm it, or replace it with record drawings, a survey or a calibrated model." if asks else ""),
                    " ".join(links), value=val)
        elif src.startswith("assumed:") and key in review:
            how = src[8:].split(" (filled in automatically")[0].strip().rstrip(".")
            rep.add(f"research.auto.{key}", "research", Status.SIGNOFF,
                    f"{_said(key, val)} is a default ({how}). Confirm it or replace it." if val is not None else f"{_said(key, 'not known')}. {how}. Enter it, or confirm that the plan does without it.", value=val)

    if d.normal_pool_elev_ft is None:
        run.reservoir()  # derives the normal pool from the storage curve, as intake does
    from .research.reservoir import doubt as against

    doubt = against(ev, d)
    if doubt:
        if run.reservoir().normal_pool_given:  # else the sign-off of the level that OpenEAP took says it: intake.normal_pool_assumed
            rep.add("research.normal_pool", "research", Status.INFO, f"{doubt} The project has {d.normal_pool_elev_ft:,.1f} ft.", value=round(d.normal_pool_elev_ft, 2))
    elif d.normal_pool_elev_ft is not None:
        compare("research.normal_pool", "reservoir.water_surface_project_datum_ft", d.normal_pool_elev_ft,
                L.get("pool_tolerance_ft", 3),
                "Normal pool (project datum) vs the lidar pool on the flight date, tied to the project datum through the dam crest",
                "ft")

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
                "Dams on the downstream flow path (USGS NLDI): " + (", ".join(f"{x.get('name')} (" + (f"RM {x['river_mile']}" if x.get("river_mile") is not None else "river mile not known") + ")" for x in dn) or "none")
                + ("" if same else f". Project lists: {', '.join(reviewed) or 'none'}."), ev.get("watershed.downstream_dams")[0].url,
                ";".join(names))

    _cascade_gates(run, rep)
    beside = ev.first(same_reservoir.FACT)
    if beside:
        says, asks = same_reservoir.says(beside, d.name)
        rep.add("research.same_reservoir", "research", Status.SIGNOFF if asks else Status.WARN, says, ev.get(same_reservoir.FACT)[0].url, same_reservoir.key(beside))

    fl = ev.first("downstream.screening_flood") or {}
    if fl.get("hill"):
        h = fl["hill"]
        rep.add("research.stream_into_hill", "research", Status.SIGNOFF,
                f"At river mile {h['river_mile']:g} the stream on the national map runs into a hill: the lowest ground on its line rises from {h['floor_ft']:,.0f} to {h['top_ft']:,.0f} ft. It sinks into the ground "
                "there, goes through a tunnel, or was moved after the map was made. No flood follows it through the hill, so OpenEAP ends the flood's way there. With the whole reservoir in the valley "
                f"the water would stand at about {h['lake_ft']:,.0f} ft{', and run over the hill' if h['lake_ft'] > h['top_ft'] else ''}, higher in a storm that brings water of its own. What a cave or a tunnel lets "
                "through is not counted, so these levels are rather too high than too low. Look at the place on a topographic map. If the valley has another way out, the places along that way are missing here.", ev.get("downstream.screening_flood")[0].url, h["river_mile"])

    own = ev.first(own_stream.FACT)
    if own:
        rep.add("research.own_stream", "research", Status.SIGNOFF, _own_stream(own, ev.first("dam.line")), ev.get(own_stream.FACT)[0].url, [own["into"]["comid"], own["into"]["to_mile"], own["by"]])
    acres, other = ev.first(record_area.ACRES), ev.first(record_area.STREAM)
    if acres:
        rep.add("research.area_in_acres", "research", *_in_acres(acres, d.drainage_area_sqmi, bool(p.input_sources.get(f"{record_area.PATH}#reviewed"))), ev.get(record_area.ACRES)[0].url, [acres["record"], round(d.drainage_area_sqmi, 4)])
    if other:
        name, at = (q["name"] or "a stream without a name on the map" for q in (other, other["point"]))
        rep.add("research.mapped_stream", "research", Status.INFO if other["seen"] else Status.SIGNOFF,
                f"The dam's point lies on the land of {at} ({record_area.number(other['point']['sqmi'])} sq mi), but {record_area.number(other['record_sqmi'])} sq mi drain to the dam on record. {name[0].upper() + name[1:]}, which passes "
                f"{other['off_ft']:,} ft from the point, has about that area ({record_area.number(other['sqmi'])} sq mi), so OpenEAP follows it. "
                + ("The lidar shows the dam across it." if other["seen"] else "The lidar does not show the dam across it. Look at the place on the satellite map: all that lies downstream depends on it."),
                ev.get(record_area.STREAM)[0].url, [other["comid"], other["seen"]])
    recorded, land = own_stream.on_record(run.project) is not None, ev.first(own_stream.LAND)
    if not own and not record_area.still(acres, d.drainage_area_sqmi) and (said := _which_stream(ev, d, recorded)):
        rep.add("research.which_stream", "research", Status.SIGNOFF, said, value=[round(d.longitude, 5), round(d.latitude, 5)])
    elif not own and not recorded and land and land["mapped_sqmi"] >= 1.5 * land["area_sqmi"]:
        rep.add("research.watershed", "research", Status.SIGNOFF,
                f"No record has the area that drains to this dam. OpenEAP measured it in the lidar: {land['area_sqmi']:,.2f} sq mi. The watershed of the national map has {land['mapped_sqmi']:,.2f} sq mi, because it goes down to "
                "the next confluence below the dam. The lidar does not show the culverts under roads, so a road's bank can cut a part of the watershed off. Compare the area with a topographic map or with USGS StreamStats, "
                "and enter the right one as the drainage area.", "https://streamstats.usgs.gov/ss/", [land["area_sqmi"], land["mapped_sqmi"]])

    over = ev.first("downstream.overland") or {}
    if overland.far(over.get("stretches")) or over.get("holds"):
        rep.add("research.overland", "research", Status.SIGNOFF, _over_land(over), ev.get("downstream.overland")[0].url, [[x["from_mile"], x["to_mile"]] for x in over["stretches"]])

    st = ev.first("fema.effective_study", "missing")
    xs = ev.first("fema.lettered_xs")
    if st == "missing":
        pass
    elif st is None:
        rep.add("research.fema_study", "research", Status.WARN,
                "No FEMA effective flood study at the dam (NFHL). Validate the hydraulic model with gages or high-water marks instead.")
    else:
        rep.add("research.fema_study", "research", Status.PASS,
                f"FEMA effective study {st.get('study_id')}, FIRM panel {st.get('firm_panel')} effective {st.get('panel_effective')}; "
                + ("its cross sections were not looked up, because the way of the river below the dam is not known. " if xs is None else
                   f"{len(xs)} lettered cross sections with 1% water-surface elevations on the flow path. The hydraulics gate compares your 100-yr no-breach run against them. ")
                + "The effective HEC-RAS model can be requested from FEMA (Engineering Library).",
                ev.get("fema.effective_study")[0].url, len(xs or []))

    surveys = ev.get("reservoir.storage_survey")
    if surveys:
        rep.add("research.storage_survey", "research", Status.SIGNOFF,
                "Reservoir survey found: " + "; ".join(_fact_line(f) for f in surveys)
                + ". Decide whether to update the stage-storage curve from it.", value=";".join(str(f.value) for f in surveys))
    elif (not d.stage_storage or run.measured_volumes) and d.year_completed and date.today().year - d.year_completed > L.get("storage_curve_age_years", 30):
        rep.add("research.storage_survey", "research", Status.WARN,
                (f"No reservoir survey found for a dam completed in {d.year_completed}. The lidar measures the volume above the lake, not the one below it, and sediment may have reduced that; "
                 if run.measured_volumes else f"No stage-storage table and no reservoir survey found for a dam completed in {d.year_completed}. Sediment may have reduced storage; ")
                + "consider a bathymetric survey or the latest owner/state survey.", value=d.year_completed)

    try:
        pmf_based = sdf_requirement(d.hazard_class, run.project.hydrology.hazard_profile, d).kind == "pmf_fraction"
    except ValueError:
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
        now = _in_project(p, pr.field)
        if same_value(now, pr.value, pr.field) or now and pr.field in ("dam.stage_storage", "datum_offset_ft"):  # it stands in the project already, or its place, empty then, has been filled since. Where that came from is asked about above
            continue
        rep.add(pr.id, "research", Status.SIGNOFF,
                f"Proposed project update: {_said(pr.field, pr.value)}. {pr.reason} Approve, then run `openeap apply-research`.",
                value=pr.value if not isinstance(pr.value, list) else ";".join(map(str, pr.value)))

    for f in ev.facts:
        if isinstance(f.value, (int, float)) and not isinstance(f.value, bool):
            rec.put(f"research.{f.key}.{f.source.split(' ')[0].lower()}", f.value, f.units, f.method, f.url)
    run.reports["research"] = rep
    return rep


def _in_project(p: Project, key: str) -> Any:
    """The value at a path like dam.normal_pool_elev_ft."""
    val: Any = p.model_dump()
    for part in key.split("."):
        val = val.get(part) if isinstance(val, dict) else None
    return val


def _said(key: str, val: Any) -> str:
    """An input as guided setup calls it, with its value."""
    from .guide.catalog import load_catalog

    try:
        r = load_catalog().get(key)
    except KeyError:
        return f"{key} = {val}"
    if key == "dam.stage_storage" and val:
        from .research.reservoir import words

        return f"{r.label}: {words(val)}"
    if isinstance(val, (list, dict)):
        return f"{r.label}: a list of {len(val)}"
    return f"{r.label}: {val:,.6g} {r.units}".rstrip() if isinstance(val, (int, float)) and not isinstance(val, bool) else f"{r.label}: {val}"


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
            rep.add(cid, "research", Status.WARN, f"{who} could not be screened: the NID gives no height or no storage. If it is a real dam that the breach flood could take along, "
                    f"enter its height and storage in guided setup, under Another dam on the stream (project.yaml: cascade_dams.{r['key']}).", C.REF, "no data")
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
    few = C.together(p, ev)
    if few and few["matters"]:
        rep.add("research.cascade_together", "research", Status.WARN,
                f"{len(few['rows'])} dams upstream are taken to hold, because each one alone holds too little to matter here. Together they hold {few['acft']:,} ac-ft, {few['pct']}% of the water behind {p.dam.name}. One storm falls on all of them, so "
                "several can fail at about the same time, and the design flood is computed without that. Judge whether it matters here. A dam that should fail in the design flood gets a yes in guided setup "
                "(project.yaml: cascade_dams.<NID ID>.include).", C.REF, f"{len(few['rows'])} dams, {few['acft']:,} ac-ft")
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
    if states.beyond(d.state):
        rep.add("intake.beyond_the_map", "intake", Status.WARN, states.beyond(d.state))
    if seen is None:
        return
    off = round(PL.off_line_ft(seen, d.longitude, d.latitude))
    lat, lon = seen["middle"][1], seen["middle"][0]
    there = PL.far_ft(seen["middle"] if seen.get("used") == "lidar" else seen["point"], (d.longitude, d.latitude))
    if there > PL.SAME_FT:
        rep.add("intake.dam_place", "intake", Status.WARN, f"The research looked everything up {there:,.0f} ft from where the dam stands in the project now: the watershed, the river below the dam, the "
                "roads and the houses. Look up official sources again.", value=round(there), expected=f"within {PL.SAME_FT:g} ft")
    elif not seen.get("clear"):
        crest = PL.dam_at(run.evidence(), d.longitude, d.latitude, d.height_ft, run.evidence().first("dam.crest_elev_navd88_ft"))
        rep.add("intake.dam_place", "intake", Status.INFO, ("The lidar does not show clearly where the dam stands near its point." if crest is None else
                f"The lidar shows the dam's crest {'at' if off <= PL.OFF_FT else f'{off:,} ft from'} its point, but not clearly along its whole length.") + " Check the point on the map.")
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


def _area_check(run: Run, rep: GateReport) -> None:
    """A drainage area that looks like acres, as long as no research has held it against the stream map (research.area_in_acres)."""
    d = run.project.dam
    if any(f.origin == "derived" for f in run.evidence().get(record_area.PATH)) or not record_area.may_be_acres(d, d.drainage_area_sqmi, record_area.ODD_IN):
        return
    rep.add("intake.drainage_area", "intake", Status.WARN, f"The full reservoir would hold only {record_area.holds_in(d, d.drainage_area_sqmi):.2g} inches of the runoff from the project's {d.drainage_area_sqmi:,.10g} square miles. "
            f"Either the dam stands on a large river, or the area is in acres: {d.drainage_area_sqmi:,.10g} acres are {record_area.number(record_area.in_sqmi(d.drainage_area_sqmi))} square miles. In the national inventory most records of "
            "Missouri and Georgia have acres in this column. Look up official sources, which holds the area against the stream map and the lidar, or enter the right one.", value=round(d.drainage_area_sqmi, 4))


def _volume_check(run: Run, rep: GateReport) -> None:
    """The water behind the dam with the pool at its top: what the flood is computed with, and what is on record, against what the lidar shows."""
    from .research import reservoir as RS

    p, d = run.project, run.project.dam
    got = RS.of(run.evidence(), d.model_copy(update={"normal_storage_acft": None}) if RS.by_lidar(p.input_sources, "normal_storage_acft") or volumes.guessed(p.input_sources, "normal_storage_acft") else d,
                p.datum_offset_ft)
    if got is None:
        return
    rows, below = got
    top, used = RS.at(rows, d.crest), run.reservoir().elev_storage(d.crest)
    says = f"By the lidar {top:,.0f} acre-feet stand behind the dam when the water reaches its top ({d.crest:g} ft). Below the lake: {below}."
    if run.measured_volumes and RS.by_lidar(p.input_sources, "max_storage_acft"):
        rep.add("intake.volume_at_top", "intake", Status.INFO, f"{says} No record gives a volume to hold it against.", value=round(top))
        return
    if run.measured_volumes:
        other, what = float(d.max_storage_acft), "OpenEAP's guess for the project was" if volumes.guessed(p.input_sources, "max_storage_acft") else "The dam's record has"
        after = "The flood is computed with the lidar's volumes. If drawings or a survey bear the record out, enter their storage table."
    else:
        other, what = used, "The flood is computed with your storage table, which has" if d.stage_storage else "The flood is computed with a curve through the volumes of the project, one of them a guess of OpenEAP's, which has" if any(
            volumes.guessed(p.input_sources, k) for k in ("normal_storage_acft", "max_storage_acft")) else "The flood is computed with a curve through the volumes on the dam's record, which has"
        after = "The size of the breach flood follows this volume. Take the lidar's table (guided setup offers it), or keep yours if drawings or a survey bear it out."
    ratio = other / top
    apart = max(ratio, 1 / ratio)
    rep.add("intake.volume_at_top", "intake", Status.PASS if apart <= volumes.CLOSE else Status.WARN if apart > RS.APART or not run.measured_volumes else Status.INFO,
            f"{says} {what} {other:,.0f}" + (", which goes with it." if apart <= volumes.CLOSE else f", {'only ' if ratio < 1 else ''}{ratio:.2g} times that. {after}"),
            value=round(ratio, 2), expected=f"within a factor of {volumes.CLOSE:g}")


def _way_out_check(run: Run, rep: GateReport) -> None:
    """The project's spillways against the lowest way out of the reservoir that the lidar shows."""
    from . import spillway as SP

    p, d = run.project, run.project.dam
    w = SP.way(run.evidence(), d, p.datum_offset_ft)
    if w is None:
        return
    low, room = min((o.crest_elev_ft for o in d.outlets), default=d.crest), SP.passes(d.outlets, d.crest)
    shows = f"The lidar shows {w.says()}. With the water at the top of the dam it lets out about {w.passes_cfs:,.0f} cfs"
    src = p.input_sources or {}
    kept = src.get("dam.outlets") or ""
    decided = src.get("dam.outlets#reviewed") or (kept.removeprefix("user: ") if kept.startswith("user: confirmed") else "")
    value = f"{w.crest_ft:.1f}"
    if low > w.crest_ft + max(1.0, SP.CLEAR * d.height_ft) and w.passes_cfs * SP.LIKE >= room:  # a notch in the rim lets out too little to matter
        lacks = f"the project's lowest spillway begins {low - w.crest_ft:.1f} ft higher" if d.outlets else "the project has no spillway"
        rep.add("intake.way_out", "intake", Status.INFO if decided else Status.WARN, f"{shows}, and {lacks}. The water would leave the reservoir there first, and the design flood would not stand as high behind the "
                f"dam.{w.doubt} Look at the place on an aerial photo, and enter it if it is a spillway.{f' Kept as it is: {decided}.' if decided else ''}", w.link, value=value)
    elif w.passes_cfs > SP.LIKE * room:
        rep.add("intake.way_out", "intake", Status.INFO if decided else Status.WARN, f"{shows}, and the project's spillways {room:,.0f} cfs. The discharge on record is often that of a pipe alone. If water may run "
                f"there, enter it as a second spillway: the design flood then stands lower behind the dam.{f' Kept as it is: {decided}.' if decided else ''}", w.link, value=value)
    elif abs(low - w.crest_ft) <= max(1.0, SP.CLEAR * d.height_ft):
        rep.add("intake.way_out", "intake", Status.PASS, f"{shows}. The project's spillway begins at {low:,.1f} ft.", w.link, value=value)


def stage_intake(run: Run) -> GateReport:
    p, d = run.project, run.project.dam
    rep = GateReport("intake")
    rec = run.record

    if p.unknown:
        one = len(p.unknown) == 1
        rep.add("intake.unknown_names", "intake", Status.WARN, f"The project file has {'a name' if one else 'names'} that OpenEAP doesn't know, so nothing uses {'its value' if one else 'their values'}: {'; '.join(p.unknown)}. "
                f"Correct the name{'' if one else 's'} in the file, or take {'it' if one else 'them'} out.", value=len(p.unknown), expected="0")

    if p.project.demo:
        rep.add("intake.demo_data", "intake", Status.WARN,
                "Project is flagged as a demonstration; some inputs are assumed and marked as such.",
                value="demo")

    rec.put("dam.name", d.name)
    rec.put("dam.nid_id", d.nid_id, method="NID")
    def whose(k: str) -> str:
        src = p.input_sources.get(f"dam.{k}", "")
        return "OpenEAP's own guess" if volumes.guessed(p.input_sources, k) else "measured in the research" if src.startswith("research:") and "National Inventory" not in src else "NID / user"

    rec.put("dam.height_ft", d.height_ft, "ft", whose("height_ft"))
    rec.put("dam.crest_length_ft", d.crest_length_ft, "ft", whose("crest_length_ft"))
    rec.put("dam.crest_elev_ft", d.crest, "ft", "project datum")
    rec.put("dam.max_storage_acft", d.max_storage_acft, "ac-ft", whose("max_storage_acft"))
    rec.put("dam.normal_storage_acft", d.normal_storage_acft, "ac-ft", whose("normal_storage_acft"))
    rec.put("dam.surface_area_acres", d.surface_area_acres, "acres", whose("surface_area_acres"))
    rec.put("dam.drainage_area_sqmi", d.drainage_area_sqmi, "sq mi", whose("drainage_area_sqmi"))
    rec.put("dam.year_completed", d.year_completed)
    rec.put("dam.latitude", d.latitude)
    rec.put("dam.longitude", d.longitude)

    if re.search(r"no ?name|unnamed|\bunknown\b", d.name, re.I):  # one dam in twelve has no name in the inventory, or a stand-in such as SCNONAME 39005
        rep.add("intake.dam_name", "intake", Status.WARN,
                f"The national inventory has no name for this dam, only \"{d.name}\". Whoever answers the phone in an emergency needs a name they know, such as the lake's or the road's. Enter it in guided setup.", value=d.name)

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
    _area_check(run, rep)

    if d.normal_storage_acft > d.max_storage_acft:
        rep.add("intake.storage_order", "intake", Status.FAIL,
                f"Normal storage ({d.normal_storage_acft:,.0f} ac-ft) exceeds max storage ({d.max_storage_acft:,.0f} ac-ft).")
    else:
        rep.add("intake.storage_order", "intake", Status.PASS, "Normal storage is less than or equal to max storage.")
    for q in volumes.look(d if run.reservoir().normal_pool_given else d.model_copy(update={"normal_pool_elev_ft": None})):  # two numbers on the record that cannot both be true
        kept = p.input_sources.get(f"{q.path}#reviewed", "")
        then = {"intake.pool_and_volumes": lambda q: f"The volumes fit a normal pool at about {q.value:,.1f} ft. The sunny-day flood starts from that level, so take it from the dam's papers, or confirm the one you have.",
                "intake.top_volume": lambda q: f"Until you decide, OpenEAP takes {q.value:,.0f} ac-ft for the top of the dam, {q.basis}. If the volume on record is right, the normal pool stands at about "
                                               f"{volumes.by_volumes(d):,.1f} ft: enter that level.",
                "intake.same_volumes": lambda q: f"Until you enter the real one, OpenEAP takes {q.value:,.0f} ac-ft for the top of the dam, {q.basis}.",
                "intake.pool_and_spillway": lambda q: "The sunny-day flood starts from the pool, and usually the design flood too: take both levels from the dam's papers, or confirm the ones you have.",
                "intake.spillway_gates": lambda q: f"Guided setup offers {q.basis}.", "intake.spillway_pipe": lambda q: "Guided setup asks for it."}[q.id](q)
        still = f" The flood is computed with {q.value:,.0f} ac-ft there all the same, because the water that comes on top needs room." if q.id == "intake.same_volumes" else ""
        rep.add(q.id, "intake", Status.INFO if kept else Status.SIGNOFF, f"{q.says} " + (f"You decided: {kept}.{still}" if kept else then), value=q.value if not isinstance(q.value, list) else mark(q.value))

    from .research.reservoir import acres

    lake = acres(run.evidence(), d, p.datum_offset_ft)
    if d.normal_storage_acft > 0 and (lake or d.surface_area_acres):
        mean_depth = d.normal_storage_acft / (lake or d.surface_area_acres)
        rec.put("reservoir.mean_depth_normal_ft", round(mean_depth, 2), "ft", f"normal storage / surface area{' in the lidar' if lake else ''}")
        ok = 0.5 <= mean_depth <= d.height_ft
        rep.add("intake.mean_depth", "intake", Status.PASS if ok else Status.WARN,
                f"Mean depth at normal pool = {mean_depth:.1f} ft "
                + ("is plausible" if ok else f"is implausible for a {d.height_ft:g} ft dam; check storage and surface area units"),
                value=round(mean_depth, 2), expected=f"0.5 to {d.height_ft:g} ft")

    res = run.reservoir()
    rec.put("reservoir.stage_storage_method", res.fit_note)
    rec.put("reservoir.storage_at_top_acft", round(res.elev_storage(d.crest)), "ac-ft", "storage curve at the top of the dam")
    rec.put("dam.normal_pool_elev_ft", round(d.normal_pool_elev_ft, 2) if d.normal_pool_elev_ft is not None else None, "ft", res.fit_note)
    if res.normal_pool_assumed:
        rep.add("intake.normal_pool_assumed", "intake", Status.SIGNOFF,
                f"Approve the level of the normal pool, {d.normal_pool_elev_ft:.1f} ft, or enter the real one: it is assumed {res.normal_pool_assumed}. {res.normal_pool_unknown}. "
                "The sunny-day failure starts from it.", value=round(d.normal_pool_elev_ft, 2))
    elif res.normal_pool_by_volumes:
        from .research import reservoir as RS

        given = RS.on_record(d, p.input_sources)
        seen, way = RS.pool(run.evidence(), given), RS.lower_way(run.evidence(), given, p.datum_offset_ft)
        rep.add("intake.normal_pool_assumed", "intake", Status.SIGNOFF,
                f"Approve the level of the normal pool, {d.normal_pool_elev_ft:.1f} ft, or enter the real one: nothing on the record gives it. OpenEAP takes this one: {res.normal_pool_by_volumes}. "
                + (f"{seen[1]} " if seen and seen[1] else "") + (f"{way[1]} " if way else "") + "The sunny-day failure starts from the normal pool.", value=round(d.normal_pool_elev_ft, 2))
    if d.stage_storage and res.normal_pool_given and d.normal_storage_acft > 0:
        s_at = res.elev_storage(d.normal_pool_elev_ft)
        err = (s_at - d.normal_storage_acft) / d.normal_storage_acft * 100
        tol = run.limits.get("intake", {}).get("normal_pool_storage_tolerance_pct", 20)
        rec.put("reservoir.storage_at_normal_pool_acft", round(s_at, 0), "ac-ft", "storage curve at the normal pool elevation")
        lidar = run.measured_volumes  # that table leaves the volume on record only where the lake has no room for it, and says so where it is approved
        rep.add("intake.normal_pool_storage", "intake", Status.PASS if abs(err) <= tol else Status.INFO if lidar else Status.WARN,
                f"The storage curve gives {s_at:,.0f} ac-ft at the normal pool ({d.normal_pool_elev_ft:.1f} ft) versus "
                f"{d.normal_storage_acft:,.0f} ac-ft normal storage ({err:+.0f}%). "
                + ("" if abs(err) <= tol else "The curve is the lidar's, and the volume on record has no place in the lake that it shows: the sign-off for that curve says why. A table from record "
                   "drawings or a bathymetric survey is better." if lidar else "The normal pool, normal storage and storage curve disagree; a stage-storage "
                   "table from record drawings or a bathymetric survey is needed before routing."),
                value=round(err, 1), expected=f"within {tol:g}%")
    if not d.stage_storage and not res.area_matched:
        rep.add("intake.stage_storage_area", "intake", Status.WARN,
                f"The volumes on record put the lake's area at normal pool at about {res.area_at_normal_acres:,.0f} acres, and the record says {d.surface_area_acres:,.0f}. "
                "One of the numbers is off, or the reservoir has an unusual shape; a stage-storage table is needed.", value=res.fit_note)
    if not d.stage_storage:
        rep.add("intake.stage_storage", "intake", Status.WARN,
                f"There is no stage-storage table. OpenEAP computes with {res.fit_note.replace(' (no stage-storage table)', '')}. Replace it with the curve of a survey for final work.",
                value=res.fit_note)
    _volume_check(run, rep)

    if not d.outlets:
        rep.add("intake.spillway", "intake", Status.WARN,
                "No spillway defined; all outflow will pass over the dam crest in routing.")
    for o in d.outlets:
        if o.source != "user":
            rep.add(f"intake.outlet.{o.name}", "intake", Status.WARN,
                    f"Outlet '{o.name}' crest {o.crest_elev_ft:.1f} ft, {f'flow at the top of the dam {o.flow_at_top_cfs:,.0f} cfs' if o.flow_at_top_cfs else f'length {o.length_ft:.0f} ft'} is {o.source}. "
                    "Verify against record drawings.",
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

    _way_out_check(run, rep)

    # downstream review
    near = run.cache.get("nearby_dams") or _load_json(p.path("inputs/nearby_dams.json"))
    if near is not None:
        names = [f"{x.get('name')} ({x.get('nidId')})" for x in near if x.get("nidId") != d.nid_id]
        rec.put("downstream.nearby_nid_dams", names, method="NID radius query")
    from . import cascade as C

    reviewed = list(p.downstream_dams_reviewed or [])
    listed = {x.casefold() for x in reviewed}
    ev = run.evidence()
    below = [r for r in C.rows(p, ev) if r["position"] == "downstream" and (r.get("name") or r["key"]).casefold() not in listed]
    if not ev.get("watershed.cascade_downstream"):  # what the stream map alone has, where the inventory did not answer
        below += [{**x, "key": x["name"], "position": "downstream"} for x in ev.first("watershed.downstream_dams") or [] if x.get("name") and x["name"].casefold() not in listed]
    lost = gaps.why(ev, "watershed.downstream_dams") or gaps.why(ev, "watershed.cascade_downstream")
    rep.add("intake.downstream_dams", "intake", Status.SIGNOFF,
            "Confirm which other dams stand on the stream below, within the study reach: "
            + ("; ".join(reviewed + [f"{C.title(r)}, {C.where(r)}" for r in below]) or ("not known" if lost else "none known"))
            + (". Their look-up failed, so there can be more than OpenEAP knows" if lost else "")
            + ". Look at a map: a dam near by is not always on this stream, and small ones may be in no inventory.",
            value=";".join(reviewed + [r["key"] for r in below] + (["look-up failed"] if lost else [])))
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
                + ", ".join(f"{n} {k if n == 1 or k.endswith('s') else k[:-1] + 'ies' if k.endswith('y') else k + 's'}" for k, n in sorted(kinds.items(), key=lambda kv: -kv[1]))
                + (f" (about {people:,} people in the buildings)" if people else "")
                + ". Review them on a map and add what public data misses (campgrounds in use, new homes, recreation "
                "areas, businesses with many people). The corridor is a screening one, wider than the breach flood; "
                "the HEC-RAS inundation boundary decides which of these flood.",
                "Census TIGER/Line; FEMA USA Structures; USGS National Structures Dataset; FHWA NBI",
                value={"number of locations": len(p.downstream), "list of locations": mark([[s.name, s.kind, s.river_mile, s.count, s.population] for s in p.downstream])})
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


def _without_table(run: Run, rep: GateReport, req) -> bool:
    """What the hydrology gate says where there is no NOAA Atlas 14 table. True where the design storm can't be made without one."""
    d, h = run.project.dam, run.project.hydrology
    why, there = run.cache.get("no_ddf") or "there is none", atlas14.missing(d.state)
    kind, storm = SCS_TYPES.get(h.storm_method), f"{req.value:g}-year storm"
    depth = f"enter the rain that the {storm} brings in 24 hours (hydrology.storm_depth_in)" if req.kind == "ari" and not h.storm_depth_in else ""
    if kind is None or depth:
        if there:
            pick = f"choose the NRCS storm type of the place (hydrology.storm_method: {storm_without_atlas14(d.latitude, d.longitude)})" if kind is None else ""
        else:
            pick = "choose an NRCS storm type (hydrology.storm_method), which needs no table" if kind is None else ""
        ways = " and ".join(x for x in (pick, depth) if x)
        rep.add("hydrology.atlas14", "hydrology", Status.FAIL, f"No table of rain depths for the design storm: {why}. "
                + (f"{ways[0].upper()}{ways[1:]}. {atlas14.ELSEWHERE[there]}." if there else f"Or {ways}."), atlas14.PAGE)
        return True
    if req.kind == "ari":
        rep.add("hydrology.storm_depth", "hydrology", Status.SIGNOFF, f"Confirm the rain of the {storm}, {h.storm_depth_in:g} in within 24 hours, from: "
                f"{run.project.input_sources.get('hydrology.storm_depth_in') or 'no source given'}. OpenEAP can't check it: {why}.", value=h.storm_depth_in)
    return False


def _pmp(run: Run, rep: GateReport, h, ddf):
    """The PMP that the design flood comes from, and what the gate says of it: the hydrology inputs with HMR-51's where nobody entered one, or None where there is none and no study gives the flood's peak."""
    d, rec = run.project.dam, run.record
    maps, outside = None, ""
    try:
        maps = pmp_maps.hmr51_24hr(d.latitude, d.longitude, d.drainage_area_sqmi)
    except pmp_maps.OutsideHMR51 as e:
        outside = str(e)
    if h.pmp_24hr_in is None and maps is None:
        if h.sdf_peak_cfs and ddf is not None:
            rep.add("hydrology.pmp", "hydrology", Status.INFO, f"OpenEAP cannot read the PMP here: {outside}. It does not need it, because a study gives the peak of the design flood. The {max(ddf.aris):,}-year storm of "
                    "NOAA Atlas 14 only gives this flood its shape.", pmp_maps.REPORT)
            return h
        rep.add("hydrology.pmp", "hydrology", Status.FAIL, f"The design flood comes from the PMP, and OpenEAP cannot read it here: {outside}. Enter the PMP of 24 hours and its source"
                + (". The study's peak is not enough, because there is no table of rain depths here that could give the flood its shape." if h.sdf_peak_cfs else
                   ", or the peak of the design flood from a study of this dam (hydrology.sdf_peak_cfs)."))
        return None
    if h.pmp_24hr_in is None:
        h = h.model_copy(update={"pmp_24hr_in": maps.depth_in, "pmp_source": maps.source})
        rec.put("pmp.hmr51_by_area_in", {f"{a:g}": v for a, v in maps.by_area_in.items()}, "in", "HMR-51 24-hr maps read at the dam", reference=pmp_maps.URL)
        for i, c in enumerate(maps.caveats()):
            rep.add(f"hydrology.pmp_caveat_{i + 1}", "hydrology", Status.WARN, c, pmp_maps.REPORT)
    elif maps is not None and abs(h.pmp_24hr_in - maps.depth_in) > 0.1 * maps.depth_in:
        rep.add("hydrology.pmp_vs_hmr51", "hydrology", Status.WARN,
                f"The PMP entered ({h.pmp_24hr_in:g} in) differs by more than 10% from HMR-51 at the dam ({maps.depth_in:g} in: {maps.source}). Fine if a state or site-specific study governs; say so in the source.",
                pmp_maps.REPORT, value=h.pmp_24hr_in)
    rec.put("pmp.p24_in", h.pmp_24hr_in, "in", h.pmp_source or "user-supplied")
    if ddf is not None:
        # the table has the rain at a point. An average over a large watershed is smaller, so the smallest area on the maps stands for the point
        large, p1000 = d.drainage_area_sqmi > pmp_maps.AREAS[0], ddf.depth(max(ddf.aris), 24.0)
        small = h.pmp_24hr_in * maps.by_area_in[pmp_maps.AREAS[0]] / maps.depth_in if large and maps is not None else h.pmp_24hr_in
        over = f" over {pmp_maps.AREAS[0]:g} sq mi" if large and maps is not None else f" over {d.drainage_area_sqmi:,.0f} sq mi" if large else ""
        ratio = small / p1000
        rec.put("pmp.ratio_to_1000yr", round(ratio, 2), "", "PMP / Atlas 14 1000-yr 24-hr")
        if ratio <= 1.0:
            rep.add("hydrology.pmp_vs_atlas14", "hydrology", Status.WARN if large and maps is None else Status.FAIL, f"PMP{over} ({small:.1f} in) does not exceed the 1000-yr 24-hr depth ({p1000:.1f} in)."
                    + (" That can be right for the average over a large watershed, because the other depth is the rain at one place. Look at the PMP over 10 sq mi in the same study: that one has to be the larger." if large and maps is None else ""),
                    value=round(ratio, 2))
        else:
            range_check(rep, "hydrology.pmp_vs_atlas14", ratio, {"warn_below": 1.5, "warn_above": 5.0}, f"PMP{over} / 1000-yr 24-hr rainfall", "", "typical CONUS range, HMR-51 vs NOAA Atlas 14")
    else:
        there = atlas14.missing(d.state)
        rep.add("hydrology.pmp_vs_atlas14", "hydrology", Status.WARN, f"The PMP ({h.pmp_24hr_in:g} in) could not be held against the rain of the 1,000-year storm: "
                f"{run.cache.get('no_ddf') or 'there is no table of it'}." + (f" {atlas14.ELSEWHERE[there]}." if there else ""), atlas14.PAGE, value=h.pmp_24hr_in)
    if not h.pmp_source:
        rep.add("hydrology.pmp_source", "hydrology", Status.WARN, "PMP depth has no source. Cite HMR-51/52 or the state PMP study.", value=h.pmp_24hr_in)
    else:
        rep.add("hydrology.pmp_source", "hydrology", Status.SIGNOFF, f"Confirm PMP depth {h.pmp_24hr_in} in from: {h.pmp_source}", value=h.pmp_24hr_in)
    return h


def _whose_peak(run: Run, rep: GateReport, req, info: dict, h, rr) -> None:
    """The peak of the design flood: a study's, or the computed one where one storm over the whole watershed is too simple. rr: the flood that the plan goes by, HEC-HMS's once it has run."""
    from .eap.words import input_source

    d, own = run.project.dam, info["own_peak_cfs"]
    if h.sdf_peak_cfs:
        said, times = run.project.input_sources.get("hydrology.sdf_peak_cfs"), max(h.sdf_peak_cfs / own, own / h.sdf_peak_cfs)
        if info["stands_in"]:
            beside = f"The flood's shape comes from another storm here ({info['storm']})"
        else:
            beside = (f"OpenEAP's own calculation gives {own:,.0f} cfs" + (f", {times:.1f} times as {'little' if h.sdf_peak_cfs > own else 'much'}. Look again whether the study's number is the peak of this flood, and in "
                      "cubic feet per second" if times > 5 else "") + ". The flood keeps the shape of that calculation")
        rep.add("hydrology.sdf_peak", "hydrology", Status.SIGNOFF,
                f"Confirm {h.sdf_peak_cfs:,.0f} cfs as the peak of the design flood into the reservoir, from: {input_source(said) if said else 'no source given'}. It has to be the peak of {req.peak_of}. "
                f"{beside}, and all of its flows are brought to the study's peak.", value={"cfs": h.sdf_peak_cfs, "for": req.label})
    elif d.drainage_area_sqmi > ONE_STORM_SQMI:
        hours, lasts = info["lag_hr"] / 0.6, len(info["storm_increments_in"]) * h.timestep_min / 60.0
        rep.add("hydrology.large_watershed", "hydrology", Status.SIGNOFF,
                f"Confirm {rr.peak_inflow:,.0f} cfs as the peak of the design flood into the reservoir, or enter the peak that a study gives (hydrology.sdf_peak_cfs). The watershed has {d.drainage_area_sqmi:,.0f} sq mi. Its flood is "
                f"computed as one storm that falls evenly over all of it, and the NRCS suggests no more than {ONE_STORM_SQMI:g} sq mi for that. On larger rivers the peak can be far off, and it is often too high where "
                "lakes, other dams or flat land hold the water back."
                + (f" This watershed also takes about {hours:.0f} hours to answer in full (its time of concentration), longer than the {lasts:.0f} hours of the storm, so several days of rain can bring a larger flood." if hours > lasts else "")
                + " Look for the dam's spillway or design flood study, ask the state's dam safety office, or compare with the county's flood insurance study (msc.fema.gov) and with USGS StreamStats.",
                "NRCS NEH 630 Ch. 16; https://streamstats.usgs.gov/ss/", value={"sq mi": d.drainage_area_sqmi, "peak (cfs)": round(rr.peak_inflow)})


def _flow_length(run: Run, rep: GateReport, h, info: dict, ddf, req, peak: float) -> None:
    """The lag time follows from how far the water runs. A length that goes with no watershed of this size is a slip, or the map's stream has led out of the watershed. peak: of the project's own flood, in cfs."""
    if not str(info.get("lag_method", "")).startswith("NRCS lag equation"):
        return
    d = run.project.dam
    ft, sqmi, ref = float(h.hydraulic_length_ft), d.drainage_area_sqmi, "NRCS NEH 630 Ch. 15, eq. 15-5"
    by_the_map = "NLDI upstream mainstem" in str(run.project.input_sources.get("hydrology.hydraulic_length_ft") or "")
    neh = sources.neh_flow_length_ft(sqmi)
    if flow_length.usual(ft, sqmi):
        rep.add("hydrology.flow_length", "hydrology", Status.PASS, f"The longest way of water in the watershed, {ft:,.0f} ft, goes with its {record_area.area(sqmi)}, for which {neh:,.0f} ft are usual.", ref, value=round(ft))
        return
    q, its = design_inflow(d, h.model_copy(update={"hydraulic_length_ft": neh}), ddf, req)
    other = float(q.max())
    rep.add("hydrology.flow_length", "hydrology", Status.SIGNOFF if not 1 / 3 <= ft / neh <= 3 else Status.WARN,
            f"The longest way of water in the watershed is {f'{ft:,.0f}' if ft >= 100 else f'{ft:g}'} ft in this project, and {neh:,.0f} ft are usual for {record_area.area(sqmi)}. The lag time follows from it: {info['lag_hr']:.3g} hours, and {its['lag_hr']:.3g} with the usual length."
            + (f" The design flood would then bring at most {other:,.0f} cfs into the reservoir instead of {peak:,.0f}." if abs(other / max(peak, 1e-9) - 1.0) > 0.02 else "")
            + (f" The number looks like miles: {ft:g} miles are {ft * 5280:,.0f} ft." if flow_length.usual(ft * 5280, sqmi) else "")
            + (" It is the main stem of the national stream map, which is not always the longest way. Look the dam up again: OpenEAP follows the water over the lidar's ground then. Or measure" if by_the_map else " Measure")
            + " the longest way from the divide down to the dam on a map, and correct the project's number (hydrology.hydraulic_length_ft) or approve it.", ref, value={"ft": round(ft), "usual": round(neh, -1)})


def _is_the_studys(run: Run, rep: GateReport, rr, ratio: float) -> None:
    """Whether the flood that the plan goes by has the study's peak. A ratio set by hand, or another method in HEC-HMS, takes it away from it."""
    h, models = run.project.hydrology, run.project.models.hms
    if not h.sdf_peak_cfs or abs(rr.peak_inflow / h.sdf_peak_cfs - 1.0) <= 0.03:
        return
    other = any(models.get(k, "scs") != "scs" for k in ("loss_method", "transform_method"))
    rep.add("hydrology.sdf_peak_reached", "hydrology", Status.WARN,
            f"The design flood that the plan goes by has a peak of {rr.peak_inflow:,.0f} cfs, and the study's is {h.sdf_peak_cfs:,.0f} cfs. "
            + ("Somebody has set the ratio applied to the flood by hand." if h.flow_ratio else "HEC-HMS works out the losses or the runoff in another way than the calculation that the ratio comes from." if other else
               "HEC-HMS gives another peak than the calculation that the ratio comes from.")
            + f" With a ratio of {ratio * h.sdf_peak_cfs / rr.peak_inflow:.3g} (hydrology.flow_ratio) it has the study's peak.", value=round(rr.peak_inflow))


def stage_hydrology(run: Run) -> GateReport:
    d, h = run.project.dam, run.project.hydrology
    rep = GateReport("hydrology")
    rec, lim = run.record, run.limits["hydrology"]

    req = sdf_requirement(d.hazard_class, h.hazard_profile, d)
    rec.put("sdf.requirement", req.label, method=f"profile '{req.profile}'" + (f", {req.size_reason}" if req.size else ""),
            reference=req.reference)
    size = f" ({req.size_reason})" if req.size else ""
    rep.add("hydrology.sdf_requirement", "hydrology", Status.SIGNOFF if req.verify else Status.PASS,
            f"Spillway design flood for a {req.hazard_class} hazard dam{size}: {req.label}"
            + (" (the percentage is applied to the flow, not the rainfall)" if req.flow_ratio != 1.0 else "") + ". "
            + (f"The rule, {req.profile} on OpenEAP's list, is a default. Confirm it against the regulation that governs this dam." if req.verify else ""),
            req.reference, req.label)

    ddf = run.ddf()
    if ddf is None:
        if _without_table(run, rep, req):
            run.reports["hydrology"] = rep
            return rep
    else:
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
        if off := ddf.elsewhere(d.latitude, d.longitude, d.drainage_area_sqmi):
            rep.add("hydrology.atlas14_place", "hydrology", Status.WARN,
                    f"The table of rain depths in the project is for a point {off:,.0f} miles from the dam, at {ddf.place[0]:g}, {ddf.place[1]:g}. The design storm and the floods of the side streams are made with it. "
                    f"Save the table for {d.latitude:g}, {d.longitude:g}, or take hydrology.atlas14_csv out of the project and OpenEAP gets it.", atlas14.PAGE, round(off, 1), f"within {atlas14.FAR_MI:g} miles")

    range_check(rep, "hydrology.curve_number", h.curve_number, lim["curve_number"], "Curve number", "", "NRCS NEH 630 Ch. 9")

    if req.kind == "pmf_fraction":
        h = _pmp(run, rep, h, ddf)
        if h is None:
            run.reports["hydrology"] = rep
            return rep

    try:
        q_in, info = design_inflow(d, h, ddf, req)
    except ValueError as e:
        rep.add("hydrology.inflow", "hydrology", Status.FAIL, str(e))
        run.reports["hydrology"] = rep
        return rep
    dt = h.timestep_min / 60.0
    run.cache["sdf_storm_increments"] = info["storm_increments_in"]
    run.cache["flow_ratio"] = info["flow_ratio"]
    if "study_ratio" in info:
        rec.put("sdf.study_ratio", info["study_ratio"], "", "study's peak / peak of OpenEAP's own flood before any ratio")
    err_uh = abs(info["uh_raw_volume_in"] - 1.0) * 100
    rep.add("hydrology.uh_volume", "hydrology", Status.PASS if err_uh <= lim["uh_volume_tolerance_pct"] else Status.WARN,
            f"Discretized SCS unit hydrograph holds {info['uh_raw_volume_in']:.3f} in before normalization ({err_uh:.1f}% error).",
            "NRCS NEH 630 Ch. 16", round(err_uh, 3), f"<= {lim['uh_volume_tolerance_pct']}%")
    if info["excess_in"] > info["rain_in"] + 1e-9:  # before the ratio: 150% of a flood can be more water than its rain
        rep.add("hydrology.runoff_le_rain", "hydrology", Status.FAIL, "Runoff exceeds rainfall.")
    else:
        rep.add("hydrology.runoff_le_rain", "hydrology", Status.PASS,
                f"Runoff {info['excess_in']:.2f} in <= rainfall {info['rain_in']:.2f} in" + (f", before the ratio of {info['flow_ratio']:.3g}." if info["flow_ratio"] != 1.0 else "."), value=round(info["excess_in"], 3))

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
        rep.add("hydrology.attenuation", "hydrology", Status.FAIL, "OpenEAP's own calculation of the design flood lets more water out of the reservoir at the peak than comes in, so it is wrong. Check the storage and spillway tables.")
    else:
        rep.add("hydrology.attenuation", "hydrology", Status.PASS,
                f"OpenEAP's own calculation of the design flood: at most {rr.peak_inflow:,.0f} cfs come into the reservoir and at most {rr.peak_outflow:,.0f} cfs leave it, so the reservoir takes the top off the flood, "
                "as it should.")
    if info.get("lag_method", "").startswith("NRCS lag equation") and d.drainage_area_sqmi > LAG_EQ_MAX_SQMI:
        rep.add("hydrology.lag_range", "hydrology", Status.WARN,
                f"The lag ({info['lag_hr']:.2f} hr) comes from the NRCS lag equation, developed on watersheds up to 9.2 sq "
                f"mi (a reasonable upper limit may be about {LAG_EQ_MAX_SQMI:g} sq mi); this basin is "
                f"{d.drainage_area_sqmi:g} sq mi. Check it with the velocity method (TR-55 travel time) or a calibrated "
                "HEC-HMS model.", "NRCS NEH 630 Ch. 15", value=d.drainage_area_sqmi)
    if info.get("lag_method", "").startswith("NRCS lag equation") and (used := lag_cn(h.curve_number)) != h.curve_number:
        rep.add("hydrology.lag_curve_number", "hydrology", Status.INFO,
                f"The watershed's curve number, {h.curve_number:g}, lies outside the range of {LAG_CN[0]:g} to {LAG_CN[1]:g} that the NRCS lag equation holds for. So OpenEAP works out the lag time with {used:g}, {info['lag_hr']:.2f} hours, "
                f"and the runoff with {h.curve_number:g}.", "NRCS NEH 630 Ch. 15, p. 15-6", value=used)
    _flow_length(run, rep, h, info, ddf, req, float(q_in.max()))
    _side_streams(run, rep, info, dt, req)
    rr = _hms_results(run, rep, rr)
    _whose_peak(run, rep, req, info, h, rr)
    _is_the_studys(run, rep, rr, info["flow_ratio"])
    ways = low_places.reached(run.evidence(), d, run.project.datum_offset_ft, rr.peak_elev)
    if ways:
        rep.add("hydrology.other_ways_out", "hydrology", Status.SIGNOFF, low_places.says(ways, d, rr.peak_elev, run.evidence().first(same_reservoir.FACT)), "USGS 3DEP lidar", low_places.key(ways))
    over = rr.peak_elev - d.crest
    rec.put("sdf.overtopping_depth_ft", round(max(over, 0.0), 2), "ft")
    rec.put("sdf.freeboard_ft", round(max(-over, 0.0), 2), "ft")
    if over > 0:
        rep.add("hydrology.overtopping", "hydrology", Status.WARN,
                f"The SDF, {req.label}, overtops the dam by {over:.2f} ft. Spillway capacity is inadequate for the SDF; "
                "the hydrologic breach is modeled as overtopping.", value=round(over, 2))
    else:
        rep.add("hydrology.overtopping", "hydrology", Status.PASS,
                f"The SDF passes with {-over:.2f} ft of freeboard; the hydrologic breach is modeled as {'a structural failure' if d.dam_type in br.RIGID else 'piping'} at peak pool.",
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
    with area), read at the confluence, or the dam's own where those maps do not reach. A frequency-based storm
    keeps the Atlas 14 point depth (no areal reduction: conservative up to the 100 sq mi limit)."""
    from .side_inflows import coincident_inflows, rain_in_words

    rec, ev, d = run.record, run.evidence(), run.project.dam
    facts = ev.get("downstream.side_streams") if ev is not None else []
    if not facts and gaps.why(ev, "downstream.side_streams"):
        rep.add("hydrology.side_streams", "hydrology", Status.WARN,
                "The side streams below the dam are not known, because their look-up failed. The storm floods lack their water, so they come out too low from the place on where the first one joins. "
                "Look the dam up again before you run HEC-HMS and HEC-RAS.", value="look-up failed")
        return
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
    ratio = float(info["side_ratio"])
    pmf = req.kind == "pmf_fraction" and not info["stands_in"]
    own = run.project.models.number  # curve numbers and lags the engineer changed on the HEC-HMS list
    streams = [{**t, "curve_number": own("hms", f"side_{t['comid']}_cn", t.get("curve_number")),
                "suggested_cn": t.get("curve_number"),
                "lag_hr": own("hms", f"side_{t['comid']}_lag_hr", t.get("lag_hr"))} for t in streams]
    rows, hydro, skipped = coincident_inflows(streams, d, info["storm_increments_in"], info["storm"], info["rain_in"],
                                              ratio, pmf, dt)
    run.cache["side_streams"] = {"rows": rows, "hydrographs": hydro, "dt_hr": dt}
    path = run.outdir / "side_stream_inflows.csv"
    if hydro:
        _write_side_streams(path, hydro, dt)
    else:
        take_away(path)
    rec.put("side_streams", rows, "", "NHDPlus side streams; coincident design storm, SCS CN, SCS lag and unit hydrograph",
            "NRCS NEH 630 Ch. 10, 15, 16")
    if hydro:
        big = max((r for r in rows if r.get("peak_cfs")), key=lambda r: r["peak_cfs"])
        rr = run.cache.get("sdf_routing")
        q_dam = float(rr.peak_outflow) if rr is not None else None
        over = [r for r in rows if q_dam and (r.get("peak_cfs") or 0) > q_dam]
        bigger, scaled = "", f"scaled {'by the design flood rule' if run.project.hydrology.sdf_peak_cfs else 'like the dam' + chr(39) + 's flood'} (x{ratio:g})"
        if info["stands_in"]:
            scaled = "unscaled. This storm stands in for the PMP, which nobody knows here and which would bring more"
        if over:
            bigger = (f" {len(over)} of them peak{'s' if len(over) == 1 else ''} higher than the dam's design-flood outflow ({q_dam:,.0f} cfs): "
                      + ", ".join(f"{r['name']} at RM {r['river_mile']:g} ({r['peak_cfs'] / q_dam:.1f} times)" for r in over)
                      + ". Below those confluences the side stream's flood, not the dam's, sets the water level.")
        one = len(hydro) == 1
        rep.add("hydrology.side_streams", "hydrology", Status.SIGNOFF,
                f"{'1 side stream below the dam gets' if one else f'{len(hydro)} side streams below the dam get'} the design storm ({info['storm']}) at the same time as the "
                f"dam's watershed: {rain_in_words(rows, pmf)}, {scaled}. Largest: {big['name']} at RM "
                f"{big['river_mile']:g}, {big['drainage_area_sqmi']:g} sq mi, {big.get('storm_in', 0):g} in, peak "
                f"{big['peak_cfs']:,} cfs.{bigger} {'It goes' if one else 'They go'} into the HEC-RAS model where {'it' if one else 'each stream'} "
                f"meets the valley (hec/ras_side_streams.md); {'its peak comes at another time, so it is' if one else 'their peaks come at different times, so they are'} not "
                "added here. The design flood runs twice with the same side-stream inflows, with and without the breach: "
                "the difference in depth and arrival time is what the breach adds (incremental hazard), and that is what "
                "the inundation maps must show.",
                "FEMA P-946 (2013); NRCS NEH 630",
                value={"number of streams": len(hydro), "largest": big["name"], "its peak (cfs)": big["peak_cfs"], "sum of the peaks (cfs)": sum(r["peak_cfs"] for r in rows if r.get("peak_cfs"))})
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
            who = "a stream that has no name on the map" if r["name"] == "Unnamed tributary" else large_river.the(r["name"])
            rep.add(f"hydrology.receiving_river.{r['comid']}", "hydrology", Status.WARN,
                    f"The dam's stream joins {who} ({r['drainage_area_sqmi']:,.{0 if r['drainage_area_sqmi'] >= 100 else 1}f} sq mi, larger than the stream it receives) at RM {r['river_mile']:g}. {flow}{mf}",
                    "FEMA P-946", value=r["drainage_area_sqmi"])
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
    kind, mode = ("structural", "overtopping") if d.dam_type in br.RIGID else ("piping", "piping")  # the opening of a wall that gives way grows from the top down, as HEC-RAS lets it only when overtopped
    calm = sunny_day.start(d, run.project.breach)
    above = dams_above.first(run, calm)  # dams above that fail first and fill this reservoir
    scen = [{
        "id": "sunny_day",
        "label": above.label(kind) if above else f"Sunny-day (fair weather) {kind} failure {sunny_day.words(d, run.project.breach)}",
        "mode": "overtopping" if above and above.over else mode,
        "failure_elev": above.level_ft if above else calm,
        "calm_elev": calm,
        "after": above,
        "inflow_cfs": 0.0,
    }]
    if rr is not None:
        overtop = rr.peak_elev > d.crest
        scen.append({
            "id": "sdf",
            "label": ("Hydrologic overtopping failure during the SDF" if overtop else f"Hydrologic {kind} failure at SDF peak pool"),
            "mode": "overtopping" if overtop else mode,
            "failure_elev": rr.peak_elev,
            "inflow_cfs": rr.peak_inflow,
        })
    for sc in scen:  # how the dam fails can be changed on the HEC-RAS variable list
        sc["suggested_mode"] = sc["mode"]
        mine = str(run.project.models.ras.get(f"{sc['id']}_mode")).strip().lower()
        sc["mode"] = mine if mine in ("piping", "overtopping") else sc["mode"]
    return scen


DROWNED = 0.6  # with the water below the dam this high against the pool, a smaller peak in HEC-RAS than from a free fall is no sign of a mistake


def _drowned(run: Run, sid: str, level_ft: Optional[float]) -> float:
    """The highest water right below the dam as a share of the depth of the pool over the bottom of the breach, at the moment the dam fails. 0 where that isn't known, or the results stand on another datum."""
    pool, head = run.record.get(f"breach.{sid}.failure_pool_elev_ft"), run.record.get(f"breach.{sid}.hw_ft")
    if level_ft is None or pool is None or not head or head <= 0:
        return 0.0
    share = (float(level_ft) - (pool - head)) / head
    return share if 0.0 <= share <= 1.2 else 0.0


def _own_breach(run: Run, sid: str, est, hb: float):
    """The breach with the engineer's width, slope or time from the HEC-RAS variable list, or None when none was changed."""
    own = {k: run.project.models.number("ras", f"{sid}_{k}") for k in ("bottom_width_ft", "side_slope", "formation_hr")}
    if all(v is None for v in own.values()):
        return None
    z = float(est.z if own["side_slope"] is None else own["side_slope"])
    w = float(est.bottom_width_ft if own["bottom_width_ft"] is None else own["bottom_width_ft"])
    tf = float(est.tf_hr if own["formation_hr"] is None else own["formation_hr"])
    return br.BreachEstimate(est.method, w + z * hb, z, tf, "changed by the engineer on the HEC-RAS variable list; suggested by " + est.reference, _hb=hb)


def _how_much_goes(run: Run, sc: dict, kind: str, hb: float, bottom: float, res, step: dict) -> str:
    """For the sign-off of a rigid dam's breach: the suggestion is the wide, fast end of FERC's ranges, and what less would give."""
    d = run.project.dam
    e = br.rigid(kind, hb, d.crest_length_ft)
    others = [(said, br.simulate_breach(o, res, sc["failure_elev"], bottom, d.crest, sc["inflow_cfs"], **step).peak_cfs) for said, o in br.milder(kind, e)]
    run.record.put(f"breach.{sc['id']}.milder", [{"breach": said, "peak_cfs": round(q)} for said, q in others], "", "OpenEAP's quick calculation", br.AGENCY_REF)
    if not others:
        return " An arch leans on both sides of the valley, so when it fails it goes as a whole and at once."
    (less, q1), (slower, q2) = others
    return (f" No formula tells how much of such a dam goes. OpenEAP suggests the wide and fast end of FERC's ranges: {e.notes}. {less[0].upper()}{less[1:]} would give {q1:,.0f} cfs, and {slower} {q2:,.0f} cfs. "
            "If you know which part can go, or if a part of the dam is an earth bank, enter the width on the HEC-RAS list.")


def _shape_checks(rep: GateReport, cid: str, est, hb: float, L: dict, label: str, length: float = 0.0) -> None:
    """The width, side slope and time of one breach against FERC's ranges. length: of the dam, which the width of a rigid dam's breach is measured by."""
    of, base, limits = ("length", length, L["width_over_length"]) if "width_over_length" in L else ("height", hb, L["width_over_height"])
    c = range_check(rep, f"{cid}.width", est.bavg_ft / base, limits, f"{label}: average breach width / dam {of}", "", L["source"])
    lo, hi = limits.get("guide_below"), limits.get("guide_above")
    edge = lo if lo is not None and est.bavg_ft < lo * base else hi if hi is not None and est.bavg_ft > hi * base else None
    if edge is not None and c.status == Status.WARN:
        c.message += f" on the HEC-RAS list. {edge:g} times the {of} would be {edge * base:.0f} ft on average; this is {est.bavg_ft:.0f} ft."
    range_check(rep, f"{cid}.z", est.z, L["side_slope_z"], f"{label}: breach side slope (H:1V)", "", L["source"])


def stage_breach(run: Run) -> GateReport:
    d = run.project.dam
    rep = GateReport("breach")
    rec = run.record
    rigid = br.RIGID.get(d.dam_type)
    key = f"breach_{rigid}" if rigid else "breach_earthen_engineered" if d.construction == "engineered" else "breach_earthen_non_engineered"
    L, spread, pk = run.limits[key], run.limits["breach_method_spread"], run.limits["peak_flow"]
    res = run.reservoir()
    _cascade_breach(run, rep)
    if d.dam_type == "other":
        rep.add("breach.dam_type", "breach", Status.FAIL, "OpenEAP does not know how a dam of an unusual kind fails. Under Dam type in the guided setup choose the kind that comes closest: "
                "earthen, rockfill, concrete gravity, concrete arch, masonry, buttress or timber crib. The width and the time of the breach can then be changed on the HEC-RAS list.")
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
        ens = br.ensemble(x) if not rigid else {"objects": [br.rigid(rigid, hb, d.crest_length_ft)], "peak_regressions": {}}
        rec.put(f"breach.{sid}.label", sc["label"])
        rec.put(f"breach.{sid}.mode", sc["mode"])
        rec.put(f"breach.{sid}.suggested_mode", sc["suggested_mode"])
        rec.put(f"breach.{sid}.hw_ft", round(hw, 2), "ft", "failure pool - bottom of the breach")
        rec.put(f"breach.{sid}.vw_acft", round(vw), "ac-ft", run.reservoir().fit_note)
        rec.put(f"breach.{sid}.failure_pool_elev_ft", round(sc["failure_elev"], 2), "ft")
        if sc.get("after"):  # see sunny_day.calm
            rec.put(f"breach.{sid}.calm_pool_elev_ft", round(sc["calm_elev"], 2), "ft", "pool before a dam above fails")
            rec.put(f"breach.{sid}.calm_acft", round(res.elev_storage(sc["calm_elev"])), "ac-ft", "storage at that pool")

        if hw <= 0:
            rep.add(f"breach.{sid}.head", "breach", Status.FAIL, f"{sc['label']}: no head on the breach (hw = {hw:.2f} ft).")
            continue
        if hw > hb + 15:
            rep.add(f"breach.{sid}.head", "breach", Status.WARN,
                    f"{sc['label']}: pool is {hw - hb:.1f} ft above the crest at failure; check routing and dam crest elevation.", value=round(hw, 2))

        sims = {}
        selected = br.AGENCY if rigid else run.project.breach.selected_method or "froehlich_2008"
        step = {"dt_s": 3.0, "wall": True} if rigid else {}  # such a dam is gone within 6 minutes
        for e in ens["objects"]:
            m, by = e.method, f"{sc['label']}, {br.NAMES[e.method]}"
            n_before = len(rep.checks)
            rec.put(f"breach.{sid}.{m}", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.as_dict().items()},
                    method=m, reference=e.reference)
            if e.bavg_ft is not None:
                _shape_checks(rep, f"breach.{sid}.{m}", e, hb, L, by, d.crest_length_ft)
                if e.fitted:
                    rep.add(f"breach.{sid}.{m}.shape", "breach", Status.WARN, f"{by}: {e.fitted[0].lower()}{e.fitted[1:]}", e.reference, round(e.bavg_ft, 1))
                beyond = br.beyond_data(x, m)
                if beyond:
                    rep.add(f"breach.{sid}.{m}.data", "breach", Status.WARN, f"{by}: outside the failed dams this formula was made from. {beyond[0].upper()}{beyond[1:]}. Take its width and "
                            "time as a rough guess, and compare them with the other formulas and FERC's ranges.", br.FITTED_TO_REF, round(vw, 1))
            elif e.z is not None:
                range_check(rep, f"breach.{sid}.{m}.z", e.z, L["side_slope_z"], f"{by}: breach side slope (H:1V)", "", L["source"])
            if e.tf_hr is not None:
                range_check(rep, f"breach.{sid}.{m}.tf", e.tf_hr, L["failure_time_hr"], f"{by}: breach formation time", "hr", L["source"])
            if e.bavg_ft is not None and e.tf_hr is not None:
                init = d.crest if sc["mode"] == "overtopping" else bottom + 0.5 * hw
                h = br.simulate_breach(e, res, sc["failure_elev"], bottom, init, sc["inflow_cfs"], **step)
                sims[m] = h
                rec.put(f"breach.{sid}.{m}.sim_peak_cfs", round(h.peak_cfs), "cfs", "DAMBRK breach weir + level pool", "Fread (1988)")
                rec.put(f"breach.{sid}.{m}.sim_time_to_peak_hr", round(h.time_to_peak_hr, 2), "hr")
            if m != selected:  # alternatives are context for the PE, not gate items
                for c in rep.checks[n_before:]:
                    if c.status != Status.PASS:
                        c.status = Status.INFO
                        c.message += " (alternative method, not selected)"

        if not rigid:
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
            hsel = br.simulate_breach(est, res, sc["failure_elev"], bottom, init, sc["inflow_cfs"], **step)
            _shape_checks(rep, f"breach.{sid}.own", est, hb, L, f"{sc['label']}, your values", d.crest_length_ft)
            top = est.bavg_ft + est.z * hb
            if top > d.crest_length_ft + 0.5:
                rep.add(f"breach.{sid}.own.width_vs_crest", "breach", Status.FAIL,
                        f"{sc['label']}, your values: the breach is {top:.0f} ft wide at the top, and the dam is {d.crest_length_ft:.0f} ft long.")
            range_check(rep, f"breach.{sid}.own.tf", est.tf_hr, L["failure_time_hr"], "Your values: breach formation time", "hr", L["source"])
        if rigid:  # no formula from past failures fits such a dam
            pool = sc["failure_elev"]
            acres = float(res.elev_storage(pool) - res.elev_storage(max(pool - 1.0, bottom))) / min(1.0, hw)
            quick = br.smpdbk_peak_cfs(est.bavg_ft, est.tf_hr, hw, acres) + float(res.outflow(pool))
            rec.put(f"breach.{sid}.qp_smpdbk_cfs", round(quick), "cfs", "NWS simplified dam break equation", br.SMPDBK_REF)
            range_check(rep, f"breach.{sid}.peak_vs_smpdbk", hsel.peak_cfs / quick, pk["sim_vs_smpdbk"], f"{sc['label']}: simulated peak / the National Weather Service's simplified dam break equation", "",
                        br.SMPDBK_REF)
        else:
            range_check(rep, f"breach.{sid}.peak_vs_regression", hsel.peak_cfs / reg_median, pk["sim_vs_regression_median"],
                        f"{sc['label']}: simulated peak ({br.NAMES[selected]}) / regression median", "", pk["source"])
        rec.put(f"breach.{sid}.selected_method", selected)
        rec.put(f"breach.{sid}.selected_bavg_ft", round(est.bavg_ft, 1), "ft", selected, est.reference)
        rec.put(f"breach.{sid}.selected_bottom_width_ft", round(est.bottom_width_ft, 1), "ft", selected)
        rec.put(f"breach.{sid}.selected_z", est.z, "H:1V", selected)
        rec.put(f"breach.{sid}.selected_tf_hr", round(est.tf_hr, 2), "hr", selected, est.reference)
        rec.put(f"breach.{sid}.peak_outflow_cfs", round(hsel.peak_cfs), "cfs", f"{selected} geometry, DAMBRK weir", "Fread (1988)")
        rec.put(f"breach.{sid}.time_to_peak_hr", round(hsel.time_to_peak_hr, 2), "hr")
        rep.add(f"breach.{sid}.selection", "breach", Status.SIGNOFF,
                f"{sc['label']}: approve the breach {'that you entered' if own is not None else 'after ' + br.NAMES[selected]}. Average width {est.bavg_ft:.0f} ft, "
                f"bottom width {est.bottom_width_ft:.0f} ft, side slope {est.z}:1, formation time {est.tf_hr:.2f} hr, "
                f"screening peak outflow {hsel.peak_cfs:,.0f} cfs." + (_how_much_goes(run, sc, rigid, hb, bottom, res, step) if rigid else ""),
                est.reference, {**_breach_values(est, hsel, "your values" if own is not None else br.NAMES[selected]), "failure elevation (ft)": round(float(sc["failure_elev"]), 2)})
        if sid == "sunny_day":
            mine = lambda e: _own_breach(run, "sunny_day", e, hb)  # noqa: E731
            _sunny_day_level(run, rep, sc["calm_elev"], sunny_day.peak_cfs(d, run.project.breach, res, sc["calm_elev"], mine) if sc["after"] else hsel.peak_cfs, mine)
        results[sid] = {"scenario": sc, "ensemble": ens, "sims": sims, "selected": selected}
        _write_breach_hydrograph(run.outdir / f"breach_{sid}.csv", hsel)
    run.cache["breach"] = results
    run.reports["breach"] = rep
    return rep


def _sunny_day_level(run: Run, rep: GateReport, level: float, peak: float, own) -> None:
    """Whether the engineer has decided from which level the dam fails on a sunny day, where that changes the flood."""
    b, d = run.project.breach, run.project.dam
    v = sunny_day.look(d, b, run.reservoir(), own)
    said = b.piping_pool_elev_ft is not None or b.sunny_day_from is not None
    if v is None or not (said or v.matter):
        return
    cid = "breach.sunny_day.level"
    more = f"At {v.crest()} it holds {v.acft[1]:,.0f}. If the dam fails in the days after a storm, before that water has run off, about {sunny_day.about(v.cfs[1])} cfs come down the valley."
    if not said:
        rep.add(cid, "breach", Status.SIGNOFF, f"Approve that the sunny-day failure starts from the normal pool, with about {sunny_day.about(v.cfs[0])} cfs at the dam: from the spillway's crest it would be {sunny_day.about(v.cfs[1])}. "
                "Both are quick estimates, made the same way to compare the two levels. The flood of this plan is the one that HEC-RAS computes. "
                f"The normal pool ({v.pool:,.1f} ft) is FEMA's default, and the reservoir holds {v.acft[0]:,.0f} acre-feet there. {more} FEMA names that level too. The guided setup asks for which of the two this plan is made.",
                sunny_day.REF, {"normal pool elevation (ft)": round(v.pool, 1), "spillway elevation (ft)": round(v.spillway, 1), "flood from the pool (cfs)": round(v.cfs[0]),
                                "flood from the spillway (cfs)": round(v.cfs[1])})
        return
    at = sunny_day.words(d, b) + ("" if sunny_day.words(d, b).endswith("ft") else f" ({level:,.1f} ft)")
    other = f"where the reservoir holds {v.acft[0]:,.0f} acre-feet. {more}" if at.startswith("at normal") else f"with {peak:,.0f} cfs at the dam. From the normal pool ({v.pool:,.1f} ft) it would be about {sunny_day.about(v.cfs[0])}."
    rep.add(cid, "breach", Status.PASS, f"The sunny-day failure starts {at}, as you decided, {other}", sunny_day.REF, round(level, 1))


def _breach_values(e, h, after: str) -> dict:
    """Everything that the approval of a breach stands for. Its width and its time alone stay as they are where the pool, and with it the flood, becomes another one."""
    return {"breach after": after, "average width (ft)": round(float(e.bavg_ft), 1), "side slope": round(float(e.z), 2), "formation time (hr)": round(float(e.tf_hr), 3), "peak (cfs)": round(float(h.peak_cfs))}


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
                    f"them in guided setup, under Another dam on the stream (project.yaml: cascade_dams.{r['key']}, height_ft, max_storage_acft, crest_length_ft).")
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
                f"Approve the breach of {C.title(r)}, {C.where(r)}, after {br.NAMES.get(e.method, e.method)}: average width "
                f"{e.bavg_ft:.0f} ft, bottom width {e.bottom_width_ft:.0f} ft, side slope {e.z:g}:1, formation time {e.tf_hr:.2f} "
                f"hr, pool at the top of dam, screening peak outflow {h.peak_cfs:,.0f} cfs"
                + (f" ({e.notes})" if e.notes else "") + ". From NID numbers: replace them with its drawings where you have them.",
                e.reference, _breach_values(e, h, br.NAMES.get(e.method, e.method)))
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
    from .hec import brought_in, ras_model, ras_taken, road_report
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
    if (both := brought_in.beside(run)) is not None:
        rep.add("hydraulics.two_results", "hydraulics", Status.WARN, f"{both.says()} Say which floods count. {both.how()}. To stay with the folder, approve this and say why.",
                value={"folder": both.folder, "own": ras_model.version_of(run)})
    if rdir is None:
        plans = ", ".join(scenario(x)["label"] for x in rule.required)
        rep.add("hydraulics.results", "hydraulics", Status.FAIL,
                (stale or "HEC-RAS has not run yet.") + f" The EAP needs these runs: {plans}. Look over the HEC-RAS list and run it (HEC models "
                "page, or `openeap models`). To use a HEC-RAS model of your own instead, export its results (docs/ras_results_format.md) "
                "and set ras_results_dir.", value="stale" if stale else "not run")
        run.reports["hydraulics"] = rep
        return rep

    try:
        R = load_results(rdir)
    except Unreadable as e:
        rep.add("hydraulics.results", "hydraulics", Status.FAIL, f"The HEC-RAS results can't be read. {e}", value="unreadable")
        run.reports["hydraulics"] = rep
        return rep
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
    _cascade_results(run, rep, R)
    for sid, sev in need.items():
        if sid not in R.scenarios:
            rep.add(f"hydraulics.scenario.{sid}", "hydraulics", sev,
                    f"Results for '{sid}' ({scenario(sid)['label']}) are missing"
                    + (f": {rule.source} requires this limit." if sev == Status.FAIL else "."),
                    rule.source if sev == Status.FAIL else "FEMA P-946 (2013), Section 6.1")
    for sid, rows in R.scenarios.items():
        rows, flood = sorted(rows, key=lambda r: r["river_mile"]), scenario(sid)["label"]
        peaks = [r["peak_flow_cfs"] for r in rows]
        rec.put(f"ras.{sid}.peak_at_dam_cfs", round(peaks[0]), "cfs", "HEC-RAS")
        rec.put(f"ras.{sid}.reach_length_mi", round(rows[-1]["river_mile"] - rows[0]["river_mile"], 2), "mi", "HEC-RAS")
        rep.add(f"hydraulics.{sid}.arrival_order", "hydraulics", *_arrivals(flood, rows, own))
        wl = lim["hydraulics"]["peak_increase_downstream_warn_pct"]
        fell = [(r["dam"], r["river_mile"], r["peak_flow_cfs"]) for r in R.other_dams if r["scenario"] == sid and r["breach_hr"] is not None]
        inc, more, brings = _grows(rows, (rec.get("side_streams") or []) if own else [], "mean_flow_cfs" if sid == "sunny_day" else "peak_cfs", wl, fell)
        rep.add(f"hydraulics.{sid}.attenuation", "hydraulics", Status.PASS if more is None else Status.WARN,
                f"{flood}: the peak flow grows by {inc:.0f}% between river mile {more[0]:g} and {more[1]:g}. Confirm that a tributary, a lateral inflow or a cascade failure explains it" if more else
                f"{flood}: the peak flow grows by at most {inc:.1f}% from one place to the next one downstream" + (f". What comes in there explains it: {', '.join(brings)}" if brings else ""),
                value=round(inc, 2), expected=f"<= {wl}%")
        sc = run.record.get(f"breach.{sid}.peak_outflow_cfs")
        if sc and sid != "sdf_no_breach":
            share = _drowned(run, sid, rows[0]["peak_wse_ft"])
            limits = lim["peak_flow"]["ras_vs_screening"]
            c = range_check(rep, f"hydraulics.{sid}.peak_vs_screening", peaks[0] / sc, {**limits, "fail_below": None} if share >= DROWNED else limits,
                            f"{flood}: HEC-RAS peak at dam / OpenEAP screening peak", "", lim["peak_flow"]["source"])
            first = [r["name"] for r in dams_above.failing(run)] if sid == "sunny_day" and run.record.get("breach.sunny_day.calm_pool_elev_ft") is not None and meta.get("cascade_dams") else []
            if first and c.status == Status.WARN and peaks[0] > sc:
                c.message += f". HEC-RAS has the water of {in_a_row(first)} in it, which failed before. OpenEAP's own quick calculation has only what stood behind this dam at its failure"
            if share >= DROWNED and c.status == Status.WARN and peaks[0] < sc:
                c.message += (f". Right below the dam the water rises to {share:.0%} of the depth that the reservoir has over the bottom of the breach. That holds the flow back in HEC-RAS, while OpenEAP's own "
                              "calculation lets the water fall freely")
        if sid in R.hydrographs:
            t, q = R.hydrographs[sid]
            vol = float(np.trapezoid(q, t) * 3600 / 43560)
            avail = sunny_day.calm(run.record)[1] if sid == "sunny_day" else run.record.get(f"breach.{sid}.vw_acft")
            if avail:
                inflow_vol = float(((meta.get("summary") or {}).get(sid) or {}).get("inflow_acft") or 0.0)  # OpenEAP's own runs say it
                rr = run.cache.get("sdf_routing")
                if sid == "sdf" and rr is not None:
                    inflow_vol = float(np.trapezoid(rr.inflow, rr.t_hr) * 3600 / 43560)
                if meta.get("cascade_dams") and meta.get("run_by") != "OpenEAP":  # reservoirs upstream that fail into this one. OpenEAP's own runs count them in what flows in
                    from . import cascade as C

                    inflow_vol += sum(C.storage(r) for r in C.failing(p, run.evidence(), "upstream")
                                      if r["key"] in meta["cascade_dams"])
                ratio = vol / (avail + inflow_vol)
                rec.put(f"ras.{sid}.outflow_volume_acft", round(vol), "ac-ft", "integrated HEC-RAS breach hydrograph")
                rep.add(f"hydraulics.{sid}.volume", "hydraulics", Status.PASS if ratio <= 1.05 else Status.FAIL,
                        f"{flood}: breach outflow volume {vol:,.0f} ac-ft vs available {avail + inflow_vol:,.0f} ac-ft "
                        f"(storage plus inflow), ratio {ratio:.2f}.", value=round(ratio, 3), expected="<= 1.05")
        if need.get(sid) == Status.FAIL and sid not in R.inundation:
            rep.add(f"hydraulics.{sid}.inundation_map", "hydraulics", Status.FAIL,
                    f"No inundation limit for '{sid}' (expected inundation_{sid}.geojson exported from RAS Mapper: "
                    "the area where the maximum depth is over 0.1 ft).", rule.source)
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
    if rise := longer.rises(R.scenarios):
        how = "HEC-RAS: the highest water of the design flood when the dam fails, less that of the same flood when it holds"
        most = max(rise, key=lambda x: x[1])
        rec.put("ras.incremental_rise.most_ft", round(most[1], 2), "ft", how)
        rec.put("ras.incremental_rise.most_at_mi", round(most[0], 2), "mi", how)
        rec.put("ras.incremental_rise.at_the_end_ft", round(rise[-1][1], 2), "ft", how)
        for ft in (longer.OPEN_FT, longer.TIGHT_FT):
            if (mile := longer.under(rise, ft)) is not None:
                rec.put(f"ras.incremental_rise.{ft:g}_ft_or_less_from_mi", round(mile, 2), "mi", how)
    far = longer.of(run, R.scenarios, own)
    _places_covered(rep, p, R, _model_end(rep, R, far.limit.ft if far else thr, large_river.of(run), river_end.of(run), far))
    _goes_on(rep, R, far.limit.ft if far and far.limit.users else thr)
    off = _fema_validation(run, rep, R)
    level = model_level.of(run, R, off)
    rec.put("ras.model_level", level.name, method="hec/level.py: validated, on the user's own data, or screening")
    validated = _validated(rep, R, off, level)
    if own and not stale:
        from .expert import doctor

        doctor.gates(rep, run)  # after the others: what they already say is not said twice
    theirs = None if p.ras_results_dir else ras_model.last(run).get("by_hand")
    rep.add("hydraulics.model_review", "hydraulics", Status.SIGNOFF,
            f"Confirm the HEC-RAS model (terrain, Manning's n, boundary conditions, breach inputs) was reviewed and matches the approved breach parameters. {validated}"
            + (f" {OWN_AGAINST_FEMA}" if own and "not validated" in validated else "")
            + (f" Somebody changed this model in HEC-RAS after OpenEAP had made it, and the floods come from the changed one. Changed: {ras_taken.named(theirs['changes'])}." if theirs else ""),
            value={"software": meta.get("software", "unknown"), "model": mark(R.scenarios if p.ras_results_dir else ras_model.version_of(run))})
    run.reports["hydraulics"] = rep
    return rep


def _own_stream(own: dict, line: Optional[dict]) -> str:
    """What the engineer has to look at where the dam stands on a stream that the national map does not have. own: the fact dam.own_stream, line: dam.line."""
    x = own["into"]
    how = ("from the foot of the dam" if own["by"] == "the dam" else
           f"from the place next to the dam's point to which about as much land drains as the record says ({own['sqmi']:.2f} sq mi). The lidar does not show the dam itself, so look first whether the dam stands on this stream")
    then = "and the study ends there" if x["into"] == "shore" else "and the flood goes on down that one"
    return (f"The national stream map does not have the stream on which this dam stands. OpenEAP took it from the lidar: the lowest way over the ground, {how}. It {own_stream.comes_to(x, format(x['to_mile'], '.1f'))}, {then}. The lidar shows neither storm drains nor culverts under roads, and each of them can lead a flood another way. Look at the way on the satellite "
            "map. If it is wrong, the places along the right one are missing here, and the watershed is wrong, too.")


def _in_acres(v: dict, sqmi: float, kept: bool) -> tuple[Status, str]:
    """What the engineer has to look at where the drainage area on record is in acres. v: the fact dam.area_in_acres, sqmi: the project's drainage area, kept: whether somebody has decided for it over the official one."""
    said = record_area.said(v)
    if record_area.still(v, sqmi):
        return Status.FAIL if v["fits"] and not kept else Status.SIGNOFF, (f"The project has {sqmi:,.10g} square miles, and the flood of the design storm goes with it. {said} Guided setup asks which one is right. In project.yaml it is "
                                                                          f"dam.drainage_area_sqmi: {v['sqmi']:.3g}.")
    if own_stream.apart(sqmi, v["sqmi"]) < 0.02:
        return Status.SIGNOFF, f"Confirm the drainage area, {record_area.area(v['sqmi'])}, or enter the right one. {said}"
    return Status.INFO, f"{said} The project has {record_area.area(sqmi)}."


def _far_apart(ev, d) -> Optional[tuple[str, str, list[float]]]:
    """What the engineer has to look at, with a link and the two numbers, where the project's drainage area is far from the measured one: the design flood is wrong by about as much if the project's is. None where they agree well enough, and
    where another check asks already whether that number stands in acres or belongs to another stream."""
    from .research import place as PL

    f = next((f for f in ev.get(record_area.PATH) if f.origin == "derived"), None)
    if f is None or not d.drainage_area_sqmi or own_stream.apart(f.value, d.drainage_area_sqmi) < math.log(record_area.FAR_APART) or record_area.still(ev.first(record_area.ACRES), d.drainage_area_sqmi):
        return None
    if not ev.first(own_stream.FACT) and _which_stream(ev, d, True):
        return None
    times, seen = math.exp(own_stream.apart(f.value, d.drainage_area_sqmi)), PL.dam_at(ev, d.longitude, d.latitude, d.height_ft)
    here, low = ev.first(own_stream.BESIDE), d.drainage_area_sqmi < f.value
    why = (f"That is the map's watershed, and the lidar has about the same for the dam itself, {record_area.number(here)}. So the project's number is more likely wrong{', or it leaves out the land above other dams' if low else ''}."
           if here and own_stream.apart(here, f.value) <= math.log(1.1) else
           f"That watershed is the map's. It goes down to the next confluence, so {'it can be too large' if low else 'the area of the dam can hardly be larger, unless it stands on another stream'}.{f' The lidar has {record_area.number(here)} for the dam itself.' if here else ''}"
           if not ev.first(own_stream.LAND) else
           f"The lidar shows the dam {'on a small stream that the map lacks, ' if ev.first(own_stream.FACT) else ''}with about the lake that is on record, so the measured number is more likely right." if seen and seen.get("alone") else "")
    return (f"The project has a drainage area of {record_area.area(d.drainage_area_sqmi)}, and OpenEAP measured {record_area.number(f.value)}, {times:,.{0 if times > 9.9 else 1}f} times {'less' if f.value < d.drainage_area_sqmi else 'as much'} ({f.source}). "
            f"The peak of the design flood grows with that number. {why}{' ' if why else ''}{record_area.passes(ev.first(record_area.FURTHER)).lstrip()}{' ' if ev.first(record_area.FURTHER) else ''}Which one is right? Compare them with the dam's drawings or with USGS StreamStats, and correct the project's number (dam.drainage_area_sqmi) or approve it.",
            f.url, [round(d.drainage_area_sqmi, 4), round(f.value, 4)])


def _which_stream(ev, d, recorded: bool) -> str:
    """The question whether the dam stands on the mapped stream at all: its point lies away from it, the lidar does not show the dam there, and the area that drains to it is another than the one on record (recorded), or no record
    has one. "" where there is nothing to ask."""
    from .research import place as PL

    way, area = ev.first("watershed.downstream_flowline"), next((f.value for f in ev.get("dam.drainage_area_sqmi") if f.origin == "derived"), None)
    if not way or not area or recorded and own_stream.apart(area, d.drainage_area_sqmi) < math.log(1.5) or not recorded and PL.dam_at(ev, d.longitude, d.latitude, d.height_ft):
        return ""
    off = sources.miles_along(way, d.longitude, d.latitude)[1]
    if off <= own_stream.FAR_FT:
        return ""
    shown = recorded and PL.dam_at(ev, d.longitude, d.latitude, d.height_ft)
    return (f"OpenEAP may have taken the wrong stream. The dam's point lies {off:,.0f} ft away from the mapped stream that it follows, and {area:,.1f} sq mi drain to that one. "
            + (f"The project says {d.drainage_area_sqmi:,.1f} sq mi. The lidar {'shows' if shown else 'does not show'} the dam near the point, {'but' if shown else 'and'} no stream there clearly has that area.{record_area.passes(ev.first(record_area.FURTHER))}"
               if recorded else "No record has the dam's drainage area, and the lidar does not show the dam near the point.")
            + " Look at the point on the satellite map and correct the dam's latitude and longitude, or the drainage area. All that lies downstream depends on it.")


def _over_land(over: dict) -> str:
    """What the engineer has to look at where the mapped stream ends on dry land. over: the fact downstream.overland."""
    far, holds = overland.far(over["stretches"]), over.get("holds")
    said = ""
    if far:
        ways = [f"{x['to_mile'] - x['from_mile']:.1f} miles over land, " + {"stream": f"to {x['name'] or 'an unnamed stream'} at river mile {x['to_mile']:.1f}", "lake": f"into a lake at river mile {x['to_mile']:.1f}",
                                                                          "hollow": f"into low ground at river mile {x['to_mile']:.1f}"}.get(x["into"], f"to river mile {x['to_mile']:.1f}, where the studied reach ends") for x in far]
        banks = [f"{x['bank_high']:.0f} ft high at river mile {x['bank_at_mile']:.1f}" for x in far if x.get("bank_high")]
        said = (f"The stream on the national map ends {far[0]['from_mile']:.1f} miles below the dam, in a storm drain or where it sinks into the ground. A flood does not stop there, so OpenEAP went on along the lowest ground in the lidar: "
                + ", and later ".join(ways) + (f". On that way the water has to rise over a bank {' and one '.join(banks)}" if banks else "")
                + ". The lidar shows neither storm drains nor walls nor underpasses, and each of them can lead a flood another way. Look at the way on the satellite map. If it is wrong, the places along the right one are missing here.")
    if holds:
        said += (f"{' ' if said else ''}The flood's way ends at river mile {holds['river_mile']:.1f} in {overland.LAKE if holds['lake'] else overland.HOLLOW}. With the whole reservoir and a storm of {12 * overland.STORM_FT:.0f} inches over the "
                 f"watershed in it, the water would stand at {holds['level_ft']:,.1f} ft NAVD88 there, on {holds['acres']:,} acres. The model and the maps end at its edge, so add the homes in it to the places by hand.")
    return said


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


def _places_covered(rep: GateReport, p: Project, R, why: str) -> None:
    """Whether every listed place has results. Places further down than the model goes have none, and need none where it may end there. why: what _model_end returns."""
    have = {r["structure"] for r in R.structures}
    missing, mile = [s for s in p.downstream if s.name not in have], max((r["river_mile"] for rows in R.scenarios.values() for r in rows), default=0.0)
    past = [s.name for s in missing if mile and s.river_mile is not None and s.river_mile > mile + 0.01]
    rest = sorted({s.name for s in missing} - set(past))
    if rest:
        rep.add("hydraulics.structures_covered", "hydraulics", Status.WARN, "No modeled depth or arrival time for: " + ", ".join(rest), value=";".join(rest))
    elif p.downstream:
        rep.add("hydraulics.structures_covered", "hydraulics", Status.PASS, f"All {len(p.downstream) - len(past)} downstream locations {'down to the end of the model ' if past else ''}have results.")
    if past:
        ends = f"Further down than the HEC-RAS model goes, so without a depth or an arrival time: {', '.join(past)}. The model ends at river mile {mile:.1f}, "
        rep.add("hydraulics.structures_past_the_end", "hydraulics", Status.INFO if why else Status.WARN,
                f"{ends}where {why}. The draft says so beside them. Take them out of the list of locations if nobody has to be told there." if why else
                f"{ends}and the flood goes on past it. The draft says so beside them. To get results for them, raise Length of river modeled on the HEC-RAS list and run HEC-RAS again.",
                value={"places": past, "mile": round(mile, 1), "why": why or "the model ends, and the flood goes on past it"})


def _model_end(rep: GateReport, R, thr: float, river: Optional[large_river.LargeRiver] = None, end: Optional[river_end.RiverEnd] = None, far: Optional[longer.Longer] = None) -> str:
    """Whether the runs go far enough down the river: to where the breach adds little to the flood, to a large river with room for it, or to the river's own end. Returns why the model may end there, or nothing.
    far: how the model gets longer where it has to."""
    seen = longer.end_of(R.scenarios)
    if seen is None:
        return ""
    last = {sid: max(rows, key=lambda r: r["river_mile"]) for sid, rows in R.scenarios.items() if rows}
    far = far or longer.Longer(seen, longer.Limit(thr, ""))
    rm, still, worst, together = seen.mile, far.still, max(seen.adds_ft or 0.0, 0.0), seen.adds_ft is not None
    a, b = last.get("sdf"), last.get("sdf_no_breach")
    brings = max((a.get("peak_flow_cfs") or 0.0) - ((b.get("peak_flow_cfs") or 0.0) if together else 0.0) if a else 0.0, last.get("sunny_day", {}).get("peak_flow_cfs") or 0.0)
    more = ""
    if end is not None and end.ends(rm) and end.wide_ft:
        room = brings <= end.holds_cfs
        rep.add("hydraulics.model_end", "hydraulics", Status.PASS if room else Status.WARN, f"The model ends at river mile {rm:.1f}, where the stream comes out into {end.water}. The failure brings at most {brings:,.0f} cfs there. "
                f"The water is at least {end.wide_ft:,.0f} ft wide, and the tide itself moves about {end.holds_cfs:,.0f} cfs or more through it twice a day"
                + (f", so it has room for the flood. {end.fema}" if room else ". The flood is larger than that, and the model holds the water there at one level, so a rise does not show. To go on, raise Length of river modeled on the "
                   "HEC-RAS list and run HEC-RAS again."), "FEMA P-946 (2013), 8.1.1", round(brings), f"<= {end.holds_cfs:,.0f} cfs")
        return f"the stream comes out into {end.water}, which has room for the flood" if room else ""
    if end is not None and end.ends(rm):
        adds = (". There " + " and ".join(still)) if still else ""
        rep.add("hydraulics.model_end", "hydraulics", Status.PASS if end.water else Status.WARN, f"The model ends at river mile {rm:.1f}, where the river {end.says}{adds}. "
                + (end.fema or "The map shows no river further down, but a flood goes on from there. Look up the official sources again: OpenEAP then follows the lowest ground in the lidar down to the next stream. If that fails, "
                   "add what lies in its way to the maps by hand."), "FEMA P-946 (2013), 8.1.1", round(worst, 2), f"<= {thr:g} ft, or the end of the river")
        return f"the river {end.says}" if end.water else ""
    if still and river is not None and river.ends(rm):
        room = f"That river carries {river.mean_cfs:,.0f} cfs on average, and a river that size several times as much in most years"
        if brings <= river.holds_cfs:
            rep.add("hydraulics.model_end", "hydraulics", Status.PASS, f"The model ends at river mile {rm:.1f}, where the stream runs into {river.name} ({river.sqmi:,.0f} sq mi). The failure brings at most "
                    f"{brings:,.0f} cfs there. {room}, so it has room for the flood. FEMA P-946 ends the study at such a river. A longer river can be modeled with Length of river modeled on the "
                    "HEC-RAS list.", "FEMA P-946 (2013), 6.3 and 8.1.1", round(brings), f"<= {river.holds_cfs:,.0f} cfs")
            return f"the stream runs into {river.name}, which has room for the flood"
        more = f" The model was to end here because the stream runs into {river.name}. {room}. But the failure brings {brings:,.0f} cfs, more than {river.name} is sure to hold."
    if not still and R.meta.get("outlet_level_ft") is not None:
        rep.add("hydraulics.model_end", "hydraulics", Status.INFO, f"At the last cross section with results, river mile {rm:.1f}, the model holds the water at {R.meta['outlet_level_ft']:g} ft NAVD88, so it can't show "
                f"whether the flood still matters there. The failure brings at most {brings:,.0f} cfs. FEMA P-946 ends the study where a flood adds little, or where it enters water that is large enough to hold it.",
                "FEMA P-946 (2013), 8.1.1", round(brings))
        return ""
    adds = "" if seen.adds_ft is None else f"the dam's failure adds {max(seen.adds_ft, 0.0):.1f} ft to the design flood"
    from .hec import road_report

    ends = road_report.ends_inside(R)
    road = ends.road["road"] if ends is not None and ends.road is not None else ""
    low = "" if "sunny_day" not in last else "the sunny-day flood raises the river by " + ("less than 1 ft" if seen.sunny_ft is None else f"{min(seen.sunny_ft, 0.99):.1f} ft")
    if not still:
        why = "" if seen.adds_ft is None else longer.RULE if worst <= longer.TIGHT_FT else far.rule
        rep.add("hydraulics.model_end", "hydraulics", Status.PASS, f"The model goes far enough down the river. At its last cross section, river mile {rm:.1f}, {' and '.join(x for x in (adds, low) if x)}. {why}".rstrip(),
                longer.REFERENCE, round(worst, 2), f"<= {thr:g} ft")
        if road:
            rep.checks[-1].message += (f" No flood gets that far in this model, because {road} (river mile {ends.road['river_mile']:.1f}) is blocked and holds the water back. Where its bridge or culvert stays open, the flood goes on, "
                                       "and the model may have to be longer. Run it both ways.")
            return f"no flood arrives in this model, because {road} is blocked and holds it back"
        return "the dam's failure adds little to the flood"
    rep.add("hydraulics.model_end", "hydraulics", Status.WARN, f"The model ends too early. At its last cross section, river mile {rm:.1f}, {' and '.join(still)}. "
            + " ".join(x for x in (far.past or "The flood goes on from there, and these maps do not show it.", (far.way or "Extend the HEC-RAS model further down.") + more, far.rule if together and worst > longer.TIGHT_FT else "",
                                   longer.SUNNY_ENDS + " If that is so here, approve this end and say why." if seen.sunny else "") if x),
            longer.REFERENCE, round(worst, 2), f"<= {thr:g} ft")
    return ""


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


def _arrivals(flood: str, rows: list[dict], own: bool) -> tuple[Status, str]:
    """Whether the flood gets to each place later than to the one above it. own: OpenEAP made the runs, so neither the clock nor the order of the places can be wrong."""
    got = [(r["arrival_hr"], r["river_mile"]) for r in rows if r.get("arrival_hr") is not None]
    back, a, b = max(((x[0] - y[0], x[1], y[1]) for x, y in zip(got, got[1:])), default=(0.0, 0.0, 0.0))
    if back <= 5 / 60:  # the maps show arrival to 5 minutes
        return Status.PASS, f"{flood}: arrival times increase downstream."
    says = f"{flood}: the water rises by the first foot at river mile {b:g} {60 * back:,.0f} minutes sooner than at mile {a:g} above it."
    if own:
        return Status.WARN, (f"{says} That is right where the flood takes a shorter way past mile {a:g}, or where a pond there rises slowly. It is wrong where another stream's water was taken for the flood. "
                             "Look at the ground between the two on the map, and take the earlier time for the warning.")
    if back <= ras_read.SOONER_HR:
        return Status.WARN, f"{says} That can be right where a pond above a closed road rises more slowly than the stream below it. Confirm it in the model."
    return Status.FAIL, f"{says} Check that both times count from the start of the breach, and that the cross sections are in order."


def _grows(rows: list[dict], streams: list[dict], flow: str, most_pct: float, dams: Sequence[tuple[str, float, float]] = ()) -> tuple[float, Optional[tuple[float, float]], list[str]]:
    """(the growth of the peak flow from one place to the next in percent, from and to which river mile, what explains the growth at the other places). The growth is the largest one that nothing
    explains, and where all is explained the largest of all, without a place. streams: the side streams of the model, `flow`: the key of the flow they bring in this flood. dams: other dams that fail in
    it (name, river mile, largest flow out of it). Growth by less than 1% of the flow at the dam does not count: a flood that has almost died away in ponds above closed roads grows by that much where a
    bench beside the stream begins to carry water."""
    most, worst, more, names, small = 0.0, 0.0, None, [], 0.01 * max((r["peak_flow_cfs"] for r in rows[:1]), default=0.0)
    for a, b in zip(rows, rows[1:]):
        was, now = a["peak_flow_cfs"], b["peak_flow_cfs"]
        if now - was < small:
            continue
        pct = (now / was - 1) * 100
        most = max(most, pct)
        if pct <= most_pct:
            continue
        here = [t for t in streams if a["river_mile"] - 0.1 <= t["river_mile"] <= b["river_mile"] + 0.5 and t.get(flow)]  # a wide flood meets it above its mouth
        fell = [d for d in dams if a["river_mile"] - 0.05 <= d[1] <= b["river_mile"] + 0.05]
        if now <= max([was, *(q for _, _, q in fell)]) * (1 + most_pct / 100) + 1.1 * sum(t[flow] for t in here):
            says = [f"{t.get('name') or 'an unnamed stream'} at mile {t['river_mile']:g}" for t in here] + [f"the failure of {n} at mile {m:g}" for n, m, _ in fell]
            names += [n for n in dict.fromkeys(says) if n not in names]
        elif pct > worst:
            worst, more = pct, (a["river_mile"], b["river_mile"])
    return worst if more else most, more, names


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
        late = [] if one else [k for k in vol if vol[k] <= 5.0 and early.get(k, 9.9) <= 1.0]  # made after the flood had left the dam: that changes neither the peaks nor the depths. In 1D it can be the river's
        k = max(vol, key=lambda i: (vol[i] > 1.0 and i not in late, vol[i]))
        ok = vol[k] <= 1.0 or k in late
        said = {j: v["volume_error_hec_pct"] for j, v in runs.items() if v.get("volume_error_hec_pct", 0.0) > 1.0}
        j = max(said, key=said.get) if said else ""
        rep.add("hydraulics.volume_error", "hydraulics", Status.PASS if ok else Status.WARN,
                f"Largest volume error in the HEC-RAS runs: {vol[k]:.2f}% ({k})." + ("" if vol[k] <= 1.0 else f" It was {early[k]:.2f}% when the flood had left the dam. HEC-RAS made the rest later, while the last "
                "water ran out between two levels that are almost the same, and that changes neither the peaks nor the depths." if ok else
                " Shorten the computation interval or put the cross sections closer together, and run again." if one else " Shorten the computation interval and run again.") +
                (f" HEC-RAS's own log names {said[j]:.1f}% for {j}. It adds the river up from the cross sections, while its finite volume solver keeps the water in cells between them, and by these OpenEAP counts." if said else ""),
                guide, round(vol[k], 3), "<= 1% while the flood leaves the dam" if ok and vol[k] > 1.0 else "<= 1%")
    _steps_left(rep, runs, "1d" if one else "2d", guide)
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
                + ("" if one else "HEC-RAS's 2D equations do that where the water falls across one row of cells. “Water over a road” on the HEC-RAS list can give such an opening the weir formula, and a 1D model "
                   "keeps to what an opening can pass. ")
                + "Where homes stand above such a bank, enter its real bridge or culvert under \"Roads and railroads across the valley\" on the HEC-RAS list.") if over else (
                f"The water HEC-RAS sends through the openings of {n} road and railroad bank{'s' if n > 1 else ''} is no more than openings of their size can pass "
                f"(at most {100 * most:.0f}% of critical flow).")
        rep.add("hydraulics.bank_openings", "hydraulics", Status.WARN if over else Status.PASS, text,
                "Chow, Open-Channel Hydraulics (1959), critical flow", round(most, 2), f"<= {TOO_MUCH:g}")
    if meta.get("notes"):
        rep.add("hydraulics.run_notes", "hydraulics", Status.INFO, "From the runs: " + meta["notes"])


def _steps_left(rep: GateReport, runs: dict, kind: str, guide: str) -> None:
    """In how many steps HEC-RAS went on before its water levels had settled. The water surface error in HEC-RAS's own summary leaves out the cells of a 2D area and of the 1D finite volume solver, so a small
    one there says nothing."""
    from .hec.ras_read import SPIKE_FT, UNSOLVED_PCT, left_of

    far = {k: v["ws_error_ft"] for k, v in runs.items() if v.get("ws_error_ft") is not None}
    left = {k: x for k, v in runs.items() if (x := left_of(v))}
    again = " Shorten the computation interval and run again."
    if left:
        k = max(left, key=lambda i: (("", "note", "check", "wrong").index(left[i].matters(kind)), left[i].pct, left[i].ft))
        x, asks = left[k], left[k].matters(kind) in ("check", "wrong")
        rep.add("hydraulics.ws_error", "hydraulics", Status.WARN if asks else Status.PASS,
                f"HEC-RAS solved each step of its runs: when it went on to the next one, no water level was more than half a foot off (at most {max(y.ft for y in left.values()):.2f} ft)." if not x.pct else
                x.says(kind, k) + (again if asks else " That happens at a steep bank. The highest water around it changed by less than 0.3 ft where OpenEAP's lab took half the interval." if kind == "2d" else ""),
                guide, round(x.pct if kind == "1d" or x.spread_pct != x.spread_pct else x.spread_pct, 1),
                f"<= {UNSOLVED_PCT[kind][0]:g}% of the steps" + (f", none over {SPIKE_FT:g} ft" if kind == "1d" else ", without the three cells that stay off most often"))
    elif far and max(far.values()) > 0.5:  # results of OpenEAP 0.12, which read only HEC-RAS's summary
        k = max(far, key=far.get)
        rep.add("hydraulics.ws_error", "hydraulics", Status.WARN, f"Largest water surface error at any step: {far[k]:.3f} ft ({k}).{again}", guide, round(far[k], 4), "<= 0.5 ft")


def _cascade_results(run: Run, rep: GateReport, R) -> None:
    """Whether the runs carry the cascade failures the engineer decided on (model.yaml: cascade_dams), and what each other dam did in OpenEAP's own ones."""
    from . import cascade as C
    from .hec import other_dams_results
    from .hec.other_dams import ASIDE, SAME

    meta, name = R.meta, run.project.dam.name
    rows = {r["key"]: r for r in C.rows(run.project, run.evidence())}
    other_dams_results.gate(rep, R.other_dams, {k: C.title(r) for k, r in rows.items()}, name)
    want = {r["key"]: C.title(r) for r in C.failing(run.project, run.evidence())}
    has = {str(k) for k in meta.get("cascade_dams") or []}
    for k, why in (meta.get("dams_missing") or {}).items():
        if k in rows and k not in want and why not in (SAME, ASIDE):
            rep.add(f"hydraulics.cascade.{k}", "hydraulics", Status.INFO, f"{C.title(rows[k])} is on the stream below the dam, and the HEC-RAS runs don't have it as a dam: {why}. What the lidar shows of it is plain ground there, so the "
                    "runs don't say how deep the flood runs over it.", C.REF, "not in the runs")
    if not want and not has:
        return
    if meta.get("run_by") == "OpenEAP" and want.keys() - has:
        gone = {str(k): v for k, v in (meta.get("dams_missing") or {}).items()}
        end = max((r["river_mile"] for x in R.scenarios.values() for r in x if r.get("river_mile") is not None), default=0.0)
        for k in sorted(want.keys() - has):
            r = rows[k]
            why = gone.get(k) or (f"it stands at river mile {r['river_mile']:g} and the model ends at mile {end:.1f}" if r["position"] == "downstream" and (r.get("river_mile") or 0.0) > end else "the runs were made before you decided that. Run HEC-RAS again")
            rep.add(f"hydraulics.cascade.{k}", "hydraulics", Status.WARN, f"{want[k]} is set to fail too, but its failure is not in the HEC-RAS runs: {why}. The flood below it can be larger than the maps show. "
                    "models/ras/ras_breach_data.md has the numbers of its breach for a model that you make by hand.", C.REF, "not in the runs")
        if not has:
            return
        want = {k: v for k, v in want.items() if k in has}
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


def _fema_validation(run: Run, rep: GateReport, R):
    """Compare the 100-yr no-breach HEC-RAS run with FEMA's effective 1% profile. Returns how well they agree (hec/fema_check.Agreement), None where there is nothing to compare or too little."""
    from .hec import fema_check

    if R.meta.get("run_by") == "OpenEAP" and (done := fema_check.done(run)) is not None:
        return _fema_checked(run, rep, done)
    ev = run.evidence()
    xs = [x for x in (ev.first("fema.lettered_xs") or []) if x.get("wsel_1pct_ft") is not None]
    if not xs:
        return None
    L = run.limits["fema_validation"]
    src = ev.get("fema.lettered_xs")[0].url
    rows = R.scenarios.get("q100_no_breach")
    if not rows:
        how = ("the model has not been compared with it. Compare it on the page Run and review, or with `openeap fema-check`: OpenEAP sends FEMA's flow through the river of this model and says how far the levels lie apart."
               if R.meta.get("run_by") == "OpenEAP" else "no 100-yr no-breach run was imported. Add scenario 'q100_no_breach' to validate the model's terrain, roughness and geometry.")
        rep.add("hydraulics.fema_validation", "hydraulics", Status.WARN,
                f"FEMA has an effective 1% profile on this reach ({len(xs)} lettered cross sections) but {how}",
                src, len(xs))
        return None
    from .research.reservoir import offset

    off = offset(run)
    if off is None:
        rep.add("hydraulics.fema_validation", "hydraulics", Status.WARN,
                "Cannot compare with FEMA: the NAVD88 offset of the project datum is unknown (set datum_offset_ft).")
        return None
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
        return None
    run.record.put("ras.fema_comparison", comp, "ft NAVD88", "q100_no_breach vs FEMA effective 1% WSEL", src)
    got = fema_check.Agreement(comp, L)
    mean = float(np.mean([c["diff_ft"] for c in comp]))
    a = abs(got.worst["diff_ft"])
    stt = Status.PASS if got.validated else Status.FAIL if a > L["wsel_diff_fail_ft"] else Status.WARN
    rep.add("hydraulics.fema_validation", "hydraulics", stt,
            f"100-yr no-breach run vs FEMA effective 1% profile at {len(comp)} lettered cross sections: {got.in_words()}, the mean difference {mean:+.2f} ft. "
            + (f"That is too few of FEMA's sections to say that the model is right: at least {fema_check.FEWEST} are needed. " if got.few else "") + ("" if stt == Status.PASS else "Check terrain datum, Manning's n, structures and flow before using the model for breach runs."),
            src, round(a, 2), f"{got.needed} of the sections <= {L['wsel_diff_warn_ft']} ft")
    return None if got.few else got


# How far OpenEAP's own models were from FEMA's published levels so far: docs/training_record.md, "Which of these models an official source confirms"
OWN_AGAINST_FEMA = ("How far off a model that OpenEAP makes from lidar can be: at 74 dams whose 1D models could be held against FEMA's levels of the 100-year flood (December 2026), 19% of the cross sections were within 0.5 ft and "
                    "63% within 2 ft. In the middle the model stood 0.6 ft too high. An earlier count at 64 dams had 4.6 ft where more than 30,000 cfs flowed.")


def _fema_checked(run: Run, rep: GateReport, done: dict):
    """The same from OpenEAP's own check (hec/fema_check.check). Only one that holds for the river as it is in the model now, with enough sections, says anything about it."""
    from .hec import fema_check

    L, src = run.limits["fema_validation"], "FEMA National Flood Hazard Layer, cross sections and their 1% levels"
    said, rows = fema_check.in_words(done, L), done["table"]
    if done["old"]:
        why = ("An older OpenEAP compared this model with FEMA's levels, and this one builds it in another way" if fema_check.by_an_older_one(run) else
               "The ground, the channel, the roughness, the roads or the reach of this model changed after it was compared with FEMA's levels")
        rep.add("hydraulics.fema_validation", "hydraulics", Status.WARN, f"{why}, so that comparison no longer counts. Compare again.", src, "stale")
        return None
    if rows:
        run.record.put("ras.fema_comparison", rows, "ft NAVD88", "FEMA's 100-year flood in this model vs FEMA's levels", src)
    if done["sections"] < fema_check.FEWEST:
        rep.add("hydraulics.fema_validation", "hydraulics", Status.WARN, f"{said} That is too few of FEMA's sections to say that the model is right: at least {fema_check.FEWEST} are needed.", src, done["sections"])
        return None
    got = fema_check.Agreement(rows, L)
    stt = Status.PASS if got.validated else Status.WARN  # never FAIL: a project that was compared must not stand worse than one that was not. The engineer signs the difference (hydraulics.model_review)
    rep.add("hydraulics.fema_validation", "hydraulics", stt, said + ("" if stt == Status.PASS else " Look at the channel, the road openings and the ground there."), src, round(abs(got.worst["diff_ft"]), 2),
            f"{got.needed} of the sections <= {L['wsel_diff_warn_ft']} ft")
    return got


def _validated(rep: GateReport, R, off, level=None) -> str:
    """Says which level the model has (hec/level.py) and whether an official source confirms the floods, and returns the words. off: how well the model agrees with FEMA's levels (_fema_validation), None where nobody knows.
    The checks of OpenEAP find mistakes that they know: a run in which they find none is not a validated flood."""
    from .hec import fema_check

    if yes := off is not None and off.validated:
        said = (f"FEMA's published flood profile confirms the river in this model: at least {off.needed} of FEMA's cross sections in it agree within {off.match_ft:g} ft ({off.in_words()}). That is a flood without a failure of the dam. The size and the "
                "time of the breach are estimates by formula, and no official source confirms the flood that comes from them.")
        if off.approximate:
            said += f" {fema_check.APPROXIMATE}"
        if (part := level.miles if level is not None else model_level.part(None, R, off)):
            last = max((r["river_mile"] for rows in R.scenarios.values() for r in rows), default=0.0)
            said += f" It holds from mile {part[0]:.1f} to mile {part[1]:.1f} only: no official source confirms the rest of the river in this model, down to mile {last:.1f}, so it is not validated."
    else:
        said = (f"These floods are not validated: {f'fewer than {off.needed} of the cross sections compared agree with the levels that FEMA has published ({off.in_words()})' if off is not None else 'no official source has confirmed them' if R.meta.get('run_by') == 'OpenEAP' else 'nothing in this project shows that an official source has confirmed them'}. "
                "OpenEAP's checks find mistakes that they know, and a flood can be wrong without one of these. FEMA's published model or flood profile of this river at the same flow, a stream gauge or high water marks "
                "of a real flood can confirm the model.")
    said = f"{level.said} {said}" if level is not None else said
    rep.add("hydraulics.validated", "hydraulics", Status.PASS if yes else Status.INFO, f"{said} {level.tip}".strip() if level is not None else said, "HEC-RAS User's Manual, Calibration of Unsteady Flow Models", "FEMA's flood profile" if yes else "nothing official")
    return said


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


@awake()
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
