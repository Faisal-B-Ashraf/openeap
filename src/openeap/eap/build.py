"""Assemble the draft EAP (FEMA P-64 basic elements) as Markdown and DOCX.

Section order follows FEMA P-64 (2013) basic EAP elements:
  1 Notification flowcharts
  2 Statement of purpose
  3 Project description
  4 Response process (Step 1 detection, evaluation and emergency level determination;
    Step 2 notification and communication; Step 3 emergency actions; Step 4 termination and follow-up)
  5 Roles and responsibilities
  6 Preparedness
  7 Inundation maps
  8 Appendices (breach analysis, validation gate report and sign-offs, revision record, distribution, logs)
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

from .. import DISCLAIMER, __version__, progress
from ..gates import GateReport, Status
from ..hec import road_report
from ..plain import write_text
from . import flowchart
from .provenance import PHONE_RE, untraced_numbers

Block = tuple  # ("p", text) | ("h3", text) | ("table", headers, rows) | ("img", path, caption) | ("bullets", [..])

SECTIONS = [
    ("flowcharts", "1. Notification Flowcharts"),
    ("purpose", "2. Statement of Purpose"),
    ("project", "3. Project Description"),
    ("response", "4. Response Process"),
    ("responsibilities", "5. Roles and Responsibilities"),
    ("preparedness", "6. Preparedness"),
    ("maps", "7. Inundation Maps"),
    ("appendices", "8. Appendices"),
]

PLACEHOLDER_PHONE = re.compile(r"555-01\d\d")


def _fmt(v: Any, nd: int = 0) -> str:
    if v is None:
        return "TBD"
    if isinstance(v, (int, float)):
        return f"{v:,.{nd}f}"
    return str(v)


def default_sections(run) -> dict[str, list[Block]]:
    p, d, rec = run.project, run.project.dam, run.record
    g = rec.get
    out: dict[str, list[Block]] = {}
    figs = run.outdir / "figures"
    figs.mkdir(exist_ok=True)

    # 1 flowcharts
    blocks: list[Block] = [("p", "Use the chart for the emergency level determined in Section 4, Step 1. "
                                 "Call in the order shown. If you cannot reach a contact, move to the next and keep calling.")]
    for lvl in (3, 2, 1):
        fp = flowchart.draw(p.contacts, lvl, figs / f"flowchart_level{lvl}.png", d.name)
        blocks.append(("img", fp, flowchart.LEVEL_TITLES[lvl]))
    out["flowcharts"] = blocks

    # 2 purpose
    out["purpose"] = [("p",
        f"This Emergency Action Plan (EAP) defines the responsibilities and procedures for identifying a potential "
        f"emergency at {d.name}, notifying emergency management authorities and the public, and reducing loss of life "
        f"and property damage downstream. It covers conditions ranging from unusual events that need monitoring to an "
        f"imminent or ongoing dam failure. The EAP follows FEMA P-64, Federal Guidelines for Dam Safety: Emergency Action "
        f"Planning for Dams (2013), and inundation mapping follows FEMA P-946 (2013).")]

    # 3 project description
    rows = [
        ["Dam name", d.name], ["NID ID", d.nid_id or "TBD"], ["Owner", d.owner or "TBD"],
        ["Location", f"{d.county or ''} County, {d.state or ''} ({d.latitude:.4f}, {d.longitude:.4f})"],
        ["Stream", d.river or "TBD"], ["Year completed", d.year_completed or "TBD"],
        ["Dam type", d.dam_type.replace("_", " ")], ["Hazard potential classification", d.hazard_class.value],
        ["Dam height", f"{_fmt(d.height_ft)} ft"], ["Crest length", f"{_fmt(d.crest_length_ft)} ft"],
        ["Crest elevation (project datum)", f"{_fmt(d.crest, 1)} ft"],
        ["Normal pool elevation (project datum)", f"{_fmt(d.normal_pool_elev_ft, 1)} ft"],
        ["Normal storage", f"{_fmt(d.normal_storage_acft)} ac-ft"], ["Storage at top of dam", f"{_fmt(d.max_storage_acft)} ac-ft"],
        ["Surface area at normal pool", f"{_fmt(d.surface_area_acres)} acres"],
        ["Drainage area", f"{_fmt(d.drainage_area_sqmi, 1)} sq mi"],
    ]
    for o in d.outlets:
        rows.append([f"Outlet: {o.name}", f"crest {o.crest_elev_ft:.1f} ft, length {o.length_ft:.0f} ft"])
    ds_rows = [[s.name, s.kind, _fmt(s.river_mile, 2), s.note or ""] for s in p.downstream]
    out["project"] = [
        ("p", f"{d.name} is a {d.hazard_class.value.lower()} hazard {d.dam_type.replace('_', ' ')} dam on {d.river or 'an unnamed stream'}."),
        ("table", ["Item", "Value"], rows),
        ("h3", "Downstream area"),
        ("p", "Locations used to report flood-wave arrival times and depths (Section 7):"),
        ("table", ["Location", "Type", "River mile below dam", "Notes"], ds_rows or [["None listed", "", "", ""]]),
    ]

    # 4 response process
    crest = d.crest
    sp = min((o.crest_elev_ft for o in d.outlets), default=None)
    level_rows = [
        ["Reservoir level / spillway flow",
         f"Flow in the emergency spillway (pool above {_fmt(sp, 1)} ft)" if sp is not None else "Unusually high pool",
         f"Pool within 1 ft of the dam crest ({_fmt(crest - 1, 1)} ft) and rising",
         f"Water flowing over the dam crest ({_fmt(crest, 1)} ft)"],
        ["Seepage", "New seepage area or increased clear seepage", "Seepage carrying soil particles, or increasing rapidly",
         "Rapidly increasing muddy flow, boils, or a whirlpool in the reservoir"],
        ["Sinkholes", "Sinkhole observed on or near the dam", "Sinkhole growing, or with seepage", "Rapidly enlarging sinkhole"],
        ["Cracking / movement", "New cracks in the embankment", "Cracks with seepage, or slope slide/slump",
         "Slide or settlement reducing freeboard; crest breached"],
        ["Earthquake", "Felt earthquake, no visible damage", "Damage observed (cracks, seepage)", "Major damage with uncontrolled release"],
        ["Security threat", "Verified threat", "Damage from sabotage or vandalism", "Damage threatening dam integrity"],
    ]
    breach_rows = []
    for sid in ("sunny_day", "sdf"):
        if g(f"breach.{sid}.label"):
            breach_rows.append([g(f"breach.{sid}.label"), _fmt(g(f"breach.{sid}.peak_outflow_cfs")) + " cfs",
                                _fmt(g(f"breach.{sid}.selected_tf_hr"), 2) + " hr"])
    out["response"] = [
        ("h3", "Step 1: Incident detection, evaluation and emergency level determination"),
        ("p", "An unusual condition may be detected by the owner's staff, by the public, or by instruments. The dam "
              "owner evaluates the condition and assigns an emergency level using the table below. When in doubt, "
              "assign the higher level."),
        ("table", ["Condition", "Level 1 (non-failure)", "Level 2 (potential failure)", "Level 3 (imminent failure)"], level_rows),
        ("h3", "Step 2: Notification and communication"),
        ("p", "Make notifications in the order shown on the flowchart for the assigned level (Section 1). For Level 3, "
              "call 911 first. Record every call on the contact log (Appendix F). Use plain language: name the dam, the "
              "emergency level, what was observed, and the time."),
        ("h3", "Step 3: Emergency actions"),
        ("p", "Emergency management authorities decide on warnings and evacuation. The dam owner takes actions to "
              "reduce the threat where it is safe to do so: lower the pool through the outlet, place sandbags or riprap "
              "at a seepage exit, and keep observers at the dam. Expected peak breach outflows and failure times used "
              "for planning are:"),
        ("table", ["Scenario", "Peak breach outflow (screening)", "Breach formation time"], breach_rows or [["TBD", "", ""]]),
        ("h3", "Step 4: Termination and follow-up"),
        ("p", "Emergency management authorities terminate the emergency response. The dam owner terminates EAP "
              "operations at the dam, documents the event, and arranges an inspection by a qualified engineer before "
              "returning the reservoir to normal operation. Review and update this EAP after every activation."),
    ]

    # 5 responsibilities
    out["responsibilities"] = [
        ("p", "General responsibilities under this EAP:"),
        ("table", ["Role", "Organization", "Responsibility"], [
            [c.role, c.organization,
             "Detect and evaluate conditions, declare the emergency level, notify per flowchart, take actions at the dam"
             if i == 0 else "Receive notification, warn and evacuate the public, coordinate response"
             if "911" in c.role or "Emergency" in c.role else "Receive notification and act per agency procedures"]
            for i, c in enumerate(p.contacts)] or [["TBD", "", ""]]),
    ]

    # 6 preparedness
    out["preparedness"] = [("bullets", [
        "Inspect the dam on a routine schedule and after heavy rain or earthquakes.",
        "Keep a supply of sandbags, riprap, and lighting available, with their locations listed in Appendix D.",
        "Verify all contact names and phone numbers at least once a year and update the flowcharts.",
        "Hold an EAP exercise (tabletop or functional) with emergency management authorities on the schedule required by the regulator.",
        "Distribute revised EAPs to every holder on the distribution list (Appendix D).",
    ])]

    # 7 maps
    R = run.cache.get("ras")
    ms = run.cache.get("maps")
    if ms is None:
        from . import mapset

        try:
            ms = mapset.build_maps(run)
        except Exception as e:  # noqa: BLE001 - the gate reports it
            ms = {"problems": [f"map sheets failed: {type(e).__name__}: {e}"], "sheets": [], "is_screening": True}
        run.cache["maps"] = ms
    from ..expert import doctor
    from .scenarios import rule_for, scenario as scen

    rule = rule_for(p)
    det = [s for s in ms.get("sheets", []) if s.kind == "detail"]
    blocks = [("p", f"The limits this EAP maps are set by {rule.name} for a {rule.class_name} dam: "
                    + "; ".join(scen(x)["label"] for x in rule.required) + f" ({rule.source}; "
                    + " ".join(rule.ref.split()).rstrip(". ") + ")." + (f" {rule.merge}" if rule.merge else "")),
              ("p", f"Each limit is the ground where the maximum depth in {_whose_results(R)} is over "
                    "0.1 ft, drawn as its own line on one map set. " + _how_drawn(R) + "Arrival is when the water rises 1 ft above the "
                    "dam-intact run at the same time (for the sunny-day failure: above the river's level before it), measured from the start of the "
                    "breach and rounded to 5 minutes (FEMA P-946, "
                    "Section 11.3.2.5). Structures inside a breach limit are marked as impacted. The map set is an "
                    f"index sheet and {len(det)} detail sheets on 11 x 17 paper, each at its own scale"
                    + (f" (1 in = {min(s.scale for s in det):,} to {max(s.scale for s in det):,} ft)" if det else "")
                    + ": maps/" + (ms.get("set") or {}).get("pdf", Path("inundation_maps.pdf")).name
                    + ", with the limits as shapefiles (maps/gis), the GIS layers, an interactive map and a QGIS "
                    "project in the same folder.")]
    if ms.get("is_screening"):
        blocks.append(("p", "HEC-RAS results are not imported yet, so these sheets show the research stage's screening "
                            "corridor, which is wider than the breach flood. They are not inundation maps."))
    for nt in ms.get("notes") or []:
        blocks.append(("p", f"Note: {nt}."))
    blocks += _cascade_blocks(run)
    for fp in (ms.get("set") or {}).get("images", []):
        blocks.append(("img", fp, "Index sheet" if fp.stem.endswith("index") else "Sheet " + fp.stem[-2:].lstrip("0")))
    for sid in ([] if ms.get("is_screening") else rule.all):
        sres = {r["structure"]: r for r in (R.structures if R else []) if r["scenario"] == sid}
        if sres:
            when = ("times from the start of the breach" if "no_breach" not in sid
                    else "times on the same clock as the breach run, for comparison")
            blocks.append(("p", f"{scen(sid)['label']}: critical locations ({when})"))
            blocks.append(("table", ["Location", "River mile", "Max depth (ft)", "Arrival (h:mm)", "Peak (h:mm)"],
                           [[k, _fmt(v.get("river_mile"), 2), _fmt(v.get("max_depth_ft"), 1), *_times(v)] for k, v in sres.items()]))
    blocks += _section_blocks(ms)
    blocks += _impact_blocks(ms)
    if det:
        blocks.append(("table", ["Sheet", "River miles", "Scale (1 in =)", "Why this scale"],
                       [[str(s.number), f"{s.rm_from:g} to {s.rm_to:g}", f"{s.scale:,} ft", s.why] for s in det]))
    out["maps"] = blocks

    # 8 appendices
    bt = []
    for sid in ("sunny_day", "sdf"):
        if not g(f"breach.{sid}.selected_method"):
            continue
        bt.append([g(f"breach.{sid}.label"), g(f"breach.{sid}.selected_method"), _fmt(g(f"breach.{sid}.hw_ft"), 1),
                   _fmt(g(f"breach.{sid}.vw_acft")), _fmt(g(f"breach.{sid}.selected_bavg_ft")),
                   _fmt(g(f"breach.{sid}.selected_tf_hr"), 2), _fmt(g(f"breach.{sid}.peak_outflow_cfs"))])
    hyd = [["Spillway design flood", g("sdf.requirement")], ["Design storm", g("sdf.storm")],
           ["Peak inflow", _fmt(g("sdf.peak_inflow_cfs")) + " cfs"], ["Peak outflow", _fmt(g("sdf.peak_outflow_cfs")) + " cfs"],
           ["Peak pool", _fmt(g("sdf.peak_pool_elev_ft"), 2) + " ft"], ["Overtopping depth", _fmt(g("sdf.overtopping_depth_ft"), 2) + " ft"]]
    gate_rows = []
    for st, rep in run.reports.items():
        for c in rep.checks:
            so = run.signoffs.get(c.id)
            gate_rows.append([c.id, c.status.value, c.message[:160],
                              f"{so['decision']} by {so['engineer']} {so['at'][:10]}" if so else ""])
    done = doctor.blocks(run)
    out["appendices"] = [
        ("h3", "Appendix A: Hydrologic and breach analysis summary"),
        ("table", ["Item", "Value"], hyd),
        ("table", ["Scenario", "Method", "hw (ft)", "Vw (ac-ft)", "Avg width (ft)", "tf (hr)", "Peak (cfs)"], bt or [["TBD"] * 7]),
        *([("table", ["Cascade failure", "Where", "Method", "Storage (ac-ft)", "Avg width (ft)", "tf (hr)", "Peak (cfs)"],
            [[c["name"], _where(c), c["method"], _fmt(c["storage_acft"]), _fmt(c["bavg_ft"]), _fmt(c["tf_hr"], 2),
              _fmt(c["peak_cfs"])] for c in g("cascade.dams")])] if g("cascade.dams") else []),
        *road_report.blocks(R.roads if R else []),
        ("p", "Full inputs, intermediate values and references are in calc_record.json."),
        ("h3", "Appendix B: Validation gate report and engineer sign-offs"),
        ("table", ["Check", "Status", "Finding", "Sign-off"], gate_rows),
        ("h3", "Appendix C: Revision record"),
        ("table", ["Revision", "Date", "Description", "By"], [["0", date.today().isoformat(), f"Initial draft (OpenEAP {__version__})", p.project.prepared_by]]),
        ("h3", "Appendix D: Distribution list and resources"),
        ("table", ["Holder", "Organization", "Copies"], [[c.role, c.organization, "1"] for c in p.contacts]),
        ("h3", "Appendix E: Research sources"),
        ("table", ["Fact", "Value", "Source", "Link", "Retrieved"], _source_rows(run) or [["No research log", "", "", "", ""]]),
        ("p", "Project inputs and where each came from (recorded by guided setup):"),
        ("table", ["Input", "Source"], [[k, v[:200]] for k, v in p.input_sources.items() if "#" not in k]
         or [["Not recorded", "Run `openeap setup` to record the source of each input."]]),
        ("h3", "Appendix F: Contact log"),
        ("table", ["Date/time", "Person contacted", "Organization", "Message", "Called by"], [["", "", "", "", ""]] * 6),
        *([("h3", "Appendix G: Changes made after a model run"), *done] if done else []),
    ]
    return out


def _where(c: dict) -> str:
    from .. import cascade as C

    return C.where(c)


def _cascade_blocks(run) -> list[Block]:
    """Other dams on the river: which fail too in the mapped flood and which are taken to hold, and why."""
    from .. import cascade as C

    rows = [r for r in C.rows(run.project, run.evidence()) if r["state"] != "small"]
    if not rows:
        return []
    fails = [r for r in rows if r["state"] == "fails"]
    state = {"fails": "Fails too", "holds": "Taken to hold", "ask": "Not decided yet", "no_data": "Not screened"}
    out: list[Block] = [("h3", "Other dams on the river (cascade failure)")]
    out.append(("p", ("The breach flood is mapped with the failure of " + " and ".join(f"{C.title(r)}, {C.where(r)}" for r in fails)
                      + ". " if fails else "The breach flood is mapped without the failure of any other dam. ")
                + f"Each dam of at least {C.MIN_HEIGHT_FT:g} ft or {C.MIN_STORAGE_ACFT:g} ac-ft was screened with its National "
                "Inventory of Dams record, and the engineer decided on the ones the breach flood would likely overtop."))
    out.append(("table", ["Dam", "Where", "Description", "In this EAP", "Why"],
                [[C.title(r), C.where(r), C.describe(r), state[r["state"]],
                  (f"{r['note']}. " if r.get("note") else "") + C.finding(r, run.project.dam.name)] for r in rows]))
    return out


def _cascade_gates(run, rep: GateReport) -> None:
    """The owners of the dams that fail too have to be called."""
    from .. import cascade as C

    people = " ".join(f"{c.role} {c.organization}" for c in run.project.contacts).lower()
    for r in C.failing(run.project, run.evidence()):
        name = r.get("name") or r["key"]
        if name.lower().removesuffix(" dam") in people or (r.get("owner") and str(r["owner"]).lower() in people):
            continue
        rep.add(f"eap.cascade_contact.{r['key']}", "eap", Status.WARN,
                f"{C.title(r)} is mapped as failing too, but no contact names it. Add its owner or operator"
                + (f" (NID: {r['owner']})" if r.get("owner") else "") + " to the notification contacts, with the dam's name in the "
                "role or organization, so that they are called before the flood arrives.", C.REF, value=name)


MAX_ROWS = 200  # properties listed in the document; the rest are in the CSV


def _impact_blocks(ms: dict) -> list[Block]:
    """The numbered properties of the map sheets: what the flood reaches, and which homes it cuts off."""
    from . import impacts as IP
    from .mapset import case_names

    imp = ms.get("impacts")
    if imp is None:
        return []
    out: list[Block] = [("h3", "Impacted and cut-off properties")]
    scr = imp.screening
    out.append(("p", ("Screening only, from the corridor and not from HEC-RAS results: " if scr else "") + imp.summary() + ". "
                + "A property is impacted when a building on it touches the limit or stands on ground the flood surrounds. "
                + ("A dry building's access is cut off when no open road comes within 150 ft of it (the fire apparatus "
                   "access distance of the International Fire Code, Section 503.1.1): the road is under water, or it no "
                   "longer connects to a road leaving the area. Every road inside the limit counts as closed, bridges "
                   "included, unless the engineer has checked the bridge deck"
                   + (" or lidar shows its ground above the screening water surface. " if scr else ". ")
                   if imp.has_roads else "")
                + "Each property has a numbered outline on the sheets, magenta for impacted and green for cut off. Buildings "
                "are FEMA USA Structures and roads Census TIGER/Line: field verify them. Owner names are not listed."))
    rows = [[str(r["no"]), IP.where(r), "; ".join(r["parcels"]) or "-", _fmt(r["river_mile"], 2),
             f"{r['impacted'] or r['cut_off']} of {r['buildings']}",
             ("Impacted" + (" (surrounded)" if r["surrounded"] == r["impacted"] else "")) if r["status"] == "impacted"
             else f"Access {' / '.join(r['why'])}", "Corridor" if scr else case_names(r["cases"]), r.get("sheets", "")]
            for r in imp.properties[:MAX_ROWS]]
    if rows:
        out.append(("table", ["No.", "Property", "Parcel ID", "River mile", "Buildings", "Effect", "Which flood", "Sheet"], rows))
    if len(imp.properties) > MAX_ROWS:
        out.append(("p", f"{len(imp.properties) - MAX_ROWS} more are in maps/impacted_properties.csv."))
    if imp.review:
        far, edge, gap = (len(imp.to_check(k)) for k in ("driveway", "edge", "gap"))
        out.append(("p", "Dry buildings that may also be cut off, to be checked on the imagery: " + "; ".join(
            ([f"{far} more than 150 ft from any road (a long driveway)"] if far else [])
            + ([f"{edge} whose way out is closed only if the flood reaches its drawn edge"] if edge else [])
            + ([f"{gap} whose only dry way out crosses a gap in the road data"] if gap else []))
            + ". They are the last rows of maps/impacted_properties.csv."))
    return out


def _impact_gates(run, ms: dict, rep: GateReport) -> None:
    imp = ms.get("impacts")
    if imp is None:
        if ms.get("sheets"):
            rep.add("eap.impacted_properties", "eap", Status.INFO,
                    "Impacted and cut-off properties are not outlined: building footprints and roads have not been "
                    "fetched. Look up official sources again (openeap research).")
        return
    n = (imp.count("impacted"), imp.count("access"))
    ref = "FEMA P-64 (2013); FEMA P-946 (2013); access distance: International Fire Code 503.1.1"
    rep.add("eap.impacted_properties", "eap", Status.INFO if imp.screening else Status.SIGNOFF,
            ("In the screening corridor (not a flood limit yet): " if imp.screening else "") + imp.summary()
            + ". Outlined and numbered on the sheets, listed in Section 7 and maps/impacted_properties.csv."
            + ("" if imp.screening else " Check the list against the imagery and in the field."), ref, value=f"{n[0]}:{n[1]}")
    if not imp.has_roads:
        rep.add("eap.access_roads", "eap", Status.WARN, "No road network was fetched, so homes whose road is flooded or "
                "cut off are not identified. Look up official sources again.", "Census TIGER/Line", value="none")
    if imp.review:
        far, edge, gap = (imp.to_check(k) for k in ("driveway", "edge", "gap"))
        at = Counter(r["why"] for r in gap)
        some = lambda rows: "; ".join(  # noqa: E731
            f"RM {r['river_mile']:g} {r['address'] or 'near ' + (r['road'] or 'no named road')}" for r in rows[:5]) + (
            "; ..." if len(rows) > 5 else "")
        rep.add("eap.access_check", "eap", Status.INFO if imp.screening else Status.WARN,
                " ".join(([f"{len(far)} dry buildings are more than 150 ft from any road, and the nearest road is flooded or "
                           f"cut off, or lies across the flood: {some(far)}."] if far else [])
                         + ([f"{len(edge)} dry buildings lose their way out only if the flood reaches its drawn edge "
                             f"(a road or junction just inside it): {some(edge)}."] if edge else [])
                         + ([f"{len(gap)} dry buildings are cut off unless a gap in the road data is really joined: "
                             + "; ".join(f"{w} ({k} buildings)" for w, k in at.most_common(5)) + "."] if gap else []))
                + " Check each on the imagery (layer access_check of the interactive map) and record what you find "
                "(mapping.access_checks in project.yaml: cut_off or not_cut_off at a building"
                + (", road_joins or road_ends at a gap" if gap else "") + ").", ref, value=len(imp.review))
    if imp.uncovered_ac >= 1.0:
        rep.add("eap.impact_coverage", "eap", Status.WARN,
                f"{imp.uncovered_ac:,.0f} acres of the flood lie outside the area where buildings were fetched, so properties "
                "there are missing. OpenEAP looks them up by itself when it makes the maps with an internet connection; build the EAP again.",
                value=imp.uncovered_ac)
    if imp.decks:
        rep.add("eap.bridge_decks", "eap", Status.INFO,
                f"{len(imp.decks)} footprint{'s' if len(imp.decks) > 1 else ''} in the building data {'are' if len(imp.decks) > 1 else 'is'} left out as the deck of a "
                "bridge: a road runs along it from end to end over the river, and no address or people are recorded there. At "
                + "; ".join(f"{y:.5f}, {x:.5f}" for x, y in imp.decks[:5]) + ("; ..." if len(imp.decks) > 5 else "") + " (latitude, longitude).",
                value=len(imp.decks))
    from .mapset import parcels_for

    ev = run.evidence()
    if parcels_for(run)[0] is None:
        st = (ev.first("downstream.parcels_status") if ev is not None else None) or {}
        down = bool(st.get("service")) and st.get("covered") is None
        rep.add("eap.parcels", "eap", Status.WARN if down else Status.INFO,
                "No tax parcels, so buildings are grouped into properties by street address only: a house and its garage can "
                "get two numbers, and the table has no parcel IDs. " + (
                    f"{st['service']} did not answer; it is asked again each time the maps are built." if down else
                    "Give the county's parcel file in guided setup to add them."), value="service down" if down else "none")
    homes = sum(1 for b in imp.structures if b["status"] == "impacted" and str(b.get("occ")).lower() == "residential")
    if homes and not imp.screening and run.project.dam.hazard_class.value == "Low":
        rep.add("eap.impacts_vs_hazard_class", "eap", Status.WARN,
                f"The breach reaches {homes} residential buildings, but the dam is classified Low hazard. Revisit the "
                "classification.", "FEMA P-333", value=homes)


def _source_rows(run) -> list[list]:
    rows = []
    for f in run.evidence().facts:
        v = f.value
        if isinstance(v, list):
            v = f"{len(v)} items"
        elif isinstance(v, dict):
            v = ", ".join(f"{k}: {x}" for k, x in v.items())
        rows.append([f.key, f"{v} {f.units}".strip()[:80], f.source, f.url[:90], f.retrieved[:10]])
    return rows


def _all_known_numbers(run) -> list[float]:
    nums = run.record.numbers()
    pj = run.project.model_dump(mode="json")

    def walk(x):
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            nums.append(float(x))
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(pj)
    return nums


def apply_narrative(run, sections: dict[str, list[Block]], narrative: dict[str, str], rep: GateReport) -> None:
    known = _all_known_numbers(run)
    for sid, text in narrative.items():
        if sid not in sections:
            rep.add(f"eap.narrative.{sid}", "eap", Status.FAIL, f"Narrative given for unknown section '{sid}'.")
            continue
        bad = untraced_numbers(text, known)
        if bad:
            rep.add(f"eap.provenance.{sid}", "eap", Status.FAIL,
                    f"Section '{sid}' narrative contains numbers not found in the calculation record or inputs: "
                    + ", ".join(sorted(set(bad))) + ". Remove them or add the value to the record with its source.",
                    value=";".join(sorted(set(bad))))
            continue
        rep.add(f"eap.provenance.{sid}", "eap", Status.PASS, f"Every number in the '{sid}' narrative traces to the record.")
        paras = [("p", t.strip()) for t in re.split(r"\n\s*\n", text) if t.strip()]
        # replace the leading paragraphs, keep tables, figures and sub-headings
        blocks = sections[sid]
        i = 0
        while i < len(blocks) and blocks[i][0] == "p":
            i += 1
        sections[sid] = paras + blocks[i:]


def check_contacts(run, rep: GateReport) -> None:
    cs = run.project.contacts
    if not cs:
        rep.add("eap.contacts", "eap", Status.FAIL, "No contacts defined; the notification flowcharts cannot be built.")
        return
    for c in cs:
        if c.phone and c.phone.strip() == "911":
            continue
        if not c.phone or not PHONE_RE.search(c.phone):
            rep.add(f"eap.contact.{c.role}", "eap", Status.FAIL, f"Contact '{c.role}' ({c.organization}) has no valid phone number.")
        elif PLACEHOLDER_PHONE.search(c.phone):
            rep.add(f"eap.contact.{c.role}", "eap", Status.WARN,
                    f"Contact '{c.role}' uses a placeholder number ({c.phone}). Replace before distribution.", value=c.phone)
    roles = {c.role for c in cs}
    for c in cs:
        for r in c.notifies:
            if r not in roles:
                rep.add(f"eap.contact_link.{c.role}.{r}", "eap", Status.FAIL, f"'{c.role}' notifies unknown role '{r}'.")
    for lvl in (1, 2, 3):
        tiers = flowchart.tree(cs, lvl)
        if not tiers:
            rep.add(f"eap.flowchart.level{lvl}", "eap", Status.FAIL, f"No contacts for Emergency Level {lvl}.")
        elif lvl == 3 and not any("911" in (c.phone or "") or "911" in c.role for c in cs if 3 in c.levels):
            rep.add("eap.flowchart.level3_911", "eap", Status.FAIL, "The Level 3 flowchart must include 911 / emergency dispatch.")
        else:
            rep.add(f"eap.flowchart.level{lvl}", "eap", Status.PASS,
                    f"Level {lvl} flowchart has {sum(len(t) for t in tiers)} contacts in {len(tiers)} tiers.")


def write_markdown(run, sections: dict[str, list[Block]], path: Path) -> Path:
    d = run.project.dam
    L = [f"# Emergency Action Plan: {d.name}", "", f"**{DISCLAIMER}**", "",
         f"NID ID {d.nid_id or 'TBD'} | Prepared by {run.project.project.prepared_by} | Draft {date.today().isoformat()}", ""]
    for sid, title in SECTIONS:
        L += [f"## {title}", ""]
        for b in sections.get(sid, []):
            if b[0] == "p":
                L += [b[1], ""]
            elif b[0] == "h3":
                L += [f"### {b[1]}", ""]
            elif b[0] == "bullets":
                L += [f"- {x}" for x in b[1]] + [""]
            elif b[0] == "img":
                rel = Path(b[1]).relative_to(path.parent) if Path(b[1]).is_relative_to(path.parent) else b[1]
                L += [f"![{b[2]}]({rel})", "", f"*{b[2]}*", ""]
            elif b[0] == "table":
                L += ["| " + " | ".join(map(str, b[1])) + " |", "|" + "---|" * len(b[1])]
                L += ["| " + " | ".join(str(c).replace("|", "/") for c in r) + " |" for r in b[2]] + [""]
    write_text(path, "\n".join(L))
    return path


def write_docx(run, sections: dict[str, list[Block]], path: Path) -> Path:
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor

    d = run.project.dam
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(10.5)
    doc.add_heading(f"Emergency Action Plan\n{d.name}", 0)
    p = doc.add_paragraph()
    r = p.add_run(DISCLAIMER)
    r.bold = True
    r.font.color.rgb = RGBColor(0xC5, 0x30, 0x30)
    doc.add_paragraph(f"NID ID {d.nid_id or 'TBD'}  |  Prepared by {run.project.project.prepared_by}  |  Draft {date.today().isoformat()}")
    doc.add_page_break()
    for sid, title in SECTIONS:
        doc.add_heading(title, 1)
        for b in sections.get(sid, []):
            if b[0] == "p":
                doc.add_paragraph(b[1])
            elif b[0] == "h3":
                doc.add_heading(b[1], 2)
            elif b[0] == "bullets":
                for x in b[1]:
                    doc.add_paragraph(x, style="List Bullet")
            elif b[0] == "img":
                doc.add_picture(str(b[1]), width=Inches(6.3))
                cap = doc.add_paragraph(b[2])
                cap.runs[0].italic = True
            elif b[0] == "table":
                t = doc.add_table(rows=1, cols=len(b[1]))
                t.style = "Light Grid Accent 1"
                for i, h in enumerate(b[1]):
                    t.rows[0].cells[i].text = str(h)
                for row in b[2]:
                    cells = t.add_row().cells
                    for i, v in enumerate(row):
                        cells[i].text = str(v)
                doc.add_paragraph()
        if sid in ("flowcharts", "maps"):
            doc.add_page_break()
    doc.save(path)
    return path


def build_eap(run, rep: GateReport, narrative: dict[str, str]) -> dict[str, Path]:
    check_contacts(run, rep)
    sections = default_sections(run)
    apply_narrative(run, sections, narrative, rep)
    missing = [sid for sid, _ in SECTIONS if not sections.get(sid)]
    if missing:
        rep.add("eap.sections", "eap", Status.FAIL, "Missing FEMA P-64 sections: " + ", ".join(missing), "FEMA P-64 (2013)")
    else:
        rep.add("eap.sections", "eap", Status.PASS, f"All {len(SECTIONS)} FEMA P-64 basic elements are present.", "FEMA P-64 (2013)")
    ms = run.cache.get("maps") or {}
    R = run.cache.get("ras")
    from .scenarios import rule_for, scenario as scen

    rule = rule_for(run.project)
    n = sum(1 for s in ms.get("sheets", []) if s.kind == "detail")
    for sid in rule.required:
        ok = (R is not None and sid in R.inundation and sid in (ms.get("limits") or []) and not ms.get("is_screening")
              and bool((ms.get("set") or {}).get("pdf")))
        rep.add(f"eap.map.{sid}", "eap", Status.PASS if ok else Status.FAIL,
                f"{scen(sid)['label']} limit (required by {rule.source.split(',')[0]}) "
                + (f"drawn from the imported HEC-RAS limit on the index and {n} detail sheets." if ok else
                   "is missing: " + (f"no HEC-RAS limit imported (inundation_{sid}.geojson)." if R is None or sid not in R.inundation else
                                     "the map sheets could not be made. The reason is in the map problems below.")), rule.source)
    _impact_gates(run, ms, rep)
    _cascade_gates(run, rep)
    for i, pr in enumerate(ms.get("problems", [])[:5]):
        rep.add(f"eap.map_problem_{i + 1}", "eap", Status.WARN, pr)
    # upstream gates must be open for the EAP to be final
    for st in ("research", "intake", "hydrology", "breach", "hydraulics"):
        r = run.reports.get(st)
        if not r or not r.is_open(run.signoffs):
            rep.add(f"eap.upstream.{st}", "eap", Status.FAIL, f"The {st} gate is not open; the EAP is built on unapproved inputs.")
    rep.add("eap.pe_approval", "eap", Status.SIGNOFF,
            "Professional Engineer review and approval of the complete draft EAP.")
    progress.of(run.say).start("eap_document")
    md = write_markdown(run, sections, run.outdir / "EAP_draft.md")
    dx = write_docx(run, sections, run.outdir / "EAP_draft.docx")
    run.cache["eap_files"] = {"markdown": md, "docx": dx}
    return run.cache["eap_files"]


def _whose_results(R) -> str:
    return "OpenEAP's own HEC-RAS runs" if R is not None and R.meta.get("run_by") == "OpenEAP" else "the engineer-supplied HEC-RAS results"


def _how_drawn(R) -> str:
    """How the limits come from the model, where OpenEAP ran it."""
    if R is None or R.meta.get("run_by") != "OpenEAP":
        return ""
    if R.meta.get("method") == "1d":
        return ("The model is one-dimensional: HEC-RAS gives the highest water at cross sections, and the limit follows the lidar ground at the levels "
                "in between. Up a side valley it is drawn at the level of the river beside it, which is on the safe side where the flood passes quickly. ")
    return "The model is two-dimensional: HEC-RAS gives the highest water in each cell of a mesh over the valley, and the limit follows the lidar ground. "


def _section_blocks(ms: dict) -> list[tuple]:
    """The flood of each breach at whole river miles (every cross section of the results is in the GIS layer)."""
    from .sheets import hmm

    secs = [x for x in ms.get("sections") or [] if abs(x["river_mile"] - round(x["river_mile"])) < 0.011]
    if len(secs) < 3:
        secs = ms.get("sections") or []
    out: list[tuple] = []
    for sid, name in (ms.get("section_names") or {}).items():
        got = [(x["river_mile"], x["cases"][sid]) for x in secs if sid in x["cases"]]
        if not got:
            continue
        rise, stay = (any(c.get(k) is not None for _, c in got) for k in ("rise_ft", "duration_hr"))
        out.append(("p", f"{name} breach down the valley, times from the start of the breach"
                         + (". Rise is above the same flood with the dam intact" if rise else "")
                         + (". Hours up is how long the water stays 1 ft above its level before the breach flood (a dash: longer than the run)" if stay else "") + "."))
        out.append(("table", ["River mile", "Arrival (h:mm)", "Peak (h:mm)", f"Highest water (ft, {secs[0]['datum']})", "Depth (ft)",
                              *(["Rise (ft)"] if rise else []), "Peak flow (cfs)", *(["Hours up"] if stay else [])],
                    [[f"{rm:g}", hmm(c["arrival_hr"]), hmm(c["peak_hr"]), _fmt(c["peak_wse_ft"], 1), _fmt(c["max_depth_ft"], 1),
                      *([_fmt(c.get("rise_ft"), 1)] if rise else []), _fmt(c["peak_flow_cfs"]),
                      *(["-" if c["duration_hr"] is None else _fmt(c["duration_hr"], 1)] if stay else [])] for rm, c in got]))
    return out


def _times(row: dict) -> list[str]:
    """Arrival and peak in h:mm, or "not reached" where the water stays within the limit's 0.1 ft definition."""
    from .sheets import REACHED_FT, hmm

    dep = row.get("max_depth_ft")
    if dep is not None and dep <= REACHED_FT:
        return ["not reached", "not reached"]
    return [hmm(row.get("arrival_hr")), hmm(row.get("peak_hr"))]
