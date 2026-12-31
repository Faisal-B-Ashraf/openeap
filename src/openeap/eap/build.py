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
  8 Appendices (breach analysis, what the checks found and the sign-offs, revision record, distribution, logs)
"""

from __future__ import annotations

import os
import re
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any, Sequence

from .. import DISCLAIMER, __version__, breach, progress
from ..data.nid import owners, stream_name
from ..gates import GateReport, Status, mark
from ..hec import longer, other_dams_results, road_report
from ..plain import figures, outside, write_text
from ..research import gaps, low_places, same_reservoir
from . import flowchart, word_file, words, writer
from .provenance import PHONE_RE, untraced_numbers

Block = tuple  # ("p", text) | ("h3", text) | ("table", headers, rows) | ("form", headers, rows to be filled in by hand) | ("img", path, caption) | ("bullets", [..])

FRONT = ("signatures", "EAP Signatures")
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

NEW_PAGE = {"flowcharts", "purpose", "response", "maps", "appendices"}

PLACEHOLDER_PHONE = re.compile(r"555-01\d\d")


def _fmt(v: Any, nd: int = 0) -> str:
    if v is None:
        return "TBD"
    if isinstance(v, (int, float)):
        return f"{v:,.{nd}f}"
    return str(v)


def _held(run, level: float, name: str) -> str:
    """The storage at a level as the flood is computed with it, and the record's where that is another number."""
    from ..research.reservoir import by_lidar
    from ..volumes import guessed

    used, on_record = float(run.reservoir().elev_storage(level)), getattr(run.project.dam, name)
    if guessed(run.project.input_sources, name):
        return f"{_fmt(used)} ac-ft (an estimate: no record gives it)"
    if by_lidar(run.project.input_sources, name):
        return f"{_fmt(used)} ac-ft, measured in the lidar; none on record"
    if abs(used - on_record) <= 0.02 * on_record:
        return f"{_fmt(on_record)} ac-ft"
    return f"{_fmt(used)} ac-ft, as the flood is computed; {f'{_fmt(on_record)} ac-ft' if on_record else 'none'} on record"


def _lake(run) -> str:
    """The lake's area: the record's, and the lidar's where that is another number."""
    from ..research.reservoir import acres

    d = run.project.dam
    seen = acres(run.evidence(), d, run.project.datum_offset_ft)
    if d.surface_area_acres is None:
        return f"{figures(seen)} acres in the lidar" if seen else "not known"
    if seen is None or abs(seen / d.surface_area_acres - 1) <= 0.1:
        return f"{_fmt(d.surface_area_acres)} acres"
    return f"{figures(seen)} acres in the lidar; {figures(d.surface_area_acres)} acres on record"


def _outlet(o, top: float) -> str:
    """A spillway's crest and length, and which of them no record gives."""
    from ..intake import worked_out

    what, flow = worked_out(o, top)
    by = f"estimated from the largest discharge on record, {flow:,.0f} cfs"
    if o.flow_at_top_cfs:
        return f"crest {o.crest_elev_ft:.1f} ft, lets out {o.flow_at_top_cfs:,.0f} cfs with the water at the top of the dam"
    return f"crest {o.crest_elev_ft:.1f} ft{f' ({by})' if what == 'crest' else ''}, length {o.length_ft:.0f} ft{f' (both {by})' if what == 'crest and length' else ''}"


def _place(d) -> str:
    where = ", ".join(x for x in (f"{d.county} County" if d.county else "", d.state or "") if x)
    at = f"{abs(d.latitude):.4f}°\u00a0{'N' if d.latitude >= 0 else 'S'}, {abs(d.longitude):.4f}°\u00a0{'E' if d.longitude >= 0 else 'W'}"
    return f"{where} ({at})" if where else at


def default_sections(run) -> dict[str, list[Block]]:
    p, d, rec = run.project, run.project.dam, run.record
    g = rec.get
    out: dict[str, list[Block]] = {}
    figs = run.outdir / "figures"
    figs.mkdir(exist_ok=True)

    out["signatures"] = words.signatures(p)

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
        ["Dam name", d.name], ["NID ID", d.nid_id or "TBD"], ["Owner", "; ".join(owners(d.owner)) or "TBD"],
        ["Location", _place(d)],
        ["Stream", stream_name(d.river) or "TBD"], ["Year completed", d.year_completed or "TBD"],
        ["Dam type", d.dam_type.replace("_", " ")], ["Hazard potential classification", d.hazard_class.value],
        ["Dam height", f"{_fmt(d.height_ft)} ft"], ["Crest length", f"{_fmt(d.crest_length_ft)} ft"],
        ["Crest elevation (project datum)", f"{_fmt(d.crest, 1)} ft"],
        ["Normal pool elevation (project datum)", f"{_fmt(d.normal_pool_elev_ft, 1)} ft{'' if run.reservoir().normal_pool_given else ' (an estimate: no record gives it)'}"],
        ["Normal storage", _held(run, d.normal_pool_elev_ft, "normal_storage_acft")], ["Storage at top of dam", _held(run, d.crest, "max_storage_acft")],
        ["Surface area at normal pool", _lake(run)],
        ["Drainage area", f"{_fmt(d.drainage_area_sqmi, 1)} sq mi"],
    ]
    for o in d.outlets:
        rows.append([f"Outlet: {o.name}", _outlet(o, d.crest)])
    past = words.past_the_model(run)
    ds_rows = [[s.name, s.kind, _fmt(s.river_mile, 2), "; ".join(x for x in (s.note, past.get(s.name)) if x)] for s in p.downstream]
    out["project"] = [
        ("p", f"{d.name} is a {d.hazard_class.value.lower()} hazard {d.dam_type.replace('_', ' ')} dam {words.on_stream(d.river)}."),
        ("table", ["Item", "Value"], rows),
        ("h3", "Downstream area"),
        ("p", "Locations used to report flood-wave arrival times and depths (Section 7):"),
        ("table", ["Location", "Type", "River mile below dam", "Notes"], ds_rows or [["None listed", "", "", ""]]),
        *([("p", f"This list is not complete: {lost}. Look the dam up again before anybody relies on this plan.")] if (lost := gaps.places_missing(run.evidence())) else []),
    ]

    # 4 response process
    level_rows = [
        words.reservoir_levels(d)[0],
        *words.signs_of_trouble(d.dam_type),
        ["Security threat", "Verified threat", "Damage from sabotage or vandalism", "Damage threatening dam integrity"],
    ]
    breach_rows, peaks = [], words.peaks_at_dam(run.cache.get("ras"))
    for sid in ("sunny_day", "sdf"):
        if g(f"breach.{sid}.label"):
            breach_rows.append([g(f"breach.{sid}.label"), f"{_fmt(peaks[sid])} cfs" if sid in peaks else f"{_fmt(g(f'breach.{sid}.peak_outflow_cfs'))} cfs (quick estimate)",
                                f"{(m := _fmt(60 * (g(f'breach.{sid}.selected_tf_hr') or 0)))} minute{'' if m == '1' else 's'}"])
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
              "at a seepage exit, and keep observers at the dam. If the dam fails, expect this:"),
        ("table", ["Failure", "Largest flow at the dam", "From the first breach until it is fully open"], breach_rows or [["TBD", "", ""]]),
        ("h3", "Step 4: Termination and follow-up"),
        ("p", "Emergency management authorities terminate the emergency response. The dam owner terminates EAP "
              "operations at the dam, documents the event, and arranges an inspection by a qualified engineer before "
              "returning the reservoir to normal operation. Review and update this EAP after every activation."),
    ]

    # 5 responsibilities
    out["responsibilities"] = [
        ("p", "Who does what under this EAP (after FEMA P-64, General Responsibilities):"),
        ("table", ["Who", "Responsibility"], [list(r) for r in words.ROLES]),
        ("p", "The people and offices on the flowcharts:"),
        ("table", ["Role", "Organization", "Responsibility"], [
            [c.role, c.organization,
             "Detect and evaluate conditions, declare the emergency level, notify per flowchart, take actions at the dam"
             if i == 0 else "Receive notification, warn and evacuate the public, coordinate response"
             if "911" in c.role or "Emergency" in c.role else "Receive notification and act per agency procedures"]
            for i, c in enumerate(p.contacts)] or [["None entered yet", "", ""]]),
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
            ms = {"problems": [f"The map sheets could not be made. {outside(e) or f'{type(e).__name__}: {e}'}"], "sheets": [], "is_screening": True}
        run.cache["maps"] = ms
    from ..expert import doctor
    from ..research import reservoir
    from .scenarios import rule_for, scenario as scen

    rule = rule_for(p)
    det = [s for s in ms.get("sheets", []) if s.kind == "detail"]
    blocks = [("p", f"The limits this EAP maps are set by {rule.name} for a {rule.class_name} dam: "
                    + "; ".join(scen(x)["label"] for x in rule.required) + f" ({rule.source}; "
                    + " ".join(rule.ref.split()).rstrip(". ") + ")." + (f" {rule.merge}" if rule.merge else "")),
              ("p", "This draft has no maps yet. " + " ".join(ms.get("problems") or [])) if not ms.get("sheets") else
              ("p", f"Each limit is the ground where the maximum depth in {_whose_results(R)} is over "
                    "0.1 ft, drawn as its own line on one map set. " + _how_drawn(R) + "Arrival is when the water rises 1 ft above the "
                    "dam-intact run at the same time, and not only because the storm's flood comes a few minutes sooner (for the sunny-day failure: above the river's level before it), measured from the start of the "
                    "breach and rounded to 5 minutes (FEMA P-946, "
                    "Section 11.3.2.5). Structures inside a breach limit are marked as impacted. The map set is an "
                    f"index sheet and {len(det)} detail sheets on 11 x 17 paper, each at its own scale"
                    + (f" (1 in = {min(s.scale for s in det):,} to {max(s.scale for s in det):,} ft)" if det else "")
                    + ": maps/" + (ms.get("set") or {}).get("pdf", Path("inundation_maps.pdf")).name
                    + ", with the limits as shapefiles (maps/gis), the GIS layers, an interactive map and a QGIS "
                    "project in the same folder.")]
    if ms.get("is_screening") and ms.get("sheets"):
        blocks.append(("p", "HEC-RAS results are not imported yet, so these sheets show the research stage's screening "
                            "corridor, which is wider than the breach flood. They are not inundation maps."))
    elif R is not None and ms.get("sheets") and (said := words.validated(run)):
        blocks.append(("p", said))
    for nt in ms.get("notes") or []:
        blocks.append(("p", f"Note: {nt}."))
    far = None if ms.get("is_screening") else words.how_far(ms)
    if far:
        blocks.append(("p", far))
    if R is not None and not ms.get("is_screening") and (rise := longer.rises(R.scenarios)):
        blocks.append(("p", f"The incremental rise is how much higher the design flood gets because the dam fails: the highest water with the failure, less that of the same flood with the dam intact. {longer.falls(rise)} "
                            f"{longer.RULE}"))
    blocks += _cascade_blocks(run) + _same_reservoir_blocks(run) + _low_place_blocks(run)
    for fp in (ms.get("set") or {}).get("images", []):
        blocks.append(("img", fp, "Index sheet" if fp.stem.endswith("index") else "Sheet " + fp.stem[-2:].lstrip("0")))
    blocks += [] if ms.get("is_screening") else _two_ways(R) + _at_places(R, rule.all, list(words.past_the_model(run)))
    blocks += _section_blocks(ms)
    blocks += _impact_blocks(run, ms)
    if det:
        blocks.append(("table", ["Sheet", "River miles", "Scale (1 in =)", "Why this scale"],
                       [[str(s.number), s.miles, f"{s.scale:,} ft", s.why] for s in det]))
    out["maps"] = blocks

    # 8 appendices
    bt = []
    for sid in ("sunny_day", "sdf"):
        if not g(f"breach.{sid}.selected_method"):
            continue
        method = g(f"breach.{sid}.selected_method")
        bt.append([g(f"breach.{sid}.label"), breach.NAMES.get(method, method), _fmt(g(f"breach.{sid}.hw_ft"), 1),
                   _fmt(g(f"breach.{sid}.vw_acft")), _fmt(g(f"breach.{sid}.selected_bavg_ft")),
                   _fmt(g(f"breach.{sid}.selected_tf_hr"), 2), _fmt(g(f"breach.{sid}.peak_outflow_cfs")), *([_fmt(peaks.get(sid))] if peaks else [])])
    by = run.record.values.get("sdf.peak_inflow_cfs", {}).get("method", "")
    hyd = [["Spillway design flood", g("sdf.requirement")], ["Design storm", g("sdf.storm")], ["Flood computed with", by if by.startswith("HEC-HMS") else "OpenEAP's own calculation"],
           *([["Peak inflow taken from", words.input_source(p.input_sources.get("hydrology.sdf_peak_cfs") or "a study that the project doesn't name")]] if p.hydrology.sdf_peak_cfs else []),
           ["Peak inflow", _fmt(g("sdf.peak_inflow_cfs")) + " cfs"], ["Peak outflow", _fmt(g("sdf.peak_outflow_cfs")) + " cfs"],
           ["Peak pool", _fmt(g("sdf.peak_pool_elev_ft"), 2) + " ft"], ["Overtopping depth", _fmt(g("sdf.overtopping_depth_ft"), 2) + " ft"]]
    done = doctor.blocks(run)
    out["appendices"] = [
        ("h3", "Appendix A: Hydrologic and breach analysis summary"),
        ("table", ["Item", "Value"], hyd),
        ("table", ["Breach", "Its size by", "Water over its bottom (ft)", "Water behind it (ac-ft)", "Average width (ft)", "Time to open (hr)", f"{'Peak, quick estimate' if peaks else 'Peak'} (cfs)",
                   *(["Peak, HEC-RAS (cfs)"] if peaks else [])], bt or [["TBD"] * (7 + bool(peaks))]),
        *([("table", ["Other dam that fails too", "Where", "Its breach by", "Water behind it (ac-ft)", "Average width (ft)", "Time to open (hr)", "Peak, quick estimate (cfs)"],
            [[c["name"], _where(c), breach.NAMES.get(c["method"], c["method"]), _fmt(c["storage_acft"]), _fmt(c["bavg_ft"]), _fmt(c["tf_hr"], 2),
              _fmt(c["peak_cfs"])] for c in g("cascade.dams")])] if g("cascade.dams") else []),
        *([("p", "The HEC-RAS model behind the maps:"), ("table", ["Setting", "Value"], model)] if (model := words.model_rows(run)) else []),
        *words.against_fema(run),
        *road_report.blocks(road_report.on_the_map(R.roads, p.downstream) if R else [], p.datum_offset_ft),
        ("p", "Full inputs, intermediate values and references are in calc_record.json."),
        ("h3", "Appendix B: What the checks found, and the engineer's sign-offs"),
        *words.checked(run),
        ("h3", "Appendix C: Revision record"),
        ("table", ["Revision", "Date", "Description", "By"], [["0", date.today().isoformat(), f"Initial draft (OpenEAP {__version__})", p.project.prepared_by]]),
        ("p", "Reviews of this plan, at least once a year:"),
        ("form", ["Date", "Reviewed by", "What was changed", "Next review"], [[""] * 4] * 4),
        ("h3", "Appendix D: Distribution list and resources"),
        ("table", ["Copy", "Holder", "Organization"], [[str(i), c.role, c.organization] for i, c in enumerate(p.contacts, 1)] or [["1", "TBD", ""]]),
        ("p", "Where the notification flowcharts are posted:"),
        ("form", ["Place", "Posted by", "Date"], [[""] * 3] * 3),
        ("p", "Supplies and equipment for an emergency, and where they are:"),
        ("form", ["What", "Where it is", "Who to call for it"], [[x, "", ""] for x in ("Sandbags", "Riprap and gravel", "Lighting and generator", "Excavator with driver", "")]),
        ("h3", "Appendix E: Research sources"),
        ("table", ["Fact", "Value", "Source", "Retrieved"], words.source_rows(reservoir.facts(run)) or [["No research log", "", "", ""]]),
        ("p", "Project inputs and where each came from (recorded by guided setup):"),
        ("table", ["Input", "Source"], [[words.fact_name(k), words.input_source(v)] for k, v in p.input_sources.items() if "#" not in k]
         or [["Not recorded", "Run `openeap setup` to record the source of each input."]]),
        ("h3", "Appendix F: Contact log"),
        ("form", ["Date/time", "Person contacted", "Organization", "Message", "Called by"], [[""] * 5] * 9),
        ("p", "What was seen and done at the dam:"),
        ("form", ["Date/time", "What was seen or done", "Emergency level", "Noted by"], [[""] * 4] * 9),
        *([("h3", "Appendix G: Changes made after a model run"), *done] if done else []),
    ]
    return out


def _where(c: dict) -> str:
    from .. import cascade as C

    return C.where(c)


def _cascade_blocks(run) -> list[Block]:
    """Other dams on the river: which fail too in the mapped flood and which are taken to hold, and why."""
    from .. import cascade as C

    rows, ev = [r for r in C.rows(run.project, run.evidence()) if r["state"] != "small"], run.evidence()
    unknown = [("p", "Whether another dam on the river could fail together with this one is not known: the look-up of the other dams failed. The maps leave such a failure out.")] if (
        gaps.why(ev, "watershed.cascade_upstream") or gaps.why(ev, "watershed.cascade_downstream")) else []
    if not rows:
        return [("h3", "Other dams on the river (cascade failure)"), *unknown] if unknown else []
    fails = [r for r in rows if r["state"] == "fails"]
    R = run.cache.get("ras")
    ran = R.other_dams if R is not None else []
    state = {"fails": "Fails too", "holds": "Taken to hold", "ask": "Not decided yet", "no_data": "Not screened"}
    few = C.together(run.project, ev)
    small = few["rows"] if few and len(few["rows"]) > 3 else []  # a line each: 27 dams above a lake in Iowa filled page after page with the same reason
    listed = [r for r in rows if all(r["key"] != x["key"] for x in small)]
    out: list[Block] = [("h3", "Other dams on the river (cascade failure)")]
    out.append(("p", ("The breach flood is mapped with the failure of " + " and ".join(f"{C.title(r)}, {C.where(r)}" for r in fails)
                      + ". " if fails else "The breach flood is mapped without the failure of any other dam. ")
                + f"Each dam of at least {C.MIN_HEIGHT_FT:g} ft or {C.MIN_STORAGE_ACFT:g} ac-ft was screened with its National "
                f"Inventory of Dams record, and the engineer {'has to decide' if any(r['state'] == 'ask' for r in rows) else 'decided'} on the ones the breach flood would likely overtop."))
    main = run.project.dam.name
    if listed:
        out.append(("table", ["Dam", "Where", "Description", "In this EAP", "Why"],
                    [[C.title(r), C.where(r), C.describe(r), state[r["state"]], (f"{r['note']}. " if r.get("note") else "") + C.finding(r, main)] for r in listed]))
    if small:
        out.append(("p", f"{len(small)} dams upstream are taken to hold, because each one alone holds less than {100 * C.MIN_EFFECT:g}% of the water behind {main}. Together they hold {few['acft']:,} ac-ft, {few['pct']}% of it."
                    + (" One storm falls on all of them, so several can fail at about the same time. The maps leave that out." if few["matters"] else "")))
        out.append(("table", ["Dam", "Where", "Description"], [[C.title(r), C.where(r), C.describe(r)] for r in small]))
    if ran:
        name = {r["key"]: C.title(r) for r in rows}
        out.append(("p", "What the HEC-RAS runs show there. " + " ".join(f"{name.get(k, k)}: {other_dams_results.told(ran, k, main)}" for k in dict.fromkeys(r["key"] for r in ran))))
    return out + unknown


def _same_reservoir_blocks(run) -> list[Block]:
    """Other dams and dikes that hold the same reservoir. The maps leave their failure out."""
    v = run.evidence().first(same_reservoir.FACT)
    text = same_reservoir.left_out(v, run.project.dam.name) if v else ""
    return [("h3", "Other dams and dikes at the same reservoir"), ("p", text)] if text else []


def _low_place_blocks(run) -> list[Block]:
    """Low places in the reservoir's rim that the design flood runs over. The maps don't show where that water goes."""
    d, ev, pool = run.project.dam, run.evidence(), run.record.get("sdf.peak_pool_elev_ft")
    ways = low_places.reached(ev, d, run.project.datum_offset_ft, float(pool)) if pool is not None else []
    return [("h3", "Water that leaves the reservoir away from the dam"), ("p", low_places.left_out(ways, d, float(pool), ev.first(same_reservoir.FACT)))] if ways else []


def _cascade_gates(run, rep: GateReport) -> None:
    """The owners of the dams that fail too have to be called."""
    from .. import cascade as C

    people = " ".join(f"{c.role} {c.organization}" for c in run.project.contacts).lower()
    for r in C.failing(run.project, run.evidence()):
        name = r.get("name") or r["key"]
        if name.lower().removesuffix(" dam") in people or any(x.lower() in people for x in owners(r.get("owner"))):
            continue
        rep.add(f"eap.cascade_contact.{r['key']}", "eap", Status.WARN,
                f"{C.title(r)} is mapped as failing too, but no contact names it. Add its owner or operator"
                + (f" (NID: {r['owner']})" if r.get("owner") else "") + " to the notification contacts, with the dam's name in the "
                "role or organization, so that they are called before the flood arrives.", C.REF, value=name)


MAX_ROWS = 200  # properties listed in the document; the rest are in the CSV


HOMES_UNKNOWN = "Nobody knows yet which homes the flood reaches or cuts off, because the look-up of the buildings and roads around it failed."


def _impact_blocks(run, ms: dict) -> list[Block]:
    """The numbered properties of the map sheets: what the flood reaches, and which homes it cuts off."""
    from . import impacts as IP
    from .mapset import case_names

    imp = ms.get("impacts")
    if imp is None and gaps.homes_missing(run.evidence()):
        return [("h3", "Impacted and cut-off properties"), ("p", f"{HOMES_UNKNOWN} Look the dam up again before anybody relies on this plan.")]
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
        if gaps.homes_missing(run.evidence()):
            rep.add("eap.impacted_properties", "eap", Status.WARN, f"{HOMES_UNKNOWN} {gaps.AGAIN}", value="look-up failed")
        elif ms.get("sheets"):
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


def check_levels(run, rep: GateReport) -> None:
    """The reservoir levels that set off each emergency level are the engineer's to confirm: people are called, or not called, by them."""
    _, text, value = words.reservoir_levels(run.project.dam)
    rep.add("eap.levels", "eap", Status.SIGNOFF, text, "FEMA P-64 (2013)", value=value)


def check_contacts(run, rep: GateReport) -> None:
    cs = run.project.contacts
    if not cs:
        rep.add("eap.contacts", "eap", Status.FAIL, "No contacts defined, so the notification flowcharts cannot be built. Enter who has to be called in guided setup, under Notification contacts.")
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
    for sid, title in (FRONT, *SECTIONS):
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
            elif b[0] in ("table", "form"):
                L += ["| " + " | ".join(map(str, b[1])) + " |", "|" + "---|" * len(b[1])]
                L += ["| " + " | ".join(str(c).replace("|", "/") for c in r) + " |" for r in b[2]] + [""]
    write_text(path, "\n".join(L))
    return path


def write_docx(run, sections: dict[str, list[Block]], path: Path) -> Path:
    d, meta = run.project.dam, run.project.project
    state = f"0, draft of {date.today().isoformat()}"
    facts = [["Dam", d.name], ["Number in the National Inventory of Dams", d.nid_id or "TBD"], ["Stream", stream_name(d.river) or "TBD"], ["Location", _place(d)], ["Owner", "; ".join(owners(d.owner)) or "TBD"],
             ["Hazard potential classification", d.hazard_class.value], ["Prepared by", meta.prepared_by], ["Professional Engineer of record", meta.pe_of_record or "to be named"], ["Revision", state],
             ["Copy number and holder", ""]]
    parts = [(title, sections.get(sid) or [], sid in NEW_PAGE) for sid, title in (FRONT, *SECTIONS)]
    return word_file.write(parts, path, f"Emergency Action Plan\n{d.name}", DISCLAIMER, facts, f"{d.name}" + (f" ({d.nid_id})" if d.nid_id else "") + f"  |  Emergency Action Plan  |  Revision {state}", meta.prepared_by)


def write_draft(run, sections: dict[str, list[Block]]) -> tuple[Path, str]:
    """The Word file, and what to say about the last one. People go on writing in it, or still have it open: it keeps its place or gets a name of its own, and nothing they wrote is lost."""
    path = run.outdir / "EAP_draft.docx"
    try:
        said = ""
        if word_file.changed(path):
            kept = path.with_name(f"EAP_draft_changed_{datetime.fromtimestamp(path.stat().st_mtime):%Y-%m-%d_%H%M}.docx")
            os.replace(path, kept)
            said = f"Somebody has changed the last draft. That version is kept as {kept.name}, and the new {path.name} does not have those changes."
        return write_docx(run, sections, path), said
    except PermissionError:
        new = path.with_name(f"EAP_draft_{datetime.now():%Y-%m-%d_%H%M}.docx")
        return write_docx(run, sections, new), f"Another program has {path.name} open, probably Word. So the new draft is {new.name}, beside it, and the open one is the older one."


def _mark_of(run, sections: dict[str, list[Block]]) -> str:
    """The mark of the draft, for its approval: its text, and what stands only in its pictures (whom the flowcharts call, the floods that the maps show). What changes from day to day or with every
    decision doesn't count: the list of the decisions themselves, the date of the revision and where the pictures lie."""
    decisions, R = words.checked(run), run.cache.get("ras")
    text = [[sid, b[0], *((Path(x).name if b[0] == "img" and i == 0 else x) for i, x in enumerate(b[1:]))] for sid, blocks in sections.items() for b in blocks
            if b not in decisions and not (b[0] == "table" and b[1][0] == "Revision")]
    return mark([text, [c.model_dump() for c in run.project.contacts], R.scenarios if R else None])


def build_eap(run, rep: GateReport, narrative: dict[str, str]) -> dict[str, Path]:
    check_contacts(run, rep)
    check_levels(run, rep)
    sections = default_sections(run)
    apply_narrative(run, sections, narrative, rep)
    if said := writer.put_in(run, sections, _all_known_numbers(run), narrative):
        rep.add("eap.writer", "eap", Status.WARN, said, value=writer.kept_mark(run))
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
    rep.add("eap.pe_approval", "eap", Status.SIGNOFF, "Approve the complete draft EAP, as the Professional Engineer who has reviewed it.", value={"draft": _mark_of(run, sections)})
    progress.of(run.say).start("eap_document")
    md = write_markdown(run, sections, run.outdir / "EAP_draft.md")
    dx, said = write_draft(run, sections)
    if said:
        rep.add("eap.last_draft", "eap", Status.INFO, said)
    run.cache["eap_files"], run.cache["eap_said"] = {"markdown": md, "docx": dx}, said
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
                         + (". Rise is the incremental rise, above the same flood with the dam intact" if rise else "")
                         + (". Hours up is how long the water stays 1 ft above its level before the breach flood" if stay else "")
                         + (". A dash under Arrival: the failure raises the water there by less than 1 ft" if any(c["arrival_hr"] is None and c["max_depth_ft"] != 0 for _, c in got) else "")
                         + (". A dash under Peak: the water still crept up there when the run ended" if any(c["peak_hr"] is None and c["max_depth_ft"] != 0 for _, c in got) else "")
                         + (". A dash under Hours up where the flood arrives: longer than the run" if stay and any(c["duration_hr"] is None and c["arrival_hr"] is not None for _, c in got) else "") + "."))
        out.append(("table", ["River mile", "Arrival (h:mm)", "Peak (h:mm)", f"Highest water (ft, {secs[0]['datum']})", "Depth (ft)",
                              *(["Rise (ft)"] if rise else []), "Peak flow (cfs)", *(["Hours up"] if stay else [])],
                    [[f"{rm:g}", hmm(c["arrival_hr"]), hmm(c["peak_hr"]), *(["-", "dry"] if c["max_depth_ft"] == 0 else [_fmt(c["peak_wse_ft"], 1), _fmt(c["max_depth_ft"], 1)]),
                      *(["-" if c["max_depth_ft"] == 0 else _fmt(c.get("rise_ft"), 1)] if rise else []), _fmt(c["peak_flow_cfs"]),
                      *(["-" if c["duration_hr"] is None else _fmt(c["duration_hr"], 1)] if stay else [])] for rm, c in got]))
    return out


def _two_ways(R) -> list[tuple]:
    """What a reader of the tables has to know where every flood was computed with the roads blocked and with them open (hec/road_results.join): the times then jump from place to place."""
    if R is None or not any(isinstance(s, dict) and s.get("runs") for s in (R.meta.get("summary") or {}).values()):
        return []
    return [("p", "HEC-RAS computed every flood twice, with the roads blocked and with them open. Each row of these tables takes the worse of the two at that place: the deeper water, the larger flow, the earlier arrival. "
                  "So the times of two neighboring places can come from different runs.")]


def _at_places(R, sids: list[str], past: Sequence[str] = ()) -> list[tuple]:
    """A table for each flood: how deep the water stands at the places below the dam, and when it comes there. past: the places further down than the model goes."""
    from .scenarios import scenario as scen
    from .sections import creeping

    blocks: list[tuple] = []
    starred = False
    every = {r["structure"]: r for r in (R.structures if R else []) if r["scenario"] in sids}
    for sid in sids:
        rows = {r["structure"]: r for r in (R.structures if R else []) if r["scenario"] == sid}
        if not rows:
            continue
        intact = "no_breach" in sid  # nothing arrives there: the arrival is counted against this very flood
        table = [[k + (" *" if v.get("over") in ("ground", "streambed") else ""), _fmt(v.get("river_mile"), 2), _fmt(v.get("max_depth_ft"), 1), *_times({**v, "peak_hr": None} if creeping(R, sid, v) else v)[intact:]] for k, v in rows.items()]
        late, before = not intact and any(r[3] == "-" for r in table), any(x.startswith("-") and len(x) > 1 for r in table for x in r[3:])
        blocks.append(("p", f"{scen(sid)['label']}: critical locations ({'times on the same clock as the breach run, for comparison' if intact else 'times from the start of the breach'})."
                       + (f" A dash: the failure raises the water there by less than 1 ft{'' if sid == 'sunny_day' else ' over the same flood without a failure'}." if late else "")
                       + (" A minus sign: before the breach begins." if before else "")))
        blocks.append(("table", ["Location", "River mile", "Max depth (ft)", *([] if intact else ["Arrival (h:mm)"]), "Peak (h:mm)"], table))
        if not starred and any(r[0].endswith(" *") for r in table):
            starred = True
            blocks.append(("p", f"* Depth over the {'ground' if any(v.get('over') == 'ground' for v in rows.values()) else 'streambed'} where the road crosses the stream, not over the road. The road's own level is not known there: the lidar shows no bank of its own, because it crosses on a bridge, lies on the valley floor "
                                "or runs close beside another road, a railroad or a dam. "
                                "Compare the highest water with the road's own level before you plan a closure or a way out over it. At the other crossings the depth is over the lowest place of the road."))
        ends = max((r["river_mile"] for r in R.scenarios.get(sid, [])), default=float("inf"))
        for beyond in (True, False):  # places that another flood has. Right past the model's end the larger flood can cover one that the smaller one does not
            names = [k for k, r in every.items() if k not in rows and ((r.get("river_mile") or 0.0) > ends + 0.01) == beyond]
            if names:
                blocks.append(("p", f"Not in this table: {', '.join(names)}. " + ("The results hold no depth there for this flood." if not beyond else
                               f"{'They lie' if len(names) > 1 else 'It lies'} further down than the model goes, and what this flood does there was not computed. That does not mean that the flood stops before {'them' if len(names) > 1 else 'it'}.")))
    if blocks and past:
        blocks.append(("p", f"Not in these tables, because {'they lie' if len(past) > 1 else 'it lies'} further down than the flood was computed: {', '.join(past)}. That does not mean that the flood stops before {'them' if len(past) > 1 else 'it'}."))
    return blocks


def _times(row: dict) -> list[str]:
    """Arrival and peak in h:mm, or "not reached" where the water stays within the limit's 0.1 ft definition."""
    from .sheets import REACHED_FT, hmm

    dep = row.get("max_depth_ft")
    if dep is not None and dep <= REACHED_FT:
        return ["not reached", "not reached"]
    return [hmm(row.get("arrival_hr")), hmm(row.get("peak_hr"))]
